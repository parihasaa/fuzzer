"""Ingests an OpenAPI/Swagger specification from a URL or local file,
resolves all $ref pointers, and produces the Fuzzer's Intermediate
Representation (IR).

This is Phase A's prerequisite: the zero-request static-discovery
techniques in DependencyAgent all operate purely on the IR this agent
produces, so correctness here is foundational to the whole pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import structlog
import yaml

from fuzzer.agents.base import AgentError, BaseAgent
from fuzzer.models import (
    IR,
    Operation,
    ParamLocation,
    Parameter,
    Schema,
)
from fuzzer.models import FuzzerState

logger = structlog.get_logger(agent="spec_parser")

_METHODS = {"get", "post", "put", "delete", "patch", "head", "options"}


def _lookup_json_pointer(root: dict[str, Any], pointer: str) -> Any:
    """Resolve a "#/a/b/c"-style local JSON pointer against a document root.

    Args:
        root: The full document to resolve the pointer within.
        pointer: A local ref string, e.g. "#/components/schemas/Pet".

    Returns:
        The value found at that pointer.

    Raises:
        AgentError: If the pointer is not a local ("#/...") pointer, or if
            any segment of the path does not exist in the document.
    """
    if not pointer.startswith("#/"):
        raise AgentError(f"Only local $ref pointers are supported, got: {pointer}")
    node: Any = root
    for segment in pointer[2:].split("/"):
        segment = segment.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and segment in node:
            node = node[segment]
        else:
            raise AgentError(f"Could not resolve $ref pointer segment '{segment}' in '{pointer}'")
    return node


def _resolve_local_refs(node: Any, root: dict[str, Any], in_progress: set[str]) -> Any:
    """Recursively walk a document, replacing every {"$ref": "#/..."} node
    with the (recursively resolved) value it points to.

    Args:
        node: The current subtree being processed.
        root: The full original document, used to resolve pointers.
        in_progress: Set of pointer strings currently being expanded on
            this recursion path, used to detect and break cycles (common
            for self-referential schemas, e.g. a Tree node with "children:
            Tree[]"). On cycle detection, the raw {"$ref": ...} is left
            in place rather than recursing forever.

    Returns:
        A new structure with every resolvable local $ref expanded in place.
    """
    if isinstance(node, dict):
        if "$ref" in node and isinstance(node["$ref"], str) and node["$ref"].startswith("#/"):
            pointer = node["$ref"]
            if pointer in in_progress:
                # Cyclic reference: stop expanding to avoid infinite recursion.
                return {"type": "object"}
            target = _lookup_json_pointer(root, pointer)
            return _resolve_local_refs(target, root, in_progress | {pointer})
        return {key: _resolve_local_refs(value, root, in_progress) for key, value in node.items()}
    if isinstance(node, list):
        return [_resolve_local_refs(item, root, in_progress) for item in node]
    return node


def _schema_dict_to_model(raw: dict[str, Any] | None, name: str | None = None) -> Schema:
    """Recursively convert a raw (already $ref-resolved) JSON Schema dict
    into a Schema model.

    Args:
        raw: The raw schema dict, or None.
        name: Optional component name to attach.

    Returns:
        A Schema instance. Schemas with no discoverable type default to
        "object" so downstream matching logic always has a type to compare.
    """
    if not raw:
        return Schema(name=name, type="object")

    schema_type = raw.get("type")
    if schema_type is None:
        # Untyped schemas that declare "properties" are implicitly objects;
        # those with "items" are implicitly arrays.
        if "properties" in raw:
            schema_type = "object"
        elif "items" in raw:
            schema_type = "array"
        else:
            schema_type = "object"

    merged_props = dict(raw.get("properties") or {})
    for sub in raw.get("allOf") or []:
        if isinstance(sub, dict) and "properties" in sub:
            merged_props.update(sub["properties"])

    properties = {
        prop_name: _schema_dict_to_model(prop_schema, name=prop_name)
        for prop_name, prop_schema in merged_props.items()
    }

    items_raw = raw.get("items")
    items = _schema_dict_to_model(items_raw) if items_raw else None

    return Schema(
        name=name or raw.get("title"),
        type=schema_type,
        properties=properties,
        required_fields=list(raw.get("required") or []),
        items=items,
        enum=raw.get("enum"),
        format=raw.get("format"),
        example=raw.get("example"),
    )


def _location_from_str(raw_location: str) -> ParamLocation:
    """Map an OpenAPI parameter "in" value to our ParamLocation enum.

    Args:
        raw_location: One of "query", "path", "header", "cookie".

    Returns:
        The corresponding ParamLocation member.
    """
    try:
        return ParamLocation(raw_location)
    except ValueError:
        return ParamLocation.QUERY


def _extract_parameters(
    raw_params: list[dict[str, Any]], path_level_params: list[dict[str, Any]]
) -> list[Parameter]:
    """Merge path-level and operation-level parameters into Parameter models.

    Operation-level parameters override path-level ones with the same
    (name, location) pair, per OpenAPI semantics.

    Args:
        raw_params: Operation-level parameter dicts.
        path_level_params: Path-item-level parameter dicts.

    Returns:
        The merged, de-duplicated list of Parameter models.
    """
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for p in path_level_params or []:
        merged[(p.get("name", ""), p.get("in", "query"))] = p
    for p in raw_params or []:
        merged[(p.get("name", ""), p.get("in", "query"))] = p

    parameters: list[Parameter] = []
    for (name, location), p in merged.items():
        raw_schema = p.get("schema") or {"type": p.get("type", "string")}
        parameters.append(
            Parameter(
                name=name,
                location=_location_from_str(location),
                schema=_schema_dict_to_model(raw_schema, name=name),
                required=bool(p.get("required", location == "path")),
                description=p.get("description"),
                examples=[p["example"]] if "example" in p else [],
            )
        )
    return parameters


def _extract_request_body(raw_op: dict[str, Any]) -> Schema | None:
    """Extract the JSON request-body schema from an OpenAPI 3.x operation
    (or from a Swagger 2 body/formData parameter, as a fallback).

    Args:
        raw_op: The raw operation dict.

    Returns:
        A Schema for the request body, or None if the operation has none.
    """
    request_body = raw_op.get("requestBody")
    if request_body:
        content = request_body.get("content", {})
        json_content = content.get("application/json") or next(iter(content.values()), None)
        if json_content and "schema" in json_content:
            return _schema_dict_to_model(json_content["schema"])

    # Swagger 2.0 style: a parameter with in="body"
    for param in raw_op.get("parameters", []) or []:
        if param.get("in") == "body" and "schema" in param:
            return _schema_dict_to_model(param["schema"])
    return None


def _extract_responses(raw_op: dict[str, Any]) -> dict[str, Schema]:
    """Extract response body schemas keyed by status code.

    Args:
        raw_op: The raw operation dict.

    Returns:
        A dict of status-code-string -> Schema.
    """
    responses: dict[str, Schema] = {}
    for status_code, raw_response in (raw_op.get("responses") or {}).items():
        content = (raw_response or {}).get("content", {})
        json_content = content.get("application/json") or next(iter(content.values()), None)
        if json_content and "schema" in json_content:
            responses[str(status_code)] = _schema_dict_to_model(json_content["schema"])
        elif "schema" in (raw_response or {}):
            # Swagger 2.0 style: schema directly under the response object.
            responses[str(status_code)] = _schema_dict_to_model(raw_response["schema"])
    return responses


def _build_op_id(method: str, path: str, raw_op: dict[str, Any]) -> str:
    """Derive a stable, unique op_id.

    Args:
        method: HTTP method, upper case.
        path: Path template.
        raw_op: The raw operation dict, which may already declare operationId.

    Returns:
        The spec's operationId if present, otherwise "<METHOD> <path>".
    """
    return raw_op.get("operationId") or f"{method} {path}"


def parse_spec_dict(spec: dict[str, Any], service_name: str) -> IR:
    """Convert a fully $ref-resolved OpenAPI/Swagger dict into an IR.

    Args:
        spec: The resolved specification document.
        service_name: Human-friendly name to attach to the IR and every
            Operation's `service` field.

    Returns:
        The constructed IR.
    """
    if "servers" in spec and spec["servers"]:
        base_url = spec["servers"][0].get("url", "")
    else:
        scheme = (spec.get("schemes") or ["http"])[0]
        host = spec.get("host", "")
        base_path = spec.get("basePath", "")
        base_url = f"{scheme}://{host}{base_path}" if host else ""

    version = (spec.get("info") or {}).get("version", "unknown")
    security_schemes = (
        (spec.get("components") or {}).get("securitySchemes")
        or spec.get("securityDefinitions")
        or {}
    )

    operations: list[Operation] = []
    for path, path_item in (spec.get("paths") or {}).items():
        path_level_params = path_item.get("parameters", [])
        for method, raw_op in path_item.items():
            if method.lower() not in _METHODS or not isinstance(raw_op, dict):
                continue
            op_id = _build_op_id(method.upper(), path, raw_op)
            operations.append(
                Operation(
                    op_id=op_id,
                    method=method.upper(),
                    path=path,
                    service=service_name,
                    tags=list(raw_op.get("tags") or []),
                    parameters=_extract_parameters(raw_op.get("parameters", []), path_level_params),
                    request_body=_extract_request_body(raw_op),
                    responses=_extract_responses(raw_op),
                    security=list(raw_op.get("security") or spec.get("security") or []),
                    description=raw_op.get("description") or raw_op.get("summary"),
                    deprecated=bool(raw_op.get("deprecated", False)),
                )
            )

    return IR(
        service_name=service_name,
        base_url=base_url,
        version=version,
        operations=operations,
        security_schemes=security_schemes,
    )


class SpecParserAgent(BaseAgent):
    """Reads an OpenAPI/Swagger spec, resolves refs, and produces the IR.

    Attributes:
        source: URL or local filesystem path to the specification.
    """

    name = "spec_parser"
    dependencies: list[str] = []

    def __init__(self, settings: object, source: str) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
            source: URL (http:// or https://) or local file path to the
                OpenAPI/Swagger document.
        """
        super().__init__(settings)
        self.source = source

    async def _fetch_raw_text(self) -> str:
        """Fetch the raw spec document as text, from a URL or local file.

        Returns:
            The raw document text (JSON or YAML).

        Raises:
            AgentError: If the source cannot be fetched or read.
        """
        parsed = urlparse(self.source)
        if parsed.scheme in ("http", "https"):
            timeout = getattr(self.settings.runtime, "default_timeout_seconds", 30) if self.settings else 30
            try:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                    response = await client.get(self.source)
                    response.raise_for_status()
                    return response.text
            except httpx.HTTPError as exc:
                raise AgentError(f"Failed to fetch spec from {self.source}: {exc}") from exc

        path = Path(self.source)
        if not path.is_file():
            raise AgentError(f"Spec source not found: {self.source}")
        return path.read_text(encoding="utf-8")

    def _resolve_refs(self, raw_text: str) -> dict[str, Any]:
        """Parse and fully resolve all local $ref pointers in the spec.

        Deliberately implemented as a self-contained recursive JSON-pointer
        resolver rather than delegating to a third-party "resolving parser"
        library: those libraries route resolution through strict version
        auto-detection/validation that is brittle in practice (silently
        falling back to returning the *unresolved* document on validation
        mismatches, which would leave every {"$ref": ...} untouched and
        break every downstream schema-matching algorithm). This resolver
        handles the two things the pipeline actually needs -- expanding
        every #/... pointer and tolerating self-referential (recursive)
        schemas without infinite-looping.

        Args:
            raw_text: The raw spec document text.

        Returns:
            The fully resolved specification as a plain dict.

        Raises:
            AgentError: If the document cannot be parsed as JSON/YAML.
        """
        try:
            spec_dict = json.loads(raw_text)
        except json.JSONDecodeError:
            try:
                spec_dict = yaml.safe_load(raw_text)
            except yaml.YAMLError as exc:
                raise AgentError(f"Spec is neither valid JSON nor YAML: {exc}") from exc

        if not isinstance(spec_dict, dict):
            raise AgentError("Parsed spec document is not a JSON/YAML object at its root")

        return _resolve_local_refs(spec_dict, spec_dict, in_progress=set())

    def _resolve_base_url(self, base_url: str) -> str:
        """Resolve a possibly-relative OpenAPI `servers[].url` against the
        origin the spec itself was fetched from.

        The OpenAPI spec explicitly allows relative server URLs (e.g.
        Swagger's own Petstore3 demo declares `"servers": [{"url": "/api/v3"}]`),
        which are meant to resolve relative to the spec document's own
        location -- exactly like a relative URL in an HTML page. Passing
        a bare "/api/v3" straight to httpx fails with "Request URL is
        missing an 'http://' or 'https://' protocol", so every request
        must be resolved to an absolute URL here, once, up front.

        Args:
            base_url: The raw base_url produced by parse_spec_dict() (may
                already be absolute, or may be relative/empty).

        Returns:
            An absolute URL. If `self.source` is itself a local file path
            (not a URL) and base_url is relative, base_url is returned
            unchanged, since there is no meaningful origin to resolve
            against (callers pointing at local specs are expected to
            supply an absolute `servers[].url` in the spec itself).
        """
        if not base_url or not base_url.startswith("/"):
            return base_url

        parsed_source = urlparse(self.source)
        if parsed_source.scheme not in ("http", "https"):
            return base_url

        origin = f"{parsed_source.scheme}://{parsed_source.netloc}"
        return origin + base_url

    async def run(self, state: FuzzerState) -> FuzzerState:
        """Fetch, resolve, and parse the spec, storing the IR on state.

        Args:
            state: The shared FuzzerState.

        Returns:
            The updated FuzzerState with `ir` populated.

        Raises:
            AgentError: If fetching, resolving, or parsing fails.
        """
        raw_text = await self._fetch_raw_text()
        resolved = self._resolve_refs(raw_text)

        service_name = (resolved.get("info") or {}).get("title", "target_service")
        ir = parse_spec_dict(resolved, service_name=service_name)
        ir.base_url = self._resolve_base_url(ir.base_url)

        self.logger.info(
            "spec_parsed",
            service=ir.service_name,
            num_operations=len(ir.operations),
            base_url=ir.base_url,
        )
        state.ir = ir
        return state