"""Lightweight local mock server for testing the fuzzer against OpenAPI specs.

Loads the parsed IR from SpecParserAgent and serves schema-valid mock
responses for every operation on localhost, allowing zero-credential,
zero-rate-limit fuzzing with 100% 200 OK responses.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Optional
from aiohttp import web

from fuzzer.config import load_settings
from fuzzer.agents.spec_parser import SpecParserAgent
from fuzzer.models import FuzzerState, Operation, Schema


def _generate_mock_value(schema: Optional[Schema], field_hint: str = "", depth: int = 0) -> Any:
    """Recursively generate a realistic mock value for a Schema."""
    if depth > 4 or schema is None:
        return f"mock_{field_hint or 'item'}"

    if schema.example is not None:
        return schema.example
    if schema.enum:
        return schema.enum[0]

    stype = (schema.type or "string").lower()

    if stype == "string":
        if schema.format == "uuid":
            return str(uuid.uuid4())
        if schema.format in ("date", "date-time"):
            return "2026-01-01T00:00:00Z"
        if "uri" in field_hint.lower():
            return f"spotify:track:{uuid.uuid4().hex[:22]}"
        if "id" in field_hint.lower():
            return f"id_{uuid.uuid4().hex[:16]}"
        return f"mock_{field_hint or 'value'}"

    if stype in ("integer", "number"):
        return 1

    if stype == "boolean":
        return True

    if stype == "array":
        item_schema = schema.items
        if item_schema:
            return [_generate_mock_value(item_schema, field_hint=field_hint, depth=depth + 1)]
        return [{"id": f"item_{uuid.uuid4().hex[:12]}", "name": "Mock Item"}]

    if stype == "object" or schema.properties:
        obj: dict[str, Any] = {}
        for prop_name, prop_schema in schema.properties.items():
            obj[prop_name] = _generate_mock_value(prop_schema, field_hint=prop_name, depth=depth + 1)
        if "id" not in obj:
            obj["id"] = f"mock_{uuid.uuid4().hex[:16]}"
        return obj

    return {"id": f"mock_{uuid.uuid4().hex[:16]}"}


class SpecMockServer:
    def __init__(self, spec_path: str, config_path: str = "config/spotify.yaml"):
        self.spec_path = spec_path
        self.config_path = config_path
        self.routes_by_method: dict[str, list[tuple[re.Pattern, Operation]]] = {}

    async def init_routes(self):
        settings = load_settings(self.config_path)
        parser = SpecParserAgent(settings, source=self.spec_path)
        state = FuzzerState()
        state = await parser.run(state)
        if not state.ir:
            raise RuntimeError("Failed to parse spec for mock server")

        for op in state.ir.operations:
            path = op.path
            # Normalize path template {param} -> (?P<param>[^/]+)
            regex_str = "^" + re.sub(r"\{([a-zA-Z0-9_]+)\}", r"(?P<\1>[^/]+)", path) + "$"
            pattern = re.compile(regex_str)
            self.routes_by_method.setdefault(op.method.upper(), []).append((pattern, op))

    async def handle_request(self, request: web.Request) -> web.Response:
        method = request.method.upper()
        raw_path = request.path
        # Strip /v1 prefix if present
        sub_path = raw_path[3:] if raw_path.startswith("/v1") else raw_path
        if not sub_path.startswith("/"):
            sub_path = "/" + sub_path

        matched_op: Optional[Operation] = None
        match_params: dict[str, str] = {}

        for pattern, op in self.routes_by_method.get(method, []):
            m = pattern.match(sub_path)
            if m:
                matched_op = op
                match_params = m.groupdict()
                break

        # Fallback to GET match if method is HEAD or OPTIONS
        if not matched_op:
            for pattern, op in self.routes_by_method.get("GET", []):
                m = pattern.match(sub_path)
                if m:
                    matched_op = op
                    match_params = m.groupdict()
                    break

        if matched_op:
            schema_200 = matched_op.responses.get("200") or matched_op.responses.get("201")
            data = _generate_mock_value(schema_200, field_hint=matched_op.op_id)
            if isinstance(data, dict):
                # Reflect path params so mined IDs match exactly
                for k, v in match_params.items():
                    data[k] = v
            return web.json_response(data, status=200)

        # Default fallback response
        return web.json_response(
            {
                "id": f"mock_{uuid.uuid4().hex[:16]}",
                "uri": f"spotify:item:{uuid.uuid4().hex[:22]}",
                "status": "ok",
                "message": "Mock default response",
            },
            status=200,
        )


async def create_app(spec_path: str = "data/specs/spotify.yaml") -> web.Application:
    server = SpecMockServer(spec_path)
    await server.init_routes()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", server.handle_request)
    return app


if __name__ == "__main__":
    import asyncio
    app = asyncio.run(create_app())
    web.run_app(app, host="127.0.0.1", port=8080)
