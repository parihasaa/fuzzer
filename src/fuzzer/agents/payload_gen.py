"""Builds concrete Request objects for a given Operation by generating a
value for every parameter and request-body field, using one of five
weighted strategies: grammar, llm_guided, mutation, boundary, adversarial.
"""

from __future__ import annotations

import random

# Mass-assignment probe field names, per ScanREST's (Thilagam et al. 2026)
# mutation table -- common privilege-escalation attribute names an API's
# request schema would never legitimately declare as client-settable.
_MASS_ASSIGNMENT_FIELDS = (
    "isAdmin", "is_admin", "admin", "role", "roles", "isSuperuser",
    "is_superuser", "permissions", "privilege", "accountType",
)
import re
import string
import uuid
from typing import Any, Optional
from urllib.parse import quote

import structlog

from fuzzer.agents.base import BaseAgent
from fuzzer.knowledge.memory import PatternMemory
from fuzzer.llm.groq_client import GroqClient
from fuzzer.llm.prompts import VALUE_GENERATION_PROMPT, render
from fuzzer.models import FuzzerState, Operation, ParamLocation, Parameter, Request, Schema

logger = structlog.get_logger(agent="payload_gen")

# System constants for boundary and adversarial-injection value generation.
_INT_BOUNDARIES = [0, -1, 1, 2**31 - 1, -(2**31), 2**63 - 1, -(2**63)]
_STRING_BOUNDARIES = ["", " ", "a" * 10_000, "\x00", "\u0000\u0000"]

_SQLI_PAYLOADS = [
    "' OR '1'='1",
    "'; DROP TABLE users; --",
    "1 OR 1=1",
]
_XSS_PAYLOADS = [
    "<script>alert(1)</script>",
    "\"><img src=x onerror=alert(1)>",
]
_PATH_TRAVERSAL_PAYLOADS = [
    "../../../../etc/passwd",
    "..\\..\\..\\windows\\win.ini",
]
_NULL_BYTE_PAYLOADS = ["\x00", "value\x00.txt"]

_ADVERSARIAL_STRING_PAYLOADS = (
    _SQLI_PAYLOADS + _XSS_PAYLOADS + _PATH_TRAVERSAL_PAYLOADS + _NULL_BYTE_PAYLOADS
)

_DEFAULT_STRATEGY_WEIGHTS = {
    "grammar": 0.4,
    "llm_guided": 0.2,
    "mutation": 0.2,
    "boundary": 0.1,
    "adversarial": 0.1,
}


def _random_string(length: int = 8) -> str:
    """Generate a random lowercase alphanumeric string.

    Args:
        length: Desired string length.

    Returns:
        A random string of the given length.
    """
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=length))


def sanitize_header_value(value: str) -> str:
    """Make a string safe to send as a raw HTTP header value.

    Header values have much stricter transport-level rules than JSON body
    or query-string content: control characters (including bare null
    bytes) and values that are empty or pure whitespace are rejected
    outright by the HTTP client library before a request is even sent
    (httpx raises LocalProtocolError: "Illegal header value"). A boundary/
    adversarial value that's perfectly legitimate to test in a body field
    would otherwise crash the whole probing loop the moment it's generated
    for a header-position parameter instead of being an in-band test the
    target server can actually respond to.

    Args:
        value: The raw candidate header value (e.g. from boundary_value()
            or adversarial_value()).

    Returns:
        A transport-safe string: control characters replaced with a
        visible placeholder, and a fallback non-empty value substituted
        if the result would otherwise be empty or whitespace-only. Still
        clearly an edge-case value from the target server's perspective
        (e.g. an unexpectedly-placeholder-filled or unusual-looking
        header), just one that can actually be transmitted.
    """
    sanitized = re.sub(r"[^\x20-\x7e]", "_", value)
    if sanitized.strip() == "":
        sanitized = sanitized.replace(" ", "x") if sanitized else "x"
    return sanitized


def grammar_value(schema: Schema) -> Any:
    """Generate a schema-conformant value using type/format-driven rules.

    Args:
        schema: The Schema to generate a value for.

    Returns:
        A value structurally valid for the given schema's type/format.
    """
    if schema.enum:
        return random.choice(schema.enum)
    if schema.example is not None:
        return schema.example

    if schema.type == "integer":
        return random.randint(0, 1000)
    if schema.type == "number":
        return round(random.uniform(0, 1000), 2)
    if schema.type == "boolean":
        return random.choice([True, False])
    if schema.type == "string":
        if schema.format == "uuid":
            return str(uuid.uuid4())
        if schema.format == "date-time":
            return "2026-01-01T00:00:00Z"
        if schema.format == "date":
            return "2026-01-01"
        if schema.format == "email":
            return f"{_random_string(6)}@example.com"
        return _random_string(10)
    if schema.type == "array":
        item_schema = schema.items or Schema(type="string")
        return [grammar_value(item_schema) for _ in range(random.randint(1, 3))]
    if schema.type == "object":
        return {
            name: grammar_value(prop_schema) for name, prop_schema in schema.properties.items()
        }
    return _random_string(10)


def boundary_value(schema: Schema) -> Any:
    """Generate an edge-case value likely to trigger overflow/validation bugs.

    Args:
        schema: The Schema to generate a boundary value for.

    Returns:
        A structurally-typed value chosen from known overflow/edge cases.
    """
    if schema.type == "integer" or schema.type == "number":
        return random.choice(_INT_BOUNDARIES)
    if schema.type == "string":
        return random.choice(_STRING_BOUNDARIES)
    if schema.type == "array":
        return []
    if schema.type == "boolean":
        return random.choice([True, False])
    if schema.type == "object":
        return {}
    return random.choice(_STRING_BOUNDARIES)


def adversarial_value(schema: Schema) -> Any:
    """Generate a known-malicious payload value (SQLi/XSS/path-traversal/
    null-byte) for injection testing.

    Args:
        schema: The Schema to generate an adversarial value for. Non-string
            types fall back to a structurally-valid grammar value, since
            e.g. injecting a SQLi string into an "integer" field would just
            fail JSON/type validation before reaching application logic.

    Returns:
        An adversarial string payload for string-typed schemas, otherwise
        a structurally valid fallback value.
    """
    if schema.type == "string":
        return random.choice(_ADVERSARIAL_STRING_PAYLOADS)
    return grammar_value(schema)


def mutation_value(schema: Schema, past_values: list[Any]) -> Any:
    """Mutate a previously-observed good value to explore nearby input space.

    Args:
        schema: The Schema the mutated value must still roughly conform to.
        past_values: Previously recorded values for this semantic class /
            field, sampled from PatternMemory.

    Returns:
        A mutated value derived from an existing past value, or a fresh
        grammar_value if no past values are available yet.
    """
    if not past_values:
        return grammar_value(schema)

    base = random.choice(past_values)
    if isinstance(base, str):
        mutations = [
            lambda s: s.upper(),
            lambda s: s + _random_string(3),
            lambda s: s[: max(0, len(s) - 1)],
            lambda s: s[::-1],
        ]
        return random.choice(mutations)(base)
    if isinstance(base, (int, float)):
        return base + random.choice([-1, 1, 10, -10])
    if isinstance(base, bool):
        return not base
    return base


class PayloadGenAgent(BaseAgent):
    """Generates values for every parameter/body field of an Operation.

    Attributes:
        pattern_memory: Records concrete values per semantic class so
            mutation/llm_guided strategies can build on real observed data
            instead of generating in a vacuum every time.
        strategy_weights: The configured probability of choosing each
            strategy for any single field.
    """

    name = "payload_gen"
    dependencies = ["spec_parser"]

    def __init__(self, settings: object) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
        """
        super().__init__(settings)
        payload_cfg = (
            (getattr(settings, "agents", {}) or {}).get("payload_gen", {}) if settings else {}
        )
        self.strategy_weights: dict[str, float] = (
            payload_cfg.get("strategy_weights") or dict(_DEFAULT_STRATEGY_WEIGHTS)
        )
        self._llm_temperature: float = payload_cfg.get("llm_temperature", 0.7)
        # "valid": dependency-discovery probes use only schema-valid values
        # (spec examples/enums/grammar) plus real values flowed in from
        # earlier responses -- no boundary/adversarial noise, no optional
        # parameters -- so a 2xx/4xx actually says something about the
        # dependency. "fuzz": the original randomized strategy mix.
        self.probe_mode: str = str(payload_cfg.get("probe_mode", "valid")).lower()
        self._mass_assignment_rate: float = float(payload_cfg.get("mass_assignment_rate", 0.3))
        self.pattern_memory = PatternMemory()
        # Reset at the start of every build_request() call; accumulates
        # which strategy generated each field's value so the finished
        # Request can be tagged with a single representative
        # generation_strategy (see build_request()'s docstring for the
        # concurrency assumption this relies on).
        self._current_request_strategies: list[str] = []

        llm_cfg = (getattr(settings, "llm", {}) or {}) if settings else {}
        self._llm_api_key: str = llm_cfg.get("api_key", "")
        # llm_guided value generation fires per-field, per-fuzzed-request --
        # far too frequent to burn through the "main" (70B) model's much
        # smaller daily request budget. The "light" model has a
        # dramatically higher daily cap on Groq's free tier and is more
        # than capable for "generate a plausible value" tasks.
        self._llm_model: str = (llm_cfg.get("models") or {}).get("light", "llama-3.1-8b-instant")

    async def run(self, state: FuzzerState) -> FuzzerState:
        """No-op pass-through; requests are built on demand via
        build_request(), not as a bulk state transformation.

        Args:
            state: The shared FuzzerState.

        Returns:
            The same FuzzerState, unmodified.
        """
        return state

    def _choose_strategy(self) -> str:
        """Pick a value-generation strategy according to configured weights.

        Returns:
            One of "grammar", "llm_guided", "mutation", "boundary",
            "adversarial".
        """
        strategies = list(self.strategy_weights.keys())
        weights = list(self.strategy_weights.values())
        return random.choices(strategies, weights=weights, k=1)[0]

    async def _generate_value(self, field_name: str, schema: Schema) -> Any:
        """Generate a value for a single field using the strategy mix.

        Args:
            field_name: The parameter or body-field name (used as the
                PatternMemory semantic class key, and as context for the
                LLM prompt).
            schema: The Schema the value must conform to.

        Returns:
            The generated value.
        """
        strategy = self._choose_strategy()
        past_values = self.pattern_memory.sample(field_name, n=5)

        if strategy == "grammar":
            value = grammar_value(schema)
        elif strategy == "boundary":
            value = boundary_value(schema)
        elif strategy == "adversarial":
            value = adversarial_value(schema)
        elif strategy == "mutation":
            value = mutation_value(schema, past_values)
        elif strategy == "llm_guided":
            value = await self._llm_generate_value(field_name, schema, past_values)
        else:
            value = grammar_value(schema)

        self.pattern_memory.record(field_name, value)
        self._current_request_strategies.append(strategy)
        return value

    async def _llm_generate_value(
        self, field_name: str, schema: Schema, past_values: list[Any]
    ) -> Any:
        """Ask the LLM for a realistic value, falling back to grammar_value
        on any failure (malformed response, connection error, etc).

        Args:
            field_name: The field name.
            schema: The field's Schema.
            past_values: Few-shot examples of past values for this field.

        Returns:
            The LLM-generated value if parsing succeeds, otherwise a
            grammar_value fallback.
        """
        client = GroqClient(api_key=self._llm_api_key)
        try:
            raw = await client.generate(
                model=self._llm_model,
                prompt=render(
                    VALUE_GENERATION_PROMPT,
                    param_name=field_name,
                    param_type=schema.type,
                    param_desc="",
                    constraints=f"format={schema.format}, enum={schema.enum}",
                    past_values=past_values,
                ),
                temperature=self._llm_temperature,
                max_tokens=32,
            )
            return self._coerce_llm_output(raw.strip(), schema)
        except Exception as exc:  # noqa: BLE001 - any LLM failure should degrade gracefully
            self.logger.warning("llm_value_generation_failed", field=field_name, error=str(exc))
            return grammar_value(schema)
        finally:
            await client.close()

    def _coerce_llm_output(self, raw: str, schema: Schema) -> Any:
        """Coerce the LLM's raw text output to the field's declared type.

        Args:
            raw: The raw text returned by the LLM.
            schema: The field's Schema.

        Returns:
            The coerced value, or a grammar_value fallback if coercion
            fails.
        """
        stripped = raw.strip().strip('"')
        try:
            if schema.type == "integer":
                return int(re.sub(r"[^\d\-]", "", stripped) or 0)
            if schema.type == "number":
                return float(stripped)
            if schema.type == "boolean":
                return stripped.lower() in ("true", "1", "yes")
            return stripped
        except ValueError:
            return grammar_value(schema)

    async def build_probe_request(
        self, op: Operation, state: FuzzerState, overrides: Optional[dict[str, Any]] = None
    ) -> Request:
        """Build a schema-valid request, with chosen fields forced to real values.

        Unlike build_request(), nothing here is randomized by strategy:
        required parameters take the spec's example/enum value (or a plain
        grammar value), optional parameters are omitted, and any name in
        `overrides` (a parameter or a top-level body field) receives
        exactly the supplied value. The orchestrator uses this for
        dependency discovery, where a response is only informative if the
        request was otherwise valid.

        Args:
            op: The Operation to instantiate a request for.
            state: The shared FuzzerState (for base URL and auth).
            overrides: Field name -> value to force, e.g. a real id
                returned by an earlier response.

        Returns:
            A Request whose `generation_strategy` is "flow_probe" -- not in
            the oracle's adversarial/boundary vocabulary, so those
            detectors correctly stay quiet for it.
        """
        overrides = overrides or {}
        self._current_request_strategies = []

        base_url = state.ir.base_url.rstrip("/") if state.ir else ""
        path = op.path
        query_params: dict[str, Any] = {}
        headers: dict[str, str] = {}

        for param in op.parameters:
            if param.name in overrides:
                value = overrides[param.name]
            elif param.required or param.location is ParamLocation.PATH:
                value = grammar_value(param.schema_)
            else:
                continue
            if param.location is ParamLocation.PATH:
                path = path.replace("{" + param.name + "}", quote(str(value), safe=""))
            elif param.location is ParamLocation.QUERY:
                query_params[param.name] = value
            elif param.location is ParamLocation.HEADER:
                headers[param.name] = sanitize_header_value(str(value))

        body: Optional[Any] = None
        if op.request_body is not None:
            body = self._build_valid_body(op.request_body, overrides)
            if op.method.upper() in ("POST", "PUT", "PATCH"):
                # Otherwise-valid, real-id-bearing requests are exactly where a
                # mass-assignment probe matters most: a field that only takes
                # effect alongside legitimate data, not one a schema-fuzz run
                # would reject for an unrelated reason first.
                body = self._maybe_inject_mass_assignment(body, op.request_body)

        return Request(
            request_id=str(uuid.uuid4()),
            op_id=op.op_id,
            method=op.method,
            url=f"{base_url}{path}",
            headers=headers,
            query_params=query_params,
            body=body,
            auth_context=state.auth_context,
            generation_strategy="flow_probe",
        )

    def _build_valid_body(self, schema: Schema, overrides: dict[str, Any]) -> Any:
        """Build a schema-valid body, forcing top-level fields named in `overrides`.

        Args:
            schema: The request body's Schema.
            overrides: Top-level field name -> forced value.

        Returns:
            The constructed body value (objects get every declared
            property, using spec examples where present).
        """
        if schema.type == "object" and schema.properties:
            return {
                name: overrides[name] if name in overrides else grammar_value(prop_schema)
                for name, prop_schema in schema.properties.items()
            }
        return grammar_value(schema)

    async def build_request_with_override(
        self, op: Operation, state: FuzzerState, field_name: str, override_value: Any
    ) -> Request:
        """Build a request for the given Operation exactly like
        build_request(), except one named field (a parameter or a
        top-level body field) is forced to a specific value instead of
        being generated by the normal strategy mix.

        Used by the orchestrator's layered-discovery propagation phase:
        to test whether an artifact extracted from operation A's response
        is genuinely accepted by operation B, we need a request to B that
        is otherwise normal/valid except for that one field being A's
        artifact value.

        Args:
            op: The Operation to instantiate a request for.
            state: The shared FuzzerState.
            field_name: Name of the parameter or top-level body field to
                override (matched case-sensitively against param.name or
                a body schema property name).
            override_value: The value to force into that field.

        Returns:
            A Request like build_request()'s, except `generation_strategy`
            is "artifact_propagation" (not part of the normal priority
            list, so OracleAgent's adversarial/boundary-specific checks
            correctly don't fire on it -- this is a legitimate reuse
            probe, not an adversarial one) and the named field carries
            override_value verbatim.
        """
        self._current_request_strategies = []

        base_url = state.ir.base_url.rstrip("/") if state.ir else ""
        path = op.path
        query_params: dict[str, Any] = {}
        headers: dict[str, str] = {}

        for param in op.parameters:
            value = override_value if param.name == field_name else await self._generate_value(
                param.name, param.schema_
            )
            if param.location is ParamLocation.PATH:
                path = path.replace("{" + param.name + "}", quote(str(value), safe=""))
            elif param.location is ParamLocation.QUERY:
                query_params[param.name] = value
            elif param.location is ParamLocation.HEADER:
                headers[param.name] = sanitize_header_value(str(value))

        body: Optional[Any] = None
        if op.request_body is not None:
            body = await self._build_body_value_with_override(op.request_body, field_name, override_value)

        return Request(
            request_id=str(uuid.uuid4()),
            op_id=op.op_id,
            method=op.method,
            url=f"{base_url}{path}",
            headers=headers,
            query_params=query_params,
            body=body,
            auth_context=state.auth_context,
            generation_strategy="artifact_propagation",
        )

    async def _build_body_value_with_override(
        self, schema: Schema, field_name: str, override_value: Any
    ) -> Any:
        """Like _build_body_value(), but forces one named top-level field
        to a specific value instead of generating it.

        Args:
            schema: The request body's Schema.
            field_name: Name of the field to override, if present at this
                level.
            override_value: The value to force into that field.

        Returns:
            The constructed body value.
        """
        if schema.type == "object" and schema.properties:
            result = {}
            for prop_name, prop_schema in schema.properties.items():
                if prop_name == field_name:
                    result[prop_name] = override_value
                else:
                    result[prop_name] = await self._generate_value(prop_name, prop_schema)
            return result
        return await self._build_body_value(schema)

    async def build_request(self, op: Operation, state: FuzzerState) -> Request:
        """Build a fully-resolved Request for the given Operation.

        Args:
            op: The Operation to instantiate a request for.
            state: The shared FuzzerState, used to attach the currently
                active auth_context.

        Returns:
            A Request with path parameters substituted into the URL,
            query/header parameters populated, and (if applicable) a JSON
            body. The Request's `generation_strategy` reflects the most
            security-interesting strategy used across all of this
            request's fields (adversarial > boundary > mutation >
            llm_guided > grammar), so a request with even one adversarial
            field is flagged as adversarial overall for OracleAgent's
            unexpected-input-acceptance detector.

        Note:
            Not safe to call concurrently on the same PayloadGenAgent
            instance -- the strategy tracker used to compute
            generation_strategy is reset per-call on `self`. The
            orchestrator's Phase B loop calls this sequentially (one
            build_request() -> send() -> evaluate() cycle at a time), so
            this holds today; a concurrent probing loop would need a
            per-call-scoped tracker instead.
        """
        self._current_request_strategies = []

        base_url = state.ir.base_url.rstrip("/") if state.ir else ""
        path = op.path
        query_params: dict[str, Any] = {}
        headers: dict[str, str] = {}

        for param in op.parameters:
            value = await self._generate_value(param.name, param.schema_)
            if param.location is ParamLocation.PATH:
                path = path.replace("{" + param.name + "}", quote(str(value), safe=""))
            elif param.location is ParamLocation.QUERY:
                query_params[param.name] = value
            elif param.location is ParamLocation.HEADER:
                headers[param.name] = sanitize_header_value(str(value))
            # COOKIE and BODY-location parameters (Swagger 2 style) are
            # intentionally not separately handled here: cookie auth is
            # out of scope for payload generation, and body-in-parameter
            # (Swagger 2) is already captured via op.request_body.

        body: Optional[Any] = None
        if op.request_body is not None:
            body = await self._build_body_value(op.request_body)
            if op.method.upper() in ("POST", "PUT", "PATCH"):
                body = self._maybe_inject_mass_assignment(body, op.request_body)

        return Request(
            request_id=str(uuid.uuid4()),
            op_id=op.op_id,
            method=op.method,
            url=f"{base_url}{path}",
            headers=headers,
            query_params=query_params,
            body=body,
            auth_context=state.auth_context,
            generation_strategy=self._dominant_strategy(),
        )

    def _maybe_inject_mass_assignment(self, body: Any, schema: Schema) -> Any:
        """Occasionally add one undeclared privileged field to an object body.

        Per ScanREST's (Thilagam et al. 2026) mass-assignment mutation: a
        field like "isAdmin" that the schema never declares is added
        alongside the normal, valid fields. The oracle's
        check_mass_assignment() then looks for the server accepting it and
        reflecting it back, rather than silently dropping it.

        Args:
            body: The already-built request body.
            schema: The request body's Schema (used to avoid "adding" a
                field that's actually already declared).

        Returns:
            `body` with one extra field injected (probability
            `_mass_assignment_rate`), or `body` unchanged.
        """
        if not isinstance(body, dict) or random.random() >= self._mass_assignment_rate:
            return body
        declared = set((schema.properties or {}).keys()) if schema.type == "object" else set()
        candidates = [f for f in _MASS_ASSIGNMENT_FIELDS if f not in declared]
        if not candidates:
            return body
        field = random.choice(candidates)
        self._current_request_strategies.append("adversarial")
        return {**body, field: True}

    def _dominant_strategy(self) -> Optional[str]:
        """Pick the single most security-interesting strategy used across
        the request just built by build_request().

        Returns:
            One of "adversarial", "boundary", "mutation", "llm_guided",
            "grammar", in that priority order (adversarial wins if any
            field used it, since that's the strongest unexpected-input
            signal), or None if no fields were generated at all (e.g. an
            operation with no parameters and no body).
        """
        priority = ["adversarial", "boundary", "mutation", "llm_guided", "grammar"]
        used = set(self._current_request_strategies)
        for strategy in priority:
            if strategy in used:
                return strategy
        return None

    async def _build_body_value(self, schema: Schema) -> Any:
        """Recursively build a request-body value, generating each object
        field via the strategy mix (so nested fields also get boundary/
        adversarial/mutation treatment, not just top-level parameters).

        Args:
            schema: The request body's Schema.

        Returns:
            The constructed body value.
        """
        if schema.type == "object" and schema.properties:
            return {
                field_name: await self._generate_value(field_name, field_schema)
                for field_name, field_schema in schema.properties.items()
            }
        if schema.type == "array" and schema.items:
            return [await self._build_body_value(schema.items) for _ in range(random.randint(1, 3))]
        return await self._generate_value("__body__", schema)