"""Evaluates a Request/Response pair for bugs and interesting behaviors:
schema violations, state inconsistencies, idempotency violations, auth
bypasses, information disclosure, unexpected-input acceptance, verbose
errors, rate limiting, sensitive-field exposure, and (gated behind a
cheap heuristic to minimize LLM spend) LLM-judged semantic anomalies.

Every finding carries a severity, a confidence score, and -- where a
signal points toward one -- a list of suggested follow-up mutation
strategies (idor, sqli, xss, ssrf, path_traversal, jwt_manipulation,
replay, boundary) for the orchestrator's later probing rounds to prioritize.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import structlog

from fuzzer.agents.base import BaseAgent
from fuzzer.llm.groq_client import GroqClient
from fuzzer.llm.prompts import ORACLE_ANALYSIS_PROMPT, extract_json, render
from fuzzer.models import Bug, BugSeverity, ConfirmationTier, Operation, Request, Response, Schema

logger = structlog.get_logger(agent="oracle")

# Strong signals of leaked internals -- these are inherently bug-worthy
# regardless of what the request looked like, since a well-behaved API
# should never expose any of this to a client under any circumstances.
_INFO_DISCLOSURE_PATTERNS = [
    ("stack_trace_python", re.compile(r"Traceback \(most recent call last\)")),
    ("stack_trace_generic", re.compile(r"at\s+[\w./]+\.(java|py|rb|go|js):\d+")),
    ("unix_path", re.compile(r"/(home|usr|var|etc|opt|root)/[\w./-]+")),
    ("windows_path", re.compile(r"[A-Za-z]:\\\\[\w\\\\.-]+")),
    ("internal_server_error_stack", re.compile(r"(?i)internal server error.*stack")),
    ("sql_error", re.compile(r"(?i)(sql syntax|sqlstate|ORA-\d{5}|sqlite3\.\w*Error|"
                              r"pg_query|MySqlException|System\.Data\.SqlClient)")),
    ("exception_class_name", re.compile(r"\b[\w.]+(Exception|Error)\b:.*(?:\n|$)")),
    ("framework_version_banner", re.compile(
        r"(?i)(spring boot|django|express|flask|rails|laravel|tomcat|jetty)"
        r"[\s/]*v?\d+\.\d+(\.\d+)?"
    )),
    ("debug_flag_leak", re.compile(r"(?i)\b(debug\s*[:=]\s*true|DEBUG_MODE|X-Debug)\b")),
    ("internal_hostname", re.compile(r"(?i)\b[\w-]+\.(internal|local|corp|intranet)\b")),
    ("db_connection_string", re.compile(
        r"(?i)(jdbc:|mongodb://|postgres(ql)?://|mysql://|Server=.*Database=)"
    )),
]

# Sensitive field *names* that should never appear with a real value in a
# response body, regardless of surrounding context.
_SENSITIVE_FIELD_NAMES = re.compile(
    r"(?i)\b(password|passwd|secret|private_?key|api_?key|access_?token|"
    r"refresh_?token|ssn|social_security|credit_card|card_number|cvv)\b"
)

_IDEMPOTENT_METHODS = {"GET", "PUT", "DELETE", "HEAD", "OPTIONS"}

_ADVERSARIAL_LIKE_STRATEGIES = {"adversarial", "boundary"}

# Fixed vocabulary of follow-up mutation strategies -- kept small and
# specific on purpose, since these feed the orchestrator's next-round
# probing priorities and an unbounded free-text list would be useless there.
_FOLLOWUP_VOCAB = {
    "idor", "auth_bypass", "sqli", "xss", "ssrf",
    "path_traversal", "jwt_manipulation", "replay", "boundary",
}


def _type_of(value: Any) -> str:
    """Map a Python runtime value to its JSON Schema type name.

    Args:
        value: The value to classify.

    Returns:
        One of "null", "boolean", "integer", "number", "string", "array",
        "object".
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def check_schema_violation(response: Response, expected_schema: Optional[Schema]) -> list[dict]:
    """Compare a response body's shape against its declared schema.

    Args:
        response: The observed Response.
        expected_schema: The Schema declared for this response's status
            code in the spec, or None if the spec declares nothing for
            this status.

    Returns:
        A list of violation-description dicts (empty if no violations, or
        if expected_schema is None -- an undeclared status code is not
        itself a schema violation).
    """
    if expected_schema is None or response.body is None:
        return []

    violations: list[dict] = []

    def _check(value: Any, schema: Schema, path: str) -> None:
        actual_type = _type_of(value)
        if schema.type == "number" and actual_type == "integer":
            pass  # integers are valid numbers
        elif schema.type != actual_type:
            violations.append(
                {"path": path, "expected_type": schema.type, "actual_type": actual_type}
            )
            return
        if schema.type == "object" and isinstance(value, dict):
            for required_field in schema.required_fields:
                if required_field not in value:
                    violations.append({"path": f"{path}.{required_field}", "issue": "missing_required_field"})
            for field_name, field_schema in schema.properties.items():
                if field_name in value:
                    _check(value[field_name], field_schema, f"{path}.{field_name}")
        if schema.type == "array" and isinstance(value, list) and schema.items:
            for i, item in enumerate(value):
                _check(item, schema.items, f"{path}[{i}]")

    _check(response.body, expected_schema, "$")
    return violations


def check_idempotency_violation(
    method: str,
    first_request: Request,
    first_response: Response,
    second_request: Request,
    second_response: Response,
) -> bool:
    """Check whether two responses to the same idempotent request diverge
    in ways that indicate a bug.

    Args:
        method: The HTTP method used for both requests.
        first_request: The first Request sent to this operation.
        first_response: The first observed Response.
        second_request: The second Request sent to this operation.
        second_response: The second observed Response.

    Returns:
        True if the method is expected to be idempotent (GET/PUT/DELETE/
        HEAD/OPTIONS), the two requests were genuinely equivalent (same
        URL and body -- NOT just "the same operation"), but the two
        responses returned different status codes. Two requests to the
        same operation with *different* inputs (e.g. Phase B probing
        with a random value, Phase C later re-probing the same operation
        with a specific propagated artifact value) are expected to differ
        and must not be flagged -- only a true replay of an identical
        request is a meaningful idempotency signal.
    """
    if method.upper() not in _IDEMPOTENT_METHODS:
        return False
    if (
        first_request.url != second_request.url
        or first_request.body != second_request.body
        or first_request.headers != second_request.headers
        or first_request.query_params != second_request.query_params
    ):
        return False
    return first_response.status_code != second_response.status_code


def check_info_disclosure(response: Response) -> list[str]:
    """Scan a response body/headers for likely leakage of internal details.

    Args:
        response: The observed Response.

    Returns:
        A list of matched pattern names (empty if none found), e.g.
        ["stack_trace_python", "sql_error"].
    """
    text = json.dumps(response.body) if response.body is not None else ""
    text += " " + " ".join(f"{k}: {v}" for k, v in (response.headers or {}).items())
    return [name for name, pattern in _INFO_DISCLOSURE_PATTERNS if pattern.search(text)]


def check_sensitive_field_exposure(response: Response) -> list[str]:
    """Scan response body keys for sensitive field names carrying a real value.

    Args:
        response: The observed Response.

    Returns:
        A list of matched sensitive field names actually present with a
        non-empty value (empty if none found). A field merely named
        "password" but set to null/empty is not flagged -- only cases
        where a real value would actually leak something.
    """
    found: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if _SENSITIVE_FIELD_NAMES.search(str(key)) and value not in (None, "", []):
                    found.append(str(key))
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(response.body)
    return found


def check_auth_bypass(request: Request, response: Response) -> bool:
    """Check whether a request sent with no/invalid credentials still
    succeeded on an operation that declared a security requirement.

    Args:
        request: The Request that was sent (auth_context reflects what was
            actually attempted).
        response: The observed Response.

    Returns:
        True if the request carried no auth token but still received a
        2xx response.
    """
    has_token = bool(request.auth_context and request.auth_context.token)
    return (not has_token) and 200 <= response.status_code < 300


def check_unexpected_input_acceptance(request: Request, response: Response) -> bool:
    """Check whether a deliberately malformed/malicious request was
    accepted as if it were valid input.

    Args:
        request: The Request that was sent -- generation_strategy tells
            us whether PayloadGenAgent used an adversarial (SQLi/XSS/path
            traversal/null-byte) or boundary (overflow/edge-case) value
            somewhere in this request.
        response: The observed Response.

    Returns:
        True if an adversarial- or boundary-strategy request received a
        2xx response, which normally indicates the API's input validation
        didn't reject something it arguably should have.
    """
    return (
        request.generation_strategy in _ADVERSARIAL_LIKE_STRATEGIES
        and 200 <= response.status_code < 300
    )


def check_verbose_error(response: Response) -> bool:
    """Check whether an error response leaks more detail than a terse
    "not found"/"bad request" message would.

    Args:
        response: The observed Response.

    Returns:
        True if the response is a 4xx/5xx whose body is unusually large
        or structurally rich (many keys), suggesting a raw error dump
        rather than a sanitized client-facing message.
    """
    if not (400 <= response.status_code < 600):
        return False
    if response.body is None:
        return False
    serialized = json.dumps(response.body)
    if len(serialized) > 500:
        return True
    if isinstance(response.body, dict) and len(response.body) > 4:
        return True
    return False


def check_rate_limiting(response: Response) -> bool:
    """Check whether the response indicates the API applies rate limiting.

    Args:
        response: The observed Response.

    Returns:
        True if the response is a 429, or carries a Retry-After /
        X-RateLimit-* header.
    """
    if response.status_code == 429:
        return True
    headers_lower = {k.lower() for k in (response.headers or {})}
    return bool(headers_lower & {"retry-after", "x-ratelimit-limit", "x-ratelimit-remaining"})


def suggest_followups(request: Request, response: Response) -> list[str]:
    """Suggest follow-up mutation strategies worth trying, based on simple
    signals in this Request/Response pair.

    Args:
        request: The Request that was sent.
        response: The observed Response.

    Returns:
        A subset of the fixed follow-up vocabulary (idor, auth_bypass,
        sqli, xss, ssrf, path_traversal, jwt_manipulation, replay,
        boundary), or an empty list if nothing stood out. Deliberately
        conservative -- only fires on a concrete signal, not just "this
        operation exists".
    """
    followups: set[str] = set()
    body_text = json.dumps(response.body) if response.body is not None else ""

    # A numeric/UUID id in the URL path is the classic IDOR setup.
    if re.search(r"/\d+(/|$)", request.url) or re.search(
        r"/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(/|$)",
        request.url,
    ):
        followups.add("idor")

    if request.auth_context is None or not request.auth_context.token:
        followups.add("auth_bypass")

    if re.search(r"(?i)(sql syntax|sqlstate|ORA-\d{5})", body_text):
        followups.add("sqli")

    # Reflected input is the standard XSS smell -- a payload showing back
    # in the response body unescaped.
    if isinstance(request.body, dict):
        for value in request.body.values():
            if isinstance(value, str) and len(value) > 3 and value in body_text:
                followups.add("xss")
                break

    if any(
        isinstance(v, str) and re.match(r"^https?://", v)
        for v in (request.query_params or {}).values()
    ):
        followups.add("ssrf")

    if isinstance(request.body, dict) and any(
        isinstance(v, str) and ("../" in v or "..\\" in v) for v in request.body.values()
    ):
        followups.add("path_traversal")

    auth_token = request.auth_context.token if request.auth_context else None
    if auth_token and auth_token.count(".") == 2:  # header.payload.signature shape
        followups.add("jwt_manipulation")

    if request.method.upper() in ("POST", "PUT", "PATCH") and 200 <= response.status_code < 300:
        followups.add("replay")

    if request.generation_strategy == "grammar" and response.status_code >= 400:
        # A plain, well-formed value still got rejected -- worth probing
        # the actual boundary of what's accepted.
        followups.add("boundary")

    return sorted(followups & _FOLLOWUP_VOCAB)


def is_response_interesting(request: Request, response: Response) -> bool:
    """Cheap, LLM-free gate deciding whether a response is worth the cost
    of an LLM-based semantic-anomaly check.

    Args:
        request: The Request that was sent.
        response: The observed Response.

    Returns:
        True if the response is a 4xx/5xx, an unexpected 2xx (adversarial/
        boundary strategy that got accepted), or shows any info-disclosure
        or sensitive-field-exposure signal. False for routine, unremarkable
        2xx responses -- the overwhelming majority of traffic -- so the
        LLM is only invoked where it can plausibly add value.
    """
    if response.status_code >= 400:
        return True
    if check_unexpected_input_acceptance(request, response):
        return True
    if check_info_disclosure(response):
        return True
    if check_sensitive_field_exposure(response):
        return True
    return False


class OracleAgent(BaseAgent):
    """Runs every configured detector against a Request/Response pair.

    Attributes:
        detectors: Which detector names are enabled (from
            settings.agents.oracle.detectors).
    """

    name = "oracle"
    dependencies = ["executor"]

    def __init__(self, settings: object, llm: Optional[GroqClient] = None) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
            llm: Optional pre-constructed GroqClient for the
                semantic_anomaly detector (built from settings.llm if not
                supplied).
        """
        super().__init__(settings)
        oracle_cfg = (getattr(settings, "agents", {}) or {}).get("oracle", {}) if settings else {}
        self.detectors: list[str] = oracle_cfg.get(
            "detectors",
            [
                "schema_violation",
                "state_inconsistency",
                "idempotency",
                "auth_bypass",
                "info_disclosure",
                "sensitive_field_exposure",
                "unexpected_input_acceptance",
                "verbose_error",
                "rate_limiting",
                "semantic_anomaly",
            ],
        )
        self.llm = llm
        llm_cfg = (getattr(settings, "llm", {}) or {}) if settings else {}
        self._llm_model: str = (llm_cfg.get("models") or {}).get("light", "llama-3.1-8b-instant")
        self._last_request_response_by_op: dict[str, tuple[Request, Response]] = {}

    async def run(self, state):
        """No-op pass-through; bug evaluation happens via evaluate(),
        called by the orchestrator immediately after each ExecutorAgent.send()
        rather than as a single bulk state transformation.

        Args:
            state: The shared FuzzerState.

        Returns:
            The same FuzzerState, unmodified.
        """
        return state

    async def evaluate(self, request: Request, response: Response, op: Operation) -> list[Bug]:
        """Run all enabled detectors and return every Bug found.

        Args:
            request: The Request that was sent.
            response: The observed Response.
            op: The Operation this Request/Response pair belongs to.

        Returns:
            A list of Bug findings (may be empty). Every Bug carries a
            severity, a confidence, and any applicable suggested_followups.
        """
        bugs: list[Bug] = []
        followups = suggest_followups(request, response)

        if "schema_violation" in self.detectors:
            expected_schema = op.responses.get(str(response.status_code))
            violations = check_schema_violation(response, expected_schema)
            if violations:
                bugs.append(
                    self._make_bug(
                        "schema_violation", BugSeverity.MEDIUM, 1.0, op.op_id, request, response,
                        {"violations": violations}, followups,
                    )
                )

        if "idempotency" in self.detectors:
            previous = self._last_request_response_by_op.get(op.op_id)
            if previous is not None and check_idempotency_violation(
                op.method, previous[0], previous[1], request, response
            ):
                bugs.append(
                    self._make_bug(
                        "idempotency", BugSeverity.HIGH, 1.0, op.op_id, request, response,
                        {"previous_status": previous[1].status_code, "current_status": response.status_code},
                        followups, confirmation_tier=ConfirmationTier.CONFIRMED,
                    )
                )
        self._last_request_response_by_op[op.op_id] = (request, response)

        if "info_disclosure" in self.detectors:
            matches = check_info_disclosure(response)
            if matches:
                bugs.append(
                    self._make_bug(
                        "info_disclosure", BugSeverity.HIGH, 1.0, op.op_id, request, response,
                        {"matched_patterns": matches}, followups,
                    )
                )

        if "sensitive_field_exposure" in self.detectors:
            fields = check_sensitive_field_exposure(response)
            if fields:
                bugs.append(
                    self._make_bug(
                        "sensitive_field_exposure", BugSeverity.CRITICAL, 1.0, op.op_id, request, response,
                        {"exposed_fields": fields}, followups,
                    )
                )

        if "auth_bypass" in self.detectors and op.security:
            if check_auth_bypass(request, response):
                bugs.append(
                    self._make_bug(
                        "auth_bypass", BugSeverity.CRITICAL, 1.0, op.op_id, request, response,
                        {"note": "2xx response with no auth token on a secured operation"}, followups,
                    )
                )

        if "unexpected_input_acceptance" in self.detectors:
            if check_unexpected_input_acceptance(request, response):
                bugs.append(
                    self._make_bug(
                        "unexpected_input_acceptance", BugSeverity.MEDIUM, 1.0, op.op_id, request, response,
                        {
                            "generation_strategy": request.generation_strategy,
                            "note": "adversarial/boundary input was accepted (2xx) instead of rejected",
                        },
                        followups,
                    )
                )

        if "verbose_error" in self.detectors:
            if check_verbose_error(response):
                bugs.append(
                    self._make_bug(
                        "verbose_error", BugSeverity.LOW, 1.0, op.op_id, request, response,
                        {"body_size": len(json.dumps(response.body))}, followups,
                    )
                )

        if "rate_limiting" in self.detectors:
            if check_rate_limiting(response):
                bugs.append(
                    self._make_bug(
                        "rate_limiting_observed", BugSeverity.INFO, 1.0, op.op_id, request, response,
                        {"note": "endpoint applies rate limiting"}, followups,
                    )
                )

        if "semantic_anomaly" in self.detectors and self.llm is not None:
            # Cost-minimizing gate: only spend an LLM call on responses a
            # cheap heuristic already flagged as worth a closer look.
            if is_response_interesting(request, response):
                corroborated = len(bugs) > 0  # a deterministic detector already fired on this response
                anomaly_bug = await self._check_semantic_anomaly(request, response, op, followups, corroborated)
                if anomaly_bug is not None:
                    bugs.append(anomaly_bug)

        return bugs

    async def _check_semantic_anomaly(
        self,
        request: Request,
        response: Response,
        op: Operation,
        followups: list[str],
        corroborated: bool,
    ) -> Optional[Bug]:
        """Ask the LLM whether this response looks anomalous in a way the
        deterministic detectors above wouldn't catch.

        Args:
            request: The Request that was sent.
            response: The observed Response.
            op: The Operation this pair belongs to.
            followups: Precomputed suggested_followups to attach.
            corroborated: Whether a deterministic detector already fired on
                this same response. An LLM finding with no corroborating
                deterministic signal is inherently weaker evidence -- it's
                exactly the case that produces hallucinated findings (e.g.
                flagging an ordinary "timestamp" field as a "schema
                mismatch") -- so it's tiered as HEURISTIC_OBSERVATION
                rather than STRONG_CANDIDATE.

        Returns:
            A Bug if the LLM judges this a bug, otherwise None (including
            on any LLM failure -- this detector fails closed).
        """
        try:
            raw = await self.llm.generate(
                model=self._llm_model,
                prompt=render(
                    ORACLE_ANALYSIS_PROMPT,
                    request_summary=f"{request.method} {request.url}",
                    status=response.status_code,
                    response_body_preview=json.dumps(response.body)[:1000],
                ),
                temperature=0.0,
                max_tokens=200,
            )
            parsed = extract_json(raw)
        except Exception as exc:  # noqa: BLE001 - LLM detector fails closed
            self.logger.warning("semantic_anomaly_check_failed", error=str(exc))
            return None

        if not parsed.get("is_bug"):
            return None

        severity_raw = str(parsed.get("severity", "low")).lower()
        try:
            severity = BugSeverity(severity_raw)
        except ValueError:
            severity = BugSeverity.LOW

        confidence = parsed.get("confidence")
        try:
            confidence = float(confidence) if confidence is not None else 0.7
        except (TypeError, ValueError):
            confidence = 0.7

        tier = ConfirmationTier.STRONG_CANDIDATE if corroborated else ConfirmationTier.HEURISTIC_OBSERVATION
        return self._make_bug(
            parsed.get("bug_type", "semantic_anomaly"), severity, confidence, op.op_id, request, response,
            {"llm_reason": parsed.get("reason", "")}, followups, confirmation_tier=tier,
        )

    def _make_bug(
        self,
        bug_type: str,
        severity: BugSeverity,
        confidence: float,
        op_id: str,
        request: Request,
        response: Response,
        evidence: dict,
        suggested_followups: list[str],
        confirmation_tier: ConfirmationTier = ConfirmationTier.STRONG_CANDIDATE,
    ) -> Bug:
        """Construct a Bug finding.

        Args:
            bug_type: Category string (e.g. "schema_violation").
            severity: BugSeverity classification.
            confidence: Probability in [0, 1] this is a genuine finding.
            op_id: The operation this bug was observed on.
            request: The Request involved.
            response: The Response involved.
            evidence: Free-form supporting evidence.
            suggested_followups: Mutation strategies worth trying next.
            confirmation_tier: How much evidence backs this finding (see
                ConfirmationTier). Defaults to STRONG_CANDIDATE, matching
                every deterministic detector above except idempotency
                (passes CONFIRMED explicitly) and semantic_anomaly (passes
                STRONG_CANDIDATE or HEURISTIC_OBSERVATION depending on
                corroboration).

        Returns:
            The constructed Bug. `reproducible` starts False -- only the
            orchestrator's replay-verification step sets it True (or, for
            findings like idempotency whose detection mechanism already
            required two independent live observations to agree, it's
            never set and confirmation_tier=CONFIRMED stands on its own).
        """
        return Bug(
            bug_id=str(uuid.uuid4()),
            type=bug_type,
            severity=severity,
            confidence=confidence,
            confirmation_tier=confirmation_tier,
            operation=op_id,
            request=request,
            response=response,
            evidence=evidence,
            suggested_followups=suggested_followups,
            timestamp=datetime.now(timezone.utc),
            reproducible=False,
        )