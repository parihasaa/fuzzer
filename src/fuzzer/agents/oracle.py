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

import base64
import hashlib
import hmac
import json
import re
import uuid
from urllib.parse import urlparse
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

    Two independent sources of false positives, common on any third-party
    or community-maintained spec (the OpenAPI document was never fully
    accurate to begin with, not that the API changed), are deliberately
    NOT flagged here:

    1. A field that is `null`. OpenAPI 3.0's `nullable: true` is exactly
       what pagination cursors like "next"/"previous" use to say "no more
       pages" -- and this fuzzer's Schema model doesn't currently carry
       that keyword through from the spec at all, so there is no reliable
       way to tell a legitimately-nullable field from a genuinely wrong
       type. Treating every null as a violation produces a guaranteed
       false positive on any API with optional/nullable fields (which is
       most of them) rather than a real signal. A field that is null when
       the spec expects a non-null, non-string-shaped structure (object or
       array) is still a meaningfully different situation (code using the
       spec would crash trying to iterate it) and IS still flagged, tagged
       "unexpected_null_for_structured_type", distinctly from an ordinary
       type mismatch.
    2. A missing required field is real evidence the spec's `required`
       list doesn't match live behaviour, but says nothing about whether
       the SPEC or the API is the one that's wrong -- community specs
       commonly mark fields required that are actually conditional in
       practice (e.g. absent for certain record types). It's tagged
       "missing_required_field" so the caller can weight it separately
       from a genuine type mismatch (string vs. object, say), which has no
       such ambiguity and is real evidence either way.

    Args:
        response: The observed Response.
        expected_schema: The Schema declared for this response's status
            code in the spec, or None if the spec declares nothing for
            this status.

    Returns:
        A list of violation-description dicts, each tagged with "kind":
        "type_mismatch" (strong signal either way), "missing_required_field"
        (spec-vs-API ambiguity), or "unexpected_null_for_structured_type"
        (a null where an object/array was expected). Empty if no
        violations, or if expected_schema is None -- an undeclared status
        code is not itself a schema violation.
    """
    if expected_schema is None or response.body is None:
        return []

    violations: list[dict] = []

    def _check(value: Any, schema: Schema, path: str) -> None:
        actual_type = _type_of(value)
        if schema.type == "number" and actual_type == "integer":
            pass  # integers are valid numbers
        elif actual_type == "null":
            if schema.type in ("object", "array"):
                violations.append(
                    {
                        "path": path,
                        "expected_type": schema.type,
                        "actual_type": "null",
                        "kind": "unexpected_null_for_structured_type",
                    }
                )
            return  # null for a scalar-typed field is not flagged -- see docstring
        elif schema.type != actual_type:
            violations.append(
                {"path": path, "expected_type": schema.type, "actual_type": actual_type, "kind": "type_mismatch"}
            )
            return
        if schema.type == "object" and isinstance(value, dict):
            for required_field in schema.required_fields:
                if required_field not in value:
                    violations.append(
                        {"path": f"{path}.{required_field}", "issue": "missing_required_field", "kind": "missing_required_field"}
                    )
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


def check_excessive_data_exposure(response: Response, expected_schema: Optional[Schema]) -> list[str]:
    """Check whether a response object carries materially more top-level
    fields than the operation's own declared response schema.

    Excessive Data Exposure (OWASP API3) is "the API returned the whole
    internal object and left filtering to the client" -- a generic
    unexpected-field count, as opposed to check_sensitive_field_exposure's
    narrower "one of these specific sensitive names leaked", and
    check_mass_assignment's request-side counterpart. One extra field is
    routine API drift; this only fires once the gap is large enough that
    "the whole model was serialized, not a view of it" is the more likely
    explanation than spec staleness.

    Args:
        response: The observed Response.
        expected_schema: The Schema declared for this status code, if any
            (None means nothing to compare against -- no finding).

    Returns:
        Sorted list of undeclared top-level field names, or [] when there's
        no schema to compare against, the body isn't an object, or the
        extra-field count doesn't clear the threshold (more than 4 extra
        fields, and at least double the declared count).
    """
    if expected_schema is None or expected_schema.type != "object":
        return []
    if not isinstance(response.body, dict) or not response.body:
        return []
    declared = set(expected_schema.properties or {})
    if not declared:
        return []  # an object schema with no declared properties says nothing either way
    extra = sorted(k for k in response.body if k not in declared)
    if len(extra) > 4 and len(extra) >= len(declared):
        return extra
    return []


# -- Password reset / account-recovery weaknesses -----------------------------

# Field names that specifically indicate a reset/verification secret, as
# opposed to _SENSITIVE_FIELD_NAMES' long-lived credential/token list --
# kept separate so a reset flow's own verification code isn't silently
# caught (or missed) by the wrong detector's vocabulary.
_RESET_SECRET_FIELD_NAMES = re.compile(
    r"(?i)\b(reset_?token|reset_?code|otp|verification_?code|verify_?code|"
    r"confirmation_?code|temp_?password|temporary_?password)\b"
)


def check_reset_token_leak(response: Response) -> list[str]:
    """Check whether a password-reset/account-recovery response hands the
    client the very secret a real flow would only ever deliver out-of-band
    (email/SMS).

    Args:
        response: The observed Response from a reset/forgot-password/OTP
            operation.

    Returns:
        List of matched field names carrying a non-empty value, else [].
    """
    found: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if _RESET_SECRET_FIELD_NAMES.search(str(key)) and value not in (None, "", []):
                    found.append(str(key))
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(response.body)
    return found


def classify_user_enumeration(known_user_response: Response, unknown_user_response: Response) -> Optional[dict]:
    """Differential check: does a password-reset/login/forgot-username
    endpoint answer differently for an account that exists versus one that
    (almost certainly) doesn't?

    Args:
        known_user_response: Response for a real, known identifier.
        unknown_user_response: Response for a randomly generated,
            effectively-guaranteed-not-to-exist identifier, sent against
            the same operation with everything else held equal.

    Returns:
        Evidence dict if the two are distinguishable (different status
        code, or a differently-shaped body), else None -- a well-behaved
        recovery endpoint answers identically either way.
    """
    if known_user_response.status_code != unknown_user_response.status_code:
        return {
            "known_status": known_user_response.status_code,
            "unknown_status": unknown_user_response.status_code,
            "note": "status code alone reveals whether the account exists",
        }
    if _response_shape(known_user_response.body) != _response_shape(unknown_user_response.body):
        return {
            "known_status": known_user_response.status_code,
            "unknown_status": unknown_user_response.status_code,
            "note": "response shape differs between a known and an unknown account",
        }
    return None


# -- NoSQL injection / NoSQL-operator auth bypass ------------------------------
#
# The classic case (OWASP API-adjacent, common on Mongo-backed login
# endpoints): a JSON body field normally compared with ==, fed a query
# operator object instead of a string. If the driver evaluates the operator
# rather than treating it as an opaque value, "password": {"$ne": null}
# matches any document that merely HAS a password field -- i.e. every user.
# Like the SQLi boolean probe, this only reports when a real baseline
# (rejected) and the operator payload (accepted) are both live responses
# from this run -- never a guess from the payload alone.
NOSQLI_BYPASS_OPERATOR_PAYLOADS: tuple[dict, ...] = (
    {"$ne": None},
    {"$ne": ""},
    {"$gt": ""},
    {"$regex": ".*"},
)

# Field names worth trying an operator payload against: authentication
# material first (highest-value, cheapest to reach), then generic
# identifier/filter-shaped fields a NoSQL `find()` might pass straight
# through from a query string.
_NOSQLI_CANDIDATE_FIELD_RE = re.compile(
    r"(?i)^(password|passwd|pass|username|email|token|id|.*_id)$"
)


def nosqli_candidate_fields(body: dict) -> list[str]:
    """Which top-level string fields of a request body are worth trying a
    NoSQL operator payload against.

    Args:
        body: The original, valid request body (e.g. a login payload).

    Returns:
        Field names matching the credential/identifier vocabulary above
        and currently holding a string (so swapping in an operator object
        is a meaningful type change, not a no-op).
    """
    if not isinstance(body, dict):
        return []
    return [k for k, v in body.items() if isinstance(v, str) and _NOSQLI_CANDIDATE_FIELD_RE.match(k)]


def classify_nosqli_bypass(baseline: Response, probe: Response) -> Optional[dict]:
    """Decide whether swapping a field's value for a NoSQL operator object
    turned a rejection into a success.

    Args:
        baseline: Response to the real request (expected to be a rejection
            for a wrong-credential probe, or a normal single-record result
            for a filter-shaped field).
        probe: Response to the same request with one field replaced by a
            NOSQLI_BYPASS_OPERATOR_PAYLOADS value.

    Returns:
        Evidence dict if the baseline was rejected/empty but the operator
        payload got a 2xx with a non-empty body, else None.
    """
    baseline_rejected = not (200 <= baseline.status_code < 300) or _response_shape(baseline.body) is None
    probe_succeeded = 200 <= probe.status_code < 300 and _response_shape(probe.body) is not None
    if baseline_rejected and probe_succeeded:
        return {
            "baseline_status": baseline.status_code,
            "probe_status": probe.status_code,
            "note": (
                "A query-operator object in place of a normal string value turned a "
                "rejected request into a successful one -- the field is passed into a "
                "NoSQL query rather than compared as an opaque value."
            ),
        }
    return None


# -- JWT weaknesses -------------------------------------------------------------
#
# All of these forge a token CLIENT-SIDE and replay it -- nothing here
# calls out to a cracking service or brute-forces anything beyond a short,
# fixed wordlist. A 2xx on a forged token is unambiguous: the server must
# not actually be verifying the signature (or is verifying it with a
# secret guessable from this list), so CONFIRMED is warranted the moment
# one comes back.
COMMON_JWT_HMAC_SECRETS: tuple[str, ...] = (
    "secret", "changeme", "password", "123456", "jwtsecret", "your-256-bit-secret",
    "supersecret", "secretkey", "key", "test",
)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def decode_jwt_unverified(token: str) -> Optional[tuple[dict, dict]]:
    """Parse a JWT's header and payload WITHOUT verifying its signature.

    Args:
        token: The raw JWT string.

    Returns:
        (header, payload) dicts, or None if `token` isn't a 3-part JWT with
        JSON header/payload segments.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        header = json.loads(_b64url_decode(parts[0]))
        payload = json.loads(_b64url_decode(parts[1]))
    except Exception:  # noqa: BLE001 - any parse failure just means "not a JWT we can use"
        return None
    if not isinstance(header, dict) or not isinstance(payload, dict):
        return None
    return header, payload


def forge_jwt_alg_none(payload: dict, header_extra: Optional[dict] = None) -> str:
    """Build a token with `alg: none` and an empty signature.

    A server that honours the header's own `alg` claim instead of the
    algorithm it was configured to expect will accept this with no
    signature at all.

    Args:
        payload: The claims to carry (typically the real token's own
            claims, optionally with a privilege field bumped).
        header_extra: Extra header fields to preserve (e.g. `kid`).

    Returns:
        A `header.payload.` token (trailing dot, empty signature segment).
    """
    header = {"alg": "none", "typ": "JWT", **(header_extra or {})}
    return f"{_b64url_encode(json.dumps(header).encode())}.{_b64url_encode(json.dumps(payload).encode())}."


def forge_jwt_hs256(payload: dict, secret: str, header_extra: Optional[dict] = None) -> str:
    """Build an HS256-signed token with an attacker-chosen secret.

    Args:
        payload: The claims to carry.
        secret: The guessed signing key.
        header_extra: Extra header fields to preserve (e.g. `kid`).

    Returns:
        A full `header.payload.signature` HS256 token.
    """
    header = {"alg": "HS256", "typ": "JWT", **(header_extra or {})}
    signing_input = f"{_b64url_encode(json.dumps(header).encode())}.{_b64url_encode(json.dumps(payload).encode())}"
    sig = hmac.new(secret.encode(), signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(sig)}"


def forge_jwt_bad_signature(token: str) -> str:
    """Flip the signature segment of an otherwise-valid token to garbage,
    to check whether the server verifies it at all.

    Args:
        token: A real, valid JWT.

    Returns:
        The same header/payload with the signature segment replaced.
    """
    header_b64, payload_b64, _ = token.split(".")
    return f"{header_b64}.{payload_b64}.{_b64url_encode(b'not-a-real-signature')}"


def classify_jwt_forgery_accepted(response: Response) -> bool:
    """Whether a request carrying a forged/tampered JWT was still honoured.

    Args:
        response: The observed Response to a request using a forged token.

    Returns:
        True on 2xx (the forged token was treated as valid).
    """
    return 200 <= response.status_code < 300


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


# Same field-name list payload_gen's mass-assignment injector uses, so the
# detector recognises exactly what was (possibly) planted -- but it also
# fires on any of these names the person's own payload happened to include,
# since the point is "was this accepted", not "did we put it there".
_PRIVILEGE_FIELD_RE = re.compile(
    r"(?i)^(is[_-]?admin|admin|is[_-]?superuser|super[_-]?user|role|roles|"
    r"permissions?|privileges?|account[_-]?type|"
    # Business-logic-privileged fields: a client that can set its own
    # price/balance/refund amount, or flip an internal/moderation flag on
    # its own content, is a mass-assignment bug just as much as a client
    # that can grant itself admin -- the crAPI-style "update_order"/
    # "update_profile_video" case this list is tuned for.
    r"price|unit[_-]?price|amount|refund[_-]?amount|balance|credit[_-]?balance|"
    r"discount|coupon[_-]?value|cost|total|qty|quantity|item[_-]?count|"
    r"is[_-]?private|is[_-]?internal|internal|is[_-]?flagged|flagged|"
    r"is[_-]?verified|verified|video[_-]?url|video[_-]?id|processed|"
    r"status|approved|is[_-]?approved)$"
)

# Loopback/link-local/metadata-service hosts a server should never fetch on
# the caller's behalf -- the classic SSRF canary targets.
_SSRF_HOST_RE = re.compile(
    r"(?i)^(localhost|127\.0\.0\.1|0\.0\.0\.0|169\.254\.169\.254|\[::1\]|"
    r"metadata\.google\.internal)$"
)
_URL_LIKE_FIELD_RE = re.compile(r"(?i)(url|uri|link|webhook|callback|redirect|image|avatar|thumbnail)")


_PRIVILEGE_FIELD_PLANT_VALUES: tuple[tuple["re.Pattern[str]", Any], ...] = (
    # Checked in order; first match wins. Each value is chosen to be
    # unambiguously attacker-controlled and easy to recognise in a
    # follow-up read -- a price of 0.01, not some value that could
    # plausibly already be correct.
    (re.compile(r"(?i)(is[_-]?admin|admin|is[_-]?superuser|super[_-]?user)"), True),
    (re.compile(r"(?i)(role|roles|account[_-]?type)"), "admin"),
    (re.compile(r"(?i)(permissions?|privileges?)"), ["admin"]),
    (re.compile(r"(?i)(unit[_-]?price|^price$)"), 0.01),
    (re.compile(r"(?i)(refund[_-]?amount|amount)"), 999999),
    (re.compile(r"(?i)(balance|credit[_-]?balance)"), 999999.99),
    (re.compile(r"(?i)(discount|coupon[_-]?value)"), 100),
    (re.compile(r"(?i)(cost|total)"), 0.01),
    # Quantity manipulation is a distinct business-logic vector from price
    # itself -- a 0 or negative quantity can mean "free items" or "refund
    # yourself" on a server that computes total = price * quantity without
    # bounds-checking the latter. Different field, same family as price.
    (re.compile(r"(?i)(^qty$|^quantity$|item[_-]?count)"), 0),
    (re.compile(r"(?i)(is[_-]?private|is[_-]?internal|^internal$|is[_-]?flagged|^flagged$)"), False),
    (re.compile(r"(?i)(is[_-]?verified|^verified$|is[_-]?approved|^approved$)"), True),
    (re.compile(r"(?i)(video[_-]?url)"), "https://attacker.example/planted.mp4"),
    (re.compile(r"(?i)(video[_-]?id)"), "00000000-0000-0000-0000-000000000000"),
    (re.compile(r"(?i)^processed$"), True),
    (re.compile(r"(?i)^status$"), "approved"),
)


def privilege_plant_value(field_name: str) -> Optional[Any]:
    """What attacker-controlled value to plant for a given privileged
    field name, for the ACTIVE mass-assignment pass (as opposed to
    check_mass_assignment, which only reacts to whatever payload_gen
    already happened to send).

    Args:
        field_name: A field name matching _PRIVILEGE_FIELD_RE.

    Returns:
        A plausible, unambiguous attacker value, or None if `field_name`
        doesn't match any known category (shouldn't happen if the caller
        already filtered with _PRIVILEGE_FIELD_RE, but kept defensive).
    """
    for pattern, value in _PRIVILEGE_FIELD_PLANT_VALUES:
        if pattern.search(field_name):
            return value
    return None


def privileged_candidate_fields(op: Operation) -> list[str]:
    """Which privileged field names are worth actively planting on a
    write operation -- both fields the schema already DECLARES (the
    realistic crAPI-style case: `price` is a legitimate, documented field
    on an order, but the server is supposed to ignore a client-supplied
    value for it on update) and a short curated list of commonly-seen
    names worth trying even when undeclared (the classic "isAdmin" case).

    Args:
        op: The write Operation to plant into.

    Returns:
        Field names to try, declared-and-matching first (most likely to
        actually be accepted by the body validator, since they're already
        legitimate fields), then undeclared high-value guesses.
    """
    declared: set[str] = set()
    if op.request_body is not None and op.request_body.type == "object":
        declared = set(op.request_body.properties or {})
    declared_hits = [f for f in declared if _PRIVILEGE_FIELD_RE.match(f)]
    # A short, high-value guess list for fields the schema never mentions
    # at all -- kept deliberately small (unlike the full _PRIVILEGE_FIELD_RE
    # vocabulary) since each guess costs a real request and most won't be
    # accepted by a body validator that rejects unknown fields outright.
    undeclared_guesses = [f for f in ("isAdmin", "is_admin", "role", "price", "balance") if f not in declared]
    return declared_hits + undeclared_guesses


def _undeclared_object_fields(body: Any, declared: set[str]) -> dict[str, Any]:
    """Top-level body keys not in `declared` (only meaningful for dict bodies)."""
    if not isinstance(body, dict):
        return {}
    return {k: v for k, v in body.items() if k not in declared}


def check_mass_assignment(request: Request, response: Response, op: Operation) -> Optional[dict]:
    """Check whether a privileged field the schema never declared was
    accepted and appears to have taken effect.

    Per ScanREST's (Thilagam et al. 2026) mass-assignment mutation: send an
    attribute like "isAdmin" alongside a normal create/update body and see
    whether the API's binder picked it up rather than ignoring it. A bare
    2xx isn't enough evidence on its own -- plenty of APIs accept unknown
    fields and silently drop them, which is correct behaviour, not a bug --
    so this only fires when the response body itself still carries the
    field (echoed back, typically because an ORM auto-bound it onto the
    model that was then serialized in the reply).

    Args:
        request: The Request that was sent.
        response: The observed Response.
        op: The Operation (used to read the declared request-body schema).

    Returns:
        Evidence dict naming the field and value if mass assignment looks
        real, else None.
    """
    if not (200 <= response.status_code < 300) or not isinstance(request.body, dict):
        return None
    declared: set[str] = set()
    if op.request_body is not None and op.request_body.type == "object":
        declared = set(op.request_body.properties or {})
    planted = {
        k: v for k, v in _undeclared_object_fields(request.body, declared).items()
        if _PRIVILEGE_FIELD_RE.match(k)
    }
    if not planted or not isinstance(response.body, dict):
        return None
    for field, sent_value in planted.items():
        if field in response.body and response.body[field] == sent_value:
            return {"field": field, "value": sent_value}
    return None


def classify_mass_assignment_persisted(
    planted_field: str, planted_value: Any, pre_body: Any, post_body: Any
) -> Optional[dict]:
    """Decide whether a planted privileged field actually took effect
    server-side, not just in the write response's own echo.

    A write endpoint echoing back the exact body it was sent (including an
    unrecognised field) is weak evidence on its own -- some frameworks
    reflect the request before validation has even run. This is the real
    test: a FRESH, independent read of the resource (not the write
    response) shows the planted value in place of whatever it held before.

    Args:
        planted_field: The privileged field name that was sent.
        planted_value: The value that was sent for it.
        pre_body: The resource's body from BEFORE the write (a GET taken
            beforehand), or None if unavailable.
        post_body: The resource's body from a GET taken AFTER the write.

    Returns:
        Evidence dict if post_body now carries planted_value for that
        field and pre_body didn't already (so the write is what changed
        it), else None.
    """
    if not isinstance(post_body, dict) or planted_field not in post_body:
        return None
    if post_body[planted_field] != planted_value:
        return None
    if isinstance(pre_body, dict) and pre_body.get(planted_field) == planted_value:
        return None  # already had that value beforehand -- the write proved nothing
    return {
        "field": planted_field,
        "value": planted_value,
        "pre_value": pre_body.get(planted_field) if isinstance(pre_body, dict) else None,
        "note": (
            "A fresh, independent read of the resource after the write confirms the "
            "planted privileged field's value actually persisted server-side -- not just "
            "echoed back in the write's own response."
        ),
    }


def check_ssrf_acceptance(request: Request, response: Response) -> Optional[dict]:
    """Check whether a request naming an internal/loopback/metadata host in
    a URL-shaped field got past validation instead of being rejected.

    This only flags that the host-shaped input wasn't rejected outright
    (status, not a confirmed out-of-band fetch) -- a true SSRF still needs
    the suggested `ssrf` followup (an out-of-band canary) to confirm the
    server actually dereferenced it. Scans both query parameters and
    top-level body fields whose name looks URL-like.

    Args:
        request: The Request that was sent.
        response: The observed Response.

    Returns:
        Evidence dict naming the field and host if an internal-looking
        host was accepted (2xx) or, more tellingly, produced a distinct
        5xx (the server tried to reach it and failed) rather than the
        400/422 a validated field should get, else None.
    """
    candidates: dict[str, str] = {}
    for name, value in (request.query_params or {}).items():
        if isinstance(value, str) and _URL_LIKE_FIELD_RE.search(name):
            candidates[name] = value
    if isinstance(request.body, dict):
        for name, value in request.body.items():
            if isinstance(value, str) and _URL_LIKE_FIELD_RE.search(name):
                candidates[name] = value

    for field, value in candidates.items():
        try:
            host = urlparse(value).hostname or ""
        except ValueError:
            continue
        if not host or not _SSRF_HOST_RE.match(host):
            continue
        if 200 <= response.status_code < 300 or response.status_code >= 500:
            return {"field": field, "host": host, "status": response.status_code}
    return None


# -- SQL injection verification -----------------------------------------------
#
# check_info_disclosure() below already catches the LOUD case (a DB error
# message leaking into the response), via _INFO_PATTERNS' "sql_error"
# category. The functions here catch the QUIET case -- an injected boolean
# condition changing which rows a query matches, with no error at all --
# using the same "two live comparisons, not a string-match guess" approach
# already used for differential_validation_gap and BOLA: a finding is only
# reported when the server's own behaviour, across real requests, cannot be
# explained any other way.

# Neither payload is a value that could plausibly exist in the target data,
# so any divergence in how they're treated can only be explained by the
# injected SQL logic actually executing server-side.
SQLI_TRUE_PAYLOADS = ("' OR '1'='1", "' OR 1=1-- -", '" OR "1"="1')
SQLI_FALSE_PAYLOADS = ("' AND '1'='2", "' AND 1=2-- -", '" AND "1"="2')

# Kept intentionally small and generic (no engine-fingerprinting): one
# single-quote and one double-quote variant for each of the three most
# common engines. A short delay (3s) keeps each attempt's cost bounded;
# TIME_BASED_SQLI_THRESHOLD_SECONDS below is set well under it so ordinary
# network jitter doesn't produce a false positive.
TIME_BASED_SQLI_DELAY_SECONDS = 3
TIME_BASED_SQLI_PAYLOADS = (
    f"' OR SLEEP({TIME_BASED_SQLI_DELAY_SECONDS})-- -",
    f"\" OR SLEEP({TIME_BASED_SQLI_DELAY_SECONDS})-- -",
    f"'; SELECT pg_sleep({TIME_BASED_SQLI_DELAY_SECONDS})-- -",
    f"' OR pg_sleep({TIME_BASED_SQLI_DELAY_SECONDS})-- -",
)
TIME_BASED_SQLI_THRESHOLD_SECONDS = 2.0


def _response_shape(body: Any) -> Optional[tuple]:
    """A cheap structural fingerprint of a response body, for comparison.

    Args:
        body: A parsed response body.

    Returns:
        ("dict", sorted top-level keys) for an object, ("list", length
        bucket) for an array (bucketed so e.g. 3 vs 4 rows still counts as
        "similar", but 0 vs any is not), ("scalar", type name) for
        anything else, or None if body is None/empty.
    """
    if body is None or body == "" or body == [] or body == {}:
        return None
    if isinstance(body, dict):
        return ("dict", tuple(sorted(body.keys())))
    if isinstance(body, list):
        return ("list", "empty" if len(body) == 0 else "nonempty")
    return ("scalar", type(body).__name__)


def classify_sqli_boolean_probe(
    baseline: Response, true_response: Response, false_response: Response
) -> Optional[dict]:
    """Decide whether a TRUE/FALSE payload pair demonstrates boolean-based SQLi.

    The signature required: the FALSE payload (a condition that can never
    match any real row) is treated as "not found" -- same as any other
    nonexistent value would be -- while the TRUE payload (a condition that
    always matches) is treated as a SUCCESSFUL lookup, structurally similar
    to the real baseline response. Neither payload is a value that could
    exist in the real data, so an API that simply looks up the literal
    string would 404 (or equivalent) on BOTH; only one that concatenates
    the value into a WHERE clause would tell them apart this way.

    Args:
        baseline: Response to the real, known-good value (establishes what
            "found" looks like for this operation).
        true_response: Response to a SQLI_TRUE_PAYLOADS value in the same
            field.
        false_response: Response to a SQLI_FALSE_PAYLOADS value in the same
            field.

    Returns:
        Evidence dict if the pattern holds, else None (including when the
        baseline itself wasn't a success -- nothing to compare against).
    """
    if not (200 <= baseline.status_code < 300):
        return None
    baseline_shape = _response_shape(baseline.body)
    if baseline_shape is None:
        return None  # a 2xx with an empty body gives nothing to compare

    false_looks_like_not_found = not (200 <= false_response.status_code < 300) or (
        _response_shape(false_response.body) is None
    )
    true_looks_like_found = (
        200 <= true_response.status_code < 300 and _response_shape(true_response.body) == baseline_shape
    )

    if false_looks_like_not_found and true_looks_like_found:
        return {
            "baseline_status": baseline.status_code,
            "true_payload_status": true_response.status_code,
            "false_payload_status": false_response.status_code,
            "note": (
                "An always-true condition was treated as a successful lookup (matching the "
                "real baseline's response shape) while an always-false condition was treated "
                "as not-found -- neither payload is a real value, so the injected boolean "
                "logic must be executing in a server-side query."
            ),
        }
    return None


def classify_time_based_sqli(
    baseline_latency_ms: float,
    probe_latency_ms: float,
    threshold_seconds: float = TIME_BASED_SQLI_THRESHOLD_SECONDS,
) -> bool:
    """Whether a delay-payload response took meaningfully longer than normal.

    Args:
        baseline_latency_ms: Latency of a normal request to the same
            operation.
        probe_latency_ms: Latency of the request carrying a SLEEP-style
            payload.
        threshold_seconds: Minimum extra delay to count as significant.
            Default is well under TIME_BASED_SQLI_DELAY_SECONDS so ordinary
            jitter doesn't cross it, but short of the full delay so a
            partially-throttled sleep still registers.

    Returns:
        True if probe_latency_ms exceeds baseline_latency_ms by at least
        threshold_seconds.
    """
    return (probe_latency_ms - baseline_latency_ms) / 1000.0 >= threshold_seconds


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
                "mass_assignment",
                "ssrf",
                "excessive_data_exposure",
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
                kinds = {v.get("kind") for v in violations}
                if "type_mismatch" in kinds or "unexpected_null_for_structured_type" in kinds:
                    # A real, unambiguous shape mismatch (whichever side is
                    # wrong, the data and the contract genuinely disagree).
                    severity, confidence = BugSeverity.MEDIUM, 1.0
                else:
                    # Only missing_required_field present: equally likely to
                    # be the spec's required list being wrong as the API's
                    # data being wrong -- real to report, but not strong
                    # enough evidence to rank alongside a genuine mismatch.
                    severity, confidence = BugSeverity.LOW, 0.5
                bugs.append(
                    self._make_bug(
                        "schema_violation", severity, confidence, op.op_id, request, response,
                        {"violations": violations}, followups,
                        confirmation_tier=(
                            ConfirmationTier.STRONG_CANDIDATE if severity is BugSeverity.LOW else ConfirmationTier.CONFIRMED
                        ),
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

        if "mass_assignment" in self.detectors:
            planted = check_mass_assignment(request, response, op)
            if planted is not None:
                bugs.append(
                    self._make_bug(
                        "mass_assignment", BugSeverity.HIGH, 0.9, op.op_id, request, response,
                        {
                            **planted,
                            "note": "an undeclared privileged field was accepted and echoed back",
                        },
                        sorted(set(followups) | {"idor"}),
                        confirmation_tier=ConfirmationTier.STRONG_CANDIDATE,
                    )
                )

        if "ssrf" in self.detectors:
            ssrf_evidence = check_ssrf_acceptance(request, response)
            if ssrf_evidence is not None:
                bugs.append(
                    self._make_bug(
                        "ssrf", BugSeverity.HIGH, 0.6, op.op_id, request, response,
                        {
                            **ssrf_evidence,
                            "note": "an internal/loopback/metadata host was accepted or caused a 5xx",
                        },
                        sorted(set(followups) | {"ssrf"}),
                        confirmation_tier=ConfirmationTier.HEURISTIC_OBSERVATION,
                    )
                )

        if "excessive_data_exposure" in self.detectors:
            expected_schema = op.responses.get(str(response.status_code))
            extra_fields = check_excessive_data_exposure(response, expected_schema)
            if extra_fields:
                bugs.append(
                    self._make_bug(
                        "excessive_data_exposure", BugSeverity.MEDIUM, 0.6, op.op_id, request, response,
                        {
                            "undeclared_fields": extra_fields,
                            "note": (
                                "response object carries far more fields than the operation's own "
                                "declared schema -- looks like the whole internal model was serialized "
                                "rather than a filtered view"
                            ),
                        },
                        followups,
                        confirmation_tier=ConfirmationTier.STRONG_CANDIDATE,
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