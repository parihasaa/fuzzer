"""Extracts reusable artifacts (IDs, tokens, cookies, URLs, ETags,
pagination cursors, emails) from live responses, and proposes candidate
dependency edges that no static-analysis pass predicted -- the "found a
dependency the OAS spec never mentioned" layer of discovery.

This is what makes discovery layered: Layer 0 comes entirely from the OAS
spec (DependencyAgent's five zero-request passes). Every subsequent layer
comes from artifacts extracted here being successfully reused elsewhere,
which itself produces more artifacts, which can reveal still more novel
edges -- bounded by the orchestrator's layer/budget limits.
"""

from __future__ import annotations

import random
import re
import string
import uuid
from typing import Any, Optional

import structlog

from fuzzer.agents.base import BaseAgent
from fuzzer.agents.dependency import normalized_name_similarity
from fuzzer.models import Artifact, IR, Operation, ParamLocation, Response

logger = structlog.get_logger(agent="recon")

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
_URL_RE = re.compile(r"^(https?://|/)[\w\-./%?=&:]*$")
_JWT_LIKE_RE = re.compile(r"^[\w-]+\.[\w-]+\.[\w-]+$")

_TOKEN_FIELD_HINTS = re.compile(r"(?i)(token|jwt|bearer|auth)")
_CURSOR_FIELD_HINTS = re.compile(r"(?i)(cursor|next[_-]?page|continuation|offset[_-]?token)")
_COOKIE_FIELD_HINTS = re.compile(r"(?i)cookie")
_ID_FIELD_HINTS = re.compile(r"(?i)(^id$|_id$|Id$|^uuid$)")

# Minimum length for a string to be worth treating as a token/cookie
# artifact -- short strings are far more likely to be ordinary enum-ish
# values ("active", "pending") than genuine credential material.
_MIN_TOKEN_LENGTH = 12


def _classify_scalar(field_name: str, value: Any) -> Optional[str]:
    """Classify a single scalar (name, value) pair into an artifact kind.

    Args:
        field_name: The dotted field name the value was found under (or a
            header name).
        value: The scalar value itself.

    Returns:
        One of "token", "cookie", "cursor", "id", "uuid", "email", "url",
        or None if this value isn't interesting enough to keep as an
        artifact (e.g. a plain boolean, or a short generic string).
    """
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return None

    if isinstance(value, str):
        if _COOKIE_FIELD_HINTS.search(field_name) and len(value) >= _MIN_TOKEN_LENGTH:
            return "cookie"
        if _TOKEN_FIELD_HINTS.search(field_name) and len(value) >= _MIN_TOKEN_LENGTH:
            return "token"
        if _JWT_LIKE_RE.match(value) and len(value) >= _MIN_TOKEN_LENGTH:
            return "token"
        if _CURSOR_FIELD_HINTS.search(field_name) and value:
            return "cursor"
        if _UUID_RE.match(value):
            return "uuid"
        if _EMAIL_RE.match(value):
            return "email"
        if _URL_RE.match(value) and len(value) > 3:
            return "url"
        if _ID_FIELD_HINTS.search(field_name):
            return "id"
        return None

    # Integers: only meaningful as artifacts when the field name marks
    # them as an identifier -- an arbitrary integer count/amount/price
    # field is not useful to propagate elsewhere.
    if _ID_FIELD_HINTS.search(field_name):
        return "id"
    return None


def extract_artifacts(response: Response, source_op: str) -> list[Artifact]:
    """Recursively extract every classifiable artifact from a Response.

    Args:
        response: The observed Response (body and headers both scanned).
        source_op: op_id of the operation that produced this response.

    Returns:
        A list of Artifact objects, one per classifiable scalar value
        found (deduplicated by (kind, value) within this single call).
    """
    seen: set[tuple[str, Any]] = set()
    artifacts: list[Artifact] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                _walk(value, f"{path}.{key}" if path else str(key))
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{path}[{i}]")
        else:
            kind = _classify_scalar(path.rsplit(".", 1)[-1].split("[")[0], node)
            if kind is None:
                return
            dedup_key = (kind, node)
            if dedup_key in seen:
                return
            seen.add(dedup_key)
            artifacts.append(Artifact(kind=kind, value=node, source_op=source_op, field_name=path))

    if response.body is not None:
        _walk(response.body, "")

    for header_name, header_value in (response.headers or {}).items():
        if header_name.lower() == "etag":
            artifacts.append(Artifact(kind="etag", value=header_value, source_op=source_op, field_name=header_name))
        elif header_name.lower() == "set-cookie" and len(header_value) >= _MIN_TOKEN_LENGTH:
            artifacts.append(Artifact(kind="cookie", value=header_value, source_op=source_op, field_name=header_name))

    return artifacts


# Which artifact kinds plausibly satisfy which parameter-name patterns --
# used to propose novel candidates without relying on exact name matches
# (that's static_schema_match's job already; this is deliberately looser).
_KIND_TO_PARAM_HINT = {
    "id": re.compile(r"(?i)(id|uuid)"),
    "uuid": re.compile(r"(?i)(id|uuid)"),
    "token": re.compile(r"(?i)(token|auth|bearer)"),
    "cookie": re.compile(r"(?i)cookie"),
    "cursor": re.compile(r"(?i)(cursor|page|offset|continuation)"),
    "email": re.compile(r"(?i)email"),
    "url": re.compile(r"(?i)(url|uri|link|redirect)"),
    "etag": re.compile(r"(?i)(etag|if-match|if-none-match)"),
}


def discover_novel_candidates(
    new_artifacts: list[Artifact],
    ir: IR,
    known_edge_pairs: set[tuple[str, str]],
) -> list[tuple[str, str, Artifact, str]]:
    """Propose candidate (producer_op, consumer_op, artifact, param_name)
    tuples that no static-analysis pass predicted.

    Args:
        new_artifacts: Newly extracted artifacts to check for novel reuse
            opportunities.
        ir: The parsed IR (every operation's parameters are scanned as
            potential consumers).
        known_edge_pairs: Every (from_op, to_op) pair already known to the
            dependency graph (from any discovery method, static or
            runtime) -- candidates matching an already-known pair are
            skipped, since that's not novel.

    Returns:
        A list of (producer_op, consumer_op, artifact, param_name) tuples
        worth actively probing to check whether the artifact is genuinely
        accepted there -- param_name is exactly which parameter on
        consumer_op looked like a plausible match, so the caller knows
        precisely which field to override when building a test request.
    """
    candidates: list[tuple[str, str, Artifact, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for artifact in new_artifacts:
        hint = _KIND_TO_PARAM_HINT.get(artifact.kind)
        if hint is None:
            continue
        for op in ir.operations:
            if op.op_id == artifact.source_op:
                continue
            pair = (artifact.source_op, op.op_id)
            if pair in known_edge_pairs or pair in seen_pairs:
                continue
            for param in op.parameters:
                if hint.search(param.name):
                    candidates.append((artifact.source_op, op.op_id, artifact, param.name))
                    seen_pairs.add(pair)
                    break

    return candidates


def generate_control_value(artifact: Artifact) -> Any:
    """Generate a plausible-but-definitely-wrong value matching an
    artifact's shape, for differential/control probing.

    Used by the orchestrator's Phase C: after a real artifact is observed
    to be accepted by some operation, a control request using this
    function's output is fired at the same field. If the control also
    succeeds, the operation isn't actually validating that field against
    the real value -- meaning either the propagation "match" wasn't a
    genuine dependency, or (more seriously) the endpoint has a missing-
    validation / IDOR-style gap, since ANY value of the right shape gets
    through.

    Args:
        artifact: The real artifact whose shape (not value) should be
            mimicked.

    Returns:
        A value of the same general shape as artifact.value, but
        guaranteed different from it.
    """
    if artifact.kind in ("id",):
        try:
            original = int(artifact.value)
            # A large, clearly-different offset -- negative if the
            # original was non-negative (very unlikely to collide with a
            # real id either way), positive+huge otherwise.
            return -(abs(original) + 999_999) if original >= 0 else abs(original) + 999_999
        except (TypeError, ValueError):
            return "control-" + uuid.uuid4().hex[:12]

    if artifact.kind == "uuid":
        return str(uuid.uuid4())

    if artifact.kind in ("token", "cookie", "etag"):
        # Same rough length as the real value, but random -- structurally
        # plausible, guaranteed different.
        length = max(len(str(artifact.value)), 16)
        return "".join(random.choices(string.ascii_letters + string.digits, k=length))

    if artifact.kind == "email":
        return f"control-{uuid.uuid4().hex[:8]}@example-control.test"

    if artifact.kind == "url":
        return "https://control-" + uuid.uuid4().hex[:8] + ".example-control.test/x"

    if artifact.kind == "cursor":
        return "control-" + uuid.uuid4().hex[:16]

    return "control-" + uuid.uuid4().hex[:12]


class ReconAgent(BaseAgent):
    """Owns artifact extraction and novel-dependency-candidate discovery.

    Attributes:
        None beyond the base agent's settings/logger -- this agent is
        stateless between calls; all accumulated state (artifacts,
        confirmed edges) lives on FuzzerState, per the Agent Interface
        Contract.
    """

    name = "recon"
    dependencies = ["executor"]

    async def run(self, state):
        """No-op pass-through; extraction/discovery happen via
        extract_artifacts()/discover_novel_candidates() (module-level
        functions), called directly by the orchestrator's Phase B/C loops
        immediately after each ExecutorAgent.send(), not as a bulk state
        transformation.

        Args:
            state: The shared FuzzerState.

        Returns:
            The same FuzzerState, unmodified.
        """
        return state