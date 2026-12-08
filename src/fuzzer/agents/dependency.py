"""Runs five zero-request dependency-discovery passes concurrently (static
schema matching, semantic-class matching, LLM inference, path-hierarchy
matching, and example mining), merges overlapping candidate edges via a
noisy-OR combination, and persists the result to Neo4j.

Also exposes mine_response(), used by the orchestrator's probing loop to
promote candidate edges to RUNTIME_CONFIRMED once a live response actually
demonstrates the dependency.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import defaultdict
from typing import Any, Optional

import anyio
import structlog

from fuzzer.agents.base import BaseAgent
from fuzzer.knowledge.neo4j_client import Neo4jClient
from fuzzer.llm.groq_client import GroqClient
from fuzzer.llm.prompts import DEPENDENCY_INFERENCE_PROMPT, extract_json, render
from fuzzer.models import (
    IR,
    DependencyEdge,
    EdgeType,
    FuzzerState,
    Operation,
    Schema,
    beta_confidence,
    beta_seed_prior,
    beta_update,
)

logger = structlog.get_logger(agent="dependency")

_TYPE_COMPAT_GROUPS = [
    {"integer", "number"},
    {"string"},
    {"boolean"},
    {"array"},
    {"object"},
]


def normalized_name_similarity(a: str, b: str) -> float:
    """Compute a normalized [0, 1] similarity score between two field names.

    Names are lowercased and common separators/suffixes are stripped
    (camelCase, snake_case, and a trailing "id"/"Id" normalization) before
    comparing with difflib's SequenceMatcher, so "petId" and "pet_id"
    score highly.

    Args:
        a: First field/parameter name.
        b: Second field/parameter name.

    Returns:
        A similarity score in [0, 1].
    """

    def _normalize(name: str) -> str:
        name = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
        return name.replace("-", "_").replace(" ", "_")

    return difflib.SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()


def types_compatible(type_a: str, type_b: str) -> bool:
    """Check whether two JSON Schema primitive types are compatible enough
    to plausibly represent the same underlying value.

    Args:
        type_a: First type string.
        type_b: Second type string.

    Returns:
        True if both types fall in the same compatibility group (e.g.
        "integer" and "number" are considered compatible).
    """
    for group in _TYPE_COMPAT_GROUPS:
        if type_a in group and type_b in group:
            return True
    return type_a == type_b


def collect_response_fields(op: Operation) -> dict[str, str]:
    """Flatten every field name appearing in an operation's response bodies.

    Args:
        op: The Operation to inspect.

    Returns:
        A dict of field_name -> JSON-schema type, aggregated across all
        declared response status codes (2xx and otherwise) and recursively
        through nested objects/arrays.
    """
    fields: dict[str, str] = {}

    def _walk(schema: Optional[Schema]) -> None:
        if schema is None:
            return
        for name, prop in schema.properties.items():
            fields[name] = prop.type
            _walk(prop)
        if schema.items is not None:
            _walk(schema.items)

    for response_schema in op.responses.values():
        _walk(response_schema)
    return fields


_BARE_ID_FIELD = re.compile(r"(?i)^(id|ids|uuid)$")


def _producer_resource_noun(op: Operation) -> Optional[str]:
    # Lazy import: fuzzer.agents.flow imports from this module (via recon),
    # so importing it at module scope here would be circular.
    from fuzzer.agents.flow import singular

    """Which resource an operation's own bare "id" field most likely names.

    Used only to disambiguate a BARE "id"/"ids" response field (e.g.
    "albums[].id"), whose name alone carries no resource information. A
    qualified field ("albumId") is unaffected -- its name similarity to the
    target parameter already encodes the resource.

    Args:
        op: The producing Operation.

    Returns:
        The singular resource noun of the operation's last literal path
        segment (e.g. "/albums" -> "album", "/search" -> None: a listing
        endpoint whose resource isn't named in its own path).
    """
    segments = [s for s in op.path.split("/") if s and not s.startswith("{")]
    if not segments:
        return None
    return singular(segments[-1])  # noqa: uses the singular imported above


def static_schema_match(ir: IR) -> list[DependencyEdge]:
    """Section 7.1: match operation A's response fields against operation
    B's parameters by name similarity + type compatibility.

    Resource-scoped (per ScanREST, Thilagam et al. 2026): when both the
    producer field and the consumer parameter look id-shaped (bare
    "id"/"ids"/"uuid", or qualified like "albumId"), the match is also
    required to name the same resource, UNLESS the two names are an exact
    match -- an identical qualified name ("albumId" == "albumId") is kept
    as before, since the name itself already encodes the resource; a bare
    "id" is gated on the producer's own path (its name alone carries no
    resource information); a qualified-but-not-identical pair ("ownerId" ~
    "ownedId") is gated on the suffix each name implies. Without this, a
    generic id-shaped field matches every other id-shaped field by name
    alone, which is what produced thousands of near-meaningless edges (and
    buried the small number of genuine ones) on larger APIs.

    Args:
        ir: The parsed Intermediate Representation.

    Returns:
        A list of candidate DependencyEdge objects (edge_type=STATIC_SCHEMA).
    """
    from fuzzer.agents.flow import param_noun  # lazy: see _producer_resource_noun

    edges: list[DependencyEdge] = []
    for op_a in ir.operations:
        produced = collect_response_fields(op_a)
        producer_noun = _producer_resource_noun(op_a)
        for op_b in ir.operations:
            if op_a.op_id == op_b.op_id:
                continue
            for param in op_b.parameters:
                # param_noun() also handles qualified names ("ownerId" ->
                # "owner") via suffix-stripping alone, with no path lookup --
                # op_b is passed only to satisfy the signature; it's unused
                # on this branch. None means "not id-shaped at all" (e.g. "name").
                consumer_noun = param_noun(op_b, param.name)
                consumer_is_bare = bool(_BARE_ID_FIELD.match(param.name))
                for prod_name, prod_type in produced.items():
                    name_sim = normalized_name_similarity(prod_name, param.name)
                    prod_is_bare = bool(_BARE_ID_FIELD.match(prod_name))
                    producer_field_noun = param_noun(op_a, prod_name)
                    if producer_field_noun is not None and consumer_noun is not None:
                        # The exact-name exemption ("albumId" == "albumId"
                        # skips the noun check) applies ONLY when BOTH sides
                        # are qualified names. A bare "id" is identical to
                        # another bare "id" in EVERY API that has more than
                        # one resource -- name_sim == 1.0 there is the
                        # default case, not special evidence, so bare fields
                        # are always gated regardless of name_sim.
                        exact_qualified_match = not prod_is_bare and not consumer_is_bare and name_sim >= 0.999
                        if not exact_qualified_match:
                            effective_noun = producer_noun if prod_is_bare else producer_field_noun
                            if effective_noun is None or effective_noun != consumer_noun:
                                continue
                    type_match = types_compatible(prod_type, param.schema_.type)
                    if name_sim >= 0.8 and type_match:
                        conf = 0.5 * name_sim + 0.5
                        edges.append(
                            DependencyEdge(
                                from_op=op_a.op_id,
                                to_op=op_b.op_id,
                                edge_type=EdgeType.STATIC_SCHEMA,
                                confidence=conf,
                                evidence={"field": prod_name, "param": param.name},
                                discovery_method="static_schema",
                            )
                        )
    return edges


_AUTH_OP_RE = re.compile(r"(?i)(log[\s_-]?in|authenticate|token|session)")
_SIGNUP_OP_RE = re.compile(r"(?i)(sign[\s_-]?up|register(?!ed)|create[\s_-]?account)")


def _is_auth_op(op: Operation) -> bool:
    """Heuristic: does this operation look like it issues credentials?

    Matches the operation's op_id and path against auth-ish keywords
    (login, authenticate, token, session). Deliberately keyword-based, like
    ScanREST's logical-dependency analyzer -- precise auth detection would
    need runtime response inspection, which belongs in Phase B/C, not this
    zero-request static pass.
    """
    return bool(_AUTH_OP_RE.search(op.op_id) or _AUTH_OP_RE.search(op.path))


def _is_signup_op(op: Operation) -> bool:
    """Heuristic: does this operation look like account registration?"""
    return bool(_SIGNUP_OP_RE.search(op.op_id) or _SIGNUP_OP_RE.search(op.path))


# Broader than _AUTH_OP_RE/_SIGNUP_OP_RE: every operation class where an
# attacker benefits from being able to try many values quickly (credential
# guessing, OTP/verification-code brute-forcing, password-reset abuse) --
# used to pick rate-limiting verification targets, not to predict a
# dependency, so it's kept separate from the two above rather than widening
# them and changing what they mean for edge inference.
_RATE_LIMIT_SENSITIVE_RE = re.compile(
    r"(?i)(log[\s_-]?in|authenticate|sign[\s_-]?up|register(?!ed)|otp|"
    r"verify|verification|reset[\s_/-]?password|password[\s_/-]?reset|"
    r"forgot[\s_-]?password|confirm|activate)"
)


def is_rate_limit_sensitive_op(op: Operation) -> bool:
    """Heuristic: would an attacker want to brute-force this operation?

    Matches the operation's op_id and path against keywords covering
    login, signup, OTP/verification-code checks, and password reset --
    the operation classes where "no rate limiting" is itself the
    vulnerability (OWASP API4: Unrestricted Resource Consumption, and the
    brute-force angle of API2: Broken Authentication), independent of any
    specific target's path names.

    Args:
        op: The Operation to check.

    Returns:
        True if `op` looks like a plausible brute-force target.
    """
    return bool(_RATE_LIMIT_SENSITIVE_RE.search(op.op_id) or _RATE_LIMIT_SENSITIVE_RE.search(op.path))


def logical_dependency_match(ir: IR) -> list[DependencyEdge]:
    """Control-flow edges: who must run before whom, independent of data.

    From ScanREST (Thilagam et al. 2026): AUTHENTICATION edges order a
    login/token operation before every operation whose spec declares a
    security requirement (so request sequencing always acquires
    credentials first); WORKFLOW edges order a signup-like operation
    before a login-like one. Unlike every other pass in this module, these
    aren't data-flow guesses about shared values -- they're always full
    confidence, since getting the order wrong makes the later call
    meaningless (a 401) rather than merely untested.

    Args:
        ir: The parsed Intermediate Representation.

    Returns:
        Candidate DependencyEdge objects (edge_type in {AUTHENTICATION,
        WORKFLOW}).
    """
    edges: list[DependencyEdge] = []
    auth_ops = [op for op in ir.operations if _is_auth_op(op)]
    signup_ops = [op for op in ir.operations if _is_signup_op(op)]

    for auth_op in auth_ops:
        for op in ir.operations:
            if op.op_id == auth_op.op_id or not op.security:
                continue
            edges.append(
                DependencyEdge(
                    from_op=auth_op.op_id,
                    to_op=op.op_id,
                    edge_type=EdgeType.AUTHENTICATION,
                    confidence=0.95,
                    evidence={"reason": "auth_op_precedes_secured_op"},
                    discovery_method="logical_auth",
                )
            )
        for signup_op in signup_ops:
            if signup_op.op_id == auth_op.op_id:
                continue
            edges.append(
                DependencyEdge(
                    from_op=signup_op.op_id,
                    to_op=auth_op.op_id,
                    edge_type=EdgeType.WORKFLOW,
                    confidence=0.8,
                    evidence={"reason": "signup_precedes_login"},
                    discovery_method="logical_workflow",
                )
            )
    return edges


_SUBRESOURCE_ACTION_RE = re.compile(r"(?i)(search|login|logout|auth|token|validate|export|batch)$")


def crud_match(ir: IR) -> list[DependencyEdge]:
    """CRUD lifecycle edges: Create -> Read/Update/Delete on the same resource.

    From ScanREST (Thilagam et al. 2026): classify operations by HTTP
    method and the resource their path names, then order a POST that
    creates a resource before any GET/PUT/PATCH/DELETE on that same
    resource's id-parameterized path. Unlike static_schema_match, this
    needs no shared field name -- it fires even when the create response
    body doesn't echo an id at all, as long as the paths line up (POST
    /albums -> GET/PUT/DELETE /albums/{id}). Action-oriented POSTs (whose
    path ends in a verb like "search" or "login" rather than a collection
    name) don't create a resource and are excluded, per the paper's rule.

    Args:
        ir: The parsed Intermediate Representation.

    Returns:
        Candidate DependencyEdge objects (edge_type=CRUD).
    """
    from fuzzer.agents.flow import singular

    def _collection_noun(op: Operation) -> Optional[str]:
        segments = [s for s in op.path.split("/") if s and not s.startswith("{")]
        if not segments or _SUBRESOURCE_ACTION_RE.search(segments[-1]):
            return None
        return singular(segments[-1])

    creators = [
        (op, _collection_noun(op)) for op in ir.operations if op.method.upper() == "POST"
    ]
    creators = [(op, noun) for op, noun in creators if noun is not None]

    edges: list[DependencyEdge] = []
    for op_b in ir.operations:
        if op_b.method.upper() not in ("GET", "PUT", "PATCH", "DELETE"):
            continue
        if "{" not in op_b.path:
            continue  # needs an id placeholder to be acting on one resource
        segments = [s for s in op_b.path.split("/") if s]
        resource_segments = [s for s in segments[:-1] if not s.startswith("{")] or segments[:1]
        if not resource_segments:
            continue
        consumer_noun = singular(resource_segments[-1])
        for op_a, creator_noun in creators:
            if op_a.op_id == op_b.op_id or creator_noun != consumer_noun:
                continue
            confidence = {"GET": 0.95, "PUT": 0.85, "PATCH": 0.85, "DELETE": 0.7}[op_b.method.upper()]
            edges.append(
                DependencyEdge(
                    from_op=op_a.op_id,
                    to_op=op_b.op_id,
                    edge_type=EdgeType.CRUD,
                    confidence=confidence,
                    evidence={"resource": consumer_noun, "lifecycle": f"create_then_{op_b.method.lower()}"},
                    discovery_method="crud",
                )
            )
    return edges


def constraint_match(ir: IR) -> list[DependencyEdge]:
    """Enum-constraint edges: a producer that SETS an enum-valued field
    before a consumer that FILTERS or requires that same field.

    From ScanREST (Thilagam et al. 2026): a POST/PUT/PATCH that writes an
    enum field (e.g. {"status": "shipped"}) on some resource should run
    before a GET/DELETE on the same resource that takes a parameter with
    the same name and an overlapping enum. This isn't about value flow (an
    id) -- it's a state-transition ordering: "/orders?status=shipped" is
    only meaningful to probe once SOME order has actually been moved into
    that state, which is exactly the kind of multi-step business-logic
    precondition plain parameter-flow dependencies don't express.

    Args:
        ir: The parsed Intermediate Representation.

    Returns:
        Candidate DependencyEdge objects (edge_type=CONSTRAINT), each
        carrying the shared field name and its enum values as evidence.
    """
    writers: list[tuple[Operation, str, set[Any], Optional[str]]] = []
    for op in ir.operations:
        if op.method.upper() not in ("POST", "PUT", "PATCH") or op.request_body is None:
            continue
        if op.request_body.type != "object":
            continue
        resource = _producer_resource_noun(op)
        for name, prop in (op.request_body.properties or {}).items():
            if prop.enum:
                writers.append((op, name, set(prop.enum), resource))

    if not writers:
        return []

    edges: list[DependencyEdge] = []
    for op_b in ir.operations:
        if op_b.method.upper() not in ("GET", "DELETE"):
            continue
        consumer_resource = _producer_resource_noun(op_b)
        for param in op_b.parameters:
            if not param.schema_.enum:
                continue
            consumer_values = set(param.schema_.enum)
            for op_a, field_name, writer_values, writer_resource in writers:
                if op_a.op_id == op_b.op_id or field_name != param.name:
                    continue
                if writer_resource is None or consumer_resource is None or writer_resource != consumer_resource:
                    continue
                shared = writer_values & consumer_values
                if not shared:
                    continue
                edges.append(
                    DependencyEdge(
                        from_op=op_a.op_id,
                        to_op=op_b.op_id,
                        edge_type=EdgeType.CONSTRAINT,
                        confidence=0.7,
                        evidence={"field": field_name, "enum": sorted(shared)},
                        discovery_method="constraint",
                    )
                )
    return edges


def semantic_class_match(ir: IR, equivalence_classes: dict[str, list[str]]) -> list[DependencyEdge]:
    """Turn SemanticAgent's equivalence classes into candidate edges.

    For every pair of parameters sharing a semantic class, propose an edge
    from whichever operation looks like the producer (POST/PUT) to the
    other.

    Args:
        ir: The parsed IR.
        equivalence_classes: semantic_class -> ["op_id.param_name", ...],
            as populated by SemanticAgent.

    Returns:
        A list of candidate DependencyEdge objects (edge_type=SEMANTIC).
    """
    ops_by_id = {op.op_id: op for op in ir.operations}
    edges: list[DependencyEdge] = []
    for members in equivalence_classes.values():
        for i, key_a in enumerate(members):
            for key_b in members[i + 1 :]:
                op_id_a, param_a = key_a.split(".", 1)
                op_id_b, param_b = key_b.split(".", 1)
                if op_id_a == op_id_b:
                    continue
                op_a = ops_by_id.get(op_id_a)
                op_b = ops_by_id.get(op_id_b)
                if op_a is None or op_b is None:
                    continue
                producer, consumer = (op_a, op_b) if op_a.method in ("POST", "PUT") else (op_b, op_a)
                if producer.op_id == consumer.op_id:
                    continue
                edges.append(
                    DependencyEdge(
                        from_op=producer.op_id,
                        to_op=consumer.op_id,
                        edge_type=EdgeType.SEMANTIC,
                        confidence=0.75,
                        evidence={"param_a": param_a, "param_b": param_b},
                        discovery_method="semantic",
                    )
                )
    return edges


def path_hierarchy_match(ir: IR) -> list[DependencyEdge]:
    """Propose edges from a resource's collection-level operation to its
    item-level operations, based purely on path nesting.

    E.g. `POST /pets` -> `GET /pets/{id}`, `PUT /pets/{id}`, `DELETE
    /pets/{id}` all get an edge, since the item-level path is exactly the
    collection path plus one path-parameter segment.

    Args:
        ir: The parsed IR.

    Returns:
        A list of candidate DependencyEdge objects (edge_type=PATH_HIERARCHY).
    """
    edges: list[DependencyEdge] = []
    for op_a in ir.operations:
        if op_a.method not in ("POST",):
            continue
        collection_path = op_a.path.rstrip("/")
        for op_b in ir.operations:
            if op_a.op_id == op_b.op_id:
                continue
            item_path = op_b.path.rstrip("/")
            if item_path.startswith(collection_path + "/{") and item_path.count("/") == collection_path.count("/") + 1:
                edges.append(
                    DependencyEdge(
                        from_op=op_a.op_id,
                        to_op=op_b.op_id,
                        edge_type=EdgeType.PATH_HIERARCHY,
                        confidence=0.85,
                        evidence={"collection_path": collection_path, "item_path": item_path},
                        discovery_method="path_hierarchy",
                    )
                )
    return edges


def example_mining_match(ir: IR) -> list[DependencyEdge]:
    """Match operations whose spec-provided examples share literal values.

    Args:
        ir: The parsed IR.

    Returns:
        A list of candidate DependencyEdge objects (edge_type=EXAMPLE_MINED).
    """
    edges: list[DependencyEdge] = []
    for op_a in ir.operations:
        produced_examples: dict[str, Any] = {}
        for response_schema in op_a.responses.values():
            for name, prop in response_schema.properties.items():
                if prop.example is not None:
                    produced_examples[name] = prop.example
        if not produced_examples:
            continue
        for op_b in ir.operations:
            if op_a.op_id == op_b.op_id:
                continue
            for param in op_b.parameters:
                for example in param.examples:
                    for prod_name, prod_example in produced_examples.items():
                        if example == prod_example:
                            edges.append(
                                DependencyEdge(
                                    from_op=op_a.op_id,
                                    to_op=op_b.op_id,
                                    edge_type=EdgeType.EXAMPLE_MINED,
                                    confidence=0.95,
                                    evidence={"field": prod_name, "param": param.name, "value": example},
                                    discovery_method="example_mining",
                                )
                            )
    return edges


async def llm_inference_match(
    ir: IR, llm: Optional[GroqClient], model_name: str
) -> list[DependencyEdge]:
    """Ask the LLM to propose dependency edges directly from the operation list.

    Args:
        ir: The parsed IR.
        llm: A GroqClient instance, or None to skip this pass entirely.
        model_name: Which Ollama model tag to use.

    Returns:
        A list of candidate DependencyEdge objects (edge_type=LLM_INFERRED).
        Returns an empty list on any failure (malformed JSON, connection
        error, etc) rather than raising, since this pass is a supplement
        to the four deterministic passes, not a hard dependency.
    """
    if llm is None:
        return []
    operations_summary = [
        {
            "op_id": op.op_id,
            "method": op.method,
            "path": op.path,
            "params": [p.name for p in op.parameters],
            "produces": list(collect_response_fields(op).keys()),
        }
        for op in ir.operations
    ]
    try:
        raw = await llm.generate(
            model=model_name,
            prompt=render(DEPENDENCY_INFERENCE_PROMPT, operations_json=json.dumps(operations_summary)),
            temperature=0.0,
            max_tokens=1024,
        )
        parsed = extract_json(raw)
    except Exception as exc:  # noqa: BLE001 - LLM pass is best-effort
        logger.warning("llm_inference_match_failed", error=str(exc))
        return []

    edges: list[DependencyEdge] = []
    for raw_edge in parsed.get("edges", []):
        try:
            edges.append(
                DependencyEdge(
                    from_op=raw_edge["from_op"],
                    to_op=raw_edge["to_op"],
                    edge_type=EdgeType.LLM_INFERRED,
                    confidence=float(raw_edge.get("confidence", 0.6)),
                    evidence={"reason": raw_edge.get("reason", "")},
                    discovery_method="llm_inference",
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return edges


def merge_confidence(edge_group: list[DependencyEdge]) -> float:
    """Section 7.2: combine multiple independent confidence estimates for
    the same (from_op, to_op) pair via a noisy-OR combination.

    Args:
        edge_group: DependencyEdge objects for the same (from_op, to_op)
            pair, one per discovery method that flagged it.

    Returns:
        The combined confidence: 1 - product(1 - confidence_i).
    """
    product = 1.0
    for e in edge_group:
        product *= 1.0 - e.confidence
    return 1.0 - product


def cap_candidates_per_consumer(
    edges: list[DependencyEdge], max_per_consumer: int
) -> list[DependencyEdge]:
    """Keep only the top `max_per_consumer` static-layer candidates per consumer.

    graph_reasoner's info-gain score is (uncertainty * potential) / cost,
    where potential is literally how many unverified edges touch an
    operation -- so an operation with a dozen low-confidence static
    candidates (all pointing at the same, say, generic "id" parameter)
    looks artificially high-value and soaks up disproportionate probing
    budget, each probe only ever able to confirm or refute one candidate
    at a time anyway. Capping per consumer keeps the graph's influence on
    request count bounded without discarding real dependencies: it's
    applied to the MERGED static-layer edges, after merge_edges has
    already deduplicated and resolved same-pair/bidirectional conflicts,
    so what's left is already the single best-known edge per (from, to)
    pair -- this only trims how many DIFFERENT producers compete for one
    consumer parameter, keeping the highest-confidence ones. Runtime
    edges (RUNTIME_CONFIRMED / RUNTIME_DISCOVERED) are never capped: they
    cost nothing to keep (Phase B/C already paid the request that found
    them) and capping them would need no inference of which one to drop.

    Args:
        edges: Edges to cap (from merge_edges() -- one edge per unique
            (from_op, to_op) pair already).
        max_per_consumer: Keep at most this many per `to_op`. <= 0 disables
            capping entirely.

    Returns:
        `edges` filtered to the top `max_per_consumer` by confidence per
        consumer, runtime-verified edges always kept.
    """
    if max_per_consumer <= 0:
        return edges

    by_consumer: dict[str, list[DependencyEdge]] = {}
    for edge in edges:
        by_consumer.setdefault(edge.to_op, []).append(edge)

    kept: list[DependencyEdge] = []
    for consumer_edges in by_consumer.values():
        if len(consumer_edges) <= max_per_consumer:
            kept.extend(consumer_edges)
            continue
        verified = [e for e in consumer_edges if e.edge_type in (EdgeType.RUNTIME_CONFIRMED, EdgeType.RUNTIME_DISCOVERED)]
        rest = sorted(
            (e for e in consumer_edges if e not in verified), key=lambda e: -e.confidence
        )
        slots = max(0, max_per_consumer - len(verified))
        kept.extend(verified)
        kept.extend(rest[:slots])
    return kept


def merge_edges(all_edges: list[DependencyEdge]) -> list[DependencyEdge]:
    """Group candidate edges by (from_op, to_op) and merge each group's
    confidence via merge_confidence(), returning one edge per pair.

    Args:
        all_edges: Candidate edges from every discovery pass, possibly
            containing duplicate (from_op, to_op) pairs from different
            methods.

    Returns:
        One merged DependencyEdge per distinct (from_op, to_op) pair, with
        discovery_method set to a "+"-joined list of every contributing
        method and evidence merged from all contributing edges.
    """
    groups: dict[tuple[str, str], list[DependencyEdge]] = defaultdict(list)
    for edge in all_edges:
        groups[(edge.from_op, edge.to_op)].append(edge)

    # Priority order when a pair has edges of several types (highest first),
    # per ScanREST's dependency-priority rule: explicit control-flow edges
    # outrank data-flow guesses, which outrank the weakest heuristics.
    _TYPE_PRIORITY = {
        EdgeType.AUTHENTICATION: 0,
        EdgeType.WORKFLOW: 0,
        EdgeType.CRUD: 1,
        EdgeType.PATH_HIERARCHY: 1,
        EdgeType.EXAMPLE_MINED: 1,
        EdgeType.CONSTRAINT: 1,
        EdgeType.STATIC_SCHEMA: 2,
        EdgeType.SEMANTIC: 2,
        EdgeType.LLM_INFERRED: 3,
    }

    per_pair: dict[tuple[str, str], DependencyEdge] = {}
    for (from_op, to_op), group in groups.items():
        methods = sorted({e.discovery_method for e in group})
        combined_evidence: dict[str, Any] = {}
        for e in group:
            combined_evidence.update(e.evidence)
        merged_confidence = merge_confidence(group)
        alpha, beta = beta_seed_prior(merged_confidence)
        best_type = min(group, key=lambda e: _TYPE_PRIORITY.get(e.edge_type, 9)).edge_type
        per_pair[(from_op, to_op)] = DependencyEdge(
            from_op=from_op,
            to_op=to_op,
            edge_type=best_type,
            confidence=merged_confidence,
            alpha=alpha,
            beta=beta,
            evidence=combined_evidence,
            discovery_method="+".join(methods),
        )

    # Bidirectional resolution (ScanREST, Thilagam et al. 2026): when both
    # A->B and B->A were independently proposed -- e.g. static_schema_match
    # matching a shared id field in both directions -- only one direction is
    # a real producer/consumer relationship. Keep the higher-priority type;
    # on a tie, keep the higher-confidence direction. The loser is dropped
    # outright rather than merged, since a backwards edge would mislead both
    # Phase B's producer-first ordering and any later DAG-based sequencing.
    seen_pairs: set[frozenset[str]] = set()
    merged: list[DependencyEdge] = []
    for (from_op, to_op), edge in per_pair.items():
        if from_op == to_op:
            merged.append(edge)
            continue
        pair_key = frozenset((from_op, to_op))
        if pair_key in seen_pairs:
            continue
        reverse = per_pair.get((to_op, from_op))
        if reverse is None:
            merged.append(edge)
        else:
            fwd_rank = _TYPE_PRIORITY.get(edge.edge_type, 9)
            rev_rank = _TYPE_PRIORITY.get(reverse.edge_type, 9)
            winner = edge if (fwd_rank, -edge.confidence) <= (rev_rank, -reverse.confidence) else reverse
            merged.append(winner)
        seen_pairs.add(pair_key)
    return merged


def mine_response(
    response_body: Any,
    candidate_edges: list[DependencyEdge],
    produced_values: dict[str, Any],
    current_op: Optional[str] = None,
) -> list[DependencyEdge]:
    """Section 7.4: promote candidate edges to RUNTIME_CONFIRMED when a
    live response body actually contains a value that matches a value
    previously produced (or requested) elsewhere in the run.

    Args:
        response_body: The parsed JSON body of a live Response.
        candidate_edges: All not-yet-confirmed edges to check against.
        produced_values: A mapping of "op_id.field_name" -> concrete value,
            accumulated across the run so far (the "param_index" of the
            spec's pseudocode, simplified to direct value lookups).
        current_op: op_id that produced `response_body`. Its own entries in
            `produced_values` are ignored: a response always contains its
            own values, so counting them would "confirm" every outgoing
            edge the first time an operation is probed.

    Note:
        The orchestrator no longer relies on this function for
        confirmation (see fuzzer.agents.flow): confirmation now requires a
        producer value to be actually *used* by the consumer and accepted.
        It is kept for callers/tests that still use it, with the
        self-match and already-verified-edge bugs fixed.

    Returns:
        The subset of candidate_edges that were newly confirmed (mutated
        in place: a Beta update is applied via beta_update() -- alpha
        incremented, confidence recomputed as the new posterior mean
        rather than hard-set to 1.0 -- edge_type set to RUNTIME_CONFIRMED,
        and evidence["runtime_value"] recorded).
    """

    def _extract_leaf_values(node: Any) -> list[Any]:
        if isinstance(node, dict):
            values: list[Any] = []
            for v in node.values():
                values.extend(_extract_leaf_values(v))
            return values
        if isinstance(node, list):
            values = []
            for item in node:
                values.extend(_extract_leaf_values(item))
            return values
        return [node]

    leaf_values = set(_extract_leaf_values(response_body))
    newly_confirmed: list[DependencyEdge] = []

    matching_keys = {
        key
        for key, value in produced_values.items()
        if (isinstance(value, (str, int, float, bool)) or value is None)
        and value in leaf_values
        and (current_op is None or key.split(".", 1)[0] != current_op)
    }
    matching_ops = {key.split(".", 1)[0] for key in matching_keys}

    for edge in candidate_edges:
        if edge.confidence >= 1.0 or edge.edge_type is EdgeType.RUNTIME_CONFIRMED:
            continue
        if edge.from_op in matching_ops:
            edge.alpha, edge.beta = beta_update(edge.alpha, edge.beta, success=True)
            edge.confidence = beta_confidence(edge.alpha, edge.beta)
            edge.edge_type = EdgeType.RUNTIME_CONFIRMED
            edge.evidence["runtime_value"] = next(iter(leaf_values)) if leaf_values else None
            newly_confirmed.append(edge)
    return newly_confirmed


class DependencyAgent(BaseAgent):
    """Runs the five zero-request discovery passes and persists the merged
    dependency graph to Neo4j.

    Attributes:
        neo4j: Best-effort Neo4jClient used to persist operations/edges.
            Persistence failures (e.g. no live Neo4j instance available)
            are logged and do not abort the pipeline, since the in-memory
            graph_state summary this agent computes is still useful on its
            own for the rest of the run.
    """

    name = "dependency"
    dependencies = ["spec_parser", "semantic"]

    def __init__(
        self,
        settings: object,
        neo4j: Optional[Neo4jClient] = None,
        llm: Optional[GroqClient] = None,
    ) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
            neo4j: Optional pre-constructed Neo4jClient (built from
                settings.knowledge.neo4j if not supplied).
            llm: Optional pre-constructed GroqClient for the
                llm_inference pass (built from settings.llm if not
                supplied).
        """
        super().__init__(settings)
        self.neo4j = neo4j
        self.llm = llm
        dep_cfg = (getattr(settings, "agents", {}) or {}).get("dependency", {}) if settings else {}
        self._strategies: list[str] = dep_cfg.get(
            "strategies",
            [
                "static_schema",
                "semantic",
                "llm_inference",
                "path_hierarchy",
                "example_mining",
                "logical",
                "crud",
                "constraint",
            ],
        )
        llm_cfg = (getattr(settings, "llm", {}) or {}) if settings else {}
        self._llm_model: str = (llm_cfg.get("models") or {}).get("main", "qwen2.5-coder:7b")
        max_probing = (
            (getattr(settings, "dependency_discovery", {}) or {}).get("max_probing_requests", 100)
            if settings
            else 100
        )
        self._max_probing_requests = max_probing
        dd_cfg = (getattr(settings, "dependency_discovery", {}) or {}) if settings else {}
        self._max_candidates_per_consumer: int = int(dd_cfg.get("max_candidates_per_consumer", 6))

    async def run(self, state: FuzzerState) -> FuzzerState:
        """Run all enabled discovery passes concurrently, merge, and persist.

        Args:
            state: The shared FuzzerState (state.ir and
                state.equivalence_classes must already be set).

        Returns:
            The updated FuzzerState with a fresh `graph_state` summary.
        """
        if state.ir is None:
            return state

        results: dict[str, list[DependencyEdge]] = {}

        async def _run_static() -> None:
            results["static_schema"] = static_schema_match(state.ir)

        async def _run_semantic() -> None:
            results["semantic"] = semantic_class_match(state.ir, state.equivalence_classes)

        async def _run_path() -> None:
            results["path_hierarchy"] = path_hierarchy_match(state.ir)

        async def _run_examples() -> None:
            results["example_mining"] = example_mining_match(state.ir)

        async def _run_llm() -> None:
            results["llm_inference"] = await llm_inference_match(state.ir, self.llm, self._llm_model)

        async def _run_logical() -> None:
            results["logical"] = logical_dependency_match(state.ir)

        async def _run_crud() -> None:
            results["crud"] = crud_match(state.ir)

        async def _run_constraint() -> None:
            results["constraint"] = constraint_match(state.ir)

        pass_map = {
            "static_schema": _run_static,
            "semantic": _run_semantic,
            "path_hierarchy": _run_path,
            "example_mining": _run_examples,
            "crud": _run_crud,
            "constraint": _run_constraint,
            "llm_inference": _run_llm,
            "logical": _run_logical,
        }

        async with anyio.create_task_group() as tg:
            for strategy in self._strategies:
                runner = pass_map.get(strategy)
                if runner is not None:
                    tg.start_soon(runner)

        all_edges = [edge for edges in results.values() for edge in edges]
        merged = merge_edges(all_edges)
        merged = cap_candidates_per_consumer(merged, self._max_candidates_per_consumer)
        state.known_edge_pairs = [f"{e.from_op}->{e.to_op}" for e in merged]
        state.dependency_edges = merged

        if self.neo4j is not None:
            try:
                await self.neo4j.add_service(state.ir.service_name, state.ir.base_url)
                await self.neo4j.add_operations_batch(state.ir.operations)
                await self.neo4j.add_edges_batch(merged)
                state.graph_state = await self.neo4j.get_graph_state()
                state.graph_state.budget_remaining = self._max_probing_requests
                self.logger.info("dependency_graph_persisted", num_edges=len(merged))
                return state
            except Exception as exc:  # noqa: BLE001 - Neo4j is best-effort here
                self.logger.warning("neo4j_persist_failed", error=str(exc))

        state.graph_state = self._build_local_graph_state(state.ir, merged)
        return state

    def _build_local_graph_state(self, ir: IR, edges: list[DependencyEdge]):
        """Build a GraphState summary purely in-memory (no Neo4j needed).

        Args:
            ir: The parsed IR.
            edges: The merged edges.

        Returns:
            A GraphState reflecting the given IR/edges.
        """
        from fuzzer.models import GraphState

        edges_by_type: dict[EdgeType, int] = defaultdict(int)
        for edge in edges:
            edges_by_type[edge.edge_type] += 1
        unverified = [f"{e.from_op}->{e.to_op}" for e in edges if e.confidence < 1.0]
        return GraphState(
            num_nodes=len(ir.operations),
            num_edges=len(edges),
            edges_by_type=dict(edges_by_type),
            coverage_pct=0.0,
            budget_remaining=self._max_probing_requests,
            unverified_edges=unverified,
        )