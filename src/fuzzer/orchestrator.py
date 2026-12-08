"""Wires every agent together into the two-phase pipeline described in the
spec: a deterministic LangGraph DAG for Phase A (zero-request static
discovery: parse spec -> acquire auth -> cluster semantics -> compute
dependency graph), followed by an iterative probing loop for Phase B
onward (graph_reasoner picks an operation -> payload_gen builds a request
-> executor sends it -> oracle evaluates it -> dependency mines the
response for confirmations), which repeats until the request budget is
exhausted or nothing new is left to probe.

Phase B is deliberately implemented as a plain async while-loop rather
than additional LangGraph nodes/edges: its termination condition depends
on live runtime data (budget remaining, whether any operation still
touches an unverified edge) that isn't known until each iteration
completes, which is a poor fit for LangGraph's static edge model but a
natural fit for a simple bounded loop.
"""

from __future__ import annotations

import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, TypedDict

import structlog
from langgraph.graph import END, StateGraph

from fuzzer.agents.auth import AuthAgent
from fuzzer.agents.dependency import DependencyAgent
from fuzzer.agents.executor import ExecutorAgent
from fuzzer.agents.flow import (
    VERIFIED_EDGE_TYPES,
    FlowUse,
    ValueStore,
    all_required_ids_satisfiable,
    collect_identifier_field_names,
    has_untried_candidate,
    is_plural_id_name,
    param_noun,
    required_id_params,
    resolve_overrides,
    verified_pairs,
)
from fuzzer.agents.graph_reasoner import GraphReasonerAgent, select_next_op
from fuzzer.agents.oracle import (
    COMMON_JWT_HMAC_SECRETS,
    NOSQLI_BYPASS_OPERATOR_PAYLOADS,
    SQLI_FALSE_PAYLOADS,
    SQLI_TRUE_PAYLOADS,
    TIME_BASED_SQLI_PAYLOADS,
    TIME_BASED_SQLI_THRESHOLD_SECONDS,
    OracleAgent,
    check_auth_bypass,
    check_info_disclosure,
    check_reset_token_leak,
    check_schema_violation,
    check_sensitive_field_exposure,
    check_unexpected_input_acceptance,
    check_verbose_error,
    classify_jwt_forgery_accepted,
    classify_mass_assignment_persisted,
    classify_nosqli_bypass,
    privilege_plant_value,
    privileged_candidate_fields,
    classify_sqli_boolean_probe,
    classify_time_based_sqli,
    classify_user_enumeration,
    decode_jwt_unverified,
    forge_jwt_alg_none,
    forge_jwt_bad_signature,
    forge_jwt_hs256,
    nosqli_candidate_fields,
)
from fuzzer.agents.payload_gen import PayloadGenAgent
from fuzzer.agents.recon import ReconAgent, discover_novel_candidates, extract_artifacts, generate_control_value
from fuzzer.agents.semantic import SemanticAgent
from fuzzer.agents.spec_parser import SpecParserAgent
from fuzzer.knowledge.neo4j_client import Neo4jClient
from fuzzer.knowledge.qdrant_client import QdrantClient
from fuzzer.llm.groq_client import GroqClient
from fuzzer.models import (
    Artifact,
    AuthContext,
    AuthScheme,
    Bug,
    BugSeverity,
    ConfirmationTier,
    DependencyEdge,
    EdgeType,
    FuzzerState,
    ParamLocation,
    Request,
    RequestLogEntry,
    beta_confidence,
    beta_seed_prior,
    beta_update,
    severity_at_least,
)

logger = structlog.get_logger(component="orchestrator")


class _GraphState(TypedDict, total=False):
    """LangGraph's node-facing state schema.

    LangGraph nodes exchange plain dicts; this TypedDict is the channel
    schema, with a single key holding the actual FuzzerState so every node
    can operate on the real pydantic model rather than reimplementing
    field-by-field merge semantics.
    """

    fuzzer_state: FuzzerState


def _wrap(agent: Any):
    """Wrap an agent's run_with_logging() as a LangGraph node function.

    Args:
        agent: Any BaseAgent instance.

    Returns:
        An async function suitable for StateGraph.add_node(), which pulls
        the FuzzerState out of the channel dict, runs the agent, and puts
        the (possibly updated) FuzzerState back.
    """

    async def _node(state: _GraphState) -> _GraphState:
        updated = await agent.run_with_logging(state["fuzzer_state"])
        return {"fuzzer_state": updated}

    return _node


class FuzzerAgents(TypedDict):
    """Handles to every constructed agent, returned alongside the compiled
    graph so run_fuzzer() can drive Phase B's probing loop directly.
    """

    spec_parser: SpecParserAgent
    auth: AuthAgent
    executor: ExecutorAgent
    payload_gen: PayloadGenAgent
    semantic: SemanticAgent
    dependency: DependencyAgent
    oracle: OracleAgent
    graph_reasoner: GraphReasonerAgent
    recon: ReconAgent


def build_graph(settings: Any, source: str) -> tuple[Any, FuzzerAgents]:
    """Construct every agent and compile the Phase A LangGraph DAG.

    Args:
        settings: The application Settings (see fuzzer.config.Settings).
        source: URL or local file path to the target's OpenAPI spec.

    Returns:
        A (compiled_graph, agents) tuple. compiled_graph runs Phase A
        (spec_parser -> auth -> semantic -> dependency) when invoked with
        an initial FuzzerState; agents holds every constructed agent
        (including those, like executor/payload_gen/oracle/graph_reasoner,
        that Phase A's DAG doesn't itself invoke) for use in Phase B.
    """
    llm_cfg = (getattr(settings, "llm", {}) or {}) if settings else {}
    knowledge_cfg = (getattr(settings, "knowledge", {}) or {}) if settings else {}

    groq_api_key = llm_cfg.get("api_key", "")
    groq = GroqClient(api_key=groq_api_key)

    neo4j_cfg = knowledge_cfg.get("neo4j", {})
    neo4j: Optional[Neo4jClient] = None
    if neo4j_cfg.get("uri"):
        try:
            neo4j = Neo4jClient(
                uri=neo4j_cfg["uri"],
                user=neo4j_cfg.get("user", "neo4j"),
                password=neo4j_cfg.get("password", ""),
                database=neo4j_cfg.get("database") or None,
            )
        except Exception as exc:  # noqa: BLE001 - Neo4j is optional infra
            logger.warning("neo4j_client_construction_failed", error=str(exc))

    qdrant_cfg = knowledge_cfg.get("qdrant", {})
    qdrant: Optional[QdrantClient] = None
    if qdrant_cfg.get("url") or qdrant_cfg.get("host"):
        try:
            qdrant = QdrantClient(
                collection=qdrant_cfg.get("collection_name", "fuzzer_embeddings"),
                dim=qdrant_cfg.get("vector_size", 384),
                url=qdrant_cfg.get("url") or None,
                api_key=qdrant_cfg.get("api_key") or None,
                host=qdrant_cfg.get("host") or None,
                port=qdrant_cfg.get("port", 6333),
            )
        except Exception as exc:  # noqa: BLE001 - Qdrant is optional infra
            logger.warning("qdrant_client_construction_failed", error=str(exc))

    spec_parser = SpecParserAgent(settings, source=source)
    auth = AuthAgent(settings)
    semantic = SemanticAgent(settings, qdrant=qdrant, llm=groq)
    dependency = DependencyAgent(settings, neo4j=neo4j, llm=groq)
    graph_reasoner = GraphReasonerAgent(settings)
    payload_gen = PayloadGenAgent(settings)
    oracle = OracleAgent(settings, llm=groq)
    recon = ReconAgent(settings)

    # ExecutorAgent's 401-handling is wired back to AuthAgent via a plain
    # callable (not a direct agent-to-agent import), per the Agent
    # Interface Contract.
    async def _refresh_current_auth() -> Any:
        # The old version looked up a cache key nothing ever wrote, so it
        # always fell back to AuthScheme.NONE and refreshed nothing.
        return await auth.refresh_current()

    executor = ExecutorAgent(settings, auth_refresh_callback=_refresh_current_auth)

    graph = StateGraph(_GraphState)
    graph.add_node("spec_parser", _wrap(spec_parser))
    graph.add_node("auth", _wrap(auth))
    graph.add_node("semantic", _wrap(semantic))
    graph.add_node("dependency", _wrap(dependency))

    graph.set_entry_point("spec_parser")
    graph.add_edge("spec_parser", "auth")
    graph.add_edge("auth", "semantic")
    graph.add_edge("semantic", "dependency")
    graph.add_edge("dependency", END)

    compiled = graph.compile()

    agents: FuzzerAgents = {
        "spec_parser": spec_parser,
        "auth": auth,
        "executor": executor,
        "payload_gen": payload_gen,
        "semantic": semantic,
        "dependency": dependency,
        "oracle": oracle,
        "graph_reasoner": graph_reasoner,
        "recon": recon,
    }
    return compiled, agents


@dataclass
class _FlowCtx:
    """Mutable bundle of everything value-flow confirmation needs.

    Grouped into one object so the confirmation helpers don't take a dozen
    arguments; run_fuzzer() builds exactly one per run.
    """

    state: FuzzerState
    agents: Any
    valid_mode: bool
    control_probe: bool
    edge_index: dict[tuple[str, str], DependencyEdge]
    known_pairs: set[tuple[str, str]]
    refuted: set[tuple[str, str, str]] = field(default_factory=set)
    tried_by_param: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    second_identity: Optional[Any] = None
    gated: set[tuple[str, str]] = field(default_factory=set)
    ungated: set[tuple[str, str]] = field(default_factory=set)
    status_codes_seen: dict[str, set[int]] = field(default_factory=dict)


def _aborted(agents: Any) -> bool:
    """True once the executor has asked the run to stop (rate limit or dead auth)."""
    return agents["executor"].abort_reason is not None


_PATH_PARAM_RE = re.compile(r"\{[^}]*\}")


def _op_key(method: str, path: str) -> str:
    """Normalize "GET /albums/{id}" so placeholder names don't matter.

    Specs name the same placeholder differently ({id} vs {playlist_id}), so
    both sides of an allowlist comparison are reduced to "GET /albums/{}".
    """
    return method.upper() + " " + _PATH_PARAM_RE.sub("{}", path)


def _apply_exclusions(state: FuzzerState, dep_cfg: dict[str, Any]) -> int:
    """Drop operations the config says must never be probed.

    Pruning the IR (rather than skipping at probe time) keeps every
    denominator honest: coverage percentages, candidate generation in
    Phase C, and the dependency graph itself only ever mention operations
    that can actually be exercised.

    Args:
        state: The shared FuzzerState after Phase A.
        dep_cfg: The dependency_discovery config block. Recognised keys:
            include_operations (an allowlist of "METHOD /path" strings,
            placeholder names ignored; when non-empty ONLY these are kept --
            use it when a target only supports a subset of its spec),
            exclude_methods (e.g. [PUT, POST, DELETE] for a read-only run)
            and exclude_path_substrings (e.g. ["/me/player"]).

    Returns:
        The number of operations removed.
    """
    if state.ir is None:
        return 0
    methods = {str(m).upper() for m in (dep_cfg.get("exclude_methods") or [])}
    substrings = [str(s) for s in (dep_cfg.get("exclude_path_substrings") or [])]
    allow: set[str] = set()
    for entry in dep_cfg.get("include_operations") or []:
        method, _, path = str(entry).strip().partition(" ")
        allow.add(_op_key(method, path.strip()))
    if not methods and not substrings and not allow:
        return 0

    kept = [
        op
        for op in state.ir.operations
        if op.method.upper() not in methods
        and not any(sub in op.path for sub in substrings)
        and (not allow or _op_key(op.method, op.path) in allow)
    ]
    removed = len(state.ir.operations) - len(kept)
    if removed == 0:
        return 0
    kept_ids = {op.op_id for op in kept}
    state.ir.operations = kept
    state.dependency_edges = [
        e for e in state.dependency_edges if e.from_op in kept_ids and e.to_op in kept_ids
    ]
    state.known_edge_pairs = [f"{e.from_op}->{e.to_op}" for e in state.dependency_edges]
    logger.info("operations_excluded", removed=removed, remaining=len(kept))
    return removed


def _recount_graph_state(state: FuzzerState) -> None:
    """Recompute GraphState's edge counters from the real edge objects.

    The old code incremented counters as edges were confirmed, which
    double-counted an edge under both its original type and
    RUNTIME_CONFIRMED (the 100% cap on edge_verification_pct only hid
    that). Deriving the numbers from state.dependency_edges each time makes
    them exact.

    Args:
        state: The shared FuzzerState (graph_state is updated in place).
    """
    if state.ir is None:
        return
    graph_state = state.graph_state
    graph_state.num_nodes = len(state.ir.operations)
    graph_state.num_edges = len(state.dependency_edges)
    counts: dict[EdgeType, int] = {}
    for edge in state.dependency_edges:
        counts[edge.edge_type] = counts.get(edge.edge_type, 0) + 1
    graph_state.edges_by_type = counts
    graph_state.unverified_edges = [
        f"{e.from_op}->{e.to_op}" for e in state.dependency_edges if e.edge_type not in VERIFIED_EDGE_TYPES
    ]


# Operations whose WRITE actually mutates the calling identity's own
# login-usable credential (its password or its login-identifying email).
# Ordinary Phase B/C probing sends a schema-valid, realistic request to
# every operation exactly once, under the PRIMARY identity -- fine and
# exactly the point for almost everything, but calling one of THESE with
# real values and that identity's own session is a self-inflicted
# lockout: the account's password/email changes out from under the very
# session being used to keep probing, and every subsequent request (and
# every proactive token refresh, which re-authenticates with the
# ORIGINAL, now-stale credentials from .env) starts failing with 401 for
# the rest of the run -- see `should_give_up` in auth.py for the backstop
# once this has already happened; this regex is what stops it from
# happening in the first place. Deliberately narrower than
# `_CREDENTIAL_PATH_HINT` (used elsewhere to find credential-*themed*
# operations worth targeting deliberately, e.g. BOLA under a SECOND
# identity, where mutating someone else's credential is the point and
# carries none of this risk) and deliberately excludes request-only steps
# of a reset flow (`forgot_password`, an OTP-request endpoint) that do
# not themselves change anything.
_SELF_LOCKOUT_RISK_RE = re.compile(
    r"(?i)(reset[_-]?password|change[_-]?password|update[_-]?password|"
    r"change[_-]?email|update[_-]?email)"
)


def _is_self_lockout_risk(op: Any) -> bool:
    """Would probing `op` with real values, under the identity currently
    running ordinary Phase B/C probing, risk invalidating that identity's
    own login credential?

    Args:
        op: The candidate Operation.

    Returns:
        True for a write (POST/PUT/PATCH) operation whose path or op_id
        matches `_SELF_LOCKOUT_RISK_RE`. GET operations are never
        flagged. Deliberately NOT excluded from the IR itself (unlike
        `_apply_exclusions`): the dedicated password-reset/OTP pass and
        the BOLA pass (second identity only) both still need these
        operations present in `state.ir.operations`.
    """
    if op.method.upper() not in ("POST", "PUT", "PATCH"):
        return False
    return bool(_SELF_LOCKOUT_RISK_RE.search(op.path + " " + op.op_id))


def _phase_b_rank(op: Any, ctx: _FlowCtx, store: ValueStore) -> int:
    """Order in which unprobed operations should be tried (lower first).

    Producers before consumers is the whole point: operations needing no
    id (lists, search, browse) run first so their responses can seed real
    values; then reads whose required ids are already satisfiable; then
    state-changing operations; operations whose ids can't be satisfied yet
    go last.
    """
    needs_ids = required_id_params(op)
    satisfiable = all_required_ids_satisfiable(op, store, ctx.edge_index, ctx.refuted, ctx.tried_by_param)
    if op.method == "GET":
        if not needs_ids:
            return 0
        return 1 if satisfiable else 2
    return 3 if (not needs_ids or satisfiable) else 4


async def _select_next_op_coverage_first(
    agents: Any,
    state: FuzzerState,
    ctx: _FlowCtx,
    store: ValueStore,
    probed_op_ids: set[str],
    covered_op_ids: set[str],
    op_attempts: dict[str, int],
    max_attempts: int,
) -> Any:
    """Pick the next operation to probe in Phase B.

    Order of play:
      1. Every operation gets probed once, producers first (see
         _phase_b_rank); information gain only breaks ties inside the best
         rank.
      2. Afterwards, operations that still have an *untried* real value
         candidate for some required id-like input are probed again --
         failed operations first (they may succeed now that producers have
         run), then already-successful ones (to verify more edges with
         real values instead of the spec's example ids).
      3. When nothing has an untried candidate left, Phase B is done.

    Args:
        agents: The FuzzerAgents mapping.
        state: The shared FuzzerState.
        ctx: The run's _FlowCtx.
        store: The shared ValueStore.
        probed_op_ids: Operations probed at least once.
        covered_op_ids: Operations that have returned 2xx.
        op_attempts: op_id -> how many times it has been probed.
        max_attempts: Per-operation cap on probes.

    Returns:
        The chosen Operation, or None when Phase B should end.
    """
    if state.ir is None:
        return None
    reasoner = agents["graph_reasoner"]
    unverified_edges = reasoner._reconstruct_edges(state)

    def _choose(pool: list[Any]) -> Any:
        best_op, _ = select_next_op(unverified_edges, pool, reasoner._method_costs)
        return best_op if best_op is not None else pool[0]

    # Self-lockout-risk operations (reset_password, change_email, ...) are
    # never selected by ordinary coverage-driven probing -- see
    # `_is_self_lockout_risk` -- so they're excluded here rather than
    # removed from the IR (the password-reset/OTP and BOLA passes still
    # need them present). This costs a little attempted-coverage honesty
    # rather than the whole run's session.
    unprobed = [
        op
        for op in state.ir.operations
        if op.op_id not in probed_op_ids and not _is_self_lockout_risk(op)
    ]
    if unprobed:
        best_rank = min(_phase_b_rank(op, ctx, store) for op in unprobed)
        return _choose([op for op in unprobed if _phase_b_rank(op, ctx, store) == best_rank])

    if not ctx.valid_mode:
        # Legacy randomized mode: defer to the reasoner's own ranking.
        return await reasoner.select_next_op(state)

    revisit = [
        op
        for op in state.ir.operations
        if op_attempts.get(op.op_id, 0) < max_attempts
        and not _is_self_lockout_risk(op)
        and has_untried_candidate(op, store, ctx.edge_index, ctx.refuted, ctx.tried_by_param)
    ]
    if not revisit:
        return None
    failed = [op for op in revisit if op.op_id not in covered_op_ids]
    return _choose(failed or revisit)


async def _build_flow_request(
    agents: Any, ctx: _FlowCtx, op: Any, overrides: dict[str, Any]
) -> Any:
    """Build a request for `op` with `overrides` forced, in the active mode."""
    state = ctx.state
    payload_gen = agents["payload_gen"]
    if ctx.valid_mode:
        return await payload_gen.build_probe_request(op, state, overrides)
    if len(overrides) == 1:
        (name, value), = overrides.items()
        return await payload_gen.build_request_with_override(op, state, name, value)
    return await payload_gen.build_request(op, state)


async def _control_probe(
    ctx: _FlowCtx, op: Any, overrides: dict[str, Any], use: FlowUse
) -> Optional[bool]:
    """Differential check: is this parameter actually validated?

    Re-sends the request with the real value replaced by a same-shaped
    value that cannot exist.

    Args:
        ctx: The run's _FlowCtx.
        op: The consuming Operation.
        overrides: The overrides of the request that just succeeded.
        use: The FlowUse under test.

    When the control value is wrongly ACCEPTED, this also records a
    `differential_validation_gap` finding -- the same one Phase C's
    artifact-propagation control probe already creates in the equivalent
    situation. A parameter that accepts an invented value as readily as a
    real one is a lead worth reporting on its own (an endpoint silently
    ignoring the id it was given, an authorization check keyed on
    something other than the path/body value), not just a reason to skip
    crediting the dependency edge.

    Returns:
        True if the control was rejected with a client error (the
        parameter is gated on a real value), False if it was accepted
        (2xx: not a genuine dependency -- and a bug has been recorded),
        None if inconclusive (no budget, send failure, 5xx, auth/rate-limit
        trouble).
    """
    state = ctx.state
    agents = ctx.agents
    if state.graph_state.budget_remaining <= 0 or _aborted(agents):
        return None
    artifact = Artifact(
        kind=use.group.kind, value=use.value, source_op=use.group.op_id, field_name=use.group.leaf
    )
    if isinstance(overrides.get(use.param), list):
        control: Any = [generate_control_value(artifact) for _ in use.values]
    elif is_plural_id_name(use.param):
        control = ",".join(str(generate_control_value(artifact)) for _ in use.values)
    else:
        control = generate_control_value(artifact)

    request = await _build_flow_request(agents, ctx, op, {**overrides, use.param: control})
    response = await _safe_send(agents["executor"], request, logger, ctx.state)
    state.requests_sent += 1
    state.graph_state.budget_remaining -= 1
    if response is None:
        return None
    ctx.status_codes_seen.setdefault(op.op_id, set()).add(response.status_code)
    code = response.status_code
    if 200 <= code < 300:
        bug = Bug(
            bug_id=str(uuid.uuid4()),
            type="differential_validation_gap",
            severity=_control_probe_severity(artifact.kind),
            confidence=1.0,
            confirmation_tier=ConfirmationTier.CONFIRMED,
            operation=op.op_id,
            request=request,
            response=response,
            evidence={
                "artifact_kind": artifact.kind,
                "field": use.param,
                "producer_op": use.group.op_id,
                "note": (
                    "A control value of the same shape as a real artifact was ALSO "
                    "accepted (2xx) -- this field is not actually validated against "
                    "the real artifact's value."
                ),
            },
            suggested_followups=_control_probe_followups(artifact.kind),
            timestamp=datetime.now(timezone.utc),
            reproducible=True,
        )
        state.bugs_found.append(bug)
        await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
        logger.info(
            "differential_validation_gap_found",
            op_id=op.op_id,
            param=use.param,
            producer_op=use.group.op_id,
            via="flow_control_probe",
        )
        return False
    if 400 <= code < 500 and code not in (401, 429):
        return True
    return None


async def _confirm_flow_edge(ctx: _FlowCtx, op: Any, use: FlowUse) -> None:
    """Credit producer -> consumer after its value was used and accepted.

    An existing (statically predicted) edge is promoted to
    RUNTIME_CONFIRMED *in place*, so the graph, the report and
    graph_reasoner all see it. If no edge existed, a RUNTIME_DISCOVERED
    edge is created: the dependency was never in the spec.
    """
    state = ctx.state
    pair = (use.group.op_id, op.op_id)
    evidence = {
        "runtime_param": use.param,
        "runtime_field": use.group.leaf,
        "runtime_value": str(use.value)[:64],
    }
    edge = ctx.edge_index.get(pair)
    if edge is not None:
        edge.alpha, edge.beta = beta_update(edge.alpha, edge.beta, success=True)
        edge.confidence = beta_confidence(edge.alpha, edge.beta)
        if edge.edge_type not in VERIFIED_EDGE_TYPES:
            edge.edge_type = EdgeType.RUNTIME_CONFIRMED
        edge.evidence.update(evidence)
    else:
        alpha, beta = beta_seed_prior(0.95, prior_strength=20.0)
        edge = DependencyEdge(
            from_op=pair[0],
            to_op=pair[1],
            edge_type=EdgeType.RUNTIME_DISCOVERED,
            confidence=beta_confidence(alpha, beta),
            alpha=alpha,
            beta=beta,
            discovery_method="value_flow",
            evidence=evidence,
        )
        state.dependency_edges.append(edge)
        ctx.edge_index[pair] = edge
        ctx.known_pairs.add(pair)
        logger.info(
            "novel_dependency_discovered",
            from_op=pair[0],
            to_op=pair[1],
            field=use.group.leaf,
            param=use.param,
            via="value_flow",
        )

    neo4j = ctx.agents["dependency"].neo4j
    if neo4j is not None:
        try:
            await neo4j.add_edge(edge)
        except Exception as exc:  # noqa: BLE001 - persistence is best-effort
            logger.warning("flow_edge_persist_failed", error=str(exc))


# Path hint that a resource is scoped to "whoever is asking" (the
# conventional "/me/..." shape, plus a few common synonyms) -- used to
# decide which BOLA candidates are even meaningful to test. A GET on a
# public catalog resource (an album, a product listing) has no "owner" to
# violate, so probing it would only waste requests and risk a false finding
# on an API that is correctly wide-open by design.
_OWNERSHIP_PATH_HINT = re.compile(r"(?i)(^|/)(me|my|account|profile|self)(/|$)")


def _is_plausibly_owned_resource(producer_op_id: str, consumer: Any, ops_by_id: dict[str, Any]) -> bool:
    """Heuristic: is there a plausible "owner" for this BOLA candidate to violate?

    True when either side of the dependency suggests the resource belongs
    to a specific identity: the consumer's own path looks "/me/"-shaped, OR
    the id being reused came from an operation that looks "/me/"-shaped, OR
    the id came from a POST (the primary identity *created* that resource,
    so it's "theirs" even when the path itself has no "/me/" in it -- e.g.
    POST /playlists then GET /playlists/{id}).

    Args:
        producer_op_id: op_id of the operation whose response value is
            being reused.
        consumer: The Operation being probed.
        ops_by_id: op_id -> Operation lookup for the whole spec.

    Returns:
        False for things like a public catalog GET sourced from a public
        search/browse/list endpoint, where no credible ownership claim
        exists on either side.
    """
    if _OWNERSHIP_PATH_HINT.search(consumer.path):
        return True
    producer = ops_by_id.get(producer_op_id)
    if producer is None:
        return False
    return bool(_OWNERSHIP_PATH_HINT.search(producer.path) or producer.method.upper() == "POST")


def _string_path_or_query_param_type(op: Any, name: str) -> Optional[str]:
    """The declared schema type of a PATH or QUERY parameter by name.

    Headers and cookies are excluded: injecting a SQLi payload there is a
    real, separate test, but not what this verification pass targets, and
    mixing them in would inject into the Authorization header's value by
    accident if a param happened to share its name.

    Returns:
        The schema type string (e.g. "string"), or None if `name` isn't a
        path/query parameter on this operation.
    """
    for param in op.parameters:
        if param.name == name and param.location in (ParamLocation.PATH, ParamLocation.QUERY):
            return param.schema_.type
    return None


async def _run_sqli_verification(
    ctx: _FlowCtx,
    agents: Any,
    store: ValueStore,
    max_ops: int,
    attempt_time_based: bool,
    max_time_based_ops: int,
) -> tuple[int, int]:
    """Differentially verify candidate string parameters for SQL injection.

    Runs independently of probe_mode (valid or fuzz) -- this is a targeted
    verification step for one specific vulnerability class, not general
    request fuzzing, so it works the same way in either mode. For every
    operation where Phase B/C already established a real string value for a
    path or query parameter (reusing ValueStore exactly as the BOLA pass
    does), this re-sends that same request as a baseline, then the same
    request again with that one field replaced by a TRUE-condition and a
    FALSE-condition SQL payload. See classify_sqli_boolean_probe() for the
    exact signature that counts as confirmed, and why plain pattern-
    matching an error message (handled separately, automatically, by every
    request going through the oracle) misses the quiet, no-error case this
    specifically targets.

    A boolean-inconclusive candidate optionally gets ONE further check: a
    SLEEP-style payload, compared against a fresh baseline's latency, with
    the result independently reproduced once before being reported (a
    single slow response is exactly as likely to be ordinary jitter as a
    real finding) -- capped separately and off by default (see
    attempt_time_based) since it adds real wall-clock delay per attempt.

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        store: The shared ValueStore built up by Phase B/C.
        max_ops: Cap on how many operations get the boolean probe (each
            costs 3 requests: baseline, true, false).
        attempt_time_based: Whether to also try the slower, noisier
            time-based check on boolean-inconclusive candidates.
        max_time_based_ops: Separate cap for the time-based check (each
            reproduced attempt costs up to 2 x len(TIME_BASED_SQLI_PAYLOADS)
            requests, so keep this small).

    Returns:
        (boolean_findings, time_based_findings) counts.
    """
    state = ctx.state
    if state.ir is None or max_ops <= 0:
        return 0, 0

    boolean_found = 0
    time_based_found = 0
    tried_ops = 0
    time_based_tried = 0

    for op in state.ir.operations:
        if tried_ops >= max_ops or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break
        if op.method.upper() not in ("GET", "DELETE", "PUT", "PATCH"):
            continue
        overrides, uses = resolve_overrides(op, store, ctx.edge_index, set(), {})
        string_uses = [
            u
            for u in uses
            if not u.in_body
            and _string_path_or_query_param_type(op, u.param) == "string"
            and isinstance(u.value, str)
        ]
        if not string_uses:
            continue
        use = string_uses[0]
        tried_ops += 1

        async def _send(field_overrides: dict[str, Any]) -> Optional[Any]:
            request = await _build_flow_request(agents, ctx, op, field_overrides)
            response = await _safe_send(agents["executor"], request, logger, ctx.state)
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            if response is not None:
                ctx.status_codes_seen.setdefault(op.op_id, set()).add(response.status_code)
            return response

        baseline = await _send(overrides)
        if baseline is None or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            continue
        state.last_response = baseline

        true_response = await _send({**overrides, use.param: SQLI_TRUE_PAYLOADS[0]})
        if true_response is None or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            continue
        false_response = await _send({**overrides, use.param: SQLI_FALSE_PAYLOADS[0]})
        if false_response is None:
            continue

        evidence = classify_sqli_boolean_probe(baseline, true_response, false_response)
        if evidence is not None:
            boolean_found += 1
            # Rebuilds the same request _send() already made for the true
            # payload (not a second send) -- Bug.request wants the actual
            # Request object, which _send() above doesn't return.
            true_request = await payload_gen_build_probe_request_for_evidence(
                agents, ctx, op, {**overrides, use.param: SQLI_TRUE_PAYLOADS[0]}
            )
            bug = Bug(
                bug_id=str(uuid.uuid4()),
                type="sql_injection",
                severity=BugSeverity.CRITICAL,
                confidence=0.9,
                confirmation_tier=ConfirmationTier.CONFIRMED,
                operation=op.op_id,
                request=true_request,
                response=true_response,
                evidence={"param": use.param, **evidence},
                suggested_followups=["sqli"],
                timestamp=datetime.now(timezone.utc),
                reproducible=True,
            )
            state.bugs_found.append(bug)
            await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
            logger.info("sql_injection_confirmed", op_id=op.op_id, param=use.param, via="boolean_differential")
            continue

        if not attempt_time_based or time_based_tried >= max_time_based_ops:
            continue
        time_based_tried += 1

        async def _timed(field_overrides: dict[str, Any]) -> Optional[Any]:
            return await _send(field_overrides)

        reproduced = False
        chosen_payload: Optional[str] = None
        for payload in TIME_BASED_SQLI_PAYLOADS:
            if state.graph_state.budget_remaining <= 0 or _aborted(agents):
                break
            fresh_baseline = await _timed(overrides)
            if fresh_baseline is None:
                continue
            first = await _timed({**overrides, use.param: payload})
            if first is None or not classify_time_based_sqli(fresh_baseline.latency_ms, first.latency_ms):
                continue
            # Reproduce once before reporting -- a single slow response is
            # exactly as likely to be ordinary jitter as a real finding.
            fresh_baseline2 = await _timed(overrides)
            second = await _timed({**overrides, use.param: payload})
            if (
                fresh_baseline2 is not None
                and second is not None
                and classify_time_based_sqli(fresh_baseline2.latency_ms, second.latency_ms)
            ):
                reproduced = True
                chosen_payload = payload
            break  # only try one payload's worth of budget per op either way

        if reproduced and chosen_payload is not None:
            time_based_found += 1
            request = await payload_gen_build_probe_request_for_evidence(
                agents, ctx, op, {**overrides, use.param: chosen_payload}
            )
            bug = Bug(
                bug_id=str(uuid.uuid4()),
                type="sql_injection_blind_time_based",
                severity=BugSeverity.CRITICAL,
                confidence=0.8,
                confirmation_tier=ConfirmationTier.CONFIRMED,
                operation=op.op_id,
                request=request,
                response=second if second is not None else first,
                evidence={
                    "param": use.param,
                    "payload": chosen_payload,
                    "note": (
                        f"A SLEEP-style payload reproducibly added >= {TIME_BASED_SQLI_THRESHOLD_SECONDS}s "
                        "of latency across two independent attempts, compared against a fresh baseline "
                        "each time."
                    ),
                },
                suggested_followups=["sqli"],
                timestamp=datetime.now(timezone.utc),
                reproducible=True,
            )
            state.bugs_found.append(bug)
            await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
            logger.info(
                "sql_injection_confirmed", op_id=op.op_id, param=use.param, via="time_based_reproduced"
            )

    return boolean_found, time_based_found


async def payload_gen_build_probe_request_for_evidence(
    agents: Any, ctx: _FlowCtx, op: Any, overrides: dict[str, Any]
) -> Any:
    """Build (without sending) the exact request a Bug's evidence should show.

    A thin, explicitly-named wrapper around _build_flow_request so the SQLi
    bug-construction code above reads clearly as "rebuild what was sent",
    not a second hidden probe.
    """
    return await _build_flow_request(agents, ctx, op, overrides)


async def _acquire_second_identity(auth: Any) -> Optional[Any]:
    """Get a second identity's AuthContext for BOLA probing, if configured.

    Args:
        auth: The run's AuthAgent (or a stand-in without the method, in
            which case BOLA probing is simply unavailable).

    Returns:
        The second identity's AuthContext, or None if AUTH2_MODE isn't set
        (or the agent has no such capability at all). A configuration
        problem with AUTH2_MODE that *is* set still raises, through the
        agent's own AgentError -- only "not configured" is silent.
    """
    acquire = getattr(auth, "acquire_second_identity", None)
    if acquire is None:
        return None
    return await acquire()


async def _run_bola_probes(
    ctx: _FlowCtx, agents: Any, store: ValueStore, ops_by_id: dict[str, Any], max_requests: int
) -> int:
    """Replay id-bearing requests under a SECOND identity to check BOLA/IDOR.

    For every GET/PUT/PATCH/DELETE operation with an id-like required
    input that the primary identity's own traffic has already supplied a
    real value for (via ValueStore, the same mechanism Phase B/C use), this
    resends that exact request -- same real id, same otherwise-valid
    request -- but authenticated as the second identity instead. A safe API
    answers 401/403/404 (it doesn't own that resource); a 2xx means the
    second identity was handed data or an action belonging to the first,
    which is a Broken Object Level Authorization finding (OWASP API1).

    This only tests what the primary identity's traffic happened to touch
    this run -- it is not exhaustive -- and a 2xx here is strong but not
    certain evidence: some resources are legitimately shared (e.g. a public
    playlist), which is why the finding lands at STRONG_CANDIDATE rather
    than CONFIRMED.

    Only candidates that look like they have a real owner are tried (see
    _is_plausibly_owned_resource) -- a public catalog GET sourced from a
    public search/browse endpoint is skipped rather than counted as either
    a wasted request or, worse, a false "finding" on an API that is
    correctly wide-open by design.

    Args:
        ctx: The run's _FlowCtx (second_identity must be set; a None here
            means BOLA probing is skipped entirely).
        agents: The FuzzerAgents mapping.
        store: The shared ValueStore built up by Phase B/C.
        ops_by_id: op_id -> Operation lookup, for the ownership heuristic.
        max_requests: Cap on how many BOLA probes this pass may send,
            independent of the main request budget (set 0 to disable).

    Returns:
        How many BOLA findings were recorded.
    """
    state = ctx.state
    if ctx.second_identity is None or max_requests <= 0 or state.ir is None:
        return 0

    found = 0
    sent = 0
    primary_auth = state.auth_context
    for op in state.ir.operations:
        if sent >= max_requests or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break
        if op.method.upper() not in ("GET", "PUT", "PATCH", "DELETE"):
            continue
        # Fresh refuted/tried sets: this pass asks "does a value we already
        # KNOW this op accepts also work for someone else", not "find a new
        # value" -- Phase B/C's own refusal history for OTHER consumers is
        # irrelevant here.
        overrides, uses = resolve_overrides(op, store, ctx.edge_index, set(), {})
        if not uses:
            continue
        if not any(_is_plausibly_owned_resource(use.group.op_id, op, ops_by_id) for use in uses):
            continue

        state.auth_context = ctx.second_identity
        try:
            request = await _build_flow_request(agents, ctx, op, overrides)
            response = await _safe_send(agents["executor"], request, logger, ctx.state)
        finally:
            state.auth_context = primary_auth
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        if response is None:
            continue

        if 200 <= response.status_code < 300:
            found += 1
            use = uses[0]
            # A write (PUT/PATCH/DELETE) against a credential-shaped path
            # (password/email/credential) is strictly worse than an ordinary
            # BOLA read: the second identity didn't just see the first
            # identity's data, it CHANGED their login material. There's no
            # "legitimately shared" explanation the way a public playlist
            # read has, so this is reported as its own CONFIRMED, CRITICAL
            # finding type rather than the generic STRONG_CANDIDATE `bola`.
            is_credential_write = op.method.upper() in ("PUT", "PATCH", "DELETE") and bool(
                _CREDENTIAL_PATH_HINT.search(op.path)
            )
            bug = Bug(
                bug_id=str(uuid.uuid4()),
                type="unauthorized_password_modification" if is_credential_write else "bola",
                severity=BugSeverity.CRITICAL,
                confidence=0.95 if is_credential_write else 0.85,
                confirmation_tier=ConfirmationTier.CONFIRMED if is_credential_write else ConfirmationTier.STRONG_CANDIDATE,
                operation=op.op_id,
                request=request,
                response=response,
                evidence={
                    "producer_op": use.group.op_id,
                    "param": use.param,
                    "value": str(use.value)[:64],
                    "note": (
                        "A second identity was able to modify another account's "
                        "password/email/credential (missing object-level authorization "
                        "on a credential-changing endpoint)."
                        if is_credential_write
                        else "A resource id produced under the primary identity was accepted "
                        "(2xx) when the same request was sent with a second identity's "
                        "credentials -- missing object-level authorization (OWASP API1)."
                    ),
                },
                suggested_followups=["idor"],
                timestamp=datetime.now(timezone.utc),
                reproducible=True,
            )
            state.bugs_found.append(bug)
            await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
            logger.info(
                "bola_finding", op_id=op.op_id, param=use.param, producer_op=use.group.op_id, type=bug.type
            )
    return found


# ---------------------------------------------------------------------------
# Additional OWASP-API-Top-10-targeted verification passes.
#
# Each of these follows the same shape established by BOLA/SQLi above: a
# small, capped number of *targeted* requests (not general fuzzing) against
# operations picked by a cheap path/method heuristic, with a finding only
# recorded when a live, comparable response demonstrates the specific
# behaviour -- never a guess from a single response in isolation.
# ---------------------------------------------------------------------------

_CREDENTIAL_PATH_HINT = re.compile(r"(?i)(password|passwd|credential|/email\b)")
_PRIVILEGED_PATH_HINT = re.compile(r"(?i)(^|/)(admin|debug|internal|manage|moderation|_internal|superuser)(/|$)")
_LOGIN_PATH_HINT = re.compile(r"(?i)(login|signin|sign-in|authenticate|/token\b)")
_RESET_PATH_HINT = re.compile(r"(?i)(reset|forgot|recover|otp)")


def _compile_hint(dep_cfg: dict[str, Any], key: str, default: "re.Pattern[str]") -> "re.Pattern[str]":
    """Build a path/op_id hint regex from config, falling back to the
    built-in default when the target's own conventions don't match a
    generic admin/login/reset vocabulary (e.g. crAPI's BFLA surface lives
    under /identity/api/v2/admin/..., its SSRF-prone endpoint is
    /community/api/v2/coupon/validate-coupon, neither of which the
    VAmPI/Spotify-tuned defaults would recognise).

    Args:
        dep_cfg: The dependency_discovery config block.
        key: Config key naming a list of extra substrings/words to OR into
            the default pattern (e.g. "bfla_path_hints").
        default: The built-in compiled pattern to extend.

    Returns:
        `default` unchanged if the config has no entries for `key`,
        otherwise a new pattern matching the default OR any configured
        word (word-boundary wrapped, case-insensitive).
    """
    extra = [str(w) for w in (dep_cfg.get(key) or []) if str(w).strip()]
    if not extra:
        return default
    extra_alt = "|".join(re.escape(w) for w in extra)
    # `default.pattern` already opens with its own `(?i)`, and Python's re
    # module (3.11+) rejects a second inline flag group anywhere but the
    # very start of the whole pattern -- so the combined pattern must NOT
    # repeat `(?i)` here; the one at the front already applies to the
    # entire alternation, including this appended group.
    return re.compile(default.pattern + r"|\b(" + extra_alt + r")\b")


async def _run_unauthenticated_access_probes(
    ctx: _FlowCtx, agents: Any, covered_op_ids: set[str], ops_by_id: dict[str, Any], max_requests: int
) -> int:
    """Replay already-successful secured operations with NO credentials at all.

    Phase B/C always send fully-authenticated requests, so `check_auth_bypass`
    (a single-response detector) never actually gets a chance to fire on its
    own -- nothing in the normal flow ever sends a request with no token in
    the first place. This pass closes that gap directly and cheaply: every
    operation that already returned 2xx at least once this run (so we know
    its inputs are otherwise satisfiable) is replayed once more with
    `auth_context` forced to AuthScheme.NONE. A 2xx response means the
    endpoint never actually required the authentication its spec declares
    (OWASP API2: Broken Authentication / Unauthenticated Access).

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        covered_op_ids: op_ids that received a 2xx at least once this run
            (reusing the orchestrator's own coverage tracking -- no new
            request-building logic needed to find "a request that works").
        ops_by_id: op_id -> Operation lookup.
        max_requests: Cap on how many operations this pass probes (set 0 to
            disable). One request per operation.

    Returns:
        How many unauthenticated-access findings were recorded.
    """
    state = ctx.state
    if max_requests <= 0 or state.ir is None:
        return 0

    found = 0
    sent = 0
    primary_auth = state.auth_context
    none_auth = AuthContext(scheme=AuthScheme.NONE)
    for op_id in covered_op_ids:
        if sent >= max_requests or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break
        op = ops_by_id.get(op_id)
        if op is None or not op.security:
            continue  # nothing declared to require in the first place

        state.auth_context = none_auth
        try:
            request = await _build_flow_request(agents, ctx, op, {})
            response = await _safe_send(agents["executor"], request, logger, ctx.state)
        finally:
            state.auth_context = primary_auth
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        if response is None:
            continue
        ctx.status_codes_seen.setdefault(op.op_id, set()).add(response.status_code)

        if check_auth_bypass(request, response):
            found += 1
            bug = Bug(
                bug_id=str(uuid.uuid4()),
                type="unauthenticated_access",
                severity=BugSeverity.CRITICAL,
                confidence=0.95,
                confirmation_tier=ConfirmationTier.CONFIRMED,
                operation=op.op_id,
                request=request,
                response=response,
                evidence={
                    "note": (
                        "A request with no credentials at all still received a 2xx on an "
                        "operation that declares a security requirement in its spec."
                    ),
                },
                suggested_followups=["auth_bypass"],
                timestamp=datetime.now(timezone.utc),
                reproducible=True,
            )
            state.bugs_found.append(bug)
            await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
            logger.info("unauthenticated_access_finding", op_id=op.op_id)
    return found


async def _run_bfla_probes(
    ctx: _FlowCtx, agents: Any, ops_by_id: dict[str, Any], max_requests: int,
    privileged_hint: "re.Pattern[str]" = _PRIVILEGED_PATH_HINT,
) -> int:
    """Check Broken Function Level Authorization: can a LOWER-privileged
    identity call a function that looks like it should be admin/internal
    only?

    BOLA (above) asks "can identity B read/write identity A's OBJECT".
    BFLA asks a different question: "can identity B call this FUNCTION at
    all", independent of whose object it touches -- the OWASP API5 case of
    an admin/debug/internal endpoint that's reachable by any authenticated
    user because the server checks "is this caller logged in" but never
    "is this caller an admin". This probes it directly: the second
    identity (the only non-primary-privilege identity this fuzzer has) is
    used to call every path that *looks* function-restricted
    (admin/debug/internal/manage/...), requires some authentication at all,
    and needs no id this identity couldn't supply itself (so a failure
    can only be explained by a missing authorization check, not a missing
    input).

    Args:
        ctx: The run's _FlowCtx (second_identity must be set).
        agents: The FuzzerAgents mapping.
        ops_by_id: op_id -> Operation lookup (unused directly but kept for
            symmetry/future path-aware filtering).
        max_requests: Cap on how many candidate operations are tried (0
            disables). One request per candidate.

    Returns:
        How many BFLA findings were recorded.
    """
    state = ctx.state
    if ctx.second_identity is None or max_requests <= 0 or state.ir is None:
        return 0

    found = 0
    sent = 0
    primary_auth = state.auth_context
    for op in state.ir.operations:
        if sent >= max_requests or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break
        if not op.security or not privileged_hint.search(op.path + " " + op.op_id):
            continue
        if required_id_params(op):
            # Needs an id we have no legitimate way to supply for this
            # identity -- a failure there would be ambiguous (missing
            # input vs. missing authorization), so skip rather than guess.
            continue

        state.auth_context = ctx.second_identity
        try:
            request = await _build_flow_request(agents, ctx, op, {})
            response = await _safe_send(agents["executor"], request, logger, ctx.state)
        finally:
            state.auth_context = primary_auth
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        if response is None:
            continue
        ctx.status_codes_seen.setdefault(op.op_id, set()).add(response.status_code)

        if classify_jwt_forgery_accepted(response):
            found += 1
            bug = Bug(
                bug_id=str(uuid.uuid4()),
                type="bfla",
                severity=BugSeverity.HIGH,
                confidence=0.8,
                confirmation_tier=ConfirmationTier.STRONG_CANDIDATE,
                operation=op.op_id,
                request=request,
                response=response,
                evidence={
                    "note": (
                        "A path that looks function-restricted (admin/debug/internal/manage) "
                        "was reachable by a second, non-privileged identity -- missing "
                        "function-level authorization (OWASP API5)."
                    ),
                },
                suggested_followups=["auth_bypass"],
                timestamp=datetime.now(timezone.utc),
                reproducible=True,
            )
            state.bugs_found.append(bug)
            await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
            logger.info("bfla_finding", op_id=op.op_id)
    return found


async def _run_jwt_verification(ctx: _FlowCtx, agents: Any, max_attempts: int) -> int:
    """Try a short, fixed list of JWT forgeries against ONE already-working
    protected operation.

    This is a whole-run check, not a per-operation one (unlike BOLA/SQLi):
    the server's token-verification code is shared across every endpoint,
    so if `alg: none` or a guessable HS256 secret works against ANY
    protected endpoint, it works against all of them -- there is no value
    in repeating the check per operation, only cost. Picks the first
    operation this run already got a 2xx on with a JWT/bearer auth_context,
    and tries, in order, stopping at the first success:
      1. `alg: none` with the real token's own claims (empty signature).
      2. The real token's claims re-signed HS256 with each of a short list
         of commonly-used/default secrets.
      3. The real token with its signature segment corrupted (checks
         whether the server verifies the signature AT ALL).

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        max_attempts: Hard cap on requests this pass may send (covers all
            three checks combined; 0 disables).

    Returns:
        1 if a forged token was accepted, else 0.
    """
    state = ctx.state
    if max_attempts <= 0 or state.ir is None:
        return 0
    real_auth = state.auth_context
    if real_auth is None or not real_auth.token:
        return 0
    decoded = decode_jwt_unverified(real_auth.token)
    if decoded is None:
        return 0  # not a JWT (opaque bearer token, API key, etc.) -- nothing to forge
    header, payload = decoded

    target_op = None
    for op_id in ctx.status_codes_seen:
        if any(200 <= c < 300 for c in ctx.status_codes_seen[op_id]):
            target_op = next((o for o in state.ir.operations if o.op_id == op_id and o.security), None)
            if target_op is not None:
                break
    if target_op is None:
        return 0

    candidates: list[tuple[str, str]] = [("alg_none", forge_jwt_alg_none(payload, header_extra=header))]
    for secret in COMMON_JWT_HMAC_SECRETS:
        candidates.append((f"weak_secret:{secret}", forge_jwt_hs256(payload, secret, header_extra=header)))
    candidates.append(("bad_signature", forge_jwt_bad_signature(real_auth.token)))

    sent = 0
    for technique, forged_token in candidates:
        if sent >= max_attempts or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break
        state.auth_context = AuthContext(scheme=real_auth.scheme, token=forged_token)
        try:
            request = await _build_flow_request(agents, ctx, target_op, {})
            response = await _safe_send(agents["executor"], request, logger, ctx.state)
        finally:
            state.auth_context = real_auth
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        if response is None:
            continue
        ctx.status_codes_seen.setdefault(target_op.op_id, set()).add(response.status_code)

        if classify_jwt_forgery_accepted(response):
            bug = Bug(
                bug_id=str(uuid.uuid4()),
                type="jwt_weakness",
                severity=BugSeverity.CRITICAL,
                confidence=0.95,
                confirmation_tier=ConfirmationTier.CONFIRMED,
                operation=target_op.op_id,
                request=request,
                response=response,
                evidence={
                    "technique": technique,
                    "note": "A forged JWT (" + technique + ") was accepted as valid by a protected endpoint.",
                },
                suggested_followups=["jwt_manipulation"],
                timestamp=datetime.now(timezone.utc),
                reproducible=True,
            )
            state.bugs_found.append(bug)
            await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
            logger.info("jwt_weakness_finding", op_id=target_op.op_id, technique=technique)
            return 1
    return 0


async def _run_nosqli_auth_bypass_verification(
    ctx: _FlowCtx, agents: Any, max_attempts: int, login_hint: "re.Pattern[str]" = _LOGIN_PATH_HINT
) -> int:
    """Try NoSQL-operator-injection auth bypass against the login-like
    operation(s) the spec declares.

    Targets ONE operation class (an op whose path/op_id looks like a
    login/authenticate endpoint and whose request body has a
    username/password-shaped string field) rather than general fuzzing,
    exactly like the SQLi boolean probe targets string path/query params.
    A single ordinary (wrong-credentials) request establishes the
    baseline rejection; each candidate field is then retried once with an
    operator-object payload in its place. See classify_nosqli_bypass for
    the exact accept condition.

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        max_attempts: Hard cap on requests this pass may send (0 disables;
            costs 1 baseline + up to len(candidate fields) requests per
            login-like operation).

    Returns:
        How many NoSQL-injection auth-bypass findings were recorded.
    """
    state = ctx.state
    if max_attempts <= 0 or state.ir is None:
        return 0

    found = 0
    sent = 0
    # Login-shaped operations are tried first (highest value: a bypass
    # there means full account takeover) and any other write operation
    # whose body has a credential/identifier-shaped field is tried after,
    # within the same shared budget -- NoSQL operator injection isn't only
    # reachable through a login form (e.g. a Mongo-backed filter/search
    # body on a non-auth endpoint is just as exploitable).
    login_ops = [op for op in state.ir.operations if op.method.upper() == "POST" and login_hint.search(op.path + " " + op.op_id)]
    other_write_ops = [
        op for op in state.ir.operations
        if op.method.upper() in ("POST", "PUT", "PATCH") and op not in login_ops
    ]
    for op in login_ops + other_write_ops:
        if sent >= max_attempts or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break

        baseline_request = await _build_flow_request(agents, ctx, op, {})
        baseline_response = await _safe_send(agents["executor"], baseline_request, logger, ctx.state)
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        if baseline_response is None or not isinstance(baseline_request.body, dict):
            continue
        ctx.status_codes_seen.setdefault(op.op_id, set()).add(baseline_response.status_code)

        candidate_fields = nosqli_candidate_fields(baseline_request.body)
        for field_name in candidate_fields:
            if sent >= max_attempts or state.graph_state.budget_remaining <= 0 or _aborted(agents):
                break
            payload = NOSQLI_BYPASS_OPERATOR_PAYLOADS[0]
            probe_body = {**baseline_request.body, field_name: payload}
            probe_request = await _build_flow_request(agents, ctx, op, {})
            probe_request.body = probe_body  # operator object can't be expressed via a normal override value
            probe_response = await _safe_send(agents["executor"], probe_request, logger, ctx.state)
            sent += 1
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            if probe_response is None:
                continue
            ctx.status_codes_seen.setdefault(op.op_id, set()).add(probe_response.status_code)

            evidence = classify_nosqli_bypass(baseline_response, probe_response)
            if evidence is not None:
                found += 1
                bug = Bug(
                    bug_id=str(uuid.uuid4()),
                    type="nosql_injection_auth_bypass",
                    severity=BugSeverity.CRITICAL,
                    confidence=0.9,
                    confirmation_tier=ConfirmationTier.CONFIRMED,
                    operation=op.op_id,
                    request=probe_request,
                    response=probe_response,
                    evidence={"field": field_name, "payload": payload, **evidence},
                    suggested_followups=["auth_bypass"],
                    timestamp=datetime.now(timezone.utc),
                    reproducible=True,
                )
                state.bugs_found.append(bug)
                await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
                logger.info("nosqli_auth_bypass_finding", op_id=op.op_id, field=field_name)
                break  # one confirmed bypass per op is enough
    return found


async def _run_mass_assignment_state_verification(
    ctx: _FlowCtx, agents: Any, ops_by_id: dict[str, Any], max_requests: int
) -> int:
    """Upgrade (or discredit) every `mass_assignment` finding this run by
    actually re-reading the resource, instead of trusting the write
    response's own echo of the field it was just sent.

    The generic per-response `check_mass_assignment` detector (run inline
    on every write during normal probing) only has one response to look
    at: it already requires the field to be echoed back, but an echo
    alone doesn't prove the value was PERSISTED -- a framework can reflect
    an unrecognised field in its response before validation/persistence
    ever runs. This pass closes that gap with a genuinely independent
    check: one extra GET of the exact same resource, and
    classify_mass_assignment_persisted() decides whether the planted
    value is actually there now.

    Only fires when a GET operation sharing the EXACT SAME path template
    as the write exists (the common REST case: PUT /orders/{id} and GET
    /orders/{id}) -- the write request's own URL is simply replayed with
    the method changed to GET, so no new id-resolution logic is needed.
    Operations without such a matching GET are left as the write-response-
    only STRONG_CANDIDATE finding they already were; this pass only ever
    strengthens evidence, never fabricates it.

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        ops_by_id: op_id -> Operation lookup.
        max_requests: Cap on how many mass_assignment findings get the
            follow-up GET (0 disables; 1 request per finding).

    Returns:
        How many findings were upgraded to CONFIRMED via a verified,
        persisted state change.
    """
    state = ctx.state
    if max_requests <= 0 or state.ir is None:
        return 0

    confirmed = 0
    sent = 0
    for bug in state.bugs_found:
        if bug.type != "mass_assignment" or bug.evidence.get("state_verified"):
            continue
        if sent >= max_requests or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break
        write_op = ops_by_id.get(bug.operation)
        if write_op is None:
            continue
        read_op = _sibling_get_op(state, write_op)
        if read_op is None:
            bug.evidence["state_verified"] = False
            bug.evidence["state_verification_note"] = "no matching GET on the same path template to re-check with"
            continue

        probe = Request(
            request_id=str(uuid.uuid4()),
            op_id=read_op.op_id,
            method="GET",
            url=bug.request.url,
            headers={},
            query_params=dict(bug.request.query_params or {}),
            body=None,
            auth_context=state.auth_context,
            generation_strategy="state_verification",
        )
        response = await _safe_send(agents["executor"], probe, logger, ctx.state)
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        bug.evidence["state_verified"] = True
        if response is None:
            continue
        ctx.status_codes_seen.setdefault(read_op.op_id, set()).add(response.status_code)
        if not (200 <= response.status_code < 300):
            bug.evidence["state_verification_note"] = f"follow-up GET returned {response.status_code}"
            continue

        field = bug.evidence.get("field")
        value = bug.evidence.get("value")
        evidence = classify_mass_assignment_persisted(field, value, None, response.body)
        if evidence is not None:
            confirmed += 1
            bug.confirmation_tier = ConfirmationTier.CONFIRMED
            bug.confidence = 0.95
            bug.evidence.update(evidence)
            logger.info("mass_assignment_state_confirmed", op_id=write_op.op_id, field=field)
        else:
            # The write response echoed it, but a fresh read doesn't show
            # it -- demote rather than discard: still worth a human
            # glance (some fields take effect async, caching, etc.), but
            # this is no longer "confirmed by independent evidence".
            bug.confirmation_tier = ConfirmationTier.HEURISTIC_OBSERVATION
            bug.confidence = 0.3
            bug.evidence["state_verification_note"] = (
                "write response echoed the field, but a fresh GET of the same resource does not -- "
                "likely reflected, not persisted"
            )
            logger.info("mass_assignment_not_persisted", op_id=write_op.op_id, field=field)
    return confirmed


def _sibling_get_op(state: FuzzerState, write_op: Any) -> Optional[Any]:
    """A GET operation sharing the exact same path template as `write_op`
    (the common REST case: PUT /orders/{id} next to GET /orders/{id}),
    used to independently re-read a resource after writing to it.
    """
    return next(
        (o for o in state.ir.operations if o.op_id != write_op.op_id and o.method.upper() == "GET" and o.path == write_op.path),
        None,
    )


async def _run_mass_assignment_active_verification(
    ctx: _FlowCtx, agents: Any, store: ValueStore, ops_by_id: dict[str, Any], max_requests: int
) -> int:
    """Actively plant privileged-field values into write operations and
    check whether they persist -- the fix for two gaps the passive
    `check_mass_assignment` detector (run inline during normal probing)
    structurally can't cover:

    1. It only fires on fields the schema never DECLARED. crAPI's actual
       `update_order` vuln is the opposite: `price` is a legitimate,
       documented field (it has to be, since GET returns it) -- the bug is
       that the server accepts a client-supplied value for it on UPDATE
       rather than computing it itself. A declared-field check structurally
       cannot see this; it was built for the "isAdmin" case, not the
       "price" case this user specifically asked to cover.
    2. It's reactive: it only has something to check when payload_gen
       already happened to send a privileged field unprompted. Every
       shipped config here runs `probe_mode: valid` for the main
       dependency-discovery traffic (schema-valid values only, so a
       response is clean evidence about a dependency) -- which means an
       extra, schema-breaking field is unlikely to ever be generated by
       the normal flow in the first place. This pass doesn't wait for luck.

    For each write op this plants ONE privileged field at a time (declared
    fields first -- most likely to actually be accepted by a body
    validator, since they're legitimate fields -- then a short list of
    undeclared high-value guesses), using `privileged_candidate_fields` /
    `privilege_plant_value`, and verifies with the same independent-GET
    mechanism as the reactive pass above (`_sibling_get_op` +
    `classify_mass_assignment_persisted`). Only a persisted change is
    reported -- an echoed-but-not-persisted plant isn't reported as a
    finding at all here (there's no weaker "STRONG_CANDIDATE" tier to fall
    back to the way the reactive pass has, since this is deliberately
    engineered input, not an organically-observed response).

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        store: The shared ValueStore built up by Phase B/C -- needed to
            resolve a REAL id for id-bearing write ops (e.g. the order id
            in `PUT /orders/{order_id}`). Without this, an id-bearing
            operation would only get a spec-example placeholder id
            (`build_probe_request`'s behaviour with no override for that
            parameter), almost certainly 404ing against a resource that
            isn't the authenticated user's own -- which would silently
            make this pass useless for exactly the id-bearing update
            endpoints (update_order, update_profile_video) it exists to
            cover.
        ops_by_id: op_id -> Operation lookup.
        max_requests: Hard cap on requests this pass may send (0 disables;
            costs 1 write + 1 GET per field tried, so up to 2 requests per
            candidate field per operation).

    Returns:
        How many CONFIRMED mass_assignment findings were recorded.
    """
    state = ctx.state
    if max_requests <= 0 or state.ir is None:
        return 0

    found = 0
    sent = 0
    already_reported: set[tuple[str, str]] = {
        (b.operation, b.evidence.get("field")) for b in state.bugs_found if b.type == "mass_assignment"
    }
    for op in state.ir.operations:
        if op.method.upper() not in ("PUT", "PATCH", "POST"):
            continue
        read_op = _sibling_get_op(state, op)
        if read_op is None:
            continue  # nothing to independently verify against -- skip rather than report on the write's own echo

        # Fresh refuted/tried sets, same reasoning as BOLA above: this
        # pass asks "does a value we already know this op accepts also
        # accept a planted privileged field", not "find a new value" --
        # other consumers' refusal history is irrelevant here.
        id_overrides: dict[str, Any] = {}
        if required_id_params(op):
            id_overrides, id_uses = resolve_overrides(op, store, ctx.edge_index, set(), {})
            if not id_uses:
                continue  # no real id known for this op -- a placeholder id would just 404 and prove nothing

        for field in privileged_candidate_fields(op):
            if sent + 2 > max_requests or state.graph_state.budget_remaining < 2 or _aborted(agents):
                return found
            if (op.op_id, field) in already_reported:
                continue
            plant_value = privilege_plant_value(field)
            if plant_value is None:
                continue

            write_request = await _build_flow_request(agents, ctx, op, id_overrides)
            if not isinstance(write_request.body, dict):
                continue
            write_request.body = {**write_request.body, field: plant_value}
            write_response = await _safe_send(agents["executor"], write_request, logger, ctx.state)
            sent += 1
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            if write_response is None or not (200 <= write_response.status_code < 300):
                continue
            ctx.status_codes_seen.setdefault(op.op_id, set()).add(write_response.status_code)

            get_request = Request(
                request_id=str(uuid.uuid4()),
                op_id=read_op.op_id,
                method="GET",
                url=write_request.url,
                headers={},
                query_params=dict(write_request.query_params or {}),
                body=None,
                auth_context=state.auth_context,
                generation_strategy="mass_assignment_active_verification",
            )
            get_response = await _safe_send(agents["executor"], get_request, logger, ctx.state)
            sent += 1
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            if get_response is None or not (200 <= get_response.status_code < 300):
                continue
            ctx.status_codes_seen.setdefault(read_op.op_id, set()).add(get_response.status_code)

            evidence = classify_mass_assignment_persisted(field, plant_value, None, get_response.body)
            if evidence is not None:
                found += 1
                already_reported.add((op.op_id, field))
                bug = Bug(
                    bug_id=str(uuid.uuid4()),
                    type="mass_assignment",
                    severity=BugSeverity.HIGH,
                    confidence=0.95,
                    confirmation_tier=ConfirmationTier.CONFIRMED,
                    operation=op.op_id,
                    request=write_request,
                    response=write_response,
                    evidence={
                        **evidence,
                        "declared_in_schema": field in (
                            (op.request_body.properties or {}) if op.request_body and op.request_body.type == "object" else {}
                        ),
                        "state_verified": True,
                        "note": (
                            "Actively planted this privileged field's value on a write and confirmed via an "
                            "independent follow-up GET that it persisted -- the server accepted a client-"
                            "supplied value for a field it should be computing/authorizing itself."
                        ),
                    },
                    suggested_followups=["mass_assignment"],
                    timestamp=datetime.now(timezone.utc),
                    reproducible=True,
                )
                state.bugs_found.append(bug)
                await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
                logger.info("mass_assignment_active_confirmed", op_id=op.op_id, field=field)
    return found


# ---------------------------------------------------------------------------
# Edge-closure sweep: after every other pass, spend any remaining budget
# specifically on raising success_coverage_pct / edge_verification_pct --
# dependency-graph quality -- rather than on more detector variety. Many
# static_schema edges never get retried past Phase B's own attempt cap
# (max_attempts_per_op) simply because that cap was reached by OTHER
# consumers of the same operation first, not because the specific
# candidate was ever actually tried and refuted. This sweep targets
# exactly that: edges with a real, still-untried candidate value, ranked
# by confidence so the most-likely-real dependencies get first claim on
# whatever budget is left.
# ---------------------------------------------------------------------------


async def _run_edge_closure_sweep(
    ctx: _FlowCtx, agents: Any, store: ValueStore, ops_by_id: dict[str, Any], max_requests: int
) -> int:
    """Spend remaining budget retrying unverified edges' consumer operations
    with any real candidate value Phase B/C never got to, bypassing the
    per-operation attempt cap (this sweep IS the dedicated budget for it).

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        store: The shared ValueStore.
        ops_by_id: op_id -> Operation lookup.
        max_requests: Hard cap on requests this sweep may send (0 disables).

    Returns:
        How many previously-unverified edges got verified (RUNTIME_CONFIRMED
        or RUNTIME_DISCOVERED) by this sweep.
    """
    state = ctx.state
    if max_requests <= 0 or state.ir is None:
        return 0

    newly_verified = 0
    sent = 0
    # Highest-confidence unverified edges first: these are the ones most
    # likely to be real dependencies worth the extra request, and the ones
    # whose verification (or refutation) most changes edge_verification_pct's
    # reliability as a signal.
    unverified_edges = sorted(
        (e for e in state.dependency_edges if e.edge_type not in VERIFIED_EDGE_TYPES),
        key=lambda e: e.confidence,
        reverse=True,
    )
    tried_pairs: set[tuple[str, str]] = set()
    for edge in unverified_edges:
        if sent >= max_requests or state.graph_state.budget_remaining <= 0 or _aborted(agents):
            break
        if (edge.from_op, edge.to_op) in tried_pairs:
            continue
        consumer = ops_by_id.get(edge.to_op)
        if consumer is None:
            continue
        if not has_untried_candidate(consumer, store, ctx.edge_index, ctx.refuted, ctx.tried_by_param):
            continue
        tried_pairs.add((edge.from_op, edge.to_op))

        overrides, uses = resolve_overrides(consumer, store, ctx.edge_index, ctx.refuted, ctx.tried_by_param)
        if not uses:
            continue
        request = await _build_flow_request(agents, ctx, consumer, overrides)
        response = await _safe_send(agents["executor"], request, logger, ctx.state)
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        for use in uses:
            ctx.tried_by_param.setdefault((consumer.op_id, use.param), set()).add(str(use.value))
        if response is None:
            continue
        ctx.status_codes_seen.setdefault(consumer.op_id, set()).add(response.status_code)
        before_type = edge.edge_type
        await _record_flow_outcomes(ctx, consumer, overrides, uses, response)
        if edge.edge_type != before_type and edge.edge_type in VERIFIED_EDGE_TYPES:
            newly_verified += 1
    return newly_verified


async def _run_password_reset_verification(
    ctx: _FlowCtx, agents: Any, max_attempts: int, reset_hint: "re.Pattern[str]" = _RESET_PATH_HINT
) -> int:
    """Check a password-reset/forgot-password operation for user
    enumeration and for leaking its own reset secret in the response.

    Args:
        ctx: The run's _FlowCtx.
        agents: The FuzzerAgents mapping.
        max_attempts: Hard cap on requests (0 disables; costs 2 requests
            per reset-like operation found: a known-looking identifier and
            a random, effectively-guaranteed-unknown one).

    Returns:
        How many findings (enumeration + token leak combined) were
        recorded.
    """
    state = ctx.state
    if max_attempts <= 0 or state.ir is None:
        return 0

    found = 0
    sent = 0
    otp_verify_tried = False
    for op in state.ir.operations:
        if sent + 1 >= max_attempts or state.graph_state.budget_remaining < 2 or _aborted(agents):
            break

        # OTP-verify-shaped operation (distinct from the request-a-reset
        # operation above): a few wrong-code attempts with nothing in
        # between to establish whether the endpoint rate-limits/locks out
        # guessing at all. Not exhaustive brute force (that would cost far
        # more than this fuzzer's request budget allows) -- a STRONG_
        # CANDIDATE lead that every wrong guess in a short burst was
        # treated identically, not a proof the whole keyspace is open.
        if (
            not otp_verify_tried
            and op.method.upper() == "POST"
            and re.search(r"(?i)(otp|verify|confirm).*(code|otp)|\b(code|otp)\b", op.path + " " + op.op_id)
            and sent + 3 < max_attempts
            and state.graph_state.budget_remaining >= 3
        ):
            otp_verify_tried = True
            guesses = ["000000", "123456", "111111"]
            responses = []
            for guess in guesses:
                req = await _build_flow_request(agents, ctx, op, {})
                if isinstance(req.body, dict):
                    for key in list(req.body.keys()):
                        if re.search(r"(?i)(otp|code)", key):
                            req.body[key] = guess
                resp = await _safe_send(agents["executor"], req, logger, ctx.state)
                sent += 1
                state.requests_sent += 1
                state.graph_state.budget_remaining -= 1
                if resp is not None:
                    ctx.status_codes_seen.setdefault(op.op_id, set()).add(resp.status_code)
                    responses.append(resp)
            statuses = {r.status_code for r in responses}
            if len(responses) == len(guesses) and len(statuses) == 1 and statuses != {429}:
                found += 1
                bug = Bug(
                    bug_id=str(uuid.uuid4()),
                    type="otp_weak_rate_limiting",
                    severity=BugSeverity.HIGH,
                    confidence=0.5,
                    confirmation_tier=ConfirmationTier.STRONG_CANDIDATE,
                    operation=op.op_id,
                    request=req,
                    response=responses[-1],
                    evidence={
                        "attempts": len(guesses),
                        "statuses": sorted(statuses),
                        "note": (
                            f"{len(guesses)} consecutive wrong OTP/reset-code guesses in a row all got the "
                            "same non-429 response -- no visible lockout/rate-limiting in this short burst. "
                            "Lead only: a real brute-force would need far more attempts than this budget "
                            "allows to prove the full keyspace is reachable."
                        ),
                    },
                    suggested_followups=["replay"],
                    timestamp=datetime.now(timezone.utc),
                    reproducible=False,
                )
                state.bugs_found.append(bug)
                await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
                logger.info("otp_weak_rate_limiting_finding", op_id=op.op_id)
            continue

        if op.method.upper() != "POST" or not reset_hint.search(op.path + " " + op.op_id):
            continue

        known_request = await _build_flow_request(agents, ctx, op, {})
        known_response = await _safe_send(agents["executor"], known_request, logger, ctx.state)
        sent += 1
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        if known_response is None:
            continue
        ctx.status_codes_seen.setdefault(op.op_id, set()).add(known_response.status_code)

        leaked = check_reset_token_leak(known_response)
        if leaked:
            found += 1
            bug = Bug(
                bug_id=str(uuid.uuid4()),
                type="broken_password_reset",
                severity=BugSeverity.CRITICAL,
                confidence=0.9,
                confirmation_tier=ConfirmationTier.CONFIRMED,
                operation=op.op_id,
                request=known_request,
                response=known_response,
                evidence={
                    "leaked_fields": leaked,
                    "note": "The reset/verification secret itself is returned directly in the API response.",
                },
                suggested_followups=["auth_bypass"],
                timestamp=datetime.now(timezone.utc),
                reproducible=True,
            )
            state.bugs_found.append(bug)
            await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
            logger.info("broken_password_reset_finding", op_id=op.op_id, kind="token_leak")

        if isinstance(known_request.body, dict) and known_request.body and state.graph_state.budget_remaining > 0:
            random_body = {
                k: (f"nonexistent-{uuid.uuid4().hex[:12]}@example.invalid" if isinstance(v, str) else v)
                for k, v in known_request.body.items()
            }
            unknown_request = await _build_flow_request(agents, ctx, op, {})
            unknown_request.body = random_body
            unknown_response = await _safe_send(agents["executor"], unknown_request, logger, ctx.state)
            sent += 1
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            if unknown_response is not None:
                ctx.status_codes_seen.setdefault(op.op_id, set()).add(unknown_response.status_code)
                enum_evidence = classify_user_enumeration(known_response, unknown_response)
                if enum_evidence is not None:
                    found += 1
                    bug = Bug(
                        bug_id=str(uuid.uuid4()),
                        type="user_enumeration",
                        severity=BugSeverity.MEDIUM,
                        confidence=0.75,
                        confirmation_tier=ConfirmationTier.STRONG_CANDIDATE,
                        operation=op.op_id,
                        request=unknown_request,
                        response=unknown_response,
                        evidence=enum_evidence,
                        suggested_followups=["auth_bypass"],
                        timestamp=datetime.now(timezone.utc),
                        reproducible=True,
                    )
                    state.bugs_found.append(bug)
                    await _persist_bugs(agents["dependency"].neo4j, [bug], logger)
                    logger.info("broken_password_reset_finding", op_id=op.op_id, kind="user_enumeration")
    return found


async def _record_flow_outcomes(
    ctx: _FlowCtx, op: Any, overrides: dict[str, Any], uses: list[FlowUse], response: Any
) -> None:
    """Credit or blame producer edges after a request that used real values.

    Success needs three things before an edge counts as confirmed: the
    producer's value was actually placed in the request, the server
    answered 2xx, and (once per consumer parameter) a same-shaped fake
    value was rejected, proving the parameter is really validated. Without
    the last check any endpoint that ignores its input would "confirm"
    every candidate producer.

    Failures with a plain client error refute the producer for that
    parameter -- but only when exactly one real value was in play, so a
    bad value can't be blamed on the wrong producer.

    Args:
        ctx: The run's _FlowCtx.
        op: The consuming Operation.
        overrides: The overrides used to build the request.
        uses: What each override was drawn from.
        response: The Response received.
    """
    status = response.status_code
    if not 200 <= status < 300:
        client_error = 400 <= status < 500 and status not in (401, 403, 429)
        if client_error and len(uses) == 1:
            use = uses[0]
            ctx.refuted.add((op.op_id, use.param, use.group.op_id))
            edge = ctx.edge_index.get((use.group.op_id, op.op_id))
            if edge is not None and edge.edge_type not in VERIFIED_EDGE_TYPES:
                edge.alpha, edge.beta = beta_update(edge.alpha, edge.beta, success=False)
                edge.confidence = beta_confidence(edge.alpha, edge.beta)
        return

    for use in uses:
        key = (op.op_id, use.param)
        if key in ctx.ungated:
            continue
        if key not in ctx.gated:
            if ctx.control_probe:
                verdict = await _control_probe(ctx, op, overrides, use)
                if verdict is None:
                    continue
                if verdict is False:
                    ctx.ungated.add(key)
                    logger.info("parameter_not_validated", op_id=op.op_id, param=use.param)
                    continue
            ctx.gated.add(key)
        await _confirm_flow_edge(ctx, op, use)


# Dispatch of bug type -> the pure detector-check function from oracle.py
# that can be re-run against a fresh Response to see if the same signal
# still fires. Idempotency and semantic_anomaly are deliberately excluded:
# idempotency already reaches CONFIRMED without replay (see oracle.py), and
# replaying an LLM call just to re-verify an LLM finding would cost tokens
# for a check that doesn't actually strengthen non-deterministic evidence
# the way it does for a deterministic rule match.
_REPLAY_CHECKERS: dict[str, Any] = {
    "info_disclosure": lambda req, resp, op: bool(check_info_disclosure(resp)),
    "sensitive_field_exposure": lambda req, resp, op: bool(check_sensitive_field_exposure(resp)),
    "auth_bypass": lambda req, resp, op: check_auth_bypass(req, resp),
    "unexpected_input_acceptance": lambda req, resp, op: check_unexpected_input_acceptance(req, resp),
    "verbose_error": lambda req, resp, op: check_verbose_error(resp),
    "schema_violation": lambda req, resp, op: bool(
        check_schema_violation(resp, op.responses.get(str(resp.status_code)))
    ),
}


async def _replay_verify_bugs(
    bugs: list,
    request: Any,
    op: Any,
    executor: ExecutorAgent,
    state: FuzzerState,
    settings: Any,
    log: Any,
) -> None:
    """Attempt to promote eligible STRONG_CANDIDATE bugs to CONFIRMED by
    replaying the exact same request and re-checking the same detector.

    Mutates each eligible Bug in place (confirmation_tier, reproducible)
    and consumes budget/request-count for every replay actually sent.
    Ineligible or budget-exhausted bugs are left unchanged at
    STRONG_CANDIDATE -- this is a best-effort promotion, not a requirement.

    Args:
        bugs: The Bug findings just produced by OracleAgent.evaluate() for
            this Request/Response pair.
        request: The original Request that produced these bugs (replayed
            verbatim -- same URL, body, headers, query params).
        op: The Operation these bugs were observed on.
        executor: The ExecutorAgent to send replay requests through.
        state: The shared FuzzerState (budget_remaining is decremented for
            each replay sent, and requests_sent incremented, exactly like
            any other request the fuzzer sends).
        settings: The application Settings.
        log: A structlog logger to report replay failures on.
    """
    replay_cfg = (
        (getattr(settings, "agents", {}) or {}).get("oracle", {}).get("replay_verification", {})
        if settings
        else {}
    )
    if not replay_cfg.get("enabled", True):
        return
    allowed_methods = set(replay_cfg.get("methods", ["GET", "HEAD"]))
    if request.method.upper() not in allowed_methods:
        return

    attempts = replay_cfg.get("attempts", 2)
    min_severity_raw = replay_cfg.get("min_severity", "medium")
    from fuzzer.models import BugSeverity

    try:
        min_severity = BugSeverity(min_severity_raw)
    except ValueError:
        min_severity = BugSeverity.MEDIUM

    eligible = [
        bug
        for bug in bugs
        if bug.confirmation_tier == ConfirmationTier.STRONG_CANDIDATE
        and bug.type in _REPLAY_CHECKERS
        and severity_at_least(bug.severity, min_severity)
    ]
    if not eligible:
        return

    for bug in eligible:
        if state.graph_state.budget_remaining < attempts:
            log.info("replay_verification_skipped_budget", bug_id=bug.bug_id)
            continue

        checker = _REPLAY_CHECKERS[bug.type]
        all_reproduced = True
        for _ in range(attempts):
            try:
                replay_response = await executor.send(request)
                _log_exchange(state, request, replay_response)
            except Exception as exc:  # noqa: BLE001 - a failed replay just means "not confirmed"
                log.warning("replay_send_failed", bug_id=bug.bug_id, error=str(exc))
                _log_exchange(state, request, None, send_error=str(exc))
                all_reproduced = False
                break
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            if not checker(request, replay_response, op):
                all_reproduced = False
                break

        if all_reproduced:
            bug.confirmation_tier = ConfirmationTier.CONFIRMED
            bug.reproducible = True
            log.info("bug_replay_confirmed", bug_id=bug.bug_id, bug_type=bug.type)


def _recompute_coverage_metrics(
    state: FuzzerState,
    probed_op_ids: set[str],
    covered_op_ids: set[str],
    status_codes_seen: dict[str, set[int]],
    runtime_edges: list[tuple[str, str]],
) -> None:
    """Recompute every field of GraphState's coverage vector from the
    orchestrator's current tracking state.

    Args:
        state: The shared FuzzerState (state.graph_state is updated in
            place).
        probed_op_ids: op_ids that have received at least one request so
            far this run.
        covered_op_ids: op_ids that have received at least one successful
            (2xx) response so far this run.
        status_codes_seen: op_id -> set of distinct HTTP status codes
            observed for that operation so far this run.
        runtime_edges: (from_op, to_op) pairs for every edge that has been
            runtime-verified so far (RUNTIME_CONFIRMED or
            RUNTIME_DISCOVERED), used for chain_coverage_pct.
    """
    total_ops = len(state.ir.operations) if state.ir else 0
    if total_ops == 0:
        return

    state.graph_state.attempted_coverage_pct = len(probed_op_ids) / total_ops * 100.0
    state.graph_state.success_coverage_pct = len(covered_op_ids) / total_ops * 100.0
    state.graph_state.coverage_pct = state.graph_state.success_coverage_pct

    if probed_op_ids:
        state.graph_state.status_diversity_score = sum(
            len(status_codes_seen.get(op_id, set())) for op_id in probed_op_ids
        ) / len(probed_op_ids)
    else:
        state.graph_state.status_diversity_score = 0.0

    total_edges = state.graph_state.num_edges
    if total_edges:
        verified = state.graph_state.edges_by_type.get(
            EdgeType.RUNTIME_CONFIRMED, 0
        ) + state.graph_state.edges_by_type.get(EdgeType.RUNTIME_DISCOVERED, 0)
        state.graph_state.edge_verification_pct = min(verified / total_edges * 100.0, 100.0)
    else:
        state.graph_state.edge_verification_pct = 0.0

    if runtime_edges:
        both_covered = sum(
            1 for (from_op, to_op) in runtime_edges if from_op in covered_op_ids and to_op in covered_op_ids
        )
        state.graph_state.chain_coverage_pct = both_covered / len(runtime_edges) * 100.0
    else:
        state.graph_state.chain_coverage_pct = 0.0


async def _persist_bugs(neo4j: Any, bugs: list, log: Any) -> None:
    """Best-effort persist a batch of newly-found bugs to Neo4j.

    Args:
        neo4j: A Neo4jClient instance, or None to skip persistence entirely
            (e.g. no Neo4j configured for this run).
        bugs: The Bug findings to persist.
        log: A structlog logger to report persistence failures on.
    """
    if neo4j is None or not bugs:
        return
    for bug in bugs:
        try:
            await neo4j.add_bug(bug)
        except Exception as exc:  # noqa: BLE001 - persistence is best-effort
            log.warning("bug_persist_failed", bug_id=bug.bug_id, error=str(exc))


def _control_probe_severity(artifact_kind: str) -> BugSeverity:
    """Map an artifact kind to the severity of a differential-probe finding
    where a control value of the same shape was also accepted.

    Args:
        artifact_kind: The Artifact.kind that failed to gate access.

    Returns:
        CRITICAL for auth-material kinds (token/cookie -- effectively an
        auth bypass), HIGH for identifier kinds (id/uuid -- the classic
        IDOR pattern), MEDIUM otherwise.
    """
    if artifact_kind in ("token", "cookie"):
        return BugSeverity.CRITICAL
    if artifact_kind in ("id", "uuid"):
        return BugSeverity.HIGH
    return BugSeverity.MEDIUM


def _control_probe_followups(artifact_kind: str) -> list[str]:
    """Map an artifact kind to suggested follow-up mutations for a
    differential-probe finding.

    Args:
        artifact_kind: The Artifact.kind that failed to gate access.

    Returns:
        ["idor"] for identifier kinds, ["auth_bypass"] for auth-material
        kinds, [] otherwise.
    """
    if artifact_kind in ("id", "uuid"):
        return ["idor"]
    if artifact_kind in ("token", "cookie"):
        return ["auth_bypass"]
    return []


def _should_stop_low_info_gain(
    num_probed: int, num_total_ops: int, last_best_score: float, threshold: float
) -> bool:
    """Decide whether Phase B should stop early because remaining
    edge-verification opportunities aren't worth their request cost.

    Args:
        num_probed: How many distinct operations have been probed at
            least once so far.
        num_total_ops: Total operations in the target API.
        last_best_score: The information-gain score of the most recently
            selected candidate (0.0 means either nothing was scored, or
            the last pick was an epsilon-exploration choice that bypassed
            scoring).
        threshold: The configured info_gain_threshold.

    Returns:
        True only once every operation has at least attempted coverage
        AND the last real score was positive but below threshold (a score
        of exactly 0.0 is treated as "not yet meaningfully scored" rather
        than "definitely not worth it," to avoid stopping prematurely
        before graph_reasoner has actually had a chance to rank anything).
    """
    if num_total_ops == 0 or num_probed < num_total_ops:
        return False
    return 0.0 < last_best_score < threshold


_AUTH_HEADER_NAMES = {"authorization", "x-api-key", "api-key", "cookie", "x-auth-token"}
_REDACTED = "***REDACTED***"


def _redact_auth_headers(headers: dict[str, str]) -> dict[str, str]:
    """Replace credential-bearing header VALUES with a fixed marker before
    a request goes into the written-out request/response log.

    The log is meant to be something you can attach to a bug report or
    hand to a teammate without also handing them a live, still-valid
    session token/API key/cookie -- the header NAME stays (so you can
    still see which auth mechanism was used), only the value is redacted.

    Args:
        headers: The request's actual headers as sent.

    Returns:
        A new dict, same keys, with any header in `_AUTH_HEADER_NAMES`
        (case-insensitive) replaced by `_REDACTED`.
    """
    return {k: (_REDACTED if k.lower() in _AUTH_HEADER_NAMES else v) for k, v in headers.items()}


def _log_exchange(
    state: FuzzerState, request: Any, response: Optional[Any], send_error: Optional[str] = None
) -> None:
    """Append one request/response pair to `state.request_log`.

    Called from the one universal send choke point (`_safe_send`) plus the
    one standalone replay-verification send path, so this captures every
    single request issued anywhere in the run -- Phase B/C dependency
    probing, BOLA, SQLi, JWT, NoSQLi, BFLA, mass assignment, the edge-
    closure sweep, unauthenticated-access replay, OTP bursts, password-
    reset checks, and bug-replay verification -- with no per-pass wiring
    needed beyond what already existed.

    Args:
        state: The run's FuzzerState (request_log lives on it).
        request: The Request that was (attempted to be) sent.
        response: The Response received, or None if the send failed.
        send_error: A short description of the failure, if `response` is
            None because the send itself raised (as opposed to a normal
            HTTP error status, which is just `response.status_code`).
    """
    state.request_log.append(
        RequestLogEntry(
            sequence=len(state.request_log) + 1,
            timestamp=response.timestamp if response is not None else datetime.now(timezone.utc),
            method=getattr(request, "method", "?"),
            endpoint=getattr(request, "url", "?"),
            op_id=getattr(request, "op_id", "?"),
            generation_strategy=getattr(request, "generation_strategy", None),
            request_headers=_redact_auth_headers(getattr(request, "headers", {}) or {}),
            request_query_params=dict(getattr(request, "query_params", {}) or {}),
            request_body=getattr(request, "body", None),
            response_status=response.status_code if response is not None else None,
            response_headers=dict(response.headers) if response is not None else {},
            response_body=response.body if response is not None else None,
            latency_ms=response.latency_ms if response is not None else None,
            send_error=send_error,
        )
    )


async def _safe_send(executor: ExecutorAgent, request: Any, log: Any, state: Optional[FuzzerState] = None) -> Optional[Any]:
    """Send a Request, converting any failure into a logged None instead of
    letting it propagate and crash the whole run.

    A single malformed or transiently-failing request (a circuit breaker
    trip, a connection reset, or -- before sanitize_header_value() existed
    -- an illegal header value the HTTP client refuses to even transmit)
    should not take down hours of otherwise-successful probing. The caller
    is expected to still charge this attempt against the request budget
    (to guarantee forward progress even if something keeps producing
    unsendable requests) and move on to the next candidate.

    Args:
        executor: The ExecutorAgent to send through.
        request: The Request to send.
        log: A structlog logger to report the failure on.
        state: The run's FuzzerState, if available -- when given, this
            exchange (success or failure) is appended to
            `state.request_log` so the full-traffic log stays complete
            with zero extra wiring at each of this function's call sites
            beyond passing `ctx.state` through. Optional (rather than
            required) only so this function still works in a context with
            no FuzzerState handy; every call site in this file does pass
            it.

    Returns:
        The Response on success, or None if send() raised.
    """
    try:
        response = await executor.send(request)
        if state is not None:
            _log_exchange(state, request, response)
        return response
    except Exception as exc:  # noqa: BLE001 - any send failure should degrade gracefully, not crash the run
        log.warning("request_send_failed_skipping", op_id=getattr(request, "op_id", "?"), error=str(exc))
        if state is not None:
            _log_exchange(state, request, None, send_error=str(exc))
        return None


async def run_fuzzer(settings: Any, source: str) -> FuzzerState:
    """Run the complete pipeline against a target API: Phase A (zero-request
    static discovery from the OAS spec), Phase B (producer-first probing of
    every operation, feeding real values from earlier responses into later
    requests), and Phase C (layered artifact-propagation discovery).

    What counts as a confirmed dependency
    -------------------------------------
    An edge A -> B is promoted to RUNTIME_CONFIRMED (or created as
    RUNTIME_DISCOVERED when the spec never predicted it) only when a value
    that A really returned was placed into B's request, B answered 2xx, and
    a same-shaped fake value was rejected by B (so B's parameter is truly
    validated). A client-error answer to a real value refutes that
    producer for that parameter instead.

    Phase C still finds dependencies the spec never declared: every
    artifact (id/token/cookie/url/etag/cursor) extracted from a live
    response is tried against every other operation with a plausibly
    matching parameter that has no already-known edge, with the same
    differential control check. Layers stop when a full pass finds no new
    candidates (convergence) or max_discovery_layers/budget is reached.

    The run also ends early if the executor reports it must stop (a
    Retry-After too long to wait out, or credentials that keep failing).

    Args:
        settings: The application Settings.
        source: URL or local file path to the target's OpenAPI spec.

    Returns:
        The final FuzzerState, with `bugs_found`, `artifacts`, and
        `graph_state` (including any RUNTIME_DISCOVERED edges) populated
        from everything discovered across all phases.
    """
    compiled_graph, agents = build_graph(settings, source)
    try:
        return await _run_fuzzer_phases(settings, compiled_graph, agents)
    finally:
        try:
            await agents["executor"].close()
        except Exception as exc:  # noqa: BLE001 - closing is best-effort
            logger.warning("executor_close_failed", error=str(exc))


async def _run_fuzzer_phases(settings: Any, compiled_graph: Any, agents: FuzzerAgents) -> FuzzerState:
    """Body of run_fuzzer(), split out so the HTTP client is always closed."""
    initial_state = FuzzerState()
    result = await compiled_graph.ainvoke({"fuzzer_state": initial_state})
    state: FuzzerState = result["fuzzer_state"]

    if state.ir is None:
        logger.warning("fuzzer_run_aborted_no_ir")
        return state

    dep_cfg = (getattr(settings, "dependency_discovery", {}) or {}) if settings else {}
    max_requests = dep_cfg.get("max_probing_requests", 150)
    max_discovery_layers = dep_cfg.get("max_discovery_layers", 3)
    max_attempts_per_op = dep_cfg.get("max_attempts_per_op", 4)
    phase_c_type_filter = dep_cfg.get("phase_c_type_filter", True)
    zero_success_abort_after = int(dep_cfg.get("zero_success_abort_after", 20))
    max_bola_requests = int(dep_cfg.get("max_bola_requests", 50))
    max_sqli_probe_ops = int(dep_cfg.get("max_sqli_probe_ops", 15))
    attempt_time_based_sqli = bool(dep_cfg.get("attempt_time_based_sqli", False))
    max_time_based_sqli_ops = int(dep_cfg.get("max_time_based_sqli_ops", 3))
    control_probe_on_confirm = dep_cfg.get("control_probe_on_confirm", True)
    max_unauth_requests = int(dep_cfg.get("max_unauth_requests", 25))
    max_bfla_requests = int(dep_cfg.get("max_bfla_requests", 20))
    max_jwt_attempts = int(dep_cfg.get("max_jwt_attempts", 12))
    max_nosqli_attempts = int(dep_cfg.get("max_nosqli_attempts", 12))
    max_password_reset_attempts = int(dep_cfg.get("max_password_reset_attempts", 6))
    max_mass_assignment_verify_requests = int(dep_cfg.get("max_mass_assignment_verify_requests", 20))
    max_mass_assignment_active_requests = int(dep_cfg.get("max_mass_assignment_active_requests", 40))
    max_edge_closure_requests = int(dep_cfg.get("max_edge_closure_requests", 80))
    bfla_hint = _compile_hint(dep_cfg, "bfla_path_hints", _PRIVILEGED_PATH_HINT)
    login_hint = _compile_hint(dep_cfg, "login_path_hints", _LOGIN_PATH_HINT)
    reset_hint = _compile_hint(dep_cfg, "reset_path_hints", _RESET_PATH_HINT)

    _apply_exclusions(state, dep_cfg)
    ops_by_id = {op.op_id: op for op in state.ir.operations}
    state.graph_state.budget_remaining = max_requests
    _recount_graph_state(state)

    known_pairs: set[tuple[str, str]] = {(e.from_op, e.to_op) for e in state.dependency_edges}
    for key in state.known_edge_pairs:
        from_op, _, to_op = key.partition("->")
        if from_op and to_op and from_op in ops_by_id and to_op in ops_by_id:
            known_pairs.add((from_op, to_op))

    payload_gen = agents["payload_gen"]
    auth = agents["auth"]
    store = ValueStore(identifier_names=collect_identifier_field_names(state.ir))
    payload_gen.value_store = store
    try:
        second_identity: Optional[AuthContext] = await _acquire_second_identity(auth)
    except Exception as exc:  # noqa: BLE001 - a configured-but-broken second identity shouldn't abort the run
        logger.warning("second_identity_acquire_failed", error=str(exc))
        second_identity = None
    ctx = _FlowCtx(
        state=state,
        agents=agents,
        valid_mode=getattr(payload_gen, "probe_mode", "valid") == "valid",
        control_probe=bool(control_probe_on_confirm),
        edge_index={(e.from_op, e.to_op): e for e in state.dependency_edges},
        known_pairs=known_pairs,
        second_identity=second_identity,
    )

    seen_artifact_keys: set[tuple[str, str, str]] = set()

    def _record_new_artifacts(new_artifacts: list[Artifact]) -> list[Artifact]:
        """Merge newly extracted artifacts into state.artifacts, returning
        only the ones not already seen this run (dedup by kind+value+source).
        """
        fresh: list[Artifact] = []
        for artifact in new_artifacts:
            dedup_key = (artifact.kind, str(artifact.value), artifact.source_op)
            if dedup_key in seen_artifact_keys:
                continue
            seen_artifact_keys.add(dedup_key)
            state.artifacts.append(artifact)
            fresh.append(artifact)
        return fresh

    probed_op_ids: set[str] = set()
    covered_op_ids: set[str] = set()
    op_attempts: dict[str, int] = {}
    status_histogram: Counter = Counter()
    pending_candidates: list[tuple[str, str, Artifact, str]] = []

    def _refresh_metrics() -> None:
        _recount_graph_state(state)
        _recompute_coverage_metrics(
            state,
            probed_op_ids,
            covered_op_ids,
            ctx.status_codes_seen,
            verified_pairs(state.dependency_edges),
        )

    async def _handle_findings(request: Any, response: Any, op: Any) -> None:
        """Run the oracle on a Request/Response pair and persist what it finds."""
        bugs = await agents["oracle"].evaluate(request, response, op)
        state.bugs_found.extend(bugs)
        await _replay_verify_bugs(bugs, request, op, agents["executor"], state, settings, logger)
        await _persist_bugs(agents["dependency"].neo4j, bugs, logger)

    # ---- Phase B: producer-first probing with real values flowed in ----
    while state.should_continue and state.graph_state.budget_remaining > 0 and not _aborted(agents):
        next_op = await _select_next_op_coverage_first(
            agents, state, ctx, store, probed_op_ids, covered_op_ids, op_attempts, max_attempts_per_op
        )
        if next_op is None:
            state.should_continue = False
            break

        await auth.ensure_fresh(state)
        if auth.should_give_up():
            agents["executor"].abort_reason = (
                "proactive auth refresh failed repeatedly -- credentials are "
                "permanently rejected, not just momentarily flaky"
            )
            logger.warning("auth_refresh_give_up", component="orchestrator")
            break

        if ctx.valid_mode:
            overrides, uses = resolve_overrides(
                next_op,
                store,
                ctx.edge_index,
                ctx.refuted,
                ctx.tried_by_param,
                {p.name: p.schema_.type for p in next_op.parameters},
            )
            request = await payload_gen.build_probe_request(next_op, state, overrides)
        else:
            overrides, uses = {}, []
            request = await payload_gen.build_request(next_op, state)
        for use in uses:
            ctx.tried_by_param.setdefault((next_op.op_id, use.param), set()).add(use.group.key)

        response = await _safe_send(agents["executor"], request, logger, ctx.state)
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        probed_op_ids.add(next_op.op_id)
        op_attempts[next_op.op_id] = op_attempts.get(next_op.op_id, 0) + 1
        if response is None:
            continue
        state.last_response = response
        ctx.status_codes_seen.setdefault(next_op.op_id, set()).add(response.status_code)
        status_histogram[response.status_code] += 1
        is_success = 200 <= response.status_code < 300
        logger.info(
            "probe_result",
            op_id=next_op.op_id,
            status=response.status_code,
            real_values_used=len(uses),
        )
        if is_success:
            covered_op_ids.add(next_op.op_id)
            store.record(next_op, response.body)

        await _handle_findings(request, response, next_op)

        if uses:
            await _record_flow_outcomes(ctx, next_op, overrides, uses, response)
        _refresh_metrics()

        if not covered_op_ids and zero_success_abort_after > 0 and state.requests_sent >= zero_success_abort_after:
            # Not one 2xx after a fair number of probes means something
            # systematic (credentials, account/app restrictions, wrong base
            # URL) -- not something more probing can fix. Stop and say why
            # instead of burning the whole budget and reporting findings
            # that are really just error responses.
            logger.error(
                "no_successful_responses",
                requests_sent=state.requests_sent,
                status_codes=dict(status_histogram),
                hint="Check credentials/scopes, the API's access rules for this account or app, "
                "and base_url. Run scripts/spotify_check.py for a raw view of the responses.",
            )
            state.should_continue = False
            break

        if is_success:
            fresh_artifacts = _record_new_artifacts(extract_artifacts(response, next_op.op_id))
            if fresh_artifacts:
                new_candidates = discover_novel_candidates(fresh_artifacts, state.ir, ctx.known_pairs)
                for candidate in new_candidates:
                    ctx.known_pairs.add((candidate[0], candidate[1]))
                pending_candidates.extend(new_candidates)

    # ---- Phase C: layered artifact-propagation discovery ----
    layer = 1
    while (
        pending_candidates
        and state.graph_state.budget_remaining > 0
        and layer <= max_discovery_layers
        and not _aborted(agents)
    ):
        this_layer, pending_candidates = pending_candidates, []
        logger.info("discovery_layer_start", layer=layer, candidates=len(this_layer))

        for producer_op, consumer_op, artifact, param_name in this_layer:
            if state.graph_state.budget_remaining <= 0 or _aborted(agents):
                break
            consumer = ops_by_id.get(consumer_op)
            if consumer is None:
                continue
            if (producer_op, consumer_op) in ctx.edge_index:
                # Phase B (or an earlier candidate this layer) already
                # established this pair after the candidate was queued.
                continue
            if _is_self_lockout_risk(consumer):
                # Same self-lockout risk as the ordinary Phase B sweep --
                # Phase C's artifact propagation is a second, independent
                # path that can select a consumer operation with a real,
                # valid value with no further gate, so it needs this same
                # guard rather than inheriting it from
                # `_select_next_op_coverage_first`.
                continue

            if phase_c_type_filter and artifact.kind in ("id", "uuid"):
                # An album id fed to a show/episode/chapter id is a certain
                # 404 that would cost two requests (probe + control) and
                # can only produce noise. Phase B already tests every
                # resource-compatible pairing with real values, so Phase C
                # keeps its budget for cross-type, token, cursor, URL and
                # ETag candidates. Set phase_c_type_filter: false to
                # restore the unfiltered behaviour (e.g. to hunt for
                # IDOR-style acceptance of the wrong resource type).
                noun = param_noun(consumer, param_name)
                if noun is not None and not any(
                    group.matches_noun(noun) for group in store.groups_for(producer_op)
                ):
                    continue

            await auth.ensure_fresh(state)
            if auth.should_give_up():
                agents["executor"].abort_reason = (
                    "proactive auth refresh failed repeatedly -- credentials are "
                    "permanently rejected, not just momentarily flaky"
                )
                logger.warning("auth_refresh_give_up", component="orchestrator")
                break
            request = await _build_flow_request(agents, ctx, consumer, {param_name: artifact.value})
            response = await _safe_send(agents["executor"], request, logger, ctx.state)
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            probed_op_ids.add(consumer_op)
            if response is None:
                continue
            state.last_response = response
            ctx.status_codes_seen.setdefault(consumer_op, set()).add(response.status_code)
            if 200 <= response.status_code < 300:
                covered_op_ids.add(consumer_op)
                store.record(consumer, response.body)
            _refresh_metrics()

            await _handle_findings(request, response, consumer)

            pair_key = f"{producer_op}->{consumer_op}"
            prior = state.edge_beliefs.get(pair_key, {"alpha": 1.0, "beta": 1.0})
            new_alpha, new_beta = beta_update(
                prior["alpha"], prior["beta"], success=(200 <= response.status_code < 300)
            )
            state.edge_beliefs[pair_key] = {"alpha": new_alpha, "beta": new_beta}

            if not (200 <= response.status_code < 300):
                continue

            is_genuine_dependency = True
            if state.graph_state.budget_remaining > 0 and not _aborted(agents):
                control_value = generate_control_value(artifact)
                control_request = await _build_flow_request(
                    agents, ctx, consumer, {param_name: control_value}
                )
                control_response = await _safe_send(agents["executor"], control_request, logger, ctx.state)
                state.requests_sent += 1
                state.graph_state.budget_remaining -= 1

                if control_response is not None:
                    ctx.status_codes_seen.setdefault(consumer_op, set()).add(control_response.status_code)

                if control_response is not None and 200 <= control_response.status_code < 300:
                    # A structurally-similar but definitely-wrong value was
                    # ALSO accepted -- this field isn't actually gated on
                    # the real artifact's value. Not a genuine dependency;
                    # more importantly, this is itself a validation-gap
                    # finding, confirmed by direct empirical observation
                    # (no replay needed -- we already have two consistent
                    # live results this run).
                    is_genuine_dependency = False
                    prior2 = state.edge_beliefs.get(pair_key, {"alpha": 1.0, "beta": 1.0})
                    new_alpha2, new_beta2 = beta_update(prior2["alpha"], prior2["beta"], success=False)
                    state.edge_beliefs[pair_key] = {"alpha": new_alpha2, "beta": new_beta2}
                    control_bug = Bug(
                        bug_id=str(uuid.uuid4()),
                        type="differential_validation_gap",
                        severity=_control_probe_severity(artifact.kind),
                        confidence=1.0,
                        confirmation_tier=ConfirmationTier.CONFIRMED,
                        operation=consumer_op,
                        request=control_request,
                        response=control_response,
                        evidence={
                            "artifact_kind": artifact.kind,
                            "field": param_name,
                            "note": (
                                "A control value of the same shape as a real artifact was "
                                "ALSO accepted (2xx) -- this field is not actually validated "
                                "against the real artifact's value."
                            ),
                        },
                        suggested_followups=_control_probe_followups(artifact.kind),
                        timestamp=datetime.now(timezone.utc),
                        reproducible=True,
                    )
                    state.bugs_found.append(control_bug)
                    await _persist_bugs(agents["dependency"].neo4j, [control_bug], logger)
                    logger.info(
                        "differential_validation_gap_found",
                        from_op=producer_op,
                        to_op=consumer_op,
                        artifact_kind=artifact.kind,
                        field=param_name,
                    )

            if not is_genuine_dependency:
                continue

            edge_alpha, edge_beta = beta_seed_prior(0.95, prior_strength=20.0)
            new_edge = DependencyEdge(
                from_op=producer_op,
                to_op=consumer_op,
                edge_type=EdgeType.RUNTIME_DISCOVERED,
                confidence=beta_confidence(edge_alpha, edge_beta),
                alpha=edge_alpha,
                beta=edge_beta,
                discovery_method="artifact_propagation",
                evidence={"artifact_kind": artifact.kind, "field": param_name, "layer": layer},
            )
            state.dependency_edges.append(new_edge)
            ctx.edge_index[(producer_op, consumer_op)] = new_edge
            _refresh_metrics()
            logger.info(
                "novel_dependency_discovered",
                from_op=producer_op,
                to_op=consumer_op,
                artifact_kind=artifact.kind,
                field=param_name,
                layer=layer,
            )
            if agents["dependency"].neo4j is not None:
                try:
                    await agents["dependency"].neo4j.add_edge(new_edge)
                except Exception as exc:  # noqa: BLE001 - persistence is best-effort
                    logger.warning("novel_edge_persist_failed", error=str(exc))

            fresh_artifacts = _record_new_artifacts(extract_artifacts(response, consumer_op))
            if fresh_artifacts:
                next_candidates = discover_novel_candidates(fresh_artifacts, state.ir, ctx.known_pairs)
                for candidate in next_candidates:
                    ctx.known_pairs.add((candidate[0], candidate[1]))
                pending_candidates.extend(next_candidates)

        layer += 1

    _refresh_metrics()

    # ---- Dependency-graph quality first, per the stated priority: raise
    # success_coverage_pct / edge_verification_pct before spending budget
    # on more detector variety. ----

    # ---- Edge-closure sweep: retry unverified high-confidence edges with
    # any untried real candidate, bypassing the per-op attempt cap. ----
    if max_edge_closure_requests > 0 and not _aborted(agents):
        closed = await _run_edge_closure_sweep(ctx, agents, store, ops_by_id, max_edge_closure_requests)
        _refresh_metrics()
        if closed:
            logger.info("edge_closure_sweep_complete", edges_newly_verified=closed)

    # ---- BOLA probing: replay id-bearing requests under a second identity ----
    if ctx.second_identity is not None:
        bola_found = await _run_bola_probes(ctx, agents, store, ops_by_id, max_bola_requests)
        if bola_found:
            logger.info("bola_probing_complete", findings=bola_found)

    # ---- Mass assignment, active: deterministically plant privileged
    # fields (price, balance, refund_amount, is_admin, ...) into every
    # write op with a same-path GET to verify against -- declared-in-
    # schema fields included (the real update_order/price case), not just
    # payload_gen's organic undeclared-field hits. Runs BEFORE the
    # reactive pass below so the reactive pass's dedup sees what this one
    # already confirmed. ----
    if max_mass_assignment_active_requests > 0 and not _aborted(agents):
        ma_active_found = await _run_mass_assignment_active_verification(
            ctx, agents, store, ops_by_id, max_mass_assignment_active_requests
        )
        if ma_active_found:
            logger.info("mass_assignment_active_verification_complete", findings=ma_active_found)

    # ---- Mass assignment, reactive: confirm-or-demote any mass_assignment
    # finding payload_gen's own fuzz-mode traffic happened to surface
    # (organic undeclared-field hits the active pass above wouldn't try,
    # since its guess list is deliberately short) with a fresh,
    # independent GET of the resource. ----
    if max_mass_assignment_verify_requests > 0 and not _aborted(agents):
        ma_confirmed = await _run_mass_assignment_state_verification(
            ctx, agents, ops_by_id, max_mass_assignment_verify_requests
        )
        if ma_confirmed:
            logger.info("mass_assignment_state_verification_complete", confirmed=ma_confirmed)

    # ---- SQLi verification: differential boolean (+ optional time-based) ----
    if max_sqli_probe_ops > 0 and not _aborted(agents):
        sqli_bool_found, sqli_time_found = await _run_sqli_verification(
            ctx, agents, store, max_sqli_probe_ops, attempt_time_based_sqli, max_time_based_sqli_ops
        )
        if sqli_bool_found or sqli_time_found:
            logger.info(
                "sqli_verification_complete", boolean_findings=sqli_bool_found, time_based_findings=sqli_time_found
            )

    # ---- NoSQL injection / NoSQL-operator auth bypass on login-like ops ----
    if max_nosqli_attempts > 0 and not _aborted(agents):
        nosqli_found = await _run_nosqli_auth_bypass_verification(ctx, agents, max_nosqli_attempts, login_hint)
        if nosqli_found:
            logger.info("nosqli_verification_complete", findings=nosqli_found)

    # ---- JWT weaknesses: alg:none, weak-secret forgery, signature bypass ----
    if max_jwt_attempts > 0 and not _aborted(agents):
        jwt_found = await _run_jwt_verification(ctx, agents, max_jwt_attempts)
        if jwt_found:
            logger.info("jwt_verification_complete", findings=jwt_found)

    # ---- Unauthenticated access: replay known-good requests with no auth ----
    if max_unauth_requests > 0 and not _aborted(agents):
        unauth_found = await _run_unauthenticated_access_probes(
            ctx, agents, covered_op_ids, ops_by_id, max_unauth_requests
        )
        if unauth_found:
            logger.info("unauthenticated_access_verification_complete", findings=unauth_found)

    # ---- BFLA: can the second identity reach admin/debug/internal paths? ----
    if ctx.second_identity is not None and max_bfla_requests > 0 and not _aborted(agents):
        bfla_found = await _run_bfla_probes(ctx, agents, ops_by_id, max_bfla_requests, bfla_hint)
        if bfla_found:
            logger.info("bfla_verification_complete", findings=bfla_found)

    # ---- Broken password reset: token leak + user enumeration + OTP burst ----
    if max_password_reset_attempts > 0 and not _aborted(agents):
        reset_found = await _run_password_reset_verification(ctx, agents, max_password_reset_attempts, reset_hint)
        if reset_found:
            logger.info("password_reset_verification_complete", findings=reset_found)

    if agents["executor"].abort_reason is not None:
        logger.warning("fuzzer_run_stopped_early", reason=agents["executor"].abort_reason)

    if agents["dependency"].neo4j is not None:
        try:
            marked = await agents["dependency"].neo4j.mark_vulnerable_paths()
            logger.info("vulnerability_paths_marked", count=marked)
        except Exception as exc:  # noqa: BLE001 - best-effort graph enrichment
            logger.warning("mark_vulnerable_paths_failed", error=str(exc))

    logger.info(
        "fuzzer_run_complete",
        requests_sent=state.requests_sent,
        bugs_found=len(state.bugs_found),
        artifacts_found=len(state.artifacts),
        edges_confirmed=state.graph_state.edges_by_type.get(EdgeType.RUNTIME_CONFIRMED, 0),
        novel_edges_discovered=state.graph_state.edges_by_type.get(EdgeType.RUNTIME_DISCOVERED, 0),
        discovery_layers_run=layer - 1,
        stopped_early=state.requests_sent < max_requests and agents["executor"].abort_reason is not None,
    )
    return state


def _flatten_scalar_fields(prefix: str, node: Any) -> list[tuple[str, Any]]:
    """Recursively flatten a response body into dotted-key scalar values.

    Only hashable scalar leaves (str/int/float/bool/None) are emitted --
    nested dicts/lists are descended into rather than recorded directly,
    since Python sets (as used by mine_response()) require hashable
    members, and a raw dict/list value would raise TypeError there. This
    also means a match on a *nested* field (e.g. a Pet's `category.id`)
    is still captured, not just top-level fields.

    Args:
        prefix: The dotted-key prefix built up so far (starts as just the
            op_id at the top-level call).
        node: The current subtree (a full response body on the initial
            call, or a nested value on recursive calls).

    Returns:
        A list of (dotted_key, scalar_value) pairs for every scalar leaf
        found in node.
    """
    if isinstance(node, dict):
        pairs: list[tuple[str, Any]] = []
        for key, value in node.items():
            pairs.extend(_flatten_scalar_fields(f"{prefix}.{key}", value))
        return pairs
    if isinstance(node, list):
        pairs = []
        for i, item in enumerate(node):
            pairs.extend(_flatten_scalar_fields(f"{prefix}[{i}]", item))
        return pairs
    return [(prefix, node)]


def _reconstruct_candidate_edges(state: FuzzerState) -> list:
    """Build DependencyEdge stand-ins from state.graph_state.unverified_edges
    for mine_response() to check against during Phase B.

    Args:
        state: The shared FuzzerState.

    Returns:
        A list of DependencyEdge objects with a neutral 0.5 confidence
        prior (see GraphReasonerAgent._reconstruct_edges for the same
        pattern and its rationale).
    """
    from fuzzer.models import DependencyEdge, EdgeType

    edges = []
    for key in state.graph_state.unverified_edges:
        from_op, _, to_op = key.partition("->")
        if from_op and to_op:
            edges.append(
                DependencyEdge(
                    from_op=from_op,
                    to_op=to_op,
                    edge_type=EdgeType.STATIC_SCHEMA,
                    confidence=0.5,
                    discovery_method="reconstructed",
                )
            )
    return edges