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

import uuid
from datetime import datetime, timezone
from typing import Any, Optional, TypedDict

import structlog
from langgraph.graph import END, StateGraph

from fuzzer.agents.auth import AuthAgent
from fuzzer.agents.dependency import DependencyAgent, mine_response
from fuzzer.agents.executor import ExecutorAgent
from fuzzer.agents.graph_reasoner import GraphReasonerAgent, select_next_op
from fuzzer.agents.oracle import (
    OracleAgent,
    check_auth_bypass,
    check_info_disclosure,
    check_rate_limiting,
    check_schema_violation,
    check_sensitive_field_exposure,
    check_unexpected_input_acceptance,
    check_verbose_error,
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
    Bug,
    BugSeverity,
    ConfirmationTier,
    DependencyEdge,
    EdgeType,
    FuzzerState,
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
        return await auth.acquire_token(auth.session_cache.get("__last_scheme__") or _fallback_scheme())

    def _fallback_scheme():
        from fuzzer.models import AuthScheme

        return AuthScheme.NONE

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


async def _select_next_op_coverage_first(graph_reasoner: Any, state: FuzzerState, probed_op_ids: set) -> Any:
    """Pick the next operation to probe, prioritizing coverage over
    dependency-edge verification.

    GraphReasonerAgent.select_next_op() alone ranks purely by information
    gain on *uncertain* edges -- but a static-analysis pass can resolve an
    edge to full confidence (e.g. an exact field-name match) without a
    single request ever being sent, making that edge (and the operations
    touching only it) invisible to that ranking. On a graph with many
    already-confident edges, this starves coverage: the same handful of
    operations with genuinely uncertain edges get re-selected over and
    over while most operations are never probed at all -- directly
    contradicting the goal of maximizing coverage per request spent.

    This wrapper fixes that by treating "every operation gets exercised at
    least once" as the first-class goal: while any operation remains
    unprobed, pick among unprobed operations only (using info-gain to
    choose the most interesting one when there's a choice, so dependency
    learning still benefits where possible). Only once every operation has
    been probed at least once does budget shift to graph_reasoner's normal
    edge-verification re-probing.

    Args:
        graph_reasoner: The GraphReasonerAgent instance.
        state: The shared FuzzerState.
        probed_op_ids: Set of op_ids probed so far this run (mutated by
            the caller after each probe, not by this function).

    Returns:
        The chosen Operation, or None if there is nothing left to probe.
    """
    if state.ir is None:
        return None

    unprobed = [op for op in state.ir.operations if op.op_id not in probed_op_ids]
    if unprobed:
        unverified_edges = graph_reasoner._reconstruct_edges(state)
        best_op, _ = select_next_op(unverified_edges, unprobed, graph_reasoner._method_costs)
        return best_op if best_op is not None else unprobed[0]

    return await graph_reasoner.select_next_op(state)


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
    "rate_limiting_observed": lambda req, resp, op: check_rate_limiting(resp),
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
            except Exception as exc:  # noqa: BLE001 - a failed replay just means "not confirmed"
                log.warning("replay_send_failed", bug_id=bug.bug_id, error=str(exc))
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


async def _safe_send(executor: ExecutorAgent, request: Any, log: Any) -> Optional[Any]:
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

    Returns:
        The Response on success, or None if send() raised.
    """
    try:
        return await executor.send(request)
    except Exception as exc:  # noqa: BLE001 - any send failure should degrade gracefully, not crash the run
        log.warning("request_send_failed_skipping", op_id=getattr(request, "op_id", "?"), error=str(exc))
        return None


async def run_fuzzer(settings: Any, source: str) -> FuzzerState:
    """Run the complete pipeline against a target API: Phase A (zero-request
    static discovery from the OAS spec), Phase B (coverage-first probing of
    every operation), and Phase C (layered artifact-propagation discovery).

    Phase C is what finds dependencies the OAS spec never declared: every
    artifact (id/token/cookie/url/etag/cursor) extracted from a live
    response during Phase B or a prior Phase C layer is actively tried
    against every other operation with a plausibly-matching parameter that
    has no already-known edge. A successful (2xx) result confirms a new
    RUNTIME_DISCOVERED edge and feeds that response's own artifacts into
    the next layer -- so a login token that unlocks an admin endpoint,
    whose response reveals an internal resource id, which itself unlocks a
    third endpoint, gets discovered across three layers without the spec
    ever mentioning any of it. Layers stop when a full pass finds no new
    candidates (convergence) or max_discovery_layers/budget is reached.

    Args:
        settings: The application Settings.
        source: URL or local file path to the target's OpenAPI spec.

    Returns:
        The final FuzzerState, with `bugs_found`, `artifacts`, and
        `graph_state` (including any RUNTIME_DISCOVERED edges) populated
        from everything discovered across all phases.
    """
    compiled_graph, agents = build_graph(settings, source)

    initial_state = FuzzerState()
    result = await compiled_graph.ainvoke({"fuzzer_state": initial_state})
    state: FuzzerState = result["fuzzer_state"]

    if state.ir is None:
        logger.warning("fuzzer_run_aborted_no_ir")
        return state

    ops_by_id = {op.op_id: op for op in state.ir.operations}

    dep_cfg = (getattr(settings, "dependency_discovery", {}) or {}) if settings else {}
    max_requests = dep_cfg.get("max_probing_requests", 150)
    max_discovery_layers = dep_cfg.get("max_discovery_layers", 3)
    state.graph_state.budget_remaining = max_requests

    known_pairs: set[tuple[str, str]] = set()
    for key in state.known_edge_pairs:
        from_op, _, to_op = key.partition("->")
        if from_op and to_op:
            known_pairs.add((from_op, to_op))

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

    produced_values: dict[str, Any] = {}
    probed_op_ids: set[str] = set()
    covered_op_ids: set[str] = set()
    status_codes_seen: dict[str, set[int]] = {}
    runtime_edges: list[tuple[str, str]] = []
    pending_candidates: list[tuple[str, str, Artifact, str]] = []

    # ---- Phase B: coverage-first probing of every OAS-declared operation ----
    while state.should_continue and state.graph_state.budget_remaining > 0:
        next_op = await _select_next_op_coverage_first(agents["graph_reasoner"], state, probed_op_ids)
        if next_op is None:
            state.should_continue = False
            break

        reasoner = agents["graph_reasoner"]
        if _should_stop_low_info_gain(
            len(probed_op_ids), len(state.ir.operations), reasoner.last_best_score, reasoner.info_gain_threshold
        ):
            logger.info(
                "phase_b_stopping_low_info_gain",
                best_score=reasoner.last_best_score,
                threshold=reasoner.info_gain_threshold,
                requests_sent=state.requests_sent,
            )
            state.should_continue = False
            break

        request = await agents["payload_gen"].build_request(next_op, state)
        response = await _safe_send(agents["executor"], request, logger)
        state.requests_sent += 1
        state.graph_state.budget_remaining -= 1
        probed_op_ids.add(next_op.op_id)
        if response is None:
            continue
        state.last_response = response
        status_codes_seen.setdefault(next_op.op_id, set()).add(response.status_code)
        if 200 <= response.status_code < 300:
            covered_op_ids.add(next_op.op_id)
        _recompute_coverage_metrics(state, probed_op_ids, covered_op_ids, status_codes_seen, runtime_edges)

        if response.body is not None:
            for key, value in _flatten_scalar_fields(f"{next_op.op_id}", response.body):
                produced_values[key] = value

        bugs = await agents["oracle"].evaluate(request, response, next_op)
        state.bugs_found.extend(bugs)
        await _replay_verify_bugs(bugs, request, next_op, agents["executor"], state, settings, logger)
        await _persist_bugs(agents["dependency"].neo4j, bugs, logger)

        candidate_edges = [
            e
            for e in _reconstruct_candidate_edges(state)
            if next_op.op_id in (e.from_op, e.to_op)
        ]
        newly_confirmed = mine_response(response.body, candidate_edges, produced_values)
        for edge in newly_confirmed:
            key = f"{edge.from_op}->{edge.to_op}"
            if key in state.graph_state.unverified_edges:
                state.graph_state.unverified_edges.remove(key)
            # Note: we can't decrement whichever bucket this edge's TRUE
            # original discovery method occupied in edges_by_type, since
            # _reconstruct_candidate_edges() only produces a placeholder
            # edge_type (always STATIC_SCHEMA) for scoring purposes, not
            # the real stored one -- so edges_by_type may slightly
            # double-count a confirmed edge under both its original type
            # and RUNTIME_CONFIRMED. edge_verification_pct's cap at 100%
            # in _recompute_coverage_metrics() guards against this
            # producing a nonsensical percentage; the underlying count is
            # still directionally correct (it only ever goes up as more
            # edges get confirmed).
            state.graph_state.edges_by_type[EdgeType.RUNTIME_CONFIRMED] = (
                state.graph_state.edges_by_type.get(EdgeType.RUNTIME_CONFIRMED, 0) + 1
            )
            runtime_edges.append((edge.from_op, edge.to_op))
            if agents["dependency"].neo4j is not None:
                try:
                    await agents["dependency"].neo4j.add_edge(edge)
                except Exception as exc:  # noqa: BLE001 - persistence is best-effort
                    logger.warning("edge_confirmation_persist_failed", error=str(exc))

        fresh_artifacts = _record_new_artifacts(extract_artifacts(response, next_op.op_id))
        if fresh_artifacts:
            new_candidates = discover_novel_candidates(fresh_artifacts, state.ir, known_pairs)
            for candidate in new_candidates:
                known_pairs.add((candidate[0], candidate[1]))
            pending_candidates.extend(new_candidates)

    # ---- Phase C: layered artifact-propagation discovery ----
    layer = 1
    while (
        pending_candidates
        and state.graph_state.budget_remaining > 0
        and layer <= max_discovery_layers
    ):
        this_layer, pending_candidates = pending_candidates, []
        logger.info("discovery_layer_start", layer=layer, candidates=len(this_layer))

        for producer_op, consumer_op, artifact, param_name in this_layer:
            if state.graph_state.budget_remaining <= 0:
                break
            consumer = ops_by_id.get(consumer_op)
            if consumer is None:
                continue

            request = await agents["payload_gen"].build_request_with_override(
                consumer, state, param_name, artifact.value
            )
            response = await _safe_send(agents["executor"], request, logger)
            state.requests_sent += 1
            state.graph_state.budget_remaining -= 1
            probed_op_ids.add(consumer_op)
            if response is None:
                continue
            state.last_response = response
            status_codes_seen.setdefault(consumer_op, set()).add(response.status_code)
            if 200 <= response.status_code < 300:
                covered_op_ids.add(consumer_op)
            _recompute_coverage_metrics(state, probed_op_ids, covered_op_ids, status_codes_seen, runtime_edges)

            bugs = await agents["oracle"].evaluate(request, response, consumer)
            state.bugs_found.extend(bugs)
            await _replay_verify_bugs(bugs, request, consumer, agents["executor"], state, settings, logger)
            await _persist_bugs(agents["dependency"].neo4j, bugs, logger)

            pair_key = f"{producer_op}->{consumer_op}"
            prior = state.edge_beliefs.get(pair_key, {"alpha": 1.0, "beta": 1.0})
            new_alpha, new_beta = beta_update(
                prior["alpha"], prior["beta"], success=(200 <= response.status_code < 300)
            )
            state.edge_beliefs[pair_key] = {"alpha": new_alpha, "beta": new_beta}

            if not (200 <= response.status_code < 300):
                continue

            is_genuine_dependency = True
            if state.graph_state.budget_remaining > 0:
                control_value = generate_control_value(artifact)
                control_request = await agents["payload_gen"].build_request_with_override(
                    consumer, state, param_name, control_value
                )
                control_response = await _safe_send(agents["executor"], control_request, logger)
                state.requests_sent += 1
                state.graph_state.budget_remaining -= 1

                if control_response is None:
                    # Couldn't complete the differential check this round --
                    # fall back to treating the real-artifact match as
                    # genuine rather than manufacturing a finding from an
                    # inconclusive control probe.
                    pass
                else:
                    status_codes_seen.setdefault(consumer_op, set()).add(control_response.status_code)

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
            state.graph_state.num_edges += 1
            state.graph_state.edges_by_type[EdgeType.RUNTIME_DISCOVERED] = (
                state.graph_state.edges_by_type.get(EdgeType.RUNTIME_DISCOVERED, 0) + 1
            )
            runtime_edges.append((producer_op, consumer_op))
            _recompute_coverage_metrics(state, probed_op_ids, covered_op_ids, status_codes_seen, runtime_edges)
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
                next_candidates = discover_novel_candidates(fresh_artifacts, state.ir, known_pairs)
                for candidate in next_candidates:
                    known_pairs.add((candidate[0], candidate[1]))
                pending_candidates.extend(next_candidates)

        layer += 1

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
        novel_edges_discovered=state.graph_state.edges_by_type.get(EdgeType.RUNTIME_DISCOVERED, 0),
        discovery_layers_run=layer - 1,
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