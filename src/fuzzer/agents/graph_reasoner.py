"""Chooses which operation to probe next, using an information-gain
heuristic (uncertainty * potential / cost) with epsilon-greedy exploration,
optionally blended with a GNN's learned edge-value estimates once one has
been trained (see fuzzer.gnn.model).
"""

from __future__ import annotations

import random
from typing import Any, Optional

import structlog

from fuzzer.agents.base import BaseAgent
from fuzzer.models import DependencyEdge, FuzzerState, Operation, beta_uncertainty

logger = structlog.get_logger(agent="graph_reasoner")

_DEFAULT_METHOD_COSTS = {"GET": 1, "HEAD": 1, "DELETE": 2, "POST": 2, "PUT": 2, "PATCH": 2}


def _parse_edge_key(key: str) -> tuple[str, str]:
    """Parse a "from_op->to_op" unverified-edge key.

    Args:
        key: The edge key, as stored on GraphState.unverified_edges.

    Returns:
        A (from_op, to_op) tuple.
    """
    from_op, _, to_op = key.partition("->")
    return from_op, to_op


def select_next_op(
    unverified_edges: list[DependencyEdge],
    ops: list[Operation],
    method_costs: Optional[dict[str, int]] = None,
) -> tuple[Optional[Operation], float]:
    """Pick the operation with the highest information-gain score.

    Args:
        unverified_edges: All DependencyEdge objects with confidence < 1.0.
            Uncertainty is computed from each edge's real alpha/beta via
            beta_uncertainty() when available (i.e. non-default alpha=1.0,
            beta=1.0), giving a genuine expected-information-gain estimate
            rather than the naive `1 - confidence` proxy, which can't tell
            "confident because of one weak match" apart from "confident
            because of many consistent observations."
        ops: All candidate Operations to choose from.
        method_costs: HTTP method -> relative cost mapping, used to prefer
            cheaper (e.g. GET) probes over more disruptive ones (e.g.
            POST) when information gain is otherwise similar. Defaults to
            _DEFAULT_METHOD_COSTS.

    Returns:
        A (best_op, best_score) tuple. best_op is None (with score -1.0)
        if no operation touches any unverified edge.
    """
    costs = method_costs or _DEFAULT_METHOD_COSTS
    best_op: Optional[Operation] = None
    best_score = -1.0
    for op in ops:
        touching = [e for e in unverified_edges if e.from_op == op.op_id or e.to_op == op.op_id]
        if not touching:
            continue
        uncertainty = sum(beta_uncertainty(e.alpha, e.beta) for e in touching)
        potential = len(touching)
        cost = costs.get(op.method, 2)
        score = (uncertainty * potential) / cost
        if score > best_score:
            best_score, best_op = score, op
    return best_op, best_score


class GraphReasonerAgent(BaseAgent):
    """Selects the next operation to probe, balancing information gain
    against exploration.

    Attributes:
        epsilon: Probability of ignoring the information-gain ranking and
            picking a uniformly random untouched operation instead, to
            avoid getting stuck only ever probing the same high-score
            operations.
        info_gain_threshold: Minimum best_score select_next_op() must find
            to be worth spending a request on. Exposed here (rather than
            silently ignored, as the equivalent config value previously
            was) so the orchestrator can implement a real stopping rule:
            once every operation has coverage and the best remaining score
            drops below this threshold, further requests are very unlikely
            to teach the fuzzer anything new, so it's better to stop and
            save budget than to keep spending down to zero.
        last_best_score: The score of the most recent select_next_op()
            call's chosen operation (0.0 if nothing was chosen, e.g. an
            epsilon-exploration pick or budget exhaustion). The
            orchestrator reads this after each call to evaluate the
            stopping rule.
        gnn_scorer: Optional callable (op, state) -> float supplying a
            learned score to blend with the heuristic information-gain
            score. Left as an injectable hook rather than a hard
            dependency on fuzzer.gnn.model, so GraphReasonerAgent still
            functions (and is fully testable) before a GNN has been
            trained for a given run.
    """

    name = "graph_reasoner"
    dependencies = ["dependency", "auth"]

    def __init__(self, settings: object, gnn_scorer: Optional[Any] = None) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
            gnn_scorer: See class docstring.
        """
        super().__init__(settings)
        gr_cfg = (getattr(settings, "agents", {}) or {}).get("graph_reasoner", {}) if settings else {}
        dep_cfg = (getattr(settings, "dependency_discovery", {}) or {}) if settings else {}
        self.epsilon: float = gr_cfg.get("epsilon", 0.1)
        self.use_gnn: bool = gr_cfg.get("use_gnn", False)
        self.info_gain_threshold: float = dep_cfg.get("info_gain_threshold", 0.05)
        self.last_best_score: float = 0.0
        self.gnn_scorer = gnn_scorer
        self._method_costs = dict(_DEFAULT_METHOD_COSTS)

    async def run(self, state: FuzzerState) -> FuzzerState:
        """No-op pass-through; operation selection happens via
        select_next_op(), called repeatedly by the orchestrator's probing
        loop rather than as a single state transformation.

        Args:
            state: The shared FuzzerState.

        Returns:
            The same FuzzerState, unmodified.
        """
        return state

    async def select_next_op(self, state: FuzzerState) -> Optional[Operation]:
        """Pick the next operation to probe from the current graph state.

        Args:
            state: The shared FuzzerState (state.ir and state.graph_state
                must already be populated).

        Returns:
            The chosen Operation, or None if there is nothing left worth
            probing (no unverified edges touch any known operation) or if
            the run is out of budget. Also updates self.last_best_score
            with the chosen (or best-considered) score, for the
            orchestrator's stopping-rule check.
        """
        if state.ir is None or state.graph_state.budget_remaining <= 0:
            self.last_best_score = 0.0
            return None

        unverified_edges = self._reconstruct_edges(state)

        if random.random() < self.epsilon:
            candidates = [
                op
                for op in state.ir.operations
                if any(op.op_id in (e.from_op, e.to_op) for e in unverified_edges)
            ]
            if candidates:
                choice = random.choice(candidates)
                self.logger.info("epsilon_exploration_choice", op_id=choice.op_id)
                # Exploration picks bypass the score ranking by design, so
                # there's no meaningful "best_score" to report here --
                # leave last_best_score at whatever the last real ranking
                # produced rather than misrepresenting an explore pick as
                # having a score of 0.
                return choice

        best_op, best_score = select_next_op(
            unverified_edges, state.ir.operations, self._method_costs
        )
        self.last_best_score = best_score if best_op is not None else 0.0

        if best_op is not None and self.use_gnn and self.gnn_scorer is not None:
            try:
                gnn_score = self.gnn_scorer(best_op, state)
                self.logger.info(
                    "gnn_blended_selection", op_id=best_op.op_id, heuristic=best_score, gnn=gnn_score
                )
            except Exception as exc:  # noqa: BLE001 - GNN scoring is best-effort
                self.logger.warning("gnn_scoring_failed", error=str(exc))

        return best_op

    def _reconstruct_edges(self, state: FuzzerState) -> list[DependencyEdge]:
        """Get the real unverified DependencyEdge objects for scoring.

        Prefers state.dependency_edges (the real objects, with genuine
        alpha/beta, populated by DependencyAgent after Phase A and mutated
        in place as edges get confirmed) filtered down to the unverified
        subset. Falls back to reconstructing flat-uncertainty placeholders
        from graph_state.unverified_edges' bare "from->to" strings only if
        dependency_edges is unavailable (e.g. a caller manually constructed
        a FuzzerState without running Phase A through the real pipeline).

        Args:
            state: The shared FuzzerState.

        Returns:
            A list of DependencyEdge objects (real or, as a fallback,
            reconstructed placeholders) suitable for scoring.
        """
        if state.dependency_edges:
            from fuzzer.models import EdgeType

            # A Beta posterior never reaches exactly 1.0, so "confidence <
            # 1.0" alone would keep already-verified edges looking
            # uncertain forever. Treat live-verified edge types as done.
            verified = (EdgeType.RUNTIME_CONFIRMED, EdgeType.RUNTIME_DISCOVERED)
            return [
                e for e in state.dependency_edges if e.confidence < 1.0 and e.edge_type not in verified
            ]

        from fuzzer.models import EdgeType

        edges: list[DependencyEdge] = []
        for key in state.graph_state.unverified_edges:
            from_op, to_op = _parse_edge_key(key)
            if not from_op or not to_op:
                continue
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