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


def static_schema_match(ir: IR) -> list[DependencyEdge]:
    """Section 7.1: match operation A's response fields against operation
    B's parameters by name similarity + type compatibility.

    Args:
        ir: The parsed Intermediate Representation.

    Returns:
        A list of candidate DependencyEdge objects (edge_type=STATIC_SCHEMA).
    """
    edges: list[DependencyEdge] = []
    for op_a in ir.operations:
        produced = collect_response_fields(op_a)
        for op_b in ir.operations:
            if op_a.op_id == op_b.op_id:
                continue
            for param in op_b.parameters:
                for prod_name, prod_type in produced.items():
                    name_sim = normalized_name_similarity(prod_name, param.name)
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

    merged: list[DependencyEdge] = []
    for (from_op, to_op), group in groups.items():
        methods = sorted({e.discovery_method for e in group})
        combined_evidence: dict[str, Any] = {}
        for e in group:
            combined_evidence.update(e.evidence)
        merged_confidence = merge_confidence(group)
        alpha, beta = beta_seed_prior(merged_confidence)
        merged.append(
            DependencyEdge(
                from_op=from_op,
                to_op=to_op,
                edge_type=group[0].edge_type if len(group) == 1 else EdgeType.STATIC_SCHEMA,
                confidence=merged_confidence,
                alpha=alpha,
                beta=beta,
                evidence=combined_evidence,
                discovery_method="+".join(methods),
            )
        )
    return merged


def mine_response(
    response_body: Any, candidate_edges: list[DependencyEdge], produced_values: dict[str, Any]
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
        if isinstance(value, (str, int, float, bool)) or value is None
        if value in leaf_values
    }
    matching_ops = {key.split(".", 1)[0] for key in matching_keys}

    for edge in candidate_edges:
        if edge.confidence >= 1.0:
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
            ["static_schema", "semantic", "llm_inference", "path_hierarchy", "example_mining"],
        )
        llm_cfg = (getattr(settings, "llm", {}) or {}) if settings else {}
        self._llm_model: str = (llm_cfg.get("models") or {}).get("main", "qwen2.5-coder:7b")
        max_probing = (
            (getattr(settings, "dependency_discovery", {}) or {}).get("max_probing_requests", 100)
            if settings
            else 100
        )
        self._max_probing_requests = max_probing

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

        pass_map = {
            "static_schema": _run_static,
            "semantic": _run_semantic,
            "path_hierarchy": _run_path,
            "example_mining": _run_examples,
            "llm_inference": _run_llm,
        }

        async with anyio.create_task_group() as tg:
            for strategy in self._strategies:
                runner = pass_map.get(strategy)
                if runner is not None:
                    tg.start_soon(runner)

        all_edges = [edge for edges in results.values() for edge in edges]
        merged = merge_edges(all_edges)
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