"""Async Neo4j client: the graph-storage layer for operations, dependency
edges, and bugs.

Implements the exact schema-init statements (Section 8) and the exact
add_edge() MERGE pattern (Section 8) required by the spec.
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from neo4j import AsyncDriver, AsyncGraphDatabase

from fuzzer.models import Bug, DependencyEdge, EdgeType, GraphState, Operation

logger = structlog.get_logger(agent="neo4j_client")

_SCHEMA_STATEMENTS = [
    "CREATE CONSTRAINT op_id_unique IF NOT EXISTS FOR (o:Operation) REQUIRE o.op_id IS UNIQUE",
    "CREATE CONSTRAINT service_name_unique IF NOT EXISTS FOR (s:Service) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT bug_id_unique IF NOT EXISTS FOR (b:Bug) REQUIRE b.bug_id IS UNIQUE",
    "CREATE INDEX edge_type_idx IF NOT EXISTS FOR ()-[e:DEPENDS_ON]-() ON (e.edge_type)",
    "CREATE INDEX edge_confidence_idx IF NOT EXISTS FOR ()-[e:DEPENDS_ON]-() ON (e.confidence)",
]

_ADD_EDGE_CYPHER = """
MATCH (a:Operation {op_id: $from_op})
MATCH (b:Operation {op_id: $to_op})
MERGE (a)-[e:DEPENDS_ON {edge_type: $edge_type}]->(b)
ON CREATE SET
  e.confidence = $confidence,
  e.evidence = $evidence_json,
  e.discovery_method = $discovery_method,
  e.traversal_count = 0
ON MATCH SET
  e.confidence = CASE WHEN e.confidence < $confidence THEN $confidence ELSE e.confidence END
"""


class Neo4jClient:
    """Async driver wrapper targeting the Fuzzer's graph storage layer."""

    def __init__(self, uri: str, user: str, password: str, database: str | None = None) -> None:
        """Initialize the client.

        Args:
            uri: Bolt URI of the Neo4j instance (e.g. "bolt://localhost:7687",
                or AuraDB's "neo4j+s://xxxx.databases.neo4j.io").
            user: Neo4j username.
            password: Neo4j password.
            database: Target database name. Leave as None (the default) to
                let the driver auto-resolve the server's default database
                via routing -- this is what AuraDB (and most single-database
                setups) actually needs, since AuraDB instances don't
                reliably use the literal name "neo4j" for their default
                database. Only set this explicitly if you know your
                instance's real database name (e.g. a self-hosted
                multi-database Neo4j setup) and are hitting ambiguous-
                routing issues without it.
        """
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(uri, auth=(user, password))
        self._database = database or None

    def _session(self):
        """Open a session, targeting a specific database only if one was
        explicitly configured; otherwise let the driver auto-resolve the
        server's default database.

        Returns:
            An async context manager yielding a Session.
        """
        if self._database:
            return self._driver.session(database=self._database)
        return self._driver.session()

    async def init_schema(self) -> None:
        """Idempotently create constraints and indexes (Section 8)."""
        async with self._session() as session:
            for statement in _SCHEMA_STATEMENTS:
                await session.run(statement)
        logger.info("neo4j_schema_initialized", database=self._database)

    async def add_service(self, name: str, base_url: str) -> None:
        """Create or update a Service node.

        Args:
            name: Unique service name.
            base_url: Root URL the service is reachable at.
        """
        async with self._session() as session:
            await session.run(
                "MERGE (s:Service {name: $name}) SET s.base_url = $base_url",
                name=name,
                base_url=base_url,
            )

    async def add_operation(self, op: Operation) -> None:
        """Create or update a single Operation node and link it to its Service.

        For bulk loads, prefer add_operations_batch() -- this single-item
        method still does one network round trip per call.

        Args:
            op: The Operation to persist.
        """
        await self.add_operations_batch([op])

    async def add_operations_batch(self, ops: list[Operation]) -> None:
        """Create or update many Operation nodes (and their Service links)
        in a single network round trip via UNWIND.

        Args:
            ops: The Operations to persist. All must share the same
                `service` value pattern used elsewhere in this run (each
                op's own `.service` field is used per-row, so a mixed
                batch across services is fine).
        """
        if not ops:
            return
        rows = [
            {
                "op_id": op.op_id,
                "method": op.method,
                "path": op.path,
                "service": op.service,
                "description": op.description or "",
                "deprecated": op.deprecated,
                "tags": op.tags,
            }
            for op in ops
        ]
        async with self._session() as session:
            await session.run(
                """
                UNWIND $rows AS row
                MERGE (o:Operation {op_id: row.op_id})
                SET o.method = row.method,
                    o.path = row.path,
                    o.service = row.service,
                    o.description = row.description,
                    o.deprecated = row.deprecated,
                    o.tags = row.tags
                WITH o, row
                MATCH (s:Service {name: row.service})
                MERGE (s)-[:EXPOSES]->(o)
                """,
                rows=rows,
            )

    async def add_edge(self, edge: DependencyEdge) -> None:
        """Persist a single DependencyEdge.

        For bulk loads, prefer add_edges_batch() -- this single-item
        method still does one network round trip per call.

        Args:
            edge: The DependencyEdge to persist.
        """
        await self.add_edges_batch([edge])

    async def add_edges_batch(self, edges: list[DependencyEdge]) -> None:
        """Persist many DependencyEdges in a single network round trip via
        UNWIND, using the same MERGE-and-raise-confidence-on-match
        semantics as the original per-edge add_edge().

        Args:
            edges: The DependencyEdge objects to persist.
        """
        if not edges:
            return
        rows = [
            {
                "from_op": e.from_op,
                "to_op": e.to_op,
                "edge_type": e.edge_type.value,
                "confidence": e.confidence,
                "evidence_json": json.dumps(e.evidence),
                "discovery_method": e.discovery_method,
            }
            for e in edges
        ]
        async with self._session() as session:
            await session.run(
                """
                UNWIND $rows AS row
                MATCH (a:Operation {op_id: row.from_op})
                MATCH (b:Operation {op_id: row.to_op})
                MERGE (a)-[e:DEPENDS_ON {edge_type: row.edge_type}]->(b)
                ON CREATE SET
                  e.confidence = row.confidence,
                  e.evidence = row.evidence_json,
                  e.discovery_method = row.discovery_method,
                  e.traversal_count = 0
                ON MATCH SET
                  e.confidence = CASE WHEN e.confidence < row.confidence THEN row.confidence ELSE e.confidence END
                """,
                rows=rows,
            )

    async def add_bug(self, bug: Bug) -> None:
        """Persist a Bug node and link it to the operation it was found on.

        Args:
            bug: The Bug finding to persist.
        """
        async with self._session() as session:
            await session.run(
                """
                MERGE (b:Bug {bug_id: $bug_id})
                SET b.type = $type,
                    b.severity = $severity,
                    b.confidence = $confidence,
                    b.operation = $operation,
                    b.evidence = $evidence_json,
                    b.suggested_followups = $suggested_followups,
                    b.reproducible = $reproducible,
                    b.timestamp = $timestamp
                WITH b
                MATCH (o:Operation {op_id: $operation})
                MERGE (o)-[:HAS_BUG]->(b)
                """,
                bug_id=bug.bug_id,
                type=bug.type,
                severity=bug.severity.value,
                confidence=bug.confidence,
                operation=bug.operation,
                evidence_json=json.dumps(bug.evidence),
                suggested_followups=bug.suggested_followups,
                reproducible=bug.reproducible,
                timestamp=bug.timestamp.isoformat(),
            )

    async def mark_vulnerable_paths(self) -> int:
        """Tag every DEPENDS_ON edge whose target operation has at least
        one linked Bug with `leads_to_vulnerability = true`.

        This is what enables coloring "dependency paths that lead to a
        finding" differently in Neo4j Browser -- run this after all Bugs
        for the run have been persisted, then color/filter edges on the
        `leads_to_vulnerability` property (see add_edge()'s docstring for
        the general coloring approach; this property specifically marks
        edges worth highlighting as an attack/exploration path rather than
        an ordinary dependency).

        Returns:
            The number of edges marked.
        """
        async with self._session() as session:
            result = await session.run(
                """
                MATCH (a:Operation)-[e:DEPENDS_ON]->(b:Operation)-[:HAS_BUG]->(:Bug)
                SET e.leads_to_vulnerability = true
                RETURN count(DISTINCT e) AS marked
                """
            )
            record = await result.single()
            return record["marked"] if record else 0

    async def get_uncertain_edges(self, threshold: float = 0.75) -> list[DependencyEdge]:
        """Fetch all edges whose confidence is below a threshold.

        Args:
            threshold: Confidence cutoff; edges strictly below this value
                are returned as candidates for further verification.

        Returns:
            A list of DependencyEdge objects reconstructed from the graph.
        """
        async with self._session() as session:
            result = await session.run(
                """
                MATCH (a:Operation)-[e:DEPENDS_ON]->(b:Operation)
                WHERE e.confidence < $threshold
                RETURN a.op_id AS from_op, b.op_id AS to_op, e.edge_type AS edge_type,
                       e.confidence AS confidence, e.evidence AS evidence,
                       e.discovery_method AS discovery_method,
                       e.traversal_count AS traversal_count
                """,
                threshold=threshold,
            )
            edges: list[DependencyEdge] = []
            async for record in result:
                evidence_raw = record["evidence"]
                evidence = json.loads(evidence_raw) if evidence_raw else {}
                edges.append(
                    DependencyEdge(
                        from_op=record["from_op"],
                        to_op=record["to_op"],
                        edge_type=EdgeType(record["edge_type"]),
                        confidence=record["confidence"],
                        evidence=evidence,
                        discovery_method=record["discovery_method"] or "",
                        traversal_count=record["traversal_count"] or 0,
                    )
                )
            return edges

    async def get_graph_state(self) -> GraphState:
        """Compute a fresh GraphState summary from the live graph.

        Returns:
            A GraphState reflecting current node/edge counts, per-type edge
            counts, coverage percentage (fraction of operations with a
            traversal_count > 0 on any outgoing/incoming edge), and the
            list of not-yet-fully-confirmed edge keys.
        """
        async with self._session() as session:
            node_count_result = await session.run(
                "MATCH (o:Operation) RETURN count(o) AS num_nodes"
            )
            node_record = await node_count_result.single()
            num_nodes = node_record["num_nodes"] if node_record else 0

            edge_type_result = await session.run(
                """
                MATCH ()-[e:DEPENDS_ON]->()
                RETURN e.edge_type AS edge_type, count(e) AS cnt
                """
            )
            edges_by_type: dict[EdgeType, int] = {}
            num_edges = 0
            async for record in edge_type_result:
                try:
                    et = EdgeType(record["edge_type"])
                except ValueError:
                    continue
                edges_by_type[et] = record["cnt"]
                num_edges += record["cnt"]

            coverage_result = await session.run(
                """
                MATCH (o:Operation)
                OPTIONAL MATCH (o)-[e:DEPENDS_ON]-()
                WITH o, sum(CASE WHEN e.traversal_count > 0 THEN 1 ELSE 0 END) AS touched
                RETURN count(o) AS total, sum(CASE WHEN touched > 0 THEN 1 ELSE 0 END) AS covered
                """
            )
            coverage_record = await coverage_result.single()
            total = coverage_record["total"] if coverage_record else 0
            covered = coverage_record["covered"] if coverage_record else 0
            coverage_pct = (covered / total * 100.0) if total else 0.0

            unverified_result = await session.run(
                """
                MATCH (a:Operation)-[e:DEPENDS_ON]->(b:Operation)
                WHERE e.confidence < 1.0
                RETURN a.op_id AS from_op, b.op_id AS to_op
                """
            )
            unverified_edges = [
                f"{record['from_op']}->{record['to_op']}" async for record in unverified_result
            ]

            return GraphState(
                num_nodes=num_nodes,
                num_edges=num_edges,
                edges_by_type=edges_by_type,
                coverage_pct=coverage_pct,
                budget_remaining=0,
                unverified_edges=unverified_edges,
            )

    async def close(self) -> None:
        """Close the underlying Neo4j driver."""
        await self._driver.close()