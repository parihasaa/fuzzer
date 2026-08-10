"""Clusters parameters (and produced response fields) across operations
into semantic equivalence classes, using sentence embeddings for the bulk
of matches and LLM verification for borderline cases.
"""

from __future__ import annotations

import math
from typing import Any, Awaitable, Callable, Optional

import structlog

from fuzzer.agents.base import BaseAgent
from fuzzer.llm.prompts import SEMANTIC_VERIFICATION_PROMPT, extract_json, render
from fuzzer.models import FuzzerState

logger = structlog.get_logger(agent="semantic")

EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in [-1, 1]. Returns 0.0 if either vector has
        zero magnitude.
    """
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


class _UnionFind:
    """Minimal union-find used to cluster equivalent parameters."""

    def __init__(self, items: list[str]) -> None:
        """Initialize one singleton set per item.

        Args:
            items: The universe of item keys to manage.
        """
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        """Find the representative of item's set, with path compression."""
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        """Merge the sets containing a and b."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[ra] = rb

    def groups(self) -> dict[str, list[str]]:
        """Return all sets with 2+ members, keyed by representative."""
        buckets: dict[str, list[str]] = {}
        for item in self._parent:
            buckets.setdefault(self.find(item), []).append(item)
        return {rep: members for rep, members in buckets.items() if len(members) > 1}


async def _default_embed_batch(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed a batch of texts using a local sentence-transformers model.

    Args:
        texts: Texts to embed.
        model_name: Name of the sentence-transformers model to load
            (e.g. "all-mpnet-base-v2").

    Returns:
        A list of embedding vectors, one per input text.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vectors = model.encode(texts, convert_to_numpy=True)
    return [vector.tolist() for vector in vectors]


class SemanticAgent(BaseAgent):
    """Finds cross-operation parameters that refer to the same concept.

    Attributes:
        qdrant: A QdrantClient instance used to persist parameter
            embeddings for reuse by later phases (response mining,
            few-shot value lookups). May be None to skip persistence
            (equivalence clustering still runs entirely in-memory).
        llm: A GroqClient instance used to verify borderline matches.
    """

    name = "semantic"
    dependencies = ["spec_parser"]

    def __init__(
        self,
        settings: object,
        qdrant: Any,
        llm: Any,
        embed_fn: Optional[EmbedFn] = None,
    ) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
            qdrant: A QdrantClient instance (or None).
            llm: A GroqClient instance used for SEMANTIC_VERIFICATION_PROMPT
                calls on borderline matches (or None to skip LLM
                verification and treat all borderline matches as
                non-equivalent).
            embed_fn: Optional override for the embedding function, used in
                tests to avoid loading the real sentence-transformers model.
                Defaults to a sentence-transformers-backed implementation.
        """
        super().__init__(settings)
        self.qdrant = qdrant
        self.llm = llm
        semantic_cfg = (
            (getattr(settings, "agents", {}) or {}).get("semantic", {}) if settings else {}
        )
        self._embedding_model: str = semantic_cfg.get("embedding_model", "all-MiniLM-L6-v2")
        self._similarity_threshold: float = semantic_cfg.get("similarity_threshold", 0.85)
        self._use_llm_verification: bool = semantic_cfg.get("use_llm_verification", True)
        self._borderline_margin: float = 0.10
        self._embed_fn: EmbedFn = embed_fn or (
            lambda texts: _default_embed_batch(texts, self._embedding_model)
        )

    async def run(self, state: FuzzerState) -> FuzzerState:
        """Cluster all operation parameters into semantic equivalence classes.

        Args:
            state: The shared FuzzerState (state.ir must already be set).

        Returns:
            The updated FuzzerState with `equivalence_classes` populated
            and each Parameter's `semantic_class` field set in place.
        """
        if state.ir is None or not state.ir.operations:
            return state

        keys: list[str] = []
        texts: list[str] = []
        param_refs: dict[str, Any] = {}
        for op in state.ir.operations:
            for param in op.parameters:
                key = f"{op.op_id}.{param.name}"
                keys.append(key)
                texts.append(f"{param.name}: {param.description or ''} ({param.schema_.type})")
                param_refs[key] = param

        if not keys:
            return state

        vectors = await self._embed_fn(texts)

        if self.qdrant is not None:
            try:
                await self.qdrant.ensure_collection()
                await self.qdrant.upsert_batch(
                    [
                        {"id": i, "vector": vectors[i], "payload": {"key": keys[i]}}
                        for i in range(len(keys))
                    ]
                )
            except Exception as exc:  # noqa: BLE001 - vector store is best-effort
                self.logger.warning(
                    "qdrant_upsert_failed",
                    error_type=type(exc).__name__,
                    error=repr(exc),
                )

        uf = _UnionFind(keys)
        n = len(keys)
        for i in range(n):
            for j in range(i + 1, n):
                sim = cosine_similarity(vectors[i], vectors[j])
                if sim >= self._similarity_threshold:
                    uf.union(keys[i], keys[j])
                elif (
                    self._use_llm_verification
                    and self.llm is not None
                    and sim >= self._similarity_threshold - self._borderline_margin
                ):
                    equivalent = await self._verify_with_llm(param_refs[keys[i]], param_refs[keys[j]])
                    if equivalent:
                        uf.union(keys[i], keys[j])

        groups = uf.groups()
        equivalence_classes: dict[str, list[str]] = {}
        for class_index, (_, members) in enumerate(sorted(groups.items())):
            class_name = f"sem_{class_index}"
            equivalence_classes[class_name] = sorted(members)
            for member_key in members:
                param_refs[member_key].semantic_class = class_name

        state.equivalence_classes = equivalence_classes
        self.logger.info("semantic_clustering_complete", num_classes=len(equivalence_classes))
        return state

    async def _verify_with_llm(self, param_a: Any, param_b: Any) -> bool:
        """Ask the LLM whether two borderline-similar parameters are equivalent.

        Args:
            param_a: The first Parameter.
            param_b: The second Parameter.

        Returns:
            True if the LLM judges them equivalent, False on any failure
            or negative verdict (fails closed -- an unconfirmed borderline
            match is never silently treated as equivalent).
        """
        import json

        try:
            raw = await self.llm.generate(
                model=(getattr(self.settings, "llm", {}) or {}).get("models", {}).get("light", "")
                if self.settings
                else "",
                prompt=render(
                    SEMANTIC_VERIFICATION_PROMPT,
                    a_name=param_a.name,
                    a_desc=param_a.description or "",
                    a_type=param_a.schema_.type,
                    b_name=param_b.name,
                    b_desc=param_b.description or "",
                    b_type=param_b.schema_.type,
                ),
                temperature=0.0,
                max_tokens=150,
            )
            parsed = extract_json(raw)
            return bool(parsed.get("equivalent", False))
        except Exception as exc:  # noqa: BLE001 - LLM failures fail closed
            self.logger.warning("semantic_llm_verification_failed", error=str(exc))
            return False