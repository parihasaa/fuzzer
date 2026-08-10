"""Async Qdrant client: vector upserting and proximity search for parameter
embeddings, used by SemanticAgent to find cross-operation field equivalences.
"""

from __future__ import annotations

import structlog
from qdrant_client import AsyncQdrantClient as _AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

logger = structlog.get_logger(agent="qdrant_client")


class QdrantDimensionMismatchError(Exception):
    """Raised when the configured embedding dimension doesn't match an
    already-existing collection's vector size.

    This most commonly happens after switching embedding models (e.g.
    all-mpnet-base-v2's 768 dims -> all-MiniLM-L6-v2's 384 dims) without
    also either deleting the old collection or pointing config at a new
    collection name -- the collection's dimension is fixed at creation
    time and never changes automatically.
    """


class QdrantClient:
    """Wraps qdrant_client.AsyncQdrantClient with Fuzzer-specific defaults.

    Supports both Qdrant Cloud (via `url` + `api_key`) and a local/self-hosted
    instance (via `host` + `port`) -- pass url for the former, host/port for
    the latter.

    Attributes:
        collection: Name of the collection used for parameter embeddings.
        dim: Embedding vector dimensionality.
    """

    def __init__(
        self,
        collection: str,
        dim: int,
        url: str | None = None,
        api_key: str | None = None,
        host: str | None = None,
        port: int = 6333,
    ) -> None:
        """Initialize the client.

        Args:
            collection: Collection name to use for all operations.
            dim: Embedding vector dimensionality (must match the embedding
                model in use, e.g. 384 for all-MiniLM-L6-v2).
            url: Full Qdrant Cloud cluster URL (e.g.
                "https://xxxx.aws.cloud.qdrant.io:6333"). Takes precedence
                over host/port when provided.
            api_key: Qdrant Cloud API key. Required when `url` is provided
                and the cluster enforces auth (the default for Qdrant
                Cloud).
            host: Local/self-hosted Qdrant host. Ignored if `url` is set.
            port: Local/self-hosted Qdrant REST port. Ignored if `url` is
                set.

        Raises:
            ValueError: If neither `url` nor `host` is provided.
        """
        self.collection = collection
        self.dim = dim

        if url:
            self._client = _AsyncQdrantClient(url=url, api_key=api_key)
        elif host:
            self._client = _AsyncQdrantClient(host=host, port=port)
        else:
            raise ValueError("QdrantClient requires either `url` (Qdrant Cloud) or `host` (local)")

    async def ensure_collection(self) -> None:
        """Create the configured collection if it does not already exist.

        Raises:
            QdrantDimensionMismatchError: If the collection already exists
                but was created with a different vector dimension than
                the one currently configured (self.dim).
        """
        exists = await self._client.collection_exists(self.collection)
        if not exists:
            await self._client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
            logger.info("qdrant_collection_created", collection=self.collection, dim=self.dim)
            return

        info = await self._client.get_collection(self.collection)
        existing_size = info.config.params.vectors.size
        if existing_size != self.dim:
            raise QdrantDimensionMismatchError(
                f"Collection '{self.collection}' already exists with vector size "
                f"{existing_size}, but the configured embedding model produces "
                f"{self.dim}-dimensional vectors. This usually means the collection "
                f"was created by an earlier run using a different embedding model. "
                f"Either delete the '{self.collection}' collection in your Qdrant "
                f"Cloud console and let it be recreated, or set a new "
                f"knowledge.qdrant.collection_name in your config."
            )

    async def upsert_batch(self, points: list[dict]) -> None:
        """Upsert a batch of embedding points.

        Args:
            points: A list of dicts, each with keys "id" (str|int),
                "vector" (list[float]), and "payload" (dict) -- payload
                typically carries {"op_id": ..., "param_name": ...} so
                search results can be traced back to a concrete parameter.
        """
        point_structs = [
            PointStruct(
                id=point["id"],
                vector=point["vector"],
                payload=point.get("payload", {}),
            )
            for point in points
        ]
        await self._client.upsert(collection_name=self.collection, points=point_structs)

    async def search_similar(self, vector: list[float], k: int = 10) -> list[dict]:
        """Find the k nearest neighbors to a query vector.

        Args:
            vector: The query embedding.
            k: Number of nearest neighbors to return.

        Returns:
            A list of dicts with keys "id", "score", and "payload" for each
            match, ordered by descending similarity.
        """
        results = await self._client.search(
            collection_name=self.collection,
            query_vector=vector,
            limit=k,
        )
        return [
            {"id": hit.id, "score": hit.score, "payload": hit.payload or {}}
            for hit in results
        ]

    async def close(self) -> None:
        """Close the underlying Qdrant client."""
        await self._client.close()