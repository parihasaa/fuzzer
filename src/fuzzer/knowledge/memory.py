"""In-process caching structures: session cache, response cache, a seen-value
bloom filter, and per-semantic-class pattern memory for few-shot value
generation.
"""

from __future__ import annotations

import sys
from collections import defaultdict, deque
from typing import Any, Optional

from cachetools import LRUCache
from pybloom_live import ScalableBloomFilter

from fuzzer.models import AuthContext, Response


class SessionCache:
    """LRU cache of AuthContext objects, keyed by persona/session key."""

    def __init__(self, maxsize: int = 1000) -> None:
        """Initialize the cache.

        Args:
            maxsize: Maximum number of distinct session keys to retain.
        """
        self._cache: LRUCache = LRUCache(maxsize=maxsize)

    def get(self, key: str) -> Optional[AuthContext]:
        """Fetch a cached AuthContext.

        Args:
            key: Session/persona identifier.

        Returns:
            The cached AuthContext, or None if not present.
        """
        return self._cache.get(key)

    def set(self, key: str, ctx: AuthContext) -> None:
        """Store an AuthContext under the given key.

        Args:
            key: Session/persona identifier.
            ctx: The AuthContext to cache.
        """
        self._cache[key] = ctx

    def invalidate(self, key: str) -> None:
        """Remove a cached AuthContext, if present.

        Args:
            key: Session/persona identifier to remove.
        """
        self._cache.pop(key, None)


class ResponseCache:
    """Bounded, size-aware cache of Response objects, keyed by op_id.

    Evicts oldest entries (FIFO across all operations) once the estimated
    total size exceeds max_size_mb.
    """

    def __init__(self, max_size_mb: int = 500) -> None:
        """Initialize the cache.

        Args:
            max_size_mb: Soft ceiling on total cached response size, in MB.
        """
        self._max_size_bytes = max_size_mb * 1024 * 1024
        self._by_op: dict[str, list[Response]] = defaultdict(list)
        self._insertion_order: deque[tuple[str, int]] = deque()
        self._total_bytes = 0

    def add(self, self_response: Response) -> None:
        """Add a Response to the cache, evicting oldest entries if needed.

        Args:
            self_response: The Response to cache (named per the spec's
                public API signature).
        """
        size = sys.getsizeof(self_response.body) if self_response.body is not None else 0
        self._by_op[self_response.op_id].append(self_response)
        index = len(self._by_op[self_response.op_id]) - 1
        self._insertion_order.append((self_response.op_id, index))
        self._total_bytes += size

        while self._total_bytes > self._max_size_bytes and self._insertion_order:
            op_id, idx = self._insertion_order.popleft()
            bucket = self._by_op.get(op_id, [])
            if idx < len(bucket):
                evicted = bucket[idx]
                evicted_size = sys.getsizeof(evicted.body) if evicted.body is not None else 0
                self._total_bytes = max(0, self._total_bytes - evicted_size)

    def get_by_op(self, op_id: str) -> list[Response]:
        """Fetch all cached Responses for a given operation.

        Args:
            op_id: The operation id to look up.

        Returns:
            A list of Response objects (may be empty).
        """
        return list(self._by_op.get(op_id, []))

    def get_total_size_mb(self) -> float:
        """Return the current estimated cache size in megabytes."""
        return self._total_bytes / (1024 * 1024)


class SeenValueBloomFilter:
    """Probabilistic membership set of previously-seen runtime values.

    Used to avoid re-mining the same value across many responses and to
    cheaply check "have we already extracted this value before" without
    keeping every raw value in memory.
    """

    def __init__(self, capacity: int = 10000) -> None:
        """Initialize the filter.

        Args:
            capacity: Initial expected capacity; the underlying filter
                scales automatically beyond this via ScalableBloomFilter.
        """
        self._filter = ScalableBloomFilter(
            initial_capacity=capacity, error_rate=0.001
        )

    def add(self, value: str) -> None:
        """Record a value as seen.

        Args:
            value: The value to record (will be coerced to str).
        """
        self._filter.add(str(value))

    def contains(self, value: str) -> bool:
        """Check (probabilistically) whether a value has been seen.

        Args:
            value: The value to check (will be coerced to str).

        Returns:
            True if the value was (very likely) added before; false
            negatives never occur, but rare false positives can.
        """
        return str(value) in self._filter


class PatternMemory:
    """Remembers concrete values observed per semantic class, for use as
    few-shot examples in the VALUE_GENERATION_PROMPT.
    """

    def __init__(self, max_per_class: int = 50) -> None:
        """Initialize the memory store.

        Args:
            max_per_class: Maximum number of examples retained per
                semantic class before the oldest are evicted.
        """
        self._max_per_class = max_per_class
        self._store: dict[str, deque[Any]] = defaultdict(
            lambda: deque(maxlen=self._max_per_class)
        )

    def record(self, semantic_class: str, value: Any) -> None:
        """Record an observed value for a semantic class.

        Args:
            semantic_class: The equivalence-class label (e.g. "user_id").
            value: The concrete value observed for this class.
        """
        self._store[semantic_class].append(value)

    def sample(self, semantic_class: str, n: int = 5) -> list[Any]:
        """Sample up to n most-recent values recorded for a semantic class.

        Args:
            semantic_class: The equivalence-class label to sample from.
            n: Maximum number of examples to return.

        Returns:
            A list of up to n values, most recent last. Empty if the class
            has never been recorded.
        """
        bucket = self._store.get(semantic_class)
        if not bucket:
            return []
        return list(bucket)[-n:]