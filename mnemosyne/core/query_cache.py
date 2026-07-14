"""
Single-tier in-memory query cache for Mnemosyne
================================================

Caches recall results to avoid recomputing embeddings + FTS5 + scoring
for repeated queries.

Design (post-collapse):
    One exact-match tier only: a plain dict keyed by a *filter-aware*
    cache key (query text + all recall filters). No embedding-scan tiers,
    no SQLite table, no TTL/expiration bookkeeping -- those paths were
    dead weight (the 5-tier design called ``invalidate()`` on every
    ``remember()``, so the cache was effectively always empty, and tiers
    2-4 claimed O(1) but iterated every cached embedding computing
    cosine, which is O(n*d)).

    The cache is a pure read-path speedup: it is cleared on every write
    (the owning BeamMemory calls ``invalidate()`` from ``remember()`` /
    memory-update), so a miss simply recomputes -- correctness is never
    affected by what is or isn't in the cache.

Usage:
    from mnemosyne.core.query_cache import QueryCache

    cache = QueryCache()
    key = QueryCache.make_key(query, author_id=..., memory_type=...)
    cached = cache.get(key)
    if cached is None:
        ... compute recall results ...
        cache.put(key, results)
"""

import threading
from typing import Any, Dict, List, Optional


class QueryCache:
    """
    Exact-match in-memory recall cache.

    Backed by a single dict (query+filters key -> results). Thread-safe
    via a lock. Cleared wholesale by ``invalidate()``; the owning
    BeamMemory calls that on every write so cached results never go stale.
    """

    # Filter fields that affect recall results and therefore MUST be part
    # of the cache key (a query with different filters returns different
    # results -- bleeding them across calls is a correctness bug).
    _FILTER_FIELDS = (
        "author_id", "from_date", "to_date", "source", "topic",
        "veracity", "memory_type", "author_type", "channel_id",
    )

    def __init__(self, db_path: Any = None, max_size: int = 1000):
        """
        Args:
            db_path: Ignored. Kept for backward-compatible call sites
                (the old design took a SQLite path). The cache is now
                always in-memory only.
            max_size: Maximum number of cached entries (LRU eviction).
        """
        self.max_size = max_size
        self._store: Dict[str, List[Dict]] = {}
        self._lock = threading.Lock()
        # Stats
        self.hits = 0
        self.misses = 0

    # ------------------------------------------------------------------
    # Key construction
    # ------------------------------------------------------------------
    @classmethod
    def make_key(cls, query: str, **filters) -> str:
        """Build a filter-aware cache key from a query + recall filters.

        Only the known filter fields are folded into the key; unknown
        kwargs are ignored so callers can pass ``**kwargs`` straight
        through without affecting the key.

        Args:
            query: The search query (or normalized query).
            **filters: recall filter kwargs (author_id, from_date, ...).

        Returns:
            A stable string key.
        """
        parts = [str(query)]
        for field in cls._FILTER_FIELDS:
            val = filters.get(field)
            if val is not None:
                parts.append(f"{field}={val}")
        return "\u0001".join(parts)

    # ------------------------------------------------------------------
    # Read / write
    # ------------------------------------------------------------------
    def get(self, key: str) -> Optional[List[Dict]]:
        """Return cached results for ``key``, or None on miss."""
        with self._lock:
            hit = self._store.get(key)
            if hit is not None:
                self.hits += 1
                return hit
            self.misses += 1
            return None

    def put(self, key: str, results: List[Dict]) -> None:
        """Store results under ``key`` (exact match, in-memory only)."""
        with self._lock:
            self._store[key] = results
            self._evict_if_needed()

    def invalidate(self) -> None:
        """Drop all cached entries. Called on every write by BeamMemory."""
        with self._lock:
            self._store.clear()

    def _evict_if_needed(self) -> None:
        """LRU eviction if over max_size (drop oldest insertion order)."""
        if len(self._store) <= self.max_size:
            return
        # dicts preserve insertion order on py3.7+; drop oldest.
        overflow = len(self._store) - self.max_size
        drop_keys = list(self._store.keys())[:overflow]
        for k in drop_keys:
            self._store.pop(k, None)

    def close(self) -> None:
        """No-op kept for backward-compatible call sites."""
        self.invalidate()

    def __del__(self):
        try:
            self._store.clear()
        except Exception:
            pass

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def stats(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 3),
            "size": len(self._store),
            "max_size": self.max_size,
        }
