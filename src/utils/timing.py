"""
Stage-level latency tracking for the RAG pipeline.

Provides decorators and context managers to measure execution time
of each pipeline stage (classification, search, reranking, generation, etc.).
"""
import time
import logging
from contextlib import contextmanager
from functools import wraps
from typing import Dict, Optional, Any, Callable

logger = logging.getLogger(__name__)


class LatencyTracker:
    """
    Collects per-stage timing for a single request lifecycle.

    Usage::

        tracker = LatencyTracker()
        with tracker.track("classification"):
            classify(...)
        with tracker.track("product_search_bm25"):
            bm25_search(...)
        print(tracker.summary())   # {'classification': 45.2, 'product_search_bm25': 120.3, ...}
    """

    def __init__(self):
        self._timings: Dict[str, float] = {}
        self._start_wall: float = time.perf_counter()

    @contextmanager
    def track(self, stage: str):
        """Context manager that records elapsed ms for *stage*."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._timings[stage] = self._timings.get(stage, 0.0) + elapsed_ms
            logger.debug(f"[latency] {stage}: {elapsed_ms:.1f}ms")

    def record(self, stage: str, elapsed_ms: float):
        """Manually record a timing for a stage."""
        self._timings[stage] = self._timings.get(stage, 0.0) + elapsed_ms

    @property
    def total_ms(self) -> float:
        """Wall-clock time since tracker creation."""
        return (time.perf_counter() - self._start_wall) * 1000.0

    def summary(self) -> Dict[str, float]:
        """Return all recorded stage timings plus total."""
        result = {k: round(v, 1) for k, v in self._timings.items()}
        result["total"] = round(self.total_ms, 1)
        return result

    def __repr__(self):
        parts = [f"{k}={v:.1f}ms" for k, v in self._timings.items()]
        parts.append(f"total={self.total_ms:.1f}ms")
        return f"LatencyTracker({', '.join(parts)})"


def track_latency(stage_name: str):
    """
    Decorator that records the execution time of a function
    into the ``LatencyTracker`` passed as a keyword argument ``tracker``.

    If no tracker is supplied the function runs normally without overhead.

    Usage::

        @track_latency("reranking")
        def rerank_products(query, results, *, tracker=None):
            ...
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            tracker: Optional[LatencyTracker] = kwargs.get("tracker")
            if tracker is None:
                return func(*args, **kwargs)
            with tracker.track(stage_name):
                return func(*args, **kwargs)
        return wrapper
    return decorator
