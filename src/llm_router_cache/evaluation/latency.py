"""Measure what the gateway itself adds to a request on this machine."""

import time
from collections.abc import Callable

import numpy as np

from .. import guard
from ..cache import AnswerCache
from ..config import Settings
from ..embeddings import Embedder
from ..gateway import Gateway
from ..models import ScriptedModel
from ..router import ClassifierRouter, HeuristicRouter
from .common import percentiles, table

RUNS = 300


def _time(function: Callable[[int], object]) -> dict[str, float]:
    function(0)  # warm-up
    samples = []
    for index in range(RUNS):
        started = time.perf_counter()
        function(index)
        samples.append((time.perf_counter() - started) * 1000)
    return percentiles(samples)


def _filled_cache(size: int, dimensions: int) -> AnswerCache:
    """Random unit vectors: the scan costs the same whatever the vectors mean."""
    cache = AnswerCache(":memory:", threshold=0.9, ttl_s=1e9, max_entries=size)
    vectors = np.random.default_rng(0).normal(size=(size, dimensions)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    # Insert directly: put() also evicts, which is not what this measures.
    cache._db.executemany(
        "INSERT INTO entries (namespace, query, vector, answer, model, input_tokens, "
        "output_tokens, expires_at, last_used) VALUES ('ns', ?, ?, 'answer', 'm', 1, 1, 9e9, 0)",
        ((f"query {i}", vector.tobytes()) for i, vector in enumerate(vectors)),
    )
    return cache


async def measure(queries: list[dict], embedder: Embedder, tuned: dict) -> dict:
    texts = [q["query"] for q in queries]
    vectors = embedder.embed(texts)
    classifier = ClassifierRouter.from_dict(tuned["classifier"])
    heuristic = HeuristicRouter(tuned["heuristic_threshold"])
    n = len(texts)

    report = {
        "embed one query": _time(lambda i: embedder.embed([texts[i % n]])),
        "classifier router (vector given)": _time(
            lambda i: classifier.p_hard(texts[i % n], vectors[i % n])
        ),
        "heuristic router": _time(lambda i: heuristic.p_hard(texts[i % n])),
        "guard, one comparison": _time(lambda i: guard.mismatch(texts[i % n], texts[(i + 1) % n])),
    }
    for size in (1_000, 10_000):
        cache = _filled_cache(size, vectors.shape[1])
        report[f"exact lookup, {size} entries"] = _time(
            lambda i, cache=cache, size=size: cache.get_exact("ns", f"query {i % size}")
        )
        report[f"semantic lookup, {size} entries"] = _time(
            lambda i, cache=cache: cache.find_similar("ns", texts[i % n], vectors[i % n])
        )
        cache.close()

    gateway = Gateway(
        Settings(),
        embedder=embedder,
        router=classifier,
        cache=AnswerCache(
            ":memory:", threshold=tuned["cache_threshold"], ttl_s=1e9, max_entries=10_000
        ),
        model=ScriptedModel(),
    )
    for label in ("gateway miss, instant fake model", "gateway exact hit"):
        samples = [
            answer.latency_ms
            for text in texts
            if (answer := await gateway.ask(text)).source
            == ("model" if "miss" in label else "exact")
        ]
        report[label] = percentiles(samples)
    return report


def format_tables(report: dict) -> str:
    rows = [[name, *values.values()] for name, values in report["latency_ms"].items()]
    return "\nOVERHEAD LATENCY (measured, ms)\n" + table(["step", "p50", "p95", "p99"], rows)
