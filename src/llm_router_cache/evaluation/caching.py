"""Score semantic matching on labelled pairs, with and without the near-miss guard."""

from collections import Counter

import numpy as np

from .. import guard
from ..embeddings import Embedder
from .common import pct, ratio, table, wilson

MAX_FALSE_HIT_RATE = 0.05
SWEEP = [round(0.70 + 0.02 * step, 2) for step in range(15)]


def _similarities(pairs: list[dict], embedder: Embedder) -> np.ndarray:
    left = embedder.embed([p["a"] for p in pairs])
    right = embedder.embed([p["b"] for p in pairs])
    return (left * right).sum(axis=1)


def _allowed(pairs: list[dict]) -> np.ndarray:
    return np.array([guard.mismatch(p["b"], p["a"]) is None for p in pairs])


def score(hits: np.ndarray, same: np.ndarray) -> dict:
    true_hits, false_hits = int((hits & same).sum()), int((hits & ~same).sum())
    return {
        "precision": ratio(true_hits, true_hits + false_hits),
        "recall": ratio(true_hits, int(same.sum())),
        "false_hit_rate": ratio(false_hits, int((~same).sum())),
        "true_hits": true_hits,
        "false_hits": false_hits,
    }


def tune(pairs: list[dict], embedder: Embedder, *, use_guard: bool = True) -> float:
    """Lowest validation threshold whose false-hit rate stays under the limit."""
    rows = [p for p in pairs if p["split"] == "validation"]
    similarity, same = _similarities(rows, embedder), np.array([p["same"] for p in rows])
    allowed = _allowed(rows) if use_guard else np.ones(len(rows), bool)
    for threshold in np.arange(0.70, 1.0, 0.01):
        result = score((similarity >= threshold) & allowed, same)
        if result["false_hit_rate"] <= MAX_FALSE_HIT_RATE:
            return round(float(threshold), 2)
    return 1.0


def evaluate(pairs: list[dict], embedder: Embedder, threshold: float) -> dict:
    rows = [p for p in pairs if p["split"] == "test"]
    similarity, same = _similarities(rows, embedder), np.array([p["same"] for p in rows])
    allowed = _allowed(rows)
    everything = np.ones(len(rows), bool)

    def at(value: float, mask: np.ndarray) -> dict:
        return score((similarity >= value) & mask, same)

    no_guard_threshold = tune(pairs, embedder, use_guard=False)
    chosen = at(threshold, allowed)
    hits = (similarity >= threshold) & allowed
    unguarded = similarity >= threshold
    kinds = Counter(p["kind"] for p in rows if not p["same"])
    return {
        "test_pairs": {"same": int(same.sum()), "different": int((~same).sum())},
        "threshold": threshold,
        "with_guard": chosen
        | {"false_hit_rate_ci95": wilson(chosen["false_hits"], int((~same).sum()))},
        "without_guard_same_threshold": at(threshold, everything),
        "without_guard_own_threshold": {"threshold": no_guard_threshold}
        | at(no_guard_threshold, everything),
        "false_hits_by_kind": {
            kind: {
                "pairs": count,
                "without_guard": sum(
                    bool(hit) for p, hit in zip(rows, unguarded, strict=True) if p["kind"] == kind
                ),
                "with_guard": sum(
                    bool(hit) for p, hit in zip(rows, hits, strict=True) if p["kind"] == kind
                ),
            }
            for kind, count in kinds.items()
        },
        "false_hits": [
            [p["a"], p["b"]] for p, hit in zip(rows, hits, strict=True) if hit and not p["same"]
        ],
        "paraphrases_rejected_by_guard": [
            [p["a"], p["b"]] for p, ok in zip(rows, allowed, strict=True) if p["same"] and not ok
        ],
        "sweep": [
            {"threshold": t, "with_guard": at(t, allowed), "without_guard": at(t, everything)}
            for t in SWEEP
        ],
    }


def format_tables(report: dict) -> str:
    cache = report["cache"]

    def cells(result: dict) -> list[str]:
        return [pct(result[key]) for key in ("precision", "recall", "false_hit_rate")]

    own = cache["without_guard_own_threshold"]
    settings = [
        ["guard on (shipped)", cache["threshold"], *cells(cache["with_guard"])],
        ["guard off", cache["threshold"], *cells(cache["without_guard_same_threshold"])],
        ["guard off, tuned alone", own["threshold"], *cells(own)],
    ]
    kinds = [
        [kind, k["pairs"], k["without_guard"], k["with_guard"]]
        for kind, k in cache["false_hits_by_kind"].items()
    ]
    sweep = [
        [f"{row['threshold']:.2f}", *cells(row["without_guard"]), *cells(row["with_guard"])]
        for row in cache["sweep"]
    ]
    columns = ["precision", "recall", "false-hit rate"]
    return "\n\n".join(
        [
            "\nSEMANTIC CACHE (test pairs)",
            table(["setting", "threshold", *columns], settings),
            table(["kind", "pairs", "false hits, guard off", "false hits, guard on"], kinds),
            table(
                ["threshold", *(f"{c}, off" for c in columns), *(f"{c}, on" for c in columns)],
                sweep,
            ),
        ]
    )
