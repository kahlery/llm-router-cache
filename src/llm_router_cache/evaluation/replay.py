"""Cost replay over synthetic traffic. A SIMULATION: no model is called.

The real gateway, cache, guard and router run; only the model is fake. Its answer carries the
intent of the question, so a cache hit with the wrong intent is counted as a wrong answer.
"""

from dataclasses import dataclass

import numpy as np

from ..cache import AnswerCache
from ..config import Settings
from ..gateway import Gateway
from ..models import Completion, ScriptedModel
from ..pricing import PRICES_AS_OF
from ..router import ClassifierRouter, Router
from .common import MemoEmbedder, pct, ratio, table

ASSUMPTIONS = {
    "requests": 2_000,
    "seed": 0,
    "one_off_share": 0.5,
    "popularity": "Zipf with exponent 1 over the repeating questions",
    "input_tokens": "200 for the system prompt plus 1.4 per query word",
    "output_tokens": {"easy": 150, "hard": 900},
    "same_tokens_on_both_models": True,
    "small_model_escalation_rate": 0.05,
    "prices_as_of": PRICES_AS_OF,
}


EXACT_ONLY = 2.0  # no cosine similarity reaches this, so the semantic cache never hits


@dataclass
class _FixedRouter:
    """Always answers with the same model."""

    value: float
    threshold: float = 0.5

    def p_hard(self, query: str, vector: np.ndarray) -> float:
        return self.value


def build_traffic(queries: list[dict], pairs: list[dict]) -> list[tuple[str, str, str]]:
    """Return (text, intent, label) requests, drawn from the test splits only."""
    intents: list[tuple[str, str, list[str]]] = [
        (q["id"], q["label"], [q["query"]]) for q in queries if q["split"] == "test"
    ]
    for pair in (p for p in pairs if p["split"] == "test"):
        if pair["same"]:
            intents.append((pair["id"], "easy", [pair["a"], pair["b"]]))
        else:
            intents.append((pair["id"] + "a", "easy", [pair["a"]]))
            intents.append((pair["id"] + "b", "easy", [pair["b"]]))

    rng = np.random.default_rng(ASSUMPTIONS["seed"])
    rng.shuffle(intents)
    weights = 1 / np.arange(1, len(intents) + 1)
    weights /= weights.sum()
    traffic = []
    for number in range(ASSUMPTIONS["requests"]):
        if rng.random() < ASSUMPTIONS["one_off_share"]:
            intent, label, texts = intents[rng.integers(len(intents))]
            # A case number makes the question unique: it must never be served from the cache.
            traffic.append((f"{texts[0]} (case {10_000 + number})", f"one-off-{number}", label))
        else:
            intent, label, texts = intents[rng.choice(len(intents), p=weights)]
            traffic.append((texts[rng.integers(len(texts))], intent, label))
    return traffic


async def _replay(
    traffic: list[tuple[str, str, str]],
    embedder: MemoEmbedder,
    router: Router,
    threshold: float | None,  # None: no cache at all
) -> dict:
    truth = {text: (intent, label) for text, intent, label in traffic}
    rng = np.random.default_rng(ASSUMPTIONS["seed"])

    def script(model: str, query: str) -> Completion:
        intent, label = truth[query]
        tokens = (round(200 + 1.4 * len(query.split())), ASSUMPTIONS["output_tokens"][label])
        fails = model == Settings().small_model and (
            rng.random() < ASSUMPTIONS["small_model_escalation_rate"]
        )
        return Completion(intent, "max_tokens" if fails else "end_turn", *tokens)

    gateway = Gateway(
        Settings(),
        embedder=embedder,
        router=router,
        # A lifetime of zero turns the cache off.
        cache=AnswerCache(
            ":memory:",
            threshold=threshold or 0,
            ttl_s=0 if threshold is None else 1e9,
            max_entries=10_000,
        ),
        model=ScriptedModel(script),
    )
    wrong = hard_on_small = 0
    for text, intent, label in traffic:
        answer = await gateway.ask(text)
        wrong += answer.text != intent
        hard_on_small += label == "hard" and answer.model == Settings().small_model
    answered = gateway.metrics.answered
    return {
        "cost_usd": round(gateway.metrics.cost_usd, 4),
        "exact_hits": ratio(answered["exact"], len(traffic)),
        "semantic_hits": ratio(answered["semantic"], len(traffic)),
        "wrong_cached_answers": wrong,
        "hard_answered_by_small": hard_on_small,
    }


async def simulate(
    queries: list[dict], pairs: list[dict], embedder: MemoEmbedder, tuned: dict
) -> dict:
    traffic = build_traffic(queries, pairs)
    embedder.embed([text for text, _, _ in traffic])
    classifier = ClassifierRouter.from_dict(tuned["classifier"])
    small, large = _FixedRouter(0.0), _FixedRouter(1.0)
    setups = {
        "always large, no cache": (large, None),
        "always small, no cache": (small, None),
        "router only": (classifier, None),
        "cache only (always large)": (large, tuned["cache_threshold"]),
        "router and exact cache": (classifier, EXACT_ONLY),
        "router and both caches": (classifier, tuned["cache_threshold"]),
    }
    results = {
        name: await _replay(traffic, embedder, router, threshold)
        for name, (router, threshold) in setups.items()
    }
    reference = results["always large, no cache"]["cost_usd"]
    for result in results.values():
        result["saving"] = round(1 - result["cost_usd"] / reference, 4)
    hard = sum(label == "hard" for _, _, label in traffic)
    return {
        "assumptions": ASSUMPTIONS | {"hard_share": ratio(hard, len(traffic))},
        "results": results,
    }


def format_tables(report: dict) -> str:
    rows = [
        [
            name,
            f"${r['cost_usd']:.2f}",
            pct(r["saving"]),
            pct(r["exact_hits"]),
            pct(r["semantic_hits"]),
            r["wrong_cached_answers"],
            r["hard_answered_by_small"],
        ]
        for name, r in report["replay_simulation"]["results"].items()
    ]
    header = ["setup", "cost", "saving", "exact hits", "semantic hits", "wrong cached answers",
              "hard answered by small"]  # fmt: skip
    return "\nCOST REPLAY (simulation, assumed token counts)\n" + table(header, rows)
