import asyncio
import re
from itertools import combinations
from pathlib import Path

import pytest
from conftest import LARGE, SMALL

from llm_router_cache.config import Settings
from llm_router_cache.embeddings import HashEmbedder
from llm_router_cache.evaluation import quality, replay
from llm_router_cache.evaluation.common import load_jsonl
from llm_router_cache.models import Completion, ScriptedModel

DATA = Path(__file__).parent.parent / "data"
QUERIES = load_jsonl(DATA / "router.jsonl")
PAIRS = load_jsonl(DATA / "cache_pairs.jsonl")


def words(text):
    return set(re.findall(r"\w+", text.lower()))


def test_router_splits_share_no_topic_and_no_near_duplicate():
    topics = {}
    for q in QUERIES:
        topics.setdefault(q["split"], set()).add(q["topic"])
    assert set(topics) == {"train", "validation", "test"}
    for a, b in combinations(topics.values(), 2):
        assert not a & b
    for a, b in combinations(QUERIES, 2):
        if a["split"] != b["split"]:
            left, right = words(a["query"]), words(b["query"])
            assert len(left & right) / len(left | right) < 0.75, (a["query"], b["query"])


def test_pairs_are_unique_across_splits():
    seen = {split: set() for split in ("validation", "test")}
    for pair in PAIRS:
        seen[pair["split"]] |= {pair["a"].lower(), pair["b"].lower()}
    assert not seen["validation"] & seen["test"]


def test_replay_traffic_uses_test_data_and_one_offs_are_unique():
    traffic = replay.build_traffic(QUERIES, PAIRS)
    known = {q["query"] for q in QUERIES if q["split"] == "test"}
    known |= {p[side] for p in PAIRS if p["split"] == "test" for side in "ab"}
    one_offs = [text for text, intent, _ in traffic if intent.startswith("one-off")]
    assert len(one_offs) == len(set(one_offs)) > 0
    assert {text for text, intent, _ in traffic if not intent.startswith("one-off")} <= known


class AllSmall:
    threshold = 0.5

    def p_hard(self, query, vector):
        return 0.0


@pytest.mark.parametrize(
    ("verdicts", "outcome"),
    [
        (["A", "B"], "holds_up"),  # the small answer wins in both orders
        (["TIE", "TIE"], "holds_up"),
        (["A", "A"], "large_better"),  # position bias: the large answer wins once
        (["TIE", "no verdict"], "unjudged"),
    ],
)
def test_quality_needs_both_orders_to_accept_the_small_answer(verdicts, outcome):
    remaining = [f"Reasons.\nVERDICT: {v}" for v in verdicts]

    def script(model, query):
        text = remaining.pop(0) if query.startswith("<question>") else f"from {model}"
        return Completion(text, "end_turn", 10, 10)

    model = ScriptedModel(script)
    report = asyncio.run(
        quality.evaluate(QUERIES, HashEmbedder(), AllSmall(), model, Settings(), 1)
    )
    assert report["items"][0]["outcome"] == outcome
    assert [name for name, _ in model.calls] == [SMALL, LARGE, LARGE, LARGE]
