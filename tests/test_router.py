import numpy as np
from conftest import EASY, HARD

from llm_router_cache.embeddings import HashEmbedder
from llm_router_cache.evaluation.routing import MAX_THRESHOLD, pick_threshold, score, train
from llm_router_cache.router import ClassifierRouter, HeuristicRouter, load_tuned


def test_heuristic_ranks_hard_above_easy():
    router = HeuristicRouter(0.5)
    assert router.p_hard(EASY) < 0.5 < router.p_hard(HARD)


def test_training_learns_and_survives_serialisation():
    topics = ["rivers", "planets", "compilers", "violins", "taxes", "bridges"]
    queries = [
        {"split": split, "label": label, "query": query}
        for split, names in (("train", topics[:4]), ("validation", topics[4:]))
        for name in names
        for label, query in (
            ("easy", f"What are {name}?"),
            ("hard", f"Compare two theories about {name}, weigh the evidence and defend one."),
        )
    ]
    router = train(queries, HashEmbedder())
    restored = ClassifierRouter.from_dict(router.to_dict())
    easy, hard = "What are volcanoes?", "Compare two plans for volcanoes and defend one."
    for text, is_hard in ((easy, False), (hard, True)):
        vector = HashEmbedder().embed([text])[0]
        assert (restored.p_hard(text, vector) >= restored.threshold) == is_hard
        assert np.isclose(restored.p_hard(text, vector), router.p_hard(text, vector), atol=1e-4)


def test_threshold_keeps_hard_recall_before_small_share():
    hard = np.array([True] * 10 + [False] * 10)
    p_hard = np.concatenate([[0.2], np.full(9, 0.9), np.full(5, 0.1), np.full(5, 0.3)])
    threshold = pick_threshold(p_hard, hard)
    result = score(p_hard >= threshold, hard)
    assert result["hard_recall"] == 1.0  # giving up the 0.2 query would mean 90%
    assert result["small_share"] == 0.25


def test_shipped_thresholds_send_unsure_queries_to_the_large_model():
    tuned = load_tuned()
    assert 0 < tuned["classifier"]["threshold"] <= MAX_THRESHOLD
    assert 0 < tuned["heuristic_threshold"] <= MAX_THRESHOLD
