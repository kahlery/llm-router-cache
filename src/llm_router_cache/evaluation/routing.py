"""Train, tune and score the router. Labels follow the rule in data/README.md."""

import warnings

import numpy as np

from ..embeddings import Embedder
from ..router import ClassifierRouter, HeuristicRouter, text_features
from .common import pct, ratio, table, wilson

TARGET_HARD_RECALL = 0.95
MAX_THRESHOLD = 0.5  # never send a query the router thinks is more likely hard to the small model


def _split(queries: list[dict], split: str) -> tuple[list[str], np.ndarray]:
    rows = [q for q in queries if q["split"] == split]
    return [q["query"] for q in rows], np.array([q["label"] == "hard" for q in rows])


def pick_threshold(p_hard: np.ndarray, hard: np.ndarray) -> float:
    """Most traffic to the small model while hard recall stays on target; ties go lower."""
    best, best_small = 0.0, -1
    for threshold in np.arange(0.01, MAX_THRESHOLD + 1e-9, 0.01):
        small = p_hard < threshold
        if np.mean(~small[hard]) >= TARGET_HARD_RECALL and small.sum() > best_small:
            best, best_small = round(float(threshold), 2), small.sum()
    return best


def _length_scores(texts: list[str]) -> np.ndarray:
    """Words / 100. A probe: if length alone does well, the labels leak through style."""
    return np.array([len(text.split()) / 100 for text in texts])


def tune_heuristic(queries: list[dict]) -> float:
    texts, hard = _split(queries, "validation")
    scorer = HeuristicRouter(0.5)
    return pick_threshold(np.array([scorer.p_hard(text) for text in texts]), hard)


def train(queries: list[dict], embedder: Embedder) -> ClassifierRouter:
    """Fit on train; choose the regularisation strength and the threshold on validation."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    texts, hard = _split(queries, "train")
    features = np.array([text_features(text) for text in texts])
    mean, std = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    inputs = np.hstack([embedder.embed(texts), (features - mean) / std])

    val_texts, val_hard = _split(queries, "validation")
    val_vectors = embedder.embed(val_texts)
    best_loss, best = np.inf, None
    warnings.filterwarnings("ignore", "'C' was deprecated", FutureWarning)
    for strength in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        fitted = LogisticRegression(C=strength, max_iter=5_000).fit(inputs, hard)
        router = ClassifierRouter(0.5, fitted.coef_[0], float(fitted.intercept_[0]), mean, std)
        p_hard = np.array(
            [router.p_hard(*pair) for pair in zip(val_texts, val_vectors, strict=True)]
        )
        loss = log_loss(val_hard, p_hard)
        if loss < best_loss:
            router.threshold = pick_threshold(p_hard, val_hard)
            best_loss, best = loss, router
    return best


def score(sent_large: np.ndarray, hard: np.ndarray) -> dict:
    hard_large, hard_small = int((sent_large & hard).sum()), int((~sent_large & hard).sum())
    easy_large, easy_small = int((sent_large & ~hard).sum()), int((~sent_large & ~hard).sum())
    return {
        "accuracy": ratio(hard_large + easy_small, len(hard)),
        "accuracy_ci95": wilson(hard_large + easy_small, len(hard)),
        "hard_recall": ratio(hard_large, hard_large + hard_small),
        "hard_recall_ci95": wilson(hard_large, hard_large + hard_small),
        "small_share": ratio(easy_small + hard_small, len(hard)),
        "confusion": {
            "hard_to_large": hard_large,
            "hard_to_small": hard_small,
            "easy_to_large": easy_large,
            "easy_to_small": easy_small,
        },
    }


def _random_baseline(hard: np.ndarray, small_share: float) -> dict:
    rng = np.random.default_rng(0)
    runs = [score(rng.random(len(hard)) >= small_share, hard) for _ in range(2_000)]
    return {
        key: round(float(np.mean([run[key] for run in runs])), 4)
        for key in ("accuracy", "hard_recall", "small_share")
    }


def evaluate(queries: list[dict], embedder: Embedder, tuned: dict) -> dict:
    routers = {
        "heuristic": HeuristicRouter(tuned["heuristic_threshold"]),
        "classifier": ClassifierRouter.from_dict(tuned["classifier"]),
    }
    report: dict = {"thresholds": {name: r.threshold for name, r in routers.items()}}
    for split in ("validation", "test"):
        texts, hard = _split(queries, split)
        vectors = embedder.embed(texts)
        report[split] = {}
        for name, router in routers.items():
            p_hard = np.array([router.p_hard(*pair) for pair in zip(texts, vectors, strict=True)])
            sent_large = p_hard >= router.threshold
            report[split][name] = score(sent_large, hard) | {
                "hard_sent_to_small": [
                    text
                    for text, large, is_hard in zip(texts, sent_large, hard, strict=True)
                    if is_hard and not large
                ]
            }
    val_texts, val_hard = _split(queries, "validation")
    length_threshold = pick_threshold(_length_scores(val_texts), val_hard)
    report["thresholds"]["length_only_words"] = round(length_threshold * 100)
    report["test"] |= {
        "length_only": score(_length_scores(texts) >= length_threshold, hard),
        "always_small": score(np.zeros(len(hard), bool), hard),
        "always_large": score(np.ones(len(hard), bool), hard),
        "random_same_share": _random_baseline(hard, report["test"]["classifier"]["small_share"]),
    }

    # Leakage check: how close does any test query come to one used for training or tuning?
    seen = [q["query"] for q in queries if q["split"] != "test"]
    similarity = vectors @ embedder.embed(seen).T
    test_index, seen_index = np.unravel_index(similarity.argmax(), similarity.shape)
    report["closest_cross_split_pair"] = {
        "cosine": round(float(similarity.max()), 3),
        "test": texts[test_index],
        "other": seen[seen_index],
    }
    return report


def format_tables(report: dict) -> str:
    rows = [
        [name, pct(r["accuracy"]), pct(r["hard_recall"]), pct(r["small_share"])]
        for name, r in report["router"]["test"].items()
    ]
    return "\nROUTER (test split)\n" + table(
        ["router", "accuracy", "hard recall", "sent to small"], rows
    )
