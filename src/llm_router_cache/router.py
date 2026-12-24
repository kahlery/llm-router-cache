"""Easy/hard routing: a transparent heuristic and a small trained classifier.

Both return P(hard). A query goes to the small model only when P(hard) is below the threshold.
"""

import json
import re
from dataclasses import dataclass
from importlib import resources
from typing import Protocol

import numpy as np

_HARD_CUES = re.compile(
    r"\b(why|explain|compare|design|prove|derive|diagnos\w+|debug|trade-?offs?|plan|analy[sz]e|"
    r"evaluate|assess|argue|critique|justify|weigh|should (?:we|i)|refactor|optimi[sz]e|"
    r"step by step|strategy|recommend|investigate|propose|defend)\b",
    re.IGNORECASE,
)
_EASY_OPENING = re.compile(
    r"^(what (is|are|does|do)|who|when|which|where|how (many|much|long|old|do i)|define|convert|"
    r"translate|name|state|in which)\b",
    re.IGNORECASE,
)


def text_features(query: str) -> np.ndarray:
    """[log word count, sentences, commas, reasoning cues (max 3), factual opening]"""
    return np.array(
        [
            np.log1p(len(query.split())),
            len(re.findall(r"[.?!](\s|$)", query)),
            query.count(","),
            min(len(_HARD_CUES.findall(query)), 3),
            float(bool(_EASY_OPENING.match(query))),
        ]
    )


class Router(Protocol):
    threshold: float

    def p_hard(self, query: str, vector: np.ndarray) -> float: ...


def _sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-value)))


@dataclass
class HeuristicRouter:
    """Hand-set weights: longer, multi-sentence and "reasoning verb" queries score higher."""

    threshold: float

    def p_hard(self, query: str, vector: np.ndarray | None = None) -> float:
        weights = np.array([1.5, 0.5, 0.3, 1.5, -1.5])
        return _sigmoid(text_features(query) @ weights - 4.5)


@dataclass
class ClassifierRouter:
    """Logistic regression on [embedding, standardised text features]; inference is numpy only."""

    threshold: float
    weights: np.ndarray
    intercept: float
    feature_mean: np.ndarray
    feature_std: np.ndarray

    def p_hard(self, query: str, vector: np.ndarray) -> float:
        features = (text_features(query) - self.feature_mean) / self.feature_std
        return _sigmoid(np.concatenate([vector, features]) @ self.weights + self.intercept)

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "intercept": self.intercept,
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "weights": [round(float(w), 6) for w in self.weights],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ClassifierRouter":
        return cls(
            threshold=data["threshold"],
            weights=np.array(data["weights"]),
            intercept=data["intercept"],
            feature_mean=np.array(data["feature_mean"]),
            feature_std=np.array(data["feature_std"]),
        )


def load_tuned() -> dict:
    """Classifier weights and thresholds written by "lrc eval --retrain"."""
    return json.loads(resources.files(__package__).joinpath("tuned.json").read_text())
