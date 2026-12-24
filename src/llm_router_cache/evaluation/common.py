"""Helpers shared by the evaluation modules."""

import json
from collections.abc import Iterable, Sequence
from math import sqrt
from pathlib import Path

import numpy as np

from ..embeddings import Embedder


class MemoEmbedder:
    """Remembers vectors, so repeated evaluation passes do not re-embed the same text."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.name = inner.name
        self._known: dict[str, np.ndarray] = {}

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        missing = [text for text in dict.fromkeys(texts) if text not in self._known]
        if missing:
            self._known.update(zip(missing, self.inner.embed(missing), strict=True))
        return np.stack([self._known[text] for text in texts])


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def ratio(part: float, whole: float) -> float | None:
    return round(part / whole, 4) if whole else None


def wilson(successes: int, total: int) -> list[float]:
    """95% confidence interval for a proportion."""
    z, p = 1.96, successes / total
    centre = p + z * z / (2 * total)
    margin = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return [round((centre - margin) / scale, 3), round((centre + margin) / scale, 3)]


def percentiles(values: Sequence[float]) -> dict[str, float]:
    return {f"p{q}": round(float(np.percentile(values, q)), 3) for q in (50, 95, 99)}


def table(header: Sequence[str], rows: Iterable[Sequence]) -> str:
    """Markdown table, so the output can go straight into the README."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"
