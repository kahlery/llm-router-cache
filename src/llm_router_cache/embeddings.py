"""Text embedders. Vectors are unit length, so a dot product is a cosine similarity."""

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one unit-length float32 row per text."""
        ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


class FastEmbedder:
    """Local ONNX model through fastembed; downloads the model on first use."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding  # slow import, not needed by tests

        self.name = model_name
        self._model = TextEmbedding(model_name)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return _normalise(np.stack(list(self._model.embed(list(texts)))))


class HashEmbedder:
    """Deterministic bag of hashed words, for tests. It has no notion of meaning."""

    name = "hash-256"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 256))
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                bucket, sign = hashlib.blake2b(word.encode(), digest_size=2).digest()
                vectors[row, bucket] += 1.0 if sign % 2 else -1.0
        return _normalise(vectors)
