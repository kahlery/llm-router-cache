"""Runtime settings, read from LRC_* environment variables."""

import os
from dataclasses import dataclass, fields

from .pricing import PRICES


@dataclass(frozen=True)
class Settings:
    small_model: str = "claude-haiku-5-5"
    large_model: str = "claude-opus-5-6"
    small_effort: str = "low"
    large_effort: str = "medium"
    max_tokens: int = 16_000
    timeout_s: float = 120.0
    router: str = "classifier"  # or "heuristic"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # None means: use the values tuned on the validation split (tuned.json).
    router_threshold: float | None = None
    cache_threshold: float | None = None
    cache_path: str = "lrc-cache.db"
    cache_ttl_s: float = 7 * 24 * 3600
    cache_max_entries: int = 10_000
    # The embedding model only sees the first 512 tokens, so two long prompts that differ
    # near the end would look identical. Longer queries use the exact cache only.
    semantic_max_chars: int = 1_000
    # Bump to invalidate every cached answer, e.g. after a prompt or policy change.
    config_version: str = "1"

    def __post_init__(self) -> None:
        for model in (self.small_model, self.large_model):
            if model not in PRICES:
                raise ValueError(f"no price for model {model!r}: add it to pricing.PRICES")
        if self.router not in ("classifier", "heuristic"):
            raise ValueError(f"unknown router {self.router!r}")

    @classmethod
    def from_env(cls) -> "Settings":
        values = {}
        for field in fields(cls):
            raw = os.environ.get(f"LRC_{field.name.upper()}")
            if raw is not None:
                convert = float if field.type == (float | None) else field.type
                values[field.name] = convert(raw)
        return cls(**values)
