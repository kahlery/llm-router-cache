from collections.abc import Callable

import pytest

from llm_router_cache.cache import AnswerCache
from llm_router_cache.config import Settings
from llm_router_cache.embeddings import HashEmbedder
from llm_router_cache.gateway import Gateway
from llm_router_cache.models import ScriptedModel
from llm_router_cache.router import HeuristicRouter

SMALL, LARGE = Settings().small_model, Settings().large_model
EASY = "What is the capital of Peru?"
HARD = (
    "Compare two database designs, weigh the trade-offs and justify a migration plan step by step."
)


@pytest.fixture
def make_gateway() -> Callable[..., Gateway]:
    """Gateway with a hash embedder, the heuristic router and a scripted model."""

    def make(model: ScriptedModel, settings: Settings | None = None, cache=None) -> Gateway:
        if cache is None:  # an empty cache is falsy, so "cache or ..." would replace it
            cache = AnswerCache(":memory:", threshold=0.7, ttl_s=3600, max_entries=100)
        return Gateway(
            settings or Settings(),
            embedder=HashEmbedder(),
            router=HeuristicRouter(0.5),
            cache=cache,
            model=model,
        )

    return make
