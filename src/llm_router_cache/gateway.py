"""The request pipeline: exact cache, semantic cache, router, model, store."""

import asyncio
import sqlite3
import time
from dataclasses import dataclass, replace

import numpy as np

from . import guard
from .cache import AnswerCache, Entry, SemanticResult, namespace_key
from .config import Settings
from .embeddings import Embedder
from .metrics import Metrics
from .models import ChatModel, Completion, LLMError
from .pricing import cost_usd
from .router import Router


@dataclass(frozen=True)
class Answer:
    text: str
    source: str  # exact | semantic | coalesced | model
    model: str  # the model that wrote the text
    stop_reason: str = "end_turn"
    complete: bool = True
    route: str | None = None
    p_hard: float | None = None
    escalation: str | None = None  # why the small model's answer was discarded
    similarity: float | None = None
    input_tokens: int = 0  # billed for this request, across all model calls
    output_tokens: int = 0
    cost_usd: float = 0.0
    baseline_usd: float = 0.0  # estimate: the large model, no cache, same token counts
    latency_ms: float = 0.0


class Gateway:
    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder,
        router: Router,
        cache: AnswerCache,
        model: ChatModel,
    ) -> None:
        self.settings = settings
        self.metrics = Metrics()
        self._embedder = embedder
        self._router = router
        self._cache = cache
        self._model = model
        self._in_flight: dict[tuple[str, str], asyncio.Task[Answer]] = {}

    async def ask(self, query: str, *, system: str = "", tenant: str = "default") -> Answer:
        started = time.perf_counter()
        query = query.strip()
        key = (self._namespace(tenant, system), query)

        # Identical concurrent requests share one task. shield() keeps that task alive when one
        # of the waiting clients disconnects.
        task = self._in_flight.get(key)
        joined = task is not None
        if task is None:
            task = asyncio.create_task(self._answer(key[0], query, system))
            self._in_flight[key] = task
            task.add_done_callback(lambda done: self._finish(key, done))
        answer = await asyncio.shield(task)

        if joined:
            answer = replace(
                answer, source="coalesced", input_tokens=0, output_tokens=0, cost_usd=0.0
            )
        seconds = time.perf_counter() - started
        self.metrics.record_answer(answer.source, seconds, answer.baseline_usd)
        return replace(answer, latency_ms=seconds * 1000)

    def _finish(self, key: tuple[str, str], task: asyncio.Task[Answer]) -> None:
        self._in_flight.pop(key, None)
        if not task.cancelled():
            task.exception()  # mark as retrieved even if every waiter has gone

    def _namespace(self, tenant: str, system: str) -> str:
        s = self.settings
        return namespace_key(
            tenant=tenant,
            system=system,
            small=f"{s.small_model}/{s.small_effort}",
            large=f"{s.large_model}/{s.large_effort}",
            max_tokens=s.max_tokens,
            embedder=self._embedder.name,
            version=s.config_version,
        )

    async def _answer(self, namespace: str, query: str, system: str) -> Answer:
        time_sensitive = guard.is_time_sensitive(query)
        if not time_sensitive:
            entry: Entry | None = await self._cache_call(self._cache.get_exact, namespace, query)
            if entry:
                return self._from_cache(entry, "exact")

        vector = (await asyncio.to_thread(self._embedder.embed, [query]))[0]
        semantic = len(query) <= self.settings.semantic_max_chars
        if semantic and not time_sensitive:
            found: SemanticResult | None = await self._cache_call(
                self._cache.find_similar, namespace, query, vector
            )
            if found:
                for rule, count in found.rejections.items():
                    self.metrics.guard_rejections.labels(rule).inc(count)
                if found.entry:
                    return self._from_cache(found.entry, "semantic", found.similarity)

        answer, completion = await self._from_model(query, system, vector)
        if time_sensitive:
            self.metrics.uncacheable.labels("time_sensitive").inc()
        elif completion.problem:
            self.metrics.uncacheable.labels(completion.problem).inc()
        else:
            await self._cache_call(
                self._cache.put,
                namespace,
                query,
                vector if semantic else None,
                answer=completion.text,
                model=answer.model,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
            )
        return answer

    async def _cache_call(self, function, *args, **kwargs):
        """Run a cache operation off the event loop; a broken cache must not break answers."""
        try:
            return await asyncio.to_thread(function, *args, **kwargs)
        except sqlite3.Error:
            self.metrics.errors.labels("cache").inc()
            return None

    def _from_cache(self, entry: Entry, source: str, similarity: float | None = None) -> Answer:
        return Answer(
            text=entry.answer,
            source=source,
            model=entry.model,
            similarity=similarity,
            baseline_usd=self._baseline(entry.input_tokens, entry.output_tokens),
        )

    def _baseline(self, input_tokens: int, output_tokens: int) -> float:
        return cost_usd(self.settings.large_model, input_tokens, output_tokens)

    async def _from_model(
        self, query: str, system: str, vector: np.ndarray
    ) -> tuple[Answer, Completion]:
        s = self.settings
        p_hard = self._router.p_hard(query, vector)
        route = "small" if p_hard < self._router.threshold else "large"
        self.metrics.routes.labels(route).inc()

        spent: list[tuple[str, Completion]] = []
        escalation = None
        if route == "small":
            try:
                completion = await self._call(s.small_model, s.small_effort, query, system)
                spent.append((s.small_model, completion))
                escalation = completion.problem
            except LLMError as exc:
                if exc.fatal:
                    raise
                escalation = "error"
            if escalation:
                self.metrics.escalations.labels(escalation).inc()
        if route == "large" or escalation:
            completion = await self._call(s.large_model, s.large_effort, query, system)
            spent.append((s.large_model, completion))

        answer = Answer(
            text=completion.text,
            source="model",
            model=spent[-1][0],
            stop_reason=completion.stop_reason,
            complete=completion.problem is None,
            route=route,
            p_hard=p_hard,
            escalation=escalation,
            input_tokens=sum(c.input_tokens for _, c in spent),
            output_tokens=sum(c.output_tokens for _, c in spent),
            cost_usd=sum(cost_usd(m, c.input_tokens, c.output_tokens) for m, c in spent),
            baseline_usd=self._baseline(completion.input_tokens, completion.output_tokens),
        )
        return answer, completion

    async def _call(self, model: str, effort: str, query: str, system: str) -> Completion:
        try:
            completion = await self._model.complete(
                model=model,
                system=system,
                query=query,
                max_tokens=self.settings.max_tokens,
                effort=effort,
            )
        except LLMError as exc:
            self.metrics.errors.labels(exc.kind).inc()
            raise
        tokens = (completion.input_tokens, completion.output_tokens)
        self.metrics.record_upstream(model, *tokens, cost_usd(model, *tokens))
        return completion
