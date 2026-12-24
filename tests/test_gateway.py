import asyncio
from dataclasses import replace

import pytest
from conftest import EASY, HARD, LARGE, SMALL

from llm_router_cache.cache import AnswerCache
from llm_router_cache.config import Settings
from llm_router_cache.models import Completion, LLMError, ScriptedModel
from llm_router_cache.pricing import cost_usd


def ok(text="fine", tokens=(100, 50)):
    return Completion(text, "end_turn", *tokens)


def small_fails_with(result):
    return ScriptedModel(lambda model, query: result if model == SMALL else ok("from large"))


def models_called(model):
    return [name for name, _ in model.calls]


def ask(gateway, *queries, **options):
    async def run():
        return [await gateway.ask(query, **options) for query in queries]

    return asyncio.run(run())


def test_easy_goes_small_and_hard_goes_large(make_gateway):
    model = ScriptedModel()
    easy, hard = ask(make_gateway(model), EASY, HARD)
    assert (easy.route, easy.model, hard.route, hard.model) == ("small", SMALL, "large", LARGE)
    assert models_called(model) == [SMALL, LARGE]


def test_repeats_and_paraphrases_come_from_the_cache(make_gateway):
    model = ScriptedModel()
    first, exact, semantic = ask(
        make_gateway(model), EASY, f"  {EASY} ", "Tell me: what is the capital of Peru?"
    )
    assert [first.source, exact.source, semantic.source] == ["model", "exact", "semantic"]
    assert exact.text == semantic.text == first.text
    assert exact.cost_usd == 0
    assert len(model.calls) == 1


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (Completion("partial", "refusal", 10, 5), "refusal"),
        (Completion("I'm sorry, but I can't help with that.", "end_turn", 10, 5), "refusal"),
        (Completion("cut off", "max_tokens", 10, 5), "truncated"),
        (Completion("", "end_turn", 10, 5), "empty"),
        (LLMError("connection"), "error"),
    ],
)
def test_small_model_problems_escalate(make_gateway, result, reason):
    model = small_fails_with(result)
    gateway = make_gateway(model)
    answer, again = ask(gateway, EASY, EASY)
    assert (answer.text, answer.model, answer.escalation) == ("from large", LARGE, reason)
    assert again.source == "exact"  # the good answer is cached, not the bad one
    assert again.text == "from large"
    assert models_called(model) == [SMALL, LARGE]


def test_escalation_pays_for_both_calls(make_gateway):
    model = small_fails_with(Completion("cut", "max_tokens", 100, 50))
    [answer] = ask(make_gateway(model), EASY)
    assert answer.cost_usd == pytest.approx(cost_usd(SMALL, 100, 50) + cost_usd(LARGE, 100, 50))
    assert answer.baseline_usd == pytest.approx(cost_usd(LARGE, 100, 50))


def test_missing_credential_does_not_escalate(make_gateway):
    model = small_fails_with(LLMError("credentials", fatal=True))
    with pytest.raises(LLMError):
        ask(make_gateway(model), EASY)
    assert models_called(model) == [SMALL]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_incomplete_answers_are_returned_but_not_cached(make_gateway, stop_reason):
    model = ScriptedModel(lambda *_: Completion("partial", stop_reason, 1, 1))
    first, second = ask(make_gateway(model), HARD, HARD)
    assert not first.complete
    assert second.source == "model"


def test_time_sensitive_queries_are_never_cached(make_gateway):
    query = "What is the weather in Oslo today?"
    answers = ask(make_gateway(ScriptedModel()), query, query)
    assert [answer.source for answer in answers] == ["model", "model"]


def test_answers_do_not_cross_tenants_prompts_or_versions(make_gateway):
    cache = AnswerCache(":memory:", threshold=0.7, ttl_s=3600, max_entries=100)
    model = ScriptedModel()
    gateway = make_gateway(model, cache=cache)
    newer = make_gateway(model, replace(Settings(), config_version="2"), cache=cache)
    answers = [
        *ask(gateway, EASY, tenant="a"),
        *ask(gateway, EASY, tenant="b"),
        *ask(gateway, EASY, tenant="a", system="Answer in French."),
        *ask(newer, EASY, tenant="a"),
    ]
    assert {answer.source for answer in answers} == {"model"}
    assert ask(gateway, EASY, tenant="a")[0].source == "exact"


def test_long_queries_skip_the_semantic_cache(make_gateway):
    long = "word " * 300
    answers = ask(make_gateway(ScriptedModel()), long + "alpha", long + "beta", long + "beta")
    assert [answer.source for answer in answers] == ["model", "model", "exact"]


class SlowModel(ScriptedModel):
    async def complete(self, **kwargs):
        await asyncio.sleep(0.05)
        return await super().complete(**kwargs)


def test_concurrent_identical_requests_make_one_call(make_gateway):
    model = SlowModel(lambda *_: ok())
    gateway = make_gateway(model)

    async def run():
        same = [gateway.ask(EASY, tenant="a") for _ in range(5)]
        return await asyncio.gather(*same, gateway.ask(EASY, tenant="b"))

    answers = asyncio.run(run())
    assert len(model.calls) == 2  # one per tenant
    assert sorted(a.source for a in answers) == ["coalesced"] * 4 + ["model"] * 2
    assert sum(a.cost_usd > 0 for a in answers) == 2


def test_a_disconnected_client_does_not_cancel_the_others(make_gateway):
    model = SlowModel(lambda *_: ok())
    gateway = make_gateway(model)

    async def run():
        first = asyncio.create_task(gateway.ask(EASY))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(gateway.ask(EASY))
        await asyncio.sleep(0.01)
        first.cancel()
        return await second

    assert asyncio.run(run()).text == "fine"
    assert len(model.calls) == 1


def test_a_failure_reaches_every_waiter_and_is_not_remembered(make_gateway):
    results = [LLMError("connection"), ok()]
    gateway = make_gateway(SlowModel(lambda *_: results.pop(0)))

    async def run():
        waiters = [gateway.ask(HARD) for _ in range(3)]
        failures = await asyncio.gather(*waiters, return_exceptions=True)
        return failures, await gateway.ask(HARD)

    failures, answer = asyncio.run(run())
    assert all(isinstance(failure, LLMError) for failure in failures)
    assert answer.text == "fine"


def test_a_broken_cache_does_not_break_answers(make_gateway):
    cache = AnswerCache(":memory:", threshold=0.7, ttl_s=3600, max_entries=100)
    cache.close()
    gateway = make_gateway(ScriptedModel(), cache=cache)
    assert ask(gateway, EASY)[0].source == "model"
    assert b'lrc_errors_total{kind="cache"}' in gateway.metrics.render()
