import asyncio
import json
import os

import anthropic
import httpx2
import pytest

from llm_router_cache.models import AnthropicModel, LLMError
from llm_router_cache.pricing import cost_usd

REQUEST = {
    "model": "claude-haiku-5-5",
    "system": "Be brief.",
    "query": "Hi",
    "max_tokens": 100,
    "effort": "low",
}


def call(handler, **changes):
    async def run():
        transport = httpx2.MockTransport(handler)
        http_client = anthropic.DefaultAsyncHttpxClient(transport=transport)
        async with anthropic.AsyncAnthropic(
            api_key="test", max_retries=0, http_client=http_client
        ) as client:
            return await AnthropicModel(client).complete(**(REQUEST | changes))

    return asyncio.run(run())


def reply(stop_reason="end_turn"):
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "text", "text": "Hello"},
            ],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 7, "output_tokens": 3},
        },
    )


def test_request_shape_and_text_extraction():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply()

    completion = call(handler)
    assert (completion.text, completion.input_tokens, completion.output_tokens) == ("Hello", 7, 3)
    assert completion.problem is None
    assert bodies[0] == {
        "model": "claude-haiku-5-5",
        "max_tokens": 100,
        "system": "Be brief.",
        "output_config": {"effort": "low"},
        "messages": [{"role": "user", "content": "Hi"}],
    }
    call(handler, system="")
    assert "system" not in bodies[1]


@pytest.mark.parametrize(
    ("stop_reason", "problem"),
    [("refusal", "refusal"), ("max_tokens", "truncated"), ("pause_turn", "incomplete")],
)
def test_unfinished_answers_are_flagged(stop_reason, problem):
    assert call(lambda _: reply(stop_reason)).problem == problem


@pytest.mark.parametrize(
    ("status", "kind", "fatal"),
    [(401, "credentials", True), (429, "rate_limit", False), (529, "api_status", False)],
)
def test_api_errors_are_translated(status, kind, fatal):
    body = {"type": "error", "error": {"type": "some_error", "message": "no"}}
    with pytest.raises(LLMError) as caught:
        call(lambda _: httpx2.Response(status, json=body))
    assert (caught.value.kind, caught.value.fatal) == (kind, fatal)


def test_connection_errors_are_translated():
    def handler(request):
        raise httpx2.ConnectError("down", request=request)

    with pytest.raises(LLMError, match="connection"):
        call(handler)


def test_long_prompts_use_the_higher_price():
    assert cost_usd("claude-haiku-5-5", 100_000, 1_000) == pytest.approx(0.0105)
    assert cost_usd("claude-haiku-5-5", 100_001, 1_000) == pytest.approx(0.0525005)
    assert cost_usd("claude-opus-5-6", 1_000_000, 1_000_000) == pytest.approx(24)


def test_no_credential_at_all_is_fatal(monkeypatch, tmp_path):
    for name in [n for n in os.environ if n.startswith(("ANTHROPIC_", "XDG_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    http_client = anthropic.DefaultAsyncHttpxClient(
        transport=httpx2.MockTransport(lambda _: reply())
    )
    model = AnthropicModel(anthropic.AsyncAnthropic(http_client=http_client))
    with pytest.raises(LLMError) as caught:
        asyncio.run(model.complete(**REQUEST))
    assert caught.value.fatal
