import pytest
from conftest import EASY, LARGE, SMALL
from fastapi.testclient import TestClient

from llm_router_cache.api import create_app
from llm_router_cache.models import Completion, LLMError, ScriptedModel


@pytest.fixture
def client_for(make_gateway):
    return lambda model: TestClient(create_app(make_gateway(model)))


def samples(client):
    lines = client.get("/metrics").text.splitlines()
    return dict(line.rsplit(" ", 1) for line in lines if not line.startswith("#"))


def test_ask_health_and_metrics(client_for):
    model = ScriptedModel(lambda *_: Completion("Lima", "end_turn", 1_000, 1_000))
    client = client_for(model)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.post("/v1/ask", json={"query": EASY}).json()["text"] == "Lima"
    assert client.post("/v1/ask", json={"query": EASY}).json()["source"] == "exact"

    values = samples(client)
    assert float(values['lrc_requests_total{source="exact"}']) == 1
    assert float(values['lrc_hit_ratio{type="exact"}']) == 0.5
    assert float(values['lrc_routes_total{route="small"}']) == 1
    assert float(values[f'lrc_tokens_total{{direction="input",model="{SMALL}"}}']) == 1_000
    # Two large-model answers at $0.024 against one small-model answer at $0.0006.
    assert float(values["lrc_savings_usd"]) == pytest.approx(0.048 - 0.0006)
    assert 'lrc_latency_quantile_seconds{quantile="0.95",source="exact"}' in values


def test_escalations_and_errors_are_counted(client_for):
    model = ScriptedModel(
        lambda name, _: (
            LLMError("rate_limit") if name == SMALL else Completion("x", "end_turn", 1, 1)
        )
    )
    client = client_for(model)
    assert client.post("/v1/ask", json={"query": EASY}).json()["model"] == LARGE
    values = samples(client)
    assert float(values['lrc_escalations_total{reason="error"}']) == 1
    assert float(values['lrc_errors_total{kind="rate_limit"}']) == 1


@pytest.mark.parametrize(
    ("error", "status"),
    [(LLMError("connection"), 502), (LLMError("credentials", fatal=True), 503)],
)
def test_upstream_failures_become_http_errors(client_for, error, status):
    client = client_for(ScriptedModel(lambda *_: error))
    assert client.post("/v1/ask", json={"query": EASY}).status_code == status


@pytest.mark.parametrize("body", [{}, {"query": "   "}, {"query": "hi", "tennant": "typo"}])
def test_invalid_requests_are_rejected(client_for, body):
    assert client_for(ScriptedModel()).post("/v1/ask", json=body).status_code == 422
