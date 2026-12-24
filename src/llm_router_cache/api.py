"""FastAPI app: POST /v1/ask, GET /metrics, GET /healthz."""

from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field

from .gateway import Gateway
from .models import LLMError


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=100_000)
    system: str = Field(default="", max_length=100_000)
    tenant: str = Field(default="default", min_length=1, max_length=200)


def create_app(gateway: Gateway) -> FastAPI:
    app = FastAPI(title="llm-router-cache")

    @app.post("/v1/ask")
    async def ask(request: AskRequest) -> dict:
        try:
            answer = await gateway.ask(request.query, system=request.system, tenant=request.tenant)
        except LLMError as exc:
            status = 503 if exc.fatal else 502
            raise HTTPException(status, detail=f"model call failed: {exc.kind}") from exc
        return asdict(answer)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(gateway.metrics.render(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    return app
