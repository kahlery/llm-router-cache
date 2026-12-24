"""Command line: lrc ask | serve | eval."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import anthropic

from .cache import AnswerCache
from .config import Settings
from .embeddings import FastEmbedder
from .gateway import Gateway
from .models import AnthropicModel, ChatModel, LLMError, ScriptedModel
from .router import ClassifierRouter, HeuristicRouter, load_tuned


def build_gateway(settings: Settings, model: ChatModel) -> Gateway:
    tuned = load_tuned()
    if settings.router == "heuristic":
        router = HeuristicRouter(tuned["heuristic_threshold"])
    elif settings.embedding_model == tuned["embedder"]:
        router = ClassifierRouter.from_dict(tuned["classifier"])
    else:
        sys.exit(
            f"the classifier was trained on {tuned['embedder']}: "
            "set LRC_ROUTER=heuristic or run lrc eval --retrain"
        )
    if settings.router_threshold is not None:
        router.threshold = settings.router_threshold
    threshold = settings.cache_threshold
    cache = AnswerCache(
        settings.cache_path,
        threshold=tuned["cache_threshold"] if threshold is None else threshold,
        ttl_s=settings.cache_ttl_s,
        max_entries=settings.cache_max_entries,
    )
    embedder = FastEmbedder(settings.embedding_model)
    return Gateway(settings, embedder=embedder, router=router, cache=cache, model=model)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lrc", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="answer one query")
    ask.add_argument("query")
    ask.add_argument("--system", default="")
    ask.add_argument("--tenant", default="default")

    serve = commands.add_parser("serve", help="run the HTTP service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    for command in (ask, serve):
        command.add_argument(
            "--fake", action="store_true", help="use a fake model: no credential, no cost"
        )

    evaluate = commands.add_parser("eval", help="run the evaluation (offline by default)")
    evaluate.add_argument("--data", type=Path, default=Path("data"))
    evaluate.add_argument("--out", type=Path, default=Path("results/eval.json"))
    evaluate.add_argument(
        "--retrain", action="store_true", help="refit the classifier and retune all thresholds"
    )
    evaluate.add_argument(
        "--live-quality",
        type=int,
        metavar="N",
        help="instead, compare small and large answers on N test queries (billed API calls)",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    settings = Settings.from_env()
    try:
        if args.command == "eval" and not args.live_quality:
            model: ChatModel = ScriptedModel()  # the offline evaluation never calls a real model
        elif args.command != "eval" and args.fake:
            model = ScriptedModel()
            settings = replace(settings, cache_path=":memory:")  # keep fakes out of the real cache
        else:
            model = AnthropicModel(anthropic.AsyncAnthropic(timeout=settings.timeout_s))

        if args.command == "eval":
            from .evaluation import run

            run(args, settings, model)
        elif args.command == "serve":
            import uvicorn

            from .api import create_app

            uvicorn.run(create_app(build_gateway(settings, model)), host=args.host, port=args.port)
        else:
            gateway = build_gateway(settings, model)
            answer = asdict(
                asyncio.run(gateway.ask(args.query, system=args.system, tenant=args.tenant))
            )
            print(answer.pop("text"))
            print(json.dumps(answer), file=sys.stderr)
    except anthropic.CredentialsError as exc:
        sys.exit(f"cannot load the Anthropic credential: {exc}")
    except LLMError as exc:
        hint = " (run ant auth login or set ANTHROPIC_API_KEY)" if exc.fatal else ""
        sys.exit(f"model call failed: {exc.kind}{hint}")
