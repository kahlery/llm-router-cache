"""Offline evaluation of the router, the semantic cache, latency and cost."""

import asyncio
import json
import platform
from argparse import Namespace
from datetime import date
from importlib import resources
from pathlib import Path

from ..config import Settings
from ..embeddings import FastEmbedder
from ..models import ChatModel
from ..router import ClassifierRouter, load_tuned
from . import caching, latency, quality, replay, routing
from .common import MemoEmbedder, load_jsonl


def run(args: Namespace, settings: Settings, model: ChatModel) -> None:
    embedder = MemoEmbedder(FastEmbedder(settings.embedding_model))
    queries = load_jsonl(args.data / "router.jsonl")
    pairs = load_jsonl(args.data / "cache_pairs.jsonl")

    if args.live_quality:
        router = ClassifierRouter.from_dict(load_tuned()["classifier"])
        report = asyncio.run(
            quality.evaluate(queries, embedder, router, model, settings, args.live_quality)
        )
        _write(args.out.with_name("quality.json"), report)
        print(json.dumps(report["summary"], indent=2))
        return

    if args.retrain:
        tuned = {
            "embedder": embedder.name,
            "heuristic_threshold": routing.tune_heuristic(queries),
            "cache_threshold": caching.tune(pairs, embedder),
            "classifier": routing.train(queries, embedder).to_dict(),
        }
        _write(Path(str(resources.files("llm_router_cache") / "tuned.json")), tuned)
    tuned = load_tuned()

    report = {
        "date": date.today().isoformat(),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "embedder": embedder.name,
        "router": routing.evaluate(queries, embedder, tuned),
        "cache": caching.evaluate(pairs, embedder, tuned["cache_threshold"]),
        "latency_ms": asyncio.run(latency.measure(queries, embedder.inner, tuned)),
        "replay_simulation": asyncio.run(replay.simulate(queries, pairs, embedder, tuned)),
        "answer_quality": "not measured: needs a credential, see lrc eval --live-quality",
    }
    _write(args.out, report)
    for section in (routing, caching, latency, replay):
        print(section.format_tables(report))
    print(f"full report: {args.out}")


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
