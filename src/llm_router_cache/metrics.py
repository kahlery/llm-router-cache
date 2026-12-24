"""Prometheus metrics, one registry per gateway."""

from collections import defaultdict, deque

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily

HIT_SOURCES = ("exact", "semantic", "coalesced")


class Metrics:
    def __init__(self, window: int = 2_000) -> None:
        self.registry = CollectorRegistry()

        def counter(name: str, text: str, *labels: str) -> Counter:
            return Counter(f"lrc_{name}", text, labels, registry=self.registry)

        self.routes = counter("routes", "Router decisions", "route")
        self.escalations = counter("escalations", "Small-to-large escalations", "reason")
        self.errors = counter("errors", "Failed model calls and cache operations", "kind")
        self.uncacheable = counter("uncacheable", "Answers not stored", "reason")
        self.guard_rejections = counter("guard_rejections", "Near misses rejected", "rule")
        self._requests = counter("requests", "Answered requests by source", "source")
        self._tokens = counter("tokens", "Tokens billed upstream", "model", "direction")
        self._cost = counter("cost_usd", "Upstream cost", "model")
        self._baseline_cost = counter(
            "baseline_cost_usd", "Estimated cost had the large model answered every request"
        )
        self._latency = Histogram(
            "lrc_latency_seconds",
            "Request latency by source",
            ["source"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
            registry=self.registry,
        )
        # Plain totals behind the derived gauges in collect().
        self.answered: dict[str, int] = defaultdict(int)
        self.cost_usd = 0.0
        self.baseline_usd = 0.0
        self._recent: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self.registry.register(self)

    def record_answer(self, source: str, seconds: float, baseline_usd: float) -> None:
        self._requests.labels(source).inc()
        self._latency.labels(source).observe(seconds)
        self._baseline_cost.inc(baseline_usd)
        self.answered[source] += 1
        self.baseline_usd += baseline_usd
        self._recent[source].append(seconds)

    def record_upstream(self, model: str, tokens_in: int, tokens_out: int, usd: float) -> None:
        self._tokens.labels(model, "input").inc(tokens_in)
        self._tokens.labels(model, "output").inc(tokens_out)
        self._cost.labels(model).inc(usd)
        self.cost_usd += usd

    def collect(self):
        """Derived gauges, computed at scrape time."""
        total = sum(self.answered.values())
        ratio = GaugeMetricFamily("lrc_hit_ratio", "Share of requests by hit type", labels=["type"])
        for source in HIT_SOURCES:
            ratio.add_metric([source], self.answered.get(source, 0) / total if total else 0.0)
        yield ratio

        quantiles = GaugeMetricFamily(
            "lrc_latency_quantile_seconds",
            "Latency percentiles over the most recent requests",
            labels=["source", "quantile"],
        )
        for source, values in self._recent.items():
            for q in (0.5, 0.95, 0.99):
                quantiles.add_metric([source, str(q)], float(np.quantile(values, q)))
        yield quantiles

        yield GaugeMetricFamily(
            "lrc_savings_usd",
            "Baseline cost minus actual cost",
            value=self.baseline_usd - self.cost_usd,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)
