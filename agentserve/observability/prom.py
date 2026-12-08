"""Live Prometheus endpoint. One HTTP server per process; every run of a sweep
adds its MetricStore to the shared collector (series are told apart by the
`run` label), so Prometheus keeps scraping finished points' final values."""
from __future__ import annotations

import sys
import threading
import time
from typing import Any

from agentserve.core.registry import register
from agentserve.observability.base import ExportContext, Exporter
from agentserve.observability.metrics import COUNTER, HIST, MetricsModel, MetricStore
from agentserve.observability.openmetrics import const_labels

_SERVERS: dict[int, "_StoreCollector"] = {}


class _StoreCollector:
    def __init__(self, keep_runs: int) -> None:
        self.stores: list[MetricStore] = []
        self.keep_runs = keep_runs
        self.scraped = threading.Event()   # set on every collect (scrape)
        self.ever_scraped = False

    def add(self, store: MetricStore) -> None:
        self.stores.append(store)
        del self.stores[: -self.keep_runs]

    def collect(self):  # prometheus_client custom collector protocol
        self.ever_scraped = True
        self.scraped.set()
        from prometheus_client.core import (CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily)
        from prometheus_client.samples import Exemplar
        fams: dict[str, Any] = {}
        for store in list(self.stores):
            cnames, cvals = list(store.const), list(store.const.values())
            for name, typ, help_, labels, items in store.snapshot():
                lnames = cnames + list(labels)
                if name not in fams:
                    cls = {COUNTER: CounterMetricFamily, HIST: HistogramMetricFamily}.get(typ, GaugeMetricFamily)
                    fams[name] = cls(name, help_, labels=lnames)
                fam = fams[name]
                for k, v in items:
                    lv = cvals + list(k)
                    if typ == HIST:
                        buckets = []
                        for i, (le, acc) in enumerate(v.cumulative()):
                            ex = v.exemplars.get(i)  # (labels, value, unix ts) -> links a bucket to a trace
                            buckets.append((le, acc, Exemplar(*ex)) if ex else (le, acc))
                        fam.add_metric(lv, buckets, v.sum)
                    else:
                        fam.add_metric(lv, v)
        yield from fams.values()


@register("exporter", "prometheus")
class PrometheusExporter(Exporter):
    def __init__(self, port: int = 9464, addr: str = "0.0.0.0", keep_runs: int = 50, **params: Any) -> None:
        super().__init__(port=port, addr=addr, keep_runs=keep_runs, **params)
        self.port, self.addr, self.keep_runs = port, addr, keep_runs
        self.model: MetricsModel | None = None

    def start(self, ctx: ExportContext) -> None:
        super().start(ctx)
        from agentserve.observability.slo import bucket_overrides
        coll = _SERVERS.get(self.port)
        if coll is None:
            from prometheus_client import CollectorRegistry, start_http_server
            reg = CollectorRegistry(auto_describe=False)
            coll = _StoreCollector(self.keep_runs)
            reg.register(coll)
            try:
                start_http_server(self.port, addr=self.addr, registry=reg)
            except OSError as e:
                print(f"[observability] prometheus exporter could not bind :{self.port}: {e}", file=sys.stderr)
                return
            _SERVERS[self.port] = coll
            print(f"[observability] metrics at http://localhost:{self.port}/metrics", file=sys.stderr)
        store = MetricStore(const_labels(ctx), bucket_overrides(ctx.slo))
        self.model = MetricsModel(store, ctx)
        coll.add(store)

    def on_event(self, t: float, kind: str, f: dict[str, Any]) -> None:
        if self.model is not None:
            self.model.feed(t, kind, f)

    def stop(self, t: float) -> None:
        """Wait for one more scrape so the run's final values reach Prometheus even
        when the process exits right after the last point (only if someone scrapes)."""
        coll = _SERVERS.get(self.port)
        if self.model is None or coll is None or not coll.ever_scraped:
            return
        coll.scraped.clear()
        deadline = time.monotonic() + float(self.params.get("final_scrape_timeout", 3.0))
        while time.monotonic() < deadline and not coll.scraped.wait(0.1):
            pass
