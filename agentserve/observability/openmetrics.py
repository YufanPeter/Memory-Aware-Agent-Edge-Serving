"""Timestamped OpenMetrics output, for backfilling a run into Prometheus with
`promtool tsdb create-blocks-from openmetrics` (deploy/observability/backfill.sh)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from agentserve.core.registry import register
from agentserve.observability.base import ExportContext, Exporter
from agentserve.observability.metrics import COUNTER, HIST, Hist, MetricsModel, MetricStore, fmt_float


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(names: tuple[str, ...], values: tuple[str, ...], const: dict[str, str], extra: str = "") -> str:
    parts = [f'{k}="{_esc(v)}"' for k, v in const.items()]
    parts += [f'{n}="{_esc(v)}"' for n, v in zip(names, values) if v != ""]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


class OpenMetricsRecorder:
    """Samples a MetricStore at event-time steps; writes each series' history.

    A series is written when its value changes, and at least every `keepalive`
    seconds so it stays within Prometheus' lookback while unchanged."""

    def __init__(self, store: MetricStore, step: float = 1.0, keepalive: float = 15.0) -> None:
        self.store, self.step, self.keepalive = store, step, keepalive
        self.next_t: float | None = None
        # (name, labelvalues) -> [(ts, value)]
        self.series: dict[tuple[str, tuple[str, ...]], list[tuple[float, Any]]] = {}
        self.last: dict[tuple[str, tuple[str, ...]], tuple[float, Any]] = {}
        self.meta: dict[str, tuple[str, str, tuple[str, ...]]] = {}

    def advance(self, t: float, wall: float) -> None:
        """Called before applying an event at run time t (wall = unix time of t)."""
        if self.next_t is None:
            self.next_t = t
        while t >= self.next_t:
            self.sample(wall - (t - self.next_t))
            self.next_t += self.step

    def sample(self, ts: float) -> None:
        for name, typ, help_, labels, items in self.store.snapshot():
            self.meta[name] = (typ, help_, labels)
            for k, v in items:
                key = (name, k)
                val = (tuple(v.counts), v.sum, v.count, v.bounds) if isinstance(v, Hist) else v
                last = self.last.get(key)
                if last is not None and last[1] == val and ts - last[0] < self.keepalive:
                    continue
                self.series.setdefault(key, []).append((ts, val))
                self.last[key] = (ts, val)

    def write(self, path: Path | str) -> int:
        const = self.store.const
        lines: list[str] = []
        by_name: dict[str, list[tuple[tuple[str, ...], list[tuple[float, Any]]]]] = {}
        for (name, k), pts in self.series.items():
            by_name.setdefault(name, []).append((k, pts))
        n = 0
        for name, series in by_name.items():
            typ, help_, labels = self.meta[name]
            lines.append(f"# TYPE {name} {typ}")
            lines.append(f"# HELP {name} {_esc(help_)}")
            for k, pts in series:
                for ts, val in pts:
                    t = f"{ts:.3f}"
                    if typ == HIST:
                        counts, total, count, bounds = val
                        acc = 0
                        for b, c in zip((*bounds, math.inf), counts):
                            acc += c
                            lines.append(f"{name}_bucket{_labels(labels, k, const, f'le={chr(34)}{fmt_float(b)}{chr(34)}')} {acc} {t}")
                        lines.append(f"{name}_count{_labels(labels, k, const)} {count} {t}")
                        lines.append(f"{name}_sum{_labels(labels, k, const)} {fmt_float(total)} {t}")
                    else:
                        suffix = "_total" if typ == COUNTER else ""
                        lines.append(f"{name}{suffix}{_labels(labels, k, const)} {fmt_float(float(val))} {t}")
                    n += 1
        lines.append("# EOF")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(lines) + "\n")
        return n


@register("exporter", "openmetrics_file")
class OpenMetricsFileExporter(Exporter):
    """Writes the run's metric history to an OpenMetrics file (used by replay)."""

    def __init__(self, path: str, step: float = 1.0, **params: Any) -> None:
        super().__init__(path=path, step=step, **params)
        self.path, self.step = path, step

    def start(self, ctx: ExportContext) -> None:
        super().start(ctx)
        from agentserve.observability.slo import bucket_overrides
        self.store = MetricStore(const_labels(ctx), bucket_overrides(ctx.slo))
        self.model = MetricsModel(self.store, ctx)
        self.rec = OpenMetricsRecorder(self.store, self.step)

    def on_event(self, t: float, kind: str, f: dict[str, Any]) -> None:
        self.rec.advance(t, self.ctx.wall(t))
        self.model.feed(t, kind, f)

    def stop(self, t: float) -> None:
        self.rec.sample(self.ctx.wall(t))
        self.n_samples = self.rec.write(self.path)


def const_labels(ctx: ExportContext) -> dict[str, str]:
    return {"run": ctx.run_id, "experiment": ctx.experiment, "policy": ctx.policy}
