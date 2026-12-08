"""SLO definitions (configs/observability/slo.yaml): bucket boundaries, PromQL for
rules and dashboards, and offline attainment evaluated on a MetricStore -- so the
numbers in summary.json follow the same semantics as Prometheus."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from agentserve.core.config import CONFIG_ROOT
from agentserve.observability.base import ExportContext
from agentserve.observability.metrics import MetricsModel, MetricStore, fmt_float

DEFAULT_SLO = CONFIG_ROOT / "observability" / "slo.yaml"


def load_slo(cfg: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return cfg
    return yaml.safe_load(Path(cfg or DEFAULT_SLO).read_text()) or {}


def objectives(slo: dict[str, Any] | None) -> list[dict[str, Any]]:
    return list((slo or {}).get("objectives") or [])


def is_latency(o: dict[str, Any]) -> bool:
    return "histogram" in o


def bucket_overrides(slo: dict[str, Any] | None) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for o in objectives(slo):
        if is_latency(o):
            out.setdefault(o["histogram"], []).append(float(o["threshold"]))
    return out


# -- offline evaluation ---------------------------------------------------------------

def evaluate(store: MetricStore, slo: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    """{name: {attainment, target, met, total}} from a store's cumulative values."""
    res = {}
    for o in objectives(slo):
        if is_latency(o):
            good, total = store.hist_le(o["histogram"], float(o["threshold"]), **(o.get("match") or {}))
        else:
            total = store.get(o["total"]["metric"], **(o["total"].get("match") or {}))
            if "good" in o:
                good = store.get(o["good"]["metric"], **(o["good"].get("match") or {}))
            else:
                good = total - store.get(o["bad"]["metric"], **(o["bad"].get("match") or {}))
        att = good / total if total else float("nan")
        res[o["name"]] = {"attainment": att, "target": float(o["target"]),
                          "met": float(att >= float(o["target"])) if total else float("nan"), "total": float(total)}
    return res


def store_from_events(events_path: Path | str, slo: dict[str, Any] | None) -> MetricStore:
    store = MetricStore({}, bucket_overrides(slo))
    model = MetricsModel(store, ExportContext(run_id="offline", experiment="", wall_t0=0.0, policy=""))
    with open(events_path) as fh:
        for line in fh:
            if line.strip():
                ev = json.loads(line)
                model.feed(ev.pop("t"), ev.pop("kind"), ev)
    return store


def slo_summary(run_dir: Path | str, slo: dict[str, Any] | None = None) -> dict[str, float]:
    """slo_<name>_attainment / slo_<name>_met for summary.json."""
    run_dir = Path(run_dir)
    if slo is None:
        cfg_path = run_dir / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        slo = load_slo((cfg or {}).get("slo"))
    if not (run_dir / "events.jsonl").exists() or not objectives(slo):
        return {}
    out = {}
    for name, r in evaluate(store_from_events(run_dir / "events.jsonl", slo), slo).items():
        out[f"slo_{name}_attainment"] = r["attainment"]
        out[f"slo_{name}_met"] = r["met"]
    return out


# -- PromQL ---------------------------------------------------------------------------

def selector(metric: str, match: dict[str, Any] | None = None, extra: str = "") -> str:
    parts = []
    for k, v in (match or {}).items():
        if isinstance(v, (list, tuple)):
            parts.append(f'{k}=~"{"|".join(str(x) for x in v)}"')
        else:
            parts.append(f'{k}="{v}"')
    if extra:
        parts.append(extra)
    return metric + ("{" + ",".join(parts) + "}" if parts else "")


def _terms(o: dict[str, Any], extra: str) -> tuple[str, str, bool]:
    """(good-or-bad series, total series, is_bad)"""
    m = o.get("match") or {}
    if is_latency(o):
        le = f'le="{fmt_float(float(o["threshold"]))}"'
        return (selector(o["histogram"] + "_bucket", m, ",".join(x for x in (le, extra) if x)),
                selector(o["histogram"] + "_count", m, extra), False)
    tot = selector(o["total"]["metric"], o["total"].get("match"), extra)
    if "good" in o:
        return selector(o["good"]["metric"], o["good"].get("match"), extra), tot, False
    return selector(o["bad"]["metric"], o["bad"].get("match"), extra), tot, True


def sli_expr(o: dict[str, Any], fn: str, window: str, by: str = "run", extra: str = "") -> str:
    """SLI (good fraction) with `fn` in {rate, increase, last_over_time} over `window`."""
    num, den, bad = _terms(o, extra)
    ratio = f"sum by ({by}) ({fn}({num}[{window}])) / sum by ({by}) ({fn}({den}[{window}]))"
    return f"1 - ({ratio})" if bad else f"({ratio})"
