"""Load finished runs into the observability stack.

    uv run python experiments/replay.py results/phase2_memory            # every point of an experiment
    uv run python experiments/replay.py results/phase2_memory/<point> --no-metrics

Traces go to Jaeger over OTLP with their original timestamps. Metrics are
rendered as timestamped OpenMetrics into deploy/observability/import/ and
backfilled with promtool inside the Prometheus container (backfill.sh). The
same TraceBuilder / MetricsModel as live export is used, so a replayed run looks
exactly like one observed live (minus slot occupancy for runs recorded before
the occupancy monitor existed).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentserve.observability.base import ExportContext, policy_label  # noqa: E402
from agentserve.observability.openmetrics import OpenMetricsFileExporter  # noqa: E402
from agentserve.observability.slo import load_slo  # noqa: E402

DEPLOY = ROOT / "deploy" / "observability"


def run_dirs(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if (p / "events.jsonl").exists():
            out.append(p)
        else:
            out += sorted(d for d in p.iterdir() if (d / "events.jsonl").exists())
    return out


def context(run: Path) -> ExportContext:
    cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    exp = str(cfg.get("name") or run.parent.name)
    wall_t0 = meta.get("wall_t0")
    if wall_t0 is None:  # recorded before run_start existed; t=0 was shortly after wall_start
        wall_t0 = float(meta.get("wall_start", run.stat().st_mtime))
    return ExportContext(run_id=f"{exp}/{run.name}", experiment=exp, wall_t0=float(wall_t0),
                         policy=policy_label(cfg.get("scheduler") or {}), caps=meta.get("capabilities") or {},
                         scheduler=cfg.get("scheduler") or {}, slo=load_slo(cfg.get("slo")))


def replay(run: Path, exporters: list, ctx: ExportContext) -> float:
    for e in exporters:
        e.start(ctx)
    t = 0.0
    with open(run / "events.jsonl") as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            t, kind = float(ev.pop("t")), ev.pop("kind")
            for e in exporters:
                e.on_event(t, kind, ev)
    for e in exporters:
        e.stop(t)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run dirs or experiment dirs under results/")
    ap.add_argument("--no-traces", action="store_true")
    ap.add_argument("--no-metrics", action="store_true")
    ap.add_argument("--no-backfill", action="store_true", help="only write the OpenMetrics files")
    ap.add_argument("--otlp", default="http://localhost:4318")
    ap.add_argument("--grafana", default="http://localhost:3000")
    args = ap.parse_args()

    runs = run_dirs(args.paths)
    if not runs:
        sys.exit("no runs (directories with events.jsonl) found")
    om_files, t_min, t_max = [], None, None
    for run in runs:
        ctx = context(run)
        exporters = []
        if not args.no_traces:
            from agentserve.observability.otel import OtelTraceExporter
            exporters.append(OtelTraceExporter(endpoint=args.otlp))
        om = DEPLOY / "import" / (ctx.run_id.replace("/", "__") + ".om")
        if not args.no_metrics:
            exporters.append(OpenMetricsFileExporter(path=str(om)))
        end = replay(run, exporters, ctx)
        t_min = min(t_min or ctx.wall_t0, ctx.wall_t0)
        t_max = max(t_max or 0.0, ctx.wall(end))
        print(f"  {ctx.run_id}: {end:.0f}s of events, policy {ctx.policy}", flush=True)
        if not args.no_metrics:
            om_files.append(om)

    if om_files and not args.no_backfill:
        subprocess.run([str(DEPLOY / "backfill.sh"), *[f.name for f in om_files]], check=True)
    exp = context(runs[0]).experiment
    frm, to = int((t_min - 60) * 1000), int((t_max + 60) * 1000)
    print(f"\nGrafana: {args.grafana}/d/agentserve-kv?from={frm}&to={to}&var-experiment={quote(exp)}&var-run=All")
    print(f"Jaeger:  http://localhost:16686/search?service=agentserve&start={frm * 1000}&end={to * 1000}&limit=200")


if __name__ == "__main__":
    main()
