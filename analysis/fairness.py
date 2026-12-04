"""Are long tasks treated unfairly? Main experiment rows split by task profile (react_long vs react_short).

The KV manager admits by projected peak (react_long reserves ~3x more than react_short), selective KV trims mostly
react_long observations and the step cap (branch step-cap-under-pressure) cuts
mostly react_long tasks, so an overall gain could hide a loss for the
long class. Per load, configuration and profile (rounds pooled): task latency p50 / p95 (arrival to answer),
admission wait p50 / p95, service time p50 / p95, F1, forced answers, then per round the ratio b / a of each
profile's latency p95 (b better in every round for both classes = no class pays for the gain).

    uv run python -m analysis.fairness results/p3_main16k --a base --b kv
    uv run python -m analysis.fairness results/p3_stepcap_main16k --a kv --b kvcap   # step-cap runs
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Any

NAME = re.compile(r"r(\d+)_l(\d+)_(\w+)$")
PROFILES = ("react_long", "react_short")


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))]


def _load(root: Path) -> dict[tuple[int, str, int], list[dict[str, Any]]]:
    """(load, config, round) -> tasks of that run."""
    out = {}
    for d in sorted(root.iterdir()):
        m = NAME.match(d.name)
        f = d / "rep0" / "tasks.jsonl"
        if m and f.exists():
            out[(int(m[2]), m[3], int(m[1]))] = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x]
    return out


def _stats(tasks: list[dict[str, Any]]) -> dict[str, float]:
    lat, wait, svc = ([t[k] for t in tasks] for k in ("latency_s", "queue_wait_s", "service_s"))
    return {"n": len(tasks), "lat50": _pct(lat, .5), "lat95": _pct(lat, .95), "wait50": _pct(wait, .5),
            "wait95": _pct(wait, .95), "svc50": _pct(svc, .5), "svc95": _pct(svc, .95),
            "f1": st.mean(t["f1"] for t in tasks), "forced": st.mean(t["status"] == "forced" for t in tasks),
            "failed": sum(t["status"] not in ("ok", "forced") for t in tasks)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--a", default="base")
    ap.add_argument("--b", default="kv")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    runs = _load(args.root)
    loads = sorted({k[0] for k in runs}, reverse=True)
    configs = sorted({k[1] for k in runs})
    report: dict[str, Any] = {}
    print(f"{'load':>4} {'config':8} {'profile':12} {'n':>5} {'lat p50/p95 (s)':>16} {'admit wait p50/p95':>19} "
          f"{'service p50/p95':>16} {'F1':>6} {'forced':>7} {'fail':>4}")
    for load in loads:
        for cfg in configs:
            for prof in PROFILES:
                tasks = [t for (l, c, _), ts in runs.items() if l == load and c == cfg for t in ts if t["profile"] == prof]
                if not tasks:
                    continue
                s = _stats(tasks)
                report[f"{load}/{cfg}/{prof}"] = s
                print(f"{load:>3}% {cfg:8} {prof:12} {s['n']:>5} {s['lat50']:>7.1f} /{s['lat95']:>7.1f} "
                      f"{s['wait50']:>8.1f} /{s['wait95']:>8.1f} {s['svc50']:>7.1f} /{s['svc95']:>7.1f} "
                      f"{s['f1']:>6.3f} {s['forced']:>7.1%} {s['failed']:>4}")
        print()
    print(f"per round: latency p95 ratio {args.b} / {args.a} by profile (< 1 = {args.b} faster)")
    for load in loads:
        rounds = sorted({r for (l, c, r) in runs if l == load and c in (args.a, args.b)})
        line = []
        for prof in PROFILES:
            ratios = []
            for r in rounds:
                if (load, args.a, r) in runs and (load, args.b, r) in runs:
                    a = _pct([t["latency_s"] for t in runs[(load, args.a, r)] if t["profile"] == prof], .95)
                    b = _pct([t["latency_s"] for t in runs[(load, args.b, r)] if t["profile"] == prof], .95)
                    ratios.append(b / a)
            report[f"{load}/ratio_p95/{prof}"] = ratios
            line.append(f"{prof} " + " ".join(f"{x:.2f}" for x in ratios))
        print(f"  {load:>3}%  " + "   ".join(line))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
