"""Selective KV with vs without the pressure step cap (configs/sweeps/p3_stepcap16k.yaml), same code and setting.

Rule fixed in advance: the goodput gain is clear when it exceeds 2 x the larger sd of the two points' runs;
quality holds when the paired per-question dF1 (runs pooled per point) is within +-0.03.

    uv run python -m analysis.stepcap_compare [--base results/p3_cap16k/kv_r1.75] [--cap results/p3_stepcap16k/kv_r1.75_cap4]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Any

from analysis.value_alloc import _segments


def _run(run: Path) -> dict[str, Any]:
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    tasks = [json.loads(x) for x in (run / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if x]
    events = [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines() if x]
    segs = _segments(events)
    kvt = [sum(tok * (t1 - t0) for t0, t1, tok in segs.get(t["task_id"], [])) for t in tasks]
    svc = sorted(t["service_s"] for t in tasks)
    return {
        "goodput": s["steady_goodput_per_min"], "throughput": s["steady_throughput_per_min"],
        "latency_p95": s["latency_p95_s"], "svc_p50": st.median(svc), "svc_p95": svc[int(0.95 * (len(svc) - 1))],
        "ttft_p95": s["ttft_p95_s"], "tpot_p50": s["tpot_p50_ms"], "tpot_p95": s["tpot_p95_ms"],
        "em": s["em"], "f1": s["f1"], "steps": s["steps_mean"], "completed": s["completed"], "failed": s["failed"],
        "forced": sum(t["status"] == "forced" for t in tasks) / len(tasks),
        "capped": sum(e["type"] == "step_cap" for e in events),
        "drops": sum(e["type"] == "kv_state" and e["to"] == "dropped" for e in events),
        "kvt_per_task": st.mean(kvt), "prefill_total": s["prefill_tokens_total"],
        "f1_by_q": {t["qid"]: t["f1"] for t in tasks}, "em_by_q": {t["qid"]: t["em"] for t in tasks},
    }


def _point(dirs: list[Path]) -> dict[str, Any]:
    runs = [_run(r) for d in dirs for r in sorted(d.glob("rep*")) if (r / "summary.json").exists()]
    out = {k: st.mean(r[k] for r in runs) for k in runs[0] if not k.endswith("_by_q")}
    out["n_runs"] = len(runs)
    out["goodput_runs"] = [r["goodput"] for r in runs]
    out["goodput_sd"] = st.stdev(out["goodput_runs"]) if len(runs) > 1 else 0.0
    for key in ("f1_by_q", "em_by_q"):
        acc = defaultdict(list)
        for r in runs:
            for q, v in r[key].items():
                acc[q].append(v)
        out[key] = {q: st.mean(v) for q, v in acc.items()}
    return out


def _ci(diffs: list[float], reps: int = 5000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", default=["results/p3_cap16k/kv_r1.75"], help="runs pooled from these dirs")
    ap.add_argument("--cap", nargs="+", default=["results/p3_stepcap16k/kv_r1.75_cap4"])
    args = ap.parse_args()
    a, b = _point([Path(d) for d in args.base]), _point([Path(d) for d in args.cap])
    rows = [("goodput (correct/min)", "goodput", ".2f"), ("throughput (tasks/min)", "throughput", ".1f"),
            ("task latency p95 (s)", "latency_p95", ".1f"), ("service p50 / p95 (s)", None, None),
            ("TTFT p95 (s)", "ttft_p95", ".2f"), ("TPOT p50 / p95 (ms)", None, None),
            ("EM / F1", None, None), ("LLM steps per task", "steps", ".2f"), ("forced answers", "forced", ".1%"),
            ("step-cap cuts per run", "capped", ".1f"), ("KV drops per run", "drops", ".1f"),
            ("private KV x time per task (token*s)", "kvt_per_task", ",.0f"), ("prefill tokens per run", "prefill_total", ",.0f")]
    print(f"{'':38} {'selective KV':>18} {'+ step cap 4':>18}")
    print(f"{'runs':38} {a['n_runs']:>18} {b['n_runs']:>18}")
    for label, key, fmt in rows:
        if key:
            print(f"{label:38} {format(a[key], fmt):>18} {format(b[key], fmt):>18}")
        elif label.startswith("service"):
            print(f"{label:38} {a['svc_p50']:>8.1f} / {a['svc_p95']:<7.1f} {b['svc_p50']:>8.1f} / {b['svc_p95']:<7.1f}")
        elif label.startswith("TPOT"):
            print(f"{label:38} {a['tpot_p50']:>8.1f} / {a['tpot_p95']:<7.1f} {b['tpot_p50']:>8.1f} / {b['tpot_p95']:<7.1f}")
        else:
            print(f"{label:38} {a['em']:>8.3f} / {a['f1']:<7.3f} {b['em']:>8.3f} / {b['f1']:<7.3f}")
    print(f"goodput per run: {a['goodput_runs']} (sd {a['goodput_sd']:.2f}) vs {b['goodput_runs']} (sd {b['goodput_sd']:.2f})")
    gap, bar = b["goodput"] - a["goodput"], 2 * max(a["goodput_sd"], b["goodput_sd"])
    qs = sorted(set(a["f1_by_q"]) & set(b["f1_by_q"]))
    d_f1 = [b["f1_by_q"][q] - a["f1_by_q"][q] for q in qs]
    d_em = [b["em_by_q"][q] - a["em_by_q"][q] for q in qs]
    lo, hi = _ci(d_f1)
    elo, ehi = _ci(d_em)
    print(f"goodput gap {gap:+.2f} ({gap / a['goodput']:+.1%}), bar 2 x larger sd = {bar:.2f}: "
          f"{'CLEAR' if gap > bar else 'not clear'}")
    print(f"paired dF1 {st.mean(d_f1):+.3f} [{lo:+.3f}, {hi:+.3f}], dEM {st.mean(d_em):+.3f} [{elo:+.3f}, {ehi:+.3f}] "
          f"over {len(qs)} questions: quality {'holds' if abs(st.mean(d_f1)) <= 0.03 else 'BREAKS the +-0.03 guardrail'}")


if __name__ == "__main__":
    main()
