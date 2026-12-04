"""Analyze paired KV backfill runs and apply the experiment's predeclared checks."""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any

from analysis.check_kvm import check
from analysis.obs_levels import bootstrap_ci
from analysis.p3_main import realized_load
from analysis.run_metrics import _load, _pct, _window, managed_kv, run_metrics
from scripts.kv_backfill_experiment import BATCH_SEEDS, CAPACITY, DEFAULT_OUT, POLICIES, TEST_SEEDS, load_json, write_json


def dispatch_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Use the client dispatch timestamp, after the KV gate, recorded on req_end."""
    dispatches = {(e["task_id"], e["step"]): e["t_start"] for e in events
                  if e["type"] == "req_end" and e.get("t_start") is not None}
    arrival_wait, resume_wait = [], []
    missing_first = missing_resume = 0
    for event in events:
        kind = event["type"]
        if kind not in ("task_arrive", "tool_end"):
            continue
        step = 1 if kind == "task_arrive" else event["step"] + 1
        dispatched = dispatches.get((event["task_id"], step))
        if kind == "task_arrive":
            if dispatched is None:
                missing_first += 1
            else:
                arrival_wait.append(max(0.0, dispatched - event["t"]))
        elif dispatched is None:
            missing_resume += 1
        else:
            resume_wait.append(max(0.0, dispatched - event["t"]))
    return {"arrival_first_p95_s": _pct(arrival_wait, 0.95), "resume_p95_s": _pct(resume_wait, 0.95),
            "first_dispatches": len(arrival_wait), "resume_dispatches": len(resume_wait),
            "missing_first": missing_first, "missing_resume": missing_resume}


def backfill_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    actions: Counter[str] = Counter()
    borrowers = set()
    max_borrowers = 0
    bad_grants = 0
    for event in events:
        if event["type"] != "kv_backfill":
            continue
        action, task = event["action"], event["task_id"]
        actions[action] += 1
        if action == "grant":
            borrowers.add(task)
            max_borrowers = max(max_borrowers, len(borrowers))
            expected = event["resident_before"] + event["first_private"]
            if event["resident"] != expected or expected + event["resume"] > event["limit"]:
                bad_grants += 1
        elif action == "settle":
            borrowers.remove(task)
    return {"backfill": dict(actions), "max_borrowers": max_borrowers,
            "unsettled_borrowers": len(borrowers), "bad_grants": bad_grants}


def read_run(run: Path) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    summary, meta, tasks, events = _load(run)
    km = summary["kvm"]
    safety = check(run)
    replay = managed_kv(events, *_window(events), actual=False)
    row = {
        "tasks": len(tasks), "failed": summary["failed"], "refused": km["refused"], "statuses": summary["statuses"],
        "p95_s": summary["latency_p95_s"], "p99_s": summary["latency_p99_s"],
        "goodput": summary["steady_goodput_per_min"], "throughput": summary["steady_throughput_per_min"],
        "tpot_p95_ms": summary["tpot_p95_ms"], "f1": summary["f1"], "em": summary["em"],
        "actual_load": realized_load(tasks, CAPACITY),
        "gate_wait_s": km["gate_wait_s"], "drops": sum(v for k, v in km["give_ups"].items() if k.endswith(":drop")),
        "peak_books": km["peak_resident_tokens"], "limit": int((1 - km["policy"]["margin"]) * km["pool_tokens"]),
        "server_overflows": safety["server_overflows"], "server_purges": safety["server_purges"],
        "books_mismatch": replay["books_mismatch"],
        **dispatch_metrics(events),
        **backfill_metrics(events),
    }
    metrics = run_metrics(run)
    for key in ("recompute_per_task", "kv_mean", "kv_peak", "kv_per_agent", "agents_mean", "gpu_util_mean"):
        row[key] = metrics[key]
    f1 = {task["qid"]: task["f1"] for task in tasks}
    if len(f1) != len(tasks) or row["tasks"] != summary["n_tasks"]:
        raise ValueError(f"Inconsistent question counts at {run}")
    return row, f1, meta


def log_ratios(pairs: list[tuple[dict[str, Any], dict[str, Any]]], metric: str) -> list[float]:
    return [math.log(treatment[metric] / control[metric]) for control, treatment in pairs]


def exact_less(diffs: list[float]) -> float:
    """One-sided paired randomization test, enumerating all treatment label swaps."""
    observed = sum(diffs)
    count = sum(sum(sign * d for sign, d in zip(signs, diffs)) <= observed + 1e-12
                for signs in product((-1, 1), repeat=len(diffs)))
    return count / (2 ** len(diffs))


def geometric_ratio(pairs: list[tuple[dict[str, Any], dict[str, Any]]], metric: str) -> float | None:
    values = [(control[metric], treatment[metric]) for control, treatment in pairs]
    if any(a is None or a <= 0 or b is None for a, b in values):
        return None
    return 0.0 if any(b == 0 for _, b in values) else math.exp(mean(log_ratios(pairs, metric)))


def difference_f1(pairs: list[tuple[dict[str, float], dict[str, float]]]) -> dict[str, Any]:
    diffs: dict[str, list[float]] = defaultdict(list)
    for control, treatment in pairs:
        if control.keys() != treatment.keys():
            raise ValueError("Paired runs have different test questions")
        for qid, f1 in control.items():
            diffs[qid].append(treatment[qid] - f1)
    means = [mean(diffs[qid]) for qid in sorted(diffs)]
    return {"questions": len(means), "delta": mean(means), "ci95": bootstrap_ci(means)}


def analyze(root: Path) -> dict[str, Any]:
    spec = load_json(root / "formal.json")
    expected = {(stage, seed, arm) for stage, seeds, arms in
                (("l80", TEST_SEEDS, "ac"), ("l110", TEST_SEEDS, "abc"), ("batch", BATCH_SEEDS, "ac"))
                for seed in seeds for arm in arms}
    keys = [(r["stage"], r["seed"], r["arm"]) for r in spec["runs"]]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Formal manifest does not contain the complete paired matrix")
    rows, scores, workload_shas = {}, {}, {}
    for key, entry in zip(keys, spec["runs"]):
        path = Path(entry["run"])
        missing = [f for f in ("summary.json", "tasks.jsonl", "events.jsonl", "meta.json", "server.log",
                               "implementation.sha256") if not (path / f).is_file()]
        if missing:
            raise ValueError(f"Incomplete run at {path}: {', '.join(missing)}")
        row, f1, meta = read_run(path)
        if (meta["policy"]["overcommit"] != spec["rho"] or meta["policy"]["name"] != POLICIES[key[2]]
                or meta["mock"] or row["tasks"] != 500 or
                (path / "implementation.sha256").read_text(encoding="utf-8").strip() != spec["implementation"]):
            raise ValueError(f"Run at {path} does not match the formal matrix")
        sha = workload_shas.setdefault(key[:2], meta["workload_sha"])
        if sha != meta["workload_sha"]:
            raise ValueError(f"Paired runs used different workloads at {path}")
        rows[key] = row
        scores[key] = f1

    def pairs(stage: str, seeds: range, control: str = "a"):
        return [(rows[stage, seed, control], rows[stage, seed, "c"]) for seed in seeds]

    low = pairs("l80", TEST_SEEDS)
    high = pairs("l110", TEST_SEEDS)
    saturated = pairs("batch", BATCH_SEEDS)
    ablation = pairs("l110", TEST_SEEDS, "b")
    p95 = log_ratios(low, "p95_s")
    primary = {"ratio": math.exp(mean(p95)), "p_one_sided": exact_less(p95),
               "ratios_by_seed": dict(zip(TEST_SEEDS, map(math.exp, p95)))}
    pressure = {metric: geometric_ratio(high, metric)
                for metric in ("goodput", "p95_s", "tpot_p95_ms")}
    quality = {stage: difference_f1([(scores[stage, seed, "a"], scores[stage, seed, "c"])
                                     for seed in TEST_SEEDS]) for stage in ("l80", "l110")}

    def safe(row: dict[str, Any]) -> bool:
        return (row["peak_books"] <= row["limit"] and row["max_borrowers"] <= 1
                and not any(row[k] for k in ("server_overflows", "server_purges", "books_mismatch",
                                             "bad_grants", "unsettled_borrowers")))

    decisions = {
        "primary": primary["ratio"] <= 0.90 and primary["p_one_sided"] < 0.05,
        "pressure": all(value is not None for value in pressure.values())
        and pressure["goodput"] >= 0.97 and pressure["p95_s"] <= 1.05 and pressure["tpot_p95_ms"] <= 1.05,
        "safe": all(safe(row) for row in rows.values()),
        "failed_refused": all(sum(c[k] for _, c in group) <= sum(a[k] for a, _ in group)
                              for group in (low, high) for k in ("failed", "refused")),
        "quality": all(q["ci95"][0] > -0.03 for q in quality.values()),
    }
    mechanism = [{"seed": seed, "resume_delta_s": (c["resume_p95_s"] - b["resume_p95_s"]
                                                   if None not in (b["resume_p95_s"], c["resume_p95_s"]) else None),
                  "recompute_delta": c["recompute_per_task"] - b["recompute_per_task"],
                  "grant_delta": c["backfill"].get("grant", 0) - b["backfill"].get("grant", 0)}
                 for seed, (b, c) in zip(TEST_SEEDS, ablation)]
    capacity = {metric: {"a": mean(a[metric] for a, _ in saturated), "c": mean(c[metric] for _, c in saturated)}
                for metric in ("throughput", "goodput")}
    return {"rho": spec["rho"], "primary": primary, "pressure_ratios": pressure, "quality": quality,
            "mechanism_c_minus_b": mechanism, "capacity": capacity, "decisions": decisions,
            "passed": all(decisions.values()),
            "runs": [{**entry, **rows[key]} for key, entry in zip(keys, spec["runs"])]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, nargs="?", default=DEFAULT_OUT)
    args = ap.parse_args()
    result = analyze(args.results)
    output = args.results / "report.json"
    write_json(output, result)
    p = result["primary"]
    print(f"Shared rho {result['rho']}; 80% p95 C/A {p['ratio']:.3f}, paired p={p['p_one_sided']:.4f}")
    print("Acceptance checks:", result["decisions"])
    print(f"Full report: {output}")


if __name__ == "__main__":
    main()
