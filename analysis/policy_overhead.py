"""What the memory-aware policy itself costs, from the main experiment's logs (results/p3_main16k).

Per configuration (base = KV manager + shared prefix fork; kv = + selective KV), all loads and rounds pooled:
  - trims (selective KV): count per task, client wall time (tokenize call + plan + server trim; the agent awaits it
    before the tool call starts, so it adds to that task's latency) and server time (the deletion itself, on the
    server's main loop, so it pauses every slot for that long);
  - slot ops of the KV manager: fork (shared system prompt into a new task's slot) and erase (KV given up),
    count per task and wall time;
  - prefill tokens per task (tokens the server had to process, cache misses included), so the re-prefill that
    give-ups force shows up here;
  - share of GPU busy time: server-side ms of policy actions / server ms of all requests (prefill + decode).
CPU time of the KV manager's decisions and of BM25 sentence scoring is measured separately
(bench/policy_overhead_cpu.py), as the logs do not record it.

    uv run python -m analysis.policy_overhead results/p3_main16k [--json out.json]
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


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))] if xs else float("nan")


def _summ(xs: list[float]) -> dict[str, float]:
    return {"n": len(xs), "mean": st.mean(xs) if xs else 0.0, "p50": _pct(xs, .5), "p95": _pct(xs, .95)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    acc: dict[str, dict[str, Any]] = defaultdict(lambda: defaultdict(list))
    for d in sorted(args.root.iterdir()):
        m = NAME.match(d.name)
        ev = d / "rep0" / "events.jsonl"
        if not m or not ev.exists() or m[3] == "fixedk3":
            continue
        a = acc[m[3]]
        n_tasks = 0
        lat_s = 0.0
        with open(ev, encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                t = e["type"]
                if t == "trim" and e.get("ok"):
                    a["trim_wall_ms"].append(e["wall_ms"])
                    a["trim_server_ms"].append(e["server_ms"])
                elif t == "slot_op" and e.get("ok"):
                    a[f"{e['op']}_wall_ms"].append(e["wall_ms"])
                elif t == "req_end" and e.get("ok"):
                    a["req_server_ms"].append(e["prompt_ms"] + e["predicted_ms"])
                    a["prefill_tok"].append(e["prompt_n"])
                elif t == "task_done":
                    n_tasks += 1
        tasks = [json.loads(x) for x in (d / "rep0" / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if x]
        a["tasks"].append(len(tasks))
        a["task_latency_s"].extend(t["latency_s"] for t in tasks)
    report = {}
    for cfg, a in sorted(acc.items()):
        n = sum(a["tasks"])
        gpu_ms = sum(a["req_server_ms"])
        policy_server_ms = sum(a["trim_server_ms"])   # fork / erase report no server time (0 in the patch)
        r = {
            "tasks": n,
            "trims_per_task": len(a["trim_wall_ms"]) / n,
            "trim_wall_ms": _summ(a["trim_wall_ms"]), "trim_server_ms": _summ(a["trim_server_ms"]),
            "fork_per_task": len(a["fork_wall_ms"]) / n, "fork_wall_ms": _summ(a["fork_wall_ms"]),
            "erase_per_task": len(a["erase_wall_ms"]) / n, "erase_wall_ms": _summ(a["erase_wall_ms"]),
            "prefill_tok_per_task": sum(a["prefill_tok"]) / n,
            "policy_ms_per_task": (sum(a["trim_wall_ms"]) + sum(a["fork_wall_ms"]) + sum(a["erase_wall_ms"])) / n,
            "task_latency_mean_s": st.mean(a["task_latency_s"]),
            "gpu_share_trim_server": policy_server_ms / gpu_ms,
        }
        r["policy_share_of_latency"] = r["policy_ms_per_task"] / 1000 / r["task_latency_mean_s"]
        report[cfg] = r
        print(f"== {cfg}: {n} tasks (all loads and rounds)")
        print(f"  trims per task {r['trims_per_task']:.2f}; wall ms p50 {r['trim_wall_ms']['p50']:.1f} "
              f"p95 {r['trim_wall_ms']['p95']:.1f}; server ms p50 {r['trim_server_ms']['p50']:.2f} "
              f"p95 {r['trim_server_ms']['p95']:.2f}")
        print(f"  forks per task {r['fork_per_task']:.2f} (wall ms p50 {r['fork_wall_ms']['p50']:.1f} "
              f"p95 {r['fork_wall_ms']['p95']:.1f}); erases per task {r['erase_per_task']:.2f} "
              f"(wall ms p50 {r['erase_wall_ms']['p50']:.1f} p95 {r['erase_wall_ms']['p95']:.1f})")
        print(f"  policy actions per task {r['policy_ms_per_task']:.0f} ms vs mean task latency "
              f"{r['task_latency_mean_s']:.1f} s = {r['policy_share_of_latency']:.2%}")
        print(f"  deletion time on the server = {r['gpu_share_trim_server']:.3%} of request server time; "
              f"prefill tokens per task {r['prefill_tok_per_task']:,.0f}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
