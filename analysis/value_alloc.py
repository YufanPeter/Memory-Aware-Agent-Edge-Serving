"""Offline check for value-based KV allocation (idea C): under memory pressure, make agents that are
still searching after k steps answer now, so their KV goes to other tasks.

For each step cap k, from finished runs (no GPU, agent unchanged):
  affected     tasks with no answer after k steps (they would be forced to answer at step k+1)
  P(correct)   how often those tasks end correct when left alone
  lost         worst case: every affected task that was correct becomes wrong (we cannot know offline
               what the model would answer when forced earlier)
  KV saved     private KV x time each affected task holds from its step k+1 request to the end, minus
               a forced answer (its KV at the cut x the run's median forced-finish latency). KV per task
               comes from the manager's kv_state events (tokens minus the shared prefix), as booked.
  goodput      a crude bound, assuming private KV x time is the only bottleneck:
               (correct - lost) / correct x KVtime / (KVtime - saved)
A second rule cuts only affected tasks that look stuck at step k: one of their thoughts so far says the
evidence is missing, or they repeated a search.

    uv run python -m analysis.value_alloc results/p3_cap16k/kv_r1.75/rep0 results/p3_cap16k/kv_r1.75/rep1
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

STUCK = re.compile(r"does not|doesn't|did not|didn't|not (?:directly |explicitly )?(?:mention|provide|specify|"
                   r"state|list|include)|no (?:information|mention|specific)|could not find|couldn't find|"
                   r"not found|unable to|closest result|not available", re.I)


def _segments(events: list[dict[str, Any]]) -> dict[str, list[tuple[float, float, int]]]:
    """Per task: (t_start, t_end, private KV tokens) while the task owns its slot's KV."""
    last: dict[str, tuple[float, int]] = {}
    segs: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    for e in events:
        if e["type"] != "kv_state" or not e.get("task_id"):
            continue
        tid = e["task_id"]
        if tid in last:
            t0, tok = last.pop(tid)
            segs[tid].append((t0, e["t"], tok))
        if e["to"] not in ("stale", "free"):
            last[tid] = (e["t"], max(0, e["tokens"] - min(e["shared"], e["tokens"])))
    return segs


def _after(segs: list[tuple[float, float, int]], cut: float) -> tuple[float, int]:
    """KV x time after `cut`, and the KV held at `cut`."""
    kvt, at_cut = 0.0, 0
    for t0, t1, tok in segs:
        if t1 <= cut:
            continue
        if t0 <= cut:
            at_cut = tok
        kvt += tok * (t1 - max(t0, cut))
    return kvt, at_cut


def analyze(runs: list[Path], caps: tuple[int, ...] = (2, 3, 4, 5)) -> dict[str, Any]:
    rows = []   # one per task: what the policy needs
    for run in runs:
        tasks = [json.loads(line) for line in (run / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
        segs = _segments(events)
        req = {(e["task_id"], e["step"]): e["t"] for e in events if e["type"] == "req_start"}
        forced_lat = [s["llm"]["latency_s"] for t in tasks for s in t["trace"]["steps"]
                      if s["kind"] == "forced_finish" and s["llm"].get("latency_s")]
        t_forced = statistics.median(forced_lat) if forced_lat else 0.3
        for t in tasks:
            steps = t["trace"]["steps"]
            answer = next((s["step"] for s in steps if s["kind"] == "forced_finish"
                           or (s["kind"] == "react" and s.get("action") == "finish")), None)
            if answer is None:
                continue
            kvt_total = sum(tok * (t1 - t0) for t0, t1, tok in segs.get(t["task_id"], []))
            per_cap = {}
            for k in caps:
                if answer <= k or (t["task_id"], k + 1) not in req:
                    continue
                cut = req[(t["task_id"], k + 1)]
                kvt_after, at_cut = _after(segs.get(t["task_id"], []), cut)
                thoughts = [s["output"] for s in steps[:k] if s["kind"] == "react"]
                searches = [(s.get("action"), (s.get("arg") or "").strip().lower()) for s in steps[:k]
                            if s.get("action") in ("search", "lookup")]
                per_cap[k] = {"saved": max(0.0, kvt_after - at_cut * t_forced),
                              "stuck": any(STUCK.search(x) for x in thoughts) or len(set(searches)) < len(searches)}
            rows.append({"run": run.name, "task": t["task_id"], "em": t["em"], "kvt": kvt_total, "cap": per_cap})
    correct = sum(r["em"] for r in rows)
    kvt = sum(r["kvt"] for r in rows)
    out: dict[str, Any] = {"tasks": len(rows), "correct": correct, "accuracy": correct / len(rows), "caps": {}}
    for k in caps:
        res = {}
        for rule, pick in (("cut all", lambda c: True), ("cut stuck", lambda c: c["stuck"])):
            hit = [r for r in rows if k in r["cap"] and pick(r["cap"][k])]
            lost = sum(r["em"] for r in hit)
            saved = sum(r["cap"][k]["saved"] for r in hit)
            res[rule] = {"affected": len(hit) / len(rows), "p_correct": lost / len(hit) if hit else None,
                         "lost_share": lost / correct, "kv_saved_share": saved / kvt,
                         "goodput_bound": (correct - lost) / correct * kvt / (kvt - saved)}
        alive = [r for r in rows if k in r["cap"]]
        res["alive not stuck p_correct"] = (statistics.mean(r["em"] for r in alive if not r["cap"][k]["stuck"])
                                            if any(not r["cap"][k]["stuck"] for r in alive) else None)
        out["caps"][k] = res
    return out


def main() -> None:
    runs = [Path(a) for a in sys.argv[1:]]
    r = analyze(runs)
    print(f"{r['tasks']} tasks from {len(runs)} runs, accuracy (EM) {r['accuracy']:.3f}")
    print(f"{'k':>2} {'rule':10} {'affected':>8} {'P(correct)':>10} {'lost (worst)':>12} {'KV·t saved':>10} "
          f"{'goodput bound':>13}")
    for k, res in r["caps"].items():
        for rule in ("cut all", "cut stuck"):
            m = res[rule]
            pc = f"{m['p_correct']:.3f}" if m["p_correct"] is not None else "-"
            print(f"{k:>2} {rule:10} {m['affected']:8.1%} {pc:>10} {m['lost_share']:12.1%} {m['kv_saved_share']:10.1%} "
                  f"{m['goodput_bound']:13.3f}")
        if res["alive not stuck p_correct"] is not None:
            print(f"{'':>2} {'':10} (alive and not stuck: P(correct) {res['alive not stuck p_correct']:.3f})")
    out = Path("results/value_alloc.json")
    out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
