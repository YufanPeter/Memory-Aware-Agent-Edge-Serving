"""Where the KV pool and the GPU's time went: a "fragmentation" account of one run.

`waste.py` charges each tool-call gap for the KV it held (InferCept). This module
instead splits the whole pool over the whole run, so the parts add up to 100 %:

  kv_budget x makespan (token·s) =
      active          KV of chunks that are executing (prompt + completion at chunk end)
    + reserve_slack   reserved for an executing chunk but not used (kv_proj - active)
    + idle_tool       resident KV whose owner is in a tool call
    + idle_queued     resident KV whose owner has a request waiting for dispatch
    + idle_other      resident KV nobody will use as is: finished tasks (stale), a copy
                      left on another slot, or an agent between two events
    + free_queued     free while at least one request waits          <- the holes
    + free_no_demand  free with nothing waiting

  makespan (s) = gpu_busy (>= 1 chunk executing) + gpu_idle_queued (nothing executing,
                 a request waits) + gpu_idle_tool (nothing waits, an agent is in a tool
                 call) + gpu_idle_empty

`free_queued_fit` is the part of free_queued during which some waiting request would
have fitted into the free space (its need minus its own resident KV). It is the room a
backfilling policy could have used, as an upper bound: fitting in memory does not mean
that running it would have been faster, since the GPU's compute is shared.

Everything is replayed from the event log, so it works on old runs. Resident KV is
tracked per slot: an ok chunk leaves its context on its slot until `slot_evict` or the
next chunk there. With server-managed slots there are no evict events; whatever does
not fit next to the active KV is assumed purged, and counted in `overcommit`.
Chunks log `kv_proj` since this module exists; in older runs only a request's first
chunk has one (from request_dispatch), so reserve_slack is a lower bound there.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from agentserve.metrics.waste import _num

KINDS = ("request_enqueue", "request_dispatch", "chunk_done", "request_done", "tool_start",
         "tool_end", "slot_evict", "task_done")
PARTS = ("active", "reserve_slack", "idle_tool", "idle_queued", "idle_other",
         "free_queued", "free_no_demand")
GPU = ("busy", "idle_queued", "idle_tool", "idle_empty")


def _slot(x: Any) -> int | None:
    return None if x is None or pd.isna(x) else int(x)


def timeline(ev: pd.DataFrame, budget: float, t0: float, t1: float) -> pd.DataFrame:
    """Piecewise-constant state of the pool between t0 and t1: one row per interval
    with the token count of each part (they sum to `budget`) and the GPU state."""
    recs = ev[ev.kind.isin(KINDS)].to_dict("records") if not ev.empty else []
    proj0 = {r["request_id"]: _num(r.get("kv_proj")) for r in recs if r["kind"] == "request_dispatch"}
    last: dict[str, int] = {}
    for r in recs:
        if r["kind"] == "chunk_done":
            last[r["request_id"]] = max(last.get(r["request_id"], 0), int(_num(r.get("chunk"))))

    marks: list[tuple[float, int, str, dict[str, Any]]] = []  # at equal t: ends before starts
    for r in recs:
        k = r["kind"]
        if k == "request_dispatch":
            continue
        if k != "chunk_done":
            marks.append((r["t"], 1 if k in ("request_enqueue", "tool_start") else 0, k, r))
            continue
        rid, n = r["request_id"], int(_num(r.get("chunk")))
        ok = r.get("status") == "ok"
        used = int(_num(r.get("prompt_tokens")) + _num(r.get("completion_tokens")))
        proj = _num(r.get("kv_proj")) or (proj0.get(rid, 0.0) if n == 0 else 0.0)
        if not ok:
            used = max(used, int(proj))  # it was filling its reservation when it failed
        c = {"rid": rid, "task": r["task_id"], "slot": _slot(r.get("slot")), "used": used,
             "proj": max(proj, used), "ok": ok, "last": n == last[rid]}
        marks.append((r["t"] - _num(r.get("exec_s")), 1, "start", c))
        marks.append((r["t"], 0, "end", c))
    marks.sort(key=lambda m: (m[0], m[1]))

    running: dict[str, dict[str, Any]] = {}
    waiting: dict[str, tuple[str, float]] = {}   # request -> (task, KV it needs to run)
    slot_kv: dict[int, tuple[str, int]] = {}     # idle slot -> (task, tokens)
    task_slot: dict[str, int | None] = {}        # slot of the task's latest chunk
    tools: set[str] = set()
    done: set[str] = set()
    rows: list[dict[str, Any]] = []

    def state(a: float, b: float) -> dict[str, Any]:
        used = sum(c["used"] for c in running.values())
        proj = sum(c["proj"] for c in running.values())
        wait_tasks = {t for t, _ in waiting.values()}
        idle = {"idle_tool": 0.0, "idle_queued": 0.0, "idle_other": 0.0}
        own: dict[str, int] = {}
        for slot, (task, tok) in slot_kv.items():
            if task in done or task_slot.get(task) != slot:
                idle["idle_other"] += tok
                continue
            own[task] = tok
            part = "idle_tool" if task in tools else "idle_queued" if task in wait_tasks else "idle_other"
            idle[part] += tok
        over = max(0.0, proj + sum(idle.values()) - budget)
        if proj > budget:                      # more reserved than exists: scale it to the pool
            used, proj = used * budget / proj, budget
        room = budget - proj
        if (held := sum(idle.values())) > room:  # the server purged what did not fit
            idle = {k: v * room / held for k, v in idle.items()}
        free = max(0.0, room - sum(idle.values()))
        fit = bool(waiting) and any(need - own.get(task, 0) <= free for task, need in waiting.values())
        gpu = "busy" if running else "idle_queued" if waiting else "idle_tool" if tools else "idle_empty"
        return {"t0": a, "t1": b, "dt": b - a, "active": used, "reserve_slack": proj - used, **idle,
                "free_queued": free if waiting else 0.0, "free_no_demand": 0.0 if waiting else free,
                "free_queued_fit": free if fit else 0.0, "overcommit": over, "gpu": gpu,
                "n_running": len(running), "n_waiting": len(waiting), "n_tool": len(tools)}

    prev = t0
    for t, _, op, p in marks:
        tc = min(max(t, t0), t1)
        if tc > prev:
            rows.append(state(prev, tc))
            prev = tc
        if op == "request_enqueue":
            waiting[p["request_id"]] = (p["task_id"], _num(p.get("prompt_est")))
        elif op == "start":
            waiting.pop(p["rid"], None)
            running[p["rid"]] = p
            task_slot[p["task"]] = p["slot"]
            if p["slot"] is not None:
                slot_kv.pop(p["slot"], None)
        elif op == "end":
            running.pop(p["rid"], None)
            if p["slot"] is not None:
                if p["ok"]:
                    slot_kv[p["slot"]] = (p["task"], p["used"])
                else:
                    slot_kv.pop(p["slot"], None)
            if p["ok"] and not p["last"]:
                waiting[p["rid"]] = (p["task"], p["proj"])
        elif op == "request_done":
            waiting.pop(p["request_id"], None)
        elif op == "slot_evict":
            if (s := _slot(p.get("slot"))) is not None:
                slot_kv.pop(s, None)
        elif op == "tool_start":
            tools.add(p["task_id"])
        elif op == "tool_end":
            tools.discard(p["task_id"])
        elif op == "task_done":
            done.add(p["task_id"])
            tools.discard(p["task_id"])
            for rid in [rid for rid, (task, _) in waiting.items() if task == p["task_id"]]:
                del waiting[rid]
    if t1 > prev:
        rows.append(state(prev, t1))
    return pd.DataFrame(rows)


def fragmentation_summary(ev: pd.DataFrame, kv_budget: float | None, t0: float, t1: float) -> dict[str, Any]:
    if not kv_budget or not t1 > t0 or ev.empty:
        return {}
    tl = timeline(ev, float(kv_budget), t0, t1)
    if tl.empty:
        return {}
    area = float(kv_budget) * (t1 - t0)
    out: dict[str, Any] = {f"frag_{p}_pct": 100 * float((tl[p] * tl.dt).sum()) / area
                           for p in (*PARTS, "free_queued_fit", "overcommit")}
    for g in GPU:
        out[f"gpu_{g}_pct"] = 100 * float(tl.dt[tl.gpu == g].sum()) / (t1 - t0)

    # GPU time spent computing KV that had existed before (evicted in a tool gap or a preemption).
    # Prefill s/token comes from requests that ran in one piece: a preempted request's
    # prefill_ms also covers its recomputation, which would inflate the rate.
    rd, ch = ev[ev.kind == "request_done"], ev[ev.kind == "chunk_done"]
    if not rd.empty and not ch.empty and "prefill_ms" in rd:
        new = (rd.prompt_tokens - rd.cached_tokens).astype(float)
        one = _num_col(rd, "recompute_tokens") == 0
        rate = (rd.prefill_ms.astype(float) / 1e3 / new)[(new > 16) & one].dropna()
        if rate.empty:
            rate = (rd.prefill_ms.astype(float) / 1e3 / new)[new > 16].dropna()
        if not rate.empty:
            redo = float((_num_col(rd, "reuse_miss_tokens") + _num_col(rd, "recompute_tokens")).sum() * rate.median())
            service = float(ch.exec_s.sum())
            out["gpu_recompute_s"] = redo
            out["gpu_recompute_pct_of_service"] = min(100.0, 100 * redo / service) if service > 0 else 0.0
    return out


def _num_col(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].fillna(0).astype(float) if col in df else pd.Series(0.0, index=df.index)
