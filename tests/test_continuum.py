"""Program-level FCFS, KV TTL retention (Continuum) and the InferCept memory-waste metric."""
from __future__ import annotations

import asyncio
import math

import pandas as pd
import pytest

from agentserve.metrics.waste import interceptions, waste_summary
from agentserve.runner import run_point
from agentserve.schedulers.ttl import _neg_corr

from tests.test_layers import toy_config
from tests.test_policies import make, req


# --- program-level FCFS -------------------------------------------------------------------

async def test_program_fcfs_running_agent_goes_first():
    _, ev, s = make({"type": "program_fcfs", "max_concurrency": 1})
    s.task_arrival.update({"OLD": 0.0, "NEW": 1.0})
    await s.start()
    s.K = 0  # hold dispatch until both are queued
    t_new = asyncio.create_task(s.generate(req("n", "NEW", 8)))  # enqueued first
    await asyncio.sleep(0)
    t_old = asyncio.create_task(s.generate(req("o", "OLD", 8)))
    await asyncio.sleep(0.01)
    s.K = 1
    s.notify()
    await asyncio.gather(t_new, t_old)
    await s.stop()
    assert [f["task_id"] for f in ev.kinds("chunk_done")] == ["OLD", "NEW"]


# --- TTL ----------------------------------------------------------------------------------

def _ttl_sched(**ret):
    _, ev, s = make({"type": "program_fcfs", "max_concurrency": 1, "retention": {"type": "ttl", **ret}},
                    max_concurrency=2)
    return ev, s


def test_ttl_maximises_expected_benefit():
    _, s = _ttl_sched(min_samples=20)
    pol = s.retention
    pol.durations["t"].extend([0.1] * 15 + [10.0] * 5)
    s.est.prefill_ms.value = 1.0                       # reload = tokens x 1 ms
    assert pol.ttl("t", 1000, s) == 0.1                # benefit 1 s: 0.75*1-0.1 beats 1*1-10
    assert pol.ttl("t", 100_000, s) == 10.0            # benefit 100 s: worth waiting for the tail
    assert pol.ttl("t", 10, s) == 0.0                  # 0.75*0.01 < 0.1: not worth pinning


def test_ttl_cold_start_exponential():
    _, s = _ttl_sched()
    s.est.prefill_ms.value = 1.0
    s.est.tool_s["t"].update(1.0)                      # mean tool time 1 s
    assert s.retention.ttl("t", 500, s) == 0.0         # benefit 0.5 s < mean
    assert s.retention.ttl("t", int(1000 * math.e), s) == pytest.approx(1.0, rel=1e-3)


def test_ttl_static_override():
    _, s = _ttl_sched(ttl_s=3.0)
    assert s.retention.ttl("anything", 1, s) == 3.0


def test_eta():
    assert _neg_corr([4, 4, 4]) == 1.0                 # fixed length: steps done predict steps left
    assert _neg_corr([2]) == 1.0                       # not enough data
    assert 0.0 <= _neg_corr([2, 3, 12, 20]) < 1.0


async def _two_idle_agents(s, ev, pin_a: bool, pin_b: bool):
    """A arrived after B; both hold KV in the two slots; then C needs a slot."""
    s.task_arrival.update({"B": 0.0, "A": 1.0, "C": 2.0})
    await s.start()
    await s.generate(req("a0", "A", 8))
    await s.generate(req("b0", "B", 8))
    for t, pin in (("A", pin_a), ("B", pin_b)):
        if pin:
            ev.emit("tool_start", task_id=t, tool="x", step=0)
    await s.generate(req("c0", "C", 8))
    await s.stop()
    return [f["owner"] for f in ev.kinds("slot_evict")]


async def test_ttl_protects_pinned_kv():
    ev, s = _ttl_sched(ttl_s=100.0)
    # without pins the latest program (A) would lose its KV; pinned A survives
    assert await _two_idle_agents(s, ev, pin_a=True, pin_b=False) == ["B"]
    assert not ev.kinds("kv_pin_break")
    assert ev.kinds("kv_pin")[0]["ttl"] == 100.0


async def test_ttl_breaks_latest_pin_when_all_pinned():
    ev, s = _ttl_sched(ttl_s=100.0)
    assert await _two_idle_agents(s, ev, pin_a=True, pin_b=True) == ["A"]
    assert [f["task_id"] for f in ev.kinds("kv_pin_break")] == ["A"]
    assert s.retention.stats()["breaks"] == 1


async def test_ttl_expired_pin_is_evictable():
    ev, s = _ttl_sched(ttl_s=0.001)
    s.task_arrival.update({"B": 2.0})  # B is the latest program: victim unless pinned
    s.task_arrival.update({"A": 0.0, "C": 3.0})
    await s.start()
    await s.generate(req("a0", "A", 8))
    await s.generate(req("b0", "B", 8))
    ev.emit("tool_start", task_id="A", tool="x", step=0)
    ev.emit("tool_start", task_id="B", tool="x", step=0)
    await asyncio.sleep(0.01)  # both pins expired
    await s.generate(req("c0", "C", 8))
    await s.stop()
    assert [f["owner"] for f in ev.kinds("slot_evict")] == ["B"]
    assert not ev.kinds("kv_pin_break")


# --- memory waste ---------------------------------------------------------------------------

def _events(rows):
    return pd.DataFrame(rows)


def test_waste_discard_interception():
    ev = _events([
        {"t": 1.0, "kind": "request_done", "task_id": "A", "request_id": "A:0", "status": "ok",
         "prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 0, "prefill_ms": 100.0},
        {"t": 1.1, "kind": "tool_start", "task_id": "A", "tool": "search"},
        {"t": 2.0, "kind": "slot_evict", "owner": "A", "mode": "erase", "ms": 1.0, "tokens": 120, "kv_active": 0},
        {"t": 3.1, "kind": "tool_end", "task_id": "A", "tool": "search"},
        {"t": 3.2, "kind": "request_dispatch", "task_id": "A", "kv_others": 50},
        {"t": 4.0, "kind": "request_done", "task_id": "A", "request_id": "A:1", "status": "ok",
         "prompt_tokens": 200, "completion_tokens": 10, "cached_tokens": 0, "prefill_ms": 200.0,
         "reuse_miss_tokens": 120},
    ])
    (row,) = interceptions(ev).to_dict("records")
    assert row["fate"] == "discard" and row["C"] == 120
    assert row["tool_s"] == pytest.approx(2.0)
    assert row["waste_preserve"] == pytest.approx(120 * 1.0)             # held 1 s until evicted
    assert row["waste_discard"] == pytest.approx(0.120 * (120 + 50))     # 120 tok at 1 ms/tok
    assert row["waste_swap"] == 0
    assert row["oracle"] == pytest.approx(min(2.0 * 120, 120 * 1e-3 * 170))
    s = waste_summary(ev, kv_budget=1000, makespan=10.0)
    assert s["interceptions_discard"] == 1
    assert s["mem_waste_tok_s"] == pytest.approx(120 + 20.4)
    assert s["mem_waste_pct"] == pytest.approx(100 * 140.4 / 10_000)


def test_waste_preserve_and_swap():
    base = {"status": "ok", "prompt_tokens": 100, "completion_tokens": 0, "cached_tokens": 100}
    ev = _events([
        {"t": 0.0, "kind": "request_done", "task_id": "P", "request_id": "P:0", **base},
        {"t": 0.0, "kind": "tool_start", "task_id": "P"}, {"t": 2.0, "kind": "tool_end", "task_id": "P"},
        {"t": 2.5, "kind": "request_dispatch", "task_id": "P", "kv_others": 0},
        {"t": 3.0, "kind": "request_done", "task_id": "P", "request_id": "P:1", "reuse_miss_tokens": 0, **base},
        {"t": 0.0, "kind": "request_done", "task_id": "S", "request_id": "S:0", **base},
        {"t": 0.0, "kind": "tool_start", "task_id": "S"},
        {"t": 0.5, "kind": "slot_evict", "owner": "S", "mode": "swap", "ms": 100.0, "tokens": 100, "kv_active": 300},
        {"t": 2.0, "kind": "tool_end", "task_id": "S"},
        {"t": 2.1, "kind": "slot_restore", "owner": "S", "ok": True, "ms": 100.0, "tokens": 100, "kv_active": 300},
        {"t": 2.2, "kind": "request_dispatch", "task_id": "S", "kv_others": 300},
        {"t": 3.0, "kind": "request_done", "task_id": "S", "request_id": "S:1", "reuse_miss_tokens": 0, **base},
    ]).sort_values("t", kind="stable")
    rows = {r["task_id"]: r for r in interceptions(ev).to_dict("records")}
    assert rows["P"]["fate"] == "preserve" and rows["P"]["waste_preserve"] == pytest.approx(250)
    assert rows["S"]["fate"] == "swap"
    assert rows["S"]["waste_preserve"] == pytest.approx(50)               # held 0.5 s before the save
    assert rows["S"]["waste_swap"] == pytest.approx(2 * 0.1 * (100 + 300))


def test_tail_reencode_is_not_lost_kv():
    base = {"status": "ok", "prompt_tokens": 400, "completion_tokens": 0, "cached_tokens": 0, "prefill_ms": 400.0}
    ev = _events([
        {"t": 0.0, "kind": "request_done", "task_id": "A", "request_id": "A:0", **base},
        {"t": 0.0, "kind": "tool_start", "task_id": "A"}, {"t": 1.0, "kind": "tool_end", "task_id": "A"},
        {"t": 1.0, "kind": "request_dispatch", "task_id": "A", "kv_others": 0},
        {"t": 2.0, "kind": "request_done", "task_id": "A", "request_id": "A:1", "reuse_miss_tokens": 18, **base},
    ])
    (row,) = interceptions(ev).to_dict("records")
    assert row["fate"] == "preserve" and row["waste_discard"] == 0 and row["waste_preserve"] == 400


def test_no_interceptions_without_tools():
    ev = _events([{"t": 0.0, "kind": "request_done", "task_id": "A", "request_id": "A:0", "status": "ok",
                   "prompt_tokens": 10, "completion_tokens": 1, "cached_tokens": 0}])
    assert waste_summary(ev, None, 1.0) == {"interceptions": 0}


# --- end to end -------------------------------------------------------------------------------

@pytest.mark.parametrize("sched", [
    {"type": "program_fcfs", "max_concurrency": 2},
    {"type": "program_fcfs", "max_concurrency": 2, "retention": {"type": "ttl"}},
    {"type": "program_fcfs", "max_concurrency": 2, "retention": {"type": "ttl", "mode": "swap", "ttl_s": 0.01}},
    {"type": "mem_aware", "order": "program_fcfs", "retention": {"type": "ttl"}},
])
async def test_continuum_end_to_end(tmp_path, sched):
    cfg = toy_config(scheduler=sched)
    cfg["backend"]["completion_tokens"] = 40
    s = await run_point(cfg, tmp_path)
    assert s["n_finished"] == 10 and s["n_failed"] == 0 and s["em"] == 1.0
    assert s["interceptions"] > 0
    parts = sum(s[f"mem_waste_{p}_tok_s"] for p in ("preserve", "discard", "swap"))
    assert s["mem_waste_tok_s"] == pytest.approx(parts) and s["mem_waste_tok_s"] >= 0
    if sched.get("retention", {}).get("type") == "ttl":
        assert s["retention_pins"] + s["retention_zero_ttl"] > 0
