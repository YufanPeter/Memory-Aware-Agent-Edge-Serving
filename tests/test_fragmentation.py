"""The fragmentation account: the parts of kv_budget x makespan add up and land where expected."""
from __future__ import annotations

import pandas as pd
import pytest

from agentserve.metrics.fragmentation import GPU, PARTS, fragmentation_summary


def _events(evict_at: float | None = None) -> pd.DataFrame:
    """One agent, pool of 1000 tokens, 10 s: step 0 runs 0-2 s (120 tokens, 200 reserved),
    tool call 2-6 s, step 1 waits 6-7 s and runs 7-8 s (160 tokens), task done at 8 s."""
    ev = [
        {"t": 0.0, "kind": "request_enqueue", "request_id": "A:0", "task_id": "A", "prompt_est": 100},
        {"t": 0.0, "kind": "request_dispatch", "request_id": "A:0", "task_id": "A", "kv_proj": 200},
        {"t": 2.0, "kind": "chunk_done", "request_id": "A:0", "task_id": "A", "chunk": 0, "slot": 0, "status": "ok",
         "prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 20, "exec_s": 2.0},
        {"t": 2.0, "kind": "request_done", "request_id": "A:0", "task_id": "A", "status": "ok", "prompt_tokens": 100,
         "cached_tokens": 0, "completion_tokens": 20, "prefill_ms": 100.0, "reuse_miss_tokens": 0},
        {"t": 2.0, "kind": "tool_start", "task_id": "A"},
        {"t": 6.0, "kind": "tool_end", "task_id": "A"},
        {"t": 6.0, "kind": "request_enqueue", "request_id": "A:1", "task_id": "A", "prompt_est": 150},
        {"t": 7.0, "kind": "request_dispatch", "request_id": "A:1", "task_id": "A", "kv_proj": 160},
        {"t": 8.0, "kind": "chunk_done", "request_id": "A:1", "task_id": "A", "chunk": 0, "slot": 0, "status": "ok",
         "prompt_tokens": 150, "cached_tokens": 120, "completion_tokens": 10, "exec_s": 1.0},
        {"t": 8.0, "kind": "request_done", "request_id": "A:1", "task_id": "A", "status": "ok", "prompt_tokens": 150,
         "cached_tokens": 120, "completion_tokens": 10, "prefill_ms": 30.0, "reuse_miss_tokens": 0},
        {"t": 8.0, "kind": "task_done", "task_id": "A"},
    ]
    if evict_at is not None:
        ev.append({"t": evict_at, "kind": "slot_evict", "slot": 0, "owner": "A", "tokens": 120, "mode": "erase"})
    return pd.DataFrame(sorted(ev, key=lambda e: e["t"]))


def test_parts_add_up_and_match_hand_computation():
    s = fragmentation_summary(_events(), 1000, 0.0, 10.0)
    want = {"active": 4.0, "reserve_slack": 1.6, "idle_tool": 4.8, "idle_queued": 1.2, "idle_other": 3.2,
            "free_queued": 8.8, "free_no_demand": 76.4}
    for part, pct in want.items():
        assert s[f"frag_{part}_pct"] == pytest.approx(pct), part
    assert sum(s[f"frag_{p}_pct"] for p in PARTS) == pytest.approx(100)
    assert s["frag_free_queued_fit_pct"] == pytest.approx(8.8)  # step 1 needs 150 - 120 of its own KV
    assert [s[f"gpu_{g}_pct"] for g in GPU] == pytest.approx([30, 10, 40, 20])


def test_evicted_kv_stops_counting_as_held():
    s = fragmentation_summary(_events(evict_at=4.0), 1000, 0.0, 10.0)
    assert s["frag_idle_tool_pct"] == pytest.approx(2.4)   # held 2-4 s only
    assert s["frag_idle_queued_pct"] == pytest.approx(0.0)
    assert sum(s[f"frag_{p}_pct"] for p in PARTS) == pytest.approx(100)


def test_overcommit_is_clipped_to_the_pool():
    s = fragmentation_summary(_events(), 150, 0.0, 10.0)   # step 0 reserves 200 > 150
    assert sum(s[f"frag_{p}_pct"] for p in PARTS) == pytest.approx(100)
    assert s["frag_overcommit_pct"] > 0
