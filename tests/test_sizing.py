"""Workload sizing: the predicted timeline matches a hand calculation and the run itself."""
from __future__ import annotations

import json

import pytest

from agentserve.agents.tools.delay import FixedDelay, NoDelay
from agentserve.core.types import AgentContext
from agentserve.runner import run_point
from agentserve.workloads.sizing import offered_load, timeline

from tests.test_traces import _replay_config, _write_traces


def test_timeline_hand_calculation():
    script = [{"out_tokens": 10, "tool": "run", "obs": "o" * 400},
              {"out_tokens": 20, "tool": None, "obs": ""}]
    ctx = AgentContext(task_id="t0", instruction="s" * 200, query="q" * 200, script=script)
    t = timeline(ctx, NoDelay(), {"run": FixedDelay(2.0)}, prefill_tok_s=100, decode_tok_s=10, chars_per_token=4.0)
    # step 0: prefill 100 tok (1 s) + decode 10 (1 s), holding 110; tool 2 s holding 110
    # step 1: prefill the 100-token observation (1 s) + decode 20 (2 s), holding 230
    assert (t.steps, t.peak_tokens) == (2, 230)
    assert t.llm_s == pytest.approx(5.0) and t.tool_s == pytest.approx(2.0)
    assert t.token_s == pytest.approx(110 * 2 + 110 * 2 + 230 * 3)


def test_timeline_needs_a_script():
    with pytest.raises(ValueError):
        timeline(AgentContext(task_id="t0", instruction="", query=""), NoDelay(), {}, 100, 10, 4.0)


async def test_sizing_predicts_the_run(tmp_path):
    path = tmp_path / "traces.jsonl"
    _write_traces(path, 6)
    cfg = _replay_config(path, {"type": "fcfs", "max_concurrency": 2})
    cfg["agent"]["tools"] = {"delay": {"type": "none"}, "per_tool_delay": {
        "run": {"type": "lognormal", "median": 0.02, "sigma": 1.0, "max_s": 0.2},
        "edit": {"type": "uniform", "low": 0.001, "high": 0.01}}}
    cfg["backend"]["kv_budget_tokens"] = 16384
    o = offered_load(cfg, prefill_tok_s=2000, decode_tok_s=50, kstar=2)  # 3.6 chars/token, as the task
    assert o.n_tasks == 6 and o.pool_tokens == 16384
    assert o.kappa == pytest.approx(2 * o.ctx_alive * o.alive_per_active / 16384)
    assert o.rate is None and o.load_at_rate is None  # burst arrivals have no rate

    await run_point(cfg, tmp_path / "run")
    tasks = [json.loads(l) for l in open(tmp_path / "run" / "tasks.jsonl")]
    # the same tool delays as the run (same per-task random stream), and the same context growth
    assert sum(t["tool_delay_total"] for t in tasks) / 6 == pytest.approx(o.tool_s)
    assert sorted(t["n_steps"] for t in tasks)[3] == o.steps_p50
    peak = max(t["meta"]["est_ctx_tokens"] for t in tasks)
    assert o.peak_tokens_max == pytest.approx(peak, abs=2)


def test_sizing_counts_only_scripted_tasks(tmp_path):
    from tests.test_layers import toy_config
    path = tmp_path / "traces.jsonl"
    _write_traces(path, 4)
    cfg = toy_config(
        tasks={"toy": {"type": "toy"},
               "swe": {"type": "trace_replay", "path": str(path), "max_context_tokens": 100000,
                       "agent": {"orchestration": {"type": "replay"}, "tools": {"delay": {"type": "fixed", "seconds": 1.0}}}}},
        workload={"n_tasks": 8, "arrival": {"type": "poisson", "rate": 2.0},
                  "mix": [{"name": "qa", "task": "toy"}, {"name": "swe", "task": "swe"}]})
    o = offered_load(cfg, prefill_tok_s=2000, decode_tok_s=50, kstar=2)
    assert (o.n_tasks, o.n_unscripted, o.rate) == (4, 4, 1.0)   # half of the arrivals are scripted
    assert o.tool_s == pytest.approx(o.steps_p50 - 1, abs=1.01)  # the task's own agent: 1 s per tool call
    cfg["workload"]["mix"] = [{"name": "qa", "task": "toy"}]
    with pytest.raises(ValueError, match="no task"):
        offered_load(cfg, 2000, 50, 2)
