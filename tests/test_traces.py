"""Trace replay: converter, context cap, fixed-length generation end to end."""
from __future__ import annotations

import importlib.util
import math
import json
from pathlib import Path

import pytest

from agentserve.core.types import TaskInstance, TaskSpec
from agentserve.runner import run_point
from agentserve.tasks.traces.task import TraceReplayTask

from tests.test_layers import read_events, toy_config

_spec = importlib.util.spec_from_file_location(
    "convert_swe_traces", Path(__file__).resolve().parents[1] / "scripts" / "convert_swe_traces.py")
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)


def _ai(cmd: str, thought: str = "Let me look.") -> dict:
    return {"role": "ai", "text": f"{thought}\n```\n{cmd}\n```\n"}


def test_classify_commands():
    assert conv.classify(_ai("open src/x.py 120")["text"])[0] == "read"
    assert conv.classify(_ai('search_dir "def foo"')["text"])[0] == "search"
    assert conv.classify(_ai("edit 3:5\nx = 1\nend_of_edit")["text"])[0] == "edit"
    assert conv.classify(_ai("python reproduce.py")["text"])[0] == "run"
    assert conv.classify(_ai("submit")["text"])[0] is None


def test_convert_pairs_actions_with_observations():
    traj = [{"role": "system", "system_prompt": "SYS"}, {"role": "user", "text": "ISSUE"},
            _ai("open a.py"), {"role": "user", "text": "file body"},
            _ai("python t.py"), {"role": "user", "text": "Traceback"},
            _ai("submit"), {"role": "user", "text": "diff"}]
    rec = conv.convert(traj, cpt=4.0, max_obs_chars=5)
    assert (rec["system"], rec["query"]) == ("SYS", "ISSUE")
    assert [t["tool"] for t in rec["turns"]] == ["read", "run", None]
    assert [t["obs"] for t in rec["turns"]] == ["file ", "Trace", ""]
    assert rec["turns"][0]["out_tokens"] == -(-len(traj[2]["text"]) // 4)


def _trace(n_turns: int, out: int = 20, obs_chars: int = 400, i: int = 0) -> dict:
    tools = ["read", "search", "edit", "run"]
    turns = [{"out_tokens": out, "tool": tools[k % 4], "arg": f"cmd {k}", "obs": f"{i}:{k} " + "o" * obs_chars,
              "tool_s": None} for k in range(n_turns)]
    turns[-1]["tool"] = None
    return {"id": f"tr{i}", "system": "S" * 400, "query": f"issue {i} " + "q" * 400, "turns": turns,
            "meta": {"resolved": i % 2 == 0}}


def test_context_cap_cuts_and_ends_trace():
    task = TraceReplayTask(path="unused", max_context_tokens=1000, chars_per_token=4.0)
    rec = _trace(10)  # 200 tokens of head, then 20 + 100 tokens per turn
    kept = task.turns(rec, 1000)
    assert len(kept) == 7 and kept[-1]["tool"] is None and rec["turns"][6]["tool"] is not None
    assert len(task.turns(rec, 10**6)) == 10
    spec = TaskSpec(task_id="t0", task_name="swe", instance=TaskInstance("tr0", rec), tags={"max_context_tokens": 500})
    assert len(task.context(spec).script) == 3


def _write_traces(path: Path, n: int) -> None:
    with open(path, "w") as fh:
        for i in range(n):
            fh.write(json.dumps(_trace(6 + i % 3, out=10 + i, i=i)) + "\n")


def _replay_config(path: Path, scheduler: dict) -> dict:
    return toy_config(
        tasks={"swe": {"type": "trace_replay", "path": str(path), "max_context_tokens": 100000}},
        agent={"orchestration": {"type": "replay"}, "memory": {"type": "full_history"},
               "tools": {"delay": {"type": "fixed", "seconds": 0.005}}},
        workload={"n_tasks": 6, "arrival": {"type": "burst"}, "mix": [{"name": "swe", "task": "swe"}]},
        scheduler=scheduler,
    )


@pytest.mark.parametrize("scheduler", [
    {"type": "fcfs", "max_concurrency": 2},
    {"type": "mem_aware", "quantum": 4, "retention": {"type": "lru", "mode": "erase"}},  # chunked
])
async def test_replay_end_to_end(tmp_path, scheduler):
    path = tmp_path / "traces.jsonl"
    _write_traces(path, 6)
    s = await run_point(_replay_config(path, scheduler), tmp_path / "run")
    assert s["n_finished"] == 6 and s["n_failed"] == 0
    ev = read_events(tmp_path / "run" / "events.jsonl")
    tasks = [json.loads(l) for l in open(tmp_path / "run" / "tasks.jsonl")]
    traces = {f"tr{i}": _trace(6 + i % 3, out=10 + i, i=i) for i in range(6)}
    for t in tasks:
        tr = traces[t["instance_id"]]
        assert t["n_steps"] == len(tr["turns"]) and t["meta"]["turns"] == len(tr["turns"])
        done = sorted((e for e in ev if e["kind"] == "request_done" and e["task_id"] == t["task_id"]),
                      key=lambda e: e["step"])
        assert [e["completion_tokens"] for e in done] == [x["out_tokens"] for x in tr["turns"]]
        prompts = [e["prompt_tokens"] for e in done]
        assert prompts == sorted(prompts)  # full history: each prompt extends the last
        tools = [e["tool"] for e in ev if e["kind"] == "tool_start" and e["task_id"] == t["task_id"]]
        assert tools == [x["tool"] for x in tr["turns"][:-1]]


async def test_replay_has_no_quality_score(tmp_path):
    path = tmp_path / "traces.jsonl"
    _write_traces(path, 2)
    cfg = _replay_config(path, {"type": "fcfs", "max_concurrency": 2})
    cfg["workload"]["n_tasks"] = 2
    s = await run_point(cfg, tmp_path / "run")
    assert math.isnan(s["em"]) and math.isnan(s["f1"])  # not 0: there is nothing to score


async def test_each_task_can_have_its_own_agent(tmp_path):
    """One run mixes live ReAct agents (scored) with replayed traces (load only)."""
    path = tmp_path / "traces.jsonl"
    _write_traces(path, 4)
    replay = {"orchestration": {"type": "replay"}, "memory": {"type": "full_history"},
              "tools": {"delay": {"type": "fixed", "seconds": 0.005}}}
    cfg = toy_config(
        tasks={"toy": {"type": "toy"},  # uses the experiment's ReAct agent
               "swe": {"type": "trace_replay", "path": str(path), "max_context_tokens": 100000, "agent": replay}},
        workload={"n_tasks": 8, "arrival": {"type": "burst"},
                  "mix": [{"name": "qa", "task": "toy", "tags": {"max_tokens": 16}}, {"name": "swe", "task": "swe"}]},
    )
    s = await run_point(cfg, tmp_path / "run")
    assert s["n_finished"] == 8 and s["n_failed"] == 0
    tasks = [json.loads(l) for l in open(tmp_path / "run" / "tasks.jsonl")]
    qa = [t for t in tasks if t["tags"]["mix"] == "qa"]
    swe = [t for t in tasks if t["tags"]["mix"] == "swe"]
    assert len(qa) == len(swe) == 4
    assert all(t["scores"]["em"] == 1.0 for t in qa)       # the live agent answered and was scored
    assert all(t["scores"] == {} and t["n_steps"] == t["meta"]["turns"] for t in swe)  # the script was replayed
    assert s["em"] == 1.0  # the replayed tasks have no score and do not pull quality down
    assert s["by_mix"]["qa"]["em"] == 1.0 and math.isnan(s["by_mix"]["swe"]["em"])


async def test_task_without_any_agent_is_an_error(tmp_path):
    cfg = toy_config()
    del cfg["agent"]
    with pytest.raises(ValueError, match="no agent"):
        await run_point(cfg, tmp_path / "run")
