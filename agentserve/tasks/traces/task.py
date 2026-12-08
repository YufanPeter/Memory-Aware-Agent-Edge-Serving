"""Trace replay task: recorded agent trajectories (e.g. SWE-agent on SWE-bench) as load.

The model is not asked to solve anything. Each step generates the recorded reply
length, then the recorded tool's observation is appended, so prompt growth,
output lengths, tool mix and the shared system prompt follow the real agent.
Pair with `agent.orchestration: {type: replay}`. Trace format: scripts/convert_swe_traces.py.

Workload tags understood:
  max_context_tokens: per-task override of the context cap
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from agentserve.agents.tools.base import Tool
from agentserve.core.registry import register
from agentserve.core.types import AgentContext, TaskInstance, TaskSpec
from agentserve.tasks.base import Task

DEFAULT_PATH = "data/traces/swe_agent.jsonl"


class _Cursor:
    """Observations of one trace, handed out in order (tools are called once per step)."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self.turns, self.i = turns, 0

    def next(self) -> dict[str, Any]:
        turn = self.turns[min(self.i, len(self.turns) - 1)]
        self.i += 1
        return turn


class TraceTool(Tool):
    def __init__(self, name: str, cursor: _Cursor) -> None:
        self.name, self.cursor = name, cursor
        self.description = f"{name}: recorded tool (trace replay)"

    async def call(self, arg: str) -> str:
        turn = self.cursor.next()
        if turn.get("tool_s"):  # recorded latency, when the trace has one
            await asyncio.sleep(float(turn["tool_s"]))
        return turn.get("obs", "")


@register("task", "trace_replay")
class TraceReplayTask(Task):
    def __init__(self, path: str = DEFAULT_PATH, max_context_tokens: int = 16384, max_turns: int | None = None,
                 min_turns: int = 1, chars_per_token: float = 3.6, resolved_only: bool = False,
                 **params: Any) -> None:
        super().__init__(path=path, max_context_tokens=max_context_tokens, max_turns=max_turns,
                         min_turns=min_turns, chars_per_token=chars_per_token, resolved_only=resolved_only,
                         **params)
        self.path, self.max_ctx, self.max_turns, self.min_turns = path, max_context_tokens, max_turns, min_turns
        self.cpt, self.resolved_only = chars_per_token, resolved_only

    def load(self) -> list[TaskInstance]:
        path = Path(self.path)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/download_swe_traces.sh")
        out = []
        for line in open(path):
            rec = json.loads(line)
            if self.resolved_only and not rec.get("meta", {}).get("resolved"):
                continue
            if len(rec["turns"]) >= self.min_turns:
                out.append(TaskInstance(instance_id=rec["id"], payload=rec))
        return out

    def turns(self, rec: dict[str, Any], max_ctx: int) -> list[dict[str, Any]]:
        """Recorded turns cut where the (estimated) context would exceed `max_ctx`;
        the last kept turn ends the task."""
        ctx = (len(rec["system"]) + len(rec["query"])) / self.cpt
        kept: list[dict[str, Any]] = []
        for turn in rec["turns"][: self.max_turns]:
            if kept and ctx + turn["out_tokens"] > max_ctx:
                break
            kept.append(turn)
            ctx += turn["out_tokens"] + len(turn.get("obs", "")) / self.cpt
        if kept and kept[-1]["tool"] is not None:
            kept[-1] = {**kept[-1], "tool": None}
        return kept

    def context(self, spec: TaskSpec) -> AgentContext:
        rec = spec.instance.payload
        return AgentContext(
            task_id=spec.task_id,
            instruction=rec["system"],
            query=rec["query"],
            seed=int(spec.tags.get("seed", 0)),
            tags=spec.tags,
            script=self.turns(rec, int(spec.tags.get("max_context_tokens", self.max_ctx))),
        )

    def tools(self, spec: TaskSpec) -> list[Tool]:
        cursor = _Cursor(spec.instance.payload["turns"])
        return [TraceTool(name, cursor) for name in sorted({t["tool"] for t in spec.instance.payload["turns"] if t["tool"]})]

    def gold(self, instance: TaskInstance) -> Any:
        return None

    def describe(self, instance: TaskInstance) -> dict[str, Any]:
        rec = instance.payload
        kept = self.turns(rec, self.max_ctx)
        return {"turns": len(kept), "turns_recorded": len(rec["turns"]),
                "est_ctx_tokens": int((len(rec["system"]) + len(rec["query"])) / self.cpt
                                      + sum(t["out_tokens"] + len(t.get("obs", "")) / self.cpt for t in kept[:-1])
                                      + kept[-1]["out_tokens"]),
                **rec.get("meta", {})}
