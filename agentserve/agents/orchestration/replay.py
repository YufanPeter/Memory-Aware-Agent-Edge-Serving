"""Replay a recorded trajectory (ctx.script) as load: each step generates exactly the
recorded reply length, then runs the recorded tool. The generated text (not the
recorded one) goes into memory, so every prompt still extends the previous one."""
from __future__ import annotations

from dataclasses import replace

from agentserve.agents.memory.base import Memory
from agentserve.agents.orchestration.base import Orchestrator
from agentserve.agents.tools.executor import ToolExecutor
from agentserve.core.events import EventLog
from agentserve.core.registry import register
from agentserve.core.types import AgentContext, LLMClient, StepRecord, TaskResult


@register("orchestrator", "replay")
class ReplayOrchestrator(Orchestrator):
    async def run(self, ctx: AgentContext, llm: LLMClient, tools: ToolExecutor, memory: Memory, events: EventLog) -> TaskResult:
        result = TaskResult(task_id=ctx.task_id)
        if not ctx.script:
            result.status, result.error = "error", "replay needs a task that provides a script"
            return result
        memory.reset(ctx.instruction, ctx.query)
        for step, turn in enumerate(ctx.script):
            rec = StepRecord(step=step, memory_stats=memory.stats())
            result.steps.append(rec)
            req = replace(self.make_request(ctx, step, memory, int(turn["out_tokens"]), []), ignore_eos=True)
            res = await llm.generate(req)
            rec.request_id, rec.llm_status = req.request_id, res.status
            if not res.ok:
                result.status, result.error = "llm_error", f"{res.status}: {res.error}"
                return result
            memory.add("assistant", res.text, "thought_action")
            if turn.get("tool") is None:
                return result
            rec.action, rec.action_input = turn["tool"], turn.get("arg", "")[:200]
            obs, rec.tool_delay_s = await tools.execute(turn["tool"], turn.get("arg", ""), step)
            memory.add("user", obs, "observation")
        return result
