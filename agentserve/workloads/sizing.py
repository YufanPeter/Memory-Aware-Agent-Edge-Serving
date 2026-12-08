"""Offered load of a scripted workload, before running it.

For every task of an experiment point that provides a recorded script
(`AgentContext.script`), build its isolated timeline (no queueing, perfect prefix
reuse): each step prefills the new tokens and decodes the recorded reply, then the
agent waits for its tool while its KV stays in the pool. Tool delays are sampled
exactly as `Agent.run` samples them, so they are the delays the run will see.

By Little's law, at arrival rate `lam` (tasks/s):

    mean active streams = lam * E[LLM seconds per task]
    mean resident KV    = lam * E[token-seconds per task]

and at the compute-optimal concurrency K* (active streams):

    resident KV demand  = K* * c_bar * r        c_bar = mean context while alive
                                                r     = alive time / LLM time
    kappa               = demand / KV pool

kappa > 1 means the KV pool fills up before compute does: the workload puts real
pressure on the KV cache without shrinking the pool. The rates are inputs: measure
them on the target model and machine (scripts/bench_idle_kv.py).
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from agentserve.agents.tools.delay import DelayModel, NoDelay
from agentserve.core import registry
from agentserve.core.types import AgentContext
from agentserve.tasks.base import Task
from agentserve.workloads.mix import build_specs


@dataclass
class Timeline:
    steps: int
    peak_tokens: float       # largest context held
    llm_s: float             # prefill + decode time, isolated
    tool_s: float            # time waiting on tools (KV idle)
    token_s: float           # integral of the context held over the task's life


@dataclass
class Offered:
    n_tasks: int             # scripted tasks, the ones sized
    n_unscripted: int        # live tasks of the same workload (no script): not counted below
    steps_p50: float
    peak_tokens_p50: float
    peak_tokens_p90: float
    peak_tokens_max: float
    llm_s: float             # mean per task
    tool_s: float            # mean per task
    idle_share: float        # tool time / alive time
    ctx_alive: float         # c_bar: mean context while alive (tokens)
    alive_per_active: float  # r
    kstar: int
    saturation_rate: float   # tasks/s that keep K* streams busy
    alive_agents: float      # at saturation
    demand_tokens: float     # resident KV at saturation
    pool_tokens: int | None
    kappa: float | None
    rate: float | None       # arrival rate of the scripted tasks, if the workload has a rate
    active_at_rate: float | None
    resident_at_rate: float | None
    load_at_rate: float | None  # resident_at_rate / pool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def timeline(ctx: AgentContext, default_delay: DelayModel, per_tool: dict[str, DelayModel],
             prefill_tok_s: float, decode_tok_s: float, chars_per_token: float) -> Timeline:
    if not ctx.script:
        raise ValueError(f"task {ctx.task_id} has no script; sizing needs recorded trajectories")
    rng = random.Random(f"{ctx.seed}:{ctx.task_id}")  # same stream as Agent.run
    tokens = (len(ctx.instruction) + len(ctx.query) + sum(map(len, ctx.documents))) / chars_per_token
    cached = llm_s = tool_s = token_s = peak = 0.0
    steps = 0
    for turn in ctx.script:
        steps += 1
        out = float(turn["out_tokens"])
        dt = (tokens - cached) / prefill_tok_s + out / decode_tok_s
        tokens += out
        cached = tokens
        peak = max(peak, tokens)
        llm_s += dt
        token_s += tokens * dt
        if turn.get("tool") is None:
            break
        d = (per_tool.get(turn["tool"]) or default_delay).sample(rng) + float(turn.get("tool_s") or 0.0)
        tool_s += d
        token_s += tokens * d
        tokens += len(turn.get("obs", "")) / chars_per_token
    return Timeline(steps=steps, peak_tokens=peak, llm_s=llm_s, tool_s=tool_s, token_s=token_s)


def _q(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def offered_load(cfg: dict[str, Any], prefill_tok_s: float, decode_tok_s: float, kstar: int,
                 pool_tokens: int | None = None, chars_per_token: float = 3.6) -> Offered:
    """Offered load of one concrete experiment point (`cfg` as passed to run_point)."""
    tasks: dict[str, Task] = {}
    delays: dict[str, tuple[DelayModel, dict[str, DelayModel]]] = {}
    for name, tcfg in cfg["tasks"].items():
        tools = ((tcfg.get("agent") or cfg.get("agent") or {}).get("tools")) or {}  # as runner.py picks the agent
        delays[name] = (registry.build("delay", tools["delay"]) if tools.get("delay") else NoDelay(),
                        {n: registry.build("delay", c) for n, c in (tools.get("per_tool_delay") or {}).items()})
        tasks[name] = registry.build("task", {k: v for k, v in tcfg.items() if k not in ("evaluators", "agent")})
    wl = cfg["workload"]
    specs = build_specs(wl["mix"], int(wl["n_tasks"]), tasks, int(cfg.get("seed", 0)), wl.get("interleave", True))

    ctxs = [(s, tasks[s.task_name].context(s)) for s in specs]
    tl = [timeline(c, *delays[s.task_name], prefill_tok_s, decode_tok_s, chars_per_token) for s, c in ctxs if c.script]
    if not tl:
        raise ValueError("no task of this workload provides a script; sizing needs recorded trajectories")
    n = len(tl)
    llm, tool, area = (sum(getattr(t, k) for t in tl) / n for k in ("llm_s", "tool_s", "token_s"))
    alive = llm + tool
    c_bar, r = area / alive, alive / llm
    demand = kstar * c_bar * r
    if pool_tokens is None:
        pool_tokens = cfg.get("backend", {}).get("ctx_size") or cfg.get("backend", {}).get("kv_budget_tokens")
    rate = wl.get("arrival", {}).get("rate")
    if rate:
        rate *= n / len(specs)
    peaks = [t.peak_tokens for t in tl]
    return Offered(
        n_tasks=n, n_unscripted=len(specs) - n, steps_p50=_q([t.steps for t in tl], 0.5),
        peak_tokens_p50=_q(peaks, 0.5), peak_tokens_p90=_q(peaks, 0.9), peak_tokens_max=max(peaks),
        llm_s=llm, tool_s=tool, idle_share=tool / alive, ctx_alive=c_bar, alive_per_active=r,
        kstar=kstar, saturation_rate=kstar / llm, alive_agents=kstar * r, demand_tokens=demand,
        pool_tokens=pool_tokens, kappa=demand / pool_tokens if pool_tokens else None,
        rate=rate, active_at_rate=rate * llm if rate else None,
        resident_at_rate=rate * area if rate else None,
        load_at_rate=rate * area / pool_tokens if rate and pool_tokens else None,
    )
