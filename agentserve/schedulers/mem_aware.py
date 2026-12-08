"""Memory-pressure preemptive scheduling (#8).

Admission: a request (chunk) is dispatched only if the projected KV of all
running chunks plus its own fits in `(1 - headroom) * kv_budget`. On llama.cpp
an overflow of *active* KV fails every in-flight request, so this turns a hard
failure cliff into queueing.

The headroom exists because a projection can be too low (the prompt is estimated
from its characters). `headroom: auto` sizes it from that error instead of a fixed
share: every finished chunk reports how many tokens it used beyond its projection,
and the margin is the sum, over the requests that would be running (the in-flight
ones plus the candidate), of the largest such excess among the last `window` chunks
of the same kind. Kinds are how the prompt was estimated (`Scheduler.estimate_prompt`):
an agent's first step is judged by its characters and can be far off, a later step
only guesses what was appended, a resumed chunk is exact. Charging every request the
first-step error would cost more than a fixed 10 %. While a kind involved has fewer
than `min_samples` chunks, the margin is at least the fixed `warmup` share.
With `prompt_est: exact` the backend counts every prompt before it is queued, all
requests are of the exact kind, and the margin settles at whatever those still exceed
(0 on llama.cpp so far).

Preemption: requests run in chunks; when a higher-priority request is blocked
by memory, lower-priority requests are not resumed at their chunk boundary
(strict reservation, unless `backfill`), and their now-idle KV is evicted by
the retention policy — `mode: erase` = recompute on resume (vLLM recompute),
`mode: swap` = save/restore (vLLM swap).

The ordering comes from any other registered policy (`order: fcfs | rr | srpt |
mlfq | las | program_fcfs`); the class actually instantiated is MemoryAwareMixin + that policy.
Concurrency defaults to the number of backend slots: memory, not K, is the limiter.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from agentserve.backends.base import Backend
from agentserve.core import registry
from agentserve.core.events import EventLog
from agentserve.core.registry import register
from agentserve.core.types import GenerationResult
from agentserve.schedulers.base import QueueItem, Scheduler


class MemoryAwareMixin(Scheduler):
    def __init__(self, backend: Backend, events: EventLog, headroom: float | str = 0.1, backfill: bool = False,
                 max_concurrency: int | None = None, window: int = 256, min_samples: int = 16,
                 warmup: float = 0.1, **kw: Any) -> None:
        K = max_concurrency or int(backend.capabilities().get("max_concurrency", 4))
        super().__init__(backend, events, max_concurrency=K, **kw)
        if self.kv_budget() is None:
            raise ValueError("mem_aware needs a backend that reports kv_budget_tokens")
        if headroom != "auto" and not isinstance(headroom, (int, float)):
            raise ValueError(f"headroom must be a share of the pool or 'auto', got {headroom!r}")
        self.auto = headroom == "auto"
        self.headroom = warmup if self.auto else float(headroom)
        self.backfill, self.min_samples = backfill, min_samples
        self.params.update(headroom=headroom, backfill=backfill)
        if self.auto:
            self.params.update(window=window, min_samples=min_samples, warmup=warmup)
        self.window = window
        self.under: dict[str, deque[int]] = {}  # estimate kind -> tokens chunks used beyond their projection
        self.under_max = 0
        self.blocked_decisions = 0
        self.max_projected = 0
        self._margin_sum, self._margin_n = 0.0, 0

    def on_chunk(self, item: QueueItem, result: GenerationResult) -> None:
        super().on_chunk(item, result)
        if result.ok:
            over = max(0, result.prompt_tokens + result.completion_tokens - item.kv_proj)
            self.under.setdefault(item.est_kind, deque(maxlen=self.window)).append(over)
            self.under_max = max(self.under_max, over)

    def margin(self, item: QueueItem) -> float:
        """Tokens of the pool kept free for projection error if `item` were dispatched."""
        fixed = self.headroom * self.kv_budget()
        if not self.auto:
            return fixed
        total, known = 0, True
        for i in (*self.inflight.values(), item):
            seen = self.under.get(i.est_kind, ())
            if len(seen) < self.min_samples:
                known = False
            else:
                total += max(seen)
        return total if known else max(total, fixed)

    def fits(self, item: QueueItem) -> bool:
        m = self.margin(item)
        self._margin_sum += m
        self._margin_n += 1
        return self.active_kv() + self.projected_kv(item) <= self.kv_budget() - m

    def pick_next(self) -> QueueItem | None:
        if len(self.inflight) >= self.K or not self.queue:
            return None
        for item in self.ordered_queue():
            if not self.inflight or self.fits(item):  # never deadlock on an oversized request
                self.max_projected = max(self.max_projected, self.active_kv() + self.projected_kv(item))
                return item
            self.blocked_decisions += 1
            if not self.backfill:
                return None  # reserve memory for the highest-priority request
        return None

    def stats(self) -> dict[str, Any]:
        return {**super().stats(), "blocked_decisions": self.blocked_decisions,
                "max_projected_kv": self.max_projected, "under_projection_max": self.under_max,
                "headroom_mean": self._margin_sum / self._margin_n / self.kv_budget() if self._margin_n else None}


_COMBINED: dict[str, type] = {}


@register("scheduler", "mem_aware")
class MemoryAwareScheduler:
    """Factory: returns an instance of MemoryAwareMixin combined with the `order` policy."""

    def __new__(cls, backend: Backend, events: EventLog, order: str = "fcfs", **kw: Any) -> Scheduler:
        base = registry.get("scheduler", order)
        if order not in _COMBINED:
            _COMBINED[order] = type(f"MemoryAware_{order}", (MemoryAwareMixin, base),
                                    {"registry_name": f"mem_aware[{order}]"})
        if order in ("fcfs", "program_fcfs"):
            kw.setdefault("quantum", 32)  # chunk boundaries are the preemption points
        obj = _COMBINED[order](backend, events, **kw)
        obj.params["order"] = order
        return obj
