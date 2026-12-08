"""KV time-to-live retention (Continuum, Li et al., ICLR'26, arXiv 2511.02230).

When an agent's step ends in a tool call f, its retained KV is pinned for

    tau* = argmax_{tau in {0} ∪ S[f]}  P(tau, f) * (T_q * eta + reload(r)) - tau      (paper Eq. 2)

  P(tau, f)  empirical CDF of f's observed durations S[f]; pooled over all tools while
             f has < min_samples, and the closed-form optimum under Exp(mean) with
             eta = 1 while all tools together have < min_samples
  reload(r)  time to get the context back after an eviction: prefill s/token x retained
             tokens (erase), or measured save+restore s/token (swap). The paper fits
             prefill time quadratically; we use the online linear estimate.
  T_q        sliding-window mean queueing delay of steps whose KV had been evicted
  eta        -Corr(k, N-k) over finished programs (k steps done, N in total), in [0, 1]

Pins are soft, as in the paper (no deadlock): victims come from unpinned idle KV first,
then from pinned; within each group the latest-arriving program loses (program-level
FCFS). A pin outlives its expiry while the program's next request is queued, and ends
when the KV is used, evicted, or the program finishes. Expired KV is not freed
eagerly: idle KV costs nothing here until someone needs the room, and then it is the
first victim. `ttl_s` fixes tau (the paper's "Static TTL" ablation).
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any

from agentserve.core.registry import register
from agentserve.schedulers.estimators import EMA
from agentserve.schedulers.retention import RetentionPolicy

if TYPE_CHECKING:
    from agentserve.schedulers.base import Scheduler


def _neg_corr(lengths: list[int]) -> float:
    """eta = -Corr(k, N-k) over every tool-call point k = 1..N-1 of each program."""
    pairs = [(k, n - k) for n in lengths for k in range(1, n)]
    if len(pairs) < 2:
        return 1.0
    mx = sum(p[0] for p in pairs) / len(pairs)
    my = sum(p[1] for p in pairs) / len(pairs)
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    syy = sum((y - my) ** 2 for _, y in pairs)
    if sxx == 0 or syy == 0:
        return 1.0
    return min(1.0, max(0.0, -sxy / math.sqrt(sxx * syy)))


@register("retention", "ttl")
class TTLRetention(RetentionPolicy):
    def __init__(self, mode: str = "erase", ttl_s: float | None = None, min_samples: int = 20,
                 window: int = 50, max_history: int = 2000, **params: Any) -> None:
        super().__init__(mode=mode, ttl_s=ttl_s, min_samples=min_samples, window=window, **params)
        self.ttl_s, self.min_samples, self.max_history = ttl_s, min_samples, max_history
        self.expiry: dict[str, float] = {}                         # owner -> pin end (clock s)
        self.durations: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=max_history))
        self.evicted: set[str] = set()                             # owners whose KV was given up
        self.evict_wait: deque[float] = deque(maxlen=window)       # their next step's queue wait
        self.steps: dict[str, int] = defaultdict(int)
        self.program_len: deque[int] = deque(maxlen=max_history)
        self._eta: float | None = None
        self.swap_s_per_tok = EMA(0.0)
        self.n = {"pins": 0, "zero_ttl": 0, "returned_in_ttl": 0, "returned_late": 0, "breaks": 0}
        self.ttl_sum = 0.0

    # -- the TTL -----------------------------------------------------------------------

    def eta(self) -> float:
        if self._eta is None:
            self._eta = _neg_corr(list(self.program_len))
        return self._eta

    def queue_delay(self) -> float:
        return sum(self.evict_wait) / len(self.evict_wait) if self.evict_wait else 0.0

    def reload_s(self, tokens: int, sched: "Scheduler") -> float:
        if self.mode == "swap" and self.swap_s_per_tok.n:
            return tokens * self.swap_s_per_tok.value
        return tokens * sched.est.prefill_ms.value / 1e3

    def ttl(self, tool: str, tokens: int, sched: "Scheduler") -> float:
        if self.ttl_s is not None:
            return self.ttl_s
        reload = self.reload_s(tokens, sched)
        samples = list(self.durations.get(tool, ()))
        if len(samples) < self.min_samples:
            samples = [d for v in self.durations.values() for d in v]
        if len(samples) < self.min_samples:  # cold start: Exp(mean), eta = 1
            benefit, mean = self.queue_delay() + reload, max(sched.est.tool_mean(tool), 1e-6)
            return mean * math.log(benefit / mean) if benefit > mean else 0.0
        benefit = self.queue_delay() * self.eta() + reload
        xs = sorted(samples)
        best, best_v = 0.0, 0.0
        for i, x in enumerate(xs):  # P(x) = (i+1)/n; a duplicate's last index has the full CDF
            v = (i + 1) / len(xs) * benefit - x
            if v > best_v:
                best, best_v = x, v
        return best

    # -- events ------------------------------------------------------------------------

    def observe(self, kind: str, f: dict[str, Any], sched: "Scheduler") -> None:
        now = sched.clock.now()
        if kind == "tool_start":
            owner = f["task_id"]
            tokens = sched.slots.retained_tokens(owner) if sched.slots else 0
            if tokens <= 0:
                return
            tau = self.ttl(f["tool"], tokens, sched)
            if tau > 0:
                self.expiry[owner] = now + tau
                self.n["pins"] += 1
                self.ttl_sum += tau
            else:
                self.n["zero_ttl"] += 1
            sched.events.emit("kv_pin", task_id=owner, tool=f["tool"], ttl=tau, tokens=tokens,
                              reload_s=self.reload_s(tokens, sched), queue_s=self.queue_delay(),
                              eta=self.eta())
        elif kind == "tool_end":
            owner = f["task_id"]
            if (busy := sched.tool_busy.get(owner)) is not None:
                self.durations[busy[0]].append(now - busy[1])
            if (exp := self.expiry.get(owner)) is not None:
                self.n["returned_in_ttl" if now <= exp else "returned_late"] += 1
        elif kind == "request_dispatch":
            owner = f["task_id"]
            self.expiry.pop(owner, None)  # KV is in use again
            if owner in self.evicted:
                self.evicted.discard(owner)
                self.evict_wait.append(float(f.get("queue_wait", 0.0)))
        elif kind == "request_done":
            self.steps[f["task_id"]] += 1
        elif kind == "slot_evict":
            if f.get("owner") is not None:
                self.evicted.add(f["owner"])
                self.expiry.pop(f["owner"], None)
            if f.get("mode") == "swap" and f.get("tokens"):
                self._swap_sample(f)
        elif kind == "slot_restore":
            if f.get("ok") and f.get("tokens"):
                self._swap_sample(f)
        elif kind == "task_done":
            owner = f["task_id"]
            if (n := self.steps.pop(owner, 0)) > 0:
                self.program_len.append(n)
                self._eta = None
            self.expiry.pop(owner, None)
            self.evicted.discard(owner)

    def _swap_sample(self, f: dict[str, Any]) -> None:
        # save and restore each cost ms/tokens; a reload pays both
        self.swap_s_per_tok.update(2 * f["ms"] / 1e3 / f["tokens"])

    # -- RetentionPolicy -----------------------------------------------------------------

    def pinned(self, owner: str, sched: "Scheduler") -> bool:
        exp = self.expiry.get(owner)
        if exp is None:
            return False
        return sched.clock.now() <= exp or any(i.req.task_id == owner for i in sched.queue)

    def choose_victim(self, candidates, sched):
        def latest(s):
            return (sched.task_arrival.get(s.owner, 0.0), s.tokens)
        free = [s for s in candidates if not self.pinned(s.owner, sched)]
        if free:
            return max(free, key=latest)
        victim = max(candidates, key=latest)
        self.n["breaks"] += 1
        sched.events.emit("kv_pin_break", task_id=victim.owner, tokens=victim.tokens,
                          ttl_left=self.expiry[victim.owner] - sched.clock.now())
        return victim

    def stats(self) -> dict[str, Any]:
        return {**self.n, "ttl_mean_s": self.ttl_sum / self.n["pins"] if self.n["pins"] else 0.0,
                "eta": self.eta(), "queue_delay_s": self.queue_delay(),
                "swap_s_per_tok": self.swap_s_per_tok.value}
