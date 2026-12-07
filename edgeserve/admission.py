"""Task admission (docs/phase2_spec.md §2.3) and the slot pool (§5).

Admission hands out FIFO tickets at queue.get and blocks the head of line: only the lowest
waiting ticket may be admitted, so a long task is never bypassed. A ticket is admitted iff

  (a) fewer than K tasks are admitted (fixed K, or the compute cap K_max);
  (b) no request waits at the gate and every admitted task has reached its first acquire
      (gated configurations only): never add pressure while agents wait for memory, and the
      /tokenize round trip between admit and the first acquire must not let a burst through;
  (c) kv:   sum of projected peaks R̂ (with the new one) <= (1 + omega)(c - m),
      duty: sum of duty-cycle-weighted peaks + R̂_j <= theta (c - m).

(c) is waived while nothing is admitted, so a task whose projection alone exceeds the bound
still runs (the gate keeps it safe; kv_infeasible catches what cannot run at all).

AdaptiveAdmission (nod X41) has no knob: it replaces (a) and (c) with a concurrency limit L that
it moves by one after every measurement of throughput (see the class).

SlotPool gives a managed agent one slot for its lifetime: a STALE slot of the same prompt
family first (its prefix is reused), then a FREE one, then any STALE one.
"""
from __future__ import annotations

import asyncio
import bisect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence


@dataclass
class Ticket:
    ticket: int
    task_id: str
    R_hat: int
    t0: float = 0.0
    fut: asyncio.Future | None = field(default=None, repr=False)


class Admission:
    """FIFO tickets with head-of-line blocking; subclasses add condition (c)."""

    kind = "fixed"

    def __init__(self, k: int, cap: int, gated: bool = True) -> None:
        self.k, self.cap, self.gated = k, cap, gated
        self.queue: list[Ticket] = []
        self.blocked: str | None = None     # why the head was last held: kmax | gate | kv

    def push(self, t: Ticket) -> None:
        bisect.insort(self.queue, t, key=lambda x: x.ticket)

    def remove(self, t: Ticket) -> None:
        if t in self.queue:
            self.queue.remove(t)

    def head(self) -> Ticket | None:
        return self.queue[0] if self.queue else None

    def limit(self) -> float:
        return float(self.k)

    def can_admit(self, agents: Sequence[Any], R_hat_j: int, waiters: int, not_started: int = 0) -> bool:
        """`agents`: the admitted tasks (with .R_hat and .profile); `waiters`: the gate queue."""
        if len(agents) >= self.k:
            self.blocked = "kmax"
        elif self.gated and (waiters > 0 or not_started > 0):
            self.blocked = "gate"
        elif agents and not self.fits(agents, R_hat_j):
            self.blocked = self.kind
        else:
            self.blocked = None
        return self.blocked is None

    def fits(self, agents: Sequence[Any], R_hat_j: int) -> bool:
        return True

    # Hooks the manager calls on every admission; only AdaptiveAdmission uses them.
    def on_admit(self, task_id: str) -> None:
        pass

    def on_start_size(self, tokens: int) -> None:
        pass

    def on_release(self, task_id: str, done: bool) -> None:
        pass

    def stats(self) -> dict[str, Any] | None:
        return None


class FixedK(Admission):
    kind = "fixed"


class KVAdmission(Admission):
    kind = "kv"

    def __init__(self, k: int, cap: int, omega: float, gated: bool = True) -> None:
        super().__init__(k, cap, gated)
        self.omega = omega

    def limit(self) -> float:
        return (1.0 + self.omega) * self.cap

    def fits(self, agents: Sequence[Any], R_hat_j: int) -> bool:
        return sum(a.R_hat for a in agents) + R_hat_j <= self.limit()


class DutyAdmission(Admission):
    """Ablation `adm_duty`: an agent in a tool needs no memory under the managed lifecycle, so
    its peak is weighted by its profile's duty cycle (the share of time it has a request in
    flight). The new task counts in full."""

    kind = "duty"

    def __init__(self, k: int, cap: int, theta: float, duty: Callable[[str], float], gated: bool = True) -> None:
        super().__init__(k, cap, gated)
        self.theta, self.duty = theta, duty

    def limit(self) -> float:
        return self.theta * self.cap

    def fits(self, agents: Sequence[Any], R_hat_j: int) -> bool:
        return sum(self.duty(a.profile) * a.R_hat for a in agents) + R_hat_j <= self.limit()


class AdaptiveAdmission(Admission):
    """Admission without a knob (nod X41): keep a limit L on the number of admitted tasks and
    climb it by measured throughput, one step at a time.

    The rule, in the owner's words: after one more agent is let in, keep it if throughput went
    up, otherwise go back; judge only after the tasks in the pool have turned over; throughput
    is the number of agents in the pool divided by the time a task spends in it (Little's law).

      start    L = 1 until the first task's first prompt is tokenized (P0 tokens), then
               L = (c - m) // P0: as many tasks as fit at their starting size. Contexts only
               grow, so this start leans towards admitting and the first step goes down.
      flush    after every change of L, wait until every task that was in the pool at that
               moment has been released (their stay mixes the old and the new L). The tasks
               admitted meanwhile are the cohort: they live under the new L from admission on.
      measure  wait until the whole cohort has been released, long tasks included, then
                   X = (time-average number of tasks in the pool since the change)
                       * (share of the cohort that completed) / (mean stay of the cohort).
      step     X < the previous X: turn around. Then L += direction (1 <= L <= k).

    Counting completions in a window instead was tried first and dropped: one turnover holds
    only about L completions and the window ends on the longest of them, which made the
    estimate swing by 30% and favour the step just taken.

    Every number comes from the run: P0 and the observed stays. Nothing is picked by looking at
    goodput. `k` is only the hard cap (the runner's workers / the server's slots). Condition
    (b) of the module docstring (nobody waits at the gate) still applies.
    """

    kind = "adaptive"

    def __init__(self, k: int, cap: int, gated: bool = True,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(k, cap, gated)
        self.clock = clock
        self.L: int | None = None            # None until the first start size is known
        self.direction = -1
        self.phase = "start"                 # start | flush | measure
        self.present: dict[str, float] = {}  # admitted, not yet released -> time of admission
        self._old: set[str] = set()          # in the pool when L last changed, still there
        self._cohort: set[str] = set()       # admitted during the flush, still there
        self._stays: list[float] = []        # the released cohort members' time in the pool
        self._done = 0                       # ... of which completed
        self._t0 = self._t_last = clock()    # when L last changed / when _area was last updated
        self._area = 0.0                     # integral of len(present) dt since _t0
        self._x_prev: float | None = None
        self.history: list[dict[str, Any]] = []
        self.listener: Callable[[dict[str, Any]], None] | None = None

    def n_limit(self) -> int:
        return 1 if self.L is None else self.L

    def limit(self) -> float:
        return float(self.n_limit())

    def can_admit(self, agents: Sequence[Any], R_hat_j: int, waiters: int, not_started: int = 0) -> bool:
        if len(agents) >= self.n_limit():
            self.blocked = "kmax" if self.n_limit() >= self.k else "adaptive"
        elif self.gated and (waiters > 0 or not_started > 0):
            self.blocked = "gate"
        else:
            self.blocked = None
        return self.blocked is None

    def _tick(self) -> float:
        now = self.clock()
        self._area += len(self.present) * (now - self._t_last)
        self._t_last = now
        return now

    def on_admit(self, task_id: str) -> None:
        self.present[task_id] = self._tick()
        if self.phase == "flush":
            self._cohort.add(task_id)

    def on_start_size(self, tokens: int) -> None:
        if self.L is None and tokens > 0:
            self._tick()
            self._set_limit(max(1, min(self.k, self.cap // tokens)), start_size=tokens)

    def on_release(self, task_id: str, done: bool) -> None:
        now = self._tick()
        t_in = self.present.pop(task_id, None)
        self._old.discard(task_id)
        if task_id in self._cohort and t_in is not None:
            self._cohort.discard(task_id)
            self._stays.append(now - t_in)
            self._done += bool(done)
        if self.phase == "flush" and not self._old and (self._cohort or self._stays):
            self.phase = "measure"
        if self.phase == "measure" and not self._cohort:
            self._measure(now)

    def _measure(self, now: float) -> None:
        stay = sum(self._stays) / len(self._stays)
        span = now - self._t0
        if stay <= 0 or span <= 0:               # cannot happen on a real clock
            self._set_limit(self.L)
            return
        n_bar = self._area / span
        x = n_bar * (self._done / len(self._stays)) / stay
        if self._x_prev is not None and x < self._x_prev:
            self.direction = -self.direction
        self._x_prev = x
        new = self.L + self.direction
        if not 1 <= new <= self.k:               # at a bound: turn around instead of standing still
            self.direction = -self.direction
            new = self.L + self.direction
        self._set_limit(max(1, min(self.k, new)), x_per_min=round(60 * x, 3), n_bar=round(n_bar, 2),
                        stay_s=round(stay, 3), cohort=len(self._stays), completed=self._done, span_s=round(span, 3))

    def _set_limit(self, new: int, **measured: Any) -> None:
        rec = {"L_old": self.L, "L": new, "direction": self.direction, "x_per_min": None, **measured}
        self.L, self.phase = new, "flush"
        self._old, self._cohort, self._stays, self._done = set(self.present), set(), [], 0
        self._t0, self._area = self._t_last, 0.0
        self.history.append(rec)
        if self.listener is not None:
            self.listener(rec)

    def stats(self) -> dict[str, Any] | None:
        ls = [h["L"] for h in self.history]
        return {"L_start": ls[0] if ls else None, "L_final": self.L, "L_min": min(ls) if ls else None,
                "L_max": max(ls) if ls else None, "steps": max(0, len(ls) - 1), "history": self.history}


def make_admission(cfg: Any, duty: Callable[[str], float]) -> Admission:
    cap, gated = cfg.ctx - cfg.margin, cfg.gate != "none"
    if cfg.admission == "adaptive":
        return AdaptiveAdmission(cfg.k, cap, gated)
    if cfg.admission == "kv":
        return KVAdmission(cfg.k, cap, cfg.omega, gated)
    if cfg.admission == "duty":
        return DutyAdmission(cfg.k, cap, cfg.theta, duty, gated)
    return FixedK(cfg.k, cap, gated)


class SlotPool:
    """Unowned slots: FREE (empty) or STALE (a finished task's KV, with its prompt family)."""

    def __init__(self, slots: Iterable[int]) -> None:
        self.free: set[int] = set(slots)
        self.stale: dict[int, str | None] = {}

    def take(self, family: str | None, busy: Callable[[int], bool] | None = None,
             size: Callable[[int], int] | None = None) -> int:
        """Same-family STALE (smallest first, least to free), then FREE (lowest id), then any
        STALE. Slots with an op in flight only if nothing else is left."""
        busy = busy or (lambda k: False)
        size = size or (lambda k: 0)
        for allow_busy in (False, True):
            ok = (lambda k: allow_busy or not busy(k))
            same = [k for k, f in self.stale.items() if family is not None and f == family and ok(k)]
            if same:
                return self.claim(min(same, key=lambda k: (size(k), k)))
            free = [k for k in self.free if ok(k)]
            if free:
                return self.claim(min(free))
            other = [k for k in self.stale if ok(k)]
            if other:
                return self.claim(min(other, key=lambda k: (size(k), k)))
        raise RuntimeError("slot pool exhausted: more agents than server slots (-np)")

    def claim(self, slot: int) -> int:
        self.free.discard(slot)
        self.stale.pop(slot, None)
        return slot

    def give(self, slot: int, stale: bool, family: str | None = None) -> None:
        self.claim(slot)
        if stale:
            self.stale[slot] = family
        else:
            self.free.add(slot)

    def erased(self, slot: int) -> None:
        """A STALE slot was erased: it is FREE now (no-op for an owned slot)."""
        if slot in self.stale:
            del self.stale[slot]
            self.free.add(slot)

    def __contains__(self, slot: int) -> bool:
        return slot in self.free or slot in self.stale
