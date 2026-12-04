"""KV manager: decides what every slot's KV does, so the shared pool never overflows.

Its jobs, all through controls llama-server exposes over HTTP:
1. Admission. A task is admitted (FIFO) while the sum of every in-flight task's projected peak KV
   stays within rho x pool. rho > 1 overcommits on purpose: agents in tool calls can be
   asked to give their KV back. If the FIFO head is still blocked when no tasks are in flight,
   it runs alone and every request is sized with the tokenizer before it reaches the gate.
2. Gate. Before a request is sent, the manager checks that its prompt tokens and generation budget
   fit next to everything else resident. If not, it frees room (finished agents' KV,
   then idle agents' KV, then KV of agents queued behind at the gate) or makes the request
   wait. A request that would overflow the pool is never sent: llama-server would fail every
   request in flight (Phase 1 E0a).
3. Shared prefix (policy fork_prefix, patched server only). One "golden" slot per system prompt
   holds it; a task's slot forks it before its first request and after its KV was dropped, so
   the prefix is stored once and never re-prefilled. Accounting counts each slot's own tokens
   (tokens - shared) plus the golden slots. A golden slot is a cache, not a reservation: when a
   request cannot fit and nothing else can be given up, a golden slot no resident slot shares is
   erased (it is primed again, if there is room, when its prompt is next needed).
4. Lifecycle at tool calls. While an agent waits on a tool and the pool is under pressure, its
   KV accrues rent (pool token-seconds). When the rent reaches the cost of giving the KV up
   (drop = re-prefill later, or offload = slot save + restore), the KV is given up, at most
   once per tool call.

Slot states: free · ready (resident, owner between steps) · active (request in flight) ·
idle (owner in a tool call) · waiting (owner queued at the gate) · dropped · offloaded ·
stale (finished task; KV kept for the next task's shared-prefix reuse).
"""
from __future__ import annotations

import asyncio
import hashlib
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from edgeserve.events import EventLog
from edgeserve.policies import Policy

# Projected peak context per profile: Phase 1 A10G p95 peak (docs/phase1_details.md §5.3). This is
# the prior; once PEAK_MIN_OBS tasks of a profile have finished, the manager uses their observed p95
# peak (x PEAK_SAFETY) instead, so the projection follows the actual model, prompt and selective KV.
PEAK_MIN_OBS = 8
PEAK_WINDOW = 64
PEAK_SAFETY = 1.05
PEAK_P95 = {"react_short": 2500, "react_long": 6250, "react_explain": 3250, "oneshot_long": 3900,
            "closedbook": 600}
# Dev p90 of next-turn private growth after trim, including the next output cap.
# Calibrated on the two in-place KV runs at rho 1.75 in results/p3_cap16k.
TOOL_GROWTH = {
    "react_long": {"search": 1569, "lookup": 176},
    "react_short": {"search": 307, "lookup": 190},
}
# Phase 1 measurements on A10G / b11960 (docs/phase1_details.md §4.2); prefill and decode step
# time are refined online from server timings.
PREFILL_S_PER_TOKEN = 1 / 4550
SAVE_S_PER_TOKEN = 57344 / 1.35e9
RESTORE_S_PER_TOKEN = 57344 / 4.74e9
TICK_S = 0.05

RESIDENT = ("ready", "active", "idle", "waiting", "stale", "golden")
N_GOLDEN = 3   # one golden slot per system prompt: react, react_explain, oneshot


class KVBudgetExceeded(RuntimeError):
    """A request exceeds the KV pool even after reclaiming unrelated slots."""


def family_of(profile: str) -> str:
    """Which system prompt (shared prefix) a profile's prompts start with."""
    if profile.startswith("oneshot") or profile == "closedbook":
        return "oneshot"
    return "explain" if profile == "react_explain" else "react"


@dataclass(frozen=True)
class FirstTurn:
    prompt: str
    prefix: str
    n_predict: int


@dataclass
class SlotRec:
    slot: int
    task_id: str | None = None
    profile: str = ""
    family: str = ""             # react | explain | oneshot: which shared prefix the slot's KV starts with
    shared: int = 0              # leading tokens of this slot's KV shared with a golden slot (fork)
    prefix_key: str = ""         # which golden prefix they are
    state: str = "free"
    tokens: int = 0              # tokens this slot holds (or has reserved) in the pool; 0 if not resident
    ctx_tokens: int = 0          # the owner's context after its last request (what it needs back)
    peak: int = 0                # projected peak, reserved at admission
    max_ctx: int = 0             # largest context the current task has reached
    seq: int = 0                 # placement order: the most recently placed KV likely sits at the top
    gave_up: bool = False        # already released once during the current tool call
    refork: tuple[str, int] | None = None  # verified golden key and reusable token count
    timer: asyncio.Task | None = None
    restore: asyncio.Task | None = None
    tool: str | None = None      # growth forecast remains in effect until the next turn is ready
    borrowed: bool = False       # this task was admitted in excess of the peak budget
    first_pending: bool = False  # first turn has yet to dispatch, even if its booking was revoked
    first_booking: int = 0       # private first-turn tokens committed before the request starts


@dataclass
class KVStats:
    give_ups: dict[str, int] = field(default_factory=dict)    # "<reason>:<drop|offload|stale>" -> count
    gate_waits: int = 0
    gate_wait_s: float = 0.0
    admit_wait_s: float = 0.0
    slot_ops: dict[str, int] = field(default_factory=dict)
    slot_op_failures: int = 0
    slot_op_ms: float = 0.0
    restores_prefetched: int = 0
    peak_resident: int = 0
    forks: int = 0
    fork_failures: int = 0
    forked_tokens: int = 0
    refused: int = 0             # requests refused: they could never fit (KVBudgetExceeded)
    prime_skipped: int = 0       # golden slot not primed for lack of room (request prefilled its prompt)
    backfill: dict[str, int] = field(default_factory=dict)


class KVManager:
    def __init__(self, llm: Any, events: EventLog, policy: Policy, pool_tokens: int, n_slots: int) -> None:
        self.llm, self.events, self.policy, self.pool = llm, events, policy, pool_tokens
        self.limit = int((1 - policy.margin) * pool_tokens)
        self.recs = {s: SlotRec(s) for s in range(n_slots)}
        self.cond = asyncio.Condition()
        self.admit_q: deque[str] = deque()
        self.waiters: deque[int] = deque()
        self.solo_slot: int | None = None
        self.decoding = 0
        self.prefill_s_per_token = PREFILL_S_PER_TOKEN
        self._seq = itertools.count(1)
        self.peak_obs: dict[str, deque[int]] = {}
        self.stats = KVStats()
        self.golden: dict[str, tuple[int, int]] = {}     # prefix key -> (golden slot, prefix tokens)
        self.golden_ids: dict[str, tuple[int, ...]] = {}
        self.family_prefix: dict[str, int] = {}          # family -> tokens it shares through a golden slot
        self.golden_family: dict[str, str] = {}          # prefix key -> family that forks it
        self._priming: set[int] = set()                  # golden slots being primed right now
        self._forking: dict[str, int] = {}               # prefix key -> forks from it in flight
        self.golden_free = list(range(n_slots - N_GOLDEN, n_slots)) if policy.fork_prefix else []
        for g in self.golden_free:
            self.recs[g].state = "reserved"
        self._golden_lock = asyncio.Lock()

    def projected_peak(self, profile: str) -> int:
        obs = self.peak_obs.get(profile)
        if obs is None or len(obs) < PEAK_MIN_OBS:
            return PEAK_P95.get(profile, 4000)
        xs = sorted(obs)
        return int(xs[min(len(xs) - 1, int(0.95 * len(xs)))] * PEAK_SAFETY)

    # --- accounting -----------------------------------------------------------------------

    def resident(self) -> int:
        """Resident and committed tokens, counting each shared prefix once."""
        return sum(r.tokens - min(r.shared, r.tokens) + r.first_booking for r in self.recs.values())

    @staticmethod
    def own(rec: SlotRec, tokens: int) -> int:
        return tokens - min(rec.shared, tokens)

    def credit(self, family: str) -> int:
        """Tokens of a task's peak that live in a golden slot (shared prefix), not in its own slot."""
        return self.family_prefix.get(family, 0) if self.policy.fork_prefix else 0

    def reserved(self) -> int:
        """Projected peaks of every in-flight task (resident or not), each without the shared
        prefix it takes from a golden slot, plus the golden slots themselves."""
        tasks = sum(max(r.peak, r.tokens, r.ctx_tokens) - self.credit(r.family)
                    for r in self.recs.values() if r.task_id)
        return tasks + sum(r.tokens for r in self.recs.values() if r.state == "golden")

    def golden_tokens(self) -> int:
        """Tokens of the golden slots: the part of the pool the gate can never free."""
        return sum(r.tokens for r in self.recs.values() if r.state == "golden")

    def _golden_of(self, rec: SlotRec) -> SlotRec | None:
        """The golden slot `rec` relies on: the one it shares now or, when its KV was given up, its family's
        one, which it forks again before its request goes out (_refork_locked). Evicting that slot never
        makes room for `rec`, which would then hold the same prefix itself. None when `rec` holds its own
        copy of the prefix, or its re-fork failed."""
        if not self.policy.fork_prefix:
            return None
        if rec.shared:
            key = rec.prefix_key
        elif rec.tokens == 0 and rec.refork is not None:
            key = rec.refork[0]
        else:
            return None
        got = self.golden.get(key)
        g = self.recs[got[0]] if got else None
        return g if g is not None and g.state == "golden" else None

    def _own_need(self, rec: SlotRec, need: int) -> int:
        """Pool tokens of its own `rec` holds for a request of `need` tokens. A slot that forks the prefix
        again before the request does not hold the prefix itself (sizing it with the prefix counted the
        prefix twice, next to the golden slot it relies on, so such a request could wait forever)."""
        g = self._golden_of(rec)
        if g is not None and not rec.shared and rec.refork is not None:
            return max(0, need - rec.refork[1])
        return self.own(rec, need)

    def _never_fits(self, rec: SlotRec, need: int, limit: float) -> bool:
        """Even with every other slot given up, the request cannot fit next to the golden slot it relies on."""
        g = self._golden_of(rec)
        return self._own_need(rec, need) + (g.tokens if g is not None else 0) > limit

    def _golden_in_use(self, key: str) -> bool:
        return any(r.prefix_key == key and r.shared and r.tokens and r.state != "golden" for r in self.recs.values())

    def _evictable_golden(self, asker: SlotRec) -> SlotRec | None:
        """The largest golden slot no resident slot shares, never the one `asker` relies on (evicting that one
        frees nothing for `asker`, which would then prefill and keep its own copy of the prefix). Another
        family's golden slot may still go although that family has agents whose KV was given up: pinning it
        for them could block the gate for good; they prime it again when there is room, or prefill the
        prefix themselves."""
        mine = self._golden_of(asker)
        cands = [r for r in self.recs.values()
                 if r.state == "golden" and r.slot not in self._priming
                 and not self._forking.get(r.prefix_key)                      # a fork from it is in flight
                 and r is not mine
                 and not self._golden_in_use(r.prefix_key)]
        return max(cands, key=lambda r: r.tokens) if cands else None

    async def _evict_golden(self, g: SlotRec) -> None:
        """Erase a golden slot (callers hold self.cond); its prompt is primed again when needed."""
        await self._erase(g)
        key = g.prefix_key
        self.golden.pop(key, None)
        self.golden_ids.pop(key, None)
        fam = self.golden_family.pop(key, None)
        if fam is not None:
            self.family_prefix.pop(fam, None)
        for r in self.recs.values():      # nobody should share it; if a slot does, its cells are its own now
            if r is not g and r.prefix_key == key and r.shared:
                r.shared = 0
        g.prefix_key = ""
        self._set(g, "reserved")
        self.golden_free.append(g.slot)
        self.stats.give_ups["gate:golden"] = self.stats.give_ups.get("gate:golden", 0) + 1

    def under_pressure(self) -> bool:
        """Memory is short: a request waits at the gate, or the pool is nearly full. Tasks waiting
        for admission do not count: admission is bounded by reservations, so giving up resident KV
        (or trimming it) lets none of them in. Counting them made pressure permanent whenever a
        backlog existed, and idle agents were dropped although the pool had room."""
        return bool(self.waiters) or self.resident() >= self.policy.pressure * self.pool

    def _set(self, rec: SlotRec, state: str, tokens: int | None = None) -> None:
        if tokens is not None:
            rec.tokens = tokens
        if state not in RESIDENT:
            rec.tokens = 0
            rec.shared = 0
            rec.prefix_key = ""
        if state != rec.state or tokens is not None:
            self.events.emit("kv_state", task_id=rec.task_id, slot=rec.slot, frm=rec.state, to=state,
                             tokens=rec.tokens, shared=rec.shared, resident=self.resident(),
                             first_booking=rec.first_booking)
        rec.state = state
        self.stats.peak_resident = max(self.stats.peak_resident, self.resident())

    async def _tokenize(self, text: str, kind: str, task_id: str | None = None) -> tuple[int, ...] | None:
        t0 = time.monotonic()
        ids = await self.llm.prompt_token_ids(text)
        self.events.emit("kv_tokenize", task_id=task_id, kind=kind, ok=bool(ids),
                         tokens=len(ids) if ids else 0, wall_ms=round((time.monotonic() - t0) * 1000, 3))
        return ids or None

    def _shared_prefix(self, key: str, ids: tuple[int, ...]) -> int:
        prefix = self.golden_ids.get(key, ())
        # Tokenization can change at the text boundary. The server also evaluates at least one token.
        limit = min(len(prefix), len(ids) - 1)
        return next((i for i in range(limit) if ids[i] != prefix[i]), limit)

    # --- costs (section 1.2 of the plan) ---------------------------------------------------

    def drop_cost(self, s: int) -> float:
        """Pool token-seconds lost by re-prefilling s tokens: everyone resident waits."""
        return (self.resident() + s) * s * self.prefill_s_per_token

    def offload_cost(self, s: int) -> float:
        """Slot save + restore block the server (Phase 1 E0a), so everyone resident waits."""
        return (self.resident() + s) * s * (SAVE_S_PER_TOKEN + RESTORE_S_PER_TOKEN)

    def give_up_cost(self, s: int) -> float:
        return self.offload_cost(s) if self.policy.give_up == "offload" else self.drop_cost(s)

    # --- admission --------------------------------------------------------------------------

    def _choose_slot(self, profile: str) -> int:
        """A free slot for a new task: one whose stale KV starts with the same shared prefix
        (a finished task of the same family, so the system prompt is reused), then an empty
        one (nothing to lose), then another family's stale slot (its KV gets overwritten)."""
        family = family_of(profile)
        free = [r for r in self.recs.values() if r.task_id is None and r.slot not in self._priming
                and r.state not in ("active", "golden", "reserved")]
        if not free:
            raise RuntimeError("admission granted but no slot is free; raise the server's -np")
        same = [r for r in free if r.tokens and r.family == family]
        if same:
            return max(same, key=lambda r: r.seq).slot
        empty = [r for r in free if not r.tokens]
        if empty:
            return min(empty, key=lambda r: r.slot).slot
        return max(free, key=lambda r: r.seq).slot

    def _assign(self, task_id: str, profile: str, peak: int, slot: int | None) -> SlotRec:
        rec = self.recs[self._choose_slot(profile) if slot is None else slot]
        rec.family = family_of(profile)
        rec.task_id, rec.profile, rec.peak = task_id, profile, peak
        rec.ctx_tokens = rec.max_ctx = 0
        rec.refork = None
        rec.gave_up = False
        self._set(rec, "ready" if rec.tokens else "free")
        return rec

    def _borrower(self) -> SlotRec | None:
        return next((rec for rec in self.recs.values() if rec.borrowed), None)

    def _resume_budget(self) -> int | None:
        if self.policy.backfill != "reserved":
            return 0
        total = 0
        for rec in self.recs.values():
            if rec.tool is None:
                continue
            growth = TOOL_GROWTH.get(rec.profile, {}).get(rec.tool)
            if growth is None:
                return None  # no calibrated forecast for this in-flight tool
            total += max(0, self._own_need(rec, rec.ctx_tokens + growth) - self.own(rec, rec.tokens))
        return total

    def _backfill_candidate(self, first: FirstTurn, ids: tuple[int, ...] | None,
                            slot: int | None) -> tuple[SlotRec, int, int, int] | None:
        if first.n_predict < 0 or self.waiters or self._borrower() is not None:
            return None
        if not getattr(self.llm, "cache_prompt", True):
            return None
        key = hashlib.sha1(first.prefix.encode()).hexdigest()[:12]
        golden = self.golden.get(key)
        if golden is None or self.recs[golden[0]].state != "golden":
            return None
        shared = self._shared_prefix(key, ids) if ids is not None else golden[1]
        # Before tokenization use only the known prefix as a lower bound to screen candidates.
        if not shared:
            return None
        need = (len(ids) if ids is not None else shared) + first.n_predict
        resume = self._resume_budget()
        if resume is None or self.resident() + resume + need - shared > self.limit:
            return None
        slots = self.recs.values() if slot is None else (self.recs[slot],)
        empty = next((rec for rec in slots if rec.task_id is None and rec.state == "free"), None)
        return (empty, need, resume, shared) if empty is not None else None

    def _log_backfill(self, rec: SlotRec, action: str, reason: str, **details: int) -> None:
        self.stats.backfill[action] = self.stats.backfill.get(action, 0) + 1
        self.events.emit("kv_backfill", task_id=rec.task_id, slot=rec.slot, action=action, reason=reason,
                         resident=self.resident(), limit=self.limit, first_booking=rec.first_booking, **details)

    def _revoke_first(self, rec: SlotRec, reason: str) -> None:
        if rec.first_booking:
            released = rec.first_booking
            rec.first_booking = 0
            self._set(rec, rec.state, tokens=rec.tokens)
            self._log_backfill(rec, "revoke", reason, released=released)
            self.cond.notify_all()

    def _settle_backfill(self, reserved: int) -> None:
        borrower = self._borrower()
        if borrower is not None and not borrower.first_pending and reserved <= self.policy.overcommit * self.pool:
            borrower.borrowed = False
            self._log_backfill(borrower, "settle", "peak_budget")

    async def _admit_fifo(self, task_id: str, profile: str, peak: int, slot: int | None,
                          first: FirstTurn | None) -> int:
        ids = None
        async with self.cond:
            self.admit_q.append(task_id)
            own_peak = peak - self.credit(family_of(profile))
        queued = True
        try:
            while True:
                async with self.cond:
                    if self.admit_q[0] != task_id or self.solo_slot is not None:
                        await self.cond.wait()
                        continue
                    reserved = self.reserved()
                    if self.policy.backfill != "off":
                        self._settle_backfill(reserved)
                    if reserved + own_peak <= self.policy.overcommit * self.pool:
                        rec = self._assign(task_id, profile, peak, slot)
                    elif not any(r.task_id is not None for r in self.recs.values()):
                        # Nothing in flight can free more peak budget. Let the request gate
                        # decide what this task can run on its own.
                        rec = self._assign(task_id, profile, peak, slot)
                        self.solo_slot = rec.slot
                        self.events.emit("kv_admit_solo", task_id=task_id, slot=rec.slot,
                                         projected=reserved + own_peak,
                                         budget=self.policy.overcommit * self.pool)
                    elif first is not None and (candidate := self._backfill_candidate(first, ids, slot)):
                        if ids is None:
                            # Tokenize only a candidate at the FIFO head, outside the accounting lock.
                            rec = None
                        else:
                            rec, need, resume, shared = candidate
                            before = self.resident()
                            rec.family = family_of(profile)
                            await self._refork_locked(rec, first.prefix, shared)
                            if not rec.shared:
                                first = None
                                continue
                            self._assign(task_id, profile, peak, rec.slot)
                            rec.ctx_tokens = rec.shared
                            rec.borrowed = rec.first_pending = True
                            rec.first_booking = need - rec.shared
                            self._set(rec, "ready", tokens=rec.tokens)
                            self._log_backfill(rec, "grant", "peak_budget", resident_before=before,
                                               resume=resume, first_private=rec.first_booking)
                    else:
                        await self.cond.wait()
                        continue
                    if rec is not None:
                        self.admit_q.popleft()
                        queued = False
                        self.cond.notify_all()
                        return rec.slot
                ids = await self._tokenize(first.prompt, "backfill", task_id)
                if ids is None:
                    first = None  # the ordinary admission path remains available
        finally:
            if queued:
                async with self.cond:
                    self.admit_q.remove(task_id)
                    self.cond.notify_all()

    async def admit(self, task_id: str, profile: str, slot: int | None = None,
                    *, first: FirstTurn | None = None) -> int:
        """Admit the FIFO head by peak budget, alone as a fallback, or through backfill."""
        peak = self.projected_peak(profile)
        t0 = time.monotonic()
        if self.policy.admission:
            if self.policy.backfill == "off" or profile not in TOOL_GROWTH:
                first = None
            slot = await self._admit_fifo(task_id, profile, peak, slot, first)
        else:
            async with self.cond:
                slot = self._assign(task_id, profile, peak, slot).slot
                self.cond.notify_all()
        wait = time.monotonic() - t0
        self.stats.admit_wait_s += wait
        if self.policy.admission:
            self.events.emit("admit_wait", task_id=task_id, slot=slot, wait_s=round(wait, 4))
        return slot

    # --- the agent's hooks ------------------------------------------------------------------

    async def before_generate(self, slot: int, prompt: str, n_predict: int, prefix: str | None = None) -> None:
        if n_predict < 0:
            raise ValueError("KV admission requires a finite generation budget")
        rec = self.recs[slot]
        solo = self.solo_slot == slot
        ids = await self._tokenize(prompt, "request", rec.task_id)
        if ids is None:
            raise RuntimeError("could not tokenize prompt for KV admission")
        need = len(ids) + n_predict
        if rec.restore is not None:          # a prefetch started at tool end: let it finish
            await asyncio.gather(rec.restore, return_exceptions=True)
            rec.restore = None
        rec.refork = None
        if not solo and self.policy.fork_prefix and prefix and getattr(self.llm, "cache_prompt", True):
            if rec.tokens == 0 or rec.ctx_tokens == 0:
                await self._fork_prefix(rec, prefix, ids)
            else:
                key = hashlib.sha1(prefix.encode()).hexdigest()[:12]
                shared = self._shared_prefix(key, ids)
                if shared:
                    rec.refork = key, shared
        async with self.cond:
            if rec.shared and (rec.refork is None or rec.prefix_key != rec.refork[0] or rec.shared > rec.refork[1]):
                # A diverging request can replace shared cells with private ones.
                await self._erase(rec)
                self._set(rec, "dropped")
            rec.tool = None
            if self.policy.gate or solo:
                if rec.first_pending:
                    await self._wait_first_turn(rec, need)
                await self._make_room(rec, need)
            if prefix and rec.state == "dropped" and rec.tokens == 0 and self._golden_of(rec) is not None:
                # Its KV was given up while it waited, and the gate sized it without the prefix: fork it again.
                await self._refork_locked(rec, prefix)
                if not rec.shared:           # the fork failed: the request will prefill the prefix itself
                    rec.refork = None
                    if self.policy.gate:
                        await self._make_room(rec, need)
            restore = rec.state == "offloaded" and rec.ctx_tokens <= need
            self.decoding += 1
            first = rec.first_pending
            rec.first_pending = False
            rec.first_booking = 0
            self._set(rec, "active", tokens=max(rec.tokens, need))
            if first:
                self._log_backfill(rec, "dispatch", "first_turn", first_private=self._own_need(rec, need))
            if restore:
                await self._restore(rec, reason="on_demand")
            self.cond.notify_all()

    async def after_generate(self, slot: int, res: Any) -> None:
        rec = self.recs[slot]
        if not res.ok:
            # An interrupted stream can leave the server holding KV for this request.
            await self._erase(rec)
        async with self.cond:
            actual = res.prompt_n + res.cache_n + res.predicted_n
            if res.ok and actual > rec.tokens:
                self.events.emit("kv_reservation_shortfall", task_id=rec.task_id, slot=slot,
                                 reserved=rec.tokens, actual=actual)
                raise RuntimeError(f"slot {slot} used {actual} KV tokens with {rec.tokens} reserved")
            self.decoding -= 1
            if res.ok:
                rec.ctx_tokens = actual
                rec.max_ctx = max(rec.max_ctx, rec.ctx_tokens)
                if res.prompt_n >= 256 and res.prompt_ms > 0:
                    self.prefill_s_per_token += 0.2 * (res.prompt_ms / 1000 / res.prompt_n - self.prefill_s_per_token)
                rec.seq = next(self._seq)
                self._set(rec, "ready", tokens=rec.ctx_tokens)
            else:
                rec.ctx_tokens = 0
                self._set(rec, "dropped")
            self.cond.notify_all()

    async def on_trim(self, slot: int, n_tokens: int) -> None:
        """Selective KV deleted n_tokens from the slot in place."""
        rec = self.recs[slot]
        async with self.cond:
            rec.ctx_tokens = max(0, rec.ctx_tokens - n_tokens)
            if rec.state in RESIDENT and rec.tokens:
                self._set(rec, rec.state, tokens=max(0, rec.tokens - n_tokens))
            self.cond.notify_all()     # the freed room may let a waiting agent proceed

    async def on_tool_start(self, slot: int, true_delay_s: float, *, tool: str | None = None) -> None:
        rec = self.recs[slot]
        async with self.cond:
            rec.gave_up = False
            rec.tool = tool
            self._set(rec, "idle")
            self.cond.notify_all()     # agents waiting at the gate may now take this KV
        lc = self.policy.lifecycle
        if lc == "always":
            async with self.cond:
                await self._give_up(rec, "always")
                self.cond.notify_all()
        elif lc in ("pressure", "fixed_ttl", "oracle"):
            rec.timer = asyncio.create_task(self._tool_timer(rec, true_delay_s))

    async def on_tool_end(self, slot: int) -> None:
        rec = self.recs[slot]
        if rec.timer is not None:
            rec.timer.cancel()
            await asyncio.gather(rec.timer, return_exceptions=True)
            rec.timer = None
        async with self.cond:
            if rec.state == "idle":
                self._set(rec, "ready")
            elif rec.state == "offloaded" and self.policy.prefetch:
                rec.restore = asyncio.create_task(self._prefetch(rec))

    async def release(self, slot: int) -> None:
        """The task finished (or failed or timed out): keep its KV as stale for the next task's prefix reuse."""
        rec = self.recs[slot]
        for t in (rec.timer, rec.restore):
            if t is not None:
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)
        rec.timer = rec.restore = None
        if rec.state == "active":
            await self._erase(rec)
        async with self.cond:
            if rec.state == "active":
                self.decoding -= 1
                self._set(rec, "dropped")
            if rec.max_ctx and rec.profile:
                self.peak_obs.setdefault(rec.profile, deque(maxlen=PEAK_WINDOW)).append(rec.max_ctx)
            self._revoke_first(rec, "released")
            if rec.borrowed:
                rec.borrowed = False
                self._log_backfill(rec, "settle", "released")
            rec.first_pending = False
            rec.tool = None
            if self.solo_slot == slot:
                self.solo_slot = None
            rec.refork = None
            rec.task_id, rec.peak, rec.ctx_tokens = None, 0, 0
            if rec.slot in self.waiters:
                self.waiters.remove(rec.slot)
            self._set(rec, "stale" if rec.tokens else "free")
            self.cond.notify_all()

    # --- internals (callers hold self.cond) -------------------------------------------------

    def _fits(self, rec: SlotRec, need: int) -> bool:
        old = self.own(rec, rec.tokens)
        # The server can still hold the old suffix until it starts the new request.
        return self.resident() - old - rec.first_booking + max(old, self._own_need(rec, need)) <= self.limit

    def _refuse_oversize(self, rec: SlotRec, need: int) -> None:
        if self._never_fits(rec, need, self.limit):
            self.stats.refused += 1
            raise KVBudgetExceeded(f"slot {rec.slot} needs {need} tokens; the pool holds {self.limit} "
                                   f"with {self.golden_tokens()} in golden slots")

    async def _wait_first_turn(self, rec: SlotRec, need: int) -> None:
        """Borrowed first turns wait behind continuations and do not displace live agents."""
        self._refuse_oversize(rec, need)
        if not self.waiters and self._fits(rec, need):
            return
        t0 = time.monotonic()
        self._revoke_first(rec, "continuation_priority")
        while self.waiters or not self._fits(rec, need):
            if not self.waiters:
                victim = self._pick_victim(rec)
                if victim is not None and victim.state == "stale":
                    await self._give_up(victim, "backfill_first")
                    continue
                golden = self._evictable_golden(rec)
                if golden is not None:
                    await self._evict_golden(golden)
                    continue
            await self.cond.wait()
            self._refuse_oversize(rec, need)
        self._record_gate_wait(rec, need, t0, reason="backfill_first")

    def _record_gate_wait(self, rec: SlotRec, need: int, t0: float, *, reason: str = "gate") -> None:
        wait = time.monotonic() - t0
        self.stats.gate_waits += 1
        self.stats.gate_wait_s += wait
        self.events.emit("kv_wait", task_id=rec.task_id, slot=rec.slot, wait_s=round(wait, 4), need=need, reason=reason)

    async def _try_room(self, rec: SlotRec, need: int) -> bool:
        """Room for `need` tokens in `rec` right now, without waiting and without queue jumping:
        give up finished or idle agents' KV only (never another golden slot, never KV of agents
        queued at the gate). Used to prime a golden slot, which is an optimisation: if there is no
        room, the agent simply prefills its prompt in its own slot (callers hold self.cond)."""
        if self.waiters:
            return False
        while self.resident() - self.own(rec, rec.tokens) + self.own(rec, need) > self.limit:
            victim = self._pick_victim(rec)          # stale first, then idle (no waiters: checked above)
            if victim is None or victim.state not in ("stale", "idle"):
                return False
            await self._give_up(victim, "prime")
        return True

    async def _make_room(self, rec: SlotRec, need: int) -> None:
        self._refuse_oversize(rec, need)
        if self._fits(rec, need) and not self.waiters:
            return
        t0 = time.monotonic()
        prev = rec.state
        self.waiters.append(rec.slot)
        self._set(rec, "waiting")
        try:
            while True:
                if self._never_fits(rec, need, self.limit):   # a golden slot appeared while we waited
                    self._set(rec, "ready" if prev != "offloaded" or rec.tokens else prev)
                    self._refuse_oversize(rec, need)
                head = self.waiters[0] == rec.slot
                if head and self._fits(rec, need):
                    break
                if head:
                    borrower = self._borrower()
                    if borrower is not None and borrower.first_booking:
                        self._revoke_first(borrower, "gate")
                        continue
                    victim = self._pick_victim(rec)
                    if victim is not None:
                        await self._give_up(victim, "gate")
                        continue
                    golden = self._evictable_golden(rec)
                    if golden is not None:
                        await self._evict_golden(golden)
                        continue
                await self.cond.wait()
        finally:
            if rec.slot in self.waiters:
                self.waiters.remove(rec.slot)
                self.cond.notify_all()       # the next waiter may now be at the head
        if rec.state == "waiting":
            self._set(rec, "ready" if prev != "offloaded" or rec.tokens else prev)
        self._record_gate_wait(rec, need, t0)

    async def _golden_slot(self, prefix: str) -> tuple[int, int] | None:
        """(golden slot, prefix tokens) for this system prompt, priming a golden slot on first use."""
        key = hashlib.sha1(prefix.encode()).hexdigest()[:12]
        async with self._golden_lock:
            if key in self.golden:
                return self.golden[key]
            if not self.golden_free:
                return None
            ids = await self._tokenize(prefix, "prefix")
            if ids is None:
                self.stats.prime_skipped += 1
                return None
            need = len(ids) + 1
            async with self.cond:
                # The pool may be full (e.g. this golden slot was evicted earlier): make room through
                # the gate like any request, giving up finished or idle agents' KV and golden slots
                # nobody shares. A shared copy saves more than it costs. If it can never fit, skip
                # sharing: the agent then prefills the prompt in its own slot.
                g = self.golden_free[0]
                grec = self.recs[g]
                # Never evict another golden slot or wait to prime this one: two prompts would keep
                # evicting each other (each re-prime is a full prefill), and a waiting primer would
                # block the gate. Without room, skip sharing for this request.
                if not await self._try_room(grec, need):
                    self.stats.prime_skipped += 1
                    return None
                self.golden_free.pop(0)
                self._priming.add(g)
                grec.prefix_key = key
                self._set(grec, "golden", tokens=need)
            try:
                res = await self.llm.generate(prefix, 1, [], g)
                n = res.prompt_n + res.cache_n
                if res.ok and n == len(ids) and res.predicted_n <= 1:
                    async with self.cond:
                        self._priming.discard(g)
                        self._set(grec, "golden", tokens=n + res.predicted_n)
                        self.golden[key] = (g, n)
                        self.golden_ids[key] = ids
                        self.cond.notify_all()
                    return g, n
            except (Exception, asyncio.CancelledError):
                await self._discard_prime(grec)
                raise
            await self._discard_prime(grec)
            self.stats.fork_failures += 1
            return None

    async def _discard_prime(self, rec: SlotRec) -> None:
        await self._erase(rec)
        async with self.cond:
            self._priming.discard(rec.slot)
            self._set(rec, "reserved")
            self.golden_free.append(rec.slot)
            self.cond.notify_all()

    async def _fork_prefix(self, rec: SlotRec, prefix: str, ids: tuple[int, ...] | None = None) -> None:
        got = await self._golden_slot(prefix)
        if got is None:
            return
        g, n = got
        key = self.recs[g].prefix_key
        if ids is not None:
            n = self._shared_prefix(key, ids)
        if not n:
            return
        if rec.shared and rec.prefix_key == key and rec.shared <= n:
            rec.refork = key, n
            return
        # The gate must not evict the golden slot until this fork is in the books, so the fork ends only
        # once the accounting below runs under the lock. Otherwise every slot holding the copied cells
        # would count them as its own and the books would exceed the pool.
        self._forking[key] = self._forking.get(key, 0) + 1
        forking = True
        try:
            r = await self.llm.slot_fork(rec.slot, g, n)
            self.events.emit("slot_op", task_id=rec.task_id, **r.to_dict())
            self.stats.slot_ops["fork"] = self.stats.slot_ops.get("fork", 0) + 1
            async with self.cond:
                self._forking[key] -= 1
                forking = False
                self._account_fork(rec, r, key, n)
        finally:
            if forking:
                self._forking[key] -= 1

    async def _refork_locked(self, rec: SlotRec, prefix: str, shared: int | None = None) -> None:
        """The slot's KV was given up while its request waited at the gate (callers hold self.cond): take
        the shared prefix again from the golden slot before the request goes out. Otherwise the request
        prefills the whole prompt, system prompt included, and the agent keeps its own copy of the prefix
        for the rest of its task while admission still credits it as shared. The fork is one control call
        (~4 ms) made under the lock, like the erase calls of the gate."""
        key = hashlib.sha1(prefix.encode()).hexdigest()[:12]
        got = self.golden.get(key)
        if got is None or self.recs[got[0]].state != "golden":
            return
        g, n = got
        if shared is not None:
            n = shared
        elif rec.refork is not None and rec.refork[0] == key:
            n = rec.refork[1]
        r = await self.llm.slot_fork(rec.slot, g, n)
        self.events.emit("slot_op", task_id=rec.task_id, **r.to_dict())
        self.stats.slot_ops["fork"] = self.stats.slot_ops.get("fork", 0) + 1
        self._account_fork(rec, r, key, n)

    def _account_fork(self, rec: SlotRec, r: Any, key: str, n: int) -> None:
        """Book a finished fork (callers hold self.cond)."""
        if r.ok:
            self.stats.forks += 1
            self.stats.forked_tokens += n
            if key in self.golden:
                self.family_prefix[rec.family] = min(n, self.family_prefix.get(rec.family, n))
                self.golden_family[key] = rec.family
                rec.shared, rec.prefix_key = n, key
                rec.refork = key, n
            else:   # the golden slot is gone (safety net; the gate no longer evicts it mid-fork)
                rec.shared, rec.prefix_key = 0, ""
            # whatever the slot held before is gone; it now holds exactly the shared prefix
            self._set(rec, rec.state if rec.state in RESIDENT else "ready", tokens=n)
            if rec.ctx_tokens == 0:
                rec.ctx_tokens = n
        else:
            self.stats.fork_failures += 1
        self.cond.notify_all()

    def _pick_victim(self, asker: SlotRec) -> SlotRec | None:
        """Reclaim stale KV, then an idle borrower's KV, then other idle or queued KV."""
        cands = [r for r in self.recs.values() if r is not asker and r.tokens > 0]
        stale = [r for r in cands if r.state == "stale"]
        if stale:
            return max(stale, key=lambda r: r.seq)
        borrower = self._borrower() if self.policy.backfill != "off" else None
        if borrower in cands and borrower.state in ("idle", "waiting") and self.own(borrower, borrower.tokens):
            return borrower
        idle = [r for r in cands if r.state == "idle"]
        if idle:
            return min(idle, key=lambda r: (self.give_up_cost(r.tokens), -r.seq))
        queued = [self.recs[s] for s in reversed(self.waiters) if s != asker.slot and self.recs[s].tokens > 0]
        return queued[0] if queued else None

    async def _give_up(self, rec: SlotRec, reason: str) -> None:
        if rec.tokens == 0 or rec.state not in ("idle", "waiting", "stale", "ready"):
            return
        reclaimed = self.own(rec, rec.tokens)
        if rec.state == "stale":
            await self._erase(rec)
            self._set(rec, "free")
            kind = "stale"
        elif self.policy.give_up == "offload" and rec.state == "idle":
            r = await self._slot_op("save", rec)
            await self._erase(rec)
            if r.ok:
                self._set(rec, "offloaded")
                kind = "offload"
            else:
                self._set(rec, "dropped")
                kind = "drop"
        else:
            await self._erase(rec)
            self._set(rec, "dropped")
            kind = "drop"
        rec.gave_up = True
        key = f"{reason}:{kind}"
        self.stats.give_ups[key] = self.stats.give_ups.get(key, 0) + 1
        if rec.borrowed and kind == "drop":
            self._log_backfill(rec, "evict", reason, reclaimed=reclaimed)

    async def _erase(self, rec: SlotRec) -> None:
        result = await self._slot_op("erase", rec)
        if not result.ok:
            raise RuntimeError(f"slot {rec.slot} erase failed: {result.error}")

    async def _restore(self, rec: SlotRec, reason: str) -> bool:
        r = await self._slot_op("restore", rec)
        if not r.ok:
            await self._erase(rec)
        if reason == "prefetch" and r.ok:
            self.stats.restores_prefetched += 1
        return r.ok

    async def _prefetch(self, rec: SlotRec) -> None:
        """Restore offloaded KV as soon as the tool returns, if it fits without evicting anyone."""
        async with self.cond:
            if rec.state != "offloaded" or self.waiters:
                return
            if self.resident() + rec.ctx_tokens > (1 - self.policy.margin) * self.pool:
                return
            self._set(rec, "ready", tokens=rec.ctx_tokens)
            try:
                if not await self._restore(rec, "prefetch"):
                    self._set(rec, "dropped")
            except asyncio.CancelledError:
                await self._erase(rec)
                self._set(rec, "dropped")
                self.cond.notify_all()
                raise
            self.cond.notify_all()

    async def _slot_op(self, op: str, rec: SlotRec) -> Any:
        fname = f"kvm_slot{rec.slot}.bin"
        if op == "save":
            r = await self.llm.slot_save(rec.slot, fname)
        elif op == "restore":
            r = await self.llm.slot_restore(rec.slot, fname)
        else:
            r = await self.llm.slot_erase(rec.slot)
        self.stats.slot_ops[op] = self.stats.slot_ops.get(op, 0) + 1
        self.stats.slot_op_ms += r.wall_ms
        if not r.ok:
            self.stats.slot_op_failures += 1
        self.events.emit("slot_op", task_id=rec.task_id, **r.to_dict())
        return r

    async def _tool_timer(self, rec: SlotRec, true_delay_s: float) -> None:
        """Runs while the owner is in a tool call; gives the KV up when its costs say so."""
        lc, p = self.policy.lifecycle, self.policy
        rent = 0.0
        t_last = t0 = time.monotonic()
        while True:
            await asyncio.sleep(TICK_S if lc != "fixed_ttl" else p.ttl_s)
            async with self.cond:
                if rec.state != "idle" or rec.gave_up:
                    return
                now = time.monotonic()
                dt, t_last = now - t_last, now
                s = rec.tokens
                fire = None
                if lc == "fixed_ttl" and now - t0 >= p.ttl_s:
                    fire = "ttl"
                elif lc == "oracle":
                    if self.under_pressure() and s * max(0.0, true_delay_s - (now - t0)) >= self.give_up_cost(s):
                        fire = "oracle"
                elif lc == "pressure" and self.under_pressure():
                    rent += s * dt
                    if rent >= self.give_up_cost(s):
                        fire = "rent"
                if fire:
                    await self._give_up(rec, fire)
                    self.cond.notify_all()
                    return

    def summary(self) -> dict[str, Any]:
        s = self.stats
        return {"give_ups": s.give_ups, "gate_waits": s.gate_waits, "gate_wait_s": round(s.gate_wait_s, 3),
                "admit_wait_s": round(s.admit_wait_s, 3), "slot_ops": s.slot_ops,
                "slot_op_failures": s.slot_op_failures, "slot_op_ms": round(s.slot_op_ms, 1),
                "restores_prefetched": s.restores_prefetched, "peak_resident_tokens": s.peak_resident,
                "forks": s.forks, "fork_failures": s.fork_failures, "forked_tokens": s.forked_tokens, "refused": s.refused, "prime_skipped": s.prime_skipped,
                "backfill": s.backfill,
                "golden_slots": {k: v[0] for k, v in self.golden.items()},
                "pool_tokens": self.pool, "policy": self.policy.__dict__}
