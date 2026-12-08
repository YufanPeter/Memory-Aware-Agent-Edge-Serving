"""Events -> Prometheus-style series. Pure: no prometheus_client dependency.

`MetricsModel` turns the event stream into counter / gauge / histogram updates
on a `MetricStore`. The store is rendered either live (prom.py, scraped by
Prometheus) or as timestamped OpenMetrics for backfilling a replayed run
(`OpenMetricsRecorder`). Every series carries the run's constant labels
`run`, `experiment` and `policy`.
"""
from __future__ import annotations

import math
import re
import threading
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Iterable

from agentserve.observability.base import ExportContext

COUNTER, GAUGE, HIST = "counter", "gauge", "histogram"

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600)
TOKEN_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)

# name (counters without _total) -> (type, help, label names, default buckets)
CATALOG: dict[str, tuple[str, str, tuple[str, ...], tuple[float, ...] | None]] = {
    "agentserve_tasks_arrived": (COUNTER, "Agent tasks that arrived", ("mix",), None),
    "agentserve_tasks_finished": (COUNTER, "Agent tasks that ended; outcome=finished|failed", ("mix", "status", "outcome"), None),
    "agentserve_requests": (COUNTER, "LLM requests (agent steps) completed", ("status",), None),
    "agentserve_chunks": (COUNTER, "Backend dispatches (chunks) completed", ("status",), None),
    "agentserve_prompt_tokens": (COUNTER, "Prompt tokens of completed requests", (), None),
    "agentserve_cached_tokens": (COUNTER, "Prompt tokens served from the prefix cache", (), None),
    "agentserve_completion_tokens": (COUNTER, "Generated tokens", (), None),
    "agentserve_prefill_tokens": (COUNTER, "Prompt tokens actually prefilled by the backend, incl. recomputation", (), None),
    "agentserve_recompute_tokens": (COUNTER, "Prompt tokens re-prefilled in continuation chunks (KV lost while preempted)", (), None),
    "agentserve_reuse_miss_tokens": (COUNTER, "Agent context tokens whose KV was lost between steps", (), None),
    "agentserve_preemptions": (COUNTER, "Times a request lost its turn at a chunk boundary", (), None),
    "agentserve_ctx_overflows": (COUNTER, "Requests failed by KV/context overflow", (), None),
    "agentserve_kv_evictions": (COUNTER, "Slot KV evictions by the retention policy", ("mode", "reason"), None),
    "agentserve_kv_evicted_tokens": (COUNTER, "KV tokens evicted", ("mode",), None),
    "agentserve_kv_restores": (COUNTER, "Swapped-out KV restored into a slot", ("ok",), None),
    "agentserve_slot_op_errors": (COUNTER, "Failed slot save/erase/restore operations", ("op",), None),
    "agentserve_slot_op_seconds": (COUNTER, "Time spent in slot save/erase/restore", ("op",), None),
    "agentserve_tool_calls": (COUNTER, "Tool calls", ("tool", "status"), None),
    "agentserve_task_latency_seconds": (HIST, "Agent task latency, arrival to done", ("mix", "outcome"), LATENCY_BUCKETS),
    "agentserve_task_admission_wait_seconds": (HIST, "Wait for task admission", (), LATENCY_BUCKETS),
    "agentserve_request_queue_wait_seconds": (HIST, "LLM request wait from enqueue to first dispatch", (), LATENCY_BUCKETS),
    "agentserve_request_ttft_seconds": (HIST, "Time to first token, from dispatch", (), LATENCY_BUCKETS),
    "agentserve_request_latency_seconds": (HIST, "LLM request latency, enqueue to done", (), LATENCY_BUCKETS),
    "agentserve_chunk_exec_seconds": (HIST, "Backend execution time per dispatch", (), LATENCY_BUCKETS),
    "agentserve_preempt_wait_seconds": (HIST, "Pause after being preempted", (), LATENCY_BUCKETS),
    "agentserve_tool_duration_seconds": (HIST, "Tool call duration incl. injected latency", ("tool",), LATENCY_BUCKETS),
    "agentserve_request_prompt_tokens": (HIST, "Prompt size per request", (), TOKEN_BUCKETS),
    "agentserve_kv_budget_tokens": (GAUGE, "KV pool size reported by the backend", (), None),
    "agentserve_kv_admission_limit_tokens": (GAUGE, "Projected-KV admission limit (mem_aware: (1-headroom)*budget)", (), None),
    "agentserve_task_state": (GAUGE, "Current state of an agent task (see TASK_STATES)", ("task_id", "trace_id", "mix"), None),
    "agentserve_task_step": (GAUGE, "Current agent step of a task", ("task_id",), None),
    "agentserve_tasks_in_state": (GAUGE, "Agent tasks per state", ("state",), None),
    "agentserve_slot_state": (GAUGE, "Backend slot state: 0 free, 1 stale KV, 2 retained idle, 3 active", ("slot",), None),
    "agentserve_slot_kv_tokens": (GAUGE, "KV tokens held by a slot (scheduler account)", ("slot",), None),
    "agentserve_slot_owner": (GAUGE, "1 for the agent task whose KV a slot holds, 0 for its former owners", ("slot", "task_id", "trace_id"), None),
    "agentserve_swapped_kv_tokens": (GAUGE, "KV tokens saved out of the pool (swap retention)", (), None),
    "agentserve_run_start_timestamp_seconds": (GAUGE, "Unix time of the run's t=0", (), None),
}

# Gantt state of each agent; values are what agentserve_task_state reports.
TASK_STATES = {"admission": 1, "queued": 2, "running": 3, "paused": 4, "tool": 5, "thinking": 6, "done": 7}
SLOT_STATES = {"free": 0, "stale": 1, "retained": 2, "active": 3}
FINISHED = ("ok", "max_steps")

_NAME_RE = re.compile(r"[^a-zA-Z0-9_]")


def fmt_float(v: float) -> str:
    """Same formatting as prometheus_client (Go style), used for `le` labels."""
    if v == math.inf:
        return "+Inf"
    if v == -math.inf:
        return "-Inf"
    if math.isnan(v):
        return "NaN"
    s = repr(float(v))
    dot = s.find(".")
    if v > 0 and dot > 6:
        mantissa = f"{s[0]}.{s[1:dot]}{s[dot + 1:]}".rstrip("0.")
        return f"{mantissa}e+0{dot - 1}"
    return s


@dataclass
class Hist:
    bounds: tuple[float, ...]
    counts: list[int] = field(default_factory=list)
    sum: float = 0.0
    count: int = 0
    exemplars: dict[int, tuple[dict[str, str], float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.counts = [0] * (len(self.bounds) + 1)

    def observe(self, v: float, exemplar: dict[str, str] | None, ts: float) -> None:
        i = bisect_left(self.bounds, v)
        self.counts[i] += 1
        self.sum += v
        self.count += 1
        if exemplar:
            self.exemplars[i] = (exemplar, v, ts)

    def cumulative(self) -> list[tuple[str, int]]:
        out, acc = [], 0
        for b, c in zip((*self.bounds, math.inf), self.counts):
            acc += c
            out.append((fmt_float(b), acc))
        return out


class MetricStore:
    """Thread-safe current values (the live HTTP server reads from another thread)."""

    def __init__(self, const: dict[str, str], extra_buckets: dict[str, Iterable[float]] | None = None) -> None:
        self.const = const
        self.lock = threading.Lock()
        self.meta: dict[str, tuple[str, str, tuple[str, ...], tuple[float, ...] | None]] = {}
        self.data: dict[str, dict[tuple[str, ...], Any]] = {}
        self.extra_buckets = {k.removesuffix("_bucket"): tuple(v) for k, v in (extra_buckets or {}).items()}
        for name, m in CATALOG.items():
            self.declare(name, *m)

    def declare(self, name: str, typ: str, help_: str, labels: tuple[str, ...] = (),
                buckets: tuple[float, ...] | None = None) -> None:
        if name in self.meta:
            return
        if typ == HIST:
            buckets = tuple(sorted(set(buckets or LATENCY_BUCKETS) | set(self.extra_buckets.get(name, ()))))
        self.meta[name] = (typ, help_, labels, buckets)
        self.data[name] = {}

    def _key(self, name: str, labels: dict[str, Any]) -> tuple[str, ...]:
        return tuple("" if labels.get(n) is None else str(labels[n]) for n in self.meta[name][2])

    def inc(self, name: str, v: float = 1.0, **labels: Any) -> None:
        with self.lock:
            d = self.data[name]
            k = self._key(name, labels)
            d[k] = d.get(k, 0.0) + v

    def set(self, name: str, v: float, **labels: Any) -> None:
        with self.lock:
            self.data[name][self._key(name, labels)] = float(v)

    def observe(self, name: str, v: float, exemplar: dict[str, str] | None = None, ts: float = 0.0,
                **labels: Any) -> None:
        with self.lock:
            d = self.data[name]
            k = self._key(name, labels)
            if k not in d:
                d[k] = Hist(self.meta[name][3])
            d[k].observe(float(v), exemplar, ts)

    def get(self, name: str, **match: Any) -> float:
        """Sum of a counter/gauge (or histogram count) over series matching labels."""
        name = name.removesuffix("_total")
        with self.lock:
            idx = {n: i for i, n in enumerate(self.meta[name][2])}
            tot = 0.0
            for k, v in self.data[name].items():
                if all(_match(k[idx[n]], want) for n, want in match.items()):
                    tot += v.count if isinstance(v, Hist) else v
            return tot

    def hist_le(self, name: str, le: float, **match: Any) -> tuple[float, float]:
        """(observations <= le, total observations) over matching histogram series."""
        with self.lock:
            idx = {n: i for i, n in enumerate(self.meta[name][2])}
            good = tot = 0
            for k, h in self.data[name].items():
                if all(_match(k[idx[n]], want) for n, want in match.items()):
                    good += sum(c for b, c in zip((*h.bounds, math.inf), h.counts) if b <= le)
                    tot += h.count
            return good, tot

    def snapshot(self) -> list[tuple[str, str, str, tuple[str, ...], list[tuple[tuple[str, ...], Any]]]]:
        """[(name, type, help, label names, [(label values, value | Hist copy)])]"""
        with self.lock:
            out = []
            for name, (typ, help_, labels, _) in self.meta.items():
                items = []
                for k, v in self.data[name].items():
                    if isinstance(v, Hist):
                        h = Hist(v.bounds)
                        h.counts, h.sum, h.count, h.exemplars = list(v.counts), v.sum, v.count, dict(v.exemplars)
                        v = h
                    items.append((k, v))
                out.append((name, typ, help_, labels, items))
            return out


def _match(value: str, want: Any) -> bool:
    if isinstance(want, (list, tuple, set)):
        return value in {str(w) for w in want}
    return value == str(want)


class MetricsModel:
    """Applies events of one run to a MetricStore."""

    def __init__(self, store: MetricStore, ctx: ExportContext) -> None:
        self.s, self.ctx = store, ctx
        self.mix: dict[str, str] = {}
        self.state: dict[str, str] = {}
        self.slot_owner: dict[str, str | None] = {}
        self.tool_t0: dict[str, float] = {}
        caps, sched = ctx.caps or {}, ctx.scheduler or {}
        s = self.s
        s.set("agentserve_run_start_timestamp_seconds", ctx.wall_t0)
        if caps.get("kv_budget_tokens"):
            budget = float(caps["kv_budget_tokens"])
            s.set("agentserve_kv_budget_tokens", budget)
            if sched.get("type") == "mem_aware":
                s.set("agentserve_kv_admission_limit_tokens", (1 - float(sched.get("headroom", 0.1))) * budget)
        for name in ("agentserve_prompt_tokens", "agentserve_cached_tokens", "agentserve_completion_tokens",
                     "agentserve_prefill_tokens", "agentserve_recompute_tokens", "agentserve_reuse_miss_tokens",
                     "agentserve_preemptions", "agentserve_ctx_overflows"):
            s.inc(name, 0.0)  # baseline sample so rate()/increase() see the first increment
        s.inc("agentserve_requests", 0.0, status="ok")
        for st in TASK_STATES:
            s.set("agentserve_tasks_in_state", 0, state=st)

    def _trace(self, task_id: str) -> str:
        return self.ctx.trace_id(task_id)

    def _ex(self, task_id: str | None) -> dict[str, str] | None:
        return {"trace_id": self._trace(task_id)} if task_id else None

    def _to(self, task_id: str, state: str) -> None:
        old = self.state.get(task_id)
        if old == state:
            return
        self.state[task_id] = state
        if old is not None:
            self.s.inc("agentserve_tasks_in_state", -1, state=old)
        self.s.inc("agentserve_tasks_in_state", 1, state=state)
        self.s.set("agentserve_task_state", TASK_STATES[state], task_id=task_id, trace_id=self._trace(task_id),
                   mix=self.mix.get(task_id))

    def feed(self, t: float, kind: str, f: dict[str, Any]) -> None:
        s, ts = self.s, self.ctx.wall(t)
        tid = f.get("task_id")
        if kind == "task_arrive":
            self.mix[tid] = f.get("mix") or ""
            s.inc("agentserve_tasks_arrived", mix=self.mix[tid])
            s.inc("agentserve_tasks_finished", 0.0, mix=self.mix[tid], status="ok", outcome="finished")
            self._to(tid, "admission")
        elif kind == "task_start":
            s.observe("agentserve_task_admission_wait_seconds", f.get("admission_wait") or 0.0, self._ex(tid), ts)
            self._to(tid, "thinking")
        elif kind == "request_enqueue":
            s.set("agentserve_task_step", f.get("step") or 0, task_id=tid)
            self._to(tid, "queued")
        elif kind in ("request_dispatch", "request_resume"):
            self._to(tid, "running")
        elif kind == "chunk_done":
            st = f.get("status") or "?"
            s.inc("agentserve_chunks", status=st)
            s.observe("agentserve_chunk_exec_seconds", f.get("exec_s") or 0.0, self._ex(tid), ts)
            if st == "ok":
                s.inc("agentserve_prefill_tokens",
                      max(0, int(f.get("prompt_tokens") or 0) - int(f.get("cached_tokens") or 0)))
            self._to(tid, "paused")  # request_done follows immediately if this was the last chunk
        elif kind == "request_done":
            self._request_done(f, tid, ts)
            self._to(tid, "thinking")
        elif kind == "tool_start":
            self.tool_t0[tid] = t
            self._to(tid, "tool")
        elif kind == "tool_end":
            s.inc("agentserve_tool_calls", tool=f.get("tool"), status=f.get("status"))
            if (t0 := self.tool_t0.pop(tid, None)) is not None:
                s.observe("agentserve_tool_duration_seconds", t - t0, self._ex(tid), ts, tool=f.get("tool"))
            self._to(tid, "thinking")
        elif kind == "slot_evict":
            mode = f.get("mode") or "?"
            s.inc("agentserve_kv_evictions", mode=mode, reason=f.get("reason"))
            s.inc("agentserve_kv_evicted_tokens", float(f.get("tokens") or 0), mode=mode)
            s.inc("agentserve_slot_op_seconds", float(f.get("ms") or 0) / 1e3, op=mode)
        elif kind == "slot_restore":
            s.inc("agentserve_kv_restores", ok=str(bool(f.get("ok"))).lower())
            s.inc("agentserve_slot_op_seconds", float(f.get("ms") or 0) / 1e3, op="restore")
        elif kind == "slot_op_error":
            s.inc("agentserve_slot_op_errors", op=f.get("op"))
        elif kind == "task_done":
            status = f.get("status") or "?"
            outcome = "finished" if status in FINISHED else "failed"
            mix = self.mix.get(tid, "")
            s.inc("agentserve_tasks_finished", mix=mix, status=status, outcome=outcome)
            if f.get("latency") is not None:
                s.observe("agentserve_task_latency_seconds", f["latency"], self._ex(tid), ts, mix=mix, outcome=outcome)
            self._to(tid, "done")
        elif kind == "monitor":
            self._monitor(f)

    def _request_done(self, f: dict[str, Any], tid: str, ts: float) -> None:
        s, ex = self.s, self._ex(tid)
        status = f.get("status") or "?"
        s.inc("agentserve_requests", status=status)
        if status == "ctx_overflow":
            s.inc("agentserve_ctx_overflows")
        for col, name in (("prompt_tokens", "agentserve_prompt_tokens"), ("cached_tokens", "agentserve_cached_tokens"),
                          ("completion_tokens", "agentserve_completion_tokens"),
                          ("recompute_tokens", "agentserve_recompute_tokens"),
                          ("reuse_miss_tokens", "agentserve_reuse_miss_tokens"),
                          ("preemptions", "agentserve_preemptions")):
            if f.get(col):
                s.inc(name, float(f[col]))
        t_enq, t_disp, t_done = f.get("t_enqueue"), f.get("t_dispatch"), f.get("t_done")
        if t_enq is not None and t_disp is not None:
            s.observe("agentserve_request_queue_wait_seconds", max(0.0, t_disp - t_enq), ex, ts)
        if t_enq is not None and t_done is not None:
            s.observe("agentserve_request_latency_seconds", max(0.0, t_done - t_enq), ex, ts)
        if f.get("t_first_token") is not None and f.get("t_send") is not None:
            s.observe("agentserve_request_ttft_seconds", max(0.0, f["t_first_token"] - f["t_send"]), ex, ts)
        if f.get("prompt_tokens"):
            s.observe("agentserve_request_prompt_tokens", f["prompt_tokens"], ex, ts)
        if f.get("preempt_wait"):
            s.observe("agentserve_preempt_wait_seconds", f["preempt_wait"], ex, ts)

    def _monitor(self, f: dict[str, Any]) -> None:
        src = _NAME_RE.sub("_", str(f.get("source") or "monitor"))
        if src == "occupancy":
            self._occupancy(f)
            return
        for k, v in f.items():
            if k == "source" or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                continue
            field_ = _NAME_RE.sub("_", k)
            if field_.endswith("_total"):  # cumulative counter reported by the runtime
                name = f"agentserve_{src}_{field_.removesuffix('_total')}"
                self.s.declare(name, COUNTER, f"{src} monitor: {k}")
            else:
                name = f"agentserve_{src}_{field_}"
                self.s.declare(name, GAUGE, f"{src} monitor: {k}")
            self.s.set(name, v)

    def _occupancy(self, f: dict[str, Any]) -> None:
        s = self.s
        for sl in f.get("slots") or []:
            sid = str(sl.get("slot"))
            owner, tokens = sl.get("owner"), int(sl.get("tokens") or 0)
            state = ("active" if sl.get("active") else "retained") if owner else ("stale" if tokens else "free")
            s.set("agentserve_slot_state", SLOT_STATES[state], slot=sid)
            s.set("agentserve_slot_kv_tokens", tokens, slot=sid)
            if self.slot_owner.get(sid, "?") != owner:
                # Old owner goes to 0 rather than disappearing, so backfilled data (no staleness
                # markers) cannot show two owners for one slot; dashboards filter `== 1`.
                if old := self.slot_owner.get(sid):
                    s.set("agentserve_slot_owner", 0, slot=sid, task_id=old, trace_id=self._trace(old))
                if owner:
                    s.set("agentserve_slot_owner", 1, slot=sid, task_id=owner, trace_id=self._trace(owner))
                self.slot_owner[sid] = owner
        if "swapped_tokens" in f:
            s.set("agentserve_swapped_kv_tokens", f["swapped_tokens"])
