"""Events -> span operations. Pure: no OpenTelemetry dependency, run-relative times.

One agent task is one trace:

  agent.task                [task_arrive -> task_done]
   ├ admission.wait         [task_arrive -> task_start]
   ├ llm.request            [enqueue -> done]           one per agent step
   │  ├ scheduler.queue     [enqueue -> first dispatch]
   │  ├ llm.chunk           [chunk start -> chunk_done]  one per dispatch (quantum)
   │  └ scheduler.preempted [paused -> resumed]          when another request ran meanwhile
   ├ tool.<name>            [tool_start -> tool_end]
   └ events on agent.task: kv.evict / kv.restore / kv.slot_op_error for this task's KV

The root is opened at task_arrive and children are emitted as soon as they
complete, so a live trace shows the finished steps of a task still running.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FAILED_TASK = ("llm_error", "timeout", "error")


@dataclass
class SpanOp:
    op: str                          # open | close | span | event
    key: str                         # span key (root key == task id)
    task_id: str
    name: str = ""
    parent: str | None = None        # parent span key (None = trace root)
    start: float = 0.0
    end: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


class TraceBuilder:
    def __init__(self, run_id: str = "", policy: str = "") -> None:
        self.run_id, self.policy = run_id, policy
        self.open_roots: dict[str, float] = {}
        self._chunks: dict[str, list[dict[str, Any]]] = {}
        self._resumes: dict[str, list[tuple[float, float]]] = {}
        self._tools: dict[str, tuple[float, dict[str, Any]]] = {}

    def _ensure_root(self, task_id: str, t: float, ops: list[SpanOp], **attrs: Any) -> None:
        if task_id in self.open_roots:
            return
        self.open_roots[task_id] = t
        ops.append(SpanOp("open", task_id, task_id, name="agent.task", start=t, attrs=_clean({
            "task.id": task_id, "run.id": self.run_id, "scheduler.policy": self.policy, **attrs})))

    def feed(self, t: float, kind: str, f: dict[str, Any]) -> list[SpanOp]:
        ops: list[SpanOp] = []
        tid = f.get("task_id") or f.get("owner")
        if kind == "task_arrive":
            self._ensure_root(tid, t, ops, **{"task.mix": f.get("mix")})
        elif kind == "task_start":
            self._ensure_root(tid, t, ops)
            wait = float(f.get("admission_wait") or 0.0)
            ops.append(SpanOp("span", f"{tid}/admission", tid, "admission.wait", tid,
                              max(self.open_roots[tid], t - wait), t))
        elif kind == "chunk_done":
            self._chunks.setdefault(f["request_id"], []).append({"t": t, **f})
        elif kind == "request_resume":
            self._resumes.setdefault(f["request_id"], []).append((t, float(f.get("wait") or 0.0)))
        elif kind == "request_done":
            self._ensure_root(tid, f.get("t_enqueue", t), ops)
            ops.extend(self._request(t, f))
        elif kind == "tool_start":
            self._tools[tid] = (t, f)
        elif kind == "tool_end":
            if (st := self._tools.pop(tid, None)) is not None:
                t0, f0 = st
                err = None if f.get("status") == "ok" else str(f.get("status"))
                ops.append(SpanOp("span", f"{tid}/tool/{f.get('step')}", tid, f"tool.{f.get('tool')}", tid, t0, t,
                                  _clean({"tool.name": f.get("tool"), "agent.step": f.get("step"),
                                          "tool.status": f.get("status"), "tool.injected_delay_s": f0.get("delay"),
                                          "tool.observation_len": f.get("obs_len")}), err))
        elif kind in ("slot_evict", "slot_restore", "slot_op_error"):
            if tid in self.open_roots:
                name = {"slot_evict": "kv.evict", "slot_restore": "kv.restore"}.get(kind, "kv.slot_op_error")
                attrs = {k: v for k, v in f.items() if k != "owner" and isinstance(v, (int, float, str, bool))}
                ops.append(SpanOp("event", tid, tid, name, start=t, attrs=attrs))
        elif kind == "task_done":
            self._ensure_root(tid, t, ops)
            self.open_roots.pop(tid, None)
            self._tools.pop(tid, None)
            status = f.get("status")
            scores = f.get("scores") or {}
            ops.append(SpanOp("close", tid, tid, end=t, attrs=_clean({
                "task.status": status, "task.latency_s": f.get("latency"),
                **{f"task.score.{k}": v for k, v in scores.items() if isinstance(v, (int, float))}}),
                error=status if status in FAILED_TASK else None))
        return ops

    def _request(self, t: float, f: dict[str, Any]) -> list[SpanOp]:
        rid, tid = f["request_id"], f["task_id"]
        key = f"{tid}/req/{rid}"
        chunks = self._chunks.pop(rid, [])
        # Field times and event times come from separate clock reads; clamp children
        # into the request span so the tree nests exactly.
        t_enq = max(float(f.get("t_enqueue") or t), self.open_roots.get(tid, 0.0))
        t_done = max(float(f.get("t_done") or t), *(c["t"] for c in chunks), t_enq)
        t_disp = min(max(float(f.get("t_dispatch") or t_enq), t_enq), t_done)
        ttft = f["t_first_token"] - f["t_send"] if f.get("t_first_token") and f.get("t_send") else None
        err = None if f.get("status") == "ok" else f"{f.get('status')}: {f.get('error')}"
        ops = [SpanOp("span", key, tid, "llm.request", tid, t_enq, t_done, _clean({
            "gen_ai.operation.name": "chat", "agent.step": f.get("step"), "request.id": rid,
            "request.status": f.get("status"), "gen_ai.response.finish_reasons": f.get("finish_reason"),
            "gen_ai.usage.input_tokens": f.get("prompt_tokens"), "gen_ai.usage.output_tokens": f.get("completion_tokens"),
            "llm.cached_tokens": f.get("cached_tokens"), "llm.reuse_miss_tokens": f.get("reuse_miss_tokens"),
            "llm.ttft_s": ttft, "llm.queue_wait_s": t_disp - t_enq, "llm.n_chunks": f.get("n_chunks"),
            "llm.preemptions": f.get("preemptions"), "llm.preempt_wait_s": f.get("preempt_wait"),
            "llm.recompute_tokens": f.get("recompute_tokens"), "llm.slot": f.get("slot"),
            "llm.max_tokens": f.get("max_tokens")}), err)]
        if t_disp > t_enq:
            ops.append(SpanOp("span", f"{key}/queue", tid, "scheduler.queue", key, t_enq, t_disp))
        for c in chunks:
            exec_s = float(c.get("exec_s") or 0.0)
            prefill = max(0, int(c.get("prompt_tokens") or 0) - int(c.get("cached_tokens") or 0))
            ops.append(SpanOp("span", f"{key}/chunk/{c.get('chunk')}", tid, "llm.chunk", key,
                              max(t_enq, c["t"] - exec_s), c["t"],
                              _clean({"chunk.index": c.get("chunk"), "llm.slot": c.get("slot"),
                                      "llm.prompt_tokens": c.get("prompt_tokens"), "llm.cached_tokens": c.get("cached_tokens"),
                                      "llm.prefill_tokens": prefill, "llm.completion_tokens": c.get("completion_tokens"),
                                      "gen_ai.response.finish_reasons": c.get("finish_reason")}),
                              None if c.get("status") == "ok" else str(c.get("status"))))
        for i, (tr, wait) in enumerate(self._resumes.pop(rid, [])):
            ops.append(SpanOp("span", f"{key}/preempt/{i}", tid, "scheduler.preempted", key, max(t_enq, tr - wait), tr,
                              {"preempt.wait_s": wait}))
        return ops

    def unfinished(self, t: float) -> list[SpanOp]:
        """Close roots of tasks still open when the run ends."""
        ops = [SpanOp("close", tid, tid, end=t, attrs={"task.status": "unfinished"}, error="unfinished")
               for tid in self.open_roots]
        self.open_roots.clear()
        return ops
