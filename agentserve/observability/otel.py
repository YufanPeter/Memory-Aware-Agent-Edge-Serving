"""OpenTelemetry trace exporter: TraceBuilder span ops -> OTel SDK spans -> OTLP.

Spans are created with explicit start/end timestamps (wall_t0 + event time),
so the same code serves live runs and replays of old events.jsonl files.
The trace id of each task is deterministic (ExportContext.trace_id), which is what
lets Grafana tables and metric exemplars link straight to a trace.
"""
from __future__ import annotations

from typing import Any

from agentserve.core.registry import register
from agentserve.observability.base import ExportContext, Exporter
from agentserve.observability.tracebuilder import SpanOp, TraceBuilder


def _ns(wall: float) -> int:
    return int(wall * 1e9)


@register("exporter", "otel_traces")
class OtelTraceExporter(Exporter):
    def __init__(self, endpoint: str = "http://localhost:4318", service_name: str = "agentserve",
                 span_exporter: Any = None, **params: Any) -> None:
        super().__init__(endpoint=endpoint, service_name=service_name, **params)
        self.endpoint, self.service_name = endpoint, service_name
        self._span_exporter = span_exporter  # tests inject an InMemorySpanExporter

    def start(self, ctx: ExportContext) -> None:
        super().start(ctx)
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
        from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

        class _Ids(RandomIdGenerator):
            next_trace: int | None = None

            def generate_trace_id(self) -> int:
                if self.next_trace is not None:
                    t, self.next_trace = self.next_trace, None
                    return t
                return super().generate_trace_id()

        self._ids = _Ids()
        res = Resource.create({"service.name": self.service_name, "run.id": ctx.run_id,
                               "experiment": ctx.experiment, "scheduler.policy": ctx.policy})
        self.provider = TracerProvider(resource=res, id_generator=self._ids)
        if self._span_exporter is not None:
            self.provider.add_span_processor(SimpleSpanProcessor(self._span_exporter))
        else:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            self.provider.add_span_processor(BatchSpanProcessor(
                OTLPSpanExporter(endpoint=self.endpoint.rstrip("/") + "/v1/traces"),
                max_queue_size=65536, max_export_batch_size=2048, schedule_delay_millis=1000))
        self.tracer = self.provider.get_tracer("agentserve.observability")
        self.builder = TraceBuilder(ctx.run_id, ctx.policy)
        self.spans: dict[str, Any] = {}   # key -> otel span (open roots and recent parents)

    def on_event(self, t: float, kind: str, f: dict[str, Any]) -> None:
        for op in self.builder.feed(t, kind, f):
            self._apply(op)

    def _apply(self, op: SpanOp) -> None:
        from opentelemetry import trace
        from opentelemetry.trace import Status, StatusCode
        w = self.ctx.wall
        if op.op == "open":
            self._ids.next_trace = int(self.ctx.trace_id(op.task_id), 16)
            span = self.tracer.start_span(op.name, context=trace.set_span_in_context(trace.INVALID_SPAN),
                                          start_time=_ns(w(op.start)), attributes=op.attrs)
            self.spans[op.key] = span
        elif op.op == "span":
            parent = self.spans.get(op.parent or op.task_id)
            if parent is None:
                return
            span = self.tracer.start_span(op.name, context=trace.set_span_in_context(parent),
                                          start_time=_ns(w(op.start)), attributes=op.attrs)
            if op.error:
                span.set_status(Status(StatusCode.ERROR, op.error))
            span.end(end_time=_ns(w(max(op.end, op.start))))
            if op.name == "llm.request":  # parent of the chunk/queue/preempt spans that follow
                self.spans[op.key] = span
        elif op.op == "event":
            if (root := self.spans.get(op.key)) is not None:
                root.add_event(op.name, attributes=op.attrs, timestamp=_ns(w(op.start)))
        elif op.op == "close":
            root = self.spans.pop(op.key, None)
            if root is None:
                return
            root.set_attributes(op.attrs)
            if op.error:
                root.set_status(Status(StatusCode.ERROR, op.error))
            root.end(end_time=_ns(w(op.end)))
            prefix = f"{op.task_id}/"
            for k in [k for k in self.spans if k.startswith(prefix)]:
                del self.spans[k]

    def stop(self, t: float) -> None:
        for op in self.builder.unfinished(t):
            self._apply(op)
        self.provider.force_flush(timeout_millis=10000)
        self.provider.shutdown()
