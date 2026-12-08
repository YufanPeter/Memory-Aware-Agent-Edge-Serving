"""Cross-cutting observability layer: metrics (Prometheus), traces (OpenTelemetry)
and SLOs, derived from the EventLog stream.

Exporters only observe events (`EventLog.subscribe`); no other layer knows they
exist. The event -> span and event -> metric conversions (`tracebuilder`,
`metrics`) are pure, so live export and offline replay of `events.jsonl`
produce the same traces and series. See docs/observability.md.
"""
