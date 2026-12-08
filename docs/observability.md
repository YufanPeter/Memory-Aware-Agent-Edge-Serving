# Observability: metrics, traces, SLOs

A Prometheus + Jaeger + Grafana stack for watching experiments live and inspecting
finished ones. It answers questions such as *why was step 3 of task t0007 slow?* (it
queued for 26 s waiting for KV headroom, its KV was swapped out during the tool call
and restored on dispatch) and *which policy meets the SLOs?*

```
 EventLog ──subscribe──► exporters (registry kind "exporter")
   prometheus     MetricsModel → MetricStore → :9464/metrics ◄── Prometheus scrape (1 s)
   otel_traces    TraceBuilder → OTel SDK spans → OTLP/HTTP :4318 → Jaeger
   replay.py      events.jsonl → the same TraceBuilder / MetricsModel
                    → OTLP (original timestamps)  +  OpenMetrics file → promtool backfill
 Grafana :3000    dashboards generated from configs/observability/slo.yaml
```

Exporters only observe the event stream; no scheduler, agent or backend code knows they
exist. The conversions (`agentserve/observability/tracebuilder.py`, `metrics.py`) are
pure, so a replayed run produces the same series and traces as a live one.

## Quick start

```bash
docker compose -f deploy/observability/docker-compose.yml up -d
uv run python deploy/observability/gen.py           # rules + dashboards (already committed; rerun after edits)

# live: any experiment, plus --obs
uv run python experiments/run.py configs/experiments/obs_demo_fake.yaml --obs --force   # no model needed
uv run python experiments/run.py configs/experiments/phase2_memory.yaml --obs

# afterwards: load finished runs (prints Grafana / Jaeger links for the run's time range)
uv run python experiments/replay.py results/phase2_memory
```

| UI | URL | |
|---|---|---|
| Grafana | http://localhost:3000 | anonymous admin; folder *agentserve* |
| Jaeger | http://localhost:16686 | service `agentserve`; search by tag `task.id=t0007` or `run.id=<exp>/<point>` |
| Prometheus | http://localhost:9090 | rules: `agentserve:slo_sli:*`, alerts `SLOBurnRate_*` |

`--obs` merges `configs/observability/live.yaml` into the experiment: the `prometheus`
and `otel_traces` exporters plus the `occupancy` monitor. Without the stack running,
the run still completes (the OTLP exporter logs connection errors).

## Dashboards

| Dashboard | Shows |
|---|---|
| **agentserve · SLO** | per objective: run-level attainment vs target, remaining error budget, burn rate over the alert windows; firing burn-rate alerts |
| **agentserve · KV cache & memory** | KV pool (scheduler account, projected active KV, admission limit, budget), peak KV / budget per run, KV per slot, swapped-out KV, prefix-cache hit ratio, token flow (prefill / recompute / reuse-miss / decode), evictions by mode, restores, time in slot ops, process / GPU memory, llama.cpp `requests_deferred` |
| **agentserve · Scheduling & occupancy** | *Active agents* table (state, step, link to trace), *Slot → agent* table (KV owner, tokens), **agent Gantt** (one row per task, colored by state), slot state timeline, agents by state, scheduler queue, latency p50/p95/p99 with exemplars (click a dot → trace), preemptions, tool calls, Jaeger trace list for the run |

`$experiment` and `$run` select runs. The SLO and KV dashboards take several runs at
once to compare policies; the scheduling dashboard shows one run. Legends read
`<policy> · <run>`.

## Traces

One agent task is one trace. Its id is derived from `(run id, run start time, task id)`
(`ExportContext.trace_id`), so tables and exemplars can link to it, and replaying a run
reproduces the ids of its live export.

```
agent.task                 task.id, task.mix, task.status, task.latency_s, task.score.em/f1, run.id, scheduler.policy
 ├ admission.wait          wait for a task seat (max_active_tasks)
 ├ llm.request             one agent step: gen_ai.usage.input/output_tokens, llm.cached_tokens, llm.reuse_miss_tokens,
 │  │                      llm.ttft_s, llm.queue_wait_s, llm.n_chunks, llm.preemptions, llm.recompute_tokens, llm.slot
 │  ├ scheduler.queue      enqueue → first dispatch
 │  ├ llm.chunk            one backend dispatch (quantum): llm.slot, prompt / cached / prefill / completion tokens
 │  └ scheduler.preempted  paused at a chunk boundary while another request ran
 ├ tool.<name>             tool.status, tool.injected_delay_s
 └ span events             kv.evict (mode, tokens, ms, reason), kv.restore, kv.slot_op_error — for this task's KV
```

Live, the root span is opened at arrival and finished children are exported at once, so a
task still running already shows its completed steps.

## Metrics

All series carry `run`, `experiment` and `policy`. Counters end in `_total`.

| Metric | Labels | Meaning |
|---|---|---|
| `agentserve_tasks_arrived_total` / `_tasks_finished_total` | mix / mix, status, outcome | outcome = finished (ok, max_steps) or failed |
| `agentserve_requests_total`, `_chunks_total` | status | completed LLM requests / backend dispatches |
| `agentserve_{prompt,cached,completion,prefill,recompute,reuse_miss}_tokens_total` | | token accounting (prefill = actually computed, incl. recomputation) |
| `agentserve_preemptions_total`, `_ctx_overflows_total` | | |
| `agentserve_kv_evictions_total`, `_kv_evicted_tokens_total` | mode, reason | retention policy evictions (erase / swap / stale) |
| `agentserve_kv_restores_total`, `_slot_op_errors_total`, `_slot_op_seconds_total` | ok / op / op | swap restores, failed and time spent in slot operations |
| `agentserve_tool_calls_total` | tool, status | |
| `agentserve_task_latency_seconds` | mix, outcome | histogram; also `_task_admission_wait_`, `_request_queue_wait_`, `_request_ttft_`, `_request_latency_`, `_chunk_exec_`, `_preempt_wait_`, `_tool_duration_seconds`, `_request_prompt_tokens` |
| `agentserve_task_state` | task_id, trace_id, mix | 1 admission, 2 queued, 3 running, 4 paused, 5 tool, 6 thinking, 7 done |
| `agentserve_task_step`, `_tasks_in_state` | task_id / state | |
| `agentserve_slot_state`, `_slot_kv_tokens` | slot | 0 free, 1 stale KV, 2 retained idle, 3 active (occupancy monitor; slot-managed retention) |
| `agentserve_slot_owner` | slot, task_id, trace_id | 1 = current owner of the slot's KV, 0 = former owner |
| `agentserve_kv_budget_tokens`, `_kv_admission_limit_tokens`, `_swapped_kv_tokens` | | |
| `agentserve_<monitor>_<field>` | | every numeric monitor field, e.g. `agentserve_scheduler_state_kv_used_est`, `agentserve_backend_probe_requests_deferred`, `agentserve_process_mem_phys_footprint_bytes` (a field ending in `_total` becomes a counter) |

Task states come from the event stream (enqueue / dispatch / chunk_done / tool_start …),
so they exist for old runs too. Slot ownership needs the `occupancy` monitor, which
`--obs` adds; runs recorded without it have empty slot panels.

## SLOs

`configs/observability/slo.yaml` is the single definition. It drives the Prometheus
recording rules and multi-window burn-rate alerts, the SLO dashboard, the exporters'
histogram buckets (each threshold becomes a bucket boundary, so attainment is exact) and
`slo_<name>_attainment` / `slo_<name>_met` in `summary.json` (and `summary.csv`). The
offline numbers are computed by replaying `events.jsonl` through the same
`MetricsModel`, so they match Grafana.

```yaml
objectives:
  - {name: task_latency, histogram: agentserve_task_latency_seconds, match: {outcome: finished}, threshold: 60, target: 0.95}
  - {name: task_success, good: {metric: agentserve_tasks_finished_total, match: {outcome: finished}},
     total: {metric: agentserve_tasks_finished_total}, target: 0.99}
  - {name: no_ctx_overflow, bad: {metric: agentserve_ctx_overflows_total}, total: {metric: agentserve_requests_total}, target: 0.999}
```

After editing, run `deploy/observability/gen.py`. It rewrites the rules and dashboards,
and Prometheus and Grafana reload them on their own. Burn-rate windows (`burn_alerts`) are
scaled to experiments that last minutes.

## Replay

`experiments/replay.py <exp dir | run dir>...` writes traces over OTLP and metrics as
OpenMetrics into `deploy/observability/import/`, then runs `backfill.sh`
(`promtool tsdb create-blocks-from openmetrics` inside the Prometheus container).
Prometheus picks up the new blocks within about a minute. Notes:

- Data keeps its original timestamps: open the links that replay prints, or set the
  Grafana / Jaeger time range to when the run happened. Prometheus retention is 365 days.
- Jaeger is pinned to 2.20: 2.21 removed the v1 query API that Grafana's Jaeger
  datasource uses for search (trace links by id work either way).
- Jaeger stores traces in memory. After `docker compose down` or a restart, replay again
  (`--no-metrics` skips the backfill).
- Replaying the same run twice duplicates its spans in Jaeger (same trace ids). Metric
  samples are identical, so Prometheus merges them.
- Backfilled series have no staleness markers, so a series that stopped changing
  remains visible for Prometheus' 5-minute lookback. For that reason finished tasks
  report state 7 and former slot owners report 0, instead of disappearing.

## Extending

An exporter is one class: subclass `agentserve.observability.base.Exporter`
(`start(ctx)`, `on_event(t, kind, fields)`, `stop(t)`), register it with
`@register("exporter", "<name>")` and list it under `exporters:` in an experiment.
To push to another backend (Loki, Tempo, OTLP metrics, a database), reuse `TraceBuilder`
or `MetricsModel`. New metrics go in `metrics.CATALOG` plus a `MetricsModel.feed` branch.
New panels go in `deploy/observability/gen.py`.
`tests/test_observability.py` checks that every series a dashboard or rule references
exists in the catalog.
