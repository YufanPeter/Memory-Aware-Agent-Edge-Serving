# Memory-Aware Agent Edge Serving

A layered, pluggable framework for evaluating how admission and scheduling of
concurrent **agent** workloads behave under a bounded memory budget.
First instantiation: **HotpotQA ReAct agent** → **FCFS scheduler** → **llama.cpp `llama-server`** with **Qwen2.5-1.5B-Instruct Q4_K_M**.

## Architecture

```
 experiments/run.py  ── assembly only: config → registry.build(...) per layer → runner.run_point
 L5 Evaluation   evaluators/ (task quality)   metrics/ (system metrics, from events.jsonl)   analysis/
 L4 Workload     workloads/  arrival process × task mix  → TaskSpec stream
 L3b Agent       agents/     orchestration × tools × memory   (three independent axes)
 L3a Task        tasks/      dataset, initial context, concrete tools, gold answer
 L2 Scheduler    schedulers/ admit_task / pick_next / on_complete hooks; exposes LLMClient to agents
 L1 Backend      backends/   inference runtime: start/stop/generate/probe/capabilities
 L0 Model        configs/models/*.yaml  (pure data)
 cross-cutting   core/ (types, registry, events, config)   monitors/ (memory, GPU, queue, runtime metrics)
                 observability/ (event stream → Prometheus metrics, OpenTelemetry traces, SLOs)
```

Rules: layers talk only through `agentserve/core/types.py` dataclasses and the
abstract base of the layer below. Concrete classes register with
`@register(kind, name)` and are selected by `type:` in YAML. Nothing outside
`runner.py` knows which concrete implementation is in use.

| Agent axis | Interface | Built-in | Decides |
|---|---|---|---|
| Orchestration | `agents/orchestration/base.py: Orchestrator` | `react`, `single_shot`, `replay` | loop structure, #steps, when to stop |
| Tools | `agents/tools/base.py: Tool`, `executor.py: ToolExecutor`, `delay.py` | per-task tools; delays `none/fixed/exponential/lognormal/uniform` | idle time between LLM calls |
| Memory | `agents/memory/base.py: Memory` | `full_history`, `sliding_window` | context sent per step → KV growth / prefix reuse |

## Setup (macOS / Metal)

```bash
uv sync
scripts/setup_llamacpp.sh        # brew install llama.cpp (Linux: CUDA build)
scripts/download_model.sh        # -> models/qwen2.5-1.5b-instruct-q4_k_m.gguf
scripts/download_hotpotqa.sh     # -> data/hotpotqa/distractor/validation-*.parquet
scripts/download_swe_traces.sh   # -> data/traces/swe_agent.jsonl (one 89 MB shard of nebius/SWE-agent-trajectories)
uv run pytest                    # layer contract tests (fake backend, no model needed)
```

## Running

```bash
uv run python experiments/run.py configs/experiments/smoke_fake.yaml   # whole pipeline, simulated backend
uv run python experiments/run.py configs/experiments/smoke.yaml        # real model, K ∈ {1,4}, 8 tasks
uv run python experiments/run.py configs/experiments/quality_check.yaml  # agent EM/F1, no scheduling effects
uv run python experiments/run.py configs/experiments/phase1_sweep.yaml   # K × arrival rate × seeds
uv run python experiments/run.py configs/experiments/phase1_context.yaml # KV budget × short/long context
uv run python experiments/run.py configs/experiments/phase1_prefix_cache.yaml  # cache_prompt on/off

uv run python experiments/run.py configs/experiments/phase2_continuum.yaml  # program FCFS + KV TTL vs baselines
uv run python experiments/run.py configs/experiments/phase2_continuum_fake.yaml  # same, simulated backend
uv run python experiments/run.py configs/experiments/phase2_traces.yaml     # SWE-agent trace replay vs schedulers
uv run python experiments/run.py configs/experiments/phase2_traces_fake.yaml  # same, simulated backend

uv run python scripts/size_scenario.py configs/experiments/s4_fleet.yaml      # KV pressure of a workload (no model)
uv run python experiments/run.py configs/experiments/s4_fleet_fake.yaml --limit 7   # scenario S4, simulated backend
uv run python experiments/run.py configs/experiments/s4_fleet.yaml --limit 7        # scenario S4, real model

uv run python analysis/summarize.py results/phase1_sweep      # table -> summary.csv
uv run python analysis/plots.py results/phase1_sweep          # figures/ (sweep curves, timelines, context)
```

Override any key: `--set workload.n_tasks=20 --set backend.ctx_size=8192`; `--limit N` runs the first N points; finished points are skipped (resume) unless `--force`.

### Outputs (`results/<experiment>/<point>/`)
- `events.jsonl`: every request enqueue/dispatch/done (prompt/cached/completion tokens, TTFT, prefill/decode ms), tool start/end, task arrive/start/done, monitor samples
- `tasks.jsonl`: per task status, prediction, gold, EM/F1, full step trace
- `meta.json`: llama-server command + build, capabilities, host, git rev; `config.yaml`: fully resolved config
- `summary.json`: tool-call memory waste (InferCept): `mem_waste_{preserve,discard,swap}_tok_s`, `mem_waste_pct` (of KV pool × makespan), `mem_waste_oracle_tok_s` (hindsight min-waste choice per interception), `interceptions_<fate>`; TTL retention counters as `retention_*`
- `summary.json`: SLO attainment (`slo_<name>_attainment` / `_met`), completed/failed tasks, task latency p50/p95/p99, queueing, throughput, tok/s, prefix-cache hit ratio, peak memory, EM/F1, per-mix breakdown (fairness / slowdown)

## Measurement notes (llama.cpp build 11429 / d81235049)
- **The memory budget is `backend.ctx_size`.** With `kv_unified: true`, all `parallel` slots share one KV pool that is allocated at startup (≈ 28 KiB/token for this model, so 16k tokens ≈ 448 MiB). Process memory therefore stays roughly flat, and memory pressure shows up as context overflows, deferred requests and lost prefix-cache reuse, not as growing RSS.
- `cache_ram` (the host-RAM prompt cache, 8 GiB by default in this build) is set to 0, so memory can be attributed to the KV pool.
- On macOS, `phys_footprint` (includes Metal buffers) is the memory metric to use. RSS also counts the mmap'd model file.
- `/metrics` in this build has no KV-usage gauge. We use `requests_processing`, `requests_deferred` and token counters, plus the per-request `timings.cache_n` (cached prefix tokens).

## Trace replay workload (long-horizon coding agents)

HotpotQA agents are short: at most 7 steps and about 1.5k tokens of context, so memory pressure
has to be created by shrinking `ctx_size`. The trace replay workload replays recorded
SWE-agent trajectories (`nebius/SWE-agent-trajectories`, CC BY 4.0) instead:

| (400 converted trajectories, uncapped) | p50 | p90 |
|---|---|---|
| turns | 18 | 55 |
| final context (tokens) | 13k | 31k |
| reply / observation (tokens) | 95 / 112 | 230 / 1.1k |

All of them share one 1.35k-token system prompt. Of the 10.6k recorded tool calls, 33% are `search`,
27% `edit`, 22% `read` and 18% `run` (`scripts/convert_swe_traces.py: TOOL_CLASSES`).

- `task: trace_replay` (`tasks/traces/task.py`) hands the trajectory to the agent as `AgentContext.script`, cut where the estimated context would exceed `max_context_tokens` (default 16384).
- `orchestration: replay` generates exactly the recorded reply length (`GenerationRequest.ignore_eos`, sent to llama.cpp as `ignore_eos`), stores the *generated* text so each prompt extends the previous one, then calls the recorded tool class. The tool returns the recorded observation.
- The dataset has no timings. Tool latency is modelled per class in `configs/agents/replay.yaml` (`run`: lognormal, median 3 s, up to 60 s). These values are assumptions. A trace that carries `tool_s` is replayed with its recorded latency instead.
- There is no quality metric: the model reproduces the load, not the solutions.

`phase2_traces.yaml` uses a 32k-token pool (~900 MiB) with 4 slots, so memory pressure comes from real context growth.

## Scenario S4: a fleet of long-horizon coding agents

The HotpotQA scenarios and `phase2_traces` only show memory pressure when the pool is made
small. S4 keeps the pool at device size and makes the workload bigger: recorded SWE-agent
trajectories up to 32k tokens, 24 slots, one slot per live agent.

**How big is big enough?** `scripts/size_scenario.py` reads an experiment config and predicts
its load before any run (`agentserve/workloads/sizing.py`). It builds each task's timeline with
no queueing, with the same tool delays the run will draw, and reports

    kappa = K* x c x r / P

- `K*`: the number of active streams with the best throughput (the compute limit)
- `c`: mean context of an agent while it is alive, in tokens
- `r`: alive time / LLM time (it grows with the time spent waiting on tools)
- `P`: the KV pool, in tokens

`kappa > 1` means that the pool is full before compute is: the workload itself puts
pressure on the KV cache. With assumed rates of 4000 tok/s prefill and 35 tok/s decode per
stream at `K* = 8`, over all 400 traces:

| Workload | context cap | tools | agents alive at K* | KV wanted | kappa, 96k pool | kappa, 128k pool |
|---|---|---|---|---|---|---|
| the `phase2_traces` workload | 16k | `replay.yaml` | 10.7 | 88k | 0.90 | 0.67 |
| **S4-L1** `s4_fleet.yaml` | 32k | `replay.yaml` | 10.8 | 144k | 1.47 | 1.10 |
| **S4-L2** `s4_fleet_idle.yaml` | 32k | `replay_idle_heavy.yaml` (`run`: median 15 s, up to 5 min) | 18.2 | 246k | 2.50 | 1.88 |

A run uses 48 of the traces, so its own kappa differs by seed (L1: 1.15 / 1.47 / 1.34 for
seeds 0 / 1 / 2). Size the exact run before reading its results.

| File | What |
|---|---|
| `s4_fleet.yaml` | L1. Sweep: 3 arrival rates (1x, 0.5x, 1.5x of the saturation rate) x 7 schedulers. `--limit 7` runs the 7 schedulers at 1x |
| `s4_fleet_idle.yaml` | L2: the same fleet with long-running tools |
| `s4_fleet_burst.yaml` | L1 with about 16 agents arriving within 8 s |
| `s4_mixed.yaml` | 24 long agents + 72 short HotpotQA ReAct agents in one pool. The short ones are scored (EM/F1); `by_mix` shows if the long ones starve them. Uses `tasks.<name>.agent` |
| `s4_fleet_fake.yaml`, `s4_fleet_idle_fake.yaml`, `s4_mixed_fake.yaml` | the same on the simulated backend, 20x faster |
| `s4_fleet_dev.yaml` | a small version for a laptop and the 1.5B model (pipeline check only) |

The schedulers are FIFO with K = 2 / 4 / 8, `mem_aware` + LRU (erase and swap), Continuum
(`program_fcfs` + TTL, no admission), and Continuum behind memory admission
(`schedulers/continuum_mem.yaml`).

**On a new model or machine:**

```bash
uv run python scripts/bench_idle_kv.py --ctx 98304          # decode speed vs idle KV in other slots; rates for sizing
uv run python scripts/size_scenario.py configs/experiments/s4_fleet.yaml --prefill-tok-s <p> --decode-tok-s <d> --kstar <k>
uv run python experiments/run.py configs/experiments/s4_fleet.yaml --limit 7 \
    --set model='{ref: models/<model>.yaml}' --set workload.arrival.rate=<saturation rate>
```

`max_context_tokens` is an estimate (characters / 3.6). In the real run below the final
contexts were 0.88x to 1.02x of it (Qwen tokenizer), so leave a few percent below the model's
training context.

**Simulated backend, saturation rate, seed 0** (48 tasks; times scaled back by 20x). This
only checks that the scenario creates the intended pressure. It is not a result. Latency
covers finished tasks only, so a row with failures looks faster than it is.

L1 (`s4_fleet_fake.yaml`):

| scheduler | finished / 48 | overflow failures | tasks/min | task latency p50 / p95 (s) | prefix-cache hit | evictions |
|---|---|---|---|---|---|---|
| FIFO, K = 2 | 48 | 0 | 1.50 | 852 / 1526 | 0.19 | 0 |
| FIFO, K = 4 | 44 | 4 | 2.26 | 358 / 728 | 0.29 | 0 |
| FIFO, K = 8 | 24 | 24 | 2.19 | 44 / 162 | 0.87 | 0 |
| `mem_aware` + LRU erase | 48 | 0 | 2.78 | 215 / 577 | 0.43 | 553 |
| `mem_aware` + LRU swap | 48 | 0 | 3.48 | 148 / 328 | 0.95 | 535 |
| Continuum (no admission) | 23 | 25 | 2.09 | 44 / 90 | 0.88 | 50 |
| Continuum + admission, swap | 48 | 0 | 3.59 | 142 / 298 | 0.94 | 225 |

L2 (`s4_fleet_idle_fake.yaml`):

| scheduler | finished / 48 | overflow failures | tasks/min | task latency p50 / p95 (s) | prefix-cache hit | evictions |
|---|---|---|---|---|---|---|
| FIFO, K = 2 | 48 | 0 | 1.43 | 903 / 1528 | 0.20 | 0 |
| FIFO, K = 4 | 44 | 4 | 2.17 | 377 / 768 | 0.24 | 0 |
| FIFO, K = 8 | 23 | 25 | 1.33 | 67 / 314 | 0.79 | 0 |
| `mem_aware` + LRU erase | 48 | 0 | 2.08 | 296 / 721 | 0.28 | 700 |
| `mem_aware` + LRU swap | 48 | 0 | 2.59 | 201 / 436 | 0.94 | 607 |
| Continuum (no admission) | 25 | 23 | 1.96 | 63 / 296 | 0.90 | 46 |
| Continuum + admission, swap | 48 | 0 | 2.62 | 176 / 413 | 0.94 | 344 |

In both, FIFO is safe only at K = 2 (sized for two 32k contexts), every policy without
admission loses about half of the tasks at K = 8, and admission finishes all 48.

`s4_mixed_fake.yaml` runs too (96 tasks, both kinds of agents, per-group rows in `by_mix`).
The simulated short agents take only two steps, so it checks the pipeline, nothing more.

**Measured on an Apple M4 (on battery, low-power mode), Qwen2.5-1.5B, 96k pool, 8 slots**
(`scripts/bench_idle_kv.py`): with 0 / 16k / 32k / 64k tokens of idle KV in other slots, 4
active streams decode at 73.2 / 50.8 / 72.5 / 73.5 ms per token and 1 stream at 39.4 / 27.7 /
39.5 / 46.2 ms. There is no trend, and the noise is about 30%. So on this machine idle KV
costs room, not speed. A stream with 16k tokens of its *own* context is 1.4x slower. The
absolute rates are throttled and must not be used for sizing.

**Real model, small version** (`s4_fleet_dev.yaml`: Apple M4 in low-power mode, Qwen2.5-1.5B,
12 agents up to 8k tokens, 16k pool, 8 slots, `mem_aware` + LRU swap, K = 4; one run). All 12
agents finished with no overflow in 756 s (0.95 tasks/min, task latency p50 / p95 = 378 / 550 s).
The scheduler's KV account averaged 13.6k of 16.4k tokens. There were 97 swap-outs and 97
restores taking 42 s in total (5.6% of the run); llama.cpp refused one restore ("failed to find
1933 available cells in kv cache") and that agent recomputed its context. The measured rates
(232 tok/s prefill, 15.9 tok/s decode per stream) match the ones used to size it (kappa = 1.3).
This checks the pipeline on a real server. The pool is small again at this size, so it says
nothing about S4 at device size.

**Limits.** Tool latencies are assumptions (the dataset has no timings). The rates behind
kappa are assumed A10G-class values, not measured. No S4 point has run at full size on a real
model yet. The replayed agents have no quality score; `s4_mixed` adds scored agents.

## Observability (metrics, traces, SLOs)

A Prometheus + Jaeger + Grafana stack (`deploy/observability/`) shows SLO attainment and
burn rate, KV pool / prefix cache / eviction metrics, a live agent Gantt chart, the slot →
agent KV ownership, and one trace per agent task (admission → each step's queueing,
chunks and preemptions → tool calls → KV evict/restore events).

```bash
docker compose -f deploy/observability/docker-compose.yml up -d     # Grafana :3000, Jaeger :16686, Prometheus :9090
uv run python experiments/run.py configs/experiments/obs_demo_fake.yaml --obs --force   # live export, no model needed
uv run python experiments/replay.py results/phase2_memory          # load finished runs (traces + backfilled metrics)
```

SLOs are defined once in `configs/observability/slo.yaml`. The same definitions feed
the Prometheus rules, the Grafana dashboards (`deploy/observability/gen.py`) and the
`slo_*_attainment` columns in `summary.json`. See `docs/observability.md`.

## Scheduling policies (L2)

All policies share `schedulers/base.py`, which provides the queue, chunked dispatch, slot pinning, KV accounting, online estimators and the overhead counter. A policy is a priority function plus a quantum.

| # | `scheduler.type` | Preemptive? | Priority (smaller first) |
|---|---|---|---|
| baseline | `fcfs` | no | arrival order |
| 4 | `rr` | every `quantum` tokens | time it (re)entered the queue |
| 5 | `srpt` | yes | est. remaining time = uncached prefill + predicted remaining decode (learned per mix) |
| 6 | `mlfq` | yes | level = log2(1 + attained/quantum); chunk = quantum·2^level; skip-join by prefill cost |
| 7 | `las` | yes | **agent-level** attained service (whole task's backend time), then task arrival |
| 8 | `mem_aware` | yes | any of the above via `order:`; plus admission by projected KV ≤ (1−headroom)·`ctx_size`, with strict reservation |

**How preemption works.** llama.cpp cannot preempt internally. With a `quantum`, each dispatch generates at most `quantum` tokens and then returns to the queue. If another request is picked, the first one has been preempted. It resumes by continuing its partial output (`/completion` on the rendered template + prefix). Preemptions, the wait while paused, and *recomputed* prompt tokens (KV lost while paused) are recorded per request.

**KV retention (#10): `scheduler.retention`, combinable with any policy.**

| `type` | Meaning |
|---|---|
| `server` (default) | llama.cpp picks slots by prompt similarity and purges idle slots itself. This is the fixed cache policy baseline. |
| `lru` / `largest` / `tool_aware` | Each agent is pinned to a slot (`id_slot`). When a slot or pool space is needed, the scheduler evicts an idle agent's KV: the least recently used one, the largest one, or the one expected to stay in its tool call longest (learned per-tool mean). |
| `mode: erase` / `swap` | erase = recompute on return; swap = `/slots?action=save` → erase → `restore` on return |

Measured on llama.cpp build 11429:
- Without pinning, resumed chunks land on a different slot and re-prefill (~315 tokens per resume in a K=1 RR test).
- With pinning, chunked output is byte-identical to unchunked and recomputes 0 tokens.
- An overflow of *active* KV fails every in-flight request (HTTP 500), so `mem_aware` turns a failure cliff into queueing.

First real-model result (`phase2_memory`: 30 agents, 70% long-context, KV pool of 6144 tokens, 8 slots, 1 seed):

| scheduler | finished/30 | throughput (tasks/min) | prefix hit | prefill tokens | F1 |
|---|---|---|---|---|---|
| fcfs K=4 | 14 (16 overflow) | 8.4 | 0.39 | 34k | 0.18 |
| fcfs K=8 | 1 (29 overflow) | 1.0 | 0.24 | 6k | 0.03 |
| mem_aware + lru/erase | 30 | 7.0 | 0.11 | 118k (thrashing) | 0.39 |
| mem_aware + lru/swap | 30 | **13.1** | 0.70 | 43k | 0.39 |

Experiments: `phase2_policies.yaml` (#4–#8 × arrival rate), `phase2_retention.yaml` (#10), `phase2_memory.yaml` (the overflow cliff), `phase2_smoke.yaml` (8 tasks per policy).
Additional summary metrics: `preemptions_total`, `preempt_wait_total_s`, `recompute_tokens_total`, `reuse_miss_tokens_total` (KV lost between agent steps), `prefill_tokens_total`, `evictions_{erase,swap,stale}`, `slot_ops_ms_total`, `ctx_overflow_failures`, `policy_overhead_us_per_decision`, `max_kv_used_est`, and long/short `slowdown_p95` (fairness).

## Extending
Each extension is one file with `@register(...)` plus one YAML. External modules can be loaded with `plugins: [my.module]` in an experiment.

| Add a… | Subclass | Register as | Config |
|---|---|---|---|
| model | (none, data only) | (none) | `configs/models/x.yaml` |
| inference runtime | `backends.base.Backend` | `"backend"` | `configs/backends/x.yaml` |
| scheduling policy | `schedulers.base.Scheduler` (`priority`, `quantum_for`, `pick_next`) | `"scheduler"` | `configs/schedulers/x.yaml` |
| KV retention policy | `schedulers.retention.RetentionPolicy` (`choose_victim`) | `"retention"` | `scheduler.retention` |
| task / dataset | `tasks.base.Task` | `"task"` | `configs/tasks/x.yaml` |
| recorded trajectory source | (none, data only: convert to the JSONL in `scripts/convert_swe_traces.py`) | (none) | `tasks.<name>.path` |
| orchestration | `agents.orchestration.base.Orchestrator` | `"orchestrator"` | `agent.orchestration` |
| a second kind of agent in one run | (none, config only) | (none) | `tasks.<name>.agent` (overrides `agent` for that task) |
| memory policy | `agents.memory.base.Memory` | `"memory"` | `agent.memory` |
| tool-latency model | `agents.tools.delay.DelayModel` | `"delay"` | `agent.tools.delay` |
| arrival process | `workloads.arrival.ArrivalProcess` | `"arrival"` | `workload.arrival` |
| quality metric | `evaluators.base.Evaluator` | `"evaluator"` | `tasks.<name>.evaluators` |
| monitor | `monitors.base.Monitor` | `"monitor"` | `monitors:` |
| observability exporter | `observability.base.Exporter` | `"exporter"` | `exporters:` (or `--obs`) |

A new built-in module must also be added to `BUILTIN_MODULES` in `agentserve/core/registry.py`.

## AWS GPU
See `docs/aws_gpu.md`.
