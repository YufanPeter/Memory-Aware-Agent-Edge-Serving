# Memory-Aware Agent Serving

*Serving LLM Agents under Memory Constraints*

**EdgeServe** runs multi-turn ReAct agents on a single GPU with a shared KV cache.
On HotpotQA, a search can return ten paragraphs. The agent needs that evidence to decide
what to do next, but keeping every sentence cached for the rest of the task leaves less
room for other agents.

EdgeServe lets the model read the full result once, then trims low-ranked sentences
directly from the cached sequence. With a **16,384-token pool**, this raised peak goodput
from **27.80 to 33.55 correct answers/min** over a tuned KV-aware baseline.

[Run locally](docs/running.md) · [Stage 1 report](docs/phase1_report.pdf) · [Evaluation](docs/evaluation.md) · [Grafana guide](tools/observability/README.md)

## Features

[Architecture](docs/architecture.md) · [KV management](docs/kv_management.md) · [Selective KV](docs/selective_kv.md) · [Experiment catalog](experiments/README.md)

### Stage 1 · Replay and measure agent workloads

The [runner](edgeserve/runner.py) replays fixed questions, retrieval profiles and arrival
times with FIFO admission and a configurable concurrency limit. Each worker pins its
agent to a llama.cpp slot across model calls and tool waits. The [baseline experiments](docs/phase1_details.md)
track when cached context is reused, evicted or rebuilt.

### Stage 2 · Manage the shared KV pool

| Mechanism | How it works |
|---|---|
| [Admission control](edgeserve/kvm.py) | Admit agents while their projected peaks fit within ρ × pool size. Before each model call, check resident demand against the physical budget and reclaim space or wait. |
| [Prefix sharing](tools/llama_patch/fork_slot.diff) | Fork a cached system prompt into worker slots so shared tokens count once. |
| [Sentence selection](edgeserve/selection.py) | After the model uses a search result, rank sentences against the question and prior reasoning with BM25. The main experiment targets 30% retention. |
| [In-place trimming](edgeserve/kvtrim.py) | Map text spans to token ranges and check alignment. The [server patch](tools/llama_patch/trim_slot.diff) removes those ranges and shifts later positions without recomputing the retained KV. |

## Results

HotpotQA · 70% long and 30% short retrieval · Qwen2.5-7B-Instruct Q4_K_M ·
llama.cpp b11960 · one NVIDIA A10G · 16,384 shared KV tokens.

| Experiment | Metric | Managed baseline | Selective KV |
|---|---|---:|---:|
| Peak capacity | Goodput (exact matches/min) ↑ | 27.80 ± 0.52 | **33.55 ± 0.66** |
| Peak capacity | Answer F1 ↑ | 0.627 | 0.638 |
| 80% load | Task latency p50 ↓ | 11.5 s | **10.0 s** |
| 80% load | Task latency p95 ↓ | 30.0 s | **23.2 s** |
| 80% load | Task latency p99 ↓ | 38.6 s | **28.5 s** |
| 80% load | Goodput (exact matches/min) ↑ | 20.1 | 20.3 |
| 80% load | Answer F1 ↑ | 0.610 | 0.621 |

**Peak capacity.** All 200 dev tasks arrive together. Both policies use ρ = 1.75.
Goodput is the number of exact matches divided by elapsed minutes, reported as mean ±
sample standard deviation over five runs. The **20.7% gain** compares trimming with
keeping the full context. Text deletion followed by re-prefill reached 33.22 ± 0.55
in two runs, so these measurements do not establish a speed advantage over that approach.

**Bursty traffic.** At 42.8 arrivals/min, both policies completed about 42 tasks/min.
The main benefit was shorter tail latency. Each policy replayed the same three arrival
sequences over 500 test questions, with ρ = 1.75 for the baseline and 1.5 for Selective KV.
See [the evaluation breakdown](docs/evaluation.md) for other loads, repeat counts and fairness checks.

## Observability

The [exporter](tools/observability/exporter.py) reads runner logs without polling the
inference server. Start Prometheus and Grafana from the repository root, then run the
workload in another terminal.

```bash
docker compose -f tools/observability/docker-compose.yml up -d
uv run python tools/observability/exporter.py live
```

Open [Grafana](http://localhost:3000) and select **EdgeServe live**. For completed runs,
use [EdgeServe replay](tools/observability/README.md#replay-finished-runs) to align runs by elapsed time.

| Question | Where to look |
|---|---|
| Why is latency rising while GPU memory looks flat? | The KV pool is preallocated. Compare pool occupancy with the slot timeline to see how much context belongs to agents waiting on tools. |
| Are tasks stuck before admission or between steps? | Compare `admit_wait` and `kv_wait` in `events.jsonl`. Follow `kv_state` and `slot_op` for the affected slot in managed runs. |
| Did faster serving hurt answer quality? | Compare throughput, goodput, TTFT and TPOT in `summary.json`, then inspect per-task EM, F1, status and tool traces in `tasks.jsonl`. |
| Were two runs comparable? | Check the workload hash, server build, model and policy in `meta.json`. |

For FIFO runs, the dashboard estimates occupancy from request token counts and cannot
observe every server-side eviction. Managed runs report KV state transitions directly.

---

[Original Stage 1 snapshot](https://github.com/YufanPeter/Memory-Aware-Agent-Edge-Serving/tree/64091ce104ccb54f5359f3ee898a1acd6821cb93) · [Setup and reproduction](docs/running.md)
