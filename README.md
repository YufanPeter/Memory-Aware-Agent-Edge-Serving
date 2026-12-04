# Memory-Aware Agent Edge Serving

CSE 291A course project. HotpotQA ReAct agents served by llama.cpp under a bounded KV budget.

- **Phase 1** (done): an instrumented, reproducible HotpotQA agent workload replayed by a FIFO,
  fixed-concurrency runner, and measurements of what limits throughput
  ([report](docs/phase1_report.pdf), [details](docs/phase1_details.md)).
- **Phase 2** (experiments done, final report due 12/9): a KV manager that admits agents by KV
  budget and never overflows the pool (the *base*), and **selective KV**: once an agent has used a
  search result, the less relevant sentences are deleted from its KV in place (a llama-server patch),
  with no re-prefill. On a 16k-token pool with 70% long-retrieval agents, selective KV raises peak
  goodput by 10% over the tuned base and cuts p95 / p99 task latency by 22% / 26% at 80% load, with
  unchanged F1 and no pool overflow. A grouped KV pool (idea B) is not implemented. Plan, results
  and history: [docs/phase2_ideas.md](docs/phase2_ideas.md) (§4.7 for the main results); llama.cpp
  internals and measurements: [docs/phase2_notes.md](docs/phase2_notes.md).

## Setup

```bash
uv sync
scripts/download_hotpotqa.sh                 # data/hotpotqa/ (26 MB)
uv run python -m scripts.build_corpus        # data/corpus/: 66,581 unique paragraphs + BM25 index
uv run python -m scripts.build_splits        # data/splits/dev.jsonl (200), test.jsonl (500)
uv run pytest                                # no model needed
```

Models: Qwen2.5-7B-Instruct Q4_K_M for experiments, Qwen2.5-1.5B-Instruct Q4_K_M for quick local
checks. Reported numbers come from an AWS g5.xlarge (A10G) with llama.cpp b11960; an 8 GB GPU such
as an RTX 4060 is enough for smoke runs (keep `-c` at 32k or below).

```bash
hf download Qwen/Qwen2.5-7B-Instruct-GGUF --include "qwen2.5-7b-instruct-q4_k_m*.gguf" --local-dir models
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models
```

The 7B GGUF is split in two files; pass the first one (`-00001-of-00002.gguf`) as `MODEL`.

## Run

```bash
# 1. freeze a workload (questions x profiles x arrival times)
uv run python -m scripts.make_workload configs/workloads/smoke.yaml

# 2. start the server: CTX = total KV budget (tokens, shared by all slots), PARALLEL >= K
PARALLEL=4 CTX=32768 scripts/start_server.sh

# 3. replay with FIFO admission and K concurrent agents (worker k uses slot k)
uv run python -m edgeserve.runner --workload workloads/smoke.json --k 4 --out results/smoke_k4
```

Runner options: `--delay-scale` (multiply tool latency), `--no-cache` (cache_prompt=false),
`--no-pin` (server picks slots), `--server-pid` (sample its RSS), `--mock` (no server).

Phase 2 policies (`edgeserve/policies.py`) run through the same runner, e.g.
`--policy base_fork --pool-tokens 16384 --overcommit 1.75` (the pool size must match the server's
`-c`; `--overcommit` is rho, how far admission may book projected peaks beyond the pool). Selective
KV: `--selective kv --sel-scorer bm25 --sel-keep 0.3 --sel-keep-last 0` (keep the 30% of each used
observation's sentences most relevant to the question; `--selective text` is the text-deletion +
re-prefill baseline). `base_fork` and `--selective kv` need the patched server:
`tools/llama_patch/apply_and_build.sh ~/llama.cpp` adds the slot `fork` and `trim` actions to
llama-server b11960. Sweeps: `scripts/sweep.py configs/sweeps/<name>.yaml` restarts the server for
every point and skips runs that already finished. Dashboards for live and finished runs:
[tools/observability/README.md](tools/observability/README.md).

## Reproduce the Phase 2 main results

```bash
tools/llama_patch/apply_and_build.sh ~/llama.cpp   # the sweep configs expect ~/llama.cpp/build/bin/llama-server
scripts/run_p3_main16k.sh                          # about 5 h on an A10G
```

It measures the base's and selective KV's capacity on a 16k pool (dev 200, all tasks at t=0, 2 runs
each), builds bursty test workloads at 50 / 80 / 110% of the base's capacity, runs base, selective KV
and fixed K=3 on them (3 rounds), and writes the reports to `results/p3_cap16k/tune.json` and
`results/p3_main16k/main.json`.

## Run the KV backfill experiment

The three arms use `base_fork`, `base_fork_backfill`, and `base_fork_backfill_reserved` with
the same selective KV configuration. Both backfill policies can admit one extra FIFO task
when its first turn fits. The reserved policy also accounts for the next turn of each agent
waiting on a tool.

```bash
uv run python -m scripts.kv_backfill_experiment --dry-run
uv run python -m scripts.kv_backfill_experiment
uv run python -m analysis.kv_backfill
```

The runner does a GPU smoke test, selects a shared rho on dev, then runs the paired 80%, 110%,
and saturated workloads. Budget about 7–8 GPU hours on an A10G. Use `--stage smoke`, `--stage dev`,
or `--stage formal` to invoke a stage separately. Completed runs, the frozen workloads, and the
paired report are saved under `results/kv_backfill/`.

Section 5 of the [Phase 2 experiment notes](docs/phase2_ideas.md) includes the full smoke, dev, and formal
run tables, the paired acceptance results, and the tool-resume ablation.

## Scenario

| profile | what | context | output |
|---|---|---|---|
| `react_short` | ReAct; search returns 3 sentences | short | short |
| `react_long` | ReAct; search returns the whole paragraph + 9 BM25-related ones | long | short |
| `react_explain` | ReAct; a fixed 300-token explanation after finish | short | long |
| `oneshot_long` | the question's 10 paragraphs, answered in one call | long | short |
| `closedbook` | no retrieval; quality baseline only, not used in serving workloads | short | short |

Parameters, including tool-latency distributions, are in `configs/profiles.yaml`. Workload specs
(mix, arrival process, seed) are in `configs/workloads/`. Frozen workloads are in `workloads/`.

The prompt is **append-only**: one ChatML assistant turn that grows by Thought / Action /
Observation, sent raw to `/completion`. Each step's prompt starts with the previous prompt plus
its output, so prefix reuse depends only on the server's KV cache.

## Outputs (`results/<run>/`)

- `events.jsonl`: task arrive/admit/done; per request start/end with `prompt_n`, `cache_n`,
  `predicted_n`, `prompt_ms`, `predicted_ms`, TTFT, slot, stop type; tool start/end with delay;
  periodic samples (GPU memory, server RSS, `/metrics`).
- `tasks.jsonl`: per task status (`ok`, `forced`, `parse_fail`, `ctx_overflow`, `llm_error`,
  `timeout`), prediction, gold, EM/F1, supporting-fact recall, latency, queue wait, and the full
  trace. The trace includes the **segment ledger**: the context split into `shared_prefix`,
  `question`, `thought_action`, `obs_sf` (supporting facts), `obs_other`, `obs_meta` and `control`.
- `meta.json`: server build and model, workload hash, git rev, host, policy. `summary.json`: headline
  numbers (throughput, goodput, latency p50/p95/p99, TTFT and TPOT p50/p95/p99, EM/F1, cache hits,
  and the KV manager's counters under a Phase 2 policy). Managed runs also log `kv_state`,
  `slot_op`, `admit_wait` and `kv_wait` events.

## Notes

- On macOS, `uv` venv `.pth` files get the macOS `hidden` flag and Python skips them, so the
  editable install is invisible. That is why scripts run as `python -m scripts.<name>` from the
  repo root.
