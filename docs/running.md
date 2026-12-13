# Running EdgeServe

Run commands from the repository root. Install Python 3.11+, uv and the Hugging Face CLI
(`uv tool install huggingface_hub`). For the GPU sweeps, use Linux with CUDA, CMake and
a C++ toolchain. Prepare a fresh llama.cpp checkout before applying the patches.

```bash
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
git -C ~/llama.cpp checkout 8642541
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_USE_PREBUILT_UI=OFF
export PATH="$HOME/llama.cpp/build/bin:$PATH"
```

## Setup

```bash
uv sync --frozen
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

Run the server in a separate terminal with `llama-server` on PATH.

```bash
# 1. freeze a workload (questions x profiles x arrival times)
uv run python -m scripts.make_workload experiments/specs/smoke.yaml

# 2. start the server: CTX = total KV budget (tokens, shared by all slots), PARALLEL >= K
PARALLEL=4 CTX=32768 scripts/start_server.sh

# 3. replay with FIFO admission and K concurrent agents (worker k uses slot k)
uv run python -m edgeserve.runner --workload experiments/workloads/smoke.json --k 4 --out results/smoke_k4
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
llama-server b11960. Sweeps: `uv run python -m scripts.sweep experiments/<group>/<name>.yaml` restarts the server for
every point and skips runs that already finished. Dashboards for live and finished runs:
[tools/observability/README.md](../tools/observability/README.md).

## Reproduce the main results

See [baseline sweeps](../experiments/baseline), [serving comparisons](../experiments/selective_kv) and [ablations](../experiments/ablation). Use `--dry-run` with `scripts.sweep` to preview commands.

### Frozen replay

After setup, build the patched server and run the following commands from the
repository root. The checked-in arrival sequences use a reference capacity of
53.5 tasks/min. These commands leave the frozen workloads unchanged.

```bash
tools/llama_patch/apply_and_build.sh ~/llama.cpp
uv run python -m scripts.sweep experiments/selective_kv/bursty_traffic_16k.yaml
uv run python -m analysis.serving_evaluation results/p3_main16k --capacity 53.5 --json results/p3_main16k/main.json
```

### Calibrate on another machine

Use a separate checkout with a fresh results directory. The driver skips completed
runs and regenerates nine workload specs and JSON files from measured capacity.
Sweep filenames describe the experiment. Internal run IDs such as `p3_main16k`
stay stable so existing logs still work.

```bash
tools/llama_patch/apply_and_build.sh ~/llama.cpp   # the sweep configs expect ~/llama.cpp/build/bin/llama-server
scripts/run_serving_evaluation.sh                          # about 5 h on an A10G
```

The [capacity sweep](../experiments/selective_kv/peak_capacity_16k.yaml) tests admission settings, including
a text-only baseline. The [main sweep](../experiments/selective_kv/bursty_traffic_16k.yaml) compares the managed
base, Selective KV and fixed K=3 at 50%, 80% and 110% of measured base capacity.
The driver stops if measured capacity falls outside 40–75 tasks/min. It writes
`results/p3_cap16k/tune.json` and `results/p3_main16k/main.json`.

The published peak includes three additional runs at ρ=1.75 with the step cap disabled.
The default sweep runs that Selective KV point twice. For a fresh five-run comparison,
set `reps: 5` on the `kv_r1.75` point before running. See [capacity methodology](evaluation.md)
for the original aggregation.

## Scenario

| profile | what | context | output |
|---|---|---|---|
| `react_short` | ReAct; search returns 3 sentences | short | short |
| `react_long` | ReAct; search returns the whole paragraph + 9 BM25-related ones | long | short |
| `react_explain` | ReAct; a fixed 300-token explanation after finish | short | long |
| `oneshot_long` | the question's 10 paragraphs, answered in one call | long | short |
| `closedbook` | no retrieval; quality baseline only, not used in serving workloads | short | short |

Parameters, including tool-latency distributions, are in `configs/profiles.yaml`. Workload specs
(mix, arrival process, seed) are in `experiments/specs/`. Frozen workloads are in `experiments/workloads/`.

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
