# Running the kv_keep_delay sweep on AWS

Sweep: `configs/sweeps/kv_keep_delay.yaml` (4 tool-delay scales x 7 lifecycles, 28 runs, 1 rep).
Same setup as the Phase 2 16k point: Qwen2.5-7B-Instruct Q4_K_M, llama.cpp b11960, `-c 16384`,
`-np 64`, `dev_long_200`.

## Instance

- g5.xlarge (A10G 24 GB), us-west-2, Ubuntu 22.04 Deep Learning AMI (CUDA preinstalled).
- Disk: 60 GB is enough (model 4.4 GB, llama.cpp build, data).
- Estimate: 5-7 h of GPU time (x16 points are the slowest), about $6-8 on demand.
  Stop the instance when the sweep ends.

## Setup (once)

```bash
git clone <repo> && cd Memory-Aware-Agent-Edge-Serving && git checkout tianyu-edgeserve
curl -LsSf https://astral.sh/uv/install.sh | sh && uv sync
# llama.cpp at the build the team used
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp && git checkout b11960
cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-server && cd -
uv run hf download Qwen/Qwen2.5-7B-Instruct-GGUF --include "qwen2.5-7b-instruct-q4_k_m*.gguf" --local-dir models
scripts/download_hotpotqa.sh
uv run python -m scripts.build_corpus
uv run python -m scripts.build_splits
```

## Run

```bash
LLAMA_SERVER=~/llama.cpp/build/bin/llama-server \
MODEL=models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  nohup uv run python -m scripts.sweep configs/sweeps/kv_keep_delay.yaml > kv_keep_delay.log 2>&1 &
```

Finished points are skipped, so the same command resumes after an interruption.
Results land in `results/kv_keep_delay/<point>/rep0/`. Copy the whole folder back
(`scp -r ... results/kv_keep_delay`) before stopping the instance.

## Checked on the Mac (mock server)

All seven x0.25 points ran 200/200 against the mock pool with no violations. The `never_*`
points gave up KV at about every tool call (156-198 give-ups vs 0-5 for the others), and
`never_erase` re-prefilled 280k tokens (cache hit 0.38 vs 0.82). Mock timings mean nothing;
they only check the plumbing.
