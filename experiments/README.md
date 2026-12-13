# Experiment catalog

Run from the repository root after [setup](../docs/running.md). Each sweep expands a
set of points into server and runner commands. Add `--dry-run` to inspect them without
launching a model. Completed runs with a `summary.json` are skipped.

| Question | Sweep directory | Analysis |
|---|---|---|
| When does FIFO saturate? | [baseline](baseline) covers concurrency, arrivals, memory budget, tool delays and prefix reuse. | [Stage 1 measurements](../docs/phase1_details.md) |
| Does trimming help at a fixed budget? | [selective_kv](selective_kv) contains the capacity and bursty-load sweeps. | [Evaluation](../docs/evaluation.md) |
| Which design choices matter? | [ablation](ablation) covers retrieval depth, selection quality, budget, tuning and workload mix. | [Quality](../analysis/selective_quality.py) and [regime analysis](../analysis/p3_regime.py) |

## Replay the published arrival sequences

Use the patched server and model described in the setup guide. These commands read
the checked-in workloads directly. The original reference rate was 53.5 tasks/min.

```bash
uv run python -m scripts.sweep experiments/selective_kv/p3_main16k.yaml
uv run python -m analysis.p3_main results/p3_main16k --capacity 53.5 --json results/p3_main16k/main.json
```

For a machine-relative comparison, run [the full driver](../scripts/run_p3_main16k.sh)
in a fresh checkout. It recalibrates the arrival rate and overwrites the corresponding
specs and frozen files. Keep outputs from different machines in separate run directories.

## File layout

[Specs](specs) describe the mix, split, random seed and arrival process. Each matching
[frozen JSON file](workloads) stores question IDs, agent profiles and arrival times.
These inputs let different policies process exactly the same requests. The corpus and
question text are built separately. Runtime profiles live in [configs](../configs/profiles.yaml).

| Previous path | Current path |
|---|---|
| `configs/workloads/` | `experiments/specs/` |
| `workloads/` | `experiments/workloads/` |
| `configs/sweeps/e*.yaml` | `experiments/baseline/` |
| `configs/sweeps/p3_cap16k.yaml`, `p3_main16k.yaml` | `experiments/selective_kv/` |
| Other sweep YAML files | `experiments/ablation/` |
| `predictions/` | [Cost model snapshots](../costmodel/results) |
