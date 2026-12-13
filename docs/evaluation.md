# Evaluation

The experiments separate three questions. How much context can the agent discard?
How many questions can the server answer correctly under saturation? How long do
tasks wait when traffic arrives in bursts?

All main comparisons use Qwen2.5-7B-Instruct Q4_K_M on one AWS A10G with llama.cpp
b11960 and a shared 16,384-token KV pool. The mix is 70% long and 30% short retrieval.
The managed baseline shares prefixes and gates requests. Selective KV adds
[post-use sentence trimming](selective_kv.md).

## Selection quality

The [quality sweep](../experiments/ablation/p2s_quality.yaml) used 200 long dev
questions with a larger pool to isolate the effect of sentence removal. Retaining
30% by BM25 after first use reduced the p95 peak context by 26%. The paired F1
difference was +0.002 with an interval of −0.037 to +0.039. Small quality losses
remain plausible. Oracle runs use labeled evidence and serve only as a reference.

## Peak capacity

All 200 dev tasks arrive at once. Goodput counts exact matches per minute.
Numbers below are means and sample standard deviations across runs.

| Policy | Admission ρ | Runs | Goodput | Tasks/min | F1 |
|---|---:|---:|---:|---:|---:|
| Managed | 1.75 | 5 | 27.80 ± 0.52 | 53.7 | 0.627 |
| Selective KV | 1.50 | 5 | 31.58 ± 1.19 | 60.4 | 0.632 |
| Selective KV | 1.75 | 5 | 33.55 ± 0.66 | 63.7 | 0.638 |
| Text deletion and re-prefill | 1.75 | 2 | 33.22 ± 0.55 | 62.2 | 0.643 |

The best measured Selective KV point improved goodput by 20.7% over the managed
baseline. The gap to text deletion was only 0.33 correct answers/min. These runs
do not establish that in-place trimming is faster than text deletion at peak.

The [capacity sweep](../experiments/selective_kv/p3_cap16k.yaml) includes two runs
at Selective KV ρ = 1.75. The original aggregate also included three runs from
the step-cap experiment with the cap disabled. Set that point to five repeats
for an independent replication. Use a fresh output directory to avoid reusing
previous summaries.

## Bursty traffic

The original reference throughput was 53.5 tasks/min. Busy and quiet periods
alternate every 60 seconds. Quiet traffic runs at 20% of the busy rate. Each
500-question test sequence is shared across policies. Managed and Selective KV
use three seeds, fixed K = 3 uses one. Admission ρ is 1.75 for managed and 1.50
for Selective KV. Rates use the steady window. Task latency includes queue time
over the full workload.

| Load | Policy | Goodput | Tasks/min | Task p50 / p95 / p99 (s) | F1 |
|---|---|---:|---:|---|---:|
| 50% | Fixed K = 3 | 12.3 | 26.6 | 10.2 / 32.7 / 37.1 | 0.591 |
| 50% | Managed | 12.8 ± 0.1 | 26.4 | 5.1 / 13.0 / 18.4 | 0.615 |
| 50% | Selective KV | 12.8 ± 0.6 | 26.4 | 5.4 / 12.7 / 17.3 | 0.617 |
| 80% | Fixed K = 3 | 17.4 | 37.3 | 102.7 / 153.2 / 160.5 | 0.612 |
| 80% | Managed | 20.1 ± 0.5 | 42.2 | 11.5 / 30.0 / 38.6 | 0.610 |
| 80% | Selective KV | 20.3 ± 0.2 | 42.1 | 10.0 / 23.2 / 28.5 | 0.621 |
| 110% | Fixed K = 3 | 17.6 | 36.7 | 180.6 / 329.6 / 338.8 | 0.610 |
| 110% | Managed | 26.8 ± 1.4 | 56.7 | 35.6 / 60.0 / 67.6 | 0.600 |
| 110% | Selective KV | 28.9 ± 0.6 | 60.0 | 19.5 / 40.6 / 46.7 | 0.616 |

At 80% load, p95 fell by 6.8 seconds at similar throughput. Long and short tasks
both benefited. Their respective p95 values fell from 30.5 and 31.3 seconds to
23.0 and 24.2 seconds. See [profile-level analysis](../analysis/fairness.py).

The [analysis script](../analysis/p3_main.py) compares p95 and p99 at 80% and
110% and goodput at 110%. It flags a gap only when it exceeds twice the larger
sample standard deviation. This heuristic is sensitive to variation across seeds.
The 110% differences did not clear that threshold.

## Reproduction and provenance

Follow the [experiment catalog](../experiments/README.md) to replay the original
arrival sequences. Raw server traces are generated locally. The
[original experiment log](https://github.com/YufanPeter/Memory-Aware-Agent-Edge-Serving/blob/2f36126ba8833031db6bb2feba14430ddcff492c/docs/phase2_ideas.md)
preserves the tuning history, extra repeats and rejected designs. See also the
[Stage 1 report](phase1_report.pdf), [runtime probes](phase2_notes.md) and
[research bibliography](references.bib).
