# Scenario Design: Memory-Aware Agent Serving on a 24 GB GPU

## 1. Goal

An LLM agent calls the model many times. Between calls it runs a tool, and its
context grows at every step. On one 24 GB GPU, the KV cache for many agents
quickly fills the memory that is left after the model weights. Our question is:
**how can admission and scheduling decisions increase completed agent work
while keeping memory use bounded?**

To answer it, we need test scenarios that (1) really put pressure on the KV
cache of a 24 GB GPU, (2) have a clear, automatic score, and (3) are small
enough that one test point runs in a few minutes. This document describes
these scenarios. An early test on the Mac already shows why they matter: with a
small KV pool, FIFO with 8 concurrent agents finished only 1 of 30 tasks,
while memory-based admission finished all 30.

## 2. Hardware and Memory Budget

We use an AWS **g5.xlarge** (NVIDIA A10G, 24 GB; 4 vCPU; 16 GB host RAM) with
llama.cpp (CUDA). The Mac M4 (24 GB unified memory) is used for development.
The model and precision are fixed in all main comparisons.

| Item | Value |
|------------|--------------------------------------------------------|
| Model | Llama-3.1-8B-Instruct, Q8_0 (about 8 GB). Qwen2.5-1.5B is kept for quick tests only |
| KV size | 128 KiB per token (32 layers × 8 KV heads × 128 dims × K,V × FP16) |
| KV room on 24 GB | 24 GB − 8 GB weights − about 3 GB buffers ≈ 12 GB ≈ **96k tokens** |
| Device tiers | KV pool of 96k (24 GB GPU), 48k (16 GB-class), 24k (12 GB-class), set with `ctx_size` |

We chose an 8B model in 8-bit because it is a common real setup on one 24 GB
card, and because it leaves only about 96k tokens of KV room. So memory pressure
comes from a realistic number of agents (10–30), not from an artificially tiny
pool. The two smaller tiers show how the same policy behaves on smaller edge
GPUs. We check the 96k estimate on the real machine in the first week.

## 3. Scenarios

All three scenarios use **HotpotQA** questions, which have gold answers, so
quality is scored automatically (EM/F1). We split the questions into a
*development* set (to tune K and the headroom) and a separate *test* set.

| | S1: QA agents | S2: Fan-out agents | S3: Assistant + background |
|---|---|---|---|
| What runs | ReAct agent: search / lookup tools, up to 7 steps | Planner splits a question into 2–3 sub-questions; sub-agents run in parallel; one merge step | Short chat requests from a user, while S1 agents run in the background |
| Context per agent | Short: about 1.5k tokens. Long: about 6k (6-example ReAct prompt + full paragraphs) | About 2k per sub-agent, 3 at once | Chat: under 1k. Agents: as in S1 long |
| Where pressure comes from | Context growth and idle KV during tool calls | Sudden memory bursts when a task fans out | Background agents take memory the user needs |
| Load per test point | 60 tasks, Poisson arrivals, 3 rates | 40 tasks, 3 rates | 12 background agents + chat at 0.5 req/s |
| Score | EM/F1, task latency | EM/F1, task latency | Chat: SLO (first token < 1 s). Agents: EM/F1, throughput |

**Controlled factors.** Context (short / long), response length (128 / 384
tokens), tool delay (exponential, mean 0.5 / 2 s), arrival rate, and device
tier. The 6-example prompt is the same for every agent, so S1-long also tests
whether llama.cpp can reuse a **shared prefix**.

**Sizing check.** In S1-long, 16 active agents × 6k tokens = 96k, which is
exactly the 24 GB pool. Our arrival rates give 0.5× to 2× this load, so we see
both light and heavy pressure, including cases where no policy can help much.

**Why not larger.** We dropped the SWE-agent trace replay for now. Its contexts
are often over 30k tokens, it has no quality score, and its tool times are
guesses. The three scenarios above are smaller, cheaper, and easier to check.

## 4. Policies Compared

- **Baselines:** FIFO with fixed K = 2, 4, 8, 16; the best K chosen on the dev
  set; and a simple fixed cache policy (llama.cpp's own slot reuse, and LRU
  drop).
- **Our policy: KV-aware scheduling.** The scheduler makes the decisions, and
  the KV state of each agent is its main signal. For every agent it tracks how
  many KV tokens it holds and where they are (GPU, host RAM, or dropped).
  1. *Admit by KV budget.* A ready step runs only if its estimated peak KV
     (context + expected reply) keeps the pool under (1 − headroom). This
     prevents overflow.
  2. *Order by KV state.* Steps of running agents go first. Among them, an
     agent whose KV is still on the GPU goes before one that must be restored
     or recomputed, because it needs almost no prefill.
  3. *Keep KV by expected return time.* When an agent starts a tool call, we
     keep its KV if that tool usually returns soon (learned per tool), and swap
     it to host RAM if not. Short contexts are dropped, because recomputing
     them is cheaper than swapping.

  Each part can be turned off, so the ablation shows how much the KV signals
  add on top of plain admission. Parts 2 and 3 are also compared against the
  simple fixed cache policy, as the project requires.
- **Reference:** Continuum-style program FIFO with a KV time-to-live.

## 5. Evaluation

We report completed tasks, p50/p95 task latency, throughput, peak memory,
failure rate, and SLO attainment, with 3 seeds per point. We check that gains
do not come from skipped tasks, shorter outputs, or lower EM/F1, and we report
policy overhead and long-task slowdown. Each point takes at most about 5
minutes, so the full plan needs about 25 GPU-hours (about $25 on g5.xlarge).

## 6. Related Scheduling Work

These come from the paper survey in `docs/scheduling_papers.md`.

- **Agent-aware KV handling:** Continuum keeps KV for a TTL during tool calls
  and runs started programs first. InferCept chooses keep, drop, or swap at each
  tool call. Autellix schedules agents as programs. KVFlow prefetches KV.
- **Admission under KV limits:** MC-SF admits a request only if the future
  peak KV fits. WAIT holds requests until memory is safe. Our part 1 follows
  these ideas; parts 2 and 3 follow Continuum and InferCept.
- **Why fixed K is a strong baseline:** Li, Dai, and Peng show that
  work-conserving FIFO-like schedulers can reach maximum throughput.
- **Edge devices:** EdgeAgent swaps out tool-blocked agents on an Apple M4.
  Agent.xpu protects foreground requests from background agents, as in S3.

\newpage

## Appendix: Timeline and Milestones

Project start: Oct 15, 2026. Phase 2 code and final report due: Dec 10, 2026.

| # | Dates | Milestone | Done when | Status |
|----|--------------|--------------|----------------------------------------------|--------|
| M1 | Oct 15 – Oct 21 | Framework and FIFO baseline | llama.cpp backend, FIFO with fixed K, HotpotQA ReAct agent, request and task logs, tests pass | Done |
| M2 | Oct 21 – Oct 28 | Policies and tools | KV admission prototype, KV retention (drop / swap), Continuum TTL, live monitoring | Done |
| M3 | Oct 29 – Nov 4 | 24 GB setup | g5.xlarge runs Llama-3.1-8B Q8_0; real KV room measured; dev/test question split | Planned |
| M4 | Nov 5 – Nov 11 | Scenarios ready | S1 long variant (6-example prompt), S2 fan-out agent, S3 chat + background mix; each passes a smoke test | Planned |
| M5 | Nov 12 – Nov 18 | Phase 1 results | FIFO sweeps over K × tier × rate on S1–S3; shared-prefix test; performance curves; main bottleneck explained; best K chosen on dev set | Planned |
| M6 | Nov 19 – Nov 26 | Phase 2 comparison | Policy vs. FIFO vs. best K vs. fixed cache policy on the test set, 3 seeds | Planned |
| M7 | Nov 27 – Dec 3 | Checks and code freeze | Fairness checks, low-benefit cases, ablations; final figures; one command reproduces each table | Planned |
| M8 | Dec 4 – Dec 10 | Submission | 4–6 page report (two-column, 10 pt PDF); scheduler, workload runner, raw data, analysis scripts | Planned |

**Decision points.** At M3, if the real KV room is far from 96k tokens, we
adjust the number of agents so that S1-long still reaches 0.5× to 2× of the
pool. At M6, if the policy does not beat the best fixed K, we use M7 to find
out why (for example, bad KV estimates or swap cost) and report it.
