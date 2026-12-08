# 有限显存下的 Agent 调度：参考论文

整理时间 2026-10-27。挑选标准：能直接映射到本项目 L2 Scheduler 的 `admit_task / pick_next / on_complete` 和 KV retention 接口，或者提供可以复现的指标定义。

标注：**[已核]** 表示本次整理时在 arXiv、会议页面或 PMLR 上核对过标题和出处；**[经典]** 表示领域内引用很多、出处广为人知，但这次没有逐篇重新打开核对。

---

## 1. 和代码的对应关系（先看这一节）

| 本仓库实现 | 对应论文 | 说明 |
|---|---|---|
| `fcfs`（固定 K） | Orca、vLLM；Dai–Deng–Li–Peng 2025 | 后者证明 work-conserving 的 FCFS 类策略能达到最大吞吐，是 FCFS 作为强基线的理论依据 |
| `srpt` | Fu et al. NeurIPS'24（LTR）；Jaillet et al. MC-SF | 基于预测长度的最短优先；MC-SF 是带 KV 约束的版本 |
| `mlfq`（skip-join） | FastServe | 直接来源 |
| `las` | Autellix PLAS | 程序级 attained service，直接来源 |
| `mem_aware`（准入 + 抢占，erase/swap） | vLLM 的 recompute/swap 抢占；Ao et al. WAIT；Jaillet et al. MC-SF | headroom 准入相当于 WAIT 的阈值准入，但没有理论保证 |
| `retention: tool_aware` | InferCept、Continuum、Tokencake、MORI、KVFlow | 按"什么时候会回来"决定驱逐谁 |
| `retention: lru` | SGLang RadixAttention 默认 LRU | KVFlow 和 CacheScout 都以它作为要击败的基线 |
| `program_fcfs` + `retention: ttl` | Continuum | 已实现，见 `agentserve/schedulers/ttl.py`，配置为 `configs/schedulers/continuum.yaml` |
| `metrics/waste.py`（`mem_waste_*`） | InferCept Eq. 1–3 | 已实现，按 tool-call 间隙离线计算显存浪费 |

还没有实现、但值得做的：
- **min-waste 在线决策**（InferCept）：现在只有事后的 oracle 指标，还没有在线选择 preserve/discard/swap 的策略
- **按空闲程度分层放置**（MORI）

---

## 2. Agent / 多轮 / 工具调用场景（与本项目最相关）

### InferCept: Efficient Intercept Support for Augmented LLM Inference — ICML 2024 **[已核]**
Abhyankar, He, Srivatsa, H. Zhang, Y. Zhang. [arXiv 2402.01869](https://arxiv.org/abs/2402.01869v2) · [PMLR](https://proceedings.mlr.press/v235/abhyankar24a.html) · 代码 github.com/WukLab/InferCept
- 请求在工具调用（intercept）处暂停时，KV 有三种处理方式：**preserve**（留在显存）、**discard**（丢掉，回来时重算）、**swap**（换到 CPU）。
- 核心是 *min-waste*：按"显存占用 × 时间"估计每种方式浪费的显存，选浪费最小的那种。
- 对本项目：与 `mode: erase / swap` 和 `tool_aware` 一一对应。它定义的"GPU memory waste"指标可以直接从 `events.jsonl` 里算出来。

### Continuum: Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live — ICLR 2026 **[已核]**
Hanchen Li, Qiuyang Mang, …, Ion Stoica（UC Berkeley）。[arXiv 2511.02230](https://arxiv.org/abs/2511.02230v1) · [ICLR](https://iclr.cc/virtual/2026/10012473) · 代码 github.com/Hanchenli/vllm-continuum
- 对以工具调用结尾的请求，把 KV 钉在显存里一段 TTL。TTL 由"重新加载的代价"和"驱逐后可能产生的排队延迟"共同决定。
- 搭配**程序级 FCFS**：已经在运行的 agent，后续轮次优先于新到的 agent。
- 动机数据：调度空泡导致的等待最高可占 agent 总延迟的 58.2%。评测用 SWE-Bench 和 BFCL，模型是 Llama-3.1 8B/70B。
- 对本项目：机制简单，llama.cpp 上可以实现（TTL 到期后 erase 或 save 这个 slot），**很适合作为 Phase 2 的候选策略**。

### Autellix: An Efficient Serving Engine for LLM Agents as General Programs — 2025 **[已核]**
[arXiv 2502.13965](https://arxiv.org/abs/2502.13965)（UC Berkeley 等）
- 把 agent 看成程序来调度。**PLAS**：单线程程序按程序累计已获得的服务排序，不需要预知工作量。**ATLAS**：多线程 DAG 取各线程累计服务的最大值，相当于近似关键路径。
- 对本项目：`las` 已经实现了 PLAS；如果以后有并行工具调用，可以扩展成 ATLAS。

### KVFlow: Efficient Prefix Caching for LLM-Based Multi-Agent Workflows — NeurIPS 2025 **[已核]**
[arXiv 2507.07400](https://arxiv.org/abs/2507.07400v1) · [NeurIPS](https://neurips.cc/virtual/2025/poster/119883)
- 用 Agent Step Graph 给每个 agent 估一个 steps-to-execution，驱逐离下次执行最远的 KV，并提前把即将运行的 agent 的 KV 从 CPU 预取回显存。
- 对本项目：是 `tool_aware` 的"图版本"。workload 固定时可以直接拿来用。

### Tokencake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications — 2025 **[已核]**
[arXiv 2510.18586](https://arxiv.org/abs/2510.18586v1)
- 时间维度：工具调用期间把 KV 卸载到 CPU，agent 恢复前预取回来。空间维度：动态划分显存，保护关键路径上的 agent，避免 "critical inversion"（不重要的 agent 挤掉关键 agent 的 KV）。

### MORI: Exploiting Tool-Call Idle Windows for Offloading in Agentic Systems — 2026 **[已核]**
Xia, Hanchen Li, …, Ion Stoica。[arXiv 2606.00866](https://arxiv.org/abs/2606.00866)
- "空闲是相对的"：按空闲程度给所有程序排序，最忙的留在 HBM，最闲的放到 DRAM，分界线按两层容量比移动，每一层各自做准入控制。评测用的是 Claude Code 的编码 agent trace。

### CacheScout: Learning Agent Execution for KV-Cache Management in Agentic Serving — 2026 **[已核]**
[arXiv 2608.14624](https://arxiv.org/abs/2608.14624)（Junchen Jiang 组等）
- 在线学习 agent 之间的执行转移，不需要预先给定工作流图，用学到的模型指导驱逐和预取。是 KVFlow 的"免图"版本。

### Parrot: Efficient Serving of LLM-based Applications with Semantic Variable — OSDI 2024 **[已核]**
[USENIX](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan) · [arXiv 2405.19888](https://arxiv.org/abs/2405.19888v1)
- 用 Semantic Variable 暴露多次 LLM 调用之间的依赖，从而按应用级目标调度。这是"按应用而不是按请求调度"的早期代表。

### Conveyor: Efficient Tool-aware LLM Serving with Tool Partial Execution — 2024 **[已核，出处未确认]**
[arXiv 2406.00059](https://arxiv.org/pdf/2406.00059)
- 解码还没结束时就开始执行工具，把工具延迟和解码重叠起来。

### Pensieve: Stateful LLM Serving — EuroSys 2025 **[已核]**
Lingfan Yu, Jinkun Lin, Jinyang Li（NYU）。[arXiv 2312.05516](https://arxiv.org/abs/2312.05516)
- 多轮对话把 KV 保留在 GPU/CPU 两级缓存里，避免每一轮都重算历史。是多轮 KV 保留的基础工作。

### SMetric: Balanced Session-centric Scheduling for Serving Agents — 2026 **[已核]**
[arXiv 2607.08565](https://arxiv.org/pdf/2607.08565)（上海交大、阿里百炼）
- 生产 trace 显示 agent 请求中 KV 可复用的 token 超过 80%（chat 只有 54–62%）。会话的首个请求按负载均衡路由，后续请求按缓存亲和路由。这是集群层面的工作，主要价值是可以引用的 workload 特征。

---

## 3. 显存受限的单机 / 边缘场景

### EdgeAgent: On-Device LLM Inference for Multi-Agent Systems on CPU-GPU Unified Memory — 2026 **[已核]**
Long et al.（中山大学、中国移动）。[arXiv 2610.03394](https://arxiv.org/abs/2610.03394)
- **在 Apple M4 上评测**，硬件和本项目的开发机相同。工具调用卡住的 agent 会被异步 suspend-and-yield 换出；按序列的可预测程度给各 agent 分配投机解码的 draft 预算。在工具延迟很长的情况下加速 1.77×。
- 对本项目：最直接的边缘相关工作，可以作为 related work 和 baseline 思路。

### JointServe: Serving Multi-Model Agents on Memory-Constrained GPUs — 2026 **[已核]**
[arXiv 2610.19822](https://arxiv.org/abs/2610.19822v1)
- 把模型权重和 KV 放进同一个显存预算统一调度，包括基于意图的预取、局部驻留，以及为活跃会话的 KV 预留带宽。只有在多模型 agent 场景下才用得上。

### Agent.xpu: Scheduling Agentic LLM Workloads on Heterogeneous SoC — 2025 **[已核]**
[arXiv 2506.24045](https://arxiv.org/abs/2506.24045)
- 端侧同时跑前台（reactive）和后台（proactive）agent：prefill 放 NPU、decode 放 iGPU，做细粒度抢占，并用 slack-aware piggybacking 保证前台延迟。

---

## 4. 带 KV 显存约束的调度理论（Phase 2 的"可证明"依据）

### Online Scheduling for LLM Inference with KV Cache Constraints — 2025 **[已核]**
Jaillet, Jiang, Mellou, Molinaro, Podimata, Zhou（MIT / MSR）。[arXiv 2502.07115](https://arxiv.org/abs/2502.07115v4)
- 用整数规划给出事后最优的基准，并证明一般情况下确定性在线算法没有有界竞争比。
- 实用算法 **MC-SF**（Memory Constrained Shortest First）：先保证已经在跑的请求继续跑，再按最短优先补满批次，同时检查整个生成过程中的 KV 峰值不超预算。
- 对本项目：可以视为 `mem_aware(order=srpt)` 的理论化版本。区别在于它检查的是未来的 KV 峰值，而不只是当前占用。

### Optimizing LLM Inference: Fluid-Guided Online Scheduling with Memory Constraints — NeurIPS 2025 **[已核]**
Ao, Luo, Simchi-Levi, Wang。[arXiv 2504.11320](https://arxiv.org/abs/2504.11320v2) · [NeurIPS](https://neurips.cc/virtual/2025/135807)
- 用流体模型推出均衡状态下的批次组成和稳定域。**WAIT** 是阈值准入：在 decode 阶段边界把请求压住，等显存足够安全时再放行，从而避免驱逐。**Nested WAIT** 处理输出长度未知的情况，并留安全余量。
- 对本项目：`headroom` 现在是手工设定的常数，WAIT 给出了按负载推导阈值的方法。

### Throughput-Optimal Scheduling Algorithms for LLM Inference and AI Agents — 2025 **[已核]**
J.G. Dai, Tianze Deng, Yueying Li, Tianyi Peng。[arXiv 2504.07347](https://arxiv.org/abs/2504.07347v1)
- 证明 work-conserving 调度器（批次能填满就填满）可以达到最大吞吐。Orca 和 Sarathi-Serve 属于这一类，原版 vLLM 和 FasterTransformer 不一定稳定。v2 扩展到了 agent 的 DAG 和 fork-join 结构。
- 对本项目：可以用来解释为什么"最优的固定 K"是一个很强的基线。

### Robust Online Scheduling with Predictions（Jaillet 等人的后续工作）— 2025 **[已核]**
[arXiv 2508.14544](https://arxiv.org/pdf/2508.14544v1)
- 只知道输出长度的预测区间时，竞争比为 O(log(α⁻¹))。

---

## 5. 通用 LLM serving 调度（背景和基线来源）

| 论文 | 出处 | 要点 |
|---|---|---|
| Orca | OSDI'22 **[经典]** | iteration-level（continuous）batching |
| vLLM / PagedAttention | SOSP'23 **[经典]** | 分页 KV；显存不足时按 FCFS 抢占，用 recompute 或 swap 恢复 |
| Sarathi-Serve | OSDI'24 **[经典]** | chunked prefill + stall-free batching |
| FastServe | arXiv 2023 **[经典]** | skip-join MLFQ，主动把 KV 换出到主机内存 |
| Efficient LLM Scheduling by Learning to Rank | NeurIPS'24 **[已核]** [链接](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6c8985579293e0209bdaa4f21bb1d237-Abstract.html) | 不预测绝对长度，只预测相对排序（OPT-125M + ListMLE）来近似 SJF |
| Llumnix | OSDI'24 **[已核]** [arXiv](https://arxiv.org/pdf/2406.03243) | 跨实例做 KV 实时迁移，用于负载均衡和降低抢占 |
| VTC: Fairness in Serving LLMs | OSDI'24 **[经典]** | Virtual Token Counter 公平调度，可作为多租户 agent 的公平性指标 |
| Andes | arXiv 2024 **[经典]** | 面向流式输出的 QoE 指标和抢占式调度 |
| SGLang / RadixAttention | NeurIPS'24 **[经典]** | 前缀树 KV 复用 + LRU 驱逐 + cache-aware 调度 |
| CachedAttention (AttentionStore) | USENIX ATC'24 **[经典]** | 多轮对话 KV 在 HBM/DRAM/SSD 三级保存 |
| DistServe / Mooncake | OSDI'24 / FAST'25 **[经典]** | prefill 和 decode 分离；以 KV 为中心的调度。单机边缘场景用不上，只作为背景 |

---

## 6. 论文常用指标（对照 `metrics/` 和 `summary.json`）

| 指标 | 用到的论文 | 本仓库现状 |
|---|---|---|
| 任务 / 程序完成时间 JCT（p50/p95/p99） | Autellix、Continuum、MORI | 已有：task latency |
| TTFT、TPOT / normalized latency（s/token） | vLLM、Sarathi、CacheScout | 已有 TTFT；normalized latency 可以从 events 算出 |
| SLO attainment / goodput | DistServe、Andes | 已有 `slo_*_attainment` |
| 显存浪费（KV token × 空闲时长） | InferCept | 已实现：`mem_waste_{preserve,discard,swap}_tok_s`、`mem_waste_pct`、`mem_waste_oracle_tok_s` |
| 重算 token 数、swap 字节数、驱逐次数 | InferCept、Tokencake、vLLM | 部分已有（evict/restore 事件），建议在 summary 中汇总 |
| 前缀缓存命中率 | KVFlow、CacheScout、SMetric | 已有：prefix-cache hit ratio |
| 调度空泡 / 轮间等待占比 | Continuum（最高 58.2%） | 可以从 queueing 时间与 task latency 的比值算出 |
| 公平性（服务差、slowdown 方差） | VTC、Autellix | 已有 per-mix slowdown |

---

## 7. Phase 2 选题建议

在 llama.cpp 上可行性最好、agent 特色也最鲜明的是 **Continuum 式的程序级 FCFS + TTL 保留**，再结合 **InferCept 的 min-waste 三选一**（preserve / erase / swap = slot save/restore）：
- 只需要在 `retention` 层加一个新实现，再加一个 `order: program_fcfs`，不必改动其他层。
- 对照组：`fcfs` 固定 K 的最佳值、`las`（Autellix）、`mem_aware + lru`。
- 新增一个"显存浪费"指标，正好用来说明策略的收益来自哪里。

如果想要理论成分，可以把 `headroom` 换成 Ao et al. 的 WAIT 阈值，或者 Jaillet 的 MC-SF 未来峰值检查，作为 `mem_aware` 的一个准入变体。
