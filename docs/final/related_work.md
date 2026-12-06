# Related work 素材（2026-12-04 整理）

BibTeX 在 `docs/final/references.bib`。每条的标题、完整作者名单、年份、发表处都对过 arXiv 摘要页或会议页。
报告里 related work 只有约 0.3 页，下面标 ★ 的是建议放进正文的，其余备用。

## 1. 和 Direction A 最接近的工作（都是 2026 年的，算 concurrent work，必须引用并写清区别）

| 论文 | 做什么 | 和我们的区别 |
|---|---|---|
| ★ Leyline (Ma et al., arXiv 2606.01065, 2026-05) | 由 policy 发指令删掉或替换 KV 里的一段；可以原地拼接（用闭式公式修正 RoPE 位置，后面的 token 不重算），也可以裁掉前缀后重算。在 debug-gym 上评测 | 机制几乎相同（我们用 `seq_rm` + `seq_add`）。区别：我们针对的是多个 agent 共用一个固定 KV 池、需要准入控制的场景，目标是 goodput；我们还和文本删除 + 重算做了对照，结果是 goodput 打平，原地删除只在单个请求的延迟上占优 |
| ★ Contexture (Hong et al., arXiv 2611.26980, 2026-11-20) | 在运行时，用工具调用的信息找出已被后续操作覆盖的工具输出，再根据共享 KV 的压力决定什么时候删。比较对象有 observation masking、AgentDiet、Continuum | 目标和我们最像：都是为了在共享 KV 下提高吞吐而删旧的工具输出。摘要里提到要牺牲已缓存的计算，看起来是删文本后重算；我们是原地删除，不重算。另外他们在 H100 上，我们在 A10G + llama.cpp 上 |
| ★ IntentKV (Li, Lou, Li, arXiv 2606.09916) | 用学出来的打分器给历史 token 打分，原地剪掉分低的（把它们重定向到一个哑 slot，RoPE 不动），和前缀缓存兼容 | 他们是 token 级、需要训练的打分；我们是按句子删、BM25、不训练，而且只删已经用过的检索内容。注意：ACL 2026 有一篇同名论文（Zhao et al.），不要引错 |
| AgentKV (Liu et al., ICML 2026) | 按 think / act / tool 等阶段分别保留 query，用来给 KV 打分，在线压缩保留下来的 KV page，跑在 SGLang 上 | 注意力打分类的方法；我们不看 attention，按检索内容的相关性删 |
| Penelope (Fan et al., arXiv 2611.00391) | 在 SGLang 里给 agent 做 KV 淘汰：从剩余历史的开头开始删，保留共享前缀和缓存的后缀，缺的段重算 | 淘汰后要重算，我们不重算 |

## 2. 面向 agent / 工具调用的服务系统

- ★ **InferCept** (Abhyankar et al., ICML 2024)：工具调用打断生成时，在保留、换出、丢弃 KV 之间选浪费最小的。最接近 Direction B 的 lifecycle 思路；Direction A 也可以拿它当背景（工具调用期间的 KV 浪费）。
- ★ **Continuum** (Li et al., ICLR 2026，arXiv 上没有写发表处，ICLR 2026 有它的页面)：工具调用期间按 TTL 把 KV 钉在 GPU 上，超时就淘汰。整段保留或整段丢，不删其中一部分。
- **Autellix** (Luo et al., NSDI 2026)：按 program 调度 LLM 调用，只做调度，不管 KV。
- **Parrot** (Lin et al., OSDI 2024)：用 semantic variable 表达应用结构，做跨请求的优化和前缀共享。
- **KVFlow** (Pan et al., NeurIPS 2025, UCSD)：按多 agent 工作流的步骤图决定前缀缓存的淘汰和预取。
- **CONCUR** (Chen et al., arXiv 2601.22705)：按缓存压力控制同时跑的 agent 数，和我们的 ρ 准入加 gate 思路接近，可以在 base 部分一句话带过。

## 3. 服务引擎和 KV 复用

- ★ **vLLM / PagedAttention** (Kwon et al., SOSP 2023)，★ **SGLang / RadixAttention** (Zheng et al., NeurIPS 2024)：分页 KV 和前缀共享。我们用的是 llama.cpp 的统一 KV 池，用 fork 补丁共享 system prompt。
- ★ **llama.cpp** (b11960)：我们的运行时；原地删除复用了它 context shift 用的 `seq_rm` / `seq_add`。
- **CachedAttention** (Gao et al., ATC 2024)：多轮对话的 KV 分层存储；截断时把位置编码解耦，让已存的 KV 还能用（和我们修正 RoPE 的做法有关）。
- **Prompt Cache** (Gim et al., MLSys 2024)、**CacheBlend** (Yao et al., EuroSys 2025)、**EPIC** (Hu et al., ICML 2025)：复用不在前缀位置的 KV 段，说明 KV 段可以在位置上挪动。可以合成一句话引用。

## 4. 通用 KV 压缩和淘汰

- ★ **H2O** (Zhang et al., NeurIPS 2023)、★ **SnapKV** (Li et al., NeurIPS 2024)、★ **StreamingLLM** (Xiao et al., ICLR 2024)：按注意力或位置在 token 级淘汰，针对单个长序列。我们按语义选（只删已经用过的检索内容），按句子删，删的时机由多 agent 共享池的内存压力决定。

## 5. 文本层面压缩上下文（就是我们"文本删除 + 重算"这条基线所属的方法）

- ★ **LLMLingua** (Jiang et al., EMNLP 2023)：用小模型删掉不重要的 token。
- ★ **The Complexity Trap** (Lindenbauer et al., NeurIPS 2025 DL4C workshop)：在 SWE-agent 上，直接遮掉旧的 observation 和让 LLM 做摘要效果一样好，成本减半。这支持我们的发现：删掉读过的检索内容不伤质量。
- **ACON** (Kang et al., ICML 2026)：自动优化压缩 observation 和历史的规则，峰值 token 降 26–54%。
- **AgentDiet** (Xiao et al., FSE 2026)：用一个额外的 LLM 删掉轨迹里没用或过期的内容，输入 token 降 40–60%。
- **TokenPilot** (Xu et al., EMNLP 2026 Findings)：在文本层面压缩，同时注意保持前缀稳定，减少前缀缓存失效。

这些方法都改文本，所以都要重算或者让前缀缓存失效。我们的结果是：在 16k 的 A10G 上，原地删除和文本删除 + 重算的 goodput 打平，差别只在单个请求的 TTFT / TPOT 上。

## 6. 工作负载

- ReAct (Yao et al., ICLR 2023)、HotpotQA (Yang et al., EMNLP 2018)、BM25 (Robertson & Zaragoza, 2009)。放在 Common setup 里引用，不放进 related work。

## 写 related work 时的定位（草稿思路）

1. 现有的 agent 服务系统（InferCept、Continuum、Autellix）把一个 agent 的 KV 当成一个整体，只决定留着、挪走还是丢掉；Direction B 属于这一类。
2. KV 淘汰（H2O、SnapKV、StreamingLLM）在 token 级、按注意力删，目标是单个长序列；文本压缩（LLMLingua、observation masking、ACON）改 prompt，所以要重算。
3. 同期工作 Leyline、Contexture、IntentKV 也在删 agent KV 里的旧内容。我们的不同之处是：边缘场景（A10G + llama.cpp、固定 KV 预算、多个 agent 共用一个池），把删除和 KV 准入结合起来；还给出了一个负面结论：原地删除相比文本删除 + 重算，goodput 上没有优势，优势只在单个请求的延迟上。

## 来源

- Leyline https://arxiv.org/abs/2606.01065 · Contexture https://arxiv.org/abs/2611.26980 · IntentKV https://arxiv.org/abs/2606.09916
- AgentKV https://arxiv.org/abs/2609.14872 , https://icml.cc/virtual/2026/75143 · Penelope https://arxiv.org/abs/2611.00391
- CONCUR https://arxiv.org/abs/2601.22705 · TokenPilot https://arxiv.org/abs/2606.17016
- Continuum https://arxiv.org/abs/2511.02230 , https://iclr.cc/virtual/2026/10012473 · ACON https://arxiv.org/abs/2510.00615 , https://proceedings.mlr.press/v306/kang26b.html
- Autellix https://arxiv.org/abs/2502.13965 , https://www.usenix.org/system/files/conference/nsdi26/nsdi26spring_luo_prepub.pdf
- InferCept https://proceedings.mlr.press/v235/abhyankar24a.html · Parrot https://www.usenix.org/conference/osdi24/presentation/lin-chaofan
- KVFlow https://neurips.cc/virtual/2025/poster/119883 · CachedAttention https://www.usenix.org/conference/atc24/presentation/gao-bin-cost
- Prompt Cache https://mlsys.org/virtual/2024/poster/2643 · CacheBlend https://arxiv.org/abs/2405.16444 · EPIC https://proceedings.mlr.press/v267/hu25j.html
- H2O https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract.html · SnapKV https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract.html · StreamingLLM https://iclr.cc/virtual/2024/poster/18794
- LLMLingua https://aclanthology.org/2023.emnlp-main.825 · Complexity Trap https://arxiv.org/abs/2508.21433 · AgentDiet https://arxiv.org/abs/2509.23586
