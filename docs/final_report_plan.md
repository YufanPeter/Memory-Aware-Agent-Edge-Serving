# 最终报告的结构（2026-12-05 确定）

报告用英文写，**12/10 提交**（课程页面；CLAUDE.md、README 里写的是 12/9）。从 Phase 1 测出的瓶颈出发，提出两个方向，**两个方向是并行做的**，各自用自己的术语讲完，
最后用一张对照表和一段总结把两边放在一起。不统一两边的术语。

- **Direction A: Selective KV**：yufan 分支（打补丁的 llama-server，原地删除用过的检索内容）。放在前面。
- **Direction B: KV Lifecycle**：jiawei 分支（不改 server 的 KV 管理器 + TRIM）。压缩 `origin/jiawei:docs/final/report.tex` 改写。

## 课程要求（final report，占总分 25%）

- 内容：问题定义、动机、设计概述、具体方案和实现、评测方法和结果、**related work**；
  还要写**做项目的经验**：遇到的困难、花了很多时间但没成功的尝试、好用的技巧。各部分不规定比例。
- 写作质量也算分：行文清楚、逻辑连贯，图要有用、清楚。
- 格式：**4–6 页**（含图表，不含参考文献；附录算页数）；10pt 字、12pt 行距、双栏、Times 类字体；
  正文和图都放在 7″ 宽 × 9″ 高的版心内；**页码要有**；图表打印出来不放大也能看清；只交 PDF。

## 结构和页数（共 6 页，参考文献另算）

| 节 | 内容 | 页数 |
|---|---|---|
| 1 Introduction | 问题（固定 KV 预算下怎么管理 agent 的 KV）、动机、两个方向、主要结果 | 0.5 |
| 2 Background & Phase 1 recap | 显存瓶颈；由此提出两个方向（各自依据的 Phase 1 发现见下表第一行） | 0.5 |
| 3 Common setup | 两边相同的部分：A10G、Qwen2.5-7B Q4_K_M、llama.cpp b11960、ReAct v3、离线语料、goodput 定义（EM 答对数 / 运行总时间，失败算答错）、质量用逐题配对比较 | 0.3 |
| 4 Direction A: Selective KV | 我们的术语：设计和实现 → 评测方法 → 结果 → 结论。来源 `docs/phase2_ideas.md` §3–4.7 | 1.8 |
| 5 Direction B: KV Lifecycle | jiawei 的术语：设计 → 结果 → 结论。压缩他的报告 | 1.3 |
| 6 Summary | 对照表 + 一段总结 | 0.4 |
| 7 Related work | vLLM / PagedAttention、SGLang / RadixAttention（前缀共享）、agent / 工具调用感知的服务（如 InferCept、Parrot）、KV 压缩和淘汰（如 H2O、SnapKV、StreamingLLM）、上下文压缩（如 LLMLingua）。写之前逐条核对引用 | 0.3 |
| 8 Lessons learned | 困难、没成功的尝试、好用的技巧（见下） | 0.5 |
| 9 Limitations & future work | 按方向分别列 | 0.2 |

**附录也算页数**，所以不单独放附录：复现方式缩成一句话加仓库链接（分支、tag、数据包）；
没采用的方向写进第 8 节；术语对照直接写进第 6 节的对照表。

### 第 8 节 Lessons learned 的素材

- 困难：CUDA 并发下输出不确定，单次运行波动 10–15%，所以要重复多次、事先定好判断规则；
  一开始的收益是对没调好的底座测的（ρ 固定 1.5），调好后 8k 打平；smoke check 修 bug 后，+26% 降到实测值。
- 没成功的尝试：Idea A（按显存压力调整裁剪）；更长检索的场景（离线回放就否掉了）；
  step cap 和 fork 投票（`origin/step-cap-under-pressure`，NO-GO）；B 方向 TRIM 和管理器叠加没有收益；idea B 没做。
- 好用的技巧：prompt 只追加，每一步是下一步的字节前缀；token 数都用 server 返回的；
  先用离线回放筛场景再上 GPU；客户端记账做安全检查，0 次溢出。

## 格式

- 版心 7″ × 9″、10pt、双栏、Times 正好是 USENIX 的模板（`usenix-2020-09.sty`），建议用它，
  加 `\pagestyle{plain}` 打开页码。
- jiawei 的报告和 Phase 1 用的是 `IEEEtran` conference：也是 10pt 双栏 Times，但版心约 7.16″ 宽、
  默认没有页码，要用 IEEEtran 的话需要调版心并打开页码。
- 本机没有 LaTeX，在 Overleaf 编译或装 TeX。

## 第 6 节的对照表（草稿，数字写报告时按冻结的结果核对）

| | A: Selective KV（yufan） | B: KV Lifecycle（jiawei） |
|---|---|---|
| 来自 Phase 1 的哪个发现 | 检索内容是 KV 增长的大头，只有 4.5% 有用；system prompt 每个 slot 各存一份 | 等工具的 agent 占 36–44% 的 KV；fixed K 只能按峰值设 |
| 问题 | agent 的 KV 里，已经读过的内容能不能直接删 | 闲置 agent 的 KV：留着、挪走，还是扔掉 |
| 改不改 llama-server | 打补丁：原地删除、fork 共享 prompt | 不改，只用 HTTP 控制接口 |
| 核心机制 | ρ 准入 + gate；原地删除用过的检索内容（BM25 保留 30%） | 精确记账 + gate、ω 准入、移到主机内存 / 丢到前缀 / 清掉；TRIM |
| 场景 | 16k、70% 长任务；t=0 测容量，突发到达测延迟 | 16k×4、8k×1 等 4 个工作点，t=0 全部放入 |
| 主要结果 | 对比调好的底座：容量 +20.7%；80% 负载下尾延迟 p95 / p99 −22% / −26% | 对比调好的 fixed K：dev +26–34%，test +17–41% |
| 收益从哪来 | 每个 agent 的 KV 变小 → 能同时跑更多 agent → 排队变短 | 主要是 gate（能安全地跑更多 agent）；准入没有额外收益 |
| 质量 | F1 持平（±0.03 内） | F1 持平；TRIM 让 F1 提高 0.03–0.05 |
| 收益很小的情况 | GPU 空闲时（8k 调好后打平）、不可删的任务多时、50% 负载 | 显存宽松时（16k×1、32k×4） |
| 负面结论 | 和文本删除 + 重算比 goodput 打平，原地删除的优势只在单个请求的延迟上 | TRIM 和管理器叠加没有收益 |

表下的总结写三点：
- 两个方向是并行做的，场景和判断规则不同（A：差距 > 2 × 较大 sd；B：Welch p < 0.05 且 bootstrap CI 不含 0），
  数字不能直接相减。
- 共同的结论：删掉读过的内容不伤质量；把 KV 算准就能安全地多放 agent。
- 不能改运行时用 B，能打补丁用 A。

## 两个方向的名字

- **Direction A: Selective KV**（yufan）：在 KV 里原地删除 agent 用过的检索内容。
- **Direction B: KV Lifecycle**（jiawei）：在客户端决定闲置 agent 的 KV 留着、挪走还是扔掉。

正文和对照表里提到某个配置时，前面带上方向名，例如 "Selective KV base"、"Lifecycle ours"，就不会混。

## 待办

- [ ] 和 Jiawei 确认这个结构和分工（A 由 yufan 写，B 由 Jiawei 压缩自己的报告，第 6 节一起写）
- [ ] 选模板（USENIX 或调过版心的 IEEEtran），确认页码和版心
- [ ] 图：每个方向 2–3 张
- [ ] 正文；related work 的引用逐条核对
- [ ] 最后检查：不超过 6 页、有页码、图打印清楚、导出 PDF
