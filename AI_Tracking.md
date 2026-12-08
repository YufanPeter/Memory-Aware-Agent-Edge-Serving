# AI 使用记录（AI Tracking）

本文件记录本项目开发中对 AI 助手的使用情况：做了什么、人做了哪些决定、怎样验证、哪些结果需要谨慎看待。

- 工具：Claude Code（模型 Claude Opus 5.5；2026-11-15 的会话为 Claude Fable 5.2）
- 时间：2026-10（单次长会话，中途有一次上下文压缩）
- 范围：本仓库全部代码、配置、脚本、测试和 README 均由 AI 在用户指导下生成；实验由 AI 在本机（Apple M4 / 24 GB）上运行
- 状态：所有文件尚未提交到 git

## 1. 交互时间线

| # | 用户请求（原意） | AI 的工作 | 用户的决定或纠正 |
|---|---|---|---|
| 1 | 在 HotpotQA 上用小模型和 llama.cpp 搭一个 FCFS 基线，形成可评估调度的体系；说明如何申请 AWS GPU | 写出分层计划（L0 模型 → L5 评测），选定 Qwen2.5-1.5B-Instruct Q4_K_M、llama-server、ReAct agent；写 `docs/aws_gpu.md` | — |
| 2 | 要注意扩展性：模型、推理框架、任务、评测框架以后都要能换 | 改成插件式架构：`@register(kind, name)` + YAML `type:`，层间只通过 `core/types.py` 交互 | 用户提出的架构约束 |
| 3 | Agent 也要按编排、工具、记忆三个维度解耦 | 拆成 `agents/orchestration`、`agents/tools`（含延迟模型和执行器）、`agents/memory` 三个独立目录 | 用户提出的架构约束 |
| 4 | 直白解释 agent 使用场景、测试指标、是否涉及 KV cache | 文字说明（无代码改动） | — |
| 5 | 暂不用 AWS，想实现抢占式调度，列出可选方案 | 提出约 10 种调度方式 | — |
| 6 | 实现 4、5、6、7、8、10 | 实现 RR、SRPT、MLFQ、Agent 级 LAS、内存感知准入/抢占、KV 保留策略（lru/largest/tool_aware × erase/swap）；在真实模型上跑实验 | 用户选定要实现的子集 |
| 7 | 中文总结 | 中文总结报告 | — |
| 8 | 不用再跑实验，写 AI_Tracking.md | 本文件 | 用户决定暂不跑完整 sweep |
| 9 | 类似大公司做一个可观测平台：SLO、KV cache 等监控指标、Agent 调度链路、实时占用并可查链路（2026-10-20，新会话） | 计划后实现横切的 `observability/` 层（事件流 → Prometheus 指标 / OpenTelemetry 链路 / SLO），docker compose 部署 Prometheus + Jaeger + Grafana，看板由 SLO YAML 生成，`replay.py` 回放历史运行 | 用户选定业界标准栈、需要回放、SLO 用 YAML 配置 |
| 10 | 现在的场景太简单，有没有别的场景；选定先做轨迹回放（2026-10-28） | 列出 4 类场景；实现 SWE-agent 轨迹回放：`tasks/traces`、`orchestration: replay`、`GenerationRequest.ignore_eos`、转换脚本 `scripts/convert_swe_traces.py`、`phase2_traces*.yaml` | 用户选定场景，并同意下载一个 89 MB 的数据分片 |
| 11 | 解释最新代码、看分支图；pull 远程主线；设计更大的场景给 KV cache 造成压力；看过设计后回复“按计划开始”（2026-11-15，新会话） | pull：把检出换到 `tianyu` 分支并快进本地 `main`，未提交的改动不动。设计：判据 κ = K\* × c̄ × r ÷ P 和场景 S4（SWE-agent 轨迹、上下文上限 32k、24 slot、池保持设备真实大小）。实现：`workloads/sizing.py`、`scripts/size_scenario.py`、`scripts/bench_idle_kv.py`、`s4_*` 实验配置、`schedulers/continuum_mem.yaml`、按任务选 agent（`tasks.<name>.agent`）。运行：模拟后端跑 L1、L2 和混合舰队；Mac 上真实模型跑一个缩小的点 | 用户决定 pull 和“要更大的场景”；AI 先给出设计和三个选项，用户选“按计划开始（在 agentserve 上做）” |

## 2. AI 生成的主要内容

- **框架**：`agentserve/core`（类型、注册表、事件日志、配置合并与 sweep 展开）、`runner.py`、`experiments/run.py`
- **后端**：`backends/llamacpp.py`（启停 llama-server、流式 `/completion`、slot save/erase/restore）；`backends/fake.py`（模拟 llama.cpp 实测行为，用于无模型测试）
- **调度**：`schedulers/` 下的 FCFS 基线、分段抢占机制、slot 固定与 KV 记账、在线估计器、5 种抢占策略、4 种保留策略
- **任务与 agent**：HotpotQA 数据加载、离线 search/lookup 工具、ReAct 与 single-shot 编排、full_history 与 sliding_window 记忆、工具延迟模型
- **负载、评测、监控**：到达过程、任务混合、EM/F1、系统指标与公平性指标、进程内存与后端探针、画图脚本
- **配置、脚本、文档**：`configs/`、`scripts/`、`README.md`、`docs/aws_gpu.md`
- **测试**：`tests/test_layers.py`、`tests/test_policies.py`、`tests/test_observability.py`，共 37 个，全部通过
- **轨迹回放负载**：`tasks/traces/task.py`、`agents/orchestration/replay.py`、两个后端的 `ignore_eos`、`scripts/download_swe_traces.sh` 与 `convert_swe_traces.py`、`configs/{tasks,agents,workloads}/` 下的回放配置、`tests/test_traces.py`
- **可观测平台**：`agentserve/observability/`（事件 → span / 指标的纯函数转换、Prometheus 与 OTLP 导出器、OpenMetrics 回填、SLO 计算）、`monitors/occupancy.py`、`deploy/observability/`（compose、Prometheus 规则、Grafana 看板生成器 `gen.py`）、`experiments/replay.py`、`docs/observability.md`

## 3. 人工决策点

- 架构上的松耦合分层，以及 agent 三维解耦，由用户提出。
- 暂不使用 AWS，先在本机实现抢占式调度，由用户决定。
- 从 AI 列出的方案中选择实现 #4、#5、#6、#7、#8、#10，由用户决定。
- 可观测平台采用 OTel + Prometheus + Jaeger + Grafana、支持回放历史结果、SLO 阈值写在 YAML 中，由用户决定。
- 暂不运行完整的 `phase2_policies` / `phase2_retention` sweep，由用户决定。
- 场景 S4 在 agentserve（`tianyu` 分支）上实现，而不是团队主线的 edgeserve；本次不提交、不推送。由用户在 AI 列出的选项中决定。

## 4. 验证方式

- **单元/行为测试**：用 fake 后端验证层间契约、每种策略的排序行为（如短请求能抢占长请求）、分段输出与一次性输出一致、跨段停止符、溢出断崖与 mem_aware 的对比、erase/swap 模式、tool_aware 选择被驱逐者。
- **对 llama.cpp 行为的实测**（build 11429），而不是凭文档假设：
  - `/v1/chat/completions` 不能续写 assistant 前缀，改用 `/apply-template` + `/completion`
  - `id_slot` 可固定 slot；slot save/erase/restore 可用，存盘约 28 KB/token；restore 需要空闲 KV 单元
  - 运行中请求的 KV 溢出时，所有在跑请求一起返回 HTTP 500
  - `/metrics` 没有 KV 用量指标
- **真实模型实验**：Phase 1 冒烟（8 任务，K=1/4）、调度策略冒烟（7 种策略各 8 任务）、`phase2_memory`（30 任务，KV 池 6144 token）。
- **场景 S4（2026-11-15）**：测算工具的预测和实际运行对账（同一批工具延迟、同样的上下文增长，见 `tests/test_sizing.py`）；模拟后端上 L1、L2 各 7 个策略和混合舰队 5 个策略全部跑通，结果符合预期（不带准入的策略在 K=8 丢掉约一半任务，带准入的 48 个全部完成）；`scripts/bench_idle_kv.py` 在本机实测闲置 KV 对解码速度的影响；真实模型跑通一个缩小的点（12 个 agent、8k 上限、16k 池、8 slot，12 个全部完成，实测速率与测算所用速率一致）。测试 67 个全部通过。

## 5. AI 出错并被修正的地方

| 问题 | 发现方式 | 修正 |
|---|---|---|
| 配置继承时，被覆盖的 section 和旧 section 合并，换了 `type` 后旧参数残留 | 运行时报错/结果不对 | 带 `ref:` 或换了 `type` 的子配置改为整体替换 |
| Agent EM 为 0：模型照抄工具说明里的占位符 `search[entity]` | 质量检查实验 | 工具说明改为具体示例，增加两跳推理提示；EM 0.25，F1 0.34 |
| FCFS 任务准入存在竞态 | 测试失败 | 增加预留计数 |
| fake 后端没有为运行中请求预留 KV，模拟不出溢出 | 测试未触发预期行为 | 增加 `reserved` 记账 |
| mem_aware 多个实例共享状态 | 代码审查 | 改为 mixin 组合 |
| sweep 点名称重复，结果目录互相覆盖 | 检查结果目录 | 名称包含 K/模式/保留策略，重复时加 `#i`，加唯一性测试 |
| swap 模式一半任务失败：先恢复后腾空间 | 真实模型实验（15/30 失败） | 先腾空间再恢复，恢复失败退回重算；保留旧 slot 以复用共享前缀 |
| `--set` 传入带 `ref:` 的值报 KeyError | 运行实验 | 增加 `config.resolve` |
| occupancy 监控的嵌套字段 `inflight` 和 scheduler_state 的数值列重名，summary 计算崩溃 | 演示实验失败 | 字段改名为 `running_requests`，并在文档中注明 |
| 同一 point 用 `--force` 重跑时，确定性 trace id 相同，两次运行的 span 合进同一条 trace | 在 Jaeger 中检查 trace | trace id 加入运行开始时间 `wall_t0` |
| 子 span 比父 span 早几微秒（两次读时钟） | 测试 | TraceBuilder 把子 span 限制在父 span 区间内 |
| 甘特图行没有按 task_id 排序（Prometheus 按整组标签排序，mix 在前） | 浏览器检查 Grafana | 查询改为 `max by (task_id)` |
| sweep 最后一个点结束后进程立即退出，最后约 1 秒的指标没被抓取（完成数 11 对 12） | 真实模型实时导出后与 summary 对账 | Prometheus 导出器 stop 时等待一次抓取（最多 3 秒，仅在有抓取方时） |
| Jaeger 2.21 去掉了 Grafana Jaeger 数据源使用的 v1 查询 API，看板中 trace 搜索返回 404 | 调用 Grafana 数据源 API | 固定 Jaeger 2.20.0（逐版本验证 v1 API） |
| 混合运行的 EM/F1 把没有评分的回放任务按 0 分计入，质量被拉低一半 | 新写的混合舰队测试失败 | 质量分只对有评分的任务取平均；没有评分的分组为 NaN |
| S4 的 κ 按全部 400 条轨迹算（1.47），但一次运行只抽 48 条，实际 κ 随种子在 1.15–1.47 之间 | 用测算工具对真实配置逐个种子计算 | 配置注释和 README 写明两组数字，并要求读结果前先对该次运行测算 |
| README 初稿写“真实 token 数比估计高 18%”：把调度器入队时的在线估计当成了轨迹的静态估计 | 用真实运行逐任务对比 | 改为实测值 0.88–1.02 倍 |
| 模拟配置只覆盖了 `sweep` 里的到达速率，父配置的调度器列表被整体替换掉，只剩 3 个点 | 展开 sweep 时点数不对 | 在模拟配置里重复调度器列表并加注释 |
| 低估了本机速度的影响：以为基准测试几分钟能跑完，实际本机处于电池供电 + 省电模式，16k token 的 prefill 要 1–7 分钟，中途电脑还多次休眠 | 命令超时、查看服务器日志和电源状态 | 转后台运行并申请保持唤醒；真实模型只跑缩小的点，并在文档里注明速率不可用于定规模 |

## 6. 结果的可信度与局限

- 所有真实模型结果都只有 1 个 seed，每组最多 30 个任务，只能看趋势。
- FCFS 的延迟只统计完成的任务，和 mem_aware 不能直接比较。
- `phase2_memory` 中 mem_aware + LAS 那一行是在修复 swap/restore bug 之前跑的，需要重跑。
- erase 模式下调度器的 KV 估计有一次超过池子约 10%（prompt 长度是估计值）。
- 轻负载下各策略差别很小，策略间的真正对比需要完整 sweep 和多个 seed，目前尚未运行。
- 轨迹回放的工具延迟是按命令类别假设的分布（数据集没有计时），回复长度按 3.6 字符/token 估计；它复现的是负载形状，不是 agent 质量。真实模型上只跑过冒烟测试（4 个任务、上下文上限 6k、前 2 个调度点）：每步输出长度与轨迹记录完全一致，prompt 逐步增长且前缀缓存命中；完整的 `phase2_traces` 尚未运行。
- HotpotQA 质量（EM/F1）受 1.5B 小模型限制，只用于确认调度没有破坏输出，不代表 agent 能力上限。
- 场景 S4：κ 用到的速率（prefill 4000 tok/s、每路解码 35 tok/s、K\*=8）是按 A10G 级 GPU 假设的，没有在目标机器上实测；工具延迟仍是假设，“长工具调用”一档更是人为设定。模拟后端的结果只说明场景产生了预期的压力，不能当实验结论。真实模型只跑了一个缩小的点（池又缩回 16k），S4 还没有在真实模型上按完整规模跑过。本机基准在省电模式下测得，噪声约 ±30%，“闲置 KV 不拖慢解码”的结论需要在目标 GPU 上重测。

- 可观测平台的验证：用 fake 后端做实时导出，回放真实模型的 `phase2_memory`；Prometheus 中回填的完成数、前缀命中率、prefill token 与 `summary.csv` 逐项一致，SLO 看板与 `slo_*_attainment` 一致，Grafana 看板和 Jaeger 链路在浏览器中检查过。真实 llama.cpp（`phase2_memory` 前 4 个点、每点 12 个任务）实时导出后，Prometheus 中的完成数、前缀命中率、swap 驱逐数、exemplar 和 Jaeger 链路均与 summary 对上（修复最后一次抓取问题后）。

## 7. 复现

```bash
uv sync
scripts/setup_llamacpp.sh && scripts/download_model.sh && scripts/download_hotpotqa.sh
uv run pytest                                                          # 67 passed（2026-11-15）
uv run python experiments/run.py configs/experiments/phase2_memory.yaml
uv run python experiments/run.py configs/experiments/phase2_policies.yaml    # 尚未运行
uv run python experiments/run.py configs/experiments/phase2_retention.yaml   # 尚未运行
uv run python scripts/size_scenario.py configs/experiments/s4_fleet.yaml          # S4 的 κ，不需要模型
uv run python experiments/run.py configs/experiments/s4_fleet_fake.yaml --limit 7   # S4，模拟后端
uv run python experiments/run.py configs/experiments/s4_fleet.yaml --limit 7        # S4，真实模型，尚未运行
```
