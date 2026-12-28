# 第 15 轮科研组会摘要（周期 4 第 3 轮：推翻真实系统直觉与寻找反例）

**日期：** 2026-12-28 | **探索分支：** `explore/semcom-lead-20261227` | **代码与脚本：** [run_r15_p1.py](../../../experiments/R15-P1_sql_session_coding/run_r15_p1.py)  
**本轮结论：** **淘汰维持（`UPHOLD KILL`，3/7 门通过；确认集全部封存 `0/17`）**，但实证确认了“逐点重构支配却查询更差”的真实系统直觉反转，并通过独立审计发现同码本联合搜索 RVQ 与无记忆笛卡尔树编码对因果历史编码的反超。

---

## 1. 原有判断与意外现象

- **原有判断：** 在真实位置签到流（`SNAP Gowalla`，`6,442,892` 条签到记录）的 `SQLite` 回溯会话查询中，区间最大值误差满足恒等式 $\int_0^T |Q_{ij}(\tau)-\widehat Q_{ij}(\tau)|\,d\tau = |M_{ij}-\widehat M_{ij}|$；由于跨块查询占总工作负载的 `86.82%`（`7,168 / 8,256`），追踪每个用户实时跨块历史状态的因果编码器 `C_0`（64 比特/16 间隔块，128 线比特）应既推翻“更准重构带来更准查询”的直觉，又显著击败期望历史基线与全部经典 64-bit 因果编码器。
- **意外现象：**
  1. **重构与执行直觉反转在真实数据上普遍成立（`G5 PASS`）：** 在完全相同的 240 候选 64-bit 码流族内，`C_0` 相比 `GapMAE-240` 故意恶化间隔重构误差 **`+23.56%`**（`0.4155` vs `0.3363` log2-秒），却将 SQLite 会话查询误差压低 **`-65.24%`**（`0.003986` vs `0.011468`），`94/96` 名独立用户同时达到两项阈值，且 **`96/96` 名用户全部检出同 64-bit 预算下的逐点支配反转实例**（每个时刻重构均不差于且至少一点严格更准，但 SQLite 查询更差）。
  2. **用户特异因果历史未通过门槛，且被零历史结构编码反超（`G3/G4/G6/G7 FAIL`）：** `C_0` 虽以 `+5.46%` 显著优于校准期望历史基线 `CalExp-Cbar`（配对 95% CI `[+0.000107, +0.000377] > 0`，`32.59%` 非首块决策不同），但绝对降幅仅 `0.000230 < 0.0005`（`G3` 失败）；在冻结状态安慰剂检验中，**无关用户的校准历史（`Placebo-Hist`）保留了 `70.21%` 的跨块增益**（`G4` 要求 $\le 25\%$），说明大部分跨块收益来自通用的重尾跨块加权，而非用户个体历史。更意外的是，零跨块记忆的直接充分统计量编码器 `CartesianTree-64`（26-bit 笛卡尔树拓扑 + 38-bit 树深分级量化，`E=1.447` 恶化 `3.48×`）以 `D=0.003733` 反超 `C_0`（`0.003986`，`-6.35%`），并在 `8%` 独立/突发擦除下同样领先。
  3. **审计员的探索性突破发现（联合搜索 RVQ）：** 独立审计在复核原 `CausalRVQ-64` 仅做两级贪心搜索的弱点后，保持**完全相同的 `CAL32` 冻结码本与 64-bit 载荷**，仅改为对每子向量 `65,536` 对码字联合最小化块内查询重数加权 L1 误差，将 `DEV96` 查询误差从 `0.004938` 骤降至 **`0.002303`**（较 `C_0` 降低 **`-42.23%`**，`72/96` 用户胜出；较最优重构标量量化 `SQ4-ReconOpt=0.016091` 降低 **`-85.69%`**），同时保持重构 MAE 仅 `0.4185` 并通过残差相加突破了 `C_0` 的 `21.56` 上尾饱和天花板。

## 2. 竞争解释与判别证据

| 竞争解释 | 判别实验与独立审计复算结果 | 判定 |
|---|---|---|
| **H1（用户个体跨块因果历史主导）** | `G3` 绝对降幅仅 `0.000230`（上界 `0.000377 < 0.0005`）；`G4` 冻结安慰剂保留 `70.21%` 增益；`C_0` 相对 `Cbar` 最差 5 名用户均表现为“当前贪心获益却引发未来 5–12 倍损失”。 | **证伪（机制过弱）** |
| **H2（通用执行重数加权与直接充分统计量编码主导）** | `Placebo-Hist`（`0.004216`）与 `CalExp-Cbar`（`0.004217`）几乎重合；无记忆 `CartesianTree-64`（`0.003733`）在中长区间压低 `-39.1%/-41.8%`；探索性零跨块历史 `Joint-Search RVQ` 达到 `0.002303`（较 `C_0` `-42.23%`）。 | **强支持（转入第 16 轮集中挑战）** |
| **反方筛选中其余 6 项候选的淘汰原因** | 双盲审查 [R15_adversarial_review.md](../../../rounds/R15/reviews/R15_adversarial_review.md) 淘汰 3 项（`Blind-2` 关联检索被端点置换对称性证明等价于固定文档调度；`Blind-5` 澄清交互被混合单轮接口支配；`Blind-7` 心电 GF(256) 校验被证明 $A+cB=A\oplus \pi_c(B)$ 代数坍缩为异或加重排）、暂缓 3 项（`Blind-4` 显式 3 字节误唯一提交反例；`Blind-1` 零比特缩放收缩可立即改善斜率；`Blind-3` 冻结 VAR 需先完成清洁评测器可靠性与簇内受限后验基线）。 | **严守门槛，拒绝凑数** |

> **证据链核验：** 独立只读审计 [R15_independent_audit.md](../../../rounds/R15/reviews/R15_independent_audit.md) 在 `34.96 CPU-s` 内逐字节复现全部 3 份 CSV（均值/差值最大偏差 `0`，CI 最大偏差 `1.73e-18`），核验 `184,320` 候选与 `768/768` 选定块 64-bit 零误差回环、`0 / 50,724,864` SQLite 谓词不一致、`96/96` 逐点反转实例真实有效，以及 `0/17` 锁定确认集零访问。

## 3. 最有解释力的一张图

![第 15 轮核心结果图](../../../rounds/R15/summary/fig_R15_most_explanatory.png)

*图注：[fig_R15_most_explanatory.pdf](../../../rounds/R15/summary/fig_R15_most_explanatory.pdf) 展示 (a) 64-bit 重构-执行帕累托反转与联合搜索 RVQ 前沿，(b) `G3/G4` 因果历史安慰剂分解，(c) 区间长度分层与审计探索性发现。*

## 4. 数据覆盖、适用边界与文献核对

- **新增真实外部数据：** 官方 `SNAP Gowalla`（[loc-gowalla.html](https://snap.stanford.edu/data/loc-gowalla.html)，SHA-256 `c1c3e19e`），按用户 ID 确定性哈希切分为 `GOWALLA-R15-CAL32`（32 人）、`GOWALLA-R15-DEV96`（96 人）与物理未解包封存的 `GOWALLA-R15-CONFIRM128`（128 人，第 17 组锁定确认集），清单见 [gowalla_r15_manifest.json](../../../rounds/R15/manifests/gowalla_r15_manifest.json) 与 [DATASETS.csv](../../../DATASETS.csv)。
- **未覆盖与适用边界：** `Joint-Search RVQ`（`0.002303`）为查看 `DEV96` 后提出的探索性审计发现，且 `DEV96` 中 `15/96` 名用户最大间隔超出 `CAL32` 细化上限 `21.56`，因此**尚不能宣称其在未见分布或对齐编码算力与上尾范围下依然领先**；该假设须在第 16 轮全新未见划分与跨域时间流上接受正式预注册挑战。
- **文献检索说明（使用 `literature-search-arxiv` 技能）：** 本轮去重与全文核对见 [R15_dedup_and_lit.md](../../../rounds/R15/literature/R15_dedup_and_lit.md)，全文 HTML 核对论文：https://arxiv.org/abs/2612.41080 、https://arxiv.org/abs/2612.36494 、https://arxiv.org/abs/2509.23876 、https://arxiv.org/abs/2512.03796 、https://arxiv.org/abs/2612.32835 、https://arxiv.org/abs/2612.33105 、https://arxiv.org/abs/2612.41138 、https://arxiv.org/abs/2410.00418 ；检索摘要/经典对照：https://arxiv.org/abs/2612.37990 、https://arxiv.org/abs/2609.11804 、https://arxiv.org/abs/2611.11200 、https://arxiv.org/abs/1208.0072 、https://arxiv.org/abs/1801.04241 、https://arxiv.org/abs/2405.06606 、https://arxiv.org/abs/2509.06912 、https://arxiv.org/abs/1109.2543 、https://arxiv.org/abs/cs/0609123 、https://arxiv.org/abs/2410.07939 。

## 5. 实际资源消耗、复现路径与第 16 轮队列

- **本轮实耗：** **`0.00` GPU 分钟**（累计 `0.6948 / 6.00` GPU 小时，剩余 `88.4%`）；实验纯 CPU **`35.18 s`**，审计复现 **`34.96 s`**。
- **核心产物与复现命令：** 报告 [REPORT.md](../../../experiments/R15-P1_sql_session_coding/REPORT.md)、原始数据 [summary.json](../../../experiments/R15-P1_sql_session_coding/summary.json) / [per_user_results.csv](../../../experiments/R15-P1_sql_session_coding/per_user_results.csv) / [g4_intervention.csv](../../../experiments/R15-P1_sql_session_coding/g4_intervention.csv) / [witnesses_g5.csv](../../../experiments/R15-P1_sql_session_coding/witnesses_g5.csv)；执行 `CUDA_VISIBLE_DEVICES='' $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python run_r15_p1.py`。
- **已入队下一轮（第 16 轮 · 周期 4 集中挑战与第 4 份导师对比报告）：** 已写入 [QUEUE.json](../../../QUEUE.json)，集中审视周期 4 三大实证发现与近幸存者——`R16-C1`（`R14-P1` 零前瞻因果状态执行感知 VQ 在强状态基线与跨数据集 `UCI-HAR-DEV21` 下的稳健性）、`R16-C2`（`R15-P1` 联合搜索 RVQ 对齐上尾范围与编码算力后在新 Gowalla 分割上的真实增益）、`R16-C3`（`R14-P2` 三向延迟决策在零导频序贯信道状态下的生死判决）——完成后即出具覆盖 R13–R16 与全周期总结的第 4 份导师三分钟对比报告。
