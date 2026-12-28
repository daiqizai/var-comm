# 第 23 轮（第 6 循环第 3 轮）语义通信研究组会一页摘要

- **日期与轮次**：2026-12-28 ｜ 第 6 循环第 3 轮（推翻常见直觉与反例异常 · 纯 CPU 单线程多传感器真实人体数据证伪）
- **本轮总裁决**：**0 项晋级确认集（独立审计维持 `KILL_STOP-SCIENTIFIC at S2`，确立第 23 条第二层精确边界律）** —— 12 项反直觉净室提案经去重与 2022–2026 文献核查（拦截被 `2201.06685` / `2512.17562` 抢占的语音残差复加提案，核验 `2612.11523` 与 `2611.19897` 摘要）缩为 7 项匿名候选；双盲反方审查 `R23-REV`（[R23_adversarial_review.md](../../../rounds/R23/reviews/R23_adversarial_review.md)）严格宁缺毋滥，仅放行 **`Blind-4`（`R23-C2`：相关擦除下将更可靠链路分配给弱神经专家，33/40，纯 CPU 单线程上限 15.0 CPU 分钟、0.0 GPU 分钟）**，并推导出非负成对相关下的精确必要边界。单线程试点 `R23-EXP-P1-PILOT` 在 UCI 官方 `PAMAP2`（`9` 位受试者 Protocol 手腕/胸部/脚踝三传感器，发现集 `101–104`、开发评测集 `105–109`）仅耗 **`68.60 / 900 CPU-秒`** 即在 `S2` 触发 `KILL_STOP-SCIENTIFIC`；独立只读审计 `R23-AUDIT`（[R23_independent_audit.md](../../../rounds/R23/reviews/R23_independent_audit.md)，`144` 效用项与 `132` 排列项 `max_abs_diff = 0.0`、`77,400` 轨迹记录误差 `<= 3.33e-16`、9/9 原始 `.dat` SHA-256 吻合、零落盘写入、追加 `114.03 CPU-秒` 8 受试者三模型内存取证）裁定 **维持 `S2` 科学终止（`UPHOLD KILL_STOP-SCIENTIFIC at S2`）**。
- **锁定确认集审计**：全部 `18` 组独立锁定确认集严格保持 **`0/18`** 零开启。

---

## 一、核心科学故事与本轮已验证的判断（第 23 条经验律）

### 1. 原有判断
在三链路相关擦除信道下（固定各链路边际成功率 `H=0.70, L=0.60, C=0.50`、固定收包总数直方图与期望接收字节数），即使传感器 $A$ 无论单独（$d_0 = U(A)-U(B) > 0$）还是与 $C$ 联合（$d_1 = U(A,C)-U(B,C) > 0$）均优于传感器 $B$，只要 $A$ 与 $C$ 存在强条件冗余（$d_1 \ll d_0$），改变 $C$ 与 $(H,L)$ 的联合擦除耦合即可反转最优路由，使“将更可靠链路 $H$ 分配给更弱专家 $B$”反超边际最强路由。

### 2. 意外现象
解析推导与 `PAMAP2` 真实人体可穿戴传感实证共同揭示出三层犀利反转：
1. **非负成对相关设下严苛解析门槛（`d₁/d₀ < 0.5`）**：在精确恒等式 $\Delta(q) = \delta d_0 - (d_0 - d_1)q$（$q = P(101)-P(011)$，$\delta = 0.10$）下，只要无线链路满足非负成对相关（$\operatorname{Cov}(H,C)\ge 0, \operatorname{Cov}(L,C)\ge 0$），则必有 $q \le 0.20$；从而任何反转都必须满足 **$d_1 / d_0 < 0.5$**，而要获得 $\ge 0.5\text{ pp}$ 反转幅度更必须满足 **$0.10 d_0 - 0.20 d_1 \ge 0.005$**（实际正相关体制 $Y_+$ 需 $0.09 d_0 - 0.19 d_1 \ge 0.005$）。
2. **跨受试者传感器漂移令“冗余”翻转为“协同”，且 8 受试者三模型 `0/18` 过线**：在发现集（`101–104` 留一受试者交叉验证）上，冻结排序 `hand → ankle → chest` 呈现明显冗余（$d_0 = +13.05\text{ pp}, d_1 = +4.47\text{ pp}, d_1/d_0 = 0.342$，边界 `+0.412 pp`）；然而在未见评测受试者（`105–108`）上，$d_0$ 跌至 `+6.66 pp` 而 $d_1$ 反而升至 **`+8.24 pp`（$d_1/d_0 = 1.238 > 1$，由冗余彻底翻转为协同！边界 `-0.982 pp`）**！独立审计进一步借 Fréchet 下界（$q \ge -0.30$）证明：对该实测开发效用表，**即便允许任意负相关擦除耦合，依然恒有 $\Delta(q) \ge +0.191\text{ pp} > 0$，不存在任何可实现信道分布能反转路由！** 逐活动取证锁定了人体差异根源：在受试者 `105` 上手腕加速度轴漂移令 `hand` 单独漏判卧姿（`0/47`）与北欧健走（`0/51`），加入 `chest` 反将 `hand` 救回至 `44/47` 与 `43/51`（把 $d_0=-23.61\text{ pp}$ 翻正为 $d_1=+3.83\text{ pp}$）；即使剔除受试者 `105`，边界仍为 `-0.267 pp < +0.500 pp`。更致命的是，审计对全部 8 位合格受试者（`101–108`）运行全量 8 折留一验证并横向比对 **3 类模型（`universal_MLP`、`universal_LogReg`、`independent_RF`）× 6 种传感器排列**：**全部 `18` 组聚合组合中 `0/18` 同时满足 $d_0 > d_1 > 0$ 与 `+0.50 pp` 边界**（最接近者 `MLP chest→ankle→hand` 仅达 `+0.450 pp`，在 $Y_+$ 上仅 `+0.362 pp`）！
3. **失配效用导致因果调度器全线净损 `-0.315 pp`**：由于因果经验调度器（`W=64`）依据发现集效用在 `60.3%` 的 $Y_+$ 时隙切换到 `B→H`，在未见受试者上反被固定边际最强路由（`A-B-C`，`66.93%`）碾压——100 条独立配对轨迹平均净损 **`-0.3145 pp`（95% CI `[-0.3220, -0.3070] pp`）**，在全部窗口长度（`W=16: -0.326 pp`、`W=128: -0.310 pp`）及全部 4 组留一评测受试者折（`-0.31` 至 `-0.58 pp`）均显著为负；而允许跨链路重排的静态 `Whole27`（`A-C-B`：`67.70%`，`+0.776 pp`）与体制感知复制 `Dup9`（$Y_+$ 下 `A-C-C`：`67.25%`，`+0.320 pp`）稳定占优，半包切分 `AB-AB-CC` 因需双包同达才可解码反暴跌至 `53.55%`。

### 3. 竞争解释与判别证据
- **竞争解释 H1（普适弱专家反转路由论）**：多传感器条件冗余在真实人体活动识别中稳定超过正相关阈值，从而驱动因果相关调度器超越边际路由。
- **竞争解释 H2（第 23 条经验律：条件冗余反转边界与跨主体效用失配律）**：路由反转的数学条件精确由 $\Delta = \delta d_0 - (d_0 - d_1)q$ 决定，在非负相关下要求 $d_1/d_0 < 0.5$；但真实人体可穿戴多传感器的条件冗余存在剧烈跨主体漂移（`105` 号协同对 `107` 号冗余），导致三类模型 8 折全量留一验证 `0/18` 达标，且基于发现集估计的因果路由在未见主体上必然产生净负迁移（`-0.315 pp`）。
- **判别证据**（[R23_independent_audit.md](../../../rounds/R23/reviews/R23_independent_audit.md) 与 [pilot_summary.json](../../../experiments/R23-P1_weaker_expert_routing/pilot_summary.json)）：覆盖 9 位官方受试者原始 `.dat` 验签、`18` 组全量 8 折模型×排列矩阵、`409,600` 因果轨迹时隙精确复算与 `216` 组半包冗余全枚举。

### 4. 适用边界
- 本实证限定于 `PAMAP2` 5 秒时域统计特征、3 类冻结多掩码分类器及固定边际 `(0.70, 0.60, 0.50)` 单时隙擦除模型；解析边界律（第 23 条经验律）对任意满足相同链路契约的三源系统均严格成立，但本轮不外推至所有端到端深度传感表示或跨时隙交织系统。

---

## 二、最具解释力的一张图

![第 23 轮最具解释力的证据图：非负相关可行相图、跨受试者漂移与因果路由净负收益](../../../rounds/R23/summary/fig_R23_most_explanatory.png)

- 矢量图与高清位图：[fig_R23_most_explanatory.pdf](../../../rounds/R23/summary/fig_R23_most_explanatory.pdf) ｜ [fig_R23_most_explanatory.png](../../../rounds/R23/summary/fig_R23_most_explanatory.png)（绘图脚本：[plot_fig_R23.py](../../../rounds/R23/summary/plot_fig_R23.py)）。
- **图解要点**：(a) 精确相图标出 `0.10d₀ − 0.20d₁ ≥ 0.5 pp` 绿色可行区——冻结排列从发现集（青菱形）跨至开发集（红叉）直接越过 `d₁ = d₀` 落入协同区，且全部 `18` 组 8 折留一结果均位于绿区之外；(b) 逐受试者柱图一眼揭示受试者 `105` 上胸部传感器反向救回手腕传感器的剧烈个体差异；(c) 100 轨迹对照证实失配因果调度器（`-0.314 pp`）劣于边际静态基线与全包重排控制。

---

## 三、本轮去重查重、淘汰清单与资源/数据台账

本轮使用 `literature-search-arxiv` 技能核查 `2201.06685`、`2512.17562`、`2612.11523`、`2611.19897`、`2610.22306`、`2612.41152`、`2612.13064`、`2612.39811`、`2610.26201`（详表见 [R23_dedup_and_lit.md](../../../rounds/R23/literature/R23_dedup_and_lit.md)）。

| 匿名编号 | 原始提案 | 层次 | 关键对照文献（状态） | 反方 / 实证裁决 | 核心淘汰或暂缓原因 |
|---|---|---|---|---|---|
| **`Blind-4`** | `R23-C2` 弱神经专家路由反转 | L2 | 经典条件期望效用调度 | **33/40 晋级试点 -> 审计维持 `S2 KILL_STOP`** | 跨主体冗余翻转为协同（`d₁/d₀: 0.34→1.24`），`0/18` 8 折全量组合达标，因果调度净损 `-0.315 pp`。 |
| `Blind-1` | `R23-A1` JPEG 网格交错救光流 | L1 | [2612.41152](https://arxiv.org/abs/2612.41152), Torchvision RAFT 源码 | **31/40 暂缓 (`DEFER`)** | JPEG 与 RAFT 共享 8 像素步长周期，需补测去块滤波与晶格平移因子对照，列为第 24 轮备选挑战项。 |
| `Blind-7` | `R23-D2` 语音反交织（词级污染） | L1+L2 | Milner & James (Eurospeech 2003); Opus API | **28/40 暂缓 (`DEFER`)** | 仅测零填充不足以证伪交织，需补齐真实有状态 Opus PLC 与语音恢复时间匹配。 |
| `Blind-6` | `R23-D1` MOT 毒害关键帧 | L1+L2 | Stadler (WACVW 2022); [2611.19897](https://arxiv.org/abs/2611.19897)（已撤回） | **23/40 淘汰 (`KILL`)** | 依赖强制不安全更新与默认 `max_age=1` 生命周期冲突；零比特分离定位输出与身份更新门控即可消除。 |
| `Blind-2` | `R23-B2` `Whisper` 无错历史续写幻觉 | L1 | 序列补全语言先验 | **22/40 淘汰 (`KILL`)** | 归结为常规语言先验压倒退化声学证据，零比特清空上下文即可低成本缓解。 |
| `Blind-5` | `R23-C3` 反信息年龄帧选择 | L2 | AoI 非单调学习文献; [2612.39811](https://arxiv.org/abs/2612.39811) | **18/40 淘汰 (`KILL`)** | 仅反映两点差分速度估计分母 $(a-b)^2$ 的经典几何效应，与神经表示无关。 |
| `Blind-3` | `R23-B3` 视频 VLM 九投票反转 | L1 | [2612.11523](https://arxiv.org/abs/2612.11523)（摘要）; `2612.01875` | **14/40 淘汰 (`KILL`)** | 二项分布多数投票在 $p<0.5$ 时必然劣于单次抽样，属代数必然结果。 |

- **外部数据入账**：`PAMAP2-R23-PROTOCOL9SUBJ`（UCI 官方 `pamap2.zip`，SHA-256 `76b3580bd5a80412`，9 位受试者 Protocol 原始 `.dat` 全量验签，本分支 0 历史重合，0 接触 18 组锁定确认集，见 [DATASETS.csv](../../../DATASETS.csv) 与 [pamap2_r23_protocol_manifest.json](../../../rounds/R23/manifests/pamap2_r23_protocol_manifest.json)）。
- **实际资源消耗**：本轮实耗 **`0.0` A800 GPU 分钟**，单线程 CPU **`68.60 s`（试点）+ `114.03 s`（独立取证）= `182.63 CPU-秒`**；1–23 轮累计 GPU 消耗维持 **`0.7670 / 6.00` A800 GPU 小时（剩余 `87.2%`）**；全部 `18` 组锁定确认集保持 `0/18`。

---

## 四、已入队的第 24 轮任务（第 6 循环第 4 轮：幸存者终极挑战 + 第 6 份导师比较报告）与复现入口

- **第 24 轮（`R24-REV`）已先行入队 [QUEUE.json](../../../QUEUE.json)**，即将自动启动：集中对第 21–23 轮唯一字面晋级项 **`R22 Blind-6`（第 22 条规律：高阶三阶矩丢包与互补-冗余拮抗律）** 发起**真实预训练深度视觉主干 `DINOv2-wReg-B`（A800 GPU）+ 非饱和宽基线/多随机种子压力挑战**，并同步审计第 6 循环高分储备项（`R22 Blind-7` 3D 导航渗流、`R23 Blind-1` 光流网格交错），完成后交付**第 6 份四轮导师比较报告（`ADVISOR_REPORT_R21_R24_zh.md`）**。
- **本轮完整复现入口**：
  - 探索分支：`explore/semcom-lead-20261227`（仅本地提交，绝不推送远端）
  - 脚本、报告与原始数据表：[run_r23_p1_pilot.py](../../../experiments/R23-P1_weaker_expert_routing/run_r23_p1_pilot.py) ｜ [PILOT_REPORT.md](../../../experiments/R23-P1_weaker_expert_routing/PILOT_REPORT.md) ｜ [pilot_summary.json](../../../experiments/R23-P1_weaker_expert_routing/pilot_summary.json) ｜ [per_subject_mask_utilities.csv](../../../experiments/R23-P1_weaker_expert_routing/per_subject_mask_utilities.csv) ｜ [permutation_margins.csv](../../../experiments/R23-P1_weaker_expert_routing/permutation_margins.csv)
  - 双盲审查与独立审计：[R23_adversarial_review.md](../../../rounds/R23/reviews/R23_adversarial_review.md) ｜ [R23_independent_audit.md](../../../rounds/R23/reviews/R23_independent_audit.md)
  - 一键复现命令：`env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 TMPDIR=$SEMCOM_CACHE_DIR/tmp PYTHONDONTWRITEBYTECODE=1 $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B $SEMCOM_WORKTREE/experiments/R23-P1_weaker_expert_routing/run_r23_p1_pilot.py`
