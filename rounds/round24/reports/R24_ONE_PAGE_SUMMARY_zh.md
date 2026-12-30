# 第 24 轮（`round24` · 第六周期 `R21–R24` 收官轮）一页中文组会总结报告（`R24_ONE_PAGE_SUMMARY_zh.md`）

- **实例与轮次节点**：实例 A ｜ `var-comm-sci-explore` ｜ 分支 `explore/semcom-scientific-loop-20261227` ｜ 第 24 轮（开放科研探索第 9 轮 · 第六周期 `R21–R24` 收官第 4 轮 · 新持续执行授权第 2 轮）
- **锚定与锁仓链**：R23 已核验远端发布基准 `2562df4f13f621efafa52bf9a22d5d8c19469fef` $\to$ 查重前阶段 A+B 五份盲选与盲评原稿逐字节恒等 Git 锚定 `022d954663bc3860f692534c786ea91ffe79921d`（`121,990` 字节，`320/320` 十六进制 SHA-256 = `1,280` 摘要比特零差异）$\to$ 阶段 4 初始锁仓 `3dcef4e0e75f8c71f3436373371beb377f79be8e` $\to$ 首次产出任何 `EXP-R24-02` 结果前针对 `K=38` `HiGHS` LP 取消 `1/n_fc` 目标缩放并同步收紧原始/对偶容差至 `1e-10` 的 `+8/-4` 行窄机械补丁锁仓 `9fa22e2da2f701b4abe2b14beb1198b422d0b37a`（运行与审计全程 `6/6` 锁定文件 `291,679` 字节 `0` 改动）
- **独立审计与确认集裁决**：已完成阶段 5 独立只读 `xhigh` 法医终审（[R24_S5_independent_audit_dev.md](../confirmation/R24_S5_independent_audit_dev.md)，`2,312` 行，`0` 次确认留出集触碰，确认 `0` 项推翻拒绝裁决的 `S0` 缺陷，独立 `0 ULP` 复算 `EXP-R24-01` 全部 `112` 格理论表、`23` 格 SPRT/相关表、`1,320` 格真实段级表、`30` 个均值与 `6` 组精确翻转/Bootstrap CI，独立 `0 ULP` 复算 `EXP-R24-02` 六主套件 `10,278` 行共 `61,668` 个逐样本分解格、`78` 个主汇总均值、`10,278` 个 `WCIB` 硬前向效用、`10,278` 个 `KB2` 效用与 `19` 行 `ImageNet-16H` 诊断表，独立完成 `2,627,625` 划分动态规划最优性核验及 `G3` 短路后 `G4–G7` 全部 `9` 项反事实求值，透明登记 `R24-F01 .. R24-F48`），签发 **`0 / 2` 解封授权**——本轮新建确认留出集（`uci_splice_69`、`uci_parkinsons_189`、`20news-bydate-test`、`trec test.parquet`）全部维持 **`100% SEALED_NOT_RUN`**。
- **实际算力与资源账本**：`EXP-R24-01`（CPU `0.000h`）+ `EXP-R24-02`（首跑前 LP 容差断言中止调试墙钟 `176s = 0.049h` 如实计账 + 正式单卡 `A800 GPU 0` 双冻结文本 Transformer 与 `WCIB` 训练全进程墙钟 `163.45s = 0.046h`［CUDA 同步核耗时 `0.0135h`，峰值显存 `3,544.71 MiB`］，本轮合计 **`0.095` GPU 小时**）；6.0h 滚动窗口累计消耗 **`5.314 / 6.000` GPU 小时**，剩余可用额度 **`0.686` GPU 小时**。

---

## 一、科学故事诊断与主线（按 `good-story` 中文规范构建）

### 最强故事
当低比特通信约束迫使发送端丢弃次要视图或将多阶段猜测绑定在同一前缀树上时，**“数学上严格存在的完美盲区与最坏结构损失，在真实学习系统里究竟败给了哪道未被纳入理想化假设的现实约束？”** 本轮把**零背景开放盲选头号新发现（`Track N`：`EXP-R24-01`）**与**完成法医级预过滤隔离的渐进传输历史跟进（`Track FU-2`：`EXP-R24-02`）**分轨实测，给出了两道清晰对称的机制边界。第一，在接收端单侧新增本地边信息并持续获得真实标签监督的换码问题（`EXP-R24-01`）中，`16` 个确定性 `1-bit` 编码穷举与独立有理数核验严格证明：旧最优编码 $f_{\mathrm{old}}(A,B)=A$ 在零跨视图相关下令“换码大赚”与“换码大亏”两个世界产生 `TV == 0` 的恒等被动日志，全部 `8` 个有信息编码服从加权单步遗憾守恒 $3r_0(f)+r_1(f)\ge \frac{3}{8}$（零错误最小最大累计额外错误精确为 `3/8 = 0.375`），且奇偶探测码 $f_{\oplus}=A\oplus B$ 在指定零噪声理论世界 $\theta=0$ 实现 `0` 即时遗憾；然而在真实基因剪接流 `UCI Splice #69`（`val=32` 段）与帕金森双声学流 `UCI Parkinsons #189`（`val=28` 段/`14` 名患者）上，虽然奇偶探测确实将升级世界识别率从被动 `B0_PassiveLogLLR` 的 `79.69% / 62.50%` 推高至 `95.31% / 75.00%`，但真实特征耦合、探测窗口序列类别分布偏移以及“识别出环境 $\theta$ 并不等于替代码 $q_2$ 在真实任务上优于旧码 $q_1$”的目标错位，令双世界任务准确率净增益分别收敛为 `+0.28 pp`（`95% CI [-1.33, +1.74] pp`, $p=0.3759$）与 `-2.20 pp`（患者聚类 `95% CI [-4.49, +0.00] pp`）。第二，在等预算（`2-bit` 前缀 $\to$ `4-bit` 全码，$\lambda=0.5$）渐进传输（`EXP-R24-02`）中，跨越两套零开发历史暴露外部公开层次分类基准（`20 Newsgroups` 与 `TREC-50`，含 `K=38` `3->6 bit` 松弛间隙仅 `4.44e-14 pp` 的上界核验）及有效载荷级白名单隔离的 `ImageNet-16H` 双半选票诊断，**仅编码最高概率顶类的容量受限最优排列 `KB2` 在全部 `8/8` 套 `TREC` 16 类套件与 `K=38` 大字母表套件的独立人工真值上追平甚至反超利用完整次优分布的渐进树 `P2`（`-0.13 ~ -0.87 pp`）**，即便在高跨粗组歧义 `20NG_HighAmbig16_CLIP` 上 `P2 - KB2 = +0.95 pp` 的局部码本重搜优势也在讨论词干聚类下跨零（`95% CI [-0.52, +2.46] pp`），正式为常规多分类上的离散次优候选渐进树划定实证终止边界。

### 这个故事为什么成立
- **核心矛盾**：理论模型默认“不同视图无条件独立且环境 $\theta=1$ 必然对应换码正收益”（`Track N`）或“发送端看到的软后验直接等于真实评估分布”（`Track FU-2`）；而真实多视图生物/生理流与预训练 Transformer 文本后验打破了这两条隐含前提。
- **关键转折**：
  1. 在 `EXP-R24-01` 中，阶段 5 法医反事实进一步刺穿了表层解释：不仅 `Splice` 在 `fit+cal_a` 上保留标签条件的 KL 是去标签的 `11.76` 倍，更关键的是原始序列段前 `K=6` 步存在 `73.44%` 的 `EI` 类别富集（段内随机重排后 `B0` 识别率从 `82.93%` 跌至 `63.51%`，`R24-F02/F03`），且两套真实数据探测后段在两个世界下的最优码动作同向（`Splice` 两世界均倾向旧码 `-1.52/-1.05 pp`，`Parkinsons` 两世界均微偏新码 `+0.78/+0.35 pp`，`R24-F01`）；
  2. 在 `EXP-R24-02` 中，即使 `TREC_Hier16_CLIP` 因 `910/927` 个样本（`98.17%`）上 `P2` 与分阶段独立最优 `UB_Sep` 完全打平而触发 `G3`（`17 < 25`）前置短路，阶段 5 独立补算被短路的 `G4–G7` 全部 `9` 项对比证实其反事实真值同样为 **`G4=False, G5=False, G6=False, G7=False`**，同时在 `TREC` 全部 `8/8` 套件上抓到显著正值的自后验评估偏差（双主骨干按问题聚类 `95% CI [+0.40, +0.93] pp`）及 `TREC_Hier16_SigLIP2` 上连续超平面嵌套量化 `C2_GO_OAE_WCIB` 相对 `KB2` 的 `+2.32 pp` 探索性正信号。
- **对领域的意义**：审稿人与领域读者可以直接带走两条硬准则：① 面向接收端升级的主动探测协议必须直接估计**反事实任务效用差 $\Delta U(q_{\mathrm{alt}}, q_{\mathrm{old}})$** 而非环境参数 $\theta$；② 在离散渐进语义通信中，轴对齐单类代表树无需为次优候选概率设计复杂路由（顶类最优排列 `KB2` 已足够），唯有跨维度连续超平面嵌套量化（如 `WCIB`）才可能在高熵软表征上突破顶类排列上限。

### 故事主线
1. **研究背景与未解问题**：通信受限系统在长期运行中面临接收端本地能力升级（`Track N`）与可变截断码率渐进传输（`Track FU-2`），需要回答何时必须主动打破当前最优编码或保留次优候选分布。
2. **精确理论支点**：导出 `16` 个 `1-bit` 编码的被动 `TV == 0` 盲区、$3r_0+r_1\ge 3/8$ 遗憾守恒律与奇偶码零噪声单侧零遗憾性质（超越标准独立臂最小遗憾设定），并建立 `16` 类精确 $\binom{16}{4}=1,820$ `UB_Sep`、顶类排列整数最优解与 `K=38` LP 松弛上界基准。
3. **法医级数据隔离与真实模型实验**：引入 `UCI Splice #69`、`UCI Parkinsons #189`、`20 Newsgroups`、`TREC-50` 四套开发零暴露公开集，并对 `ImageNet-16H` 实施 `844 + 120 + 236 = 1,200` 底图有效载荷前白名单拦截（`0` 条隔离/保留记录进入概率或选票张量），在 `A800 GPU` 上运行冻结 `CLIP ViT-L/14`、`SigLIP2-B/16` 与 `GO-OAE WCIB`。
4. **意外实证转折**：`Splice` 上奇偶探测赢得 `95.31%` 世界识别却仅换来 `+0.28 pp` 任务净收益（`Parkinsons` 反亏 `-2.20 pp`）；`TREC` 全部 `8/8` 套件上发送端自后验看似支持 `P2 > KB2`（`+0.11 ~ +0.57 pp`），独立真实标签却一致反转支持 `KB2 > P2`（`-0.13 ~ -0.71 pp`）。
5. **独立法医深挖与反事实闭环**：阶段 5 只读审计不仅完成 `63,123` 个核心落盘单元格 `0 ULP` 复算，更定位了 `Splice` 窗口 `EI` 富集与世界—动作错位机制，补齐 `G3` 短路后的 `G4–G7` 全负反事实表，校准自后验偏差的数据源依赖边界。
6. **严格留出集保护与下一周期聚焦**：`0/2` 留出集开封，正式收官离散树渐进次优路由支线，将理论成果与数据源依赖机制完整移交第六周期导师总报告。

### 证据地图

| 核心主张 | 支撑证据与统计区间（开发集 `dev`） | 证据边界与限制（阶段 5 法医校准） |
|---|---|---|
| **主张 1**：零跨视图相关下旧最优 `1-bit` 码对两升级世界完全盲视（`TV == 0`），有信息码满足 $3r_0+r_1\ge 3/8$，零错误最小最大累计遗憾为 `3/8 = 0.375` | `EXP-R24-01` 轨道 A `16` 编码穷举与阶段 5 独立精确有理数证明（`112/112` 与 `23/23` 格 `0 ULP`）；含噪线索 $\varepsilon\in(0,1/4)$ 下 $r_0(f_\oplus,\varepsilon)=\varepsilon/2 < 1/8$ | “零遗憾 XOR”严格限定于指定对称理论模型与 $\varepsilon=0$（`R24-F44`），不构成一般真实多视图分布的零遗憾保证 |
| **主张 2**：真实多视图流中奇偶探测提升升级环境识别率，但因被动泄漏、窗口分布偏移与世界—动作目标错位未转化为显著双世界任务净增益 | `Splice #69`（`32` 段）：识别率 `79.69% -> 95.31%`，`P1 - B0 = +0.28 pp`（`95% CI [-1.33, +1.74] pp`, $p=0.3759$）；`Parkinsons #189`（`28` 段/`14` 人）：识别率 `62.50% -> 75.00%`，`P1 - B0 = -2.20 pp`（患者聚类 `95% CI [-4.49, +0.00] pp`） | `Splice` 的 `79.69%` 被动识别率主要受前 `6` 步 `73.44%` `EI` 类别顺序富集驱动（段内随机重排降至 `63.51%`，去标签仍有 `76.56%`，`R24-F02/F03`），且两数据探测后两世界最优动作同向（`R24-F01`） |
| **主张 3**：等预算 `2->4 bit`（及 `K=38` `3->6 bit`）下，容量受限顶类最优排列 `KB2` 在独立人工真值上追平或击败离散次优候选树 `P2` | `TREC` 全部 `8/8` 套 `16` 类任务 `P2 - KB2 = -0.13 ~ -0.71 pp`（`K=38` 为 `-0.87 pp`）；`20NG_LowAmbig16` 两骨干为 `-0.12 / -0.31 pp`；`20NG_HighAmbig16_CLIP` 虽 `+0.95 pp` 但词干聚类 `95% CI [-0.52, +2.46] pp` 跨零；正式 `G3=False`，反事实 `G4–G7` 全 `False` | “最强 `KB2`”严格限定为给定顶类输入与容量约束下的最优确定性排列（`1,088` 二元变量，经独立 `2,627,625` 划分 DP 核验，`R24-F35/F45`），不排除连续超平面编码器（如 `TREC SigLIP2` 上 `WCIB - KB2 = +2.32 pp`）的潜在空间 |
| **主张 4**：自后验评分在 `TREC` 离散问题分类中系统高估 `P2 - KB2`，但偏差方向具有显著数据源与模型校准依赖性 | `10/12` 零暴露套件与 `4/4` 档 `ImageNet-16H` 双半选票观察到 $G_{\mathrm{eval\_bias}} > 0$；`TREC` 双主骨干按问题聚类 `95% CI [+0.40, +0.93] pp` 严格为正 | `20NG` 高歧义两套件为微负（`-0.11 / -0.06 pp`，4 套聚类 `CI [-0.20, +0.54] pp` 跨零）、人类 `80°` 并列最优 `KB2` 可变号且 `12/15` 套校准 DNN 诊断为负（均值 `-0.76 pp`），不构成普适恒正定律（`R24-F13/F18/F19/F47`） |

### 薄弱点
1. **`EXP-R24-01` 真实数据换码收益前提未预先验证（`R24-F01/F02`）**：未来任何换码识别实验必须在校准集先检验 $\Delta U_{\theta=1}(q_{\mathrm{alt}}, q_{\mathrm{old}}) > 0 > \Delta U_{\theta=0}(q_{\mathrm{alt}}, q_{\mathrm{old}})$ 且对段内观测顺序做分层随机化，防止源数据原始排列造成探测窗口类别富集。
2. **`EXP-R24-02` 中间连续后验与求解器对偶证书未全量落盘（`R24-F08/F09/F12/F20`）**：未来涉及神经表征与 LP/MILP 的实验须将校准后连续后验矩阵、线性探针权重、短摘要二次去重检查及 LP 对偶解一并落盘，以支持端到端原始求解器级 `0 ULP` 复演。

### 重写目标
- 在第六周期导师总报告 [R21_TO_R24_SUPERVISOR_REPORT_zh.md](./R21_TO_R24_SUPERVISOR_REPORT_zh.md) 中，将 `EXP-R24-01` 轨道 A 的精确 `16` 码不可识别与 $3/8$ 最小最大遗憾定理明确定位为**理论发现（配真实数据两道失效前提反例）**，并将 `Track FU-2`（`EXP-R20-02 -> EXP-R24-02`）明确定位为**“理论定理成立 + 离散次优候选树实证封顶归档（仅保留连续超平面嵌套量化 `WCIB` 在高熵表征上的窄备选线索）”**。

---

## 二、最具解释力的四联机制诊断图

![Round 24 Diagnostic Mechanism Figure](./fig_r24_diagnostic_mechanism.png)

- **图件文件**：矢量版 [fig_r24_diagnostic_mechanism.pdf](./fig_r24_diagnostic_mechanism.pdf) ｜ 高清位图 [fig_r24_diagnostic_mechanism.png](./fig_r24_diagnostic_mechanism.png)

---

## 三、公开文献检索说明与核验原文链接清单

本轮文献查重与先例核验使用 `literature-search-arxiv` 技能获取并核对了以下公开论文原文 HTML 或元数据：
- Yang, Tan & Jin (*JMLR* 2026)，*Best Arm Identification with Minimal Regret*：https://arxiv.org/abs/2409.18909 ｜ https://www.jmlr.org/papers/v27/24-1612.html （已核全文 HTML）
- Lahoud & Khawam (*IEEE Globecom Workshops* 2025)，*Joint Semantic Encoder and Power Allocation via Multi-Armed Bandits*：https://arxiv.org/abs/2508.10350 ｜ https://doi.org/10.1109/GCWKSHPS68340.2025.11591077 （已核全文 HTML）
- Liao & Bega (2026)，*Goal-Oriented Ordered Autoencoder and Weighted Conditional Information Bottleneck (GO-OAE)*：https://arxiv.org/abs/2610.13426 （已核全文 HTML）
- Tang et al. (2026-12)：https://arxiv.org/abs/2612.13387 （元数据与摘要核验）
- Wang et al. (2026-09)：https://arxiv.org/abs/2609.14299 （元数据与摘要核验）
- Wang et al. (*UAI* 2024)：https://arxiv.org/abs/2408.05112 （元数据与摘要核验）
- Agarwal et al. (2020)：https://arxiv.org/abs/2007.10976 （元数据与摘要核验）
- Jiang et al. (2026-11)：https://arxiv.org/abs/2611.06205 （元数据与摘要核验）

---

## 四、代码版本、配置、原始结果路径、复算命令与下轮（第 25 轮）已排队任务

- **锚定与执行代码提交**：盲选锚定 `022d954663bc3860f692534c786ea91ffe79921d` ｜ 初始锁仓 `3dcef4e0e75f8c71f3436373371beb377f79be8e` ｜ 首跑前 LP 容差与去缩放窄补丁执行锁仓 `9fa22e2da2f701b4abe2b14beb1198b422d0b37a`
- **协议、划分证书与选题记录**：[R24_S4_PREREGISTERED_PROTOCOL.md](../protocols/R24_S4_PREREGISTERED_PROTOCOL.md) · [R24_split_verification_report.json](../audits/R24_split_verification_report.json) · [R24_OPEN_TOPIC_SELECTION_RECORD_zh.md](./R24_OPEN_TOPIC_SELECTION_RECORD_zh.md) · **[第六周期累计导师总报告 R21_TO_R24_SUPERVISOR_REPORT_zh.md](./R21_TO_R24_SUPERVISOR_REPORT_zh.md)**
- **实验代码与可公开结果产物**：
  - 公共统计核、数据核验与绘图：[r24_exact_stats.py](../../../experiments/r24_exact_stats.py) · [prepare_and_verify_r24_datasets.py](../../../scripts/prepare_and_verify_r24_datasets.py) · [plot_r24_diagnostic.py](../../../scripts/plot_r24_diagnostic.py)
  - `EXP-R24-01`（`Track N`）：[run_exp_r24_01.py](../../../experiments/exp_r24_01_upgrade_switch_identifiability/run_exp_r24_01.py) · [summary_dev.json](../experiments/exp_r24_01_upgrade_switch_identifiability/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r24_01_upgrade_switch_identifiability/frozen_params_dev.json) · [16 编码理论 CSV](../experiments/exp_r24_01_upgrade_switch_identifiability/track_a_16codes_info_regret_dev.csv) · [SPRT 与相关泄漏 CSV](../experiments/exp_r24_01_upgrade_switch_identifiability/track_a_sprt_and_corr_leakage_dev.csv) · [双真实流段级 CSV](../experiments/exp_r24_01_upgrade_switch_identifiability/track_b_episode_metrics_dev.csv)
  - `EXP-R24-02`（`Track FU-2`）：[run_exp_r24_02.py](../../../experiments/exp_r24_02_progressive_runnerup_decomposition/run_exp_r24_02.py) · [summary_dev.json](../experiments/exp_r24_02_progressive_runnerup_decomposition/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r24_02_progressive_runnerup_decomposition/frozen_params_dev.json) · [12 零暴露套件汇总分解 CSV](../experiments/exp_r24_02_progressive_runnerup_decomposition/zero_exposure_suite_decomposition_dev.csv) · [6 主套件 10,278 行逐样本 CSV](../experiments/exp_r24_02_progressive_runnerup_decomposition/per_sample_zero_exposure_primary6_metrics_dev.csv) · [隔离 ImageNet-16H 诊断 CSV](../experiments/exp_r24_02_progressive_runnerup_decomposition/quarantined_imagenet16h_dev_diagnostic.csv)
- **阶段 5 独立只读法医终审**：[R24_S5_independent_audit_dev.md](../confirmation/R24_S5_independent_audit_dev.md)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 experiments/r24_exact_stats.py
python3 scripts/prepare_and_verify_r24_datasets.py --verify-only
python3 experiments/exp_r24_01_upgrade_switch_identifiability/run_exp_r24_01.py --mode dev
CUDA_VISIBLE_DEVICES=0 python3 experiments/exp_r24_02_progressive_runnerup_decomposition/run_exp_r24_02.py --mode dev
python3 scripts/plot_r24_diagnostic.py
```

- **下轮（第 25 轮 · 第七周期 `R25–R28` 首轮）已排队并即将启动的任务**：
  1. 在本轮与第六周期导师总报告完成远端快进推送及 `git ls-remote` 核验后，立即在最新远端发布 SHA 之上逐字节 Git 锚定已于中性空目录提前冻结的第 25 轮阶段 A+B 五份零背景盲选与 `0%` 本地资产权重盲评原稿（`4/4` 盲选室与盲评室均 `0` 次 Shell 调用，`review_sha256 = 7daa09e9a697...`），并同步后台启动第 26 轮中性盲选；
  2. 执行跨 24 轮全历史与兄弟实例公开固定版本去重，围绕头号高价值新问题（并吸纳 `R24-F01..F48` 强制准则：探测前效用反号前提校验、段内顺序随机化控制、中间连续后验与求解器对偶证书全量持久化）在剩余 `0.686` GPU 小时及 CPU 精确实验资源内启动第七周期首轮实测。
