# 第 44 轮（实例 C 新分工第 2 轮）科研组会摘要

- **轮次定位与分工**：实例 `C` (`semcom-research-lead`) 新持续分工（~80% `DINOv2` 三视角高阶丢包与多视角融合 + ~20% `VAR` 软接收）第 2 轮收官；完成 Section 三.4 有限历史 ($H=16$) 解析协议建模、一维高阶统计量 $D=N_1-N_2$、非平稳漂移/过期/反向误码及联合叠加反例、3 块交织敏感度与同预算协作保护总账、独立 `--effort xhigh` 法证审计与全部修订，并产出**第 11 次四轮导师比较报告**（[ADVISOR_REPORT_R41_R44_zh.md](ADVISOR_REPORT_R41_R44_zh.md)）及**两轮去留评估**。
- **决策分类**：**继续深入并明确收窄工程生态位（进入第 45 轮外部 `ALOI-CALIB` 显存监控修复与双轴定律前瞻验证，同时并行开展约 20% `VAR-d16` 干净原图与无噪生成图可读性初筛）**；严守 `ALOI-CONFIRM` 与全历史留出集 100% 封存。

---

## 一、原有判断与意外现象

- **原有判断**：直觉上以为在有限历史 $H=16$ 下需要复杂的高维历史似然比才能做高阶丢包适配，且六个低阶计数（`Six`）只会在 $H$ 足够大时逐渐失去有限样本信息、或者缓慢提升；同时，以为单独检验漂移（$p_{\rm sw} \le 0.05$）和单独检验反向误码（$\varepsilon_{\rm fb} \le 0.20$）就能拼接出稳健的工程部署条件。
- **意外现象（全部经独立 `--effort xhigh` 零导入复算核实，数值误差 `<= 2.22e-15`）**：
  1. **精确对数似然比分解与 1D 统计量 $D = N_1 - N_2$ 近乎无损**：两环境 $H$ 块精确对数似然比为 $\mathrm{LLR}(\mathcal H) = \ln(3)\,D + \ln(11/9)\,E$，其中 $D = N_1 - N_2 = \sum_{t=1}^H(\sum_i X_{ti} - 3\sum_{i<j} X_{ti}X_{tj} + 6 X_{t1}X_{t2}X_{t3})$ 每块权重是 $E=N_3-N_0$ 的 **`5.4747×`**。在平稳 `H=16` 下，仅 33 态（`6 bit`）的 $D$ 辨识率达 **`89.71%`**（vs `Full LLR` `90.73%`），在 `L1/L2/L3` 捕获 **`97.8%–98.3%`** 完整毛增益（`L1: +0.03052`, `L2: +0.02421`, `L3: +0.01050 nat`，冻结策略 95% CI 均严格为正；`M1` `+0.00247 [-0.00229, +0.00727]` 仍证据不足）；由接收端本地判决仅回传 **`1 bit` 动作**在无噪下精确达到 `100% Full` 效用（相对原始 `48-bit` 掩码比特效率高 `48×`；发送端仅从该 1 bit 动作反推状态的辨识率为 `87.27%–90.68%`）。
  2. **`Six` 呈现非单调走势并在格点局部中心极限定理下永久受限于 `75.75%`**：六个低阶计数均值完全相等，但 $6\times 6$ 协方差矩阵相差 $\max|\Sigma_L-\Sigma_H| = 1/16$。逐整数枚举 `H=1..16` 揭示其真实峰值出现在 **`H=9`（`78.759%`，10,648 类）**，随后在 `H=16` 回落至 `78.170%`、在 `H=32` 降至 `76.894%`（`8,656,417` 类，经审计精确枚举），最终按多维格点局部中心极限定理（`STATS8` 生成 $\mathbb{Z}^6$ 单位行列式格点且 $\Sigma_L,\Sigma_H$ 严格正定）永久收敛至确定性高斯全变差上限 **`75.7450%`**，永不达 `100%`；而 $D$ 在平稳 IID 下指数收敛至 `100%`（`H=32: 96.43%`）。
  3. **有噪反向链路与三因素联合坍缩**：在 `L3 (w=0.23)` 独立 `BSC` 上，5-bit `Rep-5` 保护 1-bit 动作（无论 `Full` 或 `D` 导出）在 `ε=0.01–0.20` 以更少比特全面胜过未编码 6-bit $D$（`ε=0.20` 下 `Full+Rep5: +0.00863 [+0.00134, +0.01605]`、`D+Rep5: +0.00842 [+0.00107, +0.01591]` vs 6-bit `D` `+0.00483` CI 跨零）。**然而独立审计揭示的联合复合反例（已纳入 `r44_joint_drift_bsc.csv`）证明漂移、延迟与误码呈强乘法叠加衰减**：在 `L3 p_sw=0.05, ε=0.20` 下，即便 `d=0` 未编码 `1-bit` 也直接归零，`d=2` 时 `D+Rep5` 亦彻底归零（`Full+Rep5` 仅剩 `+0.000176 nat`）。
  4. **外部强基线（跨块交织与 3 相机协作保护）压倒性划出窄生态位**：在 `FP32` 同前向字节预算下，允许 `+2` 块缓存的 **3 块交织（`ρ=0`，0 协作，0 反馈）** 将全丢失率 $P(000)$ 由 `31.25%` 砍至 `12.50%`，毛效用反超 1 块 `Full` **`+0.151` 至 `+0.619 nat`（`19.9×–59.2×`）**，在参数敏感度混合模型中条件盈亏平衡混合权重高达 **`ρ* = 0.9261–0.9834`**；允许 **3 相机协作**时，即便是只传主 3 视角的 `RS(3,1)` 在 `L2–M1` 已超 `+0.073–+0.105 nat`，若进一步在 `24,576 b` 预算内采用解析反事实压缩复制 **`RS31_INT8_AAB_counterfactual`** 更达 **`+0.145–+0.387 nat`**！仅 2 相机且不携带辅包 `B` 的 `RS32_FP32_wide101` 亏损 `-0.103` 至 `-0.288 nat`（仅限该载荷分配）。

## 二、竞争解释、判别证据与独立审计修订

- **竞争解释与判别证据**：
  - *竞争解释 A（“高阶统计必须昂贵回传全掩码”）*：被精确解析分解 $\mathrm{LLR} = \ln(3)D + \ln(11/9)E$ 与 `D/1-bit Rep-5` 实证推翻——`D` 捕获 `97.8%–98.3%` 增益且接收端本地判决 `1-bit/Rep-5` 即可在稳态/慢变信道运行（需单列有噪反馈下的主/辅包头标识开销）。
  - *竞争解释 B（“高阶适配是普适增益，随时值得部署”）*：被本轮交织敏感度模型、协作编码对照、盲目稳态阈值在快变信道转负（`L3 p_sw≥0.10` `-0.00192` 至 `-0.00455 nat`）及三因素联合归零反例彻底证伪——**交织与跨相机协作一旦可用即占据绝对优势**。
- **独立法证审计 (`R44-AUDIT`, `gpt-6.3-astra --effort xhigh`)**：绑定裁决 **`PASS_WITH_AMENDMENTS`**（[R44_audit_C1_codex.md](../reviews/R44_audit_C1_codex.md)）。全部 `1,167` 行原始 CSV 及 `10,000` 次自助法区间复算误差 `<= 2.22e-15`，独立 `419` 万步 HMM 仿真偏差 `<= 1.68 SE`。本轮已全部落实审计要求的每一项修订：① 修复 `Uncoded_FP32_Interleave_rho0` 与 `rho*` 校准选择一致性（实现零数值差异）；② 逐整数枚举 `H=1..16` 确立 `Six` 真实峰位 `H=9`（`78.759%`）、确定性 Gil–Pelaez 高斯积分 `75.7450%` 及 $\mathbb{Z}^6$ 格点局部 CLT 证明；③ 补充 `D_1bit_rep5_aware`、`r44_joint_drift_bsc.csv` 三因素联合反例表与 `RS31_INT8_AAB_counterfactual` 协作压缩对照；④ 披露 `M1` 漂移感知微小负反例（`-5.06e-6` 至 `-2.67e-8`）、有噪反馈下主/辅包标识头前提及毛效用与净效用区分，**正式撤回原“四条充要条件”表述并改写为经验毛效用适用区间**；⑤ 修正 `run_r44_c1.py` 复现命令使 `sha256_ledger.json` 自动包含 `REPORT.md`。

![R44 最具解释力四联图：Six 真实峰值与 CLT 天花板、漂移与过期、有噪反向编码及交织/FEC 生态位](fig_R44_most_explanatory.png)

## 三、两轮去留判断、资源消耗与第 45 轮执行计划

- **两轮阶段性去留判断（R43–R44，详参 [ADVISOR_REPORT_R41_R44_zh.md](ADVISOR_REPORT_R41_R44_zh.md)）**：
  - **主线决策：继续推进第 45 轮外部 `ALOI-CALIB` 决定性验证（不提前解封 `ALOI-CONFIRM`）**。R43–R44 在 `0.0` GPU 分钟内已把 DINOv2 多视角高阶丢包问题从模糊经验现象提升为三条可证伪、可前瞻预测的清晰理论-协议柱石（双轴几何定律 + `Six` 格点局部 CLT 天花板 vs 1D $D$ + 精确外部边界生态位）。唯一未决的生死关口是**跨数据集外部泛化**：双轴切换区间与 1D 统计量优势能否在全新采集环境的 `ALOI-VIEW` 上由校准侧提前预测？
- **本轮算力与数据隔离**：`0.0` GPU 分钟（累计窗口保持 **`1.9664 / 6.00` A800 GPU 小时**，`67.2%` 配额余量）；纯 CPU 修订复算 `23.43 s` wall / `11.07 s` CPU / `209.0 MiB` `VmHWM`；`0/18` 历史锁定确认集打开，**`ALOI-CONFIRM` (`100` 对象) 100% 封存**。
- **关键证据链与复算命令**：
  - 修订版报告与代码：[REPORT.md](../../../experiments/R44-C1_finite_history_real_protocol/REPORT.md) ｜ [run_r44_c1.py](../../../experiments/R44-C1_finite_history_real_protocol/run_r44_c1.py) ｜ [r44_state_id_scaling.csv](../../../experiments/R44-C1_finite_history_real_protocol/r44_state_id_scaling.csv) ｜ [r44_stationary_policies.csv](../../../experiments/R44-C1_finite_history_real_protocol/r44_stationary_policies.csv) ｜ [r44_joint_drift_bsc.csv](../../../experiments/R44-C1_finite_history_real_protocol/r44_joint_drift_bsc.csv) ｜ [r44_equal_budget_protection.csv](../../../experiments/R44-C1_finite_history_real_protocol/r44_equal_budget_protection.csv) ｜ [sha256_ledger.json](../../../experiments/R44-C1_finite_history_real_protocol/sha256_ledger.json)
  - 独立审计与导师报告：[R44_audit_C1_codex.md](../reviews/R44_audit_C1_codex.md) ｜ [ADVISOR_REPORT_R41_R44_zh.md](ADVISOR_REPORT_R41_R44_zh.md)
  - 一键复算：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/R44-C1_finite_history_real_protocol/run_r44_c1.py`
- **第 45 轮已入队任务（本轮发布核验后自动推进）**：
  1. **`R45-C1`（Section 三.5 · `ALOI-CALIB` 容器级显存监控修复 + 规范 FP32 预处理认证 + 双轴几何定律外部前瞻校准）**：在严格 `unshare -m -n` + `LD_PRELOAD` 物理隔离下（100% 封存 `ALOI-CONFIRM`），采用受控分配握手绑定宿主机 PID 的独立 `nvidia-smi` 显存监控修复 R32 遗留缺陷；使用规范 `HF-FP32`（零 BF16）完成 `ALOI-CALIB`（100 对象）在 R28 锁定退化阶梯（`L2/L3/M1`，5 种子）下的全量提取与单视角基准筛选，并在 `ALOI-CALIB` 内部分层检验双轴切换区间 `[w_L, w_H]`、1D $D=N_1-N_2$ 与 `Rep-5` 预测，冻结全部新旧对照阈值后再决定第 46 轮是否启封 `ALOI-CONFIRM`；
  2. **`R45-V1`（Section 三.6 · 约 20% 辅线低成本摸底）**：在 `R25-P1` 既有冻结 `VAR-d16` + `Qwen2-VL-2B` 资产上，开展干净原图 vs 无噪生成图的物体类别与属性可读性诊断，并将条件尺度-6（`432 bit`）与前缀有噪全计费端到端实验严格分表设计。
