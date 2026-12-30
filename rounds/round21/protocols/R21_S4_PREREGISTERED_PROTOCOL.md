# 第 21 轮阶段 4 事前锁定预注册实验协议（`R21_S4_PREREGISTERED_PROTOCOL.md`）

- **轮次与性质**：第 21 轮（`round21`，开放科研探索第 6 轮 · 第六周期 `R21–R24` 首轮）
- **查重前阶段 A+B 逐字节恒等 Git 锚定提交**：`6b60cc49aff923b04392faef57ced0721937c0c7`（父提交 `0e084a987954104651f214963e4d906431c3d85e`）
- **零重叠划分证书**：[R21_split_verification_report.json](../audits/R21_split_verification_report.json)（SHA-256 `6a5a39202fe234881148b5086c4abacd8e349c27a4930ac79d4b892d6d432de8`）
- **第 19–20 轮阶段 5 审计整改硬性执行条款（全面闭合 `R19-F01..F38` 与 `R20-F01..F38`）**：
  1. **零半合成脱钩重采样（闭合 `R20-F01..F05 [S1]`）**：两项实验轨道 B 全部直接运行于真实配对物理双子系统传感器观测（`UCI #447`、`UCI #507`）与真实百节点物理传感网潮汐波动符号（`UCI #204`、`UCI #321`），零潜变量重采样流、零人工注入边噪声。
  2. **校准集 `cal` 精确 $2^N$ 统计门禁 `G2` 与评价目标严格对齐（闭合 `R20-F15, F18..F21 [S1]`）**：协议正文声明的 `cal` 门禁在代码中严格对 `cal` 独立物理单元执行精确 $2^N$ 单侧符号翻转检验（绝不用 `val` 均值代替）；`verify_aligned_evaluation_target_r21` 强制选码、校准与验证统一采用同一真值 `0-1` 目标口径。
  3. **解析梯度优化收敛核验、逐方法独立重复性与五态多类纯桶保护（闭合 `R19-F01..F04, R20-F22, F23, F30, F36`）**：`verify_optimizer_convergence_r21` 强制核验全部 L-BFGS-B 优化的终态解析梯度无穷范数 $\le 10^{-4}$；`verify_multi_method_repeatability_r21` 对所有参比方案数组逐一独立核验双次推理零偏差；`safe_multiclass_bucket_summary_r21` 保护非空纯类条件桶绝不误回退；`HoldoutZeroAccessMonitorR21` 在退出 `/proc/self/fd` 扫描后持久化导出。

---

## 一、`EXP-R21-01`（盲选 `P-1`：接收端边信息下零预测增益变量的有限码率编码价值、联合混淆行动充分性与损失函数非等价）

1. **核心科学问题与竞争解释**：
   - *解释甲（点对点充分统计量约简可外推至边信息场景，或复杂瓶颈网络相对 8 状态联合混淆查表 `KB1` 具有不可替代的工程增益）*：当辅助变量 $U$ 满足 $I(Y;U)=0$ 且 $I(Y;U\mid T,Z)=0$ 时，保留 $U$ 在 `1-bit` 传输中无法稳定降低分类风险，或交叉熵选码已与 `0-1` 风险选出一致的保留决策；反之若存在正收益，需依赖端到端连续表示学习 `P1_Smooth01_LBFGS_1Bit` 才能超越简单离散条件码表。
   - *解释乙（接收端边信息击穿有限码率预测充分性 + 交叉熵连续删除区间 + 8 状态配对联合混淆码表 `KB1` 捕获核心机制）*：即使 $U\perp(Y,T)$ 且 $I(Y;U\mid T,Z)=0$，只要行动充分性交集条件 $\bigcap_u \arg\min_m C_d(t,u,m)\ne\varnothing$ 破缺，`1-bit` 编码保留 $U$ 即可严格降低误分率（并在无边信息或扩容至 `2-bit` 无损上传 $T$ 时归零），而全局最优交叉熵在连续区间 $s\in(1/2, s_{\mathrm{CE}}\approx 0.8574656893)$ 内主动删除 $U$；在真实配对双子系统传感器上，盲评提出的零额外参数**8 状态配对联合混淆经验 Bayes `0-1` 码表 `KB1_JointTU_Empirical01_1Bit`** 足以击败纯 $T$ 量化 `B0` 与交叉熵选码 `C1`，并吸收端到端连续瓶颈 `P1` 的工程收益。
2. **双轨道实验与杀手基线矩阵**：
   - **轨道 A（四项精确有理数与 80 位高精度定理验证）**：
     - 精确 `Fraction` 验证 World I（`AB` vs `AC`）与 World II（`AB` vs `CD`）在 25 个有理数格点 $s\in[0.40,1.00]$ 上恒满足 $U\perp(Y,T)$ 且 $I(Y;U\mid T,Z)=0$，穷举全部 `16` 张纯 $T$ 表与 `256` 张联合 $(T,U)$ 表验证 $\Delta R_{\mathrm{I}}(s)=\frac{(2s-1)_+}{60}$、$\Delta R_{\mathrm{II}}(s)\equiv 0$、无边信息 `1-bit` 与有边信息 `2-bit` 增益恒为 `0`，且盲评行动充分性交集充要判据零反例；
     - 85 位 `Decimal` 二分求解交叉熵临界点 $s_{\mathrm{CE}}\approx 0.857465689348\dots$，验证 $(0.50, s_{\mathrm{CE}})$ 内全部格点交叉熵全局最优码表严格删除 $U$ 而付出 $\frac{2s-1}{60}$ 的 `0-1` 准确率代价；
     - 精确 `Fraction` 验证盲评第 2.3 节 **World A vs World B**：两端边缘混淆 $P(Y,T,U)$ 与 $P(Y,Z,U)$ 逐项 `100%` 恒等（`TV == 0`），但联合误差耦合使 World A 获精确收益 $p_E(2s-1)_+/60$（$p_E=1/20, s=4/5$ 时为 `1/2000 = +0.05 pp`）而 World B 恒为 `0`。
   - **轨道 B1（`DS-EXT-UCI-HYDRAULIC-447` 硬件全因子零互信息工业液压台：`fit=9`, `cal=9`, `val=12` 个完整 40 循环物理宏扫描，`I(Y_Valve; U_Cooler) == 0.000000 bits`）** & **轨道 B2（`DS-EXT-UCI-WISDM-507` 51 人同源纳秒同步智能手表加速度计 $\to$ 陀螺仪：`fit=13`, `cal=12`, `val=16` 名独立受试者，主测 `wrist4` 手腕重力姿态线索 + 伴随 `action4` 零互信息段半期线索）**：
     - 仅在 `fit` 上用严格凸解析梯度 L-BFGS-B 拟合发送端局部预测类别 $T\in\{0,1,2,3\}$ 与接收端私有类别观测 $Z\in\{0,1,2,3\}$，在严格对齐 **`1.0 bit` 前向有效载荷（`0` 额外头部、`0` 反馈）**与同一真值 `0-1` 目标下一次性配对比较：`B0_PureT_01Opt_1Bit`（删除 $U$ 的 `16` 表最优）、`C1_JointTU_CEOpt_1Bit`（保留 $U$ 但按条件交叉熵最小化选出的 `256` 表最优）、`C2_MarginalIndep01_1Bit`（仅用两端边缘混淆乘积假设选码）、**`KB1_JointTU_Empirical01_1Bit`（盲评头号杀手基线：8 状态配对联合混淆经验 Bayes `0-1` 最优码表）**、`C4_ShuffledU_WithinT_1Bit`（$T$ 内打乱 $U$ 负对照）、端到端解析梯度收敛连续瓶颈 `P1_Smooth01_LBFGS_1Bit` 与 `C3_SmoothCE_LBFGS_1Bit`，以及解除速率瓶颈的 `UB_2Bit_LosslessT` / `UB_3Bit_LosslessTU`。
3. **预注册门禁（`G1..G7`，液压台按完整物理宏扫描聚类［`cal=9`, `val=12`］，智能手表按独立受试者聚类［`cal=12`, `val=16`］，全部通过方可申请解封确认集）**：
   - `G1`（零重叠与零确认集触碰）：`24/24` 跨划分交集全为 `0`，留出集浮点解析行数为 `0`，`HoldoutZeroAccessMonitorR21` 退出后零违规；
   - `G2`（`cal` 精确 $2^N$ 非坍缩、L-BFGS 解析梯度收敛与逐方法独立重复性）：`hydraulic_cooler cal`（`N=9`）与 `wisdm_wrist4_gravity cal`（`N=12`）上 `KB1` 均超出 `25.0%` 均匀基率至少 `20.0 pp`（`1/5`）且 **`cal` 自身精确 $2^N$ 单侧符号翻转 $p\le 0.025$**；全部 L-BFGS-B 运行终态梯度无穷范数 $\le 10^{-4}$；全部 `7` 种参比方法在 `val` 上逐一独立双次运行不一致率为 `0.0`；
   - `G3`（最低非零差异独立单元功效）：`hydraulic_cooler val` 非零差异宏扫描数 $\ge 6$（$p_{\min}=1/64\le 0.025$），且 `wisdm_wrist4_gravity val` 非零差异受试者数 $\ge 8$（$p_{\min}=1/256\le 0.025$）；
   - `G4`（硬件严格零互信息线索 $U$ 在 `1-bit` 下显著击败纯 $T$ 约简 `B0`）：在 `hydraulic_cooler val`（`12` 宏扫描，$I(Y;U)=0$）上，`KB1` 相对 `B0` 准确率提升 $\ge 1.00\text{ pp}$（`1/100`），单侧 97.5% LCB $>0$ 且精确 $2^{12}$ 单侧符号翻转 $p\le 0.025$；
   - `G5`（`0-1` 联合混淆码表显著击败交叉熵选码 `C1`）：在 `hydraulic_cooler val` 上，`KB1 - C1_JointTU_CEOpt_1Bit >= 0.50 pp`（`1/200`），单侧 97.5% LCB $>0$ 且精确 $2^{12}$ 单侧 $p\le 0.025$；
   - `G6`（端到端连续瓶颈 `P1_Smooth01_LBFGS_1Bit` 击败盲评 8 状态联合混淆码表杀手基线 `KB1`）：在主套件上 `P1 - KB1 >= 1.00 pp`（`1/100`），单侧 97.5% LCB $>0$ 且单侧 $p\le 0.025$（**若简单 8 状态查表 `KB1` 追平或反超连续瓶颈 `P1`，则按盲评第 6.3 节诚实判定离散联合混淆码表已充分实现该机制，不以复杂网络申请解封留出集！**）；
   - `G7`（51 人智能手表跨模态独立受试者复现）：在 `wisdm_wrist4_gravity val`（`16` 名未见受试者）上，`KB1 - B0 >= 1.00 pp`（单侧 97.5% LCB $>0$，精确 $2^{16}$ 单侧 $p\le 0.025$）。

---

## 二、`EXP-R21-02`（盲选 `P-4`：有限两比特顶点编码下的分布式二元语义同步、非线性收缩下界与空间集中反例）

1. **核心科学问题与竞争解释**：
   - *解释甲（非线性联合推断或无共享编号的空间连续弧集中部署 `CE1` 已能在同失真下实现全局恢复，或共享事件编号确定性哈希 `KB1` 已零开销吸收全部协同优势）*：或者独立选码可通过非线性编码表突破局部线性稳定性阈值；或者盲评构造的零共享编号空间连续弧集中 `CE1` 已能在要求宏观全局恢复优势（$\mathrm{Acc}_{\mathrm{global}}\ge 1/2+\eta$）时匹敌配对协同；再或者即便协同相变真实存在，公共事件时间戳确定性哈希 `KB1_SharedEventID_Hash_2Bit` 已在 `0` 额外通信比特下完全追平预共享随机币协同 `P4_RandomSharedCoin_2Bit`。
   - *解释乙（`65,536` 表精确角点凸不等式锁死独立选码 $\Omega(\sqrt{\varepsilon})$ 下界 + 固定全局优势消除空间弧投机 + 需额外协调资源超越公共编号哈希）*：全部 `65,536` 张 `2-bit` 顶点映射均满足角点凸支配 $\sum_{a<b}(v_{ab}-2D)_+\le 1-2D$；空间连续弧 `CE1` 虽能在弧内小口袋形成局部弱同步，但在宏观全局优势 $\eta=0.05$ 下仍受制于口袋面积 $\alpha^2$ 惩罚而败给全环协同；并在两套真实百节点物理传感网上检验协同相对独立选码 `B0`、空间弧 `CE1`、显式付费 `1-bit` 模式标志 `C2` 及零开销公共事件编号哈希 `KB1` 的真实收益边界。
2. **双轨道实验与杀手基线矩阵**：
   - **轨道 A1（全部 `4^8 = 65,536` 张 `2-bit` 编码表精确有理数穷举证明）** & **轨道 A2（`N=6,000` 环弦图空间弧反例 `CE1/CE2` vs 固定全局优势 $\eta=0.05$ 标度实验）**：
     - 精确 `Fraction` 穷举全部 `65,536` 张表，核验线性界 $w_{AB}+w_{AC}+w_{BC}\le 1+4D$（`0` 违背）、精确复现盲评报告的 **`5,568` 张超线性编码表**，并核验修正角点凸不等式 $\sum_{a<b}(v_{ab}-2D)_+\le 1-2D$ 在 `D_A` 与 `D_min` 双口径下均为 **`0 / 65,536` 违背**；
     - 在 $N=6,000$、$\varepsilon\in\{0.005, 0.010, 0.020, 0.035\}$ 同整数关系节点数 $K_{\mathrm{rel}}$ 下同时测量 `B0_UniformIID`、`CE1_SpatialContiguousArc`（弧内准确率 vs 全局准确率）、`CE2_ChordBothInArc` 与 `KB1_SharedEventID` 是否跨过固定全局优势线 `55.0%`（$1/2+\eta$）。
   - **轨道 B1（`DS-EXT-UCI-PEMS-SF-204` 旧金山湾区 `963` 路真实高速公路传感器网：`fit=100` 天、`cal=20` 个 4 日队列、`val=32` 个 4 日队列，`10/10/12` 天清空护城河）** & **轨道 B2（`DS-EXT-UCI-ELD-GRID-321` 葡萄牙 `329` 户真实连续活跃智能电表网：`fit=150` 天、`cal=20` 个 6 日队列、`val=32` 个 6 日队列，`14` 天两整周清空护城河）**：
     - 每个队列前半程自然日构建环加随机匹配校准事件、**严格后半程未来自然日**评测跨传感器新事件同向判断准确率；仅用 `fit` 估计物理相关系数 $\hat{\rho}_{\mathrm{fit}}$，仅在 `cal` 上通过 `select_constrained_cal_candidate_r21` 在局部失真约束 $D\le 0.15$ 下锁定 $p^\star$；
     - 在严格同码率 **`2.0 bits/传感器`** 与完全相同整数关系节点数 $K_{\mathrm{rel}}$ 下配对评测：`B0_UniformIID_2Bit`、`CE1_SpatialContiguousArc_2Bit`、`CE2_ChordBothInArc_2Bit`、**`KB1_SharedEventID_Hash_2Bit`（盲评零开销公共事件编号确定性哈希杀手基线）**、`P4_RandomSharedCoin_2Bit`（预共享配对随机币）、`C1_BrokenChordID_2Bit`（打乱弦配对因果负对照）、`C2_Paid1BitFlag_Equal2BitTotal`（从 `2-bit` 预算中扣除 `1-bit` 显式模式标志后的严格等预算方案）以及 `UB_3Bit_Lossless`（`3.0 bits/传感器` 无损三事件基准）。
3. **预注册门禁（`G1..G7`，两套传感网均按护城河隔离的多日独立图队列聚类［`cal=20` 精确 $2^{20}$ 符号翻转；`val=32` 精确 $2^{32}$ 折半查找符号翻转］，全部通过方可申请解封确认集）**：
   - `G1`（零重叠、时间护城河与零确认集触碰）：`24/24` 跨划分交集全为 `0`，留出集浮点解析行数为 `0`，`HoldoutZeroAccessMonitorR21` 退出后零违规；
   - `G2`（`cal` 带约束可行性、`cal` 精确 $2^{20}$ 符号翻转与 `val` 8 方案逐一独立重复性）：两套数据 `select_constrained_cal_candidate_r21` 均满足 `calibration_feasible == True`（$D\le 0.15$），`cal` 20 队列上 `KB1 > 50.0%` 的精确 $2^{20}$ 单侧符号翻转 $p\le 0.025$，且 `val` 全部 `8` 种方案逐一独立双次推理不一致率为 `0.0`；
   - `G3`（最低非零差异队列功效）：`PEMS-SF val`（`32` 队列）与 `ELD val`（`32` 队列）非零差异队列数均 $\ge 16$；
   - `G4`（`963` 传感器真实高速网配对协同显著击败独立选码 `B0`）：在 `PEMS-SF val`（`32` 队列）上，同失真同 `2-bit` 配对协同（`KB1`）相对 `B0_UniformIID_2Bit` 未来新事件判断准确率提升 $\ge 3.00\text{ pp}$（`3/100`），单侧 97.5% LCB $>0$ 且精确 $2^{32}$ 单侧符号翻转 $p\le 0.025$；
   - `G5`（全局同步显著击败零共享编号空间连续弧反例 `CE1`）：在 `PEMS-SF val` 上 `KB1 - CE1_SpatialContiguousArc_2Bit >= 2.00 pp`（`2/100`，单侧 97.5% LCB $>0$，精确 $2^{32}$ 单侧 $p\le 0.025$），且在 `ELD val` 上单侧 97.5% LCB $>0$；
   - `G6`（需额外协调资源的 `P4_RandomSharedCoin_2Bit` 显著超越零开销公共事件编号哈希杀手基线 `KB1_SharedEventID_Hash_2Bit`）：`P4_RandomSharedCoin_2Bit - KB1_SharedEventID_Hash_2Bit >= 1.00 pp`（`1/100`），单侧 97.5% LCB $>0$ 且单侧 $p\le 0.025$（**若零额外开销的公共事件编号确定性哈希 `KB1` 追平预共享随机币方案，则按盲评第 5.8 节诚实确认公共事件身份哈希已足以零成本实现该协同相变，拒绝为复杂协调协议申请解封留出集！**）；
   - `G7`（`329` 户真实智能电网跨领域复现）：在 `ELD val`（`32` 队列）上，`KB1 - B0 >= 3.00 pp`（单侧 97.5% LCB $>0$，精确 $2^{32}$ 单侧 $p\le 0.025$）。

<!-- R21_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP-R21-01": {
    "experiment_id": "EXP-R21-01",
    "num_classes_k": 4,
    "primary_forward_bits": 1,
    "lossless_upload_bits": 2,
    "num_pure_t_encoders": 16,
    "num_joint_tu_encoders": 256,
    "wisdm_val_subjects": 16,
    "wisdm_cal_subjects": 12,
    "hydraulic_val_sweeps": 12,
    "hydraulic_cal_sweeps": 9,
    "min_excess_over_baserate": "1/5",
    "min_discordant_wisdm_subjects": 8,
    "min_discordant_hydraulic_sweeps": 6,
    "min_acc_gain_over_pure_t_b0": "1/100",
    "min_acc_gain_over_ce_c1": "1/200",
    "min_neural_gain_over_kb1_table": "1/100",
    "lbfgs_max_grad_inf_norm": "1/10000",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  },
  "EXP-R21-02": {
    "experiment_id": "EXP-R21-02",
    "per_vertex_bits": 2,
    "lossless_vertex_bits": 3,
    "num_exhaustive_2bit_tables": 65536,
    "expected_superlinear_tables": 5568,
    "max_allowed_local_distortion_d": "3/20",
    "macroscopic_global_advantage_eta": "1/20",
    "pems_num_sensors": 963,
    "pems_cal_cohorts": 20,
    "pems_val_cohorts": 32,
    "eld_cal_cohorts": 20,
    "eld_val_cohorts": 32,
    "min_discordant_pems_cohorts": 16,
    "min_discordant_eld_cohorts": 16,
    "min_sync_gain_over_iid_b0": "3/100",
    "min_sync_gain_over_spatial_ce1": "2/100",
    "min_active_coord_gain_over_kb1_hash": "1/100",
    "bp_num_iterations": 140,
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R21_EXECUTABLE_CONSTANTS_JSON_END -->
