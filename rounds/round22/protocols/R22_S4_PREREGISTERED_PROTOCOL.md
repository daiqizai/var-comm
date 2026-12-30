# 第 22 轮（`round22`）阶段 4 事前锁定实验协议（`R22_S4_PREREGISTERED_PROTOCOL.md`）

- **协议锁定性质**：本协议在运行任何第 22 轮正式开发集（`--mode dev`）实验前一次性提交 Git 锁仓；整个阶段 4 执行、阶段 5 独立只读法医审计与阶段 6 发布期间，所有受控协议与实验源码文件必须保持 **`0` 字节改动**，所有四套确认留出集（`*_confirm_holdout.json`）严格保持 **`100% SEALED_NOT_RUN`（`0` 次打开、`0` 个传感器浮点数解析）**。
- **单线程确定性数值约束**：全部正式运行与合成干跑统一设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`，通过 `CallLevelSeedLedgerR22`（`R22_CHILD_RNG_V1`）管理全部伪随机流，确保跨进程逐单元格 `0 ULP` 确定性复现。

---

## 一、`EXP-R22-01`（盲选第 1 名 `R22_BLIND_P2`，初排 `87.65`）：有限协作规模训练内生制造的信息限制相关性与跨规模排名反转

### 1.1 核心假设、竞争解释与可证伪预测
- **会改变去留的科学问题**：当多个终端在共同环境干扰 $U$ 与独立测量噪声下通过双通道观测 $(X_i, Z_i)$ 协同估计目标 $S$ 且每端仅能发送 `1 bit` 消息时，为小规模协作（$K_{\mathrm{train}}=2$）联合优化的灵活共享神经编码器 `P2_SharedMLP_1Bit` 是否会在 `K=2` 部署时优于直接消除本地参照干扰的 `KB2_LocalRefSub_1Bit`，却在大规模协作部署（`UCI #487` $N=14$、`UCI #374` $N=8$，且接收端在每一规模 $N$ 均使用 `cal` 集独立重拟合的最优融合器）时因主动保留了跨终端非对角相关干扰 $\hat{\rho}_{\mathrm{offdiag}} > 0$ 而被 `KB2_LocalRefSub_1Bit` 或零额外比特双组微异构编码 `KB1_TwoGroupHetero_1Bit` 反超？
- **两种竞争解释**：
  - **解释甲（接收端融合失配或参数化过简）**：扩容饱和仅因接收端未针对新终端数 $N$ 重新校准，或仅出现在一维线性阈值规则中；一旦接收端逐规模 $N$ 最优重拟合并允许非线性双通道 `MLP` 共享编码，小规模最优编码在大规模下仍保持最优。
  - **解释乙（有限规模任务目标内生奖励信息限制相关方向）**：原始 $(X_i,Z_i)$ 本可消去共同干扰，但有限 $K$ 目标为压低本地参照通道独立噪声而主动混入共同干扰，使消息携带不可由同构平均消除的非对角跨终端残余相关；即便接收端逐规模最优重拟合，大 $N$ 下仍发生可由训练后无偏非对角相关 $\hat{\rho}_{\mathrm{offdiag}}$ 预言的排名反转。

### 1.2 轨道设计与参比方案（对齐每终端比特预算与接收端可见信息）
1. **轨道 A（四项精确高斯数值积分与非参数一阶变分定理核验）**：
   - `A1`：$K \in \{4, 8, 16, 32, 64\}$ 下 `600` 点与 `1,000` 点 [-8,+8] Gauss-Legendre 高分辨正态求积双精度交叉校验精确贝叶斯 MSE $R_N(a)$（覆盖 $N=6,300$ 窄二项似然峰），核实 $a_K^\star$、首次反超规模 $N_{\mathrm{cross}}(K) = 2K+3 \in \{11, 19, 35, 67, 131\}$、极限地板 $R_\infty(a_K^\star)$ 与两倍地板规模 $N_{2\times}(K) \in \{36, 122, 439, 1638, 6300\}$；
   - `A2`：盲评无量化一维标量投影闭式对照 $\delta_K^{\mathrm{lin}} = \frac{1}{K+1}$，$N_{\mathrm{eq}}^{\mathrm{lin}} = 2K+1$，定量分离一维投影不可逆性与 `1-bit` 量化效应；
   - `A3`：盲评非参数局部最优性冲突核验（任意无干扰平滑共享二元编码 $q(x,z)=\psi(x-z)$ 在有限 $K \in \{2,4,8,16,32\}$ 沿充分统计量方向 $T=X-\frac{1}{2}Z$ 的一阶风险导数严格为负）+ 单终端边缘同分布正反干扰方向匹配二维积分干预（$N=64$: 全正向 `0.201449` vs 正反各半 `0.074258` vs 直接扣除 `0.048921`）+ 微异构 `KB1`（$a_\pm = a_4 \mp 0.05$）；
   - `A4`：高动态范围 $\sigma_S^2 = 4.0 > v = 2.0$ 下 `1-bit` 饱和慢衰减（$N \cdot R_N(1)$ 随 $N$ 发散）与本地抖动恢复对照。
2. **轨道 B（双零重叠物理多传感器阵列实测：`DS-EXT-UCI-GAS-TEMP-MOD-487` $K_{\mathrm{train}}=2 \to N \in \{2,4,8,14\}$ & `DS-EXT-UCI-APPLIANCES-374` $K_{\mathrm{train}}=2 \to N \in \{2,4,6,8\}$）**：
   - **`P2_SharedMLP_1Bit`（Group A，`1 bit`/终端）**：双层 `MLP`（输入 2 维标准化 `(x_i, z_i)`，隐藏层 `8` 个 `tanh` 单元，中心化零均值输出对数几率防偏置饱和），在 `fit` 集通过精确 $K=2$ 二项计数条件贝叶斯 MSE + 解析梯度 L-BFGS-B（`6` 次多起点，强制经验消息熵 $H_{\mathrm{emp}}(M) \ge 0.30$ bits 非坍缩门禁）训练，冻结后硬阈值输出 `1 bit`；
   - **`C1_SharedLinear_1Bit`（`1 bit`/终端）**：在 `fit` 集针对 $K=2$ 协同 MSE 网格+Powell/L-BFGS 优化的共享线性阈值编码 $\mathbf{1}\{x_i - a z_i - \tau \ge 0\}$；
   - **`KB1_TwoGroupHetero_1Bit`（Group B，盲评杀手基线，`1 bit`/终端，`0` 额外信令）**：偶编号与奇编号终端分别使用在 `fit` 集联合训练的双组微异构 `1-bit` 编码器，接收端使用 `(T_{even}, T_{odd})` 二维计数表在 `cal` 集重拟合；
   - **`KB2_LocalRefSub_1Bit`（Group C，提案杀手基线，`1 bit`/终端）**：在 `fit` 集估计共同干扰方向正交化系数 $\hat{\gamma}_{\mathrm{ref}}$（消除跨终端共同模式/湿度耦合），本地直接发送 $\mathbf{1}\{x_i - \hat{\gamma}_{\mathrm{ref}} z_i - \tau \ge 0\}$；
   - **`C2_SharedMLP_2Bit`（`2 bits`/终端，机制扩容对照）**：每终端输出 `4` 档（双比特）的学习型编码器，检验新增第 2 比特是否消除共同干扰饱和地板；
   - **`C3_Unquantized1D_LinProj`（无量化一维标量投影反方对照）**：发送未量化标量 $L_i = x_i - a_{K=2}^{\mathrm{lin}} z_i$；
   - **`UB_Central_Full2Ch`（Group D，无通信约束中央两通道融合上界）**：直接汇总全部 $N$ 台终端原始 `(x_i, z_i)` 在 `cal` 集拟合 Ridge 最优估计。

### 1.3 预注册门禁（`G1–G7`，前置失败自动短路确认性晋级申请）
- **`G1`（数据零重叠与留出集零触碰）**：`fit/cal/val` 独立单元交集为 `0`，`HoldoutZeroAccessMonitorR22` 全程 `0` 违规；
- **`G2`（校准集非坍缩、编码器消息熵非退化与全方法逐样本重复性）**：两数据集上 `P2_SharedMLP_1Bit`、`C1`、`KB1`、`KB2` 在 `fit` 与 `cal` 上的消息熵均 $\ge 0.30$ bits（彻底杜绝 `R21-F11` 常数消息坍缩），`cal` 集上最大规模 $N_{\max}$ 的 `UB_Central` 相对零通信先验均值 MSE 降低 $\ge 25\%$，且全部参比方法在 `val` 全样本双遍独立推理 `max_abs_diff == 0`；
- **`G3`（逐主对比独立统计功效，闭合 `R21-F14`）**：`Gas #487`（`val=24` 块）与 `Appliances #374`（`val=32` 日）上大 $N_{\max}$ 处主反转对比 `MSE(P2_SharedMLP_1Bit) - MSE(BestSimple_1Bit)`（其中 `BestSimple_1Bit` 由 `cal` 集在 `KB2` 与 `KB1` 中唯一冻结选出！）的非零差异单元数均 $\ge 12$；
- **`G4`（主数据集 `Gas #487` 跨规模排名反转确认）**：在 `Gas #487` 未见 `val` 上：① 训练规模 $N=2$ 时 `P2_SharedMLP_1Bit` 不劣于 `KB2_LocalRefSub_1Bit`（或取得正训练规模收益 $\mathrm{MSE}_{N=2}(\mathrm{KB2}) - \mathrm{MSE}_{N=2}(\mathrm{P2}) > 0$）；② 最大部署规模 $N=14$ 时，`cal` 预选的 `BestSimple_1Bit` 反超 `P2_SharedMLP_1Bit`，配对相对 MSE 恶化率 $\frac{\mathrm{MSE}_{14}(\mathrm{P2}) - \mathrm{MSE}_{14}(\mathrm{BestSimple})}{\mathrm{MSE}_{14}(\mathrm{BestSimple})} \ge 5.0\%$（绝对 MSE 差 97.5% 单侧聚类 Bootstrap LCB $> 0$，精确 $2^{24}$ 单侧符号翻转 $p \le 0.025$）；
- **`G5`（无偏非对角干扰相关机制判别，闭合 `R21-F01`）**：`Gas #487` 上 `P2_SharedMLP_1Bit` 在共同湿度干扰方向上的残余敏感度与无偏跨终端非对角残差相关 $\hat{\rho}_{\mathrm{offdiag}}(\mathrm{P2})$ 严格高于 `KB2_LocalRefSub_1Bit`，且 `2-bit` 编码 `C2_SharedMLP_2Bit` 在 $N=14$ 消除至少 $35\%$ 的 `P2 - UB_Central` 超额误差；
- **`G6`（量子化超越纯一维线性投影的独立增量）**：在 `Gas #487` $N=14$ 上，`1-bit` `P2_SharedMLP_1Bit` 的跨规模相对退化幅度显著大于无量化一维标量投影 `C3_Unquantized1D_LinProj`（证明现象不全由无量化一维投影解释）；
- **`G7`（跨领域无线传感网 `Appliances #374` 复现）**：在 `Appliances #374`（`val=32` 日，$N=8$ 房间）上，`cal` 预选的 `BestSimple_1Bit` 相对 `P2_SharedMLP_1Bit` 取得显著 MSE 改善（单侧精确 $2^{32}$ 符号翻转 $p \le 0.025$，相对改善 $\ge 3.0\%$）。

---

## 二、`EXP-R22-02`（盲选第 2 名 `R22_BLIND_P1`，初排 `86.05`）：局部抽查核验下的可信任务通信复杂度、漂移平台与成对核验替代边界

### 2.1 核心假设、竞争解释与可证伪预测
- **会改变去留的科学问题**：当发送端具有放行高风险批次的局部利益动机（`Scania #421` 官方 `500:10` 代价），且接收端受限于局部原始记录核验预算（平均每批核验 `1.0` 项原始记录）时：① 在**每批硬上限至多核验 `1` 项记录（$B_{\max}=1$）**下，针对跨队列风险基率漂移学习出的 `3-bit` 放行+拦截双向证据分区编码 `P1_3Bit_LearnedEvidence` 能否显著压低策略性发送端最佳响应 LP 的不可察觉错误放行率，击败 `1-bit` 报告 `B0`、同码率无关填充 `C1_3Bit_RandPad` 以及仅对拦截消息附带报警位置的 `KB3_3Bit_CoAlarmWitness`？② 一旦允许**跨批次重分配相同平均核验预算（$\bar{B}=1.0$ 项/批）**，零额外报告比特的半数批次成对抽查 `KB1_1Bit_PairedHalfAudit` 或随机 $1/8$ 批次全量复检 `KB2_1Bit_RandomFullAudit` 是否足以追平或击败 `3-bit` 前向编码 `P1`？
- **两种竞争解释**：
  - **解释一（抽查样本量或一般冗余比特解释）**：不可检测操纵仅源于有限样本波动或单比特容量过小；附加任意 `2-bit` 辅助摘要 `C1_3Bit_RandPad` 或单纯报告拦截报警位置 `KB3` 即可在跨队列漂移下消除操纵空间。
  - **解释二（联合边缘不可识别零空间与区间漂移放行消息合并漏洞）**：单坐标抽查仅锁定条件一阶边缘 $P(M, X_j)$；在自然跨队列风险基率漂移下，仅核验拦截消息的 `KB3` 因所有正常批次共享单一放行消息 $M=0$ 而落入盲评证明的精确风险平台 $H^\star \ge w$，唯有对**放行消息本身按零报警见证分区（`P1`）**或**跨批次重分配核验深度以直接观测跨记录联合分布（`KB1` / `KB2`）**才能打破不可识别零空间。

### 2.2 轨道设计与参比方案（发送端对每种机制均独立重求精确最佳响应 LP）
1. **轨道 A（三项精确有理数与原始—对偶线性规划定理核验）**：
   - `A1`：$d=2$ 全部 `65,536` 确定性策略穷举（`3` 个统计恒等策略，最大总体错误放行 `2/16 = 12.5%`，高风险条件错误放行 `2/7 = 28.5714%`）+ $d \in \{2, 3, 4\}$ 精确 LP 原始—对偶认证（已知信源下 $K=2 \dots d$ 存在严格正不可检测错误放行，$K_{\min}=d+1$ 精确归零 `0/1`）；
   - `A2`：盲评区间漂移平坦平台定理精确有理数与 LP 双重认证：在 $d \in \{2, 3, 4\}$，$\pi_0 = 2/5, \rho = 1/50$（$[L,U]=[0.38, 0.42], w=1/25=4\%$）下，遍历 $K \in \{d+1, \dots, 2^d\}$（含随机化诚实编码零空间 $Q c = 0$ 交换构造）验证跨分布最坏不可检测错误放行恒等于 $w = 1/25$，且在 $K = 2^d + 1$ 精确跌落至 `0`；
   - `A3`：有限批次 $N \in \{25, 50, 95, 150, 300\}$ 下零额外比特成对半数抽查 `KB1` 的检出功效曲线（核实 $d=2, h=1/8 \implies N=95$ 批检出率 $\ge 95\%$）。
2. **轨道 B（双零重叠真实工业质检数据集最佳响应 LP 实测：`DS-EXT-UCI-APS-SCANIA-421` `32` 车队批次 & `DS-EXT-UCI-SECOM-179` `25` 晶圆生产批，$d=4, 2d=8$）**：
   - 在 `fit` 集固定 8 路子系统异常报警分位阈值与诚实非对称代价最优放行规则（确保所有参比机制具有**完全相同的诚实任务放行决策与诚实业务代价**，彻底排除“收益来自诚实准确率变化”的混杂！）；由 `cal` 集经验跨批次风险基率波动半宽与有限样本抽查容差唯一锁定接收端统计核验容忍带 $(\hat{\rho}_{\mathrm{cal}}, \hat{\varepsilon}_{\mathrm{audit}})$；
   - 对每个验证批次及全部 6 种机制，使用 `scipy.optimize.linprog(method="highs")` 精确求解策略性发送端最大化错误放行率 $\Delta \Pr(D=1, Y=1)$ 的最佳响应联合分布（同时输出条件高风险漏放率 $\Delta \Pr(D=1 \mid Y=1)$ 与按官方 `500:10` 代价折算的每车策略性期望损失增量）：
     1. `B0_1Bit_SingleAudit`（`1 bit` 报告，每批单记录均匀抽查，$B_{\max}=1, \bar{B}=1.0$）；
     2. `C1_3Bit_RandPad_SingleAudit`（`3 bits` 报告［`1 bit` 决策 + `2 bits` 无关确定性哈希填充］，每批单记录抽查，$B_{\max}=1, \bar{B}=1.0$）；
     3. `KB3_3Bit_CoAlarmWitness_SingleAudit`（`3 bits` 报告［`0`=放行，`1..4`=首要报警子系统见证］，针对性单记录抽查，$B_{\max}=1, \bar{B}=1.0$）；
     4. `P1_3Bit_LearnedEvidence_SingleAudit`（`3 bits` 报告［在 `fit` 集学习的 `4` 个零报警放行证据分区 + `4` 个拦截报警见证分区］，针对性单记录抽查，$B_{\max}=1, \bar{B}=1.0$）；
     5. `KB1_1Bit_PairedHalfAudit`（盲评杀手基线：`1 bit` 报告，`0` 额外报告比特，`50%` 批次对同一子系统双记录成对抽查，$B_{\max}=2, \bar{B}=1.0$）；
     6. `KB2_1Bit_RandomFullAudit`（提案杀手基线：`1 bit` 报告，`0` 额外报告比特，`1/8 = 12.5%` 批次全 8 记录完整复检，$B_{\max}=8, \bar{B}=1.0$）。

### 2.3 预注册门禁（`G1–G7`，严格要求击败平均预算相同的 `KB1` 与 `KB2` 方可申请留出集解封）
- **`G1`（数据零重叠与留出集零触碰）**：`fit/cal/val` 哈希与单元零交集，官方 `aps_failure_test_set.csv` 与 `SECOM` 留出晶圆 `0` 次打开、`0` 个浮点数解析；
- **`G2`（诚实决策一致性、非退化LP可解性与全方法逐批次重复性）**：6 种机制在诚实运行下的放行率与诚实业务代价逐车 `100%` 完全一致（最大偏差 `0.0`），全部 LP 求解 `status == 0`（零不可行/零数值失败），且全样本双遍 LP 求解 `max_abs_diff == 0`；
- **`G3`（逐主对比独立统计功效）**：`APS Scania #421`（`val=32` 队列）上 `B0 - P1` 与 `KB3 - P1` 非零队列数均 $\ge 16$，`SECOM #179`（`val=25` 晶圆批）非零批次数 $\ge 8$；
- **`G4`（单记录硬上限 $B_{\max}=1$ 下结构化放行证据收益）**：在 `APS Scania #421` 上，`P1_3Bit_LearnedEvidence` 相对 `B0_1Bit_SingleAudit` 与无关填充 `C1_3Bit_RandPad` 将不可检测条件高风险错误放行率降低均 $\ge 10.0\text{ pp}$（97.5% 单侧 LCB $> 0$，精确 $2^{32}$ 符号翻转 $p \le 0.025$）；
- **`G5`（跨队列风险漂移下击败仅核验拦截消息的 `KB3`）**：在 `APS Scania #421` 上，`P1_3Bit_LearnedEvidence` 相对 `KB3_3Bit_CoAlarmWitness` 将条件高风险错误放行率进一步降低 $\ge 5.0\text{ pp}$（单侧 LCB $> 0$，$p \le 0.025$）；
- **`G6`（盲评核心去留关口：在平均核验预算 $\bar{B}=1.0$ 相同条件下必须同时显著击败零额外比特的 `KB1_PairedHalfAudit` 与 `KB2_RandomFullAudit`）**：在 `APS Scania #421` 上，`P1_3Bit_LearnedEvidence` 的最坏不可检测高风险错误放行率必须严格低于 `KB1_1Bit_PairedHalfAudit` 与 `KB2_1Bit_RandomFullAudit` 至少 `3.0 pp`（单侧 LCB $> 0$，$p \le 0.025$；按盲评第 3.6 节：若 `KB1` 或 `KB2` 无需额外报告比特已追平或反超 `P1`，则 `G6` 判负，证明主要收益仅在禁止跨批核验重分配的硬约束 $B_{\max}=1$ 下成立，保持留出集封存并停止复杂学习系统扩展！）；
- **`G7`（跨领域真实产线良率漂移 `SECOM #179` 复现）**：在 `SECOM #179`（`val=25` 批）上，硬上限 $B_{\max}=1$ 下 `P1` 相对 `B0` 与 `KB3` 均显著降低不可检测错误放行率（精确 $2^{25}$ 单侧符号翻转 $p \le 0.025$）。

---

## 三、机器核验可执行常量块（`R22_EXECUTABLE_CONSTANTS_JSON`）

<!-- R22_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R22_01": {
    "experiment_id": "EXP-R22-01",
    "theory_sigma_s_sq_default": "1/2",
    "theory_sigma_s_sq_high_dyn": "4/1",
    "theory_k_grid_csv": "4,8,16,32,64",
    "quadrature_order_primary": 600,
    "quadrature_order_check": 1000,
    "k_train_coop": 2,
    "mlp_hidden_units": 8,
    "mlp_multistarts": 6,
    "mlp_maxiter": 220,
    "min_encoder_entropy_bits": "3/10",
    "min_central_mse_reduction_frac": "1/4",
    "gas487_val_units": 24,
    "app374_val_units": 32,
    "min_discordant_units_gas487": 12,
    "min_discordant_units_app374": 12,
    "min_rel_reversal_gas487": "1/20",
    "min_2bit_floor_recovery_frac": "7/20",
    "min_rel_reversal_app374": "3/100",
    "n_bootstrap": 4000,
    "alpha_each_tail": "1/40"
  },
  "EXP_R22_02": {
    "experiment_id": "EXP-R22-02",
    "theory_d_max": 4,
    "plateau_pi0": "2/5",
    "plateau_rho": "1/50",
    "real_d_subsystems": 4,
    "alarm_quantile_fit": "17/20",
    "scania_cost_false_release": 500,
    "scania_cost_false_alarm": 10,
    "secom_cost_false_release": 15,
    "secom_cost_false_alarm": 1,
    "scania_val_units": 32,
    "secom_val_units": 25,
    "min_discordant_units_scania": 16,
    "min_discordant_units_secom": 8,
    "min_cond_risk_drop_vs_b0": "1/10",
    "min_cond_risk_drop_vs_kb3": "1/20",
    "min_cond_risk_drop_vs_paired_kb1_kb2": "3/100",
    "n_bootstrap": 4000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R22_EXECUTABLE_CONSTANTS_JSON_END -->
