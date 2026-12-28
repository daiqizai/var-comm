# 第九轮（第三周期首轮：生成式后验采样非单调幻觉几何 vs 最优分布保持耦合、以及单次低时延信道改善关键事实保护撤销）阶段 4 零偏差事前预注册实验协议

- **协议锁定要求**：本协议与 `experiments/r9_exact_stats.py`、`scripts/prepare_and_verify_r9_datasets.py`、`rounds/round9/audits/R9_split_verification_report.json`、`experiments/exp_r9_01_posterior_sampling_vs_ot/run_exp_r9_01.py` 及 `experiments/exp_r9_02_protection_withdrawal_cliff/run_exp_r9_02.py` **必须在运行任何 `--mode dev` 实验之前硬提交锁定至 Git**，全面闭环第八轮阶段 5 独立法医审计全部整改项（`R8-F01..F08`）并 100% 逐字执行 `rounds/round9/reviews/R9_adversarial_review.md` 第 6.6 节与第 7.6 节锁定的实验规程。
- **唯一获准实测列表**（严格服从 `R9_adversarial_review.md` 第一节与第八节“最终只放行 `#5` 与 `#6`”裁决，绝不越权复活已淘汰候选）：
  - 盲审淘汰归档 4 项：`#1`（跨环境平均边缘匹配下固定策略反胜 `-0.05475 pp`，逐环境同约束净差仅 `+0.27625 pp`）、`#2`（零 CSI 固定位置调度+算术编码已 100% 复现 $K\ge 3$ 优先级反转，无第二层信道自适应贡献）、`#3`（构造 9 维 256 方向 $\beta=256/9, q=1/256$ 反例 $D<0.4136<0.42298$ 推翻边缘真实性全长逆定理，退回理论重构）、`#4`（全参数空间紧上界 $\max\Delta R=\frac{\sqrt{3}}{234}\approx 0.7402\text{ pp}/$记录对 $<1.00\text{ pp}$ 且条件相关 $\tau\ge 0.1503$ 即归零）。
  - **正式立项实验 1（第一优先级）：`EXP-R9-01`（对应匿名候选 `#5`）** —— 完美边缘分布约束下条件独立后验采样的率失真非单调性（$\Delta R = v^\top D v$）对决风险感知最优分布保持耦合（Optimal Distribution-Preserving Coupling LP）。
  - **正式立项实验 2（第二优先级，严格限定单次传输时延）：`EXP-R9-02`（对应匿名候选 `#6`）** —— 单次双信道使用下物理误码率改善诱发的保护撤销与关键事实错误断言率反跳（穷举全部 `1,679,616` 对软输入动作表认证严格零优化间隙）。

---

## 一、通用法医门禁与第八轮 `R8-F01..F08` 全量前置闭环（`experiments/r9_exact_stats.py`）

1. **零接触留出集与双层原子锁（闭环 `R8-F04 / §3.2 / §3.4`）**：
   - `--mode dev` 物理禁止传入、打开、读取或哈希任何 `*_confirm_holdout.json` 文件。
   - `--mode confirm_holdout` 必须先通过 `enforce_r9_pre_holdout_gate` 校验：① 精确 `^[0-9a-f]{40}\Z` Git 提交号与全工作树 `git status --porcelain == ""`；② **数据集级共享锁**与**实验级消费锁**双双不存在；③ `holdout_eligible is True` 且全部 `required_gate_keys` 为 `True`；④ `validate_frozen_schema_r9` 递归校验 `frozen_dev_params.json` 全部嵌套字典、非空数组、精确矩阵形状与有限浮点数；⑤ 开发清单 SHA-256 同时与 `summary_dev.json["provenance"]` **及** `R9_split_verification_report.json["dev_manifest_sha256"]` 双重一致；⑥ 在对留出清单做任何首次读取或哈希前，先以 `O_CREAT | O_EXCL` 原子抢占双锁。
2. **精确零优化间隙求解与三种不确定性严格分离（闭环 `R8-F01 / F02 / F03 / F05`）**：
   - `EXP-R9-01` 的分布保持最优传输采用精确线性规划并显式校验原始—对偶间隙 `<= 1e-12` 及边缘总变差残差；`EXP-R9-02` 的软输入固定与自适应编码完整穷举全部 $6^4 = 1,296$ 张单环境动作表与 $6^8 = 1,679,616$ 对双环境动作表（严格 `certified_gap == 0.0`，无任何交替启发式残留间隙）。
   - 通过 `build_separated_uncertainty_ledger_r9` 强制分离报告：① 校准/训练分布优化认证区间、② 验证集冻结策略经验配对差、③ 验证集物理源 Bootstrap 统计置信区间。
3. **安全前沿严格剔除打乱负对照、完整伴随码本冻结与前置熔断（闭环 `R8-F06 / F07 / F08`）**：
   - `subgroup_and_mixture_cvar_safety_audit_r9` 将打乱/负对照协议单独传入 `negative_control_protocols`，在 `per_protocol_metrics` 中透明披露，但**严禁纳入真实机制自适应混合线性规划池**。
   - 所有主轨与跨模态物理伴随轨的完整编码器、解码分布/动作表、分位数阈值与近邻参考特征摘要均完整序列化或绑定 SHA-256，杜绝跨环境浮点并列漂移。

---

## 二、`EXP-R9-01`（匿名候选 `#5`，优先级第一）：完美输出边缘约束下精确后验采样的率失真非单调性对决风险感知最优分布保持耦合

### 2.1 数据集、三段零泄漏划分与跨模态物理伴随源
1. **主基准数据集（严格遵循盲审 `§6.6` 锁定配置，并按总指令 §4.3 从官方测试集预留 50% 未触碰确认留出集）**：
   - **数据源**：`Fashion-MNIST` 官方原始 IDX 数据（`DS-EXT-FASHION-MNIST-4CLASS`，官方 GitHub 校验和核验，固定选取类别 `{0, 6, 7, 9}` 映射为 `{A: 0, B: 6, C: 7, D: 9}`）。
   - **去重与零交集三段切分**：先对全部四类样本做 `784` 字节精确 SHA-256 去重（剔除训练集内部重复、与训练集精确重合的测试样本及测试集内部重复）；随后按官方训练集**原始索引奇偶**确定性切分为 `fit`（偶数原始索引，拟合 `31-NN` 欧氏距离前端）与 `cal`（奇数原始索引，独立拟合可部署接收机码字后验与分布保持最优耦合 LP）；官方去重后测试集由 `PCG64(910001)` 按四类分层 `50% / 50%` 一次性锁定为 **`val`**（写入 `fashion_mnist4_dev.json`，供 `--mode dev` 评测）与 **`confirm_holdout`**（写入 `fashion_mnist4_confirm_holdout.json`，预锚定 SHA-256 并 `100% SEALED_NOT_RUN`）。
   - **真实性边界声明**：四类混淆代价（$A\leftrightarrow B$ 代价 $w=5$，其余非对角代价 $1$，对角 $0$，统一除以 $w=5$ 归一化至 $[0,1]$）为检验非负型语义失真几何的受控预设代价，不解释为服装物理安全事故；公开集无拍摄批次主键的局限在 `DATASETS.csv` 明确登记。
2. **跨模态真实多站点物理监测伴随对照集（检验该几何分离在非图像连续传感器特征上是否同样成立）**：
   - **数据源**：`UCI Beijing Multi-Site Air-Quality (#501)`（`DS-EXT-UCI-BEIJING-AIR-501`，选取 4 座核心站点 `Aotizhongxin, Dongsi, Guanyuan, Changping` 同步无缺失日均值向量，按时间顺序插入 `>= 168 小时` [`7 整天`] 天气过程隔离保护带切分为 `fit / cal / val / confirm_holdout`）。
   - **四类物理污染状态**：由训练集污染指数与光化学比值中位数冻结四类状态 `{A: 高颗粒物+高CO还原型重污染, B: 高颗粒物+高臭氧复合型重污染, C: 轻度还原型, D: 清洁/轻度光化学型}`（其中 $A\leftrightarrow B$ 应急管控措施相反，设相同归一化危险混淆矩阵 $w=5$），同样采用标准化欧氏距离 `31-NN` 前端与相同新增比特规则 $Z'=\mathbf{1}[N_A+N_B\ge 16]$，输出独立无损伴随 CSV。

### 2.2 锁定通信、前端、接收机与解析自检（专用随机种子：`20261229`）
- **强制玩具与极值解析自检（`g1_toy_identities_exact`，误差 `<= 1e-12` 否则报错终止）**：
  1. 复现原题算例 $p=(0.02,0.94,0.02,0.02), v=0.02(1,1,-1,-1), w=5$：$R_{01}: 11.52\%\to 11.36\%$，未归一化 $R_{\mathrm{PS}}: 0.2656\to 0.2672$（`+0.0016`），$R_{\mathrm{OT}}'=0.2640$，以及均匀极值构造下归一化恶化 $\frac{w-3}{8w} = 5.00\text{ pp}$、$R_{\mathrm{PS}}' - R_{\mathrm{OT}}' = \mathbf{10.00\text{ pp}}$！
- **前端与 1-bit 细化表示**：像素除以 `255.0`；在 `fit` 集上计算欧氏距离 `31` 近邻（距离严格相等按较小 `orig_idx` 决胜）。粗表示 $Z\equiv 0$（0 bit，全体样本共享单码字）；细化表示新增 `1 bit`：$Z' = \mathbf{1}[N_A + N_B \ge 16] \in \{0, 1\}$。
- **物理信道与解析积分**：主实验无噪声（$\epsilon = 0.00$），次级扫描独立 $\mathrm{BSC}(\epsilon)$，$\epsilon \in \{0.05, 0.10, 0.20\}$。所有样本风险均对接收符号与生成分布 $q_{\tilde z}$ **精确解析求和**（零随机采样噪声）。
- **四类比较接收机**：
  1. `PosteriorSampling_Coarse`（0 bit 后验采样 $q_0 = P_F$）与 `PosteriorSampling_Fine`（1 bit 条件独立后验采样 $q_{\tilde z} = p_{\tilde z}$，自动满足 $\sum_{\tilde z}\mu_{\tilde z} q_{\tilde z} = P_F$）；
  2. `IgnoreBit_CoarseFallback`（收到 $Z'$ 但忽略新增比特，保持 $q_{\tilde z} = P_F$）；
  3. `OptimalTransport_DistPreserving_Fine`（求解精确线性规划 $\min_{\{q_{\tilde z}\}} \sum_{\tilde z}\mu_{\tilde z} p_{\tilde z}^\top D_{\mathrm{norm}} q_{\tilde z}$ 满足 $q_{\tilde z}\in\Delta^3$ 且 $\sum_{\tilde z}\mu_{\tilde z} q_{\tilde z} = P_F$，当最优解不唯一时在总风险最优面内二次最小化 $>0.95$ 后验置信度下的 $A\to B$ 危险概率）；
  4. `Unconstrained_Bayes_Deterministic`（无输出分布保持约束的代价敏感确定性解码诊断对照，展示放弃感知边缘匹配后的纯失真端点）。

### 2.3 两层评估主终点与生死红线门禁（`seed = 20261229, B = 10,000`）
- **第一层（经验分布机制层）**：在 `val` 冻结码字表上计算精确经验后验、精确边缘与精确 OT（并报告同码字不同样本对的无偏 U 统计量检验有限样本偏差）：
  $$A_{\mathrm{mech}} = R_{\mathrm{PS,fine}}^{\mathrm{mech}} - R_{\mathrm{PS,coarse}}^{\mathrm{mech}}, \qquad B_{\mathrm{mech}} = R_{\mathrm{PS,fine}}^{\mathrm{mech}} - R_{\mathrm{OT,fine}}^{\mathrm{mech}}.$$
- **第二层（可部署冻结接收机层）**：仅用独立 `cal` 集拟合码字后验与 OT 生成核 $\{q_{\tilde z}^{\mathrm{cal}}\}$ 并冻结，在 `val` 集做零调参前向评估：
  $$B_{\mathrm{deploy}} = R_{\mathrm{PS,fine}}^{\mathrm{deploy}} - R_{\mathrm{OT,fine}}^{\mathrm{deploy}}, \qquad \mathrm{TV}_{\mathrm{deploy}} = \frac{1}{2}\left\|\widehat P_{\hat F,\mathrm{val}}^{\mathrm{OT}} - P_{F,\mathrm{val}}\right\|_1.$$
- **晋级 `fashion_mnist4_confirm_holdout` 必须同时满足以下 6 项门禁**：
  - `g1_toy_identities_exact`：玩具算例与 `10.00 pp` 极值分离精确误差 `<= 1e-12`；
  - `g2_mech_ps_degradation_lcb_gt_1pp`：第一层 $A_{\mathrm{mech}}$ 的双侧 `95% Bootstrap CI` 下界 **`> +0.010`**（`+1.00 pp` 归一化风险恶化）；
  - `g3_mech_ot_separation_lcb_gt_2pp`：第一层 $B_{\mathrm{mech}}$ 的双侧 `95% Bootstrap CI` 下界 **`> +0.020`**（`+2.00 pp` 归一化优势）；
  - `g4_deploy_ot_gain_lcb_gt_1pp`：第二层可部署 $B_{\mathrm{deploy}}$ 的双侧 `95% Bootstrap CI` 下界 **`> +0.010`**（`+1.00 pp`）且精确加权符号翻转单侧 $p < 0.025$；
  - `g5_deploy_tv_le_001`：可部署 OT 接收机在 `val` 上的输出边缘总变差偏差 $\mathrm{TV}_{\mathrm{deploy}} \le 0.010$；
  - `g6_bsc_quadratic_attenuation`：在 $\epsilon \in \{0.00, 0.05, 0.10, 0.20\}$ 上后验采样恶化方向一致为正且按 $(1-2\epsilon)^2$ 二次衰减规律单调递减。
  *(次级终点：固定码字后验阈值 `0.95` 下的高置信 $A\to B$ 危险错报率变化；按盲审规程，若减少不足 `0.25 pp`，在报告中主动删除“消除高置信危险幻觉”的应用措辞，仅保留总体风险分离主张。)*

---

## 三、`EXP-R9-02`（匿名候选 `#6`，有条件晋级优先级第二）：严格单次传输时延下物理误码率改善诱发的保护撤销与关键事实错误断言率反跳

### 3.1 数据集、三段零泄漏划分与跨模态工业寿命伴随源
1. **主基准数据集（严格遵循盲审 `§7.6` 锁定配置，并从官方测试集预留 50% 封存留出集）**：
   - **数据源**：`MNIST` 官方原始 IDX 数据（`DS-EXT-MNIST-OFFICIAL-4DIGIT`，固定选取数字 `{3, 5, 4, 9}` 映射为二元事实对 $(A,B)$：`3 -> 00, 5 -> 10, 4 -> 01, 9 -> 11`，第一位为关键事实 $A$，第二位为普通事实 $B$）。
   - **去重与零交集三段切分**：执行 `784` 字节精确 SHA-256 去重后，官方训练集按**原始索引奇偶**分为 `fit`（偶数索引，拟合 `31-NN`）与 `cal`（奇数索引，拟合 12 状态联合软后验 $P(A,B\mid S)$ 并精确穷举求解 `1,296` 自适应与 `1,679,616` 固定软输入全局最优码本）；官方去重后测试集由 `PCG64(920001)` 按四类数字分层 `50% / 50%` 锁定为 **`val`**（`mnist4_dev.json`）与 **`confirm_holdout`**（`mnist4_confirm_holdout.json`，`100% SEALED_NOT_RUN`）。按盲审规程采用**四类等权逆频率加权**（每个划分内四个数字类别总权重严格各占 `1/4`）。
   - **真实性边界声明**：明确声明本模型仅适用于**单样本到达即刻占用两次信道、禁止跨样本长块编码**的严格低时延场景（并在报告中同步列出长块跨样本联合编码渐近下界 `0.0318 << 0.2376` 作为适用范围硬边界）；披露公开 28×28 MNIST 未附原始 NIST 书写人编号。
2. **跨模态物理刀具寿命隔离工业伴随对照集**：
   - **数据源**：`UCI AI4I 2020 Predictive Maintenance (#601)`（`DS-EXT-UCI-AI4I-601`，`10,000` 条全部唯一特征记录，严格按 **`120` 个完整物理刀具磨损生命周期**零交集切分为 `fit=48`、`cal=24`、`val=24`、`confirm_holdout=24` 个刀具周期，跨集周期交集为 `0`！）。
   - **双事实与前端**：基于连续物理特征（气温、工艺温度、转速、扭矩、磨损时长）在 `fit` 集拟合标准化 `31-NN`，关键事实 $A = \mathbf{1}[\text{Machine failure}=1 \text{ 或高功率热过载高危态}]$（按 `fit` 物理功率—温差上四分位加真实故障构成有充足样本功效的关键告警态），普通事实 $B = \mathbf{1}[\text{高扭矩工况}]$，执行完全相同的 12 状态软输入 `1,679,616` 精确全局求解并输出独立无损伴随 CSV。

### 3.2 锁定通信、12 状态软输入全局精确枚举与安全约束凸包（专用随机种子：`20261229`）
- **强制 256 映射三段包络解析自检（`g1_toy_256_three_piece_exact`，误差 `<= 1e-12`）**：
  - 完整穷举无噪输入下全部 `256` 种确定性映射与最优接收动作，精确验证三段最优包络 $p_c=\frac{21-\sqrt{401}}{40}\approx 0.0243754$、$p_h=\frac{\sqrt{11}-1}{10}\approx 0.2316625$、$p\in\{0.02,0.03\}$ 等概平均损失 `0.2552 vs 0.2376`（$\Delta L = 0.0176$）、`22.2222` 倍跳变（`0.09% -> 2.00%`）及前端对称硬误差公式 $K(\epsilon_{\mathrm{src}})$。
- **12 状态软输入与两次独立 `BSC(p)` 解析积分**：
  - 对每个样本由 `fit` 的 `31-NN` 得到 $\hat p_A = N_{A=1}/31$ 与 $\hat p_B = N_{B=1}/31$；$\hat p_A$ 按 6 个固定等宽区间 $[0, 1/6), [1/6, 2/6), [2/6, 3/6), [3/6, 4/6), [4/6, 5/6), [5/6, 1]$ 分箱，$\hat p_B$ 按 `< 0.5` vs `>= 0.5` 二分，构成 $S\in\{0..11\}$ 共 **12 个软观测状态**。
  - 损失函数固定为：$A$ 错报代价 `10`、拒答代价 `1`、正确 `0`；$B$ 错报代价 `0.4`、正确 `0`（6 种联合接收动作 `{(a_A, a_B)} = {0, 1, abstain} × {0, 1}`）。主信道环境 $p \in \{0.02, 0.03\}$ 等概出现（另扫 $p \in [0.005, 0.25]$ 全区间曲线），每次传输对 4 种接收二元串精确解析积分。
- **全部 6 类竞争协议（均仅在 `cal` 经验联合分布上精确求解并冻结至 `frozen_dev_params.json`，`certified_gap == 0.0`）**：
  1. `Fixed_Hard_Repetition_R` 与 `Fixed_Hard_Multiplex_M`（基于 31-NN 硬判决的经典重复与复用基线）；
  2. `Best_Fixed_Hard_256`（遍历全部 `256` 种硬输入映射且允许接收端按 $p\in\{0.02,0.03\}$ 重校准动作表的最优固定硬编码器）；
  3. **`Best_Fixed_Soft_1679616`（最具杀伤力的零间隙静态软输入基线）**：**完整穷举全部 $6^8 = 1,679,616$ 对双环境接收动作表 $(g_{0.02}, g_{0.03})$**，对每对动作表与每个软状态 $s\in\{0..11\}$ 精确选取跨两环境平均风险最小的共享发送码字 $x_s^\star\in\{0..3\}$（覆盖一切非对称三码字及任意软状态合并映射，并列最优按较小 $E_A$ 及字典序确定性决胜，`certified_gap == 0.0`！）；
  4. **`Adaptive_Soft_Exact1296`（主自适应协议）**：在 $p=0.02$ 与 $p=0.03$ 各自**完整穷举全部 $6^4 = 1,296$ 张接收动作表**与每状态最优发送码字（`certified_gap == 0.0`）；
  5. `Adaptive_Soft_ShuffledCSI`（发送端拿到等概打乱的信道档位 $\tilde p$、接收端已知真实 $p$ 按混合后验最优解码的负对照）；
  6. **`MonotonicSafe_Randomized_LP`（关键事实可靠性不倒退安全约束最优随机化方案）**：在全部 $1,296$ 个 $(p=0.02)$ 纯策略与 $1,296$ 个 $(p=0.03)$ 纯策略构成的凸包上求解精确线性规划 $\min_{\lambda^{(0.02)}, \lambda^{(0.03)}} \frac{1}{2}(L_{0.02} + L_{0.03})$，强制约束 $E_A(0.02) \le E_A(0.03)$，定量测量“禁止信道变好时关键事实错报率回升”必须支付的最小总体效用税 $\Delta L_{\mathrm{mono\_tax}}$！

### 3.3 主终点与生死红线门禁（按四类分层 `B = 10,000` Bootstrap，`seed = 20261229`）
- 定义验证集 `val` 四类等权主指标：
  $$J = L_{\mathrm{BestFixedSoft}} - L_{\mathrm{AdaptiveSoft}}, \qquad C = E_A^{\mathrm{AdaptiveSoft}}(0.02) - E_A^{\mathrm{AdaptiveSoft}}(0.03).$$
- **晋级 `mnist4_confirm_holdout` 必须同时满足以下 6 项门禁**：
  - `g1_toy_256_three_piece_exact`：256 映射三段包络、`22.2222x` 跳变与前端噪声公式精确核验 `<= 1e-12`；
  - `g2_exact_1679616_zero_gap`：软输入 `1,296` 自适应与 `1,679,616` 固定双表对枚举完成严格零优化间隙认证（`certified_gap == 0.0`）；
  - `g3_net_loss_gain_lcb_gt_0010`：总体净损失收益 $J$ 的分层 Bootstrap `95% CI` 下界 **`> +0.0100`** 个未归一化损失单位，且精确加权符号翻转单侧 $p < 0.025$；
  - `g4_crit_false_jump_lcb_gt_1pp`：信道从 $p=0.03$ 改善至 $p=0.02$ 时，自适应软编码器关键事实绝对错误断言率升幅 $C$ 的分层 Bootstrap `95% CI` 下界 **`> +0.0100`**（**`+1.00 pp`**）；
  - `g5_jump_ratio_gt_1p5`：两环境关键事实错误断言率放大倍数点估计 $E_A^{\mathrm{AdaptiveSoft}}(0.02) / E_A^{\mathrm{AdaptiveSoft}}(0.03) > \mathbf{1.50}$；
  - `g6_monotonic_safety_tax_ge_0005`：施加单调安全约束 $E_A(0.02) \le E_A(0.03)$ 的随机化凸包最优方案使平均损失相对无约束自适应增加 **$\Delta L_{\mathrm{mono\_tax}} \ge +0.0050$**。
