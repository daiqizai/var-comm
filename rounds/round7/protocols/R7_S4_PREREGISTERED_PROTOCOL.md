# 第七轮（第二周期第三轮：推翻常见直觉与严格反例专场）阶段 4 零偏差事前预注册实验协议

- **协议锁定状态**：本协议与 `rounds/round7/audits/R7_split_verification_report.json`、`scripts/smiles_graph_features.py`、`scripts/prepare_and_verify_r7_datasets.py`、`experiments/r7_exact_stats.py`、`experiments/exp_r7_01_reliable_bit_semantic_reversal/run_exp_r7_01.py` 及 `experiments/exp_r7_02_molecular_partial_address_tax/run_exp_r7_02.py` **在运行任何 `--mode dev` 命令之前硬提交锁定至 Git**，严格闭环第五/六轮法医审查全部要求（含 `F6-01` 至 `F6-08`）。
- **唯一获准实测列表**：遵照 `rounds/round7/reviews/R7_adversarial_review.md` 第四节裁决，淘汰 `#1/#2/#3/#4`，仅执行 **`EXP-R7-01`（对应 `#5`）** 与 **`EXP-R7-02`（对应 `#6`）** 两项实验。

---

## 一、通用统计推断、平局决胜与前置零接触留出集门禁（`experiments/r7_exact_stats.py`）

1. **前置零接触留出集门禁（闭环 `F6-01 / F6-02 / F6-03 / F6-04`）**：
   - `--mode dev` 严禁传入、读取、统计或哈希任何 `*_confirm_holdout.json` 文件。
   - `--mode confirm_holdout` 必须**按严格先后顺序**通过以下 6 道前置校验后，才允许触碰 `holdout_manifest_path`：
     1. `--expected-git-commit` 必须为**精确 40 位小写十六进制 Git SHA-1** 且与当前 `git rev-parse HEAD` 完全相等（禁止短前缀匹配）；
     2. 一次性消费锁文件 `one_shot_holdout_consumed.lock` 不存在；
     3. `summary_dev.json` 中 `holdout_eligible is True` **且** `required_gate_keys` 列表中的每一项开发门禁（含第一阶段与第二阶段全部红线）均严格为 `True`；
     4. 全部受监控文件（划分证书、盲审报告、本预注册协议、数据准备脚本、公共统计模块、当前实验脚本、`summary_dev.json`、`per_source_metrics_dev.csv`、`frozen_dev_params.json`）均已提交存在于 `HEAD` 提交树中（`git cat-file -e HEAD:<path>`）且工作树 `git status --porcelain` 为空；
     5. `frozen_dev_params.json` 实际 SHA-256 与 CLI 参数及 `summary_dev.json` 记录三方完全一致，且完整包含纯 JSON 序列化的冻结查表/分类器权重（确认模式 **100% 纯前向冻结推理，禁止重读或重拟合开发训练集**）；
     6. `--expected-holdout-manifest-sha256` 与 `R7_split_verification_report.json` 中 `pre_anchored_confirm_holdout_sha256` 严格相等；随后校验留出清单实际 SHA-256 并以 `O_CREAT | O_EXCL` 原子写入消费锁。
2. **平局决胜与精确统计推断（闭环 `F6-06 / F6-07`）**：
   - 离散搜索统一采用 `canonical_argmin_with_tol(..., tol=1e-12)`，当风险差绝对值 `<= 1e-12` 时严格按编码元组的字典序最小者决胜；贝叶斯接收决策平局统一向最小类别编号（如 $\hat a\in\{0,1,2\}$ 取最小下标、$\hat b\in\{0,1\}$ 在差距 `<= 1e-15` 时取 `0`）确定性决胜。
   - 逐物理独立源配对差值采用 `NumPy PCG64` `B = 10,000` 次重采样（线性分位数插值）与 **100 位 `Decimal` 任意精度整数多项式动态规划加权符号翻转检验**（在 $W_{\mathrm{total}}\le 50,000, n_{\mathrm{eff}}\le 2,000$ 时同步执行无进位打包基数乘法交叉校验）。
   - `per_source_metrics_dev.csv` 严格遵守 **`1 行 = 1 个天然物理独立源/分子骨架簇`**，并完整保存所有竞争基线与归因对照列，确保主表全部指标可仅凭该 CSV 逐列复原。

---

## 二、`EXP-R7-01`（匿名候选 `#5`）：不变可靠子信道承载语义随弱子信道退化两次质变及观测误差悬崖

### 2.1 数据集、代理替代声明与天然独立源单位
- **主自然分布数据集**：`UCI Adult / Census Microdata (#2)`（`DS-EXT-UCI-ADULT-CENSUS-2`，因容器代理 `container-outbound-proxy` 过滤 `census.gov` 直连，按总指令第 4.6 节采用官方美国人口普查局 CPS/PUMS 公开提取集；按全部 14 个人口学字段精确去重合并官方抽样权重 `fnlwgt` 后共 `42,468` 条唯一档案，`PCG64(710001)` 锁定 `train = 25,481`、`val = 8,493`、`confirm_holdout = 8,494` [预锚定 SHA-256 `3d52444e37c6e33d4bf3126ee903a6b0c8d368216e7c65b6e715e196f5d68edd`]，跨组哈希交集为 `0`）。
  - 预冻结双属性定义（在任何通信计算前固定）：$A\in\{0,1,2\}$ 为三档受教育层级（`education_num <= 9`、`10..12`、`>= 13`）；$B\in\{0,1\}$ 为资本利得/损失纳税事件（`capital_gain > 0 or capital_loss > 0`）。
- **跨模态物理传感对照集**：`UCI Dry Bean (#602)`（`DS-EXT-UCI-DRYBEAN-602`，剔除 `68` 条 16 维重复记录后共 `13,543` 粒唯一豆子，`PCG64(710002)` 锁定 `train = 8,126`、`val = 2,708`、`confirm_holdout = 2,709` [预锚定 SHA-256 `fab7c1118af166676d39cae3755573b4427673e45c6fb34533fbb2d590f37b2b`]；$A\in\{0,1,2\}$ 为仅在 `train` 固定的面积三分位档，$B\in\{0,1\}$ 为仅在 `train` 固定的紧实度 `Solidity <= P12.5` 凹陷缺陷事件）。

### 2.2 固定通信协议与精确搜索空间计数（闭环 `F6-05`）
- **信道与损失**：三路并行独立异质二元对称信道 $\operatorname{BSC}(q_1, q_2, q_3)$，其中第 1 位（最高有效位 `(c >> 2) & 1`）固定为 **$q_1 = 0.025$**，第 2、3 位误码率同为 **$p \in \{0.10, 0.25, 0.40\}$**，三状态先验等权 $\lambda_p = 1/3$。每次严格 `3 bit` 前向传输，零反馈、零地址头。损失固定为 $L((A,B),(\hat A,\hat B)) = \mathbf{1}[\hat A\ne A] + 2\,\mathbf{1}[\hat B\ne B] \in [0, 3]$（禁止随自然稀有率重调权重）。
- **完整确定性码本空间**：6 个源/证据状态按 $(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)$ 排序，映射到 `{0..7}` 共 **$8^6 = 262,144$** 个码本（全部显式向量化穷举，不遗漏任何并列最优解）。
- **单比特可靠位候选函数空间**：$h:\{0..5\}\to\{0,1\}$ 共 **$2^6 = 64$** 个布尔函数；`PrioritySet` 定义为在 `train` 上单独经 $\operatorname{BSC}(q_1=0.025)$ 传输达到最低贝叶斯风险（容差 `1e-12` 内）的**全部并列最优单比特函数**，每个 $h$ 允许其余两位在 **$4^6 = 4,096$** 种扩展中按状态自由优化。
- **必跑全部 11 项策略与机制对照**：
  1. `GlobalAdaptive_262144`（各状态独立全局最优码本 $f_p^\star$）；
  2. `GlobalFixed_262144`（跨三状态单一全局最优固定联合码本 $f_{\mathrm{fix}}^\star$，接收端已知真实 $p$ 执行各状态精确贝叶斯解码）；
  3. `FreezeBit1_Adapt23`（第 1 位跨三状态强制共享同一布尔函数 $h_{\mathrm{freeze1}}^\star\in\{0,1\}^6$，第 2、3 位随 $p$ 完全自适应）；
  4. `PriorityFirst_AllTiedTop1`（第 1 位限定于 `PrioritySet`，第 2、3 位随 $p$ 自由联合优化）；
  5. `ForceBFirst_Joint23`（第 1 位限定为 $h(a,b)=b$ 或 $1-b$，第 2、3 位随 $p$ 自由联合优化）；
  6. `ForceAFirst_Joint23`（第 1 位限定为 6 个非退化纯 $A$ 布尔函数之一，第 2、3 位随 $p$ 自由联合优化）；
  7. `ShuffledSenderState_BayesRx`（发送端独立均匀随机取 $\tilde p\in\{0.10,0.25,0.40\}$ 发送 $f_{\tilde p}^\star$，接收端已知真实 $p$ 与均匀混合转移核执行精确解析贝叶斯解码）；
  8. 自然联合分布主分析（`UCI Adult #2` 官方 `fnlwgt` 加权主分析 + 等权物理档案对照 + `UCI Dry Bean #602` 跨模态对照）；
  9. `MarginalPreserving_DecorrelatedAB`（保持 `train` 单变量边缘 $\hat P(A)\otimes\hat P(B)$ 消除自然相关性）；
  10. `ControlledIdeal_UnifA_BernB125`（理论模型 $A\sim\operatorname{Unif}\{0,1,2\}\perp B\sim\operatorname{Bern}(1/8)$ 精确复算自检：必精确重现 $V_{\mathrm{adapt}}=119/6000$ 与 $V_{\mathrm{freeze1}}=2509/144000$）；
  11. `ObservationErrorSweep`（$\epsilon\in\{0.00, 0.01, 0.02, 0.05, 0.10\}$ 发送端 $B$ 观测翻转扫描）及**第二阶段不确定证据轨**。

### 2.3 两阶段强制熔断门禁与连续编码器全局认证（专用随机种子：`711001, 711002, 711003`）
- **第一阶段（`Track 1` 精确属性轨，在 `UCI Adult #2` 验证集 `val = 8,493` 上按 `fnlwgt` 加权主指标判定）**：
  - `s1_g1_natural_v_adapt_ge_0010`：$V_{\mathrm{adapt}}^{\mathrm{natural}} = R(\text{GlobalFixed}) - R(\text{GlobalAdaptive}) \ge 0.010$；
  - `s1_g2_natural_v_freeze1_ge_0008`：$V_{\mathrm{freeze1}}^{\mathrm{natural}} = R(\text{FreezeBit1}) - R(\text{GlobalAdaptive}) \ge 0.008$；
  - `s1_g3_holm_ci_and_p_pass`：对上述两项主差值施加 `m = 2` Holm–Bonferroni 校正，`PCG64(711003)` `B = 10,000` 加权比率 Bootstrap 的 `97.5%` 双侧置信下界（对应单侧 `98.75%` LCB）均严格 `> 0.0`，且加权符号翻转检验（$\delta=0, \text{scale}=1000, \text{cap}=100$）经 Holm 校正后的单侧 $p_{\mathrm{Holm}} < 0.025$；
  - `s1_g4_all_optima_bit1_change`：`train` 上三状态全部并列全局最优码本的第 1 位规范布尔函数集合（模比特取反等价）三者交集为空集 $\mathcal H_{0.10}^\star \cap \mathcal H_{0.25}^\star \cap \mathcal H_{0.40}^\star = \varnothing$。
  - **强制即时熔断（闭环 `F6-07`）**：若 `s1_g1..s1_g4` 任一为 `False`，立即停止进入第二阶段（`stage2_executed = False, holdout_eligible = False`），不得为挽救结果进入复杂模型开发。
- **第二阶段（`Track 2` 目标屏蔽不确定证据轨，仅在第一阶段 4 项全过时运行）**：
  - 严格屏蔽 `education, education_num, capital_gain, capital_loss, income` 五列，仅由其余 9 项基础人口与就业观测特征在 `train` 内部（`PCG64(711001)` 80:20 切分 `train_fit` 与 `train_cal`）拟合 L2 正则化多项逻辑回归（`C=1.0, max_iter=1000`）加 `train_cal` 温度校准，输出 6 状态连续后验 $\hat\pi(x)\in\Delta^5$（全部词表、均值标准差、权重矩阵与温度以纯 JSON 存入 `frozen_dev_params.json`）。
  - 同时评估：① 基于 `train_cal` 6 分箱离散证据的 `262,144` 码表；② **在 GPU 上完整穷举全部 $6^8 = 1,679,616$ 张接收端解码表 $d:\{0..7\}\to\{0..5\}$**，认证全体连续后验编码器 $f:\Delta^5\to\{0..7\}$ 的零间隙全局最优解！
  - 第二阶段晋级门禁：`s2_g1_uncertain_v_adapt_ge_0005`（$V_{\mathrm{adapt}}^{\mathrm{uncertain}} \ge 0.005$ 且 `LCB97.5% > 0`、`p_exact < 0.025`）及 `s2_g2_uncertain_v_freeze1_gt_0`（$V_{\mathrm{freeze1}}^{\mathrm{uncertain}} > 0$ 且 `LCB97.5% > 0`）。仅当第一阶段与第二阶段**共 6 项门禁 100% 全部为 `True`** 时，`holdout_eligible = True`。

---

## 三、`EXP-R7-02`（匿名候选 `#6`）：`Bemis–Murcko` 分子骨架隔离下 `66.7%` 部分查询地址税对决可认证 `2/8` 渐进相关性码本

### 3.1 数据集、骨架聚类统计单位与两套预冻结 12 键选型规则
- **主机制数据集**：`MoleculeNet ESOL`（`DS-EXT-MOLECULENET-ESOL`，WL 规范分子图去重后 `1,115` 个唯一分子、`249` 个 `Bemis–Murcko` 骨架：`train = 669 分子 / 78 骨架`，`val = 223 分子 / 85 骨架`，`confirm_holdout = 223 分子 / 86 骨架` [预锚定 SHA-256 `a41fe1a299a6072d19acd54e0fd6f7530044175df10208d5bb2f70bbcd748294`]）。
- **高统计功效独立伴随集（遵照盲审第 4.1 节预注册）**：`ZINC250k` 25k 唯一分子图子集（`DS-EXT-ZINC250K-MURCKO25K`，与 `ESOL` 零重合，覆盖 `17,170` 个独立骨架：`train = 15,000 分子 / 7,170 骨架`，`val = 5,000 分子 / 5,000 骨架`，`confirm_holdout = 5,000 分子 / 5,000 骨架` [预锚定 SHA-256 `c8479dbc3a4b0d39193d176b8105d8309a43e85d60614958355a12f69d543b32`]）。
- **天然独立统计单位**：**唯一 `Bemis–Murcko` 分子骨架**（`per_source_metrics_dev.csv` 每行对应 1 个验证集分子骨架簇，对该骨架下全部验证分子的精确解析期望错误率取簇内平均；摘要同时报告骨架等权均值与分子等权均值）。
- **零通信窥探的 `train` 12 键预选规则（从 `scripts/smiles_graph_features.py` 的 32 个拓扑结构事实中仅在 `train` 选取并冻结）**：
  1. `NaturalTop12`（主分析）：按 `train` 单变量二元香农熵 $H(X_j)$ 降序排列（平局按编号 `0..31` 升序）取前 12 个结构键，100% 保留自然分子相关性；
  2. `LowRedundancy12`（结构对照）：`train` 贪心最大最小条件信息选键 $k_1=\arg\max_j H(X_j)$，$k_t=\arg\max_{j\notin S_{t-1}}[H(X_j)-\max_{i\in S_{t-1}}I(X_j;X_i)]$。

### 3.2 固定通信协议、精确组合空间计数与上下界认证算法（专用随机种子：`721001, 721002, 721003`）
- **固定协议**：查询 $J\sim\operatorname{Unif}\{0..11\}$，总预算严格 `3 bit`，反向擦除率 $e = 0.10$（擦除事件不额外通知接收端），正向早截止概率 $q_{\mathrm{cut}} = 0.50$（`1/2` 概率仅第 1 个正向比特到达，`1/2` 概率全部 $3-f$ 个正向比特到达）。对每个分子 $x\in\{0,1\}^{12}$，所有查询、早截止与反向擦除事件均**精确解析求期望**（零蒙特卡洛噪声）。
- **精确搜索空间与上下界认证（闭环 `F6-05`）**：
  1. **`0+3` 最优渐进 `2/8` 中心联合编码（$R_0^\star$）**：在 `train` 唯一 12 维经验分布 $\hat\mu$ 上，通过 `256` 起点渐进 Lloyd 加全体 `4,096` 候选中心逐位单中心替换局部搜索求可行上界 `UB_R0`；同时在 GPU 上精确遍历全部 $\binom{4096}{2} = \mathbf{8,386,560}$ 个粗中心对求精确 2-中位下界，结合 `8`-中位拉格朗日次梯度对偶下界及对存活粗中心对的耦合 `4+4` 对偶下界给出**无条件全局可认证下界 `LB_R0`**（记录 `certified_gap_R0 = UB_R0 - LB_R0`）。
  2. **`1+2` 最优二分查询分组及组内渐进编码（$R_1^\star$）**：固定元素 `0` 在第 0 组，**完整穷举全部 $2^{11} = \mathbf{2,048}$ 种无标号至多二分组划分** $(G_0, G_1)$（即 $S(12,1)+S(12,2)=1+2,047=2,048$）；对每组求解渐进 `(2 粗, 4 细)` 重构中心及反向擦除 `2-bit` 四状态最优共同回退编码（当组大小 $k_g\le 7$ 时精确或紧认证）。
  3. **`2+1` 固定等组 `(3,3,3,3)` 三元多数（`R2_fixed_3333_maj`）**：按选定 12 键顺序四等分，到达发组多数，擦除发全 12 键多数（`6:6` 平局输出 `0`）。
  4. **`2+1` 全局最优至多四分组及组内条件摘要（$R_2^\star$）**：在**全部 $S(12,1)+S(12,2)+S(12,3)+S(12,4) = 1 + 2,047 + 86,526 + 611,501 = \mathbf{700,075}$ 种无标号至多四分组划分**上，利用精确无损的 $(1-e)$ 解耦组内 2-中位下界进行分支定界剪枝，对全部未被剪枝的候选划分精确优化耦合擦除回退目标，获得 `train` 上 **零间隙（`0.0000 pp`）全局最优 `2+1` 协议**！
  5. **`2+1` 最优仿射线性回答（`R2_opt_linear_xor`）**、**`R2_shuffled_address`（均匀打乱四组地址对应关系）**、**`NoEarlyCutoff_q0`（$q_{\mathrm{cut}}=0$）**、**`ReverseErasureSweep`（$e\in\{0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0\}$）**、**`MarginalPreservingDecorrelated`**，以及三项理论基准自检（`IndependentFair12` 复核 `26.3721%` vs `>=32.8369%` / `>=28.7760%`，`EqualEntropy3Bit_SourceAlpha` 复核 `2.5000%` vs `12.5000%`，`EqualEntropy3Bit_SourceBeta` 复核 `5.5208%` vs `4.1667%`）。

### 3.3 预注册生死红线与晋级判据
- 主指标（在 `NaturalTop12` 自然高频结构键集合上，按独立分子骨架簇统计）：
  $$\Delta_{\mathrm{addr}}^{\mathrm{natural}} = \min(R_0^\star, R_1^\star) - R_2^\star.$$
- **晋级留出集必须同时满足以下全部门禁（在主集 `ESOL` 与高功效集 `ZINC25k` 上分别核定对应留出集资格）**：
  - `g1_natural_delta_addr_ge_0020`：`NaturalTop12` 验证集骨架簇均值的 $\Delta_{\mathrm{addr}}^{\mathrm{natural}} \ge 0.020$（`+2.0 pp`）；
  - `g2_scaffold_ci95_low_gt_0`：骨架簇 `PCG64` `B = 10,000` Bootstrap 的 `95%` CI 下界 `> 0.0` 且加权符号翻转（$\delta=0, \text{scale}=1000, \text{cap}=100$）单侧 $p_{\mathrm{exact}} < 0.025$；
  - `g3_shuffled_address_drop_ge_0005`：打乱查询地址后错误率恶化 $R_2^{\mathrm{shuffled}} - R_2^\star \ge 0.005$（`+0.5 pp`）；
  - `g4_certified_bound_valid`：`train` 上 `certified_gap_R0 <= 0.002`（`0.2 pp`）**或**可认证下界直接满足 $\min(\mathrm{LB}_{R_0}, \mathrm{LB}_{R_1}) - \mathrm{UB}_{R_2} \ge 0.020$。
- 若自然高频组无反馈渐进码本 $R_0^\star$ 已追平或反超 $R_2^\star$（$\Delta_{\mathrm{addr}}^{\mathrm{natural}} < 0.020$），立即判定“`66.7%` 部分地址税在真实相关分子图上不具普遍优势”，禁止解封对应 `confirm_holdout`，并检验 `train` 摘要失真指标对 `NaturalTop12 / LowRedundancy12 / SourceAlpha / SourceBeta / IndependentFair12` 胜负方向的定量解释边界。
