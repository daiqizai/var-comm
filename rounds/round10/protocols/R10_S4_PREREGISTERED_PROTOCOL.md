# 第十轮（第三周期第二轮：跨学科机制迁移——物理信道噪声保测生成创新核对决数字索引瓶颈、以及错误共现感知的集合值 FWER 选择性字段发布）阶段 4 零偏差事前预注册实验协议

- **协议锁定要求**：本协议与 `experiments/r10_exact_stats.py`、`scripts/prepare_and_verify_r10_datasets.py`、`rounds/round10/audits/R10_split_verification_report.json`、`experiments/exp_r10_01_channel_noise_generative_kernel/run_exp_r10_01.py`、`experiments/exp_r10_02_fwer_selective_field_display/run_exp_r10_02.py` 及 `scripts/plot_r10_diagnostic.py` **必须在首次运行任何 `--mode dev` 实验之前硬提交锁定至 Git**，全面前置闭环第九轮阶段 5 独立法医审计全部整改项（`R9-F01..F08`），并严格执行 `rounds/round10/reviews/R10_adversarial_review.md` 第 4.8 节与第 5.6 节锁定的零自由度实验规程。
- **唯一获准实测列表**（严格服从 `R10_adversarial_review.md` 第八节最终裁决，绝不越权复活已淘汰候选）：
  - 盲审数学淘汰归档 4 项：`#1`（精确模型与确定性二元判别下精确 Doob $h$-变换 $H_\gamma=\mathbb{E}[L^\gamma\mid h]\equiv H_1$ 对一切 $\gamma>0$ 恒等塌缩至 $\gamma=1$，失配或贪心增益可被关闭引导或宽度 2 搜索解释）、`#2`（因果 21-bit 静态上界收紧至 `8.20` 使硬输入净胜仅 `+4.00 pp`，且软前端 $\epsilon=0.30, W=5$ 下 $(a,b,d)=(1.3,0,0)$ 在全区间退化为重复状态 1 致自适应净收益归零）、`#5`（完整 16 格总体枚举下精确异源重入模型 $17.1150\%$ 对决同源 CSI 模型 $17.2333\%$，特有非单调重入机制仅贡献 `0.1183 pp < 1.00 pp`）、`#6`（完整 256 映射穷举证伪双射相图 [$p=0.10,r=0$ 处三码字 $0.43274<0.45$]，连续高斯等概率量化 $3+2+2+2$ 静态方案在 $p=0.025<p_{\min}\approx 0.0338$ 处反超自适应 `-0.0049`）。
  - **正式立项实验 1（第一优先级）：`EXP-R10-01`（对应匿名候选 `#3`）** —— 严格完整序列条件分布保持约束下，物理信道噪声作为保测生成创新核（$D_{\mathrm{direct}}=p^\star < 2p^\star(1-p^\star)\le D_{\mathrm{index}}$）能否穿过真实三维连续能量白化与经验叶节点逆变换。
  - **正式立项实验 2（有条件第二优先级）：`EXP-R10-02`（对应匿名候选 `#4`）** —— 结构化商业单据与人类口语三比特指令上的错误共现感知集合值 FWER 选择性二字段发布（检验联合错误逻辑回归 `F7` 与联合风险表 `F6` 在 `12%` FWER 独立认证下能否击败同输入的样本级校准边际排序 `F3` 与条件独立模型 `F4`）。

---

## 一、通用法医门禁与第九轮 `R9-F01..F08` 全量前置闭环（`experiments/r10_exact_stats.py`）

1. **递归全量冻结参数校验（闭环 `R9-F01`）**：`validate_frozen_schema_r10` 在 NumPy 转型前递归拦截 `None`、字符串 `"NaN"`、布尔值及非纯数值嵌套结构，强制核验所有字典 `exact_keys`、离散索引 `int_range`、概率单纯形 `row_simplex`（非负且行和严格为 `1`）及支持集权重和。
2. **协议—清单描述符硬绑定（闭环 `R9-F02 / R9-F03`）**：由于本地 `datasets/external/ptb_xl_103/` 仅含元数据 CSV（`0` 个 `.dat` 原始波形文件），且本地容器未装 `tesseract` 二进制、`cord_v2` 仅 100 张开发小票、`speech_commands_v002` 不含 `zero..seven` 子目录，所有替代官方公开数据集（`DS-EXT-UCI-HOUSEHOLD-POWER-235`、`DS-EXT-UCI-ONLINE-RETAIL-352`、`DS-EXT-UCI-ISOLET-54`）均已在撰写本协议**之前**下载核验完毕，并通过 `verify_manifest_descriptor_r10` 将数据集 ID、独立单位、特征公式、滑窗/隔离带长度与样本数逐字段强绑定校验，彻底消除协议文字与代码实现之间的任何漂移。
3. **有理数精确零间隙证明、无截断符号检验、种子账本与强制 Holm 收据（闭环 `R9-F04..F08`）**：
   - 精确有理数/整数决胜函数 `exact_rational_argmin_r10` 消除浮点求和顺序并列漂移；
   - `verify_seed_ledger_r10` 强制每个统计终点绑定唯一预注册随机种子；
   - `enforce_r10_pre_holdout_gate` 强制校验全工作树 `git status --porcelain == ""`、全部 `dev` 产物已入库 `HEAD`、记录强制 `holm_family_receipt`，并在首次读取任何 `*_confirm_holdout.json` 前以 `O_CREAT | O_EXCL` 抢占数据集级共享锁与实验级消费锁。

---

## 二、`EXP-R10-01`（匿名候选 `#3`，优先级第一）：物理信道噪声保测生成创新核对决数字索引率失真—感知瓶颈

### 2.1 数据集、独立单位与零交集三段切分（`verify_manifest_descriptor_r10` 硬绑定）
1. **主基准数据集（`sc_u3`：`DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002-U3`）**：
   - **数据源与独立单位**：官方 `Google Speech Commands Full v0.02`（`left, right, six, seven` 四个词目录，16 kHz 单声道 16-bit PCM WAV），严格以**唯一人类说话人 `speaker_id`** 为独立物理单位；每位说话人按相对路径字典序仅取**第一条**非空、有限且总能量严格大于零的合格录音（同说话人绝不重复入样）。
   - **零交集切分**：官方 `train + validation_list` 共 **`2,138` 名独立说话人**按 `speaker_id` 排序后，由预注册种子 `PCG64(20261229)` 按 `40% / 20% / 40%` 划分为 `fit = 855`、`cal = 428`、`val = 855`（写入 `sc_u3_dev.json`）；官方 `testing_list` 在显式剔除曾在 R2/R4 开发集暴露过的说话人（仅读取 `speech_commands_v002_dev.json`，绝不触碰任何 `*_confirm_holdout.json`）后得到 **`116` 名零历史暴露独立说话人**，封存至 `sc_u3_confirm_holdout.json`（`100% SEALED_NOT_RUN`）。
   - **范围边界声明**：本实验评测三维连续半窗能量比创新向量 $U\in[-1,1]^3$ 的保测生成与逆白化失真，用于精确判别“物理信道噪声直接充当生成演化核 vs 数字索引马尔可夫瓶颈”机制，不等同于完整语音波形声码器合成。
2. **跨模态连续物理波形伴随对照集（`power235_u3`：`DS-EXT-UCI-HOUSEHOLD-POWER-235`）**：
   - **数据源与独立单位**：官方 `UCI Household Electric Power Consumption (#235)`（CC-BY-4.0，`2,075,259` 条 1 分钟连续有功功率物理采样），提取无缺失且总能量严格为正的不重叠 **`360` 分钟（`6` 小时）** `Global_active_power` 连续波形块共 `5,621` 块。
   - **7 整天隔离保护带切分**：按时间顺序切分为 `fit = 1,798`、`cal = 899`、`val = 1,798`（开发集内部严格 `40% / 20% / 40%`）与封存留出集 `confirm_holdout = 1,045`，在 `fit↔cal`、`cal↔val`、`val↔confirm_holdout` 每一处边界均强制插入 **`>= 10,080` 分钟（`168` 小时 = `7` 整天）** 物理清空隔离带；如实披露该序列源自单一家庭长期连续监测表计，不单独外推跨户结论。

### 2.2 三维连续能量创新、分层条件中位数白化与全部 7 项竞争协议（`D1..D7`）
- **固定三维连续特征与分层中位数白化（仅在 `fit` 集拟合冻结）**：
  - 每段一维波形切成 3 个等长连续时间窗 $j\in\{1,2,3\}$，每窗再等分为前后两半（采样数相等），半窗平方能量记为 $E_{j1}, E_{j2}$，定义完整不截断创新：
    $$U_j = \frac{E_{j1} - E_{j2}}{E_{j1} + E_{j2}} \in [-1, 1] \quad (E_{j1}+E_{j2}=0 \text{ 时取 } 0).$$
  - 在 `fit` 集上依次拟合三层条件中位数二叉树（严格遵循盲审 §4.8B：**边界相等时固定归入低值组 `0`**，即 $X_1 = \mathbf{1}\{U_1 > \tau_1\}$，$X_2 = \mathbf{1}\{U_2 > \tau_{2, X_1}\}$，$X_3 = \mathbf{1}\{U_3 > \tau_{3, X_1 X_2}\}$），得到 3-bit 白化创新状态 $X = 4X_1 + 2X_2 + X_3 \in \{0,\dots,7\}$。逆变换固定为对应 `fit` 叶节点经验样本集 $\mathcal{L}_{\hat x}$ 上的均匀抽样；所有样本级期望三维平方误差之和 $L_{\mathrm{raw},i} = \mathbb{E}[\|u_i - \widehat U\|_2^2 \mid u_i] \in [0, 12]$、期望输出八状态分布 $Q_{\hat x}$、三维输出协方差差及固定 13 个单位化方向（$\{-1,0,1\}^3\setminus\{0\}$ 去正负号重复）的一维投影分位数切片 $W_2$ 距离均通过**精确解析求和**计算（零生成抽样方差）。
- **固定临界信道与公平免费馈赠**：$n = 3, R = 1/3$，临界误码率 $p^\star = h_2^{-1}(2/3) \approx 0.17395215740722274$（此时 3 次 $\mathrm{BSC}(p^\star)$ 物理总容量恰好为 $3(1-h_2(p^\star)) = 1.000\text{ bit}$）。所有数字索引基线（`D2..D5`）**免费获赠 1 个 100% 无误码的理想数字索引比特** $M\in\{0,1\}$，彻底消除短码长实际信道编码损耗对数字方案的不利影响。
- **全部 7 项强制比较基线（`D1..D7`）**：
  1. **`D1_Direct_BSC_Generative_Kernel`**：白化三位创新 $X^3$ 直接通过 3 次独立 $\mathrm{BSC}(p^\star)$ 物理演化为 $\widehat X^3 = X^3 \oplus E^3$，再从 $\mathcal{L}_{\widehat X}$ 联合逆采样；
  2. **`D2_Digital_1Bit_Hamming_PosteriorSampling`**：在 `fit` 集上完整穷举八状态全部非平凡二元索引映射 $f:\{0..7\}\to\{0,1\}$（消除 0/1 标签对换后 127 个等价类，精确有理数决胜并按字典序破并列），最小化期望汉明失真后按 `fit` 经验条件后验 $P_{\mathrm{fit}}(X=\hat x\mid f(X)=m)$ 采样叶节点并逆变换；
  3. **`D3_Digital_1Bit_Deterministic_CondMean`**：使用与 `D2` 相同的最优 1-bit 索引 $f^\star$，输出确定性条件均值 $\mathbb{E}_{\mathrm{fit}}[U\mid f^\star(X)=m]$（展示放弃输出分布真实性约束的纯失真端点）；
  4. **`D4_Raw3D_Global2Means_Deterministic`**：直接在原始连续三维特征 `fit` 点云上通过 `2,048` 斐波那契球面方向全超平面精确前缀和扫描 + 多起点三维 Lloyd 收敛求解有限样本全局二中心矢量量化器 $(g^\star, c_0^\star, c_1^\star)$，输出确定性聚类中心 $c_{g^\star(u)}^\star$；
  5. **`D5_Raw3D_Global2Means_PosteriorResampling`**：使用 `D4` 的全局最优原始三维二中心划分 $g^\star(u)\in\{0,1\}$，在对应 `fit` 簇内做均匀经验后验重采样；
  6. **`D6_Independent_Prior_Regeneration_0Bit`**：不传创新索引（0 bit），接收机直接从 `fit` 经验先验均匀重生成 $\widehat U \sim \mathrm{Unif}(\mathrm{fit})$；
  7. **`D7_Static_NoCSI_ContentProtection_Baseline`**：在等概双态信道 $S\in\{p_{\mathrm{good}}=0.02, p_{\mathrm{bad}}=p^\star\}$ 的 `6` 次信道使用总预算（3 位独立均匀内容负载 + 3 次辅助槽）下不反馈信道状态 $S$，静态把全部 3 次辅助槽永久用于内容重复保护（创新槽恒获 `0 bit`，创新重构等价于 `D6`，同步报告双态内容误码率与创新失真联合账本）。

### 2.3 同时置信域分布认证、精确 Fubini 鞅混合检验与生死门禁
- **唯一预注册随机种子账本**：`sc_u3_boot_hamming_gap = 20261229`，`sc_u3_boot_raw_mse_rel = 20261230`，`power235_u3_boot_hamming_gap = 20261231`，`power235_u3_boot_raw_mse_rel = 20261232`（`B = 10,000`）。
- **分布检验（分配总显著性 $\alpha_{\mathrm{dist}} = 0.025$）**：在 `val` 八状态经验计数上构造 Bonferroni 校正（每状态双侧 $\alpha = 0.025/8$）Clopper–Pearson 区间与概率单纯形的交集多胞体 $\mathcal{P}_{97.5\%}$：
  - 通过全部 $2^8=256$ 个符号向量的精确贪心背包线性最大化求得 `D1` 联合总变差同时置信上界 $\mathrm{TV}_{\mathrm{UCB},97.5\%}(\mathrm{D1}) = \max_{p\in\mathcal{P}_{97.5\%}} \frac{1}{2}\|p - W^\top p\|_1$；
  - 通过精确枚举 $\mathcal{P}_{97.5\%}$ 全部极点与 Schur 凹性 TV 球极值，求得输入熵同时下界 $H_{X,\mathrm{LCB}}$ 与一切满足 $\mathrm{TV}(p,Q)\le \mathrm{TV}_{\mathrm{UCB},97.5\%}(\mathrm{D1})$ 的数字方案输出熵同时下界 $H_{Y,\mathrm{LCB}}$，代入盲审 §4.8E 推广逆定理 $D_{\mathrm{index,LCB}} = \frac{1-\sqrt{z_{X,\mathrm{LCB}} z_{Y,\mathrm{LCB}}}}{2}$。
- **原始连续 MSE 有限样本精确混合鞅检验（分配总显著性 $\alpha_{\mathrm{mse}} = 0.025$，对 `D2` 与 `D5` 两项分布保持数字竞争者做 Bonferroni 校正 $\alpha/2 = 0.0125$）**：
  - 对每个独立身份 $i=1,\dots,N$ 与每个竞争者 $c\in\{\mathrm{D2},\mathrm{D5}\}$，定义原生有界配对变量 $Z_{c,i}(\rho) = \frac{(1-\rho)L_{c,i} - L_{\mathrm{D1},i}}{12} \in [-1, 1]$，计算预固定混合鞅统计量 $\mathcal{E}_c(\rho) = \int_0^1 \prod_{i=1}^N (1 + \lambda Z_{c,i}(\rho))\,d\lambda$（256 节点与 512 节点高斯—勒让德求积交叉核验相对误差 `< 1e-12`），在 $\rho=0.05$ 处要求 $\min_{c\in\{\mathrm{D2},\mathrm{D5}\}}\mathcal{E}_c(0.05) \ge 1/0.0125 = 80$，并二分反演求得同时置信下界 $\rho_{\mathrm{LCB},97.5\%}$。
- **晋级 `sc_u3_confirm_holdout` 必须同时满足以下 5 项门禁**：
  - `g1_converse_and_gaussian_identities_exact`：二元逆定理、多数表决无条件均匀反例与连续高斯逆定理数值误差 `<= 1e-12`；
  - `g2_direct_joint_tv_ucb_le_010`：主集 `sc_u3` 上 `D1` 联合八状态总变差同时置信上界 $\mathrm{TV}_{\mathrm{UCB},97.5\%}(\mathrm{D1}) \le \mathbf{0.10}$；
  - `g3_generalized_converse_hamming_gap_lcb_ge_1pp`：推广熵置信域下对一切同 TV 容忍度数字索引方案的汉明优势下界 $\ge \mathbf{+1.00\text{ pp}}$ 且 `D2 - D1` 经验配对汉明优势 `95% CI` 下界 $\ge \mathbf{+1.00\text{ pp}}$；
  - `g4_raw3d_rel_mse_reduction_martingale_lcb_ge_5pct`：相对 `D2` 与 `D5` 中原始三维连续 MSE 最低者，精确混合鞅检验反演得到的相对 MSE 降低同时置信下界 $\rho_{\mathrm{LCB},97.5\%} \ge \mathbf{5.0\%}$（即 $\min_{c\in\{\mathrm{D2},\mathrm{D5}\}}\mathcal{E}_c(0.05) \ge 80$）；
  - `g5_companion_power235_directional_and_tv_safe`：跨模态连续功率波形伴随集 `power235_u3` 上汉明失真与原始三维连续 MSE 优势方向一致为正，且 $\mathrm{TV}_{\mathrm{UCB},97.5\%}(\mathrm{D1}) \le 0.10$。

---

## 三、`EXP-R10-02`（匿名候选 `#4`，有条件优先级第二）：结构化商业单据与口语三比特指令上的错误共现感知集合值 FWER 选择性二字段发布

### 3.1 数据集、客户/说话人严格物理隔离与零交集三段切分
1. **主基准商业单据数据集（`retail352_fwer`：`DS-EXT-UCI-ONLINE-RETAIL-352`）**：
   - **数据源与物理隔离**：官方 `UCI Online Retail (#352)`（CC-BY-4.0，`541,909` 行真实商业交易发票明细），严格以**唯一客户编号 `CustomerID`** 为最高独立物理分组单位：每位客户仅取其首张非退货正金额商业发票（`4,338` 位客户对应 `4,338` 张完全不相交的 `InvoiceNo`，跨客户共享发票数为 `0`）中的**第一条**有效商品行的三个真实数值字段：`Quantity`（整数数量）、`UnitPrice`（两位小数单价）、`LineTotal = round(Quantity * UnitPrice, 2)`（两位小数行小计）。
   - **零交集切分**：先由 `PCG64(1020352)` 一次性抽留 `20%`（**`868` 位独立客户**）封存至 `retail352_confirm_holdout.json`（`100% SEALED_NOT_RUN`）；剩余 `3,470` 位开发客户按 `CustomerID` 排序后由预注册种子 `PCG64(20261229)` 按 `40% / 20% / 40%` 划分为 `fit = 1,388`、`cal = 694`、`val = 1,388`（跨集 `CustomerID` 与 `InvoiceNo` 交集均为 `0`）。
2. **跨模态口语三比特指令伴随集（`isolet54_fwer`：`DS-EXT-UCI-ISOLET-54`）**：
   - **数据源与说话人隔离**：官方 `UCI ISOLET (#54)`（CC-BY-4.0），经 `120 / 120` 互近邻精确声学核验恢复 `isolet1_4.data` 全部 **`120` 名独立说话人**及 `isolet5.data` 完全不相交的 **`30` 名测试说话人**。固定选取 8 个最易混淆的英语 E-韵母字母 `{B, C, D, E, G, P, T, V}` 映射为三位二进制事实字段 $(Y_1, Y_2, Y_3)\in\{0,1\}^3$；每位说话人严格仅取 1 条规范首遍录音（`slot = speaker_idx % 8`），`120` 名开发说话人由 `PCG64(20261229)` 按 `40% / 20% / 40%` 划分为 `fit = 48`、`cal = 24`、`val = 48`，`isolet5` 的 `30` 名说话人封存至 `isolet54_confirm_holdout.json`（`100% SEALED_NOT_RUN`）。

### 3.2 相同重构信道、全部 7 项发布策略（`F1..F7`）、Clopper–Pearson 认证与三项分布精确上确界检验
- **唯一预注册随机种子账本**：`retail352_channel_fading_{fit,cal,val,confirm_holdout} = 1020101..1020104`，`retail352_boot_f7_vs_baselines = 20261233`，`isolet54_channel_fading_{fit,cal,val,confirm_holdout} = 1020201..1020204`，`isolet54_boot_f7_vs_baselines = 20261234`。
- **统一低比特通信与字段重构（所有策略 `F1..F7` 共享 100% 相同的重构结果与信道预算）**：
  - **主集 `retail352_fwer`**：发送端仅观测三个数值字段字符串（右对齐 7 字符槽，字符集 `{'0'..'9', '.', ' '}`），按固定 `5×7` 点阵字模渲染为灰度位图并做 `4-bit`（`0..15`）量化，额外发送 1 个单据版式模板位 $Z = \mathbf{1}\{\text{单据有效商品行数} \ge \text{fit 中位数}\}$；整行经过确定性种子的单据级双态块衰落加性高斯信道（体现真实票据整行扫描模糊/块衰落物理特性），接收端固定用无噪 `5×7` 字模最近邻匹配与逐槽 Softmax 字符后验乘积计算各字段原始识别置信度 $c_j \in (0,1)$，删除空白后按统一十进制规则解析数值，无法解析或数值与真值不等即记字段错误 $E_j = 1$（发送端与测试时选择器均绝不接触真值）。
  - **伴随集 `isolet54_fwer`**：仅在 `fit` 集拟合 8 类字母最近类中心分类器，经加性信道噪声后由距离 Softmax 后验计算三位二进制事实的边际预测与原始置信度 $(c_1, c_2, c_3)$，模板位为前半特征能量是否大于后半特征能量 $Z = \mathbf{1}\{E_{1..308} > E_{309..617}\}$。
- **全部 7 项竞争二字段发布策略（每次固定展示 2 个字段，均仅在 `fit` 集拟合并冻结，并列按字段对字典序 `(0,1) < (0,2) < (1,2)` 打破）**：
  1. `F1_Global_Marginal_Top2`：`fit` 集全局边际错误率最低的两个字段；
  2. `F2_Template_Conditional_Marginal_Top2`：按模板位 $Z$ 条件边际错误率最低的两个字段；
  3. **`F3_Sample_Calibrated_Marginal_Top2`（最强同输入边际基线）**：输入 `[Z, c1, c2, c3, c1*c2, c1*c3, c2*c3]`（连续特征仅用 `fit` 均值与标准差标准化），采用平均交叉熵加 $\frac{10^{-2}}{2}\|\beta\|_2^2$（截距不惩罚）分别拟合三字段边际错误逻辑回归 $\hat p_j(x)$，选 $\hat p_j(x)$ 最小的两个字段；
  4. `F4_Sample_Conditional_Independence_Top2`：基于 `F3` 校准边际错误率按条件独立公式 $\arg\min_{i<j}[1 - (1-\hat p_i(x))(1-\hat p_j(x))]$ 选择；
  5. `F5_Best_Fixed_Field_Pair`：`fit` 集经验二字段联合 FWER 最低的单一固定字段对；
  6. **`F6_Template_Joint_Error_Lookup_Table`（机制最低复杂度实现）**：按模板位 $Z$ 直接查 `fit` 集经验联合错误率表 $\arg\min_{i<j}\widehat R_{ij}(Z)$；
  7. **`F7_Joint_Error_Logistic_Regression`（主待验策略）**：使用与 `F3` **完全相同的 7 维标准化输入**与相同的 $\frac{10^{-2}}{2}\|\beta\|_2^2$ 正则化，直接对三对候选子集的联合错误指示量 $E_{ij}=\mathbf{1}\{E_i\lor E_j\}$ 拟合逻辑回归 $\widehat R_{ij}(x)$，选 $\arg\min_{i<j}\widehat R_{ij}(x)$。
- **独立认证集 Clopper–Pearson 风险认证与测试集三项分布精确上确界检验**：
  - 在独立认证集 `cal`（$N_{\mathrm{cal}}=694$）上，对全部 `7` 项冻结策略采用 Bonferroni 校正（$\eta = 0.025 / 7$）计算单侧精确 Clopper–Pearson 上界 $U_{\mathrm{CP}} = \mathrm{Beta}^{-1}(1-\eta; K+1, N-K)$，仅 $U_{\mathrm{CP}} \le \mathbf{0.12}$ 获得 FWER 认证；
  - 在测试集 `val`（$N_{\mathrm{val}}=1,388$）上，对每个基线 $b\in\{\mathrm{F1},\dots,\mathrm{F5}\}$ 定义配对差 $D_i = \mathbf{1}\{b\text{ FWER 错误}\} - \mathbf{1}\{\mathrm{F7}\text{ FWER 错误}\}\in\{-1,0,1\}$ 与统计量 $T(\delta)=\frac{N_+-N_--\delta N}{\sqrt{N_++N_-+1}}$，在原假设 $H_0: p_+-p_-\le 0.01$ 全参数空间求三项分布精确上尾概率上确界 $p_{\sup}(0.01)$，并对 `F1..F5` 执行 Holm 逐步校正与置信下界反演。
- **晋级 `retail352_fwer_confirm_holdout` 必须同时满足以下 6 项门禁**：
  - `g1_frechet_hoeffding_fwer_supremum_exact`：一般 $(m,k)$ 闭式极值 $\Delta(T,S)$ 与 $2^m$ 精确线性规划在原题 $(0.06,0.08,0.09)$ 及 $(0.12,0.15,0.15)$ 上误差 `<= 1e-11`；
  - `g2_f7_cal_clopper_pearson_fwer_certified_le_012`：主集 `cal` 上 `F7` 的 Bonferroni 校正单侧 Clopper–Pearson 上界 $U_{\mathrm{CP}} \le \mathbf{0.12}$；
  - `g3_f7_beats_all_five_baselines_point`：主集 `val` 上 `F7` 相对 `F1..F5` 全部五个边际或固定基线的经验配对净收益均严格为正；
  - `g4_trinomial_holm_simultaneous_lcb_ge_1pp`：主集 `val` 上 `F7` 相对 `F1..F5` 全部五个基线的三项分布精确检验同时 `95%`（单侧 $\alpha=0.025$ Holm 校正）配对净收益置信下界均 $\ge \mathbf{+1.00\text{ pp}}$；
  - `g5_both_templates_nonnegative_no_single_template_artifact`：两个模板子群内 `F7` 均无反向恶化且跨集客户/发票零重合；
  - `g6_companion_isolet54_directional_consistency`：跨模态口语伴随集 `isolet54_fwer` 上联合共现策略（`F6/F7`）相对全局边际策略（`F1`）风险差方向一致（非负）。
