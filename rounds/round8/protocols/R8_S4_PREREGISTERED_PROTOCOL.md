# 第八轮（第二周期第四轮：幸存机制极限抗压、精确静态联合码本对决与分群/CVaR 安全审计专场）阶段 4 零偏差事前预注册实验协议

- **协议锁定状态**：本协议与 `rounds/round8/audits/R8_split_verification_report.json`、`scripts/prepare_and_verify_r8_datasets.py`、`experiments/r8_exact_stats.py`、`experiments/exp_r8_01_deadline_query_topology/run_exp_r8_01.py`、`experiments/exp_r8_02_einthoven_feedback_hb/run_exp_r8_02.py` 及 `experiments/exp_r8_03_hierarchical_zero_header_csi/run_exp_r8_03.py` **在运行任何 `--mode dev` 命令之前硬提交锁定至 Git**，全面闭环第七轮阶段 5 独立法医审查全部整改项（`§2.1 #1–#5` 及 `R7-F01..F05`）与第八轮阶段 3 匿名反方盲审全部锁定条件。
- **唯一获准实测列表**：遵照 `rounds/round8/reviews/R8_adversarial_review.md` 第一节与第五节裁决：
  - 淘汰 `#5`（残差上界仅 `0.28 pp` 且多数群恶化 `+2.86 pp`）与 `#6`（被 `13-bit` 跨表三元完美 Hamming 静态联合覆盖码在 `2.5539% < 4.1667%` 处解析击穿）；
  - 将 `#3`（多数群非劣、少数群非劣与静态时间共享混合分布精确 $\operatorname{CVaR}_{0.90}$ 线性规划）**合并为统一强制次级安全审计层**；
  - 执行 **`EXP-R8-01`（优先级第一，对应 `#4`）**、**`EXP-R8-02`（优先级第二，对应 `#1`）** 与 **`EXP-R8-03`（条件晋级优先级第三，对应 `#2`，内置前置淘汰门禁）** 共三项实验（`<= 4` 项上限，且旧项目直接续作占 `0` 位）。

---

## 一、通用法医门禁、无损 CSV 序列化与统一统计推断（`experiments/r8_exact_stats.py`）

1. **前置零接触留出集门禁（100% 闭环 `R7_S5 §2.1 #1–#5`）**：
   - `--mode dev` 严禁传入、读取、统计或哈希任何 `*_confirm_holdout.json` 文件。
   - `--mode confirm_holdout` 必须按严格顺序通过 `enforce_r8_pre_holdout_gate` 全部 9 步校验后才可打开留出清单：
     1. 精确 40 位十六进制 Git 提交号（`^[0-9a-f]{40}$`）与精确 64 位十六进制 SHA-256（`^[0-9a-f]{64}$`）格式及 `HEAD` 一致性校验；
     2. **全工作树级** `git status --porcelain` 必须 100% 为空（无任何未跟踪或未提交修改）；
     3. 消费锁 `one_shot_holdout_consumed.lock` 尚不存在；
     4. `summary_dev.json` 中 `holdout_eligible is True` 且 `required_gate_keys` 列表中的每一项开发门禁均严格为 `True`；
     5. 全部受监控治理文件、实验代码、`summary_dev.json`、全部主/伴随开发集 CSV 及 `frozen_dev_params.json` 均已提交于 `HEAD`（`git cat-file -e HEAD:<path>`）；
     6. 重新计算并绑定 `frozen_dev_params.json`、开发集 `dev` 清单与全部开发集 CSV 的 SHA-256，校验与 `summary_dev.json["provenance"]` 完全一致，且 `frozen_dev_params.json` 顶层必需键均非空；
     7. 核对 `--expected-holdout-manifest-sha256` 与 `R8_split_verification_report.json` 中 `pre_anchored_confirm_holdout_sha256` 完全一致；
     8. **在对 `holdout_manifest_path` 执行任何首次文件打开或 SHA-256 读取之前**，先以 `os.open(..., os.O_CREAT | os.O_EXCL)` 原子抢占写入一次性消费锁；
     9. 最后校验留出清单实际 SHA-256 与预锚定摘要一致，并以纯前向冻结参数完成唯一一次推理。
2. **IEEE-754 无损双精度 CSV 落盘与统一协议级配对估计量（闭环 `R7-F04 / R7-F05`）**：
   - 所有主实验与伴随对照集均通过 `write_lossless_csv_r8` 输出无损 `repr(float(v))` 逐物理源 CSV（`float(cell) == v` 严格 `0 ULP` 误差，从 CSV 复算的 `exact_weighted_signflip_test_r8` 的 `T_obs / W_total / p_one_sided` 与内存值逐位完全一致）。
   - `dev` 与 `confirm_holdout` 共享同一函数 `protocol_level_paired_diffs_r8` 计算协议级配对差 $d_i = R_{m^\star, i} - R_{\mathrm{prop}, i}$（其中 $m^\star = \arg\min_m \overline{R}_m$ 为整个划分上平均风险最低的单一最强竞争协议，平局按协议名字典序确定性决胜），严禁发生样本级 $\min_m R_{m,i}$ 与协议级 $\min_m \overline{R}_m$ 的估计量漂移。
3. **优化不确定性与统计泛化不确定性严格分离（遵照阶段 3 盲审第四节第 2 条）**：
   - 对任一风险最小化实验，同时记录静态/单向协议可认证区间 $[L_s, U_s]$ 与自适应/查询协议可认证区间 $[L_a, U_a]$，报告优化认证净收益下界 $\Delta_{\mathrm{opt\_lb}} = L_s - U_a$ 与上界 $\Delta_{\mathrm{opt\_ub}} = U_s - L_a$。只有优化可认证下界与独立样本统计置信区间同时达标，方可申报正向机制胜出。
4. **统一分群非劣与精确混合 $\operatorname{CVaR}_{0.90}$ 次级安全审计（合并匿名候选 `#3`）**：
   - 对每项实验在验证集上同步报告多数群风险 $R_M$、少数群风险 $R_m$、单策略精确上尾 $\operatorname{CVaR}_{0.90}(L) = \min_t [t + 10\,\mathbb E(L-t)_+]$，以及在有限损失阈值网格上通过线性规划精确求解的**静态随机时间共享安全基准** $R_{\mathrm{static,safe}}^\star$ 对决**分状态自适应安全前沿** $R_{\mathrm{adapt,safe}}^\star$（约束 $R_M \le R_{M,\mathrm{ref}}, R_m \le R_{m,\mathrm{ref}}, \operatorname{CVaR}_{0.90} \le \operatorname{CVaR}_{0.90,\mathrm{ref}}$）。

---

## 二、`EXP-R8-01`（匿名候选 `#4`，优先级第一）：三时隙随机截止期下接收端查询拓扑相变对决可认证三层渐进单向编码

### 2.1 数据集、患者级独立源单位与零事后挑选任务本体
- **主临床数据集**：`PhysioNet PTB-XL v1.0.3`（`DS-EXT-PHYSIONET-PTBXL-103`，按 `patient_id` 严格收束为每位患者唯一基线心电记录 `min(ecg_id)` 共 `18,869` 名独立患者，官方零交集 `strat_fold` 锁定：`train = fold 1..8 [15,023 人]`，`val = fold 9 [1,942 人]`，`confirm_holdout = fold 10 [1,904 人，预锚定 SHA-256 6d487b398b0c5ce0bd151a34ea55e5826d9b50912c6f9e451f850481c3c9441c]`）。
  - **主自然临床本体（`PTBXL_Clinical8`，直接取自官方 `scp_statements.csv` 顶层分类，零事后挑题）**：`[DIAG_ABNORM, DIAG_MI, DIAG_STTC, DIAG_CD, DIAG_HYP, FORM_ANY, RHYTHM_NON_SR, AXIS_ABNORM]`（保持自然边缘频率，未收到正向比特时每个任务各自采用 `train` 最优先验多数类盲猜，严禁人为假设 `50%` 盲猜风险）。
  - **预登记模块化多域记录本体（`PTBXL_Modular4x2`，检验拓扑模块度因果假说）**：4 个正交临床记录域各 2 项协变属性 `[SEX_MALE, AGE_GE_65, DIAG_ABNORM, FORM_ANY, RHYTHM_NON_SR, DIAG_CD, AXIS_ABNORM, DIAG_MI_OR_STTC]`。
- **跨数据集连续多导联波形伴随对照集**：`UCI 12-Lead Cardiac Arrhythmia (#5)`（`DS-EXT-UCI-ARRHYTHMIA-ECG-5`，`train = 271 人`，`val = 90 人`；仅按 `train` 中位数冻结：① `Arrhythmia_ModularLeads4x2` [4 导联 `DI, DII, V1, V5` 各取 `(R > med, T > med)`] vs ② `Arrhythmia_Dispersed8` [8 导联 `DI, DII, DIII, aVL, V1, V2, V4, V6` 的 `T > med`]，并同步输出独立无损伴随 CSV）。

### 2.2 固定协议、必过玩具解析基准与精确认证求解器（专用随机种子：`810001, 810002`）
- **通信与截止模型**：接收端独占均匀任务索引 $J\sim\operatorname{Unif}\{0..7\}$，发送端观测完整 8 维任务源向量 $X\in\{0,1\}^8$ 但不知 $J$。总预算 **3 个串行单比特时隙**（每个前向或反向比特均真实占用 1 个时隙），随机截止时隙 $C\in\{1, 2, 3\}$ 的概率为 $(a, b, c)$：
  - **主截止分布**：截断几何危险率 $h = 0.20$，即 $(a, b, c) = (0.20, 0.16, 0.64)$；
  - **预登记次级对照分布**：均匀截止 $(1/3, 1/3, 1/3)$、完整三时隙必达 $(0, 0, 1)$，以及危险率相变网格 $h \in \{0.00, 0.10, 0.20, 0.25, 0.279241, 0.35, 0.50\}$。
- **两项强制实现自检（Kill Switch：任一误差 `> 1e-12` 立即报错退出）**：
  1. 模块化玩具源 $F_{\mathrm{block}}$（4 独立公平潜比特各重复 2 次）在 $h = 0.20$ 上以 $2^{16}$ 精确子集树动态规划验证：$D_{03}^\star = \mathbf{17.2500\%}$，$D_{12}^\star = \mathbf{14.0000\%}$，$D_{21}^\star = \mathbf{18.0000\%}$（查询净胜 `+3.2500 pp`），均匀截止反转至 $20.8333\%$ vs $25.0000\%$（`-4.1667 pp`）；
  2. 稠密奇偶玩具源 $F_{\mathrm{dense}} = (X_1, X_2, X_1\oplus X_2, X_3, X_1\oplus X_3, X_2\oplus X_3, X_1\oplus X_2\oplus X_3, X_4)$ 在 $h = 0.20$ 上精确验证：$D_{03}^\star = \mathbf{16.5000\%}$，$D_{12}^\star = \mathbf{23.0000\%}$，$D_{21}^\star = \mathbf{30.0000\%}$（单向净胜 `+6.5000 pp`）。
- **全部比较协议与全局最优性认证**：
  1. `0+3`（三层渐进单向码 $D_{03}^\star$）：在全部 $2^8 = 256$ 个重构中心上求可行树上界 $U_{03}$，并通过 HiGHS 精确 `p-median` 与存活粗中心对的精确划分 `(2+2)` 整数规划给出无条件全局下界 $L_{03}$（记录 `certified_gap_03 = U_03 - L_03`）；
  2. `1+2`（1 反向查询位 + 2 正向渐进回答位 $D_{12}^\star$）：在 $C=1$ 时无正向比特到达，输出各任务 `train` 最优先验多数类；在 $C\in\{2,3\}$ 时**完整穷举全部 $S(8,1)+S(8,2) = 1 + 127 = \mathbf{128}$ 种任务至多二分组划分**，对每个任务子集 $G$（$|G|\le 5$ 时在全部 $(u, v_0\le v_1)$ 子树上精确求 2-中位零间隙全局最优；$|G|\in\{6,7\}$ 时用 HiGHS 精确子树整数规划认证零间隙解，$L_{12} = U_{12}$）；
  3. `2+1`（2 反向查询位 + 1 正向回答位 $D_{21}^\star$）：在 $C\in\{1,2\}$ 时输出 `train` 最优先验多数类；在 $C=3$ 时**完整穷举全部 $S(8,1)+S(8,2)+S(8,3)+S(8,4) = \mathbf{2,795}$ 种至多四分组划分**及每组精确 2-中位码字（严格零间隙 $L_{21} = U_{21}$）；
  4. `ShuffledQuery_1plus2`（打乱接收端查询组映射对照）；
  5. `MixedDirection_FRF`（阶段 3 盲审第 7 节杀手压力基线：`前向 1 bit -> 反向 1 bit -> 前向 1 bit`，时隙 1 发送全局最优单比特前向划分，接收端基于已收时隙 1 比特与自身任务 $J$ 发送 1 bit 条件反向组查询，发送端在时隙 3 发送该条件分支下的最优单比特精化回答）。

### 2.3 主指标与生死红线门禁
- **主指标**（在主本体 `PTBXL_Clinical8` 验证集 `val = 1,942` 名独立患者、主截止 $h = 0.20$ 上）：
  $$\Delta_Q = D_{03}^\star - \min(D_{12}^\star, D_{21}^\star).$$
- **晋级 `ptbxl_fold10_confirm_holdout` 必须同时满足以下 5 项门禁**：
  - `g1_toy_identities_exact`：两项 16 状态玩具源（$F_{\mathrm{block}}$ 与 $F_{\mathrm{dense}}$）精确复现盲审解析值（误差 `<= 1e-12`）；
  - `g2_zero_or_tight_opt_cert`：`train` 上 `1+2` 与 `2+1` 间隙 `<= 1e-9`，`0+3` 认证间隙 `certified_gap_03 <= 0.002`（`0.20 pp`）且优化下界在正向胜出时不改变 MESI 判定；
  - `g3_clinical8_delta_q_ge_0010`：主自然临床本体 `PTBXL_Clinical8` 在 $h = 0.20$ 验证集上的 $\Delta_Q \ge +0.010$（`+1.00 pp` MESI）；
  - `g4_patient_ci95_low_gt_0010`：患者级 `PCG64(810002)` `B = 10,000` Bootstrap 的 `95%` 置信下界 `> +0.010`（严格超过 `1.00 pp` MESI，遵照盲审第四节第 3 条裁决表）且精确加权符号翻转单侧 $p < 0.025$；
  - `g5_shuffled_query_degrades`：打乱查询映射使风险恶化 $\ge +0.005$（`+0.50 pp`）。
- 若自然临床本体因边缘偏斜或低维潜变量共变使 $D_{03}^\star \le \min(D_{12}^\star, D_{21}^\star)$（$\Delta_Q \le 0$ 或置信上界 `< +1.00 pp`），立即按盲审规程保留为**可发表的严格反例/边界结论**，保持 `ptbxl_fold10_confirm_holdout` **`100% SEALED_NOT_RUN`**。

---

## 三、`EXP-R8-02`（匿名候选 `#1`，优先级第二）：双导联心电 Einthoven 差分极性下 1-bit 参考包到达反馈对决精确 65,535 胞腔有限块 Heegard–Berger 联合量化

### 3.1 数据集、实测物理导联核验与天然独立源单位
- **主临床多导联波形数据集**：`UCI 12-Lead Cardiac Arrhythmia (#5)`（`DS-EXT-UCI-ARRHYTHMIA-ECG-5`，`452` 名独立心内科患者，在 `DI / DII / 医院实测 DIII` 全部 30 项连续毫伏波幅与面积列上 `0` 缺失、`0` 重复；`PCG64(820001)` 锁定 `train = 271 人`、`val = 90 人`、`confirm_holdout = 91 人` [预锚定 SHA-256 `2e77abe3ec846ecd79d2f98fdab173f552bb1bba7fc17f8023c06d2914bbbc92`]）。
  - 注：由于容器网络传输大型 PhysioNet 原始二进制 `.dat` 波形触发 TLS `SSL_ERROR_SYSCALL`，按总指令第 4.6 节采用完整包含连续毫伏 `DI, DII` 与**医院物理实测 `DIII`** 的官方 UCI 12 导联心电数据集作为患者级主验证源，并同时检验数学 Einthoven 差分极性 $F_{\mathrm{math}} = \mathbf{1}[\phi(DII) - \phi(DI) > 0]$ 与物理实测导联 III 极性 $F_{\mathrm{phys}} = \mathbf{1}[\phi(DIII) > 0]$！
  - **主块长 $K = 2$ 固定线性波段对（在任何通信计算前按心电生理除极-复极两阶段固定）**：测量 1 为心室除极积分面积 `QRSA`（列 `+8`），测量 2 为心室复极 `T` 波毫伏幅值（列 `+7`）；参考端 $A$ 为导联 I（`DI`），工作端 $B$ 为导联 II（`DII`）。次级扩展压力测试测全部 $K = 6$ 项非零肢体波段 `(JJ, R, S, P, T, QRSA)`。
- **高样本量连续多通道生理波形伴随对照集**：`UCI 14-Lead Continuous EEG (#264)`（`DS-EXT-UCI-EEG-264`，`256` 采样 [`2.0 s`] 隔离保护带切分 `train = 433 块`、`val = 144 块`、`confirm_holdout = 144 块` [预锚定 SHA-256 `91fefea9455ea5f51f9e1b30ea32324b1c9bbefd6ce234317fb41a248b04660a`]；同源左右额叶对称导联差分极性 $F_t = \mathbf{1}[\text{AF4}_t - \text{AF3}_t > \delta_{\mathrm{DC,train}}]$，同时评估主块长 $K = 2$ 与相邻 10 子窗块长 $K = 10$ 压力测试，输出独立无损伴随 CSV）。

### 3.2 固定协议、65,535 胞腔精确动态规划与全套杀手基线（专用随机种子：`821001, 821002`）
- **对称公平通信模型**：参考包（A 端 `DI` 四级分位数参考观测 $Y^2 \in \{0..3\}^2$，分位数阈值仅在 `train` 拟合冻结）整块共享一次伯努利到达事件 $S\sim\operatorname{Bern}(p)$，主到达率 **$p = 0.50$**（另扫 $p \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$）。两个协议下的参考端量化精度、到达概率与接收端知道 $S$ 的条件 **100% 完全相同**。B 端输入为主实验预先冻结的 `train` 四分位四级测量字母表 $X^2 \in \{0..3\}^2$（共 `16` 个离散状态；另扫 `8` 级与 `16` 级高精度输入量化检验优势是否随传感器精度提高而消失）。
- **强制玩具解析基准自检（Kill Switch：未精确复现 `5/32 = 15.6250%` 立即终止）**：
  - 在阶段 3 盲审第 1.2 节的 16 状态均匀偏移玩具模型上，运行同一套 **65,535 非空胞腔代价 + 子集划分动态规划求解器**，必须逐位复现 `0..4 bit` 静态全局最优风险曲线 `[50.0000%, 32.8125%, 23.4375%, 15.6250%, 12.5000%]` 及 $\Delta_{\mathrm{net}} = 15.6250\% - 12.5000\% = \mathbf{+3.1250\text{ pp}}$！
- **真实数据全部比较协议（全部基于 `train` 真实经验联合分布计算每个非空胞腔 $C \subseteq \{0..3\}^2$ 的精确有参考/无参考贝叶斯代价，绝不套用均匀玩具整数权重）**：
  1. `Static_HB_Exact3Bit`（$R_{\mathrm{HB}}^\star(3)$）：通过 **全部 $2^{16}-1 = 65,535$ 个非空任意不规则/非连通/模分箱胞腔的精确集合划分动态规划**，求得 `0, 1, 2, 3, 4 bit` 静态全局零间隙最优码本（`certified_gap == 0.0`），并同步计算 `0..4 bit` 下凸包静态时间共享风险 $R_{\mathrm{HB,timeshare}}^\star(3)$；
  2. `Feedback_2plus1_Exact`（$R_{\mathrm{FB}}^\star(2+1)$）：1 bit 真实到达反馈 $S \in \{0, 1\}$ + 2 bit（4 码字）条件最优任意胞腔划分（$S=0$ 时用精确 DP 选 4 胞腔最小化无参考风险；$S=1$ 时用精确 DP 选 4 胞腔最小化有参考条件贝叶斯风险；`certified_gap == 0.0`）；
  3. `Static_TaskAligned_Threshold2plus1` / `Static_ModuloBinning` / `Static_PCA_Residual3Bit`（传统规则分箱与差分预测基线，用于量化任意不规则 HB 联合码本已经吃掉多少增益）；
  4. `Feedback_ShuffledArrival`（发送端收到独立打乱的虚假到达状态 $\tilde S\sim\operatorname{Bern}(p)$，接收端已知真实 $S$ 按混合信道精确贝叶斯译码）；
  5. 高精度输入量化扫描（`L_in in {4, 8, 16}`，在 `8/16` 级上用多起点任务导向联合 VQ + 模分箱比较）与 $K=6$（ECG）/ $K=10$（EEG）长块联合编码压力测试。

### 3.3 主指标与生死红线门禁
- **主指标**（在 `UCI 12-Lead Arrhythmia (#5)` 验证集 `val = 90` 名患者、$K=2$、$p=0.50$、数学 Einthoven 主事实 $F_{\mathrm{math}}$ 上，与最强静态协议 $\min(R_{\mathrm{HB}}^\star(3), R_{\mathrm{HB,timeshare}}^\star(3))$ 对决）：
  $$\Delta_{\mathrm{FB}} = \min\big(R_{\mathrm{HB}}^\star(3),\; R_{\mathrm{HB,timeshare}}^\star(3)\big) - R_{\mathrm{FB}}^\star(2+1).$$
- **晋级 `uci_arrhythmia5_confirm_holdout` 必须同时满足以下 5 项门禁**：
  - `g1_toy_hb_exact_5_over_32`：精确复现玩具 `[0.5, 0.328125, 0.234375, 0.15625, 0.125]`（误差 `<= 1e-12`）；
  - `g2_real_hb_zero_gap`：`train` 上真实分布 `65,535` 胞腔 DP 达到严格零优化间隙（`certified_gap == 0.0`）；
  - `g3_delta_fb_ge_0010`：验证集 `val` 上 $\Delta_{\mathrm{FB}} \ge +0.010$（`+1.00 pp` MESI）；
  - `g4_ci95_low_gt_0010`：患者级 `PCG64(821002)` `B = 10,000` Bootstrap 的 `95%` 置信下界 `> +0.010`（严格超过 `1.00 pp` MESI，遵照盲审第四节第 3 条裁决表）且精确加权符号翻转单侧 $p < 0.025$；
  - `g5_physical_lead3_consistent`：在医院物理实测导联 III 极性 $F_{\mathrm{phys}}$ 上方向一致（$\Delta_{\mathrm{FB}}^{\mathrm{phys}} > 0$）且打乱反馈控制显著劣于真实反馈（恶化 $\ge +0.50\text{ pp}$）。

---

## 四、`EXP-R8-03`（匿名候选 `#2`，条件晋级优先级第三）：真实偏斜临床分诊分布下 6-bit 无头部信道预测切换对决四种比特分配最优静态联合码表

### 4.1 前置淘汰门禁与数据集
- **数据集**：`PhysioNet PTB-XL v1.0.3`（与 `EXP-R8-01` 共享同一患者级零交集划分 `train = 15,023 / val = 1,942 / confirm_holdout = 1,904`，但测试完全不同的 6-bit 分层效用与异质双子信道擦除信息结构）：
  - 粗分诊类别 $U = \text{DIAG\_ABNORM} \in \{0, 1\}$（自然临床先验 $P(U=1) \approx 53.75\%$，严禁人为重采样为 64 态均匀分布）；
  - 5 位细临床病理与节律身份 $V = (\text{MI, STTC, CD, HYP, RHYTHM\_NON\_SR}) \in \{0, 1\}^5$（共 64 种联合临床状态）；
  - 同时评估两类发送端观测轨：① **主轨（`CalibratedSensorTrack`，固定对称前端观测噪声 $\epsilon_{\mathrm{obs}} = 0.05$ 生成 64 态经校准软后验 $\pi_O(u,v)$，代表心电自动前端软分类器）**；② **纯人口学无心电基线轨（`IntakeOnlyTrack`，80 态目标屏蔽临床入院观测 `obs_intake_code` 校准软后验）** + **无噪硬标签轨（`HardSourceTrack`，$\epsilon_{\mathrm{obs}}=0$）**。
- **强制前置淘汰门禁（在 `train` 上先于任何验证集对决计算）**：
  $$\mathrm{UB}_{\Delta} = \frac{V_2 + V_{32} - V_{64} - V_1}{6} \ge 0.010 \quad (1.00\text{ pp}).$$
  若主轨 $\mathrm{UB}_{\Delta} < 0.010$，立即终止本实验位；此外必须显式运行 **`Paid1BitCSI_5BitSource`（预测占用总预算 1 bit 仅剩 5 bit 源编码）负对照** 验证付费状态通知是否直接跌破 6-bit 静态最优。

### 4.2 固定协议、四种静态比特分配全局认证与生死门禁（专用随机种子：`830001, 830002`）
- **信道与分层效用**：两条异质子信道预算 $(b_1, b_2)$ 满足 $b_1 + b_2 = 6\text{ bits}$，接收事件分布固定为：仅子信道 1 到达（概率 `1/6`）、仅子信道 2 到达（概率 `1/6`）、双路同时到达（概率 `2/3`）。分层效用权重主点 **$w = 4/5 = 0.80$**（另验端点 $w = 0$ 与 $w = 1$）：$u((U,V), (\hat U,\hat V)) = w\,\mathbf{1}[\hat U = U] + (1-w)\,\mathbf{1}[(\hat U,\hat V) = (U,V)]$。
- **强制均匀 64 态解析自检**：精确验证静态四种分配 $(0,6),(1,5),(2,4),(3,3)$ 上界 $1729/1920 = 90.0520833\%$，以及补齐 $\hat W = h$ 共享译码规则后零头部切换在 $\eta_A = \eta_B = 0.10$ 达到 $93.7708333\%$（`+3.71875 pp`），非对称误差 $(0.30, 0) \to +3.05208\text{ pp}$、$(0, 0.15) \to +4.05208\text{ pp}$。
- **真实偏斜分布上的最强静态杀手基线与自适应协议**：
  1. 对全部四种静态比特分配 **$(0,6), (1,5), (2,4), (3,3)$**：在真实软后验字母表上通过精确整数规划 / 枚举求解任意不规则静态联合码表与最优后验决策效用 $[L_{\mathrm{static}, b}, U_{\mathrm{static}, b}]$（其中 $(0,6)$ 为精确闭式 $U_{06}^\star = \frac{5}{6}V_{64} + \frac{1}{6}V_1$，$(1,5),(2,4),(3,3)$ 由 HiGHS 整数规划认证上下界）；
  2. **零头部状态预测自适应协议**：发送端获得无需新增通信开销的二元单路状态预测 $Z\in\{A, B\}$（主点 $\eta_A = \eta_B = 0.10$，另扫非对称 $(0.30, 0)$、$(0, 0.15)$ 及 $\eta \in [0, 0.50]$），接收端不知道 $Z$，仅凭实际到达子信道与码字通过**单一固定共享贝叶斯译码表**（在 `train` 上与 $f_A, f_B$ 联合优化并冻结，无任何模式头部比特）输出决策；
  3. **`ShuffledPrediction_ZeroHeader`**（打乱发送端预测 $Z$）与 **`Paid1BitCSI_5BitUpperBound`**（5-bit 付费通知上界对照）。
- **晋级门禁**：仅当①均匀玩具自检通过、②前置上界 $\mathrm{UB}_\Delta \ge 0.010$、③优化认证净收益下界 $L_{\mathrm{adapt}} - \max_b U_{\mathrm{static}, b} \ge +0.010$（`+1.00 pp`）、④患者级 `val` Bootstrap `95%` 置信下界 `> +0.010` 且符号翻转单侧 $p < 0.025$、⑤打乱预测退化 $\ge +0.50\text{ pp}$ 全部同时成立（且与 `EXP-R8-01` 同享 PTB-XL 患者划分时经 `m = 2` Holm–Bonferroni 多重比较校正仍满足 `97.5%` 置信下界 `> +0.010`）时，才允许向阶段 5 申请解封留出集。
