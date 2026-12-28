# 第十一轮（第三周期第 3 轮：推翻常见直觉、单调性失效与严格反例专场）阶段 4：零自由度预注册实验与单次留出确认协议

- **制定时间（严格早于首次 `--mode dev` 运行）**：`2026-12-29 07:32 (+08:00)`
- **适用范围**：经阶段 3 独立 `xhigh` 反方盲审（`rounds/round11/reviews/R11_adversarial_review.md`，`4,228` 行，`cmd_exec = 0`）淘汰 4 项存在条件存活率泄露、策略集包含或私有线性抖动反例的候选（`#1, #4, #5, #6`）后，仅对修复数学定理并设置全套致命静态/随机化基线的 **2 项幸存课题** 进行零自由度预注册：
  1. **`EXP-R11-01`（源自匿名候选 `#2`，第一层生成式率失真感知理论反例）**：单次固定消息桶（`1 bit` $K=2 \to$ `2 bits` $K=4$）、零共享随机性（$R_c=0$）与严格输出分布保持（$D_{\mathrm{TV}}=0$）迫使全体确定性及私有随机化全局最优编解码器遗忘高权重稀有事实（$\lambda = 6/5 = 1.2 > 1$），并在开放单次共享随机性（$R_c>0$）或渐近互信息率约束（$R_c=\infty$）后消失；
  2. **`EXP-R11-02`（源自匿名候选 `#3`，第二层信道空间相关性改变多智能体协同决策）**：固定完全相同的单节点边缘广播送达率（$p = 4/5 = 0.80$），在单槽硬截止期与单边动作错配惩罚下，广播擦除空间相关性（$\rho_L = 0$ vs $\rho_H = 3/4 = 0.75$）相对一切仅观察事件后验与边缘送达率的校准查找表创造严格正协同决策价值，并在放宽为双槽重复广播（`TwoSlot_OR`）后衰减消失。

---

## 一、实验前代码冻结清单、绘图脚本隔离与上一轮法医审计问题（`R10-F01..F18`）工程闭环

1. **受字节级实验前 Git 锁仓约束的 8 份核心协议、划分证书与求解器文件（严禁在首次 `--mode dev` 运行后修改任何一字节，闭环 `R10-F01`）**：
   - `rounds/round11/protocols/R11_S4_PREREGISTERED_PROTOCOL.md`
   - `rounds/round11/audits/R11_split_verification_report.json`（SHA-256: `e61bb29caccab4e603223b90040ba6089b52486ac0c3dc3100ee5e044cb5c8b0`）
   - `scripts/prepare_and_verify_r11_datasets.py`
   - `experiments/r11_exact_stats.py`
   - `experiments/exp_r11_01_zero_cr_fact_forgetting/rdp_exact_core.py`
   - `experiments/exp_r11_01_zero_cr_fact_forgetting/run_exp_r11_01.py`
   - `experiments/exp_r11_02_spatial_corr_broadcast/bcast_exact_core.py`
   - `experiments/exp_r11_02_spatial_corr_broadcast/run_exp_r11_02.py`
   - **纯展示绘图脚本显式分离声明**：`scripts/plot_r11_diagnostic.py` 仅读取已锁定的 JSON/CSV 结果渲染组会诊断图，**不列入**核心求解器字节冻结清单（允许在视觉检查中微调图例与标注防重叠，严禁触碰任何实验输出数值）。
2. **`R10-F02..F18` 工程闭环核对**：
   - **跨实验零共享数据集**：`EXP-R11-01` 与 `EXP-R11-02` 分别使用 **4 套完全不相交、从未在 R1–R10 使用过的全新外部公开数据集**（且全部赋予 `a+rX` 只读容器直接字节校验权限，闭环 `R10-F18`）。
   - **严格类型描述符与记录条数校验（`verify_manifest_descriptor_r11`）**、**`1e-12` 单纯形与跨数组守恒交叉校验（`validate_frozen_schema_r11`）**、**全端点 100% 唯一整数种子台账（`verify_seed_ledger_r11`）**、**动态无截断大整数精确加权符号翻转检验（`exact_weighted_signflip_test_r11(..., cap=None, forbid_capping=True)`）** 与 **不可缩减固定族成员（`expected_family_experiment_ids = ("EXP-R11-01", "EXP-R11-02")`）Holm–Bonferroni 门禁（`enforce_r11_pre_holdout_gate`）** 均已在 `experiments/r11_exact_stats.py` 单元测试通过。
   - *注记（外部大文件代理流上限透明说明）*：阶段 2 核验 `HTTP 200` 的 `UCI ElectricityLoadDiagrams #321`（`261 MB` 动态分块压缩包，服务器不支持 HTTP `Range` 断点续传）受容器本地代理单连接约 `245–258 MB` 分块流上限截断；依据总指令第 4.6 节，改用同属官方 UCI 真实城市配电网多变电站实测数据集 **`UCI Power Consumption of Tetouan City (#849)`**（`52,416` 条 10 分钟级三座城市配电分区功率流，CRC32 与 SHA-256 完整核验）及 **`UCI Bike Sharing (#275)`**。

---

## 二、4 套全新外部公开数据源、精确描述符绑定与预锚定留出集封存摘要

所有 `*_confirm_holdout.json` 在 `--mode dev` 及阶段 5 `dev` 法医审计期间保持 **100% 零打开、零读取、零哈希触碰**；仅当某项实验在 `--mode dev` 同时通过全部 5 项预注册门禁（`G1..G5`）、通过家族级单侧 $\alpha = 0.025$ Holm–Bonferroni 校正、经阶段 5 独立只读审计签发许可且工作树 100% 干净提交锁仓后，方可单次解封对应留出集。

| 实验归属 | 数据集标识与官方来源 | 天然独立源单位与防泄漏隔离规则 | 精确绑定记录条数（`dev` / `confirm_holdout`） | `dev` 清单 SHA-256 / 预锚定 `confirm_holdout` SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `EXP-R11-01` 主数据集 (`spoken_arabic195_rdp`) | `DS-EXT-UCI-SPOKEN-ARABIC-195` (`UCI Spoken Arabic Digit #195`, CC-BY-4.0) | **独立母语说话人**（共 `88` 人，零跨组重合）：官方 `Train` 66 人按性别分层 `PCG64(1101195)` 切分为 `fit_cal` `32` 人（16男+16女）与 `val` `34` 人（17男+17女）；官方 `Test` 独立 `22` 人（11男+11女）封存为 `confirm_holdout`；固定取数字 `0,1,2,3`（每人 40 条） | `n_fit_cal = 1280` (`32` 人)<br>`n_val = 1360` (`34` 人)<br>`n_confirm_holdout = 880` (`22` 人) | `dev`: `29f16102fae59fa83285dc8dcb046f0021711a48c18dcc9bc3eb6c4034975c95`<br>`holdout`: `b46b9bc3a5e1650ec3de3d8320c61be701e3b8958de1e1dbc278408a34c7242c` |
| `EXP-R11-01` 跨域伴随集 (`bikesharing275_rdp`) | `DS-EXT-UCI-BIKE-SHARING-275` (`UCI Bike Sharing #275`, CC-BY-4.0) | **双向 `>= 8` 整日（`>= 192` 小时）清空保护带隔离的完整 24 小时日块 / 周簇**：两年按 8 个对称 91 天季度宏周期（`35d fit_cal + 7d guard + 28d val + 7d guard + 7d holdout + 7d guard`）提取完整 24h 日，每日 4 个不重叠 6h 时段 $F\in\{0,1,2,3\}$ | `n_fit_cal = 992` (`248` 整日)<br>`n_val = 804` (`201` 整日)<br>`n_confirm_holdout = 216` (`54` 整日) | `dev`: `fe919da64cda670ecc4ec3976e411d4328f41a0ef1d62db69713ad48c8d29d28`<br>`holdout`: `4d0f771d25643c0154217e499a79cffc5ff645c4dec9a00592a60fba4ae682b4` |
| `EXP-R11-02` 主数据集 (`tetouan849_bcast`) | `DS-EXT-UCI-TETOUAN-POWER-849` (`UCI Tetouan City Power #849`, CC-BY-4.0) | **双向 `168` 小时（`7` 整日）清空保护带隔离的城市双配电分区（`Zone 1` + `Zone 2`）1 小时调度块**（同时按 `84` 个 24h 日簇与 `12` 个 7d 周簇双重聚类检验）：364 整日按 4 个对称 91 天季度切分，严格块内 `h -> h+1` 预测转移 | `n_fit = 2012`<br>`n_cal = 1340`<br>`n_val = 2012` (`84` 日簇 / `12` 周簇)<br>`n_confirm_holdout = 668` (`28` 日簇) | `dev`: `c20b68083a373bc0d231b34602a98a496fa7ced5366e1940d7d4e516a3b3807b`<br>`holdout`: `fef9a8f8a75f7fadc84f343fc9429ca8ad7f5aced83a808ac4144f849b6e504f` |
| `EXP-R11-02` 跨域伴随集 (`mhealth319_bcast`) | `DS-EXT-UCI-MHEALTH-319` (`UCI MHEALTH #319`, CC-BY-4.0) | **独立人类受试者 + 异地无线传感器节点（左踝 IMU + 右腕 IMU，50Hz）**：`subject1..7` 为 `dev`（每个动作段内按 `1.0s` 不重叠窗做 `fit` — `100` 采样/`2.0s` 清空保护带 — `cal` — `100` 采样/`2.0s` 清空保护带 — `val` 块内 `w -> w+1` 转移）；完全未见受试者 `subject8..10` 封存为 `confirm_holdout` | `n_fit = 1472`<br>`n_cal = 1241`<br>`n_val = 1462` (`7` 名受试者)<br>`n_confirm_holdout = 1975` (`3` 名独立受试者) | `dev`: `f207ba55b881f796ee4f6e5723c464d655f0a96a3461c8ebbe33e320072ec8ec`<br>`holdout`: `08f7b568ac7d23cdfec8e75df5c24c3a8f1bd7f498f8cc7f0bd18ad4c4d37245` |

---

## 三、`EXP-R11-01` 零自由度技术规格（有限消息桶零共享随机性完美感知下的高危事实遗忘）

1. **属性冻结规则（零事后调参）**：
   - 四态细节 $F \in \{0,1,2,3\}$：`spoken_arabic195_rdp` 为原始口语数字 `digit_f in {0,1,2,3}`；`bikesharing275_rdp` 为自然 6 小时时段 `diurnal_slot_f in {0,1,2,3}`。
   - 稀有二元超限事实 $S \in \{0,1\}$：仅在 `fit_cal` 集合上计算连续物理量 $v$（`spoken_arabic195_rdp` 为语音 MFCC 帧长 `frame_length`；`bikesharing275_rdp` 为 6 小时总需求量 `demand_6h_cnt`）在候选唯一取值 $u \in \mathrm{unique}(v_{\mathrm{fit\_cal}})$ 下的超出率 $q(u) = \Pr_{\mathrm{fit\_cal}}(v > u)$，选取唯一门限 $\theta_{85}^{\mathrm{fit\_cal}} = \arg\min_{u \in \mathrm{unique}(v_{\mathrm{fit\_cal}})} (|q(u) - 0.15|, u)$，并永久冻结定义 $S = \mathbf{1}\{v > \theta_{85}^{\mathrm{fit\_cal}}\}$。**严禁在 `val` 或 `confirm_holdout` 上重设门限，严禁将人工打乱 $(S,F)$ 的独立化数据用于主门禁判定**（人工独立边缘乘积分布 $P_S \otimes P_F$ 仅作为单独标注的机制诊断对照输出）。
   - 加权汉明失真权重固定为精确有理数 **$\lambda = \frac{6}{5} = 1.2$**，消息桶预算固定为 **$K = 2$（`1 bit`）与 $K = 4$（`2 bits`）**，近最优稳定性容差固定为 **$\epsilon_{\mathrm{near}} = \frac{5}{1000} = 0.005$**。
2. **全部 7 类同场竞技方法（`rdp_exact_core.py`）**：
   - `C1_Exact_Deterministic_All2795`：精确 `Fraction` 穷举全部非空无标签划分（$K=2$ 共 `128` 种，$K=4$ 共 `2,795` 种），输出全体并列全局最优解集 $\mathcal{C}_K^\star$ 的最坏保守事实退化幅度 $T_{\mathrm{fact}} = \min_{C\in\mathcal{C}_4^\star} e_S(C) - \max_{C\in\mathcal{C}_2^\star} e_S(C)$ 及召回损失 $T_{\mathrm{recall}} = \min_{C\in\mathcal{C}_2^\star} \mathrm{Recall}(C) - \max_{C\in\mathcal{C}_4^\star} \mathrm{Recall}(C)$；
   - `C2_Private_Randomized_Convex_Certificate`：由透视凸性归约定理核验任意私有随机化编解码器在 `0-TV` 与 $R_c=0$ 下无法低于 $D_K^\star$ 或突破最优极点凸包；
   - `C3_Fact_Locked_ZeroError_Opt`：事实纯净化（$e_S=0$）约束下的精确全局最优分割，计算事实保护代价 $T_{\mathrm{lock}} = D_{4,\mathrm{lock}}^\star - D_4^\star$；
   - `C4_NearOptimal_Tolerance_0p005`：$D(C) \le D_4^\star + 0.005$ 近最优集合内的最小事实错误下界；
   - `C5_OneShot_Shared_Randomness_LP`：单次共享随机种子（$R_c>0$，固定消息数 $K\in\{2,4\}$）在全部 $8^8$ 确定性映射（`|\mathrm{Im}(g)|\le K`）上的精确列生成与拉格朗日对偶定价线性规划（强制校验对偶间隙 $\le 10^{-11}$）；
   - `C6_Unconstrained_NoPerception_Opt`：去除输出分布保持约束（`TV` 不受限）的精确有理数最优矢量量化（穷举全部 `36` / `162` 个码字子集）；
   - `C7_Asymptotic_Shannon_RDP_Coupling`：渐近互信息率约束 $I(X;\hat X)\le R\in\{1.0, 2.0\}$ 且 $P_{\hat X}=P_X$（$R_c=\infty$）的精确对数域 Sinkhorn + 单调二分 KKT 求解器（边缘 $L_1$ 误差 $\le 10^{-11}$）。
3. **双轨评测与唯一整数种子台账（`REGISTERED_SEEDS_R11_01`）**：
   - **轨道 A（有限总体精确机制检验）**：对评估划分的真实经验八状态计数精确求解 `C1..C7`，并进行独立源簇（`34` 名说话人 / 日期周簇，`B = 2,000` 次）重抽样，每次重新运行完整 `2,795` 分割精确寻优计算 $T_{\mathrm{fact}}$ 的单侧 95% 置信下界（`p5`）与留一簇（Leave-One-Cluster-Out）最坏最小值；
   - **轨道 B（可部署冻结码本泛化检验 `fit_cal -> eval`）**：仅在 `fit_cal` 上选出规范最优 `1-bit` 与 `2-bit` 分割及桶内解码后验，零微调部署至评估集每条样本（同时输出精确条件解析期望损失与固定种子私有重采样逐样本实现日志 CSV），对每个独立源簇的配对事实错误恶化量 $\Delta e_{S,c}^{\mathrm{deploy}} = e_{S,c}^{\mathrm{deploy}}(K=4) - e_{S,c}^{\mathrm{deploy}}(K=2)$ 执行 `exact_weighted_signflip_test_r11(..., delta=0.05, scale_factor=10000, cap=None, forbid_capping=True)`（主家族 Holm 单侧检验 $p$ 值来源！）。
   - **唯一整数种子台账**：`{"arabic_boot_dev": 110101, "arabic_mc_dev": 110102, "bike_boot_dev": 110103, "bike_mc_dev": 110104, "arabic_boot_holdout": 110105, "arabic_mc_holdout": 110106, "bike_boot_holdout": 110107, "bike_mc_holdout": 110108}`。
4. **预注册五重硬门禁（`G1..G5`，任一不满足则 `holdout_eligible = False`）**：
   - `G1_theoretical_three_regime_benchmark`：标准稀有事实基准（`[85,85,85,85,15,15,15,15], \lambda=6/5`）精确复现 $R_c=0$ 下 $T_{\mathrm{fact}}=+25.5\text{ pp}$、$T_{\mathrm{recall}}=+85.0\text{ pp}$、$T_{\mathrm{lock}}=0.019$，$R_c>0$ 单次共享随机性下 `1 -> 2 bit` 事实退化归零（`|e_{S,4}-e_{S,2}| <= 1e-9`），且 $R_c=\infty$ 香农耦合下 $e_S(2.0) < e_S(1.0)$；
   - `G2_primary_finite_pop_unshuffled_reversal`：主数据集 `spoken_arabic195_rdp` 真实未打乱 `val` 满足 $T_{\mathrm{fact}} \ge 10.0\text{ pp}$、$T_{\mathrm{recall}} \ge 30.0\text{ pp}$、$T_{\mathrm{lock}} \ge 0.010$、近最优容差 `0.005` 下退化仍 $\ge 5.0\text{ pp}$，且说话人簇重抽样单侧 95% 下界 `T_fact_boot_p05_pp > 0.0`；
   - `G3_primary_deployable_frozen_generalization`：主数据集冻结部署满足 $\Delta e_S^{\mathrm{deploy}} \ge 10.0\text{ pp}$、$D^{\mathrm{deploy}}(K=4) < D^{\mathrm{deploy}}(K=2)$，且 `34` 名说话人关于 `delta = 0.05`（`+5.0 pp`）的无截断精确加权符号翻转单侧 $p < 0.025$；
   - `G4_shared_randomness_and_noperception_ablation`：主数据集 `val` 上开放单次共享随机性（`C5`）与去除 `0-TV` 感知约束（`C6`）均将 `1 -> 2 bit` 事实错误恶化幅度削减至少 `50%`；
   - `G5_cross_domain_companion_consistency`：跨域伴随集 `bikesharing275_rdp` 真实未打乱 `val` 同样满足 $T_{\mathrm{fact}} \ge 5.0\text{ pp}$ 且周簇重抽样单侧 95% 下界 `> 0.0`（若因天然昼夜需求与时段相关性过强导致 $T_{\mathrm{fact}} < 5.0\text{ pp}$，则诚实判定 `G5 = False`，收窄主张适用边界为弱相关多属性源并保持全部留出集永久封存）。

---

## 四、`EXP-R11-02` 零自由度技术规格（等边缘送达率下广播空间相关性的团队协同决策价值）

1. **物理事件定义与三阶段因果校准流程（严格对齐阶段 3 盲审第 3.2 节）**：
   - 在 `tetouan849_bcast`（双城市配电分区 `Zone 1` 与 `Zone 2` 下一小时联合高负荷削峰调度）与 `mhealth319_bcast`（左踝 IMU 与右腕 IMU 下一秒双肢体联合高动态协同动作）上采用完全统一的零自由度三阶段流程：
     1. **`fit` 阶段**：仅用 `fit` 样本估计两路物理量的均值与标准差 $(\mu_1,\sigma_1), (\mu_2,\sigma_2)$，标准化当前时刻与下一时刻两路读数 $z_1, z_2$，记当前和分数 $s_i = z_{1,\mathrm{curr}}(i) + z_{2,\mathrm{curr}}(i)$、下一时刻真实和 $s_i^+ = z_{1,\mathrm{next}}(i) + z_{2,\mathrm{next}}(i)$；以 `fit` 上 $s^+$ 的第 `80` 百分位数（`np.quantile(s_next_fit, 0.80)`）永久冻结联合协同事件阈值 $\theta_{80}^{\mathrm{fit}}$，定义真实二元协同事件 $Y_i = \mathbf{1}\{s_i^+ > \theta_{80}^{\mathrm{fit}}\}$，并用 `fit` 上 $s_{\mathrm{curr}}$ 的 `9` 个等分位内切点（十分位 `10%-90%`）永久冻结 `10` 个等宽百分位预测分箱 `b in {0..9}`；
     2. **`cal` 阶段**：仅在 `cal` 样本上统计 10 个预测分箱的经验事件后验 $\hat r_b = \Pr_{\mathrm{cal}}(Y=1\mid b)$，并一次性冻结全部 10 种单槽与双槽对比策略（`B0..B7, M1..M2, TwoSlot_OR, TwoSlot_2PC`）；
     3. **`val`（或单次授权后的 `confirm_holdout`）阶段**：完全冻结评估每条样本上的解析信道积分真实实现收益（消除信道蒙特卡洛方差，同时对比模型预测 Jensen 间隙 $\widehat{\Delta V}_{\mathrm{model}}$ 审计校准误差）。
2. **冻结信道与收益参数**：
   - 主实验（单槽硬截止期）：固定单节点边缘送达率 **$p = \frac{4}{5} = 0.80$**（低相关与高相关环境边缘送达率 100% 相同！），低空间相关环境 **$\rho_L = 0$**（$p_{11}=0.64, p_{\mathrm{asym}}=0.32, \tau_L^\star = 7/6 \approx 1.1667$），高空间相关环境 **$\rho_H = \frac{3}{4} = 0.75$**（$p_{11}=0.76, p_{\mathrm{asym}}=0.08, \tau_H^\star = 29/57 \approx 0.5088$），等先验切换 **$\pi_L = \pi_H = \frac{1}{2}$**；协同成功收益 **$B = 1.0$**，虚警代价 **$c_{\mathrm{fa}} = 0.5$**，单边异步动作错配代价 **$c_{\mathrm{mis}} = 2.5$**（混合静态理论门限 $\tau_0^\star = 17/21 \approx 0.8095$）。
   - 两项强制机制边界检查：① **温和单边惩罚内点检验 $c_{\mathrm{mis}} = 1.5$**（此时 $\tau_L^\star = 47/48 \approx 0.9792 < 1,\ \tau_H^\star = 17/38 \approx 0.4474 < 1$，检验非全静默政权下是否仍有正收益）；② **双槽截止期放宽反证实验**（对比两轮重复广播 `TwoSlot_OR` 与带无损 ACK 的两阶段提交 `TwoSlot_2PC`）。
3. **唯一整数种子台账（`REGISTERED_SEEDS_R11_02`）**：
   - `{"tetouan_cal_shuf_dev": 110201, "tetouan_eval_shuf_dev": 110202, "tetouan_boot_dev": 110203, "mhealth_cal_shuf_dev": 110204, "mhealth_eval_shuf_dev": 110205, "mhealth_boot_dev": 110206, "tetouan_cmis15_shuf_dev": 110207, "tetouan_eval_shuf_holdout": 110208, "tetouan_boot_holdout": 110209, "mhealth_eval_shuf_holdout": 110210, "mhealth_boot_holdout": 110211}`。
4. **预注册五重硬门禁（`G1..G5`，主家族 Holm 单侧检验 $p$ 值取自 `tetouan849_bcast` 84 日簇关于 `delta = 0.005` 的无截断精确加权符号翻转检验）**：
   - `G1_exact_analytical_dominance_and_jensen_verify`：精确有理数核验高可靠独立广播（$0.80/0.64$）相对低可靠全相关广播（$0.60/0.60$）的协同价值反转、等边缘 $p=0.80$ 门限公式及均匀后验下 1 槽（`0.049724`）至 2 槽重复（`< 0.005`）衰减；
   - `G2_primary_tetouan_gain_over_deadliest_blind_lut`：`tetouan849_bcast` `val` 上 `M1_Adaptive_Analytical` 相对最强无相关性基线 `max(B0, B1, B2, B3_Calibrated_Posterior_LUT)` 的真实实现净收益 $\widehat{\Delta V}_{\mathrm{tetouan}} \ge 0.015$（`1.5% B` SESOI），且与完整条件经验表 `M2` 偏差 `<= 0.010`；
   - `G3_primary_cluster_significance_both_day_and_week`：`tetouan849_bcast` `val` 上 `M1 - B3` 在 `84` 个 24h 日簇上关于 `delta = 0.005` 的无截断精确加权符号翻转单侧 $p < 0.025$，**且**在 `12` 个 7d 周簇上关于 `delta = 0.0` 的无截断精确加权符号翻转单侧 $p < 0.025$；
   - `G4_shuffled_recalibrated_null_and_twoslot_collapse`：`tetouan849_bcast` `val` 上 ① 打乱相关性标签后重校准的 `B7_Shuffled_Recalibrated_LUT` 退回无 CSI 基线（`|\widehat{V}_{B7} - \widehat{V}_{B3}| <= 0.005` 且 $\widehat{V}_{M1} - \widehat{V}_{B7} \ge 0.015$），② 双槽重复广播 `TwoSlot_OR` 下相关性信息价值衰减至 $\widehat{\Delta V}_{\mathrm{2slot,OR}} < 0.005$；
   - `G5_companion_mhealth_and_interior_penalty_survival`：跨域可穿戴无线双节点伴随集 `mhealth319_bcast` `val`（`7` 名受试者、`1,462` 窗口）上 `M1 - max(B0..B3)` 真实实现净收益 $\ge 0.015$ 且受试者级关于 `delta = 0.005` 的无截断精确加权符号翻转单侧 $p < 0.025$，同时主数据集在温和惩罚 $c_{\mathrm{mis}}=1.5$ 内点门限下仍保持 $\widehat{\Delta V}_{c_{\mathrm{mis}}=1.5} > 0.005$。
