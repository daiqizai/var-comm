# 第六轮（第二周期第二轮：跨学科机制迁移）阶段 4 预注册实验协议（`R6_S4_PREREGISTERED_PROTOCOL.md`）

- **协议锁定原则（根治第五轮阶段 5 法医审计 `F-01..07` 与 `2.2–2.3` 全部发现）**：
  1. **事前 Git 提交不可变锚定**：本协议、`rounds/round6/audits/R6_split_verification_report.json`（含两份 `*_confirm_holdout.json` 的事前 SHA-256 锚点）、`scripts/prepare_and_verify_r6_datasets.py`、`experiments/r6_exact_stats.py` 以及两份实验脚本 `run_exp_r6_01.py` / `run_exp_r6_02.py`，**必须在启动任何阶段 4 开发集运行前先行写入本地 Git 提交历史**。
  2. **文字与代码 100.0% 零偏差**：下文列出的每一个随机种子、清洗规则、分位数公式、分类器超参、平局破除规则、第一阶段熔断停止门与确认集冻结推理路径均与代码逐行严格一致，并完整采纳阶段 3 独立匿名盲审报告 `rounds/round6/reviews/R6_adversarial_review.md` 第三至五节的硬性规定。
  3. **留出集绝对物理隔离与 Git 可追踪冻结参数**：`--split dev` 全程仅读取 `*_dev.json` 清单，绝对不打开、统计或哈希任何 `*_confirm_holdout.json`；两项实验的冻结参数文件 `frozen_dev_params.json` 均为纯 JSON 文本并纳入 Git 跟踪（消除 `.gitignore` 忽略二进制 `.pt` 造成的完整性盲区）；`--split confirm_holdout` 强制使用不可被 `python -O` 剥离的 `RuntimeError` 校验 `--expected-holdout-manifest-sha256` 与 `R6_split_verification_report.json` 内预锚定指纹严格相等，且严禁在确认集上执行任何折重分、阈值重估或候选方案搜索。

---

## 一、统一统计推断与多重检验准则（两项实验共用，`experiments/r6_exact_stats.py`）

1. **天然物理独立源单位**：强制 `1 行 CSV = 1 个天然物理独立源单位`（`EXP-R6-01` 为 1 只实际测量的鲍鱼物理个体；`EXP-R6-02` 为 1 名独立人类说话人）。所有可解析积分的信道状态必须做 64 位浮点精确解析积分，严禁靠信道蒙特卡洛抽样虚增样本量。
2. **主效应方向与最小有意义改善阈值**：统一定义个体改善量 $d_i = L_i^{\mathrm{baseline}} - L_i^{\mathrm{proposed}}$；预注册最小有意义改善门槛为：
   - `EXP-R6-01`：$\delta_1 = 0.010$（六级有序等级均方误差 MSE）；
   - `EXP-R6-02`：$\delta_5 = 0.005$（分类错误率 + 显式等待时间代价的绝对风险）。
3. **配对/个体聚类 Bootstrap**：使用 `NumPy PCG64`（`EXP-R6-01` 种子 `631003`；`EXP-R6-02` 种子 `635003`），固定 `B = 10,000` 次有放回物理源重采样，采用 `method="linear"` 线性插值分位数计算双侧 `95% CI` 及单侧 `97.5%` 下置信限 $\operatorname{LCB}_{97.5\%}$（第 2.5 百分位），要求 $\operatorname{LCB}_{97.5\%}(\bar d) > \delta$。
4. **零下溢精确整数多项式加权符号翻转检验**：令 $z_i = d_i - \delta$，剔除严格 $z_i = 0$ 后记有效源数为 $n'$；整数权重定义为 $w_i = \min(100, \lceil S \cdot |z_i| \rceil)$（`EXP-R6-01` 取 $S=100$，`EXP-R6-02` 取 $S=1000$），观测正权和 $T_{\mathrm{obs}} = \sum_{z_i > 0} w_i$。使用 Python 任意精度大整数动态规划精确展开多项式 $P(t) = \prod_{i=1}^{n'}(1 + t^{w_i})$，以 `80` 位 `Decimal` 精度输出 52 位小数的精确单侧对数概率 $\log_{10} p_{\mathrm{exact}}$ 与 $\ln p_{\mathrm{exact}}$（彻底杜绝双精度浮点下溢为 `0.0`），并同步报告不加权精确二项符号检验。
5. **Bonferroni 家族显著性门槛（$M = 2$）**：两项实验各自必须同时满足单侧 $p_{\mathrm{exact}} < 0.025$、$\operatorname{LCB}_{97.5\%}(\bar d) > \delta$ 及各实验全部机制与零效应对照红线。目标函数平局容差统一为 `1e-12`（容差内取编码向量/索引字典序最小者）。

---

## 二、`EXP-R6-01`：两两信道统计完全相同时，三阶联合到达结构驱动有序语义量化重组（`UCI Abalone #1`）

- **代码路径**：`experiments/EXP-R6-01-third-order-team-quantization/run_exp_r6_01.py`
- **数据源与清洗（`scripts/prepare_and_verify_r6_datasets.py`）**：
  - 官方 `UCI Abalone #1`（https://archive.ics.uci.edu/dataset/1/abalone ，原始 `abalone.data` 共 `4,177` 行 9 列）。按原文件行序解析 `Sex` 字符串与 8 列 `float64`，剔除非有限值或 `Length <= 0` / `Diameter <= 0` / `Whole_weight <= 0` 的记录，对 9 列完全相同的重复行仅保留首条，以 `abalone_row_XXXX` 为 `source_id`。
  - 使用 `PCG64(631001)` 一次性置换：前 $\lfloor 0.60 N\rfloor$ 条为 `train`，接下来 $\lfloor 0.20 N\rfloor$ 条为 `val`（合并存入 `datasets/manifests/uci_abalone1_dev.json`），其余为 `confirm_holdout`（封存于 `datasets/manifests/uci_abalone1_confirm_holdout.json`）。外部有效性限制声明：原始数据无采集批次 ID，采用一行一物理测量个体假设。
  - 节点物理观测隔离：主节点 $M$ 仅读取 `Length`；辅助节点 $A$ 仅读取 `Diameter`；辅助节点 $B$ 仅读取 `Whole_weight`。目标等级 $X \in \{1,\dots,6\}$ 由 `train` 集 `Length` 的上取整六分位顺序统计量 $q_j = L_{(\lceil j n_{\mathrm{train}} / 6 \rceil)}$（$j=1..5$）确定：$X = 1 + \sum_{j=1}^5 \mathbf 1\{L > q_j\}$。
- **信道与精确解析积分**：
  - 3 路联合到达分布 $P_s(m,a,b) = s/4$（若 $m+a+b$ 为奇数）或 $(1-s)/4$（若 $m+a+b$ 为偶数），一阶边缘恒为 `1/2`、任意两路二阶联合恒为 `1/4`。主实验取 $s_L = 0.05$ 与 $s_H = 0.95$ 等权（各 `0.5`），总预算 $b_M + b_A + b_B = 5\text{ bit}$（无反馈），对 8 种到达掩码精确解析积分。脚本内置有理数精确自检（核验 32 种二分划分、`3/23` 与 `3/19` 临界点及 `1/24` 理论净收益）。
- **第一阶段（有限 $6\times 6\times 6$ 空间全局精确枚举与强制熔断门）**：
  - 辅助节点 $A,B$ 先按各自 `train` 上取整六分位离散化为 6 级；利用受限增长序列（`RGS`：`0/1/2/3+` bit 分别有 `1 / 32 / 187 / 203` 种划分）完整枚举全部 21 种非负比特分配 $b_M+b_A+b_B=5$，接收端使用 `train` 条件均值（未见组合回退 `train` 总体均值）。
  - 在 `val` 上对比 5 类方案：① 连续主码 + 独立最优辅助 `(1,2,2)`；② 交错主码 + 独立最优辅助 `(1,2,2)`；③ 允许全部 21 种 5-bit 分配联合全局最优的固定方案 `S1_BestFixed_All5BitSplits`（**核心竞争基线**）；④ 固定共享辅助编码器、仅主节点在 $s_L, s_H$ 间换码的 `(1,2,2)` 全局最优方案 `S1_MainAdapt_FixedAux_122`（**主检验方案**）；⑤ 两信道分别联合全局最优的 `S1_FullAdapt_All5BitSplits`（适应上界）。
  - **第一阶段强制熔断停止门（`val`）**：若 ① `FullAdapt` 相对 `BestFixed_All5` 改善 `< 0.010`；② `MainAdapt_122` 相对 `BestFixed_All5` 改善 `< 0.010`；③ $s_L, s_H$ 下主节点规范化划分相同；④ `BestFixed_All5` 追平或优于 `MainAdapt_122`；⑤ 任一等级 `train` 个体 `< 100`，**立即在第一阶段熔断停止，严禁执行第二阶段且严禁申请解封留出集**！
- **第二阶段（仅当第一阶段全部 5 项熔断门通过时执行：原始连续辅助观测自由量化）**：
  - 取消辅助节点 6 级限制，直接在 `train` 全部互异原始测量值上优化量化标签（测试/验证新值按到最近 `train` 独特值的距离映射，等距取较小值）；以第一阶段最优解为第 0 个起点，加 `PCG64(631002)` 同一连续随机流生成的 31 个随机起点（共 32 个起点），按 `M -> A -> B` 交替更新经验风险最小标签与接收端条件均值（至多 100 轮，无标签变化或改善 `< 1e-10` 停止），以 `val` 风险选出最终编码器；并强制运行 $s_L = s_H = 0.50$ 零效应对照（要求 `|fixed - main_adapt| <= 1e-8`）。

---

## 三、`EXP-R6-02`：等均值相反记忆信道下的贝叶斯最优停时与置信度反转（`Google Speech Commands Full v0.02`）

- **代码路径**：`experiments/EXP-R6-02-markov-memory-optimal-stopping/run_exp_r6_02.py`
- **数据源、去重与跨轮说话人卫生隔离（`scripts/prepare_and_verify_r6_datasets.py`）**：
  - 官方完整版 `Google Speech Commands v0.02`（https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz ，校验 `MD5 = 6b74f3901214cb2c2934e98196829835`）。主任务固定为 `six`（0）vs `seven`（1）；负对照任务固定为 `right`（0）vs `left`（1）。
  - 仅保留 `16 kHz`、单声道、`16-bit PCM`、非空非全零有限波形（除以 `32768.0` 转 `float64`，`>16000` 点截前 `16000` 点，`<16000` 点仅右端补零，**严禁整句峰值归一化、静音裁剪或未来帧泄露**）；在同一 `(word, speaker_id)` 内按字节级 SHA-256 剔除重复文件（保留字典序首条）。
  - 按官方 `train` / `validation_list.txt` / `testing_list.txt` 划分并校验三组说话人零交集；同时依据总指令 4.2 节，在构建 `speech_commands_sc67_confirm_holdout.json` 时显式剔除曾在第 2/4 轮 `speech_commands_v002_dev.json` 评测过的 119 名说话人（全程不触碰 `speech_commands_v002_confirm_holdout.json`），确保第六轮确认集说话人 100% 从未在 R1–R5 任何实验中暴露且有效说话人数 $\ge 100$。
- **因果前缀特征与 `1,792` 方案发送端搜索空间**：
  - 固定因果前缀端点 $t_0 = 5333, t_1 = 10666, t_2 = 16000$；每个前缀仅取完全落入 `wav[:t_p]` 的周期型汉宁窗（窗长 `400`、步长 `160`、`n_fft = 512`、`center = False`），`40` 个三角梅尔频带（`20–7600 Hz`，对数地板 `1e-10`），逐带提取 `(mean, std, max)` 构成 `120` 维特征。
  - `train` 说话人按编号排序后用 `PCG64(635001)` 置换：前 `80%` 说话人（`train_fit`）拟合各前缀标准化器（`std < 1e-8` 置 `1`）及两类固定分类器——① `LogisticRegression(penalty="l2", C=1.0, max_iter=2000, tol=1e-8, solver="lbfgs")`；② `HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=635002)`；后 `20%` 说话人（`train_cal`）估计等频量化分界与对称 `+0.5` 伪计数平滑联合概率表 $P(Y, m_0, m_1, m_2)$（擦除状态 $S_1=0$ 单独边缘化，严禁与码字 `0` 混淆）。
  - 固定总预算 $B = 6\text{ bit}$（零反馈）：记忆盲基线遍历全部 `28` 种比特分配（含 `(6,0,0)` 完全前置）$\times 64$ 种分类器/量化组合 = **`1,792` 种发送端方案**；历史因果估计方案限制 $b_1 \ge 1, b_2 \ge 1$（`10 × 64 = 640` 种方案，严禁零比特时隙免费探测）。
- **区间信道解析积分、控制实验与验证集强制熔断门（`val`）**：
  - 隐藏信道区间持续 `8` 个连续任务（$j=0..7$，区间边界重置先验），等概率取 $\rho_+ = 0.9$ 或 $\rho_- = 0.1$，已观测 $2j$ 个转移中保持次数 $k \sim \operatorname{Binomial}(2j, \rho_Z)$ 全部精确解析积分，$\hat\rho_{j,k} = 0.1 + 0.8 \cdot \frac{9^{2k-2j}}{1 + 9^{2k-2j}}$；在等权代价网格 $\mathcal C = \{0.01, 0.02, \dots, 0.10\}$ 上先对同一说话人录音取平均，再计算说话人级配对收益 $d_i$（所有平局立即提交）。
  - 同步运行：① **末段重复信息对照**（第 2 段仅读取前 `10666` 点重训练与重选优，要求尾段新信息净贡献 $G_{\mathrm{tail}} = G_{\mathrm{full}} - G_{\mathrm{prefix\_only}} \ge 0.001$）；② **两项零效应对照**（每任务重置区间 $j\equiv 0$ 与双区间 $\rho_+=\rho_-=0.5$，要求相对记忆盲最大绝对差 `< 1e-10`）；③ **负对照词对 `right` vs `left`**。
  - **强制验证集熔断门**：若 `val` 上不满足 ① 允许方案最大 $0.2\mathbb E[\widehat\Delta] \ge 0.005$；② 理想区间策略优于最强记忆盲 $\ge 0.005$；③ 历史因果策略平均改善 $G_{\mathrm{full}} \ge 0.005$、$\operatorname{LCB}_{97.5\%} > 0.005$ 且 $p_{\mathrm{exact}} < 0.025$；④ 至少连续 3 个代价点平均改善 $\ge 0.005$；⑤ $G_{\mathrm{tail}} \ge 0.001$；⑥ 严格双向反转率 $\ge 5\%$；⑦ 有效说话人数 $\ge 100$；⑧ 两项零效应对照 `< 1e-10`，**立即判定未通过开发集门禁，严禁解封 `speech_commands_sc67_confirm_holdout.json`！**
