# 第二轮科研闭环一页中文组会摘要（跨领域机制迁移与语音/可穿戴/跨平台文本新模态）

- **轮次与执行时间戳**：第 2 轮（阶段 1–6 全闭环），`2026-12-28 00:28 (+08:00)`
- **工作分支与代码基线**：`explore/semcom-scientific-loop-20261227`（基于第一轮归档 `9a5bcdb47`）
- **决策分类汇总**：**继续深入 `0` 项 ｜ 缩小主张为方法论诊断 `2` 项（`EXP-R2-01` 多步接收滤波破坏无记忆更新插件预测、`EXP-R2-02` 离散布尔查表在不确定后验与有限折样本下的过拟合及连续后验尾部代价） ｜ 正式候选归档淘汰 `2/2` 项（连同盲审阶段直接淘汰 `4/6` 项） ｜ 留出集 `*_confirm_holdout.json` 状态：`SEALED_NOT_RUN`（100% 封存未打开）**

---

## 一、科学故事诊断（基于 `good-story` 证据边界校准）

- **最强故事**：第二轮主动跳出单张自然图像，在三个全新引入、严格按人类说话人/受试者/跨平台评论零交集锁定的公开权威基准（`Google Speech Commands v0.02`、`UCI HAPT-341 Raw 50Hz`、`UCI Sentiment-331`）上，检验从运筹库存理论、多描述布尔编码、分散式阈值校准、机器教学和神经符号计数迁移而来的 12 项机制。经 5 篇原文全文核查、盲态反方对 $256^2=65,536$ 对布尔编码器的完整穷举，以及阶段 5 独立审查员对 **569 个统计字段**的机器精度复算（最大误差 $\le 2.84\times 10^{-14}$），全部候选均未取得留出集确认资格，但揭示了两条在第一轮凹性定律之外同样致命的信道自适应陷阱：**①“显著信道交互 $\neq$ 决策翻转”定律**——即便一阶马尔可夫转移完全相同的两个高阶突发信道对预测特征产生 $100\%$ 同向显著的交互差（$\Delta_A-\Delta_B=+0.00438$，`95% CI [+0.00327, +0.00539]`），只要当前状态在低比特下已逼近量化饱和，带局部高频新息的固定配比便在双信道一致占优，令信道自适应净收益精确归零（$V_{\mathrm{adapt}}=0\%$）；**②“多步接收状态击穿无记忆更新分解，以及上游分类失准诱发连续量化重尾风险”定律**——只要接收端运行跨包多步滤波（如 `AR(4)`），单包更新奖励理论便因忽略历史包间隔链式耦合而出现符号级误判（预测 `-0.00191` vs 实测 `+0.00438`）；而先做硬判决再做 65,536 布尔查表不仅丢失后验置信裕度且在有限样本折间过拟合（语音 $V_H=-0.25\text{ pp}$），改用连续后验四选一虽在均值上胜出，却在上游分类器高置信误判时付出高达 `-14.19` 至 `-24.52 pp` 的最差 10% 尾部退化。
- **这个故事为什么成立**：本轮没有用放宽红线或事后挑选指标去包装“跨模态首胜”，而是让盲态反方穷举出代数反例先砍掉伪唯一性定理，再让真实受试者运动流与语音/文本分类器后验直接碰撞最强接收端外推基线（`B8_0_AgeAR4`）与 65,536 全空间硬查表，并由独立法医审查员把每一处统计分母耦合与跨折词表边界全部摊开在阳光下。
- **故事主线**：第一轮光滑视觉凹性使均摊策略通杀 $\rightarrow$ 第二轮转向连续惯性传感、真实人类语音与三域文本的跨学科机制 $\rightarrow$ 盲审用 65,536 全空间穷举证伪“低相关唯一重复多数、高相关必出单任务专家”结构神话 $\rightarrow$ 真实可穿戴流证明高阶丢包交互真实存在但被一致占优表示吞没（$V_{\mathrm{adapt}}=0$），且接收端 `AR(4)` 连续历史仅占 $12.6\%$ 击穿静态年龄插件公式 $\rightarrow$ 真实语音与文本证明 65,536 硬查表跨折失稳、连续后验均值改善伴随剧烈尾部风险 $\rightarrow$ 第三轮必须转向单个天然独立源上的**非凹决策悬崖与理性贝叶斯反常区域**。
- **证据地图**：
  1. *核心主张 1*：一阶转移完全相等（$P(1\mid 0)=P(1\mid 1)=0.5$）的高阶丢包分布确实改变 2 步预测新息的边际收益，但不自动产生比特配比翻转 $\rightarrow$ *证据*：`EXP-R2-01`（`N=15` 名独立受试者，31 段 50 Hz 连续序列，每包严格 48 bit）实测 $\Delta_A-\Delta_B=+0.00438$（`95% CI [+0.00327, +0.00539]`），但 5 折全部选出 `Split_5_3`（$\mathcal{C}_A$ 改善 `+2.00%`，$\mathcal{C}_B$ 改善 `+0.41%`），$V_{\mathrm{adapt}}=0.00\%$ $\rightarrow$ *限制*：仅覆盖 10 Hz 包率、48 bit 标量量化与 6 轴人体日常动作。
  2. *核心主张 2*：当接收端维护跨包多步状态（`AR(4)`）时，基于静态历史混合假定的单包年龄收益曲线不能预测随机丢包轨迹下的真实交互方向 $\rightarrow$ *证据*：独立审查员重放 6,200 条轨迹（543 万丢包时隙）证实完整四包连续 `AR(4)` 仅占 `12.60%`（理论 $(1/2)^3=12.5\%$，远低于静态假定的 `50%`），且 $\mathcal{C}_B$ 实际间隔分布在 `{1,2,4}` 而非 `gap=3`，导致理论预测 `-0.00191` 与实测 `+0.00438` 异号（误差 `143.5%`） $\rightarrow$ *限制*：若接收端退化为严格单包无记忆解码，更新奖励分解仍精确成立。
  3. *核心主张 3*：并行相关擦除链路（各 `1 bit`）在真实分类器输出上，65,536 硬判决查表未能稳定跑赢固定编码（未过 `02-K1`），连续后验四选一虽带来均值下降却伴随显著最差 10% 尾部风险 $\rightarrow$ *证据*：`EXP-R2-02` 语音 $V_H=-0.25\text{ pp}$（`CI [-0.96, +0.42]`）、文本 $V_H=+0.59\text{ pp}$（`CI [-0.17, +1.41]` 跨零）；连续相对硬查表平均改善 `+1.21 / +1.36 pp`，但最差 10% `CVaR10` 为 `-14.19 / -24.52 pp` $\rightarrow$ *限制*：阶段 5 法医审计查明语音三元组拼接存在说话人跨行复用（按 6 个不共享说话人连通分量重抽样后 `Cont - Hard` 敏感性区间扩宽至 `[-0.43, +3.05] pp`），文本在五折外预筛 1,200 词表存在约 `12.5%` 词项跨折信息暴露，故不作确认性定论。
- **薄弱点（审稿人最严厉质疑）**：① `EXP-R2-02` 为凑齐三任务结构对不同说话人语音和不同评论做了人工三元组拼接，破坏了“一行 CSV = 一个天然物理源”的统计纯粹性，且文本词表未严格折内重建；② 两项实验均尚未补齐 `frozen_dev_params.json` 与 `common_stats.py` 写入摘要时刻的 SHA-256 绑定（阶段 5 审计判定 `P1` 未完全闭环）。上述两点已全部列为第三轮阶段 4 的强制准入红线。

---

## 二、原有判断、意外现象、竞争解释、判别证据与适用边界

| 维度 | `EXP-R2-01`（高阶丢包持续性与易腐预测载荷，`UCI HAPT-341`） | `EXP-R2-02`（相关擦除双链路风险权衡，语音 + 三域文本） | 阶段 3 盲审直接证伪的 4 项跨领域提案（`#2, #3, #4, #5`） |
| :--- | :--- | :--- | :--- |
| **原有判断** | $\mathcal{C}_A$（$L\in\{0,2\}$）下预测载荷显著占优，$\mathcal{C}_B$（$L\in\{0,1,3\}$）下因 $L=3$ 超出保质期应翻转为 `48+0` bit 当前状态 + `AgeAR4` 占优，且 $(\hat d_2-\hat d_3)/8$ 可先验预测交互差 | 并行双链路同时到达率 $q$ 从 $0.05\to 0.45$ 时，65,536 硬判决查表可稳定实现 $V_{\mathrm{adapt}}\ge 0.50\text{ pp}$ 及 $S\uparrow, J\downarrow$ 反向折点，连续后验四选一进一步提升 | `#2` 异质阈值 1-bit 对称破缺需学习算法；`#3` 随机中断程序教学先发弱反例胜出；`#4` 沉默负对数似然具理论新颖性；`#5` 结构化事实需神经符号 WMC |
| **意外现象** | 交互项 $\Delta_A-\Delta_B=+0.00438$ 在受试者上 **100% 正向显著**（`CVaR10_low = +0.00026 > 0`），但 `Split_5_3` 在 $\mathcal{C}_B$ 依然微胜 `AgeAR4`（`0.2809` vs `0.2820`），导致 **$V_{\mathrm{adapt}}=0\%$**；且静态年龄理论预测 `-0.00191` **符号完全相反**！ | 盲审先发现 $q<0.25$ 存在 **64 对**并列全局最优（含非重复正交多数），$q>0.25$ 存在 **1,056 对**并列最优（其中 **576 对**呈 `(7,7)` 对称无任何单任务专家！）；实测语音硬查表 $V_H=-0.25\text{ pp}$ 反不如固定反例 `Sym-(7,7,4)`，文本硬查表 CI 跨零 | `#2` 仅需枚举 $\{0.5-d, 0.5, 0.5+d\}$ 三个切点即达全局最优；`#3` 接收端改用理性 MAP 解码后翻转彻底消失且不如 3-bit 直接发程序编号；`#4` 核心公式已被 `arXiv:2401.17999` 覆盖；`#5` 被区间上下界传播 + Top-3 投票平凡追平 |
| **竞争解释** | **解释 A**：高阶丢包对预测特征无影响；**解释 B（实证成立）**：高阶丢包交互真实存在，但 5 bit/轴对当前 IMU 已近饱和而 50 Hz 子帧微轨迹新息是 10 Hz 接收端 `AgeAR4` 无法观测的正交信息，造成固定 `5+3` 一致占优；且 `AR(4)` 跨 3 个更新周期记忆打破了单周期更新分解 | **解释 A**：链路相关性对多任务编码无影响（被 Shuffle 对照 `+1.09` 至 `+3.04 pp` 排除）；**解释 B（实证成立）**：硬判决在信道编码前抹除了后验置信裕度 $|p_i-0.5|$，而 65,536 离散表在小样本训练折上方差过大；连续四选一虽找回裕度，却对上游高置信错判极其脆弱 | 多数所谓“跨学科新机制”在换上**理性贝叶斯 MAP 接收端**、**零学习有限阈值枚举**或**直接发紧凑符号索引**后即告瓦解 |
| **判别证据** | `rounds/round2/experiments/EXP-R2-01/summary_dev.json` 与 `R2_S5_independent_audit_dev.md` 第 3.2–3.6 节（含 543 万丢包时隙接收历史分布表） | `rounds/round2/experiments/EXP-R2-02/summary_dev.json`、`R2_adversarial_review.md` 第六节 65,536 穷举表及 `R2_S5_independent_audit_dev.md` 第 4–7 节 | `rounds/round2/reviews/R2_adversarial_review.md` 第二至五节精确闭式反例与文献对照 `R2_dedup_and_literature_matrix.md` |
| **适用边界** | 在平滑均方误差（MSE）且本地高频传感含跨采样新息的遥测流中，改变丢包高阶矩不足以迫使最优比特分配翻转 | 仅凭固定边际到达率下的链路相关性 $q$ 调整 1-bit 布尔摘要收益微弱且折间不稳；严禁恢复已被证伪的编码器结构唯一性主张 | 严禁在第三轮通过“限制接收端做次优随机抽样（而非理性 MAP）”来制造人为反例 |

---

## 三、最强反例、数据覆盖审计、最有解释力的一张图与资源账本

1. **本轮最强反例（两个必须写进组会备忘录的硬反例）**：
   - **代数反例（推翻多任务相关性唯一分化直觉）**：在 3 个独立二元任务、双擦除链路 $(0.5, 0.5, q)$ 上，高相关区（$q>0.25$）并非必须分化出“1 个综合摘要 + 1 个单任务专家”——盲审穷举发现 **576 对**形如 $f=\mathbf{1}\{(0,0,0),(0,0,1),(0,1,0)\},\ g=\mathbf{1}\{(0,0,0),(0,0,1),(1,0,0)\}$ 的对称编码器（单链路错误完全对称 `(7,7)`、联合错误 `4`）达到一模一样的全局最小风险 $\frac{7+2q}{8}$；而在真实语音 `Speech Commands v0.02`（0 dB 噪声）上，这个零参数固定对称反例 `Sym-(7,7,4)` 在 $q=0.05/0.45$ 等权平均错误率（`41.04%`）上直接击败了 `65,536` 自适应硬查表（`41.56%`）！
   - **随机过程反例（推翻单包更新奖励年龄插件直觉）**：$\mathcal{C}_A$ 与 $\mathcal{C}_B$ 的理论丢包率（`50%`）、非空突发均值（`2`）与一阶转移（$P(1\mid 0)=P(1\mid 1)=0.5$）完全相等，但一旦接收端使用四包连续 `AR(4)` 外推，接收端处于完整 `AR(4)` 状态的真实稳态比例仅为 $(1/2)^3=12.5\%$，使得单包静态年龄曲线预测出的交互符号与真实轨迹重放完全相反（`-0.00191` vs `+0.00438`）。
2. **数据覆盖与未覆盖范围（对照 `DATASETS.csv` 与 `R2_split_verification_report.json`）**：
   - **本轮已覆盖（零污染新公开模态）**：① 真实人类口语指令音频 `Google Speech Commands v0.02`（`dev` 115 名实际参评说话人 / 1,116 条语音，`0 dB` 加性高斯白噪声，外折间说话人交集 = `0`）；② 真实连续可穿戴惯性流 `UCI HAPT-341 Raw 50Hz`（`dev` 15 名独立受试者 / 31 段连续 6 轴序列，外折受试者交集 = `0`）；③ 跨平台真实评论 `UCI Sentiment-331`（`dev` 493 组全文去重 `(IMDb, Amazon, Yelp)` 三元组）。**三个数据集的 `confirm_holdout`（120 名说话人、15 名受试者、493 组评论）均保持 `0` 次读取、100% 物理封存。**
   - **未覆盖范围与本轮暴露的数据缺陷**：① 语音基准中加性白噪声与等宽频带并非真实环境背景录音与标准梅尔滤波器，且三元组拼接导致同一说话人在折内跨行出现；② 文本基准尚未在折内完全独立重建 TF-IDF 词表；③ 仍缺少**单个天然对象自带多异质视图或自带官方非对称错误代价悬崖**的公开基准（将在第三轮主动引入如 `UCI Multiple Features #72` 六视图手写数字、`UCI Electrical Grid Stability #471` 电网李雅普诺夫稳定悬崖或 `Statlog German Credit #144` 官方 `[1:5]` 非对称代价数据）。
3. **最有解释力的一张图**：
   - 矢量 PDF 与高清 PNG：`rounds/round2/reports/fig_r2_diagnostic_mechanism.pdf` / `rounds/round2/reports/fig_r2_diagnostic_mechanism.png`（由 `scripts/plot_r2_diagnostic_figure.py` 直接读取原始摘要 JSON 生成，经视觉检查无任何文字重叠；四联图完整呈现：① `EXP-R2-01` 显著交互下的一致占优归零；② 543 万丢包时隙揭示的 `12.6%` `AR(4)` 历史失配；③ `EXP-R2-02` 代数反例曲线压制自适应硬查表；④ 均值改善与最差 10% `CVaR10` 尾部退化对比）。
4. **实际资源消耗账本**：
   - **GPU 消耗**：**`0.00` GPU 小时**（两轮累计仍为 **`0.22` / `6.00` GPU 小时**，剩余 `5.78` GPU 小时）。
   - **CPU 与 Codex 审计消耗**：阶段 1 四路盲提案约 `23` 分钟并发墙钟；阶段 2 文献检索与 5 篇 PDF 全文核查约 `4` 分钟；阶段 3 盲审穷举约 `7.7` 分钟；阶段 4 向量化实验全套运行仅 **`1 分 24 秒`**（`EXP-R2-01` `45.8s`，`EXP-R2-02` `7.1s`）；阶段 5 独立审查员 569 字段机器精度复算与法医审查 `8 分 21 秒`。根分区 `/` 新增写入 `0 MB`。

---

## 四、可复现命令、原始产物路径、文献清单与正在执行的第三轮任务

### 1. 精确复现命令（工作树根目录相对路径）
```bash
# 1. 验证第二轮三个外部公开数据集的零交集锁定报告
python3 scripts/prepare_and_verify_r2_datasets.py

# 2. 复现 EXP-R2-01（内置首次轨迹对标量参考循环 <1e-12 一致性自检，严格不触碰留出集）
python3 experiments/EXP-R2-01-perishable-inventory/run_exp_r2_01.py \
  --split dev --n-trajs 100 --out-dir rounds/round2/experiments/EXP-R2-01

# 3. 复现 EXP-R2-02（语音 + 三域文本双基准，65,536 硬查表 + 连续后验四选一 VQ）
python3 experiments/EXP-R2-02-correlated-specialization/run_exp_r2_02.py \
  --split dev --out-dir rounds/round2/experiments/EXP-R2-02

# 4. 重新渲染第二轮四联机制诊断图
python3 scripts/plot_r2_diagnostic_figure.py
```

### 2. 关键代码、清单与原始结果路径
- 盲态提案（4 份）：`rounds/round2/proposals/R2_{A_sender,B_receiver,C_channel_control,D_new_modality}_mechanisms.md`
- 去重与文献矩阵：`rounds/round2/literature/R2_dedup_and_literature_matrix.md`
- 盲态反方审查报告：`rounds/round2/reviews/R2_adversarial_review.md`
- 预注册实验协议：`rounds/round2/experiments/R2_S4_PREREGISTERED_PROTOCOL.md`
- 切分零交集核验证书：`rounds/round2/audits/R2_split_verification_report.json`
- 实验源码与原始逐源日志：
  - `experiments/EXP-R2-01-perishable-inventory/run_exp_r2_01.py` $\rightarrow$ `rounds/round2/experiments/EXP-R2-01/{summary_dev.json,per_source_metrics_dev.csv,frozen_dev_params.json}`
  - `experiments/EXP-R2-02-correlated-specialization/run_exp_r2_02.py` $\rightarrow$ `rounds/round2/experiments/EXP-R2-02/{summary_dev.json,per_source_metrics_dev.csv,frozen_dev_params.json}`
- 阶段 5 独立法医审查报告（1,170 行）：`rounds/round2/confirmation/R2_S5_independent_audit_dev.md`

### 3. 本轮检索与核实的公开文献及数据源原始链接（`literature-search-arxiv` & `literature-search-openalex` 合规声明）
- 本轮文献检索与核实使用了 `literature-search-arxiv` 与 `literature-search-openalex` 技能，全部引用论文与公开数据集的原始 URL 完整列示如下：
  1. Zhang & Su (2026, 全文 PDF 核实): https://arxiv.org/abs/2612.26515
  2. GVC-LR (2026, 摘要核实): https://arxiv.org/abs/2612.08940
  3. Badr, Khisti & Martinian (IEEE TIT 2017): https://doi.org/10.1109/TIT.2017.2696964
  4. Zhao, Ma, Sahoo & Ermon (NeurIPS 2021): https://proceedings.neurips.cc/paper/2021/hash/bbc92a647199b832ec90d7cf57074e9e-Abstract.html
  5. Ehm et al. (JRSS-B 2016): https://doi.org/10.1111/rssb.12154
  6. Pu, Ellis, Kryven, Tenenbaum & Solar-Lezama (NeurIPS 2020, 全文 PDF 核实): https://arxiv.org/abs/2007.05060
  7. Pu et al. (ICML 2024): https://proceedings.mlr.press/v235/pu24c.html
  8. Lossless Tensor Compression as Program Synthesis (2026, 摘要核实): https://arxiv.org/abs/2608.02162
  9. Santi, Soleymani & Gündüz (2024, 全文 PDF 核实): https://arxiv.org/abs/2401.17999
  10. Wang, Zhao, Zhang & Johansson (2025, 全文 PDF 核实): https://arxiv.org/abs/2511.21906
  11. Soleymani, Baras & Johansson (IEEE TAC 2023): https://doi.org/10.1109/TAC.2023.3244113
  12. Xu et al. Semantic Loss (ICML 2018): https://proceedings.mlr.press/v80/xu18h.html
  13. Chavira & Darwiche (Artificial Intelligence 2008): https://doi.org/10.1016/j.artint.2007.11.002
  14. Blau & Michaeli (CVPR 2019): https://doi.org/10.1109/cvpr.2019.00982
  15. Tang, Sun, Zhou & Niu (2026, 全文 PDF 核实): https://arxiv.org/abs/2612.34111
  16. Unified Multi-Task SemCom (IEEE TCOMM 2024): https://doi.org/10.1109/tcomm.2024.3364990
  17. 数据源官方链接：`Google Speech Commands v0.02` ( https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz )、`UCI HAPT-341` ( https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions )、`UCI Sentiment-331` ( https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences )。

### 4. 下一轮（第 3 轮：推翻常见直觉、寻找严格反例与异常专场）已入队并立即执行的任务
- 已将 `R3-A-PROPOSE`、`R3-B-PROPOSE`、`R3-C-PROPOSE`、`R3-D-PROPOSE` 及 `R3-S2..S6` 写入 `QUEUE.json`，立即并发启动 4 个全新物理隔离盲态提案室（聚焦**理性贝叶斯接收端下仍然成立的保真/保护/预推理反例、强先验陷阱、信道波动红利、多视图弱线索融合悖论与非凹安全悬崖**），并在阶段 4 强制执行“一行 CSV = 一个天然独立源、100% 折内特征词表拟合、全文件实时 SHA-256 绑定”三项法医整改铁律。
