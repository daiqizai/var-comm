# 第三轮科研闭环一页中文组会摘要（推翻常见直觉、Blackwell 信道升级粒度反常与书写人零交集独立确认）

- **轮次与执行时间戳**：第 3 轮（阶段 1–6 全闭环，含唯一一次锁定留出集独立确认），`2026-12-28 04:05 (+08:00)`
- **工作分支与代码基线**：`explore/semcom-scientific-loop-20261227`（留出集解封前锁定提交 `d8f801aa963b0373c476a6914b988993eff71f02`）
- **决策分类汇总**：**缩小主张并经留出集独立确认晋级第四轮挑战 `1` 项（`EXP-R3-01`：命题 B 近似最优语义粒度下降、正信道自适应净收益与简单状态切换充分性获 `CONFIRMED`，命题 A 严格 $K_G^*=2$ 永久退役） ｜ 阶段 4 正式归档淘汰 `2` 项（`EXP-R3-02`、`EXP-R3-03`，Holm 校正 $p=1.00$） ｜ 阶段 2–3 去重与盲审淘汰 `9` 项 ｜ 留出集状态：`uci_optdigits80_confirm_holdout.json` 已在 Git 哈希锁定后消耗唯一一次确认机会，`uci_mfeat72_confirm_holdout.json`、`uci_german144_confirm_holdout.json`、`uci_spambase94_confirm_holdout.json` 保持 `SEALED_NOT_RUN`（100% 封存）**

---

## 一、科学故事诊断（基于 `good-story` 证据边界校准）

- **最强故事**：前两轮证实光滑凹失真下单一均摊固定编码横扫各信道状态（$V_{\mathrm{adapt}}=0$）。第三轮专门转向**单个天然物理源上的非凹离散任务决策反例**，引入四个严格去重、零多源拼接的公开权威数据集。在 `[1,1]` bit 双包擦除链路与主次优先级双属性决策（$w_A=0.75, w_B=0.25$）下，我们发现并在 **13 名完全不相交书写人留出集（`N=1,797`）**上一次性零调参确认了一个反直觉现象：**当无线信道从高相关全有或全无突发擦除 $W$（$p_{11}=1/3, p_{00}=2/3$，平均送达 $2/3$ 包）升级到 Blackwell 严格更优的部分送达信道 $G$（$p_{11}=p_{10}=p_{01}=1/3, p_{00}=0$，平均送达 $4/3$ 包）时，物理信道严格变好，但发送端近似最优编码的语义粒度却从 4 类互补描述坍缩至 2 类主属性重复保护！** 在开发集（30 名书写人，`N=3,823`，经 `B=2,000` 次外折内端到端重拟合分类器与 `65,536` 张连续动作表重选 Bootstrap）与独立留出集上，连续自适应净收益分别达到 **`+1.47 pp`**（重选 `95% CI [+1.35, +1.55] pp`，Holm 校正 $p=1.84\times 10^{-270}$）和 **`+1.43 pp`**（`95% CI [+1.31, +1.56] pp`，精确双侧符号翻转 $p=2.22\times 10^{-121}$），同时击败固定三码字折中（留出集 `+1.47 pp`）并改善最差 10% 尾部 `CVaR10`（`-2.04 pp`）。更重要的是，我们诚实划定了三条硬边界：① **严格坍缩命题 A 被证伪并永久退役**——连续后验在 $a<b<2a$ 冲突边界区仍保留微弱第三/第四码字收益（全开发集后验贝叶斯风险下降 `0.0243 pp > 0`）；② **收益并非来自复杂学习算法**——零学习的简单双状态切换 `(A,B) -> (A,A)` 即可解释 `>97%` 的净收益（连续表相对简单切换仅 `+0.04 pp`，`CI [-0.06, +0.15] pp` 跨零）；③ **平均收益伴随剧烈的次要属性局部牺牲**——在信道 $G$ 下，两个属性冲突组（`AB=01, 10`）的次要属性错误率从 `34.2% / 36.2%` 飙升至 `93.2% / 96.1%`。
- **这个故事为什么成立**：传统渐进传输与优先级编码（PET）建立在“信道送达包数越多 $\Rightarrow$ 解锁越细语义层”的单调直觉上。本轮揭示：全有或全无突发信道 $W$ 因不存在单包歧义，天然允许发送端在两个 1-bit 包上分载 $(A,B)$ 完整四态语义；而 Blackwell 升级后的信道 $G$ 大幅提高了“仅单包到达”的条件概率（$2/3$），迫使两个 1-bit 包为避免主属性单包失守而退化为同质重复 $(A,A)$。证据链历经两轮独立法医整改（统一四处浮点结合序、补齐 `B=2,000` 完整重选双区间门禁与预解封 Git 哈希断言）及留出集 `73,677` 个 CSV 单元格、`409` 个摘要数值字段的独立复算（最大误差 $2.19\times 10^{-135}$），每一分收益与每一分代价都完全透明。
- **故事主线**：前两轮凹失真固定均摊通杀 $\rightarrow$ 第三轮聚焦单源离散决策反例，盲审先用闭式解析解砍掉波动红利、细粒度真实先验排斥与本地充分统计量伪相变 $\rightarrow$ 阶段 4 实测淘汰弱视图不可精化性（`EXP-R3-02`）与互信息拒判反转（`EXP-R3-03`） $\rightarrow$ 仅 `EXP-R3-01` 通过 `B=2,000` 完整策略重选检验，同时主动证伪过强的严格坍缩命题 A $\rightarrow$ Git 锁定开发集全部代码与冻结权重后，在 13 名全新书写人留出集上一次性复现粒度坍缩、净收益与冲突组次属性牺牲 $\rightarrow$ 第四轮必须集中从跨模态个体聚类、描述字母表结构、反馈比特机会成本与天然临床相关四个维度挑战该唯一幸存者。
- **证据地图**：
  1. *核心主张 1（命题 B：近似最优语义粒度下降）*：在 `[1,1]` bit 预算与 $0.75:0.25$ 主次权重下，信道从 $W$ 升级至 Blackwell 严格占优的 $G$ 使二码字限制惩罚从约 `3 pp` 坍缩至近零 $\rightarrow$ *证据*：`EXP-R3-01` 开发集 $D_W(2)=+3.20\text{ pp}$（重选 `CI [+3.00, +3.30]`）、$D_G(2)=-0.03\text{ pp}$（重选单侧 `UCB95 = +0.12 pp <= +0.50 pp`）；留出集 $D_W(2)=+2.96\text{ pp}$（`CI [+2.75, +3.16]`）、$D_G(2)=0.00\text{ pp}$（`UCB95 = 0.00 pp`） $\rightarrow$ *限制*：仅证明近似粒度下降；连续后验严格 $K_G^*=2$（命题 A）因开发集 `5` 个、留出集 `3` 个冲突边界样本而被永久证伪退役。
  2. *核心主张 2（信道自适应净收益与简单切换充分性）*：已知信道状态 $(W\text{ vs }G)$ 可稳定击败全部 256 种硬编码、65,536 张连续后验固定表及 $K\le 3$ 固定折中，且收益本质源于 `(A,B) -> (A,A)` 状态切换 $\rightarrow$ *证据*：留出集 `V_adapt_hard256 = +1.52 pp`、`V_adapt_cont65536 = +1.43 pp`（`CI [+1.31, +1.56]`）、相对固定 $K\le 3$ 折中 `+1.47 pp`，连续自适应相对简单状态切换仅 `+0.04 pp`（`CI [-0.06, +0.15]`） $\rightarrow$ *限制*：尚未扣除反向反馈比特的机会成本，且开发集未附逐行书写人编号以做按人聚类重抽样。
  3. *核心主张 3（强制披露的次要属性牺牲）*：总体加权风险下降以信道 $G$ 下冲突子群次要属性接近完全放弃为代价 $\rightarrow$ *证据*：留出集信道 $G$ 次属性 $B$ 总错误率增加 `+23.56 pp`（`CI [+21.98, +25.10] pp`），其中 `AB=01`（`n=365`）与 `AB=10`（`n=355`）的 $B$ 错误率分别达 `93.15%` 与 `96.06%`，而一致组 `AB=00, 11` 合并净收益接近零（`-0.19 / +0.05 pp`） $\rightarrow$ *限制*：若下游对次属性设置硬性错误率上限或群体公平约束，该机制将不再适用。
- **薄弱点（审稿人最严厉质疑，直接移交第四轮集中火力攻关）**：① `Optdigits` 官方仅隔离了 30 名开发书写人与 13 名测试书写人池，未提供逐样本书写人 ID，逐位图符号翻转 $p=2.22\times 10^{-121}$ 不能直接等同于书写人聚类显著性；② 当前假设发送端免费获知信道状态，未扣除有限反馈比特原本可用于正向扩充符号表的机会成本；③ 数字“大小 $\ge 5$”与“奇偶”是近似正交的人工均衡二元属性，真实多属性任务往往具有强相关性或先验偏斜；④ 法医披露：因 `.gitignore` 规则排除 `datasets/manifests/*.json`，留出清单系通过 SHA-256（`db3f12e7...`）与原始 NIST `windep` 逐字节还原认证而非直接存入 Git blob，且本地文件系统无法从物理上提供不可覆盖的运行计数器（详见 `R3_S5_holdout_verification.md` 第 2.3 节）。

---

## 二、原有判断、意外现象、竞争解释、判别证据与适用边界

| 维度 | `EXP-R3-01`（Blackwell 信道升级语义粒度坍缩，`UCI Optdigits #80`，**独立确认晋级**） | `EXP-R3-02`（接收端私有弱视图渐进不可精化性，`UCI MFeat #72`，**淘汰**） | `EXP-R3-03`（互信息冠军 vs 选择性弃权排序反转，`UCI Spambase #94`，**淘汰**） |
| :--- | :--- | :--- | :--- |
| **原有判断** | 信道从突发擦除 $W$ 升级为 Blackwell 严格占优的 $G$ 时，全局最优编码语义类别数严格从 $K^*=4$ 降为 $K^*=2$，并产生 $\ge 1.0\text{ pp}$ 自适应收益 | 接收端持有私有弱形态视图 `mor` 时，首包最优 1-bit 划分锁死次包消歧，使 $p_2\in\{0.1,0.9\}$ 产生显著交叉反转与自适应收益 | 在 Chow 选择性拒判代价 $c=0.35$ 下，同时最大化 $I(X;Z)$ 与 $I(Y;Z)$ 的 1-bit 划分输给风险最优划分，并在 BSC $\epsilon\in\{0, 0.125\}$ 发生翻转 |
| **意外现象** | 留出集上 `V_adapt = +1.43 pp` 与 $D_G(2)=0.00\text{ pp}$ 完美复现，**但连续后验空间严格 $K_G^*=2$（命题 A）被 `5` 个开发集与 `3` 个留出集冲突边界数字精确推翻**！且 65,536 连续学习表未能显著超越零学习切换 `(A,B)->(A,A)`（`+0.04 pp`） | 6 维弱形态视图 `mor` 自身分类误差过高，在真实外折预测上 $p_2=0.1/0.9$ 双侧交叉置信区间双双跨零，$V_{\mathrm{adapt}}$ 硬码仅 `+0.24 pp`（`CI [-0.45, +0.94]`）、连续仅 `+0.51 pp`（`CI [-0.20, +1.23]`），Holm $p=1.00$ | 真实邮件特征中 `Max_IXZ` 与 `Max_IYZ` 在 `0/5` 折重合（前提破产）！虽低噪下 `Max_IYZ` 确实劣于风险最优切点 `+0.71 pp`，但风险最优切点输出后验落在弃权区外（覆盖率 `100%`），致高噪下排序完全不翻转，$V_{\mathrm{adapt}} = 0.0000\text{ pp}$！ |
| **竞争解释** | **解释 A（被证伪）**：连续后验下最优码本严格退化为二元，需要复杂连续动作表学习；**解释 B（实证确认）**：单包到达权重上升使期望边际收益压倒次属性双包互补收益，简单双模切换即捕获核心信息论红利 | **解释 A**：有限码长多视图必然锁死渐进精化；**解释 B（实证成立）**：当接收端私有边信息信噪比偏弱时，在平均到达率 $\bar p=0.5$ 上联合优化的单一固定两层渐进码本几乎无损兼顾两端 | **解释 A**：信道翻转率 $\epsilon$ 驱动拒判边界相变；**解释 B（实证成立）**：1-bit 压缩后两个接收符号的条件准确率均高于 $1-c=65\%$，理性接收机在双信道均永不弃权，单一贝叶斯切点在任意对称翻转下保持单调不变 |
| **判别证据** | `rounds/round3/experiments/EXP-R3-01/summary_dev.json`、`rounds/round3/confirmation/EXP-R3-01/summary_confirm_holdout.json` 及三份法医审查报告 | `rounds/round3/experiments/EXP-R3-02/summary_dev.json` 与 `R3_S5_independent_audit_dev.md` 第四节 | `rounds/round3/experiments/EXP-R3-03/summary_dev.json` 与 `R3_S5_independent_audit_dev.md` 第五节 |
| **适用边界** | 适用于每包仅 1 bit（2 符号）、双属性优先级不对称且冲突比例充足、状态信息已知的场景；不适用于严格零次属性容忍场景 | 接收端弱边信息分类能力不足时无需为次包到达率自适应切换渐进树，归档淘汰 | 单二元任务在 1-bit 对称翻转信道下，单一固定经验风险切点一致占优，归档淘汰 |

---

## 三、最强反例、数据覆盖审计、最有解释力的一张图与资源账本

1. **本轮最强反例（同时推翻学界常见直觉与我们自身过强命题的两把手术刀）**：
   - **推翻“Blackwell 信道变好 $\Rightarrow$ 最优语义粒度单调不减”直觉的反例（`EXP-R3-01`）**：信道 $G$ 是信道 $W$ 的严格物理升级（每个包到达概率从 $1/3$ 翻倍至 $2/3$，且 $W$ 可由 $G$ 经接收端随机丢弃单包退化得到），但留出集上固定精细码 `(A,B)` 在 $W$ 净胜重复码 `+2.99 pp`，到了更好的 $G$ 反而净输重复码 `(A,A)` **`-3.04 pp`**！
   - **推翻我们自身“连续后验严格 $K_G^*=2$”过强命题的边界反例**：当单样本四态后验满足主属性接近 `0.5` 不确定（边际不确定度 $a=|2P(A=1)-1|$ 很小）而次属性高度确定且指向冲突方向（$a < b < 2a$）时，保留第三/第四码字在信道 $G$ 下仍具严格正的贝叶斯风险下降（全开发集 `0.0243 pp > 0`），直接把过度绝对化的“定理式坍缩”校准为诚实的“近似最优粒度下降（命题 B）”。
2. **数据覆盖与未覆盖范围（对照 `DATASETS.csv` 与 `R3_split_verification_report.json`）**：
   - **本轮已覆盖（100% `1行 CSV = 1个天然物理独立源`，零多源拼接）**：① `UCI Optdigits #80`（开发集 30 名书写人 `3,823` 张位图 + 唯一一次确认留出集 13 名不相交书写人 `1,797` 张位图，跨集 ID 与像素 SHA-256 交集均为 `0`）；② `UCI Multiple Features #72`（全 649 维哈希去重后开发集 `995` 个六视图手写数字，`confirm_holdout` `999` 个封存未动）；③ `UCI Spambase #94`（剔除 `394` 封重复模板后开发集 `2,103` 封唯一邮件，`confirm_holdout` `2,104` 封封存未动）；④ `UCI German Credit #144`（完成 `500/500` 零交集锁定备查，盲审阶段候选 `#4` 被官方 `5:1` 固定阈值解析消解故未消耗实验位，全程封存）。
   - **未覆盖范围（驱动第四轮引入新公开数据）**：`Optdigits` 仅为静态 `8×8` 光学位图、无逐样本个人编号且 $(A,B)$ 近似独立均衡；尚未覆盖**带精确个人 ID 的动态时间序列/真实人类语音、>1 bit 多符号字母表、计入反向反馈机会成本的时变马尔可夫信道，以及天然层级耦合的临床医学监测数据**。
3. **最有解释力的一张图**：
   - 矢量 PDF 与高清 PNG：`rounds/round3/reports/fig_r3_diagnostic_mechanism.pdf` / `rounds/round3/reports/fig_r3_diagnostic_mechanism.png`（由 `scripts/plot_r3_diagnostic_figure.py` 直接读取锁定 JSON 渲染，经视觉核查无任何文字重叠；四联图完整展示：① 开发集 `B=2,000` 重选与 13 名独立书写人留出集上的粒度惩罚坍缩对比；② 三项自适应净收益、简单切换充分性与尾部 `CVaR10` 同步确认；③ 信道 $G$ 下 `AB=00..11` 四组异质性与冲突组次属性牺牲；④ `EXP-R3-02` 与 `EXP-R3-03` 的干净证伪）。
4. **实际资源消耗账本**：
   - **GPU 消耗**：本轮在单张空闲 `A800` 上完成两轮 `B=2,000` 外折端到端重拟合与 `65,536` 连续动作表 GPU 搜索（含 `R1–R4` 统一浮点结合序后的完整重算，每次约 `45.5` 分钟），本轮实际消耗 **`1.68` GPU 小时**；前三轮在 6.0 GPU 小时复盘窗口内累计消耗 **`1.90` / `6.00` GPU 小时**（剩余 `4.10` GPU 小时）。留出集一次性确认全程在纯 CPU 上仅耗时 **`1.33` 秒**。根分区 `/` 新增写入 `0 MB`。

---

## 四、可复现命令、原始产物路径、文献清单与已启动的第四轮任务

### 1. 精确复现命令（工作树根目录相对路径）
```bash
# 1. 验证第三轮四个天然单源公开数据集的精确哈希去重与零交集报告
python3 scripts/prepare_and_verify_r3_datasets.py

# 2. 复现 EXP-R3-01 开发集（含内置 6 行平局反例回归测试、双求解器折 0 零误差校验与 B=2,000 端到端重选 Bootstrap）
python3 -B -u experiments/EXP-R3-01-blackwell-granularity/run_exp_r3_01.py \
  --split dev --device cuda --reselect-boots 2000 \
  --out-dir rounds/round3/experiments/EXP-R3-01

# 3. 复现已淘汰的对照实验 EXP-R3-02 与 EXP-R3-03（仅在 dev 上运行）
python3 -B -u experiments/EXP-R3-02-weakview-nonrefinable/run_exp_r3_02.py --split dev --out-dir rounds/round3/experiments/EXP-R3-02
python3 -B -u experiments/EXP-R3-03-mi-abstention-reversal/run_exp_r3_03.py --split dev --out-dir rounds/round3/experiments/EXP-R3-03

# 4. 唯一一次锁定留出集确认命令记录（已绑定提交 d8f801aa963b0373c476a6914b988993eff71f02，禁止调参重跑）
CUDA_VISIBLE_DEVICES="" python3 -B -u experiments/EXP-R3-01-blackwell-granularity/run_exp_r3_01.py \
  --split confirm_holdout --device cpu \
  --frozen-params rounds/round3/experiments/EXP-R3-01/frozen_dev_params.json \
  --expected-frozen-sha256 1ad5fb65464351582c476e20da7a56ff29744aa7e20bca257d15f0b2a0949732 \
  --expected-git-commit d8f801aa963b0373c476a6914b988993eff71f02 \
  --out-dir rounds/round3/confirmation/EXP-R3-01

# 5. 重新渲染第三轮四联机制与确认图
python3 -B -u scripts/plot_r3_diagnostic_figure.py
```

### 2. 关键代码、清单与原始结果路径
- 盲态提案（4 份）：`rounds/round3/proposals/R3_{A_sender_counterexamples,B_receiver_counterexamples,C_channel_paradoxes,D_multimodal_cliff_anomalies}.md`
- 去重与文献矩阵：`rounds/round3/literature/R3_dedup_and_literature_matrix.md`
- 盲态反方审查报告：`rounds/round3/reviews/R3_adversarial_review.md`
- 预注册协议与数据零交集证书：`rounds/round3/experiments/R3_S4_PREREGISTERED_PROTOCOL.md`、`rounds/round3/audits/R3_split_verification_report.json`
- 开发集与唯一一次确认原始产物：
  - `rounds/round3/experiments/EXP-R3-01/{summary_dev.json,per_source_metrics_dev.csv,reselection_bootstrap_2000_dev.csv,frozen_dev_params.json}`
  - `rounds/round3/confirmation/EXP-R3-01/{summary_confirm_holdout.json,per_source_metrics_confirm_holdout.csv}`
  - 已淘汰阴性产物：`rounds/round3/experiments/EXP-R3-{02,03}/{summary_dev.json,per_source_metrics_dev.csv}`
- 四份阶段 5 独立法医审查与留出集核验报告：`rounds/round3/confirmation/{R3_S5_independent_audit_dev.md,R3_S5_independent_reaudit_01_dev.md,R3_S5_independent_reaudit_02_dev.md,R3_S5_holdout_verification.md}`

### 3. 本轮检索与核实的公开文献及数据源原始链接（`literature-search-arxiv` & `literature-search-openalex` 合规声明）
1. Singh, *Action-Value Control for Task-Oriented Semantic Communications* (2026, 全文 PDF 核实): https://arxiv.org/abs/2611.15513
2. Pei et al., *Cross-Modal Semantic Successive Refinement* (2026, 全文 PDF 核实): https://arxiv.org/abs/2611.06205
3. Wang, Xie & Zhang, *Tube-Structured Incremental Semantic HARQ* (2026, 全文 PDF 核实): https://arxiv.org/abs/2605.09897
4. Shao, Zhang & Zhang, *Task-Oriented Communication for Edge Video Analytics* (全文 PDF 核实): https://arxiv.org/abs/2211.14049
5. *World Models as Non-Fading Diversity* (2026, 摘要核实): https://arxiv.org/abs/2612.20446
6. *MamVSC: CSI-Guided Semantic Mamba* (2026, 摘要核实): https://arxiv.org/abs/2607.07293
7. *Optimally Bridging Semantics and Data via Schrödinger Bridge* (2026, 摘要核实): https://arxiv.org/abs/2604.17802
8. Tang, Sun, Zhou & Niu (2026, 全文 PDF 核实): https://arxiv.org/abs/2612.34111
9. Tian & Diggavi, *Multistage Successive Refinement for Wyner-Ziv Source Coding* (IEEE TIT 2007): https://arxiv.org/abs/cs/0605001 , https://doi.org/10.1109/TIT.2007.901190
10. Chow, *On Optimum Recognition Error and Reject Tradeoff* (IEEE TIT 1970): https://doi.org/10.1109/TIT.1970.1054406
11. Albanese et al., *Priority Encoding Transmission* (IEEE TIT 1996): https://doi.org/10.1109/18.556670
12. 数据源官方链接：`UCI Multiple Features #72` ( https://archive.ics.uci.edu/dataset/72/multiple+features )、`UCI Optdigits #80` ( https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits )、`UCI Statlog German Credit #144` ( https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data )、`UCI Spambase #94` ( https://archive.ics.uci.edu/dataset/94/spambase )。

### 4. 第四轮（集中挑战前三轮唯一幸存者：跨人聚类、十亿表字母表相容性、双向等比特反馈成本与临床相关性审计）衔接状态
- 第四轮四项预注册压力测试实验（`EXP-R4-01` 至 `EXP-R4-04`，引入逐人标记动态笔迹 `UCI Pendigits #81` 与按独立监护录音去重的临床胎心监护 `UCI Cardiotocography #193`，并联合 119 名说话人真实语音 `Speech Commands v0.02`）已完成阶段 1–4 全部运算，当前正由阶段 5 独立只读审查员执行全量复算与留出集授权裁决。
