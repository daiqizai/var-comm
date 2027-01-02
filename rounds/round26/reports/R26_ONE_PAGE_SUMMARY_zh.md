# 第 26 轮（`round26` · 第七周期 `R25–R28` 第二轮）中文一页组会摘要：`1-Bit` 对称量化旋度抹除对决自然偏好传递性 & 预提交压缩老化反转对决零比特时钟混杂

- **任务与分支**：实例 A（`var-comm-sci-explore`）｜唯一远端分支 `explore/semcom-scientific-loop-20261227`
- **代码与协议锁定锚点**：查重前阶段 A+B 盲选逐字节锚定 `5a29fcff349fe88940f838e6af49773fc87abacb` $\to$ 阶段 4 事前锁仓 **`dc6074551fdf405f736874d56b60ef805bcbfa9b`**（`6/6` 锁定文件在开发集运行与阶段 5 独立只读 `xhigh` 法医终审全程 **`0` 字节改动**）
- **证据等级与确认集状态**：**全部实测均为开发集（`dev`）探索与阶段 5 `0 ULP` 独立法医复算结果**；`7/7` 套外部公开数据集的确认留出集（含官方 `HelpSteer2/validation_holdout.parquet` 全程 `0` 次打开、`0` 行解析）按阶段 5 裁决（`0/2` 授权解封）维持 **`100% SEALED_NOT_RUN`**。
- **核心产物与机制图**：[选题、查重与法医勘误台账](./R26_OPEN_TOPIC_SELECTION_RECORD_zh.md) · [阶段 5 独立法医终审（2,612 行）](../confirmation/R26_S5_independent_audit_dev.md) · [预注册协议](../protocols/R26_S4_PREREGISTERED_PROTOCOL.md) · [划分零重合证书](../audits/R26_split_verification_report.json) · **[四联机制诊断图 PDF](./fig_r26_diagnostic_mechanism.pdf) / [PNG](./fig_r26_diagnostic_mechanism.png)**

---

## 一、核心科学故事梳理（按 `good-story` 纯中文规范校准）

### 最强故事
在分布式语义通信中，极低码率（`1 bit`）压缩看似只是给连续表征添了一层量化失真，实际上却会从代数与相位两个维度重塑下游推断的可辨识结构——但这种结构重塑在真实世界里究竟是“亟需补偿的致命盲区”还是“免费的隐式正则与侧信息伪影”，必须靠严苛的反事实基线来裁决。本轮对两项查重前盲选锚定的新问题给出了一正一反、彼此呼应的清晰答案：第一，在分布式成对偏好比较（`EXP-R26-01`）中，虽然任何时变对称 `1-bit` 量化器在均匀抽样下都会将 $\frac{(n-1)(n-2)}{2}$ 维组合 Hodge 循环偏好（旋度）彻底投影为零（甚至在 `Fishburn` 随机效用多面体 $\mathrm{LOP}_3$ 内部制造精确 `TV == 0, KL == 0` 失明），但三套零暴露真实人类偏好数据显示天然样本外旋度仅占 **`4.52%–4.77%`**（严格三元环 `0` 个）；阶段 5 零旋度反事实进一步揭穿 `MT-Bench` 上非对称错位 `1-bit` 的 **`+3.76 pp`** 表面增益 **`100%` 来自纯传递 Borda 梯度的同桶平局消解**，而在 `10` 选项 `Sushi3a` 上强行估计 `36` 维旋度反而引发 **`17.3` 倍于真实信号的方差膨胀**，令对称 `1-bit` 凭借 `9` 自由度隐式降维正则稳赢非对称方案。第二，在未知查询预测时域的远程状态监测（`EXP-R26-02`）中，穷举全部 `4,096` 个周期编码—双槽选龄系统严格证明：即便原始物理源是一阶马尔可夫过程（去掉通信约束后新包恒优于旧包），采集时刻预提交 `1-bit` 压缩在短时域概率 $q < q^\star = \frac{4}{9}$ 时仍使**主动选旧包成为严格全局联合最优**，且二维欠阻尼振荡器遵循残余扇区相角定律 $\rho^\delta > |\cos\eta_B|$；四套真实动力学序列实测既在无日历锁相的双侧步态振荡（`UCI #760`）上观测到 **`+33.45 pp`**（双重差分 **`+30.46 pp`**）的巨幅 `1-bit` 旧包反超，又在智能家居昼夜遥测（`SML2010 #274`）上证明其 **`+15.41 pp`** 表观旧包优势在计入接收端**免费零比特本地时钟（`KB0`）**后立即反转为 **`-9.36 pp`**，一举划清了“真实压缩相位反转”与“遗漏接收端免费时钟侧信息”的科学边界。

### 这个故事为什么成立
- **关键矛盾**：信息论直觉常把“对称量化器的代数零空间”直接等同于真实学习系统的性能瓶颈，又把“远程推断中旧消息比新消息更准”直接归因于物理信源本身的非马尔可夫长记忆；一旦去掉通信码率约束，前者所有成对循环均可直接读出，后者在一阶马尔可夫状态下新观测永远占优。
- **改变判断的证据**：我们没有停留在有利的合成定理或单一表面正收益上，而是用两把手术刀切开假象——在 `EXP-R26-01` 中用“零旋度纯梯度投影反事实”和“随机左右方向偏差—方差分解”证明自然偏好中的表面收益源于传递分桶平局消解而非旋度；在 `EXP-R26-02` 中用“`4,096` 系统穷举证明 + 免费零比特本地时钟 `KB0` 对照 + 高次谐波滤除双重差分”把自主振荡相位对齐与昼夜日历混杂彻底剥离。
- **受众价值**：对编辑而言，两项发现直击分布式大模型成对评测路由与面向目标的信息年龄（Goal-Oriented AoI）两大前沿热点；对审稿人而言，`56` 条法医审计（`0 ULP` 复算）主动暴露并量化了每一处方向偏置、周期重采样与季节漂移限制，绝无结论外推过度；对领域读者而言，今后可携带两条可直接检验的定律——**“低旋度自然偏好下对称 `1-bit` 是免费的 $O(n)$ 传递正则器”**与**“任何昼夜物联网非单调 AoI 实验必须先扣除接收端零比特本地时钟基线 `KB0`”**。

### 故事主线
1. **领域背景与盲点**：分布式节点常以 `1-bit` 摘要上传候选特征用于成对偏好路由，或在尚不知未来查询时域时预压缩传感器状态存入接收端缓存；既有工作（Jiang 等 2011、Guo 等 *IEEE JSAC* 2026、Shisher 等 *IEEE/ACM ToN* 2024、Wang & Dai 2026）分别假定集中式成对观测或固定特征下的马尔可夫单调老化。
2. **代数与动力学定理**：严格证明对称 `1-bit` 量化在均匀成对观测下具有精确 `0` 维 Hodge 旋度可见秩（含 $\mathrm{LOP}_3$ 内有理数 `KL == 0` 对与三节点循环 $(\infty,1\text{ bit})\equiv(1,1\text{ bit})_{\mathrm{asym}}$ 等价性），同时证明一阶交换马尔可夫源在预提交 `1-bit` 下当 $0<q<4/9$ 时全局联合最优必选旧包，欠阻尼振荡器满足广义扇区相界 $\rho^\delta > |\cos\eta_B|$。
3. **初步反常现象**：在真实人类评测 `MT-Bench` 上非对称 `P1` 部署准确率比对称 `B1` 高 `+3.76 pp`；在真实双侧步态 `#760` 与智能家居 `SML2010 #274` 上，预提交 `1-bit` 旧包分别比新包高 `+33.45 pp` 与 `+15.41 pp`。
4. **反事实机制裁决（关键转折）**：阶段 5 零旋度纯梯度反事实证明 `MT-Bench` 的 `+3.76 pp` 在 `20/20` 题上 `100%` 由传递梯度同桶平局消解复现，而 `Sushi3a` 证实估计 `36` 维旋度方差压垮 `4.77%` 微弱信号；与此同时，加入接收端免费零比特时钟 `KB0` 使 `SML2010` 的 `+15.41 pp` 瞬间翻转为 `-9.36 pp`，唯独与日历时钟无关的自主步态振荡保持 `+33.45 pp`（双重差分 `+30.46 pp`）。
5. **精确适用边界与领域推论**：分布式偏好通信在自然人类近似传递体制下应优先保留低自由度对称/错位标量梯度编码而非盲目扩充高维旋度算子；面向预测的信息年龄调度则仅在**无接收端时钟锁相的欠阻尼振荡且 $\rho^\delta > |\cos\eta_B|$** 时才拥有真实的压缩诱发选旧包价值（且单包选龄 `P1` 硬判决已逐帧追平双槽联合译码 `KB3`）。

### 证据地图

| 核心主张 | 判别证据与可公开原始结果路径 | 证据边界与限制（阶段 5 法医校准） |
|---|---|---|
| **主张 1**：均匀成对观测下，任意时变对称 `1-bit` 量化对组合 Hodge 旋度空间可见秩恒为 `0`，且在 $\mathrm{LOP}_3$ 内部存在严格 `TV == 0, KL == 0` 不可辨识模型对；对称 $K=3$ 与非对称 `1-bit` 恢复满秩 $\binom{n}{2}$ | [track_a_rank_phase_transition_dev.csv](../experiments/exp_r26_01_hodge_curl_distributed_preference/results/track_a_rank_phase_transition_dev.csv)（$n\in\{3,4,6,8,10\}$ 奇异值秩与 `9,261/9,261` 三节点循环点 `0` 违背，阶段 5 `Fraction` 精确核实） | 零可见度建立在均匀成对抽样或加权流 $D_{ij}$ 上（`R26-F09`）；$(\infty,1\text{ bit})\equiv(1,1\text{ bit})_{\mathrm{asym}}$ 限定于三节点循环竞赛（`R26-F14`）；双精度 `1.11e-16` 触发工程 `==0.0` 短路已单列说明（`R26-F10`） |
| **主张 2**：真实人类成对偏好旋度占比极低（`4.52%–4.77%`），`MT-Bench` 非对称 `1-bit` `+3.76 pp` 源于传递同桶平局消解而非旋度，低旋度多选项下对称 `1-bit` 因低自由度方差正则反而占优 | [track_b_preference_routing_blocks_dev.csv](../experiments/exp_r26_01_hodge_curl_distributed_preference/results/track_b_preference_routing_blocks_dev.csv) + [R26_S5_independent_audit_dev.md](../confirmation/R26_S5_independent_audit_dev.md)（`MT-Bench` 纯梯度反事实 `20/20` 题 `0.0000 pp` 差；`Sushi3a` 对称方向修正后 `P1 50.24%–51.79% < B1 59.56%–60.33%`） | `Sushi3a` 锁定代码存在胜者在左转换偏置（`R26-F17`）；`HelpSteer2` 无监督前 `12` 主成分对人类评分信号弱且 `TinyRoBERTa` $\lambda=1$ 为 `-0.17 pp`（`R26-F21..F25`）；仅属开发集结论 |
| **主张 3**：一阶马尔可夫源在采集时刻受限预提交 `1-bit` 压缩下，当 $0<q<4/9$ 时选旧包为 `4,096` 周期系统严格全局联合最优；二维高斯振子满足广义残余扇区相界 $\rho^\delta > |\cos\eta_B|$ | [track_a_swapped_markov_joint_256_dev.csv](../experiments/exp_r26_02_compression_induced_aoi_reversal/results/track_a_swapped_markov_joint_256_dev.csv) + [track_a_oscillator_phase_and_rate_dev.csv](../experiments/exp_r26_02_compression_induced_aoi_reversal/results/track_a_oscillator_phase_and_rate_dev.csv) + `R26-F31` $B=3\text{ bit}$ 严格反转算例 | 多比特反转不普遍在 $B=2$ 消失，极高持续性 $\rho=0.99$ 下 $B=3\text{ bit}$ 仍有 `+2.06/+2.28 pp` 反转（`R26-F31`） |
| **主张 4**：昼夜物联网遥测的表观 `1-bit` 老化反转（`SML2010 +15.41 pp`）被接收端免费 `0-bit` 本地时钟 `KB0` 完全消除并反转（`-9.36 pp`），而无时钟锁相的自主步态振荡（`Gait #760`）保持 `+33.45 pp` 反转（`DiD +30.46 pp`）且 `P1` 硬判决逐帧等价于 `KB3` | [track_b_dynamical_aoi_episodes_dev.csv](../experiments/exp_r26_02_compression_induced_aoi_reversal/results/track_b_dynamical_aoi_episodes_dev.csv)（`2,548` 格 `0 ULP` 复算；`Gait` 3 名验证受试者全正，`WallRobot` 过阻尼 `-0.16 pp` 零反转） | `Gait #760` 无压缩 `UB` 因高次谐波有 `+2.98 pp` 旧包差（滤除后 `-0.01 pp` vs `1-bit +44.04 pp`，`R26-F36/F37`），且官方 `101` 点周期重采样允许离线相位索引达 `93.32%`（`R26-F38`），验证集仅 `3` 名受试者（`R26-F40`）；`AirQuality` 遇季节漂移 `G2` 熔断（`R26-F34`） |

### 薄弱点
1. **`EXP-R26-01` 自然高旋度AI场景缺失与实现偏置**：真实人类偏好呈现压倒性传递结构（`>95%`），且 `HelpSteer2` 使用无监督 MLM 主成分未能提取出强多维冲突特征，`Sushi3a` 锁定脚本存在胜者在左转换偏置（虽经阶段 5 修正反事实证实方差结论不变，但触发了正当的方法学批评）。
2. **`EXP-R26-02` 步态周期重采样与受试者聚类规模**：`UCI #760` 官方数据将每个步态周期标准化为 `101` 个相位点，使离线已知周期起点的零比特索引成为强竞争解释（`93.32%`），且验证集仅 `3` 名独立受试者（精确受试者层符号翻转最低 $p=0.125$），尚不足以支撑跨人群在线异步步频的普适工程宣称。

### 重写目标
- **候选论文标题校准**：避免宣称“非对称 `1-bit` 解决人类非传递偏好路由”，改写为聚焦机制对偶与反事实边界的准确命题——① 偏好支线收窄为短篇理论与负面实证简报（《分布式对称 `1-Bit` 量化的 Hodge 旋度零空间与自然人类偏好中的偏差—方差反转》）；② 老化反转支线若补齐**非周期重采样原始高频连续步态/振动流（如真实异步 IMU 原始采样流）及自适应在线分位量化**，可凝练为《采集时刻受限压缩诱发的信息年龄反转：精确相界与零比特时钟混杂剥离》。

---

## 二、组会一页要素对照（原有判断 · 意外现象 · 竞争解释 · 判别证据 · 适用边界）

- **原有判断**：① 以为多维人类偏好中普遍存在强循环博弈，打破对称 `1-bit` 即可在真实大模型成对路由中收获旋度增益；② 以为远程预测中“旧包比新包准”要么是伪影、要么只能在多槽联合译码下利用。
- **意外现象**：① `MT-Bench` 上非对称 `P1` 虽以 `+3.76 pp` 显著击败对称 `B1`，但把 `P1` 学到的旋度全部抹零后增益分毫不减（`+3.76 pp == +3.76 pp`）；② `SML2010` 智能家居的 `+15.41 pp` 旧包优势在接收端看一眼本地免费日历时钟后立刻变成 `-9.36 pp` 新包占优，而与时钟无关的双侧步态 `#760` 上 `P1` 单包选龄与 `KB3` 双槽联合译码在全部 `7,839` 步给出 `100%` 相同的硬判决。
- **竞争解释与判别证据**：见上方证据地图与四联机制诊断图 [fig_r26_diagnostic_mechanism.png](./fig_r26_diagnostic_mechanism.png)（图 `(a)` 对称 `1-bit` 旋度零空间 vs 有限轮方差；图 `(b)` `HelpSteer2` 受控旋度扫描与自然人类传递性反事实标注；图 `(c)` `4,096` 系统精确全局最优边界 $q^\star=4/9$；图 `(d)` 四套真实动力学序列在有/无免费零比特本地时钟 `KB0` 下的 `1-bit` 老化反转对比）。
- **数据覆盖与未覆盖范围**：已覆盖大语言模型人类成对评判（`MT-Bench`）、人类消费品全排序（`Sushi3a`）、五维评分回复对（`HelpSteer2`）、人体双侧步态（`#760`）、智能家居（`#274`）、道路空气质量（`#360`）与移动机器人声呐（`#194`）共 **7 套全历史零暴露外部公开数据集**；**未覆盖**：天然强循环博弈对抗策略池（如零和博弈智能体种群策略矩阵）与未经周期长度归一化的原始异步高频振动/步态采样流。
- **决策与淘汰归档分类**：
  - **`EXP-R26-01` $\to$ 缩小主张并归档实证工程线（保留代数零空间与 $\mathrm{LOP}_3$ 不可辨识定理 + 传递平局消解与隐式降维正则负结果）**；
  - **`EXP-R26-02` $\to$ 缩小主张（保留 $q^\star=4/9$ 全局最优定理、广义相界 $\rho^\delta > |\cos\eta_B|$、昼夜遥测零比特时钟混杂准则及步态开发集双重差分证据；因 `G2/G4` 与 `101` 点周期重采样限制，不开封留出集，不重复同质化跑表）**。

---

## 三、本轮候选简表（区分已实测 · 仅有构造 · 文献已覆盖 · 待测）

| 候选标识与核心科学问题 | 当前状态分类 | 结论摘要 |
|---|:---:|---|
| **`R26_BLIND_P1`（`EXP-R26-01`）**：分布式对称 `1-bit` Hodge 旋度零空间与自然人类偏好路由 | **已实测（开发集收束归档）** | 代数定理 `100%` 核实；三套人类偏好证实低旋度下表面增益源于纯梯度同桶消解且高维旋度方差劣化性能 |
| **`R26_BLIND_P2` 问题一（`EXP-R26-02`）**：采集时刻预提交受限压缩诱发信息老化反转与零比特时钟剥离 | **已实测（开发集边界收窄）** | `4,096` 全局最优 $q^\star=4/9$ 与 $\rho^\delta>|\cos\eta_B|$ 成立；`SML2010` 证伪时钟混杂，`Gait #760` 获 `+30.46 pp` 双重差分并暴露周期重采样边界 |
| **`R26_BLIND_P4` 问题一**：带接收端侧信息与延迟反馈的 `1-bit` 环境突变 `TV==0` 失明与三臂 IDS 探测 | **仅有构造（反同质化储备）** | 具精确三臂信息导向采样构造，因与 `R23-01/R24-01/R25-01` 连续三轮同质化暂存待第七周期总评 |
| **`R26_BLIND_P2` 问题二**：整包共享功率归一化下选择近零信息小幅度特征的隐式功率控制 | **仅有构造（待测短题储备）** | 线性接收端证据—扰动交叉回放设计清晰，但显式两级功率分配基线在构造算例中直接占优（`11.31% < 12.65%`） |
| **`R26_BLIND_P3` 问题二**：协同感知突发发送耗尽后续无线机会时基于遮挡解除几何的主动静默预留 | **待测（缺公开硬件资源日志）** | 依赖特定车载无线电 MAC 静默动力学与多车负遮挡真值，暂列范围外/待数据候选 |
| **`R26_BLIND_P3` 问题一 & `R26_BLIND_P4` 问题二**：语音丢包补全重传排序反转 / 等单阶段率失真渐进前缀差异 | **文献与本分支已覆盖（淘汰）** | 分别已被本分支第 25 轮 `EXP-R25-02` 与第 20/24 轮 `EXP-R20-02/R24-02`（及 $O(\frac{\log n}{n})$ 渐近消失）覆盖 |

---

## 四、资源消耗、复算命令、公开文献链接与下一轮（第 27 轮）已就绪任务

- **本轮与累计资源消耗**：
  - `EXP-R26-02` 纯 CPU 运行 `4.82s`（`0.000` GPUh）；`EXP-R26-01` 单卡 `A800 GPU 0` 进程内 CUDA 耗时 `28.23s`（`0.008` GPUh），按最严格保守全进程墙钟 `315.99s` 计入 **`0.088` A800 GPU 小时**；
  - 6.0 GPU 小时滚动窗口累计已用：**`5.602 / 6.000` A800 GPU 小时**，当前剩余授权额度：**`0.398` A800 GPU 小时**。
- **可独立复现与复算命令（在仓库根目录执行）**：
  ```bash
  python3 experiments/r26_exact_stats.py
  python3 scripts/prepare_and_verify_r26_datasets.py
  python3 experiments/exp_r26_02_compression_induced_aoi_reversal/run_exp_r26_02.py --mode dev
  CUDA_VISIBLE_DEVICES=0 python3 experiments/exp_r26_01_hodge_curl_distributed_preference/run_exp_r26_01.py --mode dev
  python3 scripts/plot_r26_diagnostic.py
  ```
- **本轮核查使用的公开论文链接清单（通过 `literature-search-arxiv` 技能检索与全文核对）**：
  - https://arxiv.org/abs/0811.1067 （Jiang, Lim, Yao & Ye, *Statistical ranking and combinatorial Hodge theory*）
  - https://arxiv.org/abs/2609.22170 （Chawla, Thompson & Young, *Multiple latent orderings better predict language model preferences*）
  - https://arxiv.org/abs/2610.20089 （Lin 等, *When Pairwise Preferences Cycle: A Reliability-Anchored Preference Walk for Video GRPO*）
  - https://arxiv.org/abs/2610.21759 （Guo 等, *Model-Driven Deep Learning for Distributed Detection with Low-Bit Quantization*, *IEEE JSAC*）
  - https://arxiv.org/abs/2404.16281 （Shisher, Sun & Hou, *Timely Communications for Remote Inference*, *IEEE/ACM ToN*）
  - https://arxiv.org/abs/2410.08706 （Ari, Shisher, Sun & Uysal, *Goal-Oriented Status Updating for Real-time Remote Inference over Networks with Two-Way Delay*）
  - https://arxiv.org/abs/2508.07555 （Zhang, Sun & Ji, *Multimodal Remote Inference*）
  - https://arxiv.org/abs/2609.01131 （Wang & Dai, *From Source Reconstruction to Predictive State Preservation: An Information-Theoretic Framework for AI-Native Communication*）
  - https://arxiv.org/abs/2610.30493 （Stiles & Wornell, *Optimal Multitask Representations Under a Rate Constraint: An Information Bottleneck Analysis*）
  - https://arxiv.org/abs/2608.16227 · https://arxiv.org/abs/2611.09173 · https://arxiv.org/abs/2602.08260 · https://arxiv.org/abs/2604.00595 · https://arxiv.org/abs/2612.20277 · https://arxiv.org/abs/2610.33077
- **下一轮（第 27 轮 · 第七周期 `R25–R28` 第 3 轮）正在接续的任务**：
  - 第 27 轮与第 28 轮零背景中性空目录阶段 A+B 盲选题与 `0%` 本地资产权重盲评均已在后台独立完成只读未读冻结（`0` 次 Shell 调用，`r27_blind_freeze` `review_sha256 = f9c630c9a7416e55...`）；紧接本轮 GitHub 快进推送与 `git ls-remote` 核验后，立即在最新远端发布 SHA 之上逐字节锚定第 27 轮五份盲选原稿，吸纳 `R26-F01..F56` 全部防混杂准则（严禁双精度 `==0.0` 短路、强制配对随机方向、强制零比特侧信息/相位混杂基线）推进第 27 轮查重与实测！
