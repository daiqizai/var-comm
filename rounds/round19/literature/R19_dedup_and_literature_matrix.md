# 第 19 轮（开放科研探索第 4 轮 · 第五周期第 3 轮）历史查重、跨实例去重与核心先例全文核查矩阵（`R19_dedup_and_literature_matrix.md`）

- **时间因果前提（严守“先独立提问、再盲评锁盘、最后查历史与匹配资源”）**：本查重与文献核查矩阵严格在阶段 A+B 五份盲选与盲评原稿逐字节恒等提交锚定于 Git（提交 `3c146b8eb817f79b768dcf7ad19b8c27eef1232e`，直接父提交为第 18 轮已核验远端发布提交 `48521c08eb703f60f4a20456d6724682766b1fdc`，`5/5` 份文件 64 位 SHA-256 与字节长度 100% 恒等，`0` 附加字节）**之后**才启动执行。
- **检索工具与合规声明**：使用 `literature-search-arxiv` 技能（遵守 arXiv API 限速与使用条款 https://info.arxiv.org/help/api/index.html ，许可证通知已登记于 `.licenses/literature_search_arxiv_LICENSE.txt`）批量核实本轮四份盲选提案与独立盲评引用的全部 **27 篇 arXiv 论文**元数据，并对与本轮立项课题最接近的 **4 篇 2026 年核心论文**拉取全文（`arXiv:2612.13387` PDF 21 页全文、`arXiv:2610.13426` HTML 全文、`arXiv:2610.39709` HTML 全文、`arXiv:2602.03505` HTML 全文）核对其目标函数、定理与实验设置。

---

## 一、跨 18 轮历史（`R1–R18` + `R1-E`）与兄弟实例（实例 B / 实例 C 最新公开提交）去重比对矩阵

比对基线：
1. **本实例 A 全部历史**：`R1–R18` 全部已测与未测提案（共 23 项主机制实验）及 `R1-E` 历史审计台账；
2. **兄弟实例只读公开固定提交**：实例 B（`55773ea9cd8e56786975b75867c3a1edd11a6658`，自然上下文中的事实保护）与实例 C（`2278ba97a6445ff029a0be58552a23b8da2b154c`，最新公开至 `R53`：三视角高阶丢包、`VAR` 软接收与 `|K|TV/64` 分岔定理）。

| 匿名标识与原始提案文件 | 查历史前零资产盲评初排 | 科学问题、干预变量与核心可证伪预测 | 与本分支 `R1–R18` 及兄弟实例 B / C 的机制比对 | 查重后排序与名次变化原因 | 科学价值 / 现阶段可执行性分离裁决 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **[P-1](../proposals/R19_BLIND_P1_first_packet_accuracy_vs_refinement_value_coding.md)** | **第 1 名**<br>（`88.5 / 100`） | **未知下游查询下的选择性补传前缀编码悖论**：固定完整信源码本 $Z_{\mathrm{full}}$ 与完整包预测器不变，仅可逆重排“哪些完整码字共享同一个粗首包前缀 $M_1=\pi(Z_{\mathrm{full}})$”。预测：当样本中同时存在“补传可纠正截断误差”与“完整观测仍不可消除的固有信源歧义”，且仅允许比例 $b\in(0,1)$ 样本获得补传时，最大化首包独立任务准确率/交叉熵的前缀划分会混同两类不确定性，从而**严格限制最优选择性补传上限**（连续参数区间 $7/16 < q < 1/2$ 严格成立），即使接收端使用最优监督增益估计器（`CLIC`）与近似最优首包择码仍需主动牺牲首包准确率或显式编码可纠错性。 | • 与 `EXP-R3-02`（无选择性停止预算的弱视图精化）、`EXP-R6-02`（固定编码器下的马尔可夫停止）、`EXP-R8-01`（随机早截止危险率 $h$）、`EXP-R16-01`（无标签序列先验 MSE vs 边界探测）及实例 B、C **100% 零重合**（本分支从未干预“固定完整码本下的首包前缀划分对条件补传收益分布 $G(H)$ 尾部集中度的影响”）。 | **第 1 名**<br>（保持第 1） | **科学价值：极高（A+）**<br>**可执行性：立即可精确穷举 + 零暴露真实多问题验证 $\to$ 立项 `EXP-R19-01`** |
| **[P-3](../proposals/R19_BLIND_P3_asynchronous_receiver_upgrade_indifferent_grouping.md)** | **第 2 名**<br>（`86.9 / 100`） | **接收端非同步单侧升级下的历史压缩接口反转与三世界不可保护边界**：发送端短码 $M=e(X)$ 针对旧接收端本地推断 $U$ 训练并冻结；接收端单侧升级至逐原始观测 Blackwell 更强的本地表示 $V$（完整 $X$ 下 $A_V(X) > A_U(X)$）并在 $(M,V,Y)$ 上执行最优监督融合重训。预测：两种具有完全相同旧任务联合分布 $P(Y,M,U)$ 与新旧无标签日志 $P(M,U,V)$（仅三阶交互 $\mathbb{E}[YMV]$ 不同）的旧版最优编码可发生跨版本性能正负号反转；检验仅凭旧版低决策差异样本 $|d_0(x)|$ 的前瞻性改码能否在不损伤旧版的前提下降低跨未知升级族的最坏情况退化，正面对决**盲评第三世界不可保护反例 $s^{(3)}=(0.50,-0.30,-0.30,0.50)$** 与**旧版信源后验量化杀手基线 `KB1`**。 | • 与 `EXP-R3-01`（信道误码率改善时发送端随信道切换码本，无接收端本地传感器/模型 $U\to V$ 升级）、`EXP-R17-01`（无旧接收端 $U$ 且无新接收端有标签最优融合重训的无监督跨记录坐标辨认）及实例 B、C **机制、干预变量与可观察统计量均严格不同（零复现重合）**。 | **第 2 名**<br>（保持第 2） | **科学价值：极高（A+）**<br>**可执行性：立即可在真实双传感器同步穿戴集（`51` 人 `WISDM #507` + `22` 人 `HARTH #779`）上执行跨升级族前瞻盲测 $\to$ 立项 `EXP-R19-02`** |
| **[P-2](../proposals/R19_BLIND_P2_broadcast_joint_recipient_complementarity_reversal.md)** | **第 4 名**<br>（`79.7 / 100`） | **受限广播中等单车边际信息质量下的联合接收者互补性符号反转**：保持四车中每辆车获得精细补充包的边际概率恒为 $1/2$，仅改变信源端成对联合分配策略（$S_1=\frac{1}{2}(AB+CD)$ vs $S_2=\frac{1}{2}(AC+BD)$ vs $S_3=\frac{1}{2}(AD+BC)$），检验闭环学习控制交互是否产生超越静态损失曲率 $\ell''$ 与简短碰撞告警的状态依赖反转。 | • 与 `EXP-R11-02` / `EXP-R12-03`（等边际无线广播信道空间擦除相关性对多节点协同判定的价值）在数学交互量 $\Gamma = L_{11}+L_{00}-L_{10}-L_{01}$ 上相邻（物理信道相关 vs 信源主动联合排程），且盲评核实固定边际极值依赖（Puccetti & Wang 2015）与无外部性信息设计（Dughmi & Xu 2017）已覆盖静态数学骨架，突破需构建多车闭环控制仿真器。 | **第 3 名**<br>（由第 4 升至第 3，因 `P-4` 被本分支 R16–R17 已测实证直接覆盖） | **科学价值：中高（A-）**<br>**可执行性：需多智能体闭环运动控制仿真环境以剥离静态阈值曲率 $\to$ 列入跨轮储备池** |
| **[P-4](../proposals/R19_BLIND_P4_selection_pool_scope_criterion_reversal.md)** | **第 3 名**<br>（`80.7 / 100`） | **受限证据筛选范围 $M$ 的条件信息价值与检测准则反转**：从近期视觉 token 剪枝论文（`LAST` vs `The Relevance Trap` vs `Niu et al.`）的相反准则偏移出发，检验固定消息内容 $Z$ 下发送端搜索候选池大小 $M$ 的条件互信息 $I(Y;M\mid Z,Q)>0$ 及显式传输 $M$ 的等码率收益。 | • **与本分支已发表的第 16 轮 `EXP-R16-02` 及第 17 轮 `EXP-R17-03` 核心主实验高度重合！** 因盲选室 1 完全零背景隔离，独立重新发现了与 R16 `P-3` 同一方向的假设；而本分支已在 `COCO` 与 `OpenImages`（`CLIP` + `SigLIP2`）上实测证明显式传输 `1-bit` 搜索规模 $M\in\{4,64\}$ 仅带来 `1.95e-5 nats`（$p=0.488$，证伪 `H3`），反被发送端 `4-bit` 极值统计量大幅击败（与本轮盲评第 5.6 节 `1-bit` 似然比判决 `40.78% < 42.28%` 理论批驳完全吻合！）。 | **第 4 名（已覆盖归档）**<br>（由盲评第 3 降至末位归档） | **科学价值：已由本分支 R16–R17 实证证伪/解决**<br>**处置：归入已覆盖项（同时印证阶段 A 零背景物理隔离真实有效），不重复立项实验** |

---

## 二、核心先例与近两年（截至执行日）公开论文核查表（区分发表状态与核实深度）

### 2.1 围绕 `EXP-R19-01`（盲选 `P-1`：选择性补传前缀编码 vs 首包独立准确率冲突）的核心先例核查

| 论文标题、作者与时间 | 原始链接 | 发表状态与核实深度 | 先例已解释/覆盖的内容 | 本轮 `EXP-R19-01` 仍能检验的实质差异与最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **CLIC: Closed-Loop Iterative Communications for Split Inference**（Kim, Dhaouadi, Adjih, Gu, Achir，2026-12-08） | https://arxiv.org/abs/2612.13387<br>https://arxiv.org/pdf/2612.13387.pdf | 预印本 / Inria 研究报告 RR-9633；**已下载并精读 21 页完整 PDF（第 2.1.4 节与第 3.4 节式 7–8）** | 模块化顺序训练任务模型、补全器与单步监督增益估计器 $g_t(a)=L(f(\Phi(Z_{O_t})),y)-L(f(\Phi(Z_{O_t}^a)),y)$（式 8），首包固定发送整图四叉树均值根向量（式 7）。 | **最强接收端对手基线**：`CLIC` 固定首包表示不变，从未检验“按首包任务损失最优训练首包前缀是否反而摧毁式 (8) 增益估计器的条件可辨识性”。本实验将交叉拟合 `CLIC` 监督增益回归器作为**所有前缀共同配备的强接收端**！ |
| **Goal-Oriented Ordered Autoencoding for Successive Refinement in Progressive Communication (GO-OAE)**（Liao, Bega，2026-10-09） | https://arxiv.org/abs/2610.13426<br>https://arxiv.org/html/2610.13426 | 预印本；**已下载并核对完整 HTML 原文** | 直接优化固定前缀长度下的下游任务效用加权和，证明等价于加权条件信息瓶颈。 | **最强信源侧被挑战范式**：`GO-OAE` 默认各固定前缀的任务效用越高则渐进传输越好；`EXP-R19-01` 保持完整码本 100% 冻结，直接检验固定前缀最优性与按内容选择性补传最优性之间的严格冲突！ |
| **Bayes-Consistent Losses for Adaptive Inference in Classification**（Liu et al.，2026-10-29） | https://arxiv.org/abs/2610.39709<br>https://arxiv.org/html/2610.39709 | 预印本；**已下载并核对完整 HTML 原文** | 提出代价敏感合页损失联合训练本地分类器与级联路由器，证明贝叶斯一致性与无标签 PPI 校准。 | 该文在本地完整输入 $X$ 上训练级联路由器，无有限比特渐进前缀码率瓶颈，亦无发送端编码首包时未知接收端下游问题 $Q$ 的约束。 |
| **Progressive Learned Image Compression for Machine Perception (PICM-Net)**（Kim et al.，2025-12 / 2026-08 v2） | https://arxiv.org/abs/2512.20070 | 预印本；**已通过 arXiv API 核实元数据与正文机制** | 学习机器感知渐进码流，控制器以“当前预测是否正确”作为停止监督信号。 | “当前预测正确性 / 置信度”无法区分**补传可纠错截断模糊**与**完整观测仍模糊的固有歧义**；我们将置信度停止与 `CLIC` 监督收益回归同台对比。 |
| **Remote Inference over Dynamic Links via Adaptive Rate Deep Task-Oriented Vector Quantization (ARTOVeQ)**（Fishel et al.，2025-01） | https://arxiv.org/abs/2501.02521 | 预印本 / 会议论文；**已核实 arXiv 元数据与摘要** | 学习嵌套码本支持动态链路速率自适应任务推理。 | 按外生链路速率选择前缀深度，未研究内容依赖的选择性补传预算下首包划分对可纠错性识别的破坏。 |
| **On Optimal Quantization in Sequential Detection**（Fauß, Stein, Poor，2021-07） | https://arxiv.org/abs/2107.13412 | 已发表（IEEE TIT）；**已核实 arXiv 元数据** | 在主动序贯假设检验中联合刻画量化规则与停止检测器。 | 经典单假设序贯检验；未涉及固定完整多任务语义码本下的可逆首包前缀重排与近似最优首包择码基线。 |
| **Progressive Feature Transmission for Split Inference at the Wireless Edge**（Lan et al.，2021-12） | https://arxiv.org/abs/2112.07244 | 已发表（IEEE TWC）；**已核实 arXiv 元数据** | 基于增量不确定性下降与通信成本刻画特征渐进传输与停止规则。 | 按预计算重要性排序渐进传特征，未证明首包任务准确率最优性本身可严格压低自适应补传上限。 |
| **When Does Confidence-Based Cascade Deferral Suffice?**（Jitkrittum et al.，NeurIPS 2023） | https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html | 已发表（NeurIPS 2023）；**已核实公开会议记录** | 证明当后级专家同样会犯错时，单靠前级置信度做延迟决策次优，需估计后级相对收益。 | 在完整原始输入 $X$ 上做后处理路由，未把产生首包观测的受限信源前缀编码本身作为干预对象。 |

### 2.2 围绕 `EXP-R19-02`（盲选 `P-3`：接收端非同步单侧升级、无差异分组与三世界不可保护边界）的核心先例核查

| 论文标题、作者与时间 | 原始链接 | 发表状态与核实深度 | 先例已解释/覆盖的内容 | 本轮 `EXP-R19-02` 仍能检验的实质差异与最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **Generative Decompression: Optimal Lossy Decoding Against Distribution Mismatch**（Khosravirad et al.，2026-02-03） | https://arxiv.org/abs/2602.03505<br>https://arxiv.org/html/2602.03505 | 预印本；**已下载并精读完整 HTML 原文（第 V 节 Task-Aware Decoding Under Mismatch）** | 固定历史量化编码器不变，接收端利用真实分布/新侧信息执行贝叶斯条件期望或任务导向 MAP 最优解码，消除传统质心解码失配。 | **本实验的基准起点**：`EXP-R19-02` 要求升级后的接收端**已经执行 `Generative Decompression` 式的精确贝叶斯/有监督最优融合解码**，检验为何逐状态 Blackwell 更强的接收端升级在最优解码后仍会跌破旧版性能！ |
| **Federated Latent Space Alignment for Multi-user Semantic Communications**（Di Poce et al.，2026-02-19） | https://arxiv.org/abs/2602.17271 | 预印本；**已核实 arXiv 元数据与摘要** | 研究异构语义通信设备间的潜空间表示对齐与对齐开销。 | 本问题考察的不是未对齐表示失配，而是接收端完成最优监督重对齐后仍不可恢复的信源分组信息抵消。 |
| **Coarse-graining and the Blackwell Order**（Rauh, Banerjee, Olbrich, Jost, Bertschinger，2017-01） | https://arxiv.org/abs/1701.07602 | 已发表；**已核实 arXiv 元数据** | 讨论粗粒化操作与 Blackwell 信息序及决策价值之间的非单调关系。 | 给出一般信息序视角；`EXP-R19-02` 进一步加入完整旧任务分布 $P(Y,M,U)$ 与无标签双跑日志 $P(M,U,V)$ 不可辨识约束、最小改码率 $D_{\min}=20\%$ 及**盲评第三世界不可保护定理**，并在真实多传感器穿戴升级族上检验前瞻性改码对决旧后验量化 `KB1`。 |
| **Robust Aggregation of Correlated Information**（de Oliveira, Ishii, Lin，2021-05） | https://arxiv.org/abs/2106.00088 | 已发表（Econometrica）；**已核实 arXiv 元数据** | 未知跨信息源相关结构时的极小化极大鲁棒聚合（常退化为仅依赖单一最强源）。 | 启发盲评构造第三世界反例 $s^{(3)}$：当未来升级不确定集足够宽时，任何严格保持历史联合分布的编码均无法消除退化，必须在真实升级族中实测“前瞻性低差异样本改码 vs 旧后验量化 `KB1`”的真实胜负！ |
| **Multimodal Learning Without Labeled Multimodal Data: Guarantees and Applications**（Liang et al.，ICLR 2024） | https://arxiv.org/abs/2306.04539 | 已发表（ICLR 2024）；**已核实 arXiv 元数据** | 利用单模态有标签数据与无标签配对数据给出多模态协同交互上下界。 | 未涉及固定有限比特历史最优编码器在接收端单侧升级后的性能反转与前瞻性信源改码。 |
| **Towards Backward-Compatible Continual Learning of Image Compression**（Duan et al.，CVPR 2024） | https://arxiv.org/abs/2402.18862 | 已发表（CVPR 2024）；**已核实 arXiv 元数据** | 编解码器升级时保持历史压缩码流可解码重构。 | 关注码流语法/重构向后兼容，未研究旧消息可完美读取但与新版更强接收端本地侧信息发生互补性抵消的决策退化。 |
| **A Case for Backward Compatibility for Human-AI Teams**（Bansal et al.，2019-06） | https://arxiv.org/abs/1906.01148 | 已发表（HCOMP 2019）；**已核实 arXiv 元数据** | AI 模型单独准确率提升时因错误分布改变可能损害既有下游人类决策者表现。 | 该文下游为无法最优重训练的固定人类心智模型；`EXP-R19-02` 中下游接收端允许在 $(M,V,Y)$ 上做**完全最优贝叶斯/监督融合重训**，退化纯粹源于受限信源编码把对旧版无差异而对新版反号的观测合并！ |
| **Semi-Supervised Single- and Multi-Domain Regression with Multi-Domain Training**（Michaeli, Eldar, Sapiro，2012-03） & **On Perfect Privacy**（Rassouli et al.，2017-12） | https://arxiv.org/abs/1203.4422<br>https://arxiv.org/abs/1712.08500 | 已发表；**已核实 arXiv 元数据** | 部分联合分布下的最小均方/最坏情况估计与条件分布零空间线性规划。 | 作为数学工具先例明确承认，不将零空间参数化本身宣称为原创。 |

### 2.3 本轮 `literature-search-arxiv` 核查涉及的全部公开论文 URL 汇总清单（共 27 篇 arXiv + 会议/期刊原始链接）
1. https://arxiv.org/abs/2612.13387 （及全文 PDF https://arxiv.org/pdf/2612.13387.pdf ）
2. https://arxiv.org/abs/2610.13426 （及全文 HTML https://arxiv.org/html/2610.13426 ）
3. https://arxiv.org/abs/2610.39709 （及全文 HTML https://arxiv.org/html/2610.39709 ）
4. https://arxiv.org/abs/2602.03505 （及全文 HTML https://arxiv.org/html/2602.03505 ）
5. https://arxiv.org/abs/2512.20070
6. https://arxiv.org/abs/2501.02521
7. https://arxiv.org/abs/2112.07244
8. https://arxiv.org/abs/2107.13412
9. https://arxiv.org/abs/1802.08218
10. https://arxiv.org/abs/2602.17271
11. https://arxiv.org/abs/1701.07602
12. https://arxiv.org/abs/2106.00088
13. https://arxiv.org/abs/2306.04539
14. https://arxiv.org/abs/2402.18862
15. https://arxiv.org/abs/1906.01148
16. https://arxiv.org/abs/1712.08500
17. https://arxiv.org/abs/1203.4422
18. https://arxiv.org/abs/2607.27952
19. https://arxiv.org/abs/2612.34553
20. https://arxiv.org/abs/2612.38367
21. https://arxiv.org/abs/2612.10361
22. https://arxiv.org/abs/2612.38347
23. https://arxiv.org/abs/2610.34375
24. https://arxiv.org/abs/2604.00701
25. https://arxiv.org/abs/2605.10904
26. https://arxiv.org/abs/2609.29456
27. https://arxiv.org/abs/2612.00538
