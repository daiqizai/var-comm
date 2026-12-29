# 第 16 轮开放科研探索：历史/跨实例查重与近期原文核实矩阵（`R16_dedup_and_literature_matrix.md`）

- **时间顺序与隔离声明**：本文件严格在 **5 项无项目提示盲选原始提案冻结**（`2026-12-29T23:32:51+08:00` 至 `2026-12-29T23:35:33+08:00`；匿名打乱包冻结 `2026-12-29T23:40:41+08:00`，SHA-256 `4c4c92e18bbcf72b8697bb42ed9da9c1121858ec440157933d2f6766a20d0e2d`）以及 **无项目背景独立盲评初排报告冻结**（`2026-12-29T23:57:37+08:00`，本地资产复用权重 `0%`，SHA-256 `fca653fac92210ccf063ae308d66157e810bd38cc63330b9094580923265c9d1`）**之后**编制。
- **公开文献检索工具合规声明**：本轮在无背景盲评在线查新基础上，使用 `literature-search-arxiv`（`uv` 限速脚本）核验全部 10 篇 2025–2026 年关键 arXiv 预印本/录用论文元数据并拉取 4 篇核心近期论文完整 HTML 全文（`arXiv:2612.34553`、`arXiv:2610.13426`、`arXiv:2610.16328`、`arXiv:2611.07946`），同时核对会议/期刊正式出版版本。所有参考论文与数据源官方链接均完整列于第三节。

---

## 一、五项盲选候选与本分支历史（R1–R15 + R1-E 历史审计）及跨实例公开固定版本查重表

跨实例比对严格仅只读引用远端已发布固定提交：
- **本分支（实例 A）**：`explore/semcom-scientific-loop-20261227` @ `646a7191b867dc55283a0e20bc15dbef1e3c9322`（R1–R15 及 [R1_E_history_and_data_audit.md](../../round1/audits/R1_E_history_and_data_audit.md) 历史谱系）
- **兄弟分支（实例 B 公开固定提交）**：`feat/autonomous-semcom-labnew` @ `55773ea9cd8e56786975b75867c3a1edd11a6658`（`R001–R021`：整牌超低预算关键事实保护与 `GF(16)` 陪集边信息编码）
- **兄弟分支（实例 C 公开固定提交）**：`explore/semcom-lead-20261227` @ `4ee0d1bac0833d025f772b43cf5bc5c56f256407`（`R1–R49`：多视角高阶丢包协同融合与 `VAR` 条件熵软接收）

| 匿名编号与提案存档 | 不含模型名的一句话科学问题 | 盲评初排（查历史前，`0%` 本地资产权重） | 与实例 A（R1–R15 + R1-E）查重比对 | 与实例 B / C 公开提交查重比对 | 查重后排序、名次变化原因与科学价值 vs 现阶段可执行性拆分 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **[P-1](../proposals/R16_BLIND_P1_prior_vs_decision_ambiguity.md)** | 当接收端只能从无标签有限通信消息中在线学习环境先验变化并同时对当前样本立即做出判断时，为什么让当前环境分布估计更准确（平方误差更低）反而会使后续样本分类更差，且何时能事先预测值得为未来决策牺牲即时判断精度？ | **第 2 名**<br>（`88.00`；长期纵深 `92` 居首，盲评列为第一高潜力理论方向） | **零重合（`0%`）**：R1–R15 从未研究无标签序列先验适应或参数估计误差与后续决策边界歧义的反转；`R1-E` 中 `prior_override` / `receiver_memory` 仅研究动作跳变重置检测（`0->1->0`），未涉及受限量化观测下的分布估计与未来分类效用背离。 | **零重合（`0%`）**：实例 B 与实例 C 公开摘要均无无标签类别比例在线学习或参数估计精度 vs 决策歧义排序反转研究。 | **查重后第 1 名（`#2 -> #1`，入选 `EXP-R16-01`）**<br>• **名次上升原因**：跨三实例与全部历史 100% 零重合，通信约束移除后现象严格归零（完整上传消解跨样本先验学习增量），且盲评列为长期纵深最高方向。<br>• **科学价值**：**极高（A+）**<br>• **现阶段能否执行**：**立即可执行**（引入两套零历史暴露公开新数据，含真实连续时间流自然先验漂移与误判代价翻转干预）。 |
| **[P-3](../proposals/R16_BLIND_P3_sender_search_pool_selection_bias.md)** | 当通信预算只允许发送端上报极少量最相关局部证据时，发送端内部搜索的候选空间越大，是否越容易在目标实际不存在时诱导接收端产生高置信误报，且固定已发送消息后描述搜索过程本身是否具有超越阈值校准与端侧极值校正的通信价值 $I(Y;M\mid Z,Q)$？ | **第 3 名**<br>（`83.40`；判别实验质量 `91` 居次，盲评列为第二高潜力方向） | **零重合（`0%`）**：`R1-E` 中 `pilot4` 仅研究接收端跨轮 HARQ 早停风险控制，`EXP-R10-02` 仅研究接收端三字段单据选择显示；全历史从未研究**发送端不可见搜索池规模 $M$ 引发的择优误报（赢家诅咒）**及同一编码视觉消息上的选择过程元信息价值。 | **零重合（`0%`）**：实例 B（固定整牌编码）与实例 C（多视角固定包擦除融合）均未涉及发送端空间候选搜索规模变化或选择过程元信息。 | **查重后第 2 名（`#3 -> #2`，入选 `EXP-R16-02`）**<br>• **名次上升原因**：与全部历史及兄弟实例完全正交，直接切入 2025–2027 视觉筛选实证分歧，且交叉随机化实验（`M=4` vs `M=64` vs `4x16` 复制填充、同源 vs 跨族模型、真实/隐藏/打乱/推断 $M$ 与端侧极值校准）正负结果皆有强机制判别力。<br>• **科学价值**：**高（A）**<br>• **现阶段能否执行**：**立即可执行**（在零历史暴露自然多目标图像与外部人工核验困难负例集上运行真实冻结视觉语言骨干与字节计费实验）。 |
| **[P-2](../proposals/R16_BLIND_P2_progressive_priority_reversal.md)** | 当信源识别能力、接收端边信息熵以及每个固定码率下的独立最优风险均相同时，仅改变信源混淆与接收端候选配对图的相对结构能否产生不可消除的渐进前缀遗憾，并使信源准确率提升反而移动和反转最优首段编码策略？ | **第 1 名**<br>（`90.90`；离散码表穷举与通信因果性最干净） | **局部邻域相邻（新预测未覆盖）**：第 3 轮 `EXP-R3-02`（`UCI MFeat #72`）曾测试接收端私有弱视图下的两层渐进不可精化性，在连续特征上仅得 `+0.24 / +0.51 pp`（`Holm p=1.00`）而被淘汰；但 `EXP-R3-02` 未控制各档独立最优风险相等，也未检验信源准确率提升驱动切换点 $p^*(\epsilon)=\frac{2\epsilon}{1+2\epsilon}$ 移动的新预测。 | **题材邻域相邻**：实例 B `R020–R022` 正深耕接收端边信息混淆图与混合前缀-陪集编码（侧重整牌字符保真而非等单码率最优下的中断切换边界）。 | **查重后第 3 名（`#1 -> #3`，保留高价值新预测待测项）**<br>• **名次下调原因**：虽然其“等单码率最优下的准确率驱动切换点移动”确属未测新预测，但本分支 `EXP-R3-02` 软视图渐进无损先例恰好触及盲评第 4.2 节指出的头号改判条件（“若保留完整软表示后结构性渐进损失普遍消失，则直接将 P-1 调至第一名”），且与实例 B 边信息题材相邻；故本轮优先将两个实验位交给 100% 零重合的 `P-1` 与 `P-3`，将 `P-2` 的“硬判决 vs 等比特软后验渐进前缀决胜实验”作为独立保留候选。<br>• **科学价值**：**高（A）**<br>• **现阶段能否执行**：**可执行（列为下一阶段决胜备选，不混同淘汰）**。 |
| **[P-5](../proposals/R16_BLIND_P5_competitive_silence_threshold.md)** | 在零丢包且共享固定上报配额时，远处候选的竞争抬高入选门槛是否会改变“某位置未被上报”的统计含义，导致接收端过早终止真实目标轨迹？ | **第 4 名**<br>（`82.20`；与 `P-3` 构成对偶的选择过程推断问题） | **零重合（`0%`）**：历史轮次未研究共享配额内生排名删失对未上报位置条件后验的影响。 | **零重合（`0%`）**：实例 B/C 均未研究零丢包 Top-$K$ 竞争性沉默阈值漂移。 | **查重后第 4 名（`#4 -> #4`，保留为 `P-3` 的对偶跟进备选）**<br>• **名次维持原因**：盲评查明 Vasconcelos & Mitra (2020/2024) 极值调度、Hoff 等 (2013) 固定名额提名似然及 Kou 等 (2026-11) 沉默后验已覆盖大部分一般删失机制，且其核心问题（选择过程元信息是否优于从已发消息推断）可先由干预更干净的对偶项 `P-3` 低成本探明。<br>• **科学价值**：**中高（B+）**<br>• **现阶段能否执行**：**需下载多 GB 连续协同跟踪序列（`V2X-Seq`），列为条件性储备**。 |
| **[P-4](../proposals/R16_BLIND_P4_lossless_codelength_learning_bias.md)** | 当所有送达样本均无损恢复且每窗口标签数与更新时刻完全匹配时，仅因高学习价值样本的无损码长更长而更容易错过上传截止期，是否会系统性拖慢在线持续学习对新环境的适应？ | **第 5 名**<br>（`77.75`） | **零重合（`0%`）**：历史轮次未研究无损码长与持续学习样本价值的协方差选择偏差。 | **零重合（`0%`）**：实例 B/C 均未涉及在线持续学习上传截止期偏差。 | **查重后第 5 名（`#5 -> #5`，保留为条件性储备候选）**<br>• **名次维持原因**：Dahan 等 (`arXiv:2605.02043v3`, 2026-10) 与 Murray 等 (`arXiv:1612.03319`) 已建立数据相关延迟导致慢样本代表不足的一般机制，需先在长时流数据上验证可实现无损码长干预的独立因果量级。<br>• **科学价值**：**中高（B+）**<br>• **现阶段能否执行**：**可执行低成本离线无损码长相关性诊断，暂缓重型流式训练**。 |

---

## 二、入选实测两项课题（`EXP-R16-01` = `P-1`，`EXP-R16-02` = `P-3`）的最近两年工作与经典先例核对表

严格区分：**[已发表]**（同行评议期刊/会议正式论文）、**[已录用预印本]**（arXiv 注明已被顶会录用并核对 HTML/PDF 全文）、**[预印本全文核实]**（arXiv 预印本，已下载 HTML/PDF 全文核对公式与实验）、**[摘要/元数据核实]**。

### 2.1 `EXP-R16-01`（`P-1`：无标签有限消息序列先验学习与未来决策边界歧义反转）

| 论文 / 先例与证据状态 | 原始链接 | 先例已解释的内容 | 尚缺的关键证据（本轮判别空间） | 最强简单对照 / 竞争对手 |
| :--- | :--- | :--- | :--- | :--- |
| **Huang 等 (NeurIPS 2024)**<br>`[已发表·全文核实]` | https://proceedings.neurips.cc/paper_files/paper/2024/file/c59f05d7ab3638b138cc61f32e1a7cd1-Paper-Conference.pdf | 证明贝叶斯实验设计中最大化参数互信息（EIG）与最大化下游决策效用（Expected Decision Utility）可选择完全不同的实验。 | 该文实验本身不承担逐样本实时任务判决，也无通信码率瓶颈；未回答“每条 1-bit 消息必须同时判决当前样本并为未来样本学习无标签类别比例”时的当前机会成本与环境持续期阈值 $T^*$。 | 参数平方误差最小化排程 `MinPriorMSE` |
| **Jeong 等 (UAI 2026, PMLR v337)**<br>`[已发表·全文核实]` | https://proceedings.mlr.press/v337/jeong26a.html | 分析在线标签偏移（Online Label Shift）下的辅助分类器校准与有限样本估计误差传播。 | 假定接收端直接观测完整本地分类器输出，未把“接收端用于估计先验的统计观测本身受 1-bit 信源编码规则选择控制”作为设计变量。 | 轮换均匀探测排程 `RoundRobin` + 在线贝叶斯先验更新 |
| **Zheng 等 (2026-10)**<br>`[预印本全文核实]` | https://arxiv.org/abs/2610.16328 | 建立有向信息瓶颈（Variational Directed Information Bottleneck）刻画多步任务通信中的历史增量信息与跨步冗余（全文 HTML `115,651` 字符已核对）。 | 优化压缩率与当前步交叉熵，未揭示也未测试“历史消息使环境参数估计误差更低、却因与下一步量化器决策边界正交而使分类准确率严格更差”的反转与预判准则。 | 最佳静态单比特量化器 `BestFixed_1Bit`（配在线先验更新） |
| **Wang & Dai (2026-09)**<br>`[摘要/元数据核实]` | https://arxiv.org/abs/2609.01131 | 提出从信源重建转向未来预测状态保真的 AI 原生通信信息论框架。 | 概念框架层面讨论预测充分状态，未给出无标签类别比例漂移下的有限比特排程反转反例或跨任务代价翻转实测。 | **盲评杀手基线**：基于未来决策边界权重的加权先验判据 `BoundaryWeighted_Criterion` 与一步前瞻在线自适应选择 `Online_BoundaryVoI` |
| **Shen, Varshney & Zhu (2012) & Barnes, Han & Özgür (JMLR 2020)**<br>`[已发表·经典先例]` | https://arxiv.org/abs/1209.4246<br>https://www.jmlr.org/papers/volume21/19-737/19-737.pdf | 给出未知先验下的分布式贝叶斯量化检测更新框架，以及 1-bit 分布估计的最优分组符号探测方案。 | 经典框架未分离“总体参数估计 MSE 最优”与“后续受限消息分类风险最优”何时发生反转，亦未在自然连续时间漂移流上检验跨任务误判代价翻转的可预测性。 | 无历史记忆逐样本独立判决 `NoMemory_Myopic`（切断跨样本学习路径的因果对照） |

### 2.2 `EXP-R16-02`（`P-3`：发送端候选搜索池规模择优误报与选择过程元信息通信价值 $I(Y;M\mid Z,Q)$）

| 论文 / 先例与证据状态 | 原始链接 | 先例已解释的内容 | 尚缺的关键证据（本轮判别空间） | 最强简单对照 / 竞争对手 |
| :--- | :--- | :--- | :--- | :--- |
| **Song 等 (2026-12-21, Accepted to AAAI 2027)**<br>*The Relevance Trap*<br>`[已录用预印本·全文HTML核实]` | https://arxiv.org/abs/2612.34553 | 全文 HTML（`100,881` 字符，含附录 A–K）核实：在 `POPE` 困难负例（`1,500` 负例）上，`CDPruner`（`576->64`）虽使 F1 从 `84.2` 升至 `84.5`，但误报从 `133`（`8.87%`）增至 `217`（`14.47%`）；附录 H 用阈值扫描表明纯相关性筛选相对全量输入的误报变化相当部分可由工作点移动解释，并通过恢复上下文缓解误报。全文检索确认 **`0` 处涉及改变发送端搜索池规模 $M$ 或传输搜索过程元信息**。 | 未将“发送端看过多少候选 $M$”与“接收端实际收到多少字节 $Z$”解耦；未检验在**完全相同的已编码视觉消息 $Z$** 上，搜索规模 $M$ 是否携带无法被全局重定阈值消解的判别信息 $I(Y;M\mid Z,Q)>0$。 | `Hidden_M_Calibrated`（混合规模校准接收机，已包含最优全局阈值与斜率校准） |
| **Lee 等 (2026-12-07, Accepted to AAAI 2027)**<br>*ReCaP*<br>`[已录用预印本·元数据与正文核实]` | https://arxiv.org/abs/2612.10361 | 指出按问题相关性筛选视觉单元有利于目标存在样本、损害目标缺席样本，并在单机内部按平均查询可靠性混合显著性与相关性分数。 | 单机内部固定总视觉单元池（如 `576`），不存在发送端私有搜索范围变化与边云受限比特消息解释失配问题。 | `Duplicate_4x16_Control`（将 4 个独立区域微平移复制 16 倍凑满 64 索引，分离独立极值干扰项与索引数量） |
| **Tan 等 (2026-04 / 2026-10 v4)**<br>`[预印本核实]` | https://arxiv.org/abs/2604.12035 | 研究视觉裁剪下的置信度校准（POPE 总体 ECE `0.040->0.007`），并以风险控制决定是否追加传输更多视觉单元。 | 聚焦“追加发送更多视觉内容”，未检验固定视觉载荷不变时**1 比特搜索过程元信息** vs **等成本视觉字节增加**的效率边界。 | `EqualBit_Visual_Plus`（不传 1-bit $M$，把额外预算直接给视觉 JPEG 载荷）与 `Inferred_M_From_Z`（零额外比特从已收消息推断竞争/极值强度） |
| **Azizian & Bajić (Accepted to IEEE ICME 2026)**<br>`[已录用预印本·核实]` | https://arxiv.org/abs/2604.00314 | 按问题保留相关区域并平滑背景，在多种图像编码器上实测节省 `25.88%–48.78%` 平均码率。 | 仅汇报总体问答得分与码率节省，未拆解目标不存在（$Y=0$）时扩大前端搜索范围带来的误报膨胀与同源/跨族模型偏差耦合。 | **盲评头号杀手基线**：`Sender_EV_Calibrated_Score`（发送端用负例校准集经验极值分布 $\hat u_M(z)=1-\widehat F_{0,M}(z)$ 在源端完成去偏并量化发送） |
| **Baldassi, Megna & Burr (PLOS Biology 2006) & Haghtalab 等 (ITCS 2024)**<br>`[已发表·跨学科经典先例]` | https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.0040056<br>https://arxiv.org/abs/2205.13461 | 视觉心理物理学证明干扰项数量增加会放大最大值规则下的错误感知强度与错误高置信度；博弈/说服理论分析从多信号择优上报时的接收端去偏。 | 真实多模态神经网络之间具有强共享表征偏差（同模型 `CLIP->CLIP` vs 跨架构 `CLIP->SigLIP2`）且视觉局部存在空间相关；尚无实证测量共享神经偏差对赢家诅咒误报的放大倍数，以及源端极值校准能否完全替代搜索过程元信息。 | 同模型接收机 vs 跨族异构接收机配对对照 + 随机裁剪 `Random_1_of_M` 负对照 |

---

## 三、本轮核查与引用的全部公开文献及数据源官方 URL 清单

### 3.1 近期核心论文与预印本（2024–2027）
1. Song et al., *The Relevance Trap: Self-Confirmation Drives Hallucination in Visual Token Pruning* (Accepted to AAAI 2027, arXiv 2026-12-21, full-text HTML verified): https://arxiv.org/abs/2612.34553
2. Lee et al., *How Far Should a VLM Rely on the Query? Calibrating the Reliability of Query Relevance for Visual Token Pruning* (Accepted to AAAI 2027, arXiv 2026-12-07): https://arxiv.org/abs/2612.10361
3. Tan et al., *Confidence under Visual Token Pruning: Removed Evidence and Risk-Controlled Token Budgets for MLLMs* (arXiv 2026-10 v4): https://arxiv.org/abs/2604.12035
4. Zhang et al., *CDPruner / Conditional Diversity Visual Token Pruning* (NeurIPS 2025): https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf
5. Azizian & Bajić, *Prompt-Guided Prefiltering for VLM Image Compression* (Accepted to IEEE ICME 2026, arXiv 2026-03-31): https://arxiv.org/abs/2604.00314
6. Yang et al., *LAST* (arXiv 2026-07): https://arxiv.org/abs/2607.27952
7. Huang et al., *Decision-Oriented Bayesian Experimental Design* (NeurIPS 2024): https://proceedings.neurips.cc/paper_files/paper/2024/file/c59f05d7ab3638b138cc61f32e1a7cd1-Paper-Conference.pdf
8. Jeong et al., *Online Label Shift Adaptation and Calibration* (UAI 2026, PMLR v337): https://proceedings.mlr.press/v337/jeong26a.html
9. Zheng et al., *More Interactions Make Communications More Efficient: A Directed Information Bottleneck Approach to Task-Oriented Communication* (arXiv 2026-10-12, full-text HTML verified): https://arxiv.org/abs/2610.16328
10. Wang & Dai, *From Source Reconstruction to Predictive State Preservation: An Information-Theoretic Framework for AI-Native Communication* (arXiv 2026-09-01): https://arxiv.org/abs/2609.01131
11. Li et al., *Tackling Distribution Shifts in Task-Oriented Communication* (arXiv 2024-05): https://arxiv.org/abs/2405.09514
12. Tenzin & Zangmo (Preprints.org 2026-12-25): https://www.preprints.org/manuscript/202612.2776
13. Fishel et al., *Remote Inference over Dynamic Links via Adaptive Rate Deep Task-Oriented Vector Quantization* (arXiv 2025-01-05): https://arxiv.org/abs/2501.02521
14. Liao & Bega, *Goal-Oriented Ordered Autoencoding for Successive Refinement in Progressive Communication* (arXiv 2026-10-09, full-text HTML verified): https://arxiv.org/abs/2610.13426
15. Miguet et al., *Operational Indirect Rate-Distortion Functions for Classification Tasks* (arXiv 2026-11-05, full-text HTML verified): https://arxiv.org/abs/2611.07946
16. Enttsel & Corlay, *Model-Aware Rate-Distortion Benchmarks and Operating-Point Information Requirements for Task-Oriented Source Coding* (arXiv 2026-12-07): https://arxiv.org/abs/2612.11365
17. Haghtalab et al., *Communicating with Anecdotes* (ITCS 2024 / arXiv): https://arxiv.org/abs/2205.13461
18. Kou et al., *Silence-Conditioned Posterior Estimation* (Electronics 2026-11): https://www.mdpi.com/2079-9292/15/22/5332
19. Vasconcelos & Mitra, *Extremum Information Transfer / Observation-Driven Scheduling* (2020 / 2024): https://doi.org/10.3389/fcpxs.2024.1322785
20. Dahan et al., *Bringing Order to Asynchronous SGD* (arXiv 2026-10 v3): https://arxiv.org/abs/2605.02043

### 3.2 经典理论与跨学科先例
21. Equitz & Cover, *Successive Refinement of Information* (IEEE TIT 1991): https://isl.stanford.edu/~cover/papers/transIT/0269equi.pdf
22. Tian & Diggavi, *Multistage Successive Refinement for Wyner-Ziv Source Coding* (IEEE TIT 2007): https://arxiv.org/abs/cs/0605001
23. Koulgi et al., *On Zero-Error Source Coding With Decoder Side Information* (IEEE TIT 2003): https://scl.ece.ucsb.edu/sites/default/files/publications/d03_3_0.pdf
24. Shen, Varshney & Zhu, *Distributed Bayesian Detection Under Unknown Observation Statistics* (arXiv 2012): https://arxiv.org/abs/1209.4246
25. Barnes, Han & Özgür, *Fisher Information under Local Differential Privacy / Communication Constraints* (JMLR 2020): https://www.jmlr.org/papers/volume21/19-737/19-737.pdf
26. Yüksel, *Optimal Causal Coding of Partially Observed Markov Sources* (arXiv 2010 / IEEE TIT): https://arxiv.org/abs/1010.4824
27. Baldassi, Megna & Burr, *Visual Clutter Causes High-Confidence Errors* (PLOS Biology 2006): https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.0040056
28. Hoff et al., *Likelihoods for Fixed Rank Nomination Networks* (2013): https://arxiv.org/abs/1212.6234
29. Murray et al., *Anytime Monte Carlo / Length Bias* (2021): https://arxiv.org/abs/1612.03319

### 3.3 公开数据集官方来源
30. UCI Statlog (Landsat Satellite) Dataset #146 (CC-BY-4.0): https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite
31. UCI Covertype (USFS/USGS Forest CoverType) Dataset #31 (CC-BY-4.0): https://archive.ics.uci.edu/dataset/31/covertype
32. UCI Room Occupancy Estimation Dataset #864 (CC-BY-4.0，前置数据审计发现 7 天中 4 天为圣诞假期 `100%` 空置单类 `0`、仅 2 天含类别 `1`，不满足跨划分多类自然漂移条件，已在实验前主动否决弃用): https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation
33. MS-COCO 2017 Official Dataset: https://cocodataset.org/
34. Open Images Dataset V6/V7 Official Human-Verified Image Labels & Bounding Boxes: https://storage.googleapis.com/openimages/web/index.html
