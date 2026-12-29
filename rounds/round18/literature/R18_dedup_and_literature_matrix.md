# 第 18 轮开放科研探索：历史/跨实例查重与近期原文核实矩阵（`R18_dedup_and_literature_matrix.md`）

- **时间因果与全长 64 位 SHA-256 逐字节锚定声明（彻底闭合 `R17-F01` 与 `R16-F46`）**：
  1. 第 18 轮阶段 A 四间中性空目录零项目背景盲选题室（`4/4` 间本地 Shell 调用均为 `0`）、去作者随机乱序匿名冻结包（`seed = 1801001`，`2026-12-30T04:34:30+08:00`，`packet_sha256 = 408048e1fc2262508e22433b1ecd9f0505d03a7cbbeef25fd47bcb29e92e7799`）与阶段 B 无项目背景独立盲评初排报告（`2026-12-30T04:56:50+08:00`，本地资产复用权重严格为 `0%`，本地 Shell 调用 `0` 次，`sha256 = 0e209fae834acfefed6146a5ae3cfc052ff50c34ac23254ae7853ff546f43468`）已在任何第 18 轮历史查重与数据下载启动前，经程序逐位校验完整 64 位 SHA-256 100% 相等后独立提交固化于 Git 提交 **`d292f1a55fcb29bc828413ba98484321dc425b64`**（父提交为第 17 轮发布提交 `9bdb1ccf8b485f56ef03af1cc89d46c5c7534b65`）。
  2. 本查重与原文核实矩阵严格在上述独立 Git 锚定提交之后编制。
- **公开文献检索工具合规声明**：本轮使用 `literature-search-arxiv`（`uv` 限速脚本，遵循 https://info.arxiv.org/help/api/index.html 使用条款）核验 **26 篇**核心 arXiv 论文元数据，并下载精读了 **4 篇最接近的 2026 年核心预印本完整全文**（`arXiv:2611.02405` *MirrorComm* 完整 6 页 PDF、`arXiv:2605.25284` 完整 HTML `49,156` 字符、`arXiv:2610.17763` 完整 HTML `105,787` 字符、`arXiv:2610.29587` 完整 HTML `77,363` 字符）。所有使用的论文与公开数据集官方 URL 完整列于第三节。

---

## 一、四项盲选候选与本分支历史（R1–R17 + R1-E）及跨实例公开固定版本查重表

跨实例比对严格仅只读引用远端已发布固定提交：
- **本分支（实例 A）**：`explore/semcom-scientific-loop-20261227` @ `9bdb1ccf8b485f56ef03af1cc89d46c5c7534b65`（R1–R17 及 [R1_E_history_and_data_audit.md](../../round1/audits/R1_E_history_and_data_audit.md)）
- **兄弟分支（实例 B 公开固定提交）**：`feat/autonomous-semcom-labnew` @ `55773ea9cd8e56786975b75867c3a1edd11a6658`（`R001–R021`：整牌超低预算关键事实保护与 `GF(16)` 陪集边信息编码）
- **兄弟分支（实例 C 最新公开固定提交）**：`explore/semcom-lead-20261227` @ `2278ba97a6445ff029a0be58552a23b8da2b154c`（`R1–R53`：双路径多视角丢包分叉解析定理 `R53-C1 v2` 与 `VAR` 盲路由自适应软接收 `R52-V1`）

| 匿名编号与逐字节恒等存档 | 不含模型名的一句话科学问题 | 查历史前盲评初排（`0%` 资产权重） | 与实例 A（R1–R17 + R1-E）查重比对 | 与实例 B / C 公开固定提交查重比对 | 查重后排序、名次变化原因及“科学价值 vs 现阶段可执行性”分离 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **[P-1](../proposals/R18_BLIND_P1_bidirectional_protocol_rare_exception_loss.md)** | 当澄清追问与回答共用有限通信预算时，仅提升接收端在另一类无关任务上的上下文补全能力，是否会通过改变双方学到的最优双向协议，使一批完全未获新增信息的罕见关键误解反而失去恢复机会？ | **第 1 名**<br>（`84.25/100`） | **零重合（`0%`）**：`EXP-R3-01`（信道升级单向粒度不相容）、`EXP-R5-01/R7-02/R8-01`（随机早截止危险率相变）与 `EXP-R11-01`（完美感知码本增比特遗忘）均作用在**同一任务自身**；全历史从未研究**仅升级无关任务组 B 的接收端侧信息而通过共享双向预算重分配对完全未触碰任务组 A 的罕见高代价例外造成连带坍缩**，更未检验准确率、最大后验与后验熵完全匹配下的尾部 vs 中部升级分岔。 | **零重合（`0%`）**：实例 B 的陪集边信息编码保护同一图像局部事实，实例 C（含最新 `R53`）研究固定三视角丢包融合与 `VAR` 软解码，均无跨任务双向澄清预算挤占机制。 | **查重后第 1 名（`#1 -> #1`，入选 `EXP-R18-01`）**<br>• **名次不变原因**：跨三实例与 17 轮历史 100% 零重合，盲评独立重建出熵匹配闭合信号表（$d\approx 1.7588590071$）与代价切换律 $q^*=(c-2)/2$，移除通信预算瓶颈（4 bit 或免费反向位）后负外部性严格消失。<br>• **科学价值**：**极高（A+）**<br>• **现阶段可执行性**：**立即可高功效执行**（在全新外部公开集 `DS-EXT-UCI-LETTER-59`［`val=40` 簇］与真实罕见航天器阀门故障集 `DS-EXT-UCI-SHUTTLE-148`［`val=30` 块］上完整对决盲评全部 6 项协议与保护对照）。 |
| **[P-3](../proposals/R18_BLIND_P3_receiver_writeback_refresh_complementarity.md)** | 训练期刷新比特总量、平均码率与各时隙边际刷新概率完全相同时，仅改变刷新比特的时间排列（成组突发 vs 分散），能否改变学习接收端的内部预测写回规律，使条件独立的刷新证据由替代品（$C<0$）反转为互补品（$C>0$），且该现象在显式缺失/来源门控神经接收端下能否存活？ | **第 2 名**<br>（`82.50/100`） | **零重合（`0%`）**：`EXP-R1-01`（推理期启发式记忆衰减）、`EXP-R16-01`（精确贝叶斯无标签先验更新）与 `EXP-R17-02`（发送端跨轮记忆应对标量奖励混杂）均未触及**等码率训练刷新时间排列塑造接收端自我写回动力学并翻转二阶信息互补性 $C=J_{10}+J_{01}-J_{00}-J_{11}$**。 | **零重合（`0%`）**：实例 B/C 均无闭环序列训练通信排程诱导接收端写回互补性的研究。 | **查重后第 2 名（`#2 -> #2`，入选 `EXP-R18-02`）**<br>• **名次不变原因**：100% 零重合；经精读 `MirrorComm`（`arXiv:2611.02405`）完整 PDF 第 4 页式 (8) 证实最新世界模型协同感知确采用无来源标记预测写回 $\hat F_t = U_t + (1-m_t)\odot\tilde F_t$；同时盲评第 5.5 节穷举 `4,096` 规则证明允许缺失保持状态后有限状态翻转消失，使真实梯度训练循环神经接收端上的 `SharedWriteback` vs `SourceAware_GRU` 交叉干预成为一锤定音的机制判决实验！<br>• **科学价值**：**极高（A+）**<br>• **现阶段可执行性**：**立即可高功效执行**（零合成噪声，在三场次室内传感集 `DS-EXT-UCI-OCCUPANCY-357`［`val=32` 宏块］与跨人 UWB 姿态集 `DS-EXT-UCI-PERSONLOC-196` 上实测）。 |
| **[P-4](../proposals/R18_BLIND_P4_unknown_reviewer_deferral_gain_coding.md)** | 在当前标签完整后验与多复核者联合对错分布均相同的前提下，发送时未知未来哪位专家接手所要求的“复核收益预见信息”需多少通信比特才能恢复，真实学习系统中能否超越高质量类别后验量化？ | **第 3 名**<br>（`80.50/100`） | **零重合（`0%`）**：区别于 `EXP-R17-01` 跨样本解释规则辨认，`P-4` 研究单样本多专家有偿转交中身份揭示时点造成的额外码率。 | **零重合（`0%`）** | **查重后第 3 名（`#3 -> #3`，保留为高价值跨轮储备项）**<br>• **名次维持原因**：盲评查明三位复核者编码结构与偏置随机访问编码（`arXiv:2302.08494`, `arXiv:2604.21274`）同构且穷举 `2,795` 划分找出 `12.15%` 更优联合码本；留待专门引入多模型路由基准（`RouterBench`）做大规模实证。 |
| **[P-2](../proposals/R18_BLIND_P2_selective_top_k_competitor_rank_reversal.md)** | 无排名 Top-$K$ 传输中仅重排独立竞争路得分，能否在完整无标签报文分布不变时令带宽收益反号并使准确率与 Brier 分数在不同位置反转？ | **第 4 名**<br>（`75.50/100`） | **机制家族相邻**：与 `EXP-R16-02` / `R17_BLIND_P5` 同属发送端私有筛选条件分布偏移，且盲评证实 Oosterhuis 等（ICML 2024 定义 2.3）已包含载荷条件下的选择泄漏定义、紧凑 4-bit 联合码本无损达 `85.25%`。 | **零重合（`0%`）** | **查重后第 4 名（`#4 -> #4`，备选存档）**。 |

---

## 二、本轮两项实测盲选课题（`EXP-R18-01`、`EXP-R18-02`）核心文献全文核对表

严格区分：**[已发表]**、**[预印本全文PDF/HTML核实]**、**[元数据/摘要核实]**。

| 所属实验 | 核心先例与核实等级 | 原始链接 | 先例已解释的内容 | 本轮检验的实质未解缺口 | 最强反方杀手基线 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`EXP-R18-01`**<br>（盲选 `P-1`） | **Su & Cardie (2026-05)**<br>*Knowing but Not Showing*<br>`[预印本全文HTML核实]` | https://arxiv.org/abs/2605.25284 | 全文 HTML（`49,156` 字符）揭示检索增强上下文在提升同一问题直接可回答性的同时会压低模型主动提问澄清的倾向（属于接收端校准/提问偏置，且追问减少而非增加）。 | 当追问**增加**（`0 -> 1 bit`）且仅在无关任务组 B 升级上下文时，共享逐样本硬预算如何迫使最优双向编码重分配并剥夺**完全未触碰任务组 A** 罕见例外的编码槽位（即使完美贝叶斯校准仍发生）！ | **盲评杀手基线组合**：`KB2_RareProtected_Codebook`（带最低罕见恢复率约束的最优码表 $\min_\pi R(\pi)\text{ s.t. }\mathrm{Rec}(E)\ge r$）、`KB1_StaticGrouping`、`C1_FrozenProtocol`、`C3_FreeReverseBit` |
| **`EXP-R18-01`**<br>（盲选 `P-1`） | **Ma & Ishwar (2010)**, **Orlitsky (1990)** & **Briët 等 (2018)**<br>`[已发表/arXiv核实]` | https://arxiv.org/abs/1001.2781<br>https://doi.org/10.1109/18.57210<br>https://arxiv.org/abs/1812.09290 | 证明双向交互可严格降低渐近有损 Wyner–Ziv 总率失真或零错误最坏列表通信轮数。 | 平均损失因交互严格改善的同时，**固定未升级罕见高代价事件的条件恢复率发生 `100% -> 0%` 断崖恶化**，且由候选区分结构（尾部升级 vs 等熵等准确率中部升级）而非标量后验熵决定协议切换。 | `MidUpgrade_EntropyMatched_Control`（与尾部升级严格匹配首猜准确率与后验熵的机制辨识对照） |
| **`EXP-R18-01`**<br>（盲选 `P-1`） | **Nguyen-Hien 等 (2026-09)**, **Hsu 等 (2026-04)** & **Główka 等 (2023)**<br>`[arXiv核实]` | https://arxiv.org/abs/2609.37588<br>https://arxiv.org/abs/2604.26508<br>https://arxiv.org/abs/2305.05821 | 研究单轮信息价值提问成本权衡、边云反馈渐进补发及环境候选分布对涌现词汇歧义的影响。 | 双方共享逐次硬总预算（反向提问挤占正向回答位数），定量预测并实测跨任务侧信息升级触发协议相变的位置 $q^*$ 与受害罕见子群。 | `C2_NoQuery_Direct3Bit_Only`（同 3-bit 总预算禁追问直发对照） |
| **`EXP-R18-02`**<br>（盲选 `P-3`） | **Luo 等 (2026-11)**<br>*MirrorComm*<br>`[预印本全文6页PDF核实]` | https://arxiv.org/abs/2611.02405 | 全文 PDF 第 3–4 页式 (3)–(10) 在双端维护四帧镜像世界模型，未传空间位置按 $\hat F_t = U_t + (1-m_t)\odot\tilde F_t$ 直接将自身预测特征无来源区分地写回共享历史并做 20 步闭环展开训练。 | `MirrorComm` 从未控制等码率训练刷新时间排列（成组突发 vs 分散），亦未测量自身预测写回是否把条件独立刷新扭曲为正互补（$C>0$、`101` 劣于 `011`），更未与显式来源门控接收端对照！ | **盲评头号杀手基线**：`KB1_SourceAware_MissingIndicator_GRU`（同隐藏状态容量、显式输入 `[观测, 是否外部刷新]` 来源指示的自由学习门控接收端，`0` 额外通信比特） |
| **`EXP-R18-02`**<br>（盲选 `P-3`） | **Memory Echo (2026-10)** & **Guess and Send (2026-10)**<br>`[预印本全文HTML核实]` | https://arxiv.org/abs/2610.17763<br>https://arxiv.org/abs/2610.29587 | `2610.17763`（`105,787` 字符）研究单智能体长期文本记忆中同源写回扩张与来源标记缓解（无比特预算与传新机会成本）；`2610.29587`（`77,363` 字符）在发送端镜像评估单步刷新与否的任务输出差。 | 将内部写回置于 `1 bit/步`“刷新旧状态 vs 传新消息”硬带宽竞争中，检验**等码率不同时间排列的训练通信经历**能否内生改变未来两条独立刷新证据的二阶联合经济价值 $C$，以及梯度训练循环网络在具备来源指示后是否仍残留排列效应！ | `KB2_ExplicitHoldOnMissing_RNN`（缺失外部刷新时强制保持状态）+ `KB3_Disagreement_Resend`（分歧才补发的零模式位自适应简单调度） |
| **`EXP-R18-02`**<br>（盲选 `P-3`） | **Chen & Waggoner (2017)**, **Che 等 GRU-D (2016)** & **Hamdi & Krishnamurthy (2013)**<br>`[已发表/arXiv核实]` | https://arxiv.org/abs/1703.08636<br>https://arxiv.org/abs/1606.01865<br>https://arxiv.org/abs/1309.6687 | 定理 5.3.1 证明完整贝叶斯接收端在对数损失下条件独立信号必为信息替代品（$C^*\le 0$）；`GRU-D` 引入缺失指示与时间间隔门控；`Data Incest` 分析社交网络同源证据重复计数。 | 以完整贝叶斯累计替代基准 $C^*_{\mathrm{cum}} = -7 I(A_1;A_2\mid H) < 0$ 为零假设锚点，严格区分“共享更新通道结构错设（256 规则）”与“来源可辨通用有限记忆学习（4,096 规则 / `SourceAware_GRU`）”两层机制边界！ | `SingleStep_t2_WritebackCut`（第 1 次刷新后克隆隐藏状态、仅阻断第 2 步自身写回的精确因果定位对照）+ `C0_Exact_Empirical_Bayes_Filter` |

---

## 三、本轮核查与使用的全部公开学术文献及数据源 URL 清单

### 3.1 近期论文与预印本（2023–2026）
1. Luo et al., *MirrorComm: A Communication-Efficient Cooperative Perception Framework via Mirrored World Models* (arXiv 2026-11-02, full-text 6-page PDF verified): https://arxiv.org/abs/2611.02405
2. Su & Cardie, *Knowing but Not Showing: LLMs Recognize Ambiguity but Rarely Ask Clarifying Questions* (arXiv 2026-05-24, full-text HTML verified): https://arxiv.org/abs/2605.25284
3. *Memory Echo in Single-Agent Long-Term Memory: Lifecycle Evaluation and Provenance-Guided Mitigation* (arXiv 2026-10-13, full-text HTML verified): https://arxiv.org/abs/2610.17763
4. *Guess and Send: World-Model-Guided Semantic Packet Transmission for Robust Video Perception* (arXiv 2026-10-21, full-text HTML verified): https://arxiv.org/abs/2610.29587
5. Hsu et al., *Progressive Semantic Communication for Efficient Edge-Cloud Vision-Language Models* (arXiv 2026-04-29): https://arxiv.org/abs/2604.26508
6. Nguyen-Hien et al., *Rational Clarification by Assistive Agents via Value-of-Information Reasoning* (arXiv 2026-09-29): https://arxiv.org/abs/2609.37588
7. Dehghani et al., *Receiver-Specific Interventional Valuation of Semantic Atoms for Budget-Constrained Multi-Agent Communication* (arXiv 2026-10-15): https://arxiv.org/abs/2610.21504
8. *Network-Efficient World Model Token Streaming* (arXiv 2026-05-11): https://arxiv.org/abs/2605.09886
9. *World Model-Enabled Causal Digital Twins for Semantic Communications in Physical AI Systems* (arXiv 2026-05-15): https://arxiv.org/abs/2605.16547
10. Zhao et al., *Communication-Efficient Multi-Modal Edge Inference via Uncertainty-Aware Distributed Learning* (arXiv 2026-01-21): https://arxiv.org/abs/2601.14942
11. Mestoukirdi & Corlay, *Expected Gain-based Escalation in Vertical Federated Learning* (arXiv 2026-06-30): https://arxiv.org/abs/2606.31331
12. Furutanpey & Bunte, *On Task Scope and Information Retention in Source Coding* (arXiv 2026-09-29): https://arxiv.org/abs/2609.37575
13. Chen, *When Does Combining Language Models Help? A Co-Failure Ceiling on Routing, Voting, and Mixture-of-Agents Across 67 Frontier Models* (arXiv 2026-06-25): https://arxiv.org/abs/2606.27288
14. Kondo et al., *Random Access Codes: Explicit Constructions, Optimality, and Classical-Quantum Gaps* (arXiv 2026-04-23): https://arxiv.org/abs/2604.21274
15. Im et al., *Token-Oriented Semantic Communication with Pretrained Vision Transformers* (arXiv 2026-08-26): https://arxiv.org/abs/2608.25410
16. Zhu et al., *TOFS: Feature Selection with Swap Supervision for Semantic Communication over Fading Channels* (arXiv 2026-11-06): https://arxiv.org/abs/2611.09173
17. Montreuil et al., *Online Learning-to-Defer with Varying Experts* (AISTATS 2026, PMLR v300): https://proceedings.mlr.press/v300/montreuil26b.html
18. Gkatzionis et al., *Collider Bias and Interaction in Selection Probabilities* (Statistical Methods in Medical Research 2025): https://journals.sagepub.com/doi/10.1177/09622802241306860
19. Oosterhuis et al., *Feature Selection Action Leakage* (ICML 2024, PMLR v235): https://proceedings.mlr.press/v235/oosterhuis24a.html
20. Rockenschaub et al., *Robust Prediction under Missingness Shifts* (arXiv 2024-06-24): https://arxiv.org/abs/2406.16484
21. Ohmer et al., *Context-Dependent Emergent Communication* (LREC-COLING 2024): https://aclanthology.org/2024.lrec-main.339/
22. Alves, Gigena & Kaniewski, *Biased Random Access Codes* (arXiv 2023-02-16): https://arxiv.org/abs/2302.08494
23. Jitkrittum et al., *When Does Confidence-Based Cascade Deferral Suffice?* (arXiv 2023-07-06): https://arxiv.org/abs/2307.02764
24. Główka et al., *Context-dependent Communication under Environmental Constraints* (arXiv 2023-05-10): https://arxiv.org/abs/2305.05821

### 3.2 经典先例
25. Orlitsky, *Worst-Case Interactive Communication I: Two Messages are Almost Optimal* (IEEE TIT 1990): https://doi.org/10.1109/18.57210
26. Ma & Ishwar, *Interaction Strictly Improves the Wyner-Ziv Rate-Distortion Function* (arXiv 2010 / IEEE TIT): https://arxiv.org/abs/1001.2781
27. Briët et al., *Round Elimination in Exact Communication Complexity* (arXiv 2018-12-21): https://arxiv.org/abs/1812.09290
28. Chen & Waggoner, *Informational Substitutes* (arXiv 2017-03-25 / FOCS): https://arxiv.org/abs/1703.08636
29. Che et al., *Recurrent Neural Networks for Multivariate Time Series with Missing Values (GRU-D)* (arXiv 2016-06-06 / Scientific Reports 2018): https://arxiv.org/abs/1606.01865
30. Hamdi & Krishnamurthy, *Removal of Data Incest in Multi-Agent Social Learning in Social Networks* (arXiv 2013-09-25 / IEEE TSP): https://arxiv.org/abs/1309.6687
31. Berg et al., *Binary Hypothesis Testing with Deterministic Finite-Memory Decision Rules* (arXiv 2020-05-15): https://arxiv.org/abs/2005.07445
32. Permuter & Weissman, *Source Coding with a Side Information "Vending Machine"* (IEEE TIT 2011 / arXiv 2009): https://arxiv.org/abs/0904.2311 · https://doi.org/10.1109/TIT.2011.2145510
33. Berkson, *Limitations of the Application of Fourfold Table Analysis to Hospital Data* (Biometrics Bulletin 1946): https://pubmed.ncbi.nlm.nih.gov/21001024/
34. Blackwell, *Equivalent Comparisons of Experiments* (Annals of Mathematical Statistics 1953): https://doi.org/10.1214/aoms/1177729032

### 3.3 公开数据源官方链接
35. UCI Letter Recognition Dataset #59 (20,000 Scanned Character Images across 26 Capital Letters & 20 Fonts, CC-BY-4.0): https://archive.ics.uci.edu/dataset/59/letter+recognition
36. UCI Statlog (Shuttle) Dataset #148 (58,000 NASA Space Shuttle Radiator 9-Sensor Telemetry Frames across 7 Modes & Rare Valve Faults, CC-BY-4.0): https://archive.ics.uci.edu/dataset/148/statlog+shuttle
37. UCI Occupancy Detection Dataset #357 (20,560 1-Minute Indoor Multi-Sensor Environmental & Occupancy Records across 3 Campaigns, CC-BY-4.0): https://archive.ics.uci.edu/dataset/357/occupancy+detection
38. UCI Localization Data for Person Activity Dataset #196 (164,860 4-Tag Wearable UWB Posture & Fall Measurements across 25 Person-Sessions): https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity
39. UCI Anuran Calls (MFCCs) Dataset #406 (Pre-Experiment Structural Audit Rejected at 0 Model Runs, CC-BY-4.0): https://archive.ics.uci.edu/dataset/406/anuran+calls+mfccs
