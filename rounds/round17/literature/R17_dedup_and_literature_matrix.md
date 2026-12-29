# 第 17 轮开放科研探索：历史/跨实例查重与近期原文核实矩阵（`R17_dedup_and_literature_matrix.md`）

- **时间因果与字节恒等锚定声明（全面闭合 `R16-F46`）**：
  1. 第 17 轮阶段 A 四间中性空目录零项目背景盲选题室（`2026-12-30T02:05:36+08:00` 启动，`02:16:47`–`02:22:22+08:00` 交卷，`4/4` 间本地 Shell 调用均为 `0`）、去作者随机乱序匿名冻结包（`seed = 1701001`，`2026-12-30T02:23:22+08:00`，`packet_sha256 = f33b23165d085a6cee283fb91be11fe4008c3ed010d8d4343c0a2880b0a75ad3`）与阶段 B 无项目背景独立盲评初排报告（`2026-12-30T02:38:35+08:00`，本地资产复用权重严格为 `0%`，本地 Shell 调用 `0` 次，`sha256 = cc710b78f4f50936b08a9cc6f50c1d121de3330ade927bece6bfb6d68ef45e62`）已在**任何历史查重与数据下载之前**以**逐字节 100% 恒等（零页首附加字符）**的方式独立提交锚定于 Git 提交 `5706adef23f0b1bfdedb12801439ae16e7c13769`。
  2. 本查重与原文核实矩阵严格在上述独立 Git 锚定提交之后编制。
- **公开文献检索工具合规声明**：本轮在阶段 B 盲评在线核查基础上，使用 `literature-search-arxiv`（`uv` 限速脚本）核验 8 篇核心 arXiv 论文元数据，并下载核对了 **3 篇最接近的 2026 年核心预印本完整全文**（`arXiv:2610.08884` 完整 19 页 PDF、`arXiv:2609.11235` 完整 HTML `73,644` 字符、`arXiv:2610.21504` 完整 HTML `51,072` 字符）。所有使用的论文与公开数据集官方 URL 均完整列于第三节。

---

## 一、五项盲选候选与本分支历史（R1–R16 + R1-E）及跨实例公开固定版本查重表

跨实例比对严格仅只读引用远端已发布固定提交：
- **本分支（实例 A）**：`explore/semcom-scientific-loop-20261227` @ `4e7242ecb4ec273ebbb19c2555d1001ff4b5fdba`（R1–R16 及 [R1_E_history_and_data_audit.md](../../round1/audits/R1_E_history_and_data_audit.md)）
- **兄弟分支（实例 B 公开固定提交）**：`feat/autonomous-semcom-labnew` @ `55773ea9cd8e56786975b75867c3a1edd11a6658`（`R001–R021`：整牌超低预算关键事实保护与 `GF(16)` 陪集边信息编码）
- **兄弟分支（实例 C 最新公开固定提交）**：`explore/semcom-lead-20261227` @ `3a189f29b06d61cec0d4cc643741616d438d1350`（`R1–R50`：多视角高阶丢包跨架构注意力融合 `R50-C1` 与 `VAR-d16` 端到端 `CRC-16 Polar-SCL` vs `PCA-2opt MMSE` 软接收 `R50-V1`）

| 匿名编号与逐字节恒等存档 | 不含模型名的一句话科学问题 | 查历史前盲评初排（`0%` 资产权重） | 与实例 A（R1–R16 + R1-E）查重比对 | 与实例 B / C 公开固定提交查重比对 | 查重后排序、名次变化原因及“科学价值 vs 现阶段可执行性”分离 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **[P-1](../proposals/R17_BLIND_P1_future_interpreter_alignment_anchor.md)** | 当一批消息发出后才确定由谁解释时，发送端是否应牺牲部分当前任务信息去保留本身不预测任务答案、却能帮未来接收端学会解释整批消息的对应参照特征，且最优保留预算是否随批次规模呈现可预测的非单调反转？ | **第 1 名**<br>（`89/100`） | **零重合（`0%`）**：`EXP-R16-01` 研究固定已知接收端观测似然下的无标签类别先验比例漂移；`P-1` 则固定任务与类别分布不变，研究**发送后才确定的未知接收端表示/传感器对齐规则 $T$** 下“零直接任务价值参照特征（$I(B_i;Y_i\mid A_i)\approx 0$）跨样本改善同批未替换消息”及随批量 $n$ 的「丢弃 $\to$ 保留 $\to$ 再丢弃」非单调曲线。 | **零重合（`0%`）**：实例 B 与实例 C（含最新 `R50-C1` 已知三视角融合）均假设发送端编码与接收端视角身份对应关系固定已知，从未研究发送前未知未来解释者时的参照比特与任务比特跨样本权衡。 | **查重后第 1 名（`#1 -> #1`，入选 `EXP-R17-01`）**<br>• **名次不变原因**：跨三实例与 16 轮历史 100% 零重合，盲评独立补全了 $n\in\{2,16,160\}$ 任意定长联合块码全局最优下界 $R^\star(n)\ge\min(\frac{1}{2n},\frac{3}{8}e_n)$，移除通信约束（$n+1$ bit）后冲突严格归零。<br>• **科学价值**：**极高（A+）**<br>• **现阶段可执行性**：**立即可高功效执行**（无须下载数百 GB `Assembly101` 视频；可在全新零暴露多部位人体穿戴 5-IMU 物理阵列集与跨族冻结视觉特征空间上正面迎战盲评杀手基线“随机投影参照 + 最优统计对齐 + 预算搜索”）。 |
| **[P-4](../proposals/R17_BLIND_P4_feedback_learning_contraction_failure.md)** | 每轮受限编码时，一项完全不改变当前各动作相对遗憾（单步任务充分约简认定可安全删除）且与未来最优动作边际独立的基线特征，是否会因决定接收端如何解释行动奖励反馈而比当前任务特征更值得发送，并在有限发送端记忆下依然存活？ | **第 2 名**<br>（`88/100`，盲评保留与 P-1 并列优先意见） | **零重合（`0%`）**：`EXP-R16-01` 无任何动作奖励反馈；`EXP-R4-03` / `EXP-R8-02` / `EXP-R12-03` 均为信道 ACK/状态反馈。全历史从未测试 **Armstrong (2026-10) 单步遗憾完全约简（定理 1）在标量行动奖励反馈学习下的失效**，更未研究“动作探索无法替代信源换码探索（编码器删除了发现该删除错误的证据）”。 | **零重合（`0%`）**：实例 B 与实例 C 均无在线行动奖励反馈（Bandit / 控制反馈）下的信源约简可辨识性研究。 | **查重后第 2 名（`#2 -> #2`，入选 `EXP-R17-02`）**<br>• **名次不变原因**：100% 零重合，且盲评第 3.3 节构造的**“1-bit 发送端跨轮记忆因果编码 $W_2=U_1X_2$（$1.060 > 1.045$）”杀手反例**给出了极清晰的决胜科学问题：在多动作（$K\ge 3$）连续上下文及真实多路径网络测量流（`ScionPathML`）中，有限发送端记忆究竟能否消解“删除反馈基线特征导致的不可辨识损失”？<br>• **科学价值**：**极高（A+）**<br>• **现阶段可执行性**：**立即可执行**（已直连获取 MIT 许可 `ScionPathML` 四周 SCIONLab 多路径实测包，严格按作者声明隔离 7 月 16 日后干净运行期数据）。 |
| **[P-3](../proposals/R17_BLIND_P3_competitive_omission_copula_shift.md)** | 在局部风险边缘分布、校准质量、发送协议与可见消息分布均不变时，仅改变多个局部不确定性的共现依赖结构能否反转未上报项的最优复核决策，并在选择性复核反馈下长期不可察觉？ | **第 3 名**<br>（`85/100`） | **局部结构相邻（核心预测有新意）**：`EXP-R10-02` 曾研究单据字段错误共现 FWER 选择显示（被连续边际置信度吸收），`R16_BLIND_P5` 曾涉及共享配额沉默后验；但 `P-3` 固定边缘与可见报文分布、研究风险 Copula 漂移与选择性标签不可辨识性的耦合，确有新机制预测。 | **零重合（`0%`）**：实例 B/C 未涉及多结论选择性复核反馈与未上报风险 Copula 漂移。 | **查重后第 3 名（`#3 -> #3`，保留为高价值待测储备项）**<br>• **名次维持原因**：盲评穷举 187 种四消息码本发现帕累托占优码本 $\mathcal C_L,\mathcal C_H$ 并指出少量随机审计可能消除大部分学习失配；本轮已有两项第一梯队盲选新题（`P-1, P-4`）加一项 R16 关键跟进实验，故将 `P-3` 完整保留于开放候选池。 |
| **[P-5](../proposals/R17_BLIND_P5_screening_arrived_codeword_reversal.md)** | 在接收端观察到的消息联合分布完全不变时，仅改变发送端上行筛选规则能否使同一已到达码字对未来目标的预测方向发生正负反转？ | **第 4 名**<br>（`75/100`） | **机制与数据双重邻近**：① 与第 16 轮 `EXP-R16-02` 同属发送端私有筛选诱导的接收端条件分布偏移（且盲评已证实允许改写载荷时固定位置 1-bit 任务预测 `788/1215` 显著占优）；② 提案回放使用的 `UCI Bike Sharing #275` 已在本分支第 11 轮 `EXP-R11-01` 开发集使用过。 | **零重合（`0%`）** | **查重后第 4 名（`#4 -> #4`，限定于冻结遗留载荷场景备选，禁止将 `Bike Sharing #275` 作独立确认源）**<br>• **科学价值**：**中高（B+）**<br>• **现阶段可执行性**：若后续启动须换零暴露固定配额遥测集。 |
| **[P-2](../proposals/R17_BLIND_P2_codeword_uniformity_bias_reversal.md)** | 鼓励码字均衡激活的熵正则是否会使连续量估计的局部有符号偏差发生偏向罕见值的换向，且临界权重按 $4^{-B}$ 随位数衰减？ | **第 5 名**<br>（`70/100`） | **零重合（`0%`）**：历史轮次未研究码本熵均衡正则诱导的高分辨率弱误差有符号偏差过零尺度律。 | **零重合（`0%`）** | **查重后第 5 名（`#5 -> #5`，保留为低成本理论短注储备）**<br>• **名次维持原因**：盲评独立证明均匀阈值遗憾恒等于 $\frac{1}{2}(x-\hat x)^2$（无额外决策损害）且 4-bit 下可出现 3 个过零点，系统决策纵深弱于 `P-1/P-4/P-3`。 |
| **显式跟进项（非本轮盲选发现）**：`EXP-R17-03`（承接 R16 `EXP-R16-02` 端侧 `4-bit` 统计量发现） | 在严格消除问题类别名称频率先验（文本先验准确率精确锁死 `50.00%`）后，择优裁剪通信中 `4-bit` 发送端统计量的判别优势究竟来自裁剪前全局上下文、JPEG 有损压缩前局部特征，还是多区域竞争对比？ | *不参与本轮盲选排名（单列为 R16 跟进轨道）* | 承接第 16 轮 `EXP-R16-02` 阶段 5 审计 `R16-F27, F28, F32` 指出的头号未解因果归因缺口。 | **零重合（`0%`）** | **单列跟进立项 `EXP-R17-03`**（按开放探索总指令第四条“有价值的线索可跨轮深入，旧线索单独列作跟进项，不能冒充本轮盲选发现”执行；用 `2×2` 正交消融一轮判定去留）。 |

---

## 二、本轮三项实测课题（盲选新题 `EXP-R17-01`、`EXP-R17-02` + 显式跟进 `EXP-R17-03`）核心文献核对表

严格区分：**[已发表]**、**[已录用预印本]**、**[预印本全文PDF/HTML核实]**、**[元数据/摘要核实]**。

| 所属实验 | 核心先例与核实等级 | 原始链接 | 先例已解释的内容 | 本轮检验的实质未解缺口 | 最强反方杀手基线 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`EXP-R17-01`**<br>（盲选 `P-1`） | **Jhawar & Wang (2026-09)**<br>`[预印本全文HTML核实]` | https://arxiv.org/abs/2609.11235 | 全文 HTML（`73,644` 字符）证明当不同部署环境产生相同无标签目标边缘分布但最优适配动作不同时，事后测试时适配（TTA）存在统计不可辨识性（全文 `0` 处涉及有限码率信源编码或参照比特分配）。 | 发送端在不可逆受限码率下主动牺牲部分直接任务比特、换取零直接任务价值的跨端对应参照特征，能否使同批**未替换记录**准确率提升并随批量 $n$ 呈非单调反转？ | **盲评杀手基线**：`RandomProj_Procrustes_Search`（随机低维参照特征 + 最优统计对齐/最大似然匹配 + 参照比例搜索）及 `AllTask_NoAnchor`、`KnownRule_Oracle` |
| **`EXP-R17-01`**<br>（盲选 `P-1`） | **Dehghani 等 (2026-10)**<br>`[预印本全文HTML核实]` | https://arxiv.org/abs/2610.21504 | 全文 HTML（`51,072` 字符）对已知特定接收者通过随机发送干预估计语义单元的直接决策价值。 | 接收者/解释规则在发送时尚未确定，且参照单元的价值不体现在自身记录而体现在**跨记录解锁整批消息的解释规则**。 | `Shuffled_Correspondence_Control`（打乱参照特征与接收端辅助观测的样本配对，切断跨端辨认路径） |
| **`EXP-R17-01`**<br>（盲选 `P-1`） | **Katz, Piantanida & Debbah (2016)** & **Hüttebräucker 等 (2024-11)**<br>`[预印本核实]` | https://arxiv.org/abs/1601.01152<br>https://arxiv.org/abs/2411.19719 | 渐近率域下联合二元分布检测与有损重建；利用**预先共享的固定锚点集**做潜空间相对表示信道均衡。 | 无预先共享锚点集时，必须在有限块长 $n$ 的业务消息内部争夺比特，产生「小批量不值当 $\to$ 中批量跨样本净赚 $\to$ 大批量弱线索自辨认后再归零」的非单调相图。 | `Unconstrained_PlusAnchor`（移除通信瓶颈同时发齐任务码与参照码，检验冲突是否纯由码率预算引起） |
| **`EXP-R17-02`**<br>（盲选 `P-4`） | **Armstrong (2026-10)**<br>*Task-Sufficient Contraction*<br>`[预印本全文19页PDF核实]` | https://arxiv.org/abs/2610.08884 | 全文 PDF 第 4–8 页定理 1 证明：合并所有动作遗憾向量 $g_x(a)=r_x(a)-b(x)$ 相同的信源状态（丢弃与动作无关的基线损失 $b(x)$）精确保持单步完整率–遗憾曲线；第 2–3 页显式声明递归学习与状态演化不在该静态理论范围内。 | 当接收端仅观察所选动作的标量奖励/时延 $Y_t$ 并在线估计非平稳隐状态时，被定理 1 合法丢弃的共同基线特征 $U_t$ 恰是分离基线冲击与状态转移的去混杂锚点；且在 $K\ge 3$ 多路径选择下检验盲评 **1-bit/2-bit 发送端跨轮记忆因果编码**能否消除该冲突！ | **盲评头号杀手基线**：`Causal_1Bit_SenderMemory` 与 `Causal_2Bit_SenderMemory`（等每轮发送码率下允许发送端缓存上轮基线/状态跨轮联合编码） |
| **`EXP-R17-02`**<br>（盲选 `P-4`） | **Song, Russo & Pacchiano (2026-09)** & **Jin 等 (2026-05)** & **Keshvadi 等 (2026)**<br>`[预印本/已发表核实]` | https://arxiv.org/abs/2609.33981<br>https://arxiv.org/abs/2602.05139<br>https://www.mdpi.com/2673-4001/7/4/81 | 研究非平稳 Bandit 中通过**动作探索**获取未来最优动作信息；`ScionPathML` 提供真实多路径并发网络往返时延/丢包时序测量。 | 证明并实测**纯动作探索在固定单步约简编码下与跨期参数无信息或低可辨识（必须靠信源换码探索解锁）**，以及下一轮消息到达率 $s$ 驱动当前最优发送内容发生反转。 | `Delayed_Feedback_Control`（将反馈推迟到下一步行动后揭示，检验增益是否严格经由反馈解释路径产生）+ `Action_Exploration_Only` |
| **`EXP-R17-03`**<br>（R16 跟进） | **Song 等 (AAAI 2027)** & **本分支 R16 阶段 5 审计 (`R16-F27..F32`)**<br>`[全文HTML核实]` | https://arxiv.org/abs/2612.34553 | R16 发现 `4-bit` 裁剪前发送端统计量 `KB3b` 在 `COCO CLIP` 上比纯视觉消息降低 `0.0780 nats` 对数损失（`93.2%` 来自非分层 `KB3c`），但存在 `COCO` 问题名称 `71.72%` 频率先验混杂且未拆解全局上下文与 JPEG 压缩损失。 | 在**问题类别正负精确 `1:1` 对称配对（纯文本先验准确率恒为 `50.00%`）**下，用 `2×2` 正交消融严格分离：① 接收端有损裁剪自评分数分位化；② 发送端孤立裁剪（无全局上下文）JPEG 前分数；③ 发送端整图自注意力全局上下文入选窗口分数；④ 整图入选减背景竞争间隔分数。 | `PreJPEG_Isolated_Crop_4Bit`（若孤立裁剪 JPEG 前分数已解释 $\ge 80\%$ 增益，则推翻“全局上下文截断”主解释！）与 `Extra_JPEG_Visual_Bits` |

---

## 三、本轮核查与使用的全部公开学术文献及数据源 URL 清单

### 3.1 近期论文与预印本（2024–2027）
1. Armstrong, *Task-Sufficient Contraction: Source Selection for Machine Information Interfaces* (arXiv 2026-10-06, full-text 19-page PDF verified): https://arxiv.org/abs/2610.08884
2. Jhawar & Wang, *When is Test-Time Adaptation Identifiable From Unlabeled Evidence?* (arXiv 2026-09-10, full-text HTML verified): https://arxiv.org/abs/2609.11235
3. Dehghani et al., *Receiver-Specific Interventional Valuation of Semantic Atoms for Budget-Constrained Multi-Agent Communication* (arXiv 2026-10-15, full-text HTML verified): https://arxiv.org/abs/2610.21504
4. Enttsel & Corlay, *Model-Aware Rate-Distortion Benchmarks and Operating-Point Information Requirements for Task-Oriented Source Coding* (arXiv 2026-12-07): https://arxiv.org/abs/2612.11365
5. Song, Russo & Pacchiano, *Future Information-Directed Sampling for Bayesian Nonstationary Bandits* (arXiv 2026-09-27): https://arxiv.org/abs/2609.33981
6. Walsh, *Support Sufficiency as Consequence-Sensitive Compression in Belief Arbitration* (arXiv 2026-04-06): https://arxiv.org/abs/2604.16434
7. Jin et al., *Adaptive Exploration for Latent-State Bandits* (arXiv 2026-02 / v3 2026-05): https://arxiv.org/abs/2602.05139
8. Talli et al., *Effective Semantic Communication for Remote Control Tasks* (IEEE JSAC 2025 / arXiv): https://doi.org/10.1109/JSAC.2025.3559152 · https://arxiv.org/abs/2405.10672
9. Hüttebräucker et al., *Relative Representations of Latent Spaces enable Efficient Semantic Channel Equalization* (arXiv 2024-11-29): https://arxiv.org/abs/2411.19719
10. Tasci et al., *Robust Distributed Compression with Learned Heegard-Berger Scheme* (arXiv 2024-03): https://arxiv.org/abs/2403.08411
11. Keshvadi et al., *ScionPathML: Multipath Measurement and Machine Learning Analysis on SCION* (Network 2026, 7(4), 81): https://www.mdpi.com/2673-4001/7/4/81
12. Song et al., *The Relevance Trap: Self-Confirmation Drives Hallucination in Visual Token Pruning* (Accepted to AAAI 2027, arXiv 2026-12-21): https://arxiv.org/abs/2612.34553
13. Kou et al., *Silence-Conditioned Posterior Estimation for Sparse Multi-Agent Communication over Lossy Channels* (Electronics 2026-11): https://www.mdpi.com/2079-9292/15/22/5332
14. Selective Verification for Robust Communication in Cooperative MARL (Electronics 2026-12): https://www.mdpi.com/2079-9292/15/24/5815
15. Vasconcelos & Zhang, *Neuroscheduling for Remote Estimation* (arXiv 2024-05): https://arxiv.org/abs/2405.10892
16. Oosterhuis et al., *Feature Selection Action Leakage* (ICML 2024, PMLR v235): https://proceedings.mlr.press/v235/oosterhuis24a.html
17. Choi & Park (arXiv 2026-04): https://arxiv.org/abs/2604.19623
18. Zhang et al. (IEEE TWC 2026 / arXiv): https://doi.org/10.1109/TWC.2026.3677460 · https://arxiv.org/abs/2508.04223
19. Wang et al. (arXiv 2025-10): https://arxiv.org/abs/2510.07108
20. Jeon et al. (arXiv 2025-07): https://arxiv.org/abs/2507.19944

### 3.2 经典先例
21. Katz, Piantanida & Debbah, *Distributed Binary Detection with Lossy Data Compression* (arXiv 2016 / IEEE TIT): https://arxiv.org/abs/1601.01152
22. Raginsky, *Joint Universal Lossy Coding and Identification of Stationary Mixing Sources* (arXiv 2005 / IEEE TIT): https://arxiv.org/abs/cs/0512015
23. Dubois et al., *Lossy Compression for Lossless Prediction* (NeurIPS 2021): https://arxiv.org/abs/2106.10800
24. Dupraz et al., *Universal Wyner-Ziv Coding for Gaussian Sources* (ICASSP 2013): https://www.elsa-dupraz.fr/papiers/Dupraz13icassp.pdf
25. Subramanian et al., *Approximate Information State for Approximate Planning and Reinforcement Learning in Partially Observed Systems* (JMLR 2022 / arXiv 2020): https://arxiv.org/abs/2010.08843
26. Cao & Guo, *Partially Observable Markov Decision Processes With Reward Information* (IEEE TAC 2007): https://doi.org/10.1109/TAC.2007.894520
27. Yüksel, *On Optimal Causal Coding of Partially Observed Markov Sources* (IEEE TIT / arXiv 2010): https://arxiv.org/abs/1010.4824
28. Pase et al., *Rate-Constrained Remote Contextual Bandits* (arXiv 2022): https://arxiv.org/abs/2204.12620
29. Vasconcelos & Mitra, *Observation-Driven Scheduling for Remote Estimation of Two Gaussian Sources* (arXiv 2018): https://arxiv.org/abs/1804.01709
30. Jiang & Ding, *The Directions of Selection Bias* (arXiv 2016): https://arxiv.org/abs/1609.07834
31. Prat-Carrabin & Woodford, *Efficient Coding of Numbers Explains Decision Bias* (NeurIPS 2021): https://arxiv.org/abs/2105.13705

### 3.3 公开数据源官方链接
32. UCI Daily and Sports Activities Dataset #256 (5-Unit 45-Channel 9-Axis Wearable IMU Array, 8 Subjects, 19 Activities, CC-BY-4.0): https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities
33. ScionPathML Official Multi-Path SCIONLab Network Measurement Repository (MIT License, July–August 2025): https://github.com/keshvadi/ScionPathML
34. MS-COCO 2017 Official Dataset (Historically Unexposed Subset): https://cocodataset.org/
35. Open Images V6/V7 Official Human-Verified Labels Dataset: https://storage.googleapis.com/openimages/web/index.html
