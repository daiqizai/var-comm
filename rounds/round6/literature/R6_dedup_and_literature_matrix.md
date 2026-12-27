# 第六轮（第二周期第二轮：跨学科机制迁移）阶段 2：跨六轮全历史去重、8 篇 2024–2026 原文全文 PDF 核查与非图像新公开数据源矩阵

- **执行时间**：`2026-12-28 05:00 (+08:00)`
- **文献检索合规声明**：本阶段检索与全文核查通过 `literature-search-arxiv` 与 `literature-search-openalex` 技能完成，所有引用的预印本、期刊论文与公开数据集原始 URL 完整列于第二节至第四节。
- **输入盲态提案（4 间全新物理隔离盲室独立产出，共 13 项、`3,861` 行，日志核验 `shell_exec = 0`）**：
  - `rounds/round6/proposals/R6_A_cross_domain_sender_proposals.md`（提案一、提案二、提案三）
  - `rounds/round6/proposals/R6_B_cross_domain_receiver_proposals.md`（`P1, P2, P3`）
  - `rounds/round6/proposals/R6_C_cross_domain_channel_proposals.md`（`C1, C2, C3`）
  - `rounds/round6/proposals/R6_D_cross_domain_modality_proposals.md`（`D1, D2, D3, D4`）

---

## 一、跨六轮（累计 77 项提案）与全工作区历史项目（`R1_E_history_and_data_audit.md`）严格去重表

| 原始提案编号 | 跨学科来源与核心预测 | 对照全工作区历史项目与 R1–R5 实测结论 | 阶段 2 处置与理由 |
| :--- | :--- | :--- | :---: |
| `R6_D-D3` | 程序切片功能互补交互量 $I_{AB}=U(\{A,B\})-U(\{A\})-U(\{B\})+U(\varnothing)$ 与联合擦除相关性 $\Pr(Z_A=1,Z_B=1)$ 匹配 | 核心公式 $\Delta\mathbb E[U]=\Delta\Pr(Z_A=1,Z_B=1)\cdot I_{AB}$ 与第一轮已淘汰的 `EXP-R1-02`、第三轮已淘汰的 `R3_D-D2`、第五轮已拦截的 `R5_A-1` 及历史 `CommonFade` **100% 数学同构**（仅将视觉块换成 AST 子树） | **阶段 2 查重拦截淘汰**（禁止换研究对象重跑同构二阶线性恒等式） |
| `R6_C-C2` | 随机补货库存与更新奖励理论：等均值间隔 $\mathbb E[D]=4$ 下规律更新 `(4,4)` vs 离散更新 `(1,7)` 的未来预测跨度分配 $w_j=P(D\ge j)$ | 与第二轮已实测淘汰的 `EXP-R2-01`（`UCI HAPT` 连续惯性流：等均值锚点间隔 $D_{\mathrm{reg}}\equiv 4$ vs $D_{\mathrm{bim}}\in\{1,7\}$ 的发送端预测跨度量化分配）及 `EXP-R1-01` 直接重合 | **阶段 2 查重拦截淘汰** |
| `R6_D-D4` | 双麦克风语音：不确定接收端边信息下辅助设备 `4-bit` 随机分箱 $M_B=h(U_B)$ 与独立描述切换 | 候选碰撞公式 $(1-2^{-b})^{K-1}$ 与第三轮 `EXP-R3-02`（弱私有视图渐进精化失败）及第五轮 `EXP-R5-01`（弥散候选覆盖率不足导致低比特条件分箱崩塌）机制高度重叠，且 `AMI` 原始多通道音频体量巨大 | **阶段 2 查重淘汰** |
| `R6_A-1` | 机器教学 Teaching Dimension：`3×(8+1)=27 bit` 自适应反例程序测试见证 | 27 bit 中高达 **24 bit（88.9%）消耗在谓词地址索引**上，仅剩 3 bit 行为载荷；与第五轮盲审淘汰 `#1` 同理，极易被 27 个预共享正交行为测试（27 bit 纯载荷）或通用行为哈希直接碾压 | **阶段 2 预筛归档**（保留地址开销教训，名额让给地址效率更高的代数/拓扑机制） |
| `R6_B-P2` | 选举风险限制审计（`RLA`）：超几何无放回抽样核验生成科学网格 | 当发送端已知编码映射或可低成本获知擦除块掩码时，发送端本地自检仅需 `1 bit` 合格标志位即可支配几十比特随机抽样审计；仅在发送端完全不可复现接收端私有生成时成立 | **阶段 2 暂缓归档**（优先保留无需私有黑盒假设的 `R6_B-P1` 逐真值覆盖机制） |
| `R6_B-P3` & `R6_D-D2` | 一维事件流差分约束最短路歧义见证（`P3`）与 42 GB `CHB-MIT` 脑电 `CUSUM` 历史越界峰值（`D2`） | `P3` 的区间守恒线性约束结构已被二维表格二部图环空间（`D1`）与图最大瓶颈传递闭包（`A-3`）在更高维结构上涵盖；`D2` 面临 `8-bit` `(近期越界位 + 量化事件年龄)` 极简工程基线的直接替代且原始 EDF 达数十 GB | **阶段 2 备选归档**（优先推进数学判别更纯粹的 6 项主力候选） |
| **`R6_C-C3`** | **Marschak–Radner 贝叶斯团队决策与有限消息信息设计**：三条链路一阶可靠率（`1/2`）与任意两路二阶联合分布（`1/4`）**100% 相同**，仅三阶联合到达结构 $s$ 不同，迫使有序语义空间 1-bit 最优码本在**交错分组 `101010`、混合分组 `110100`、连续分组 `111000`** 之间发生两段精确相变（$s^*=3/23, 3/19$） | 全工作区及 R1–R5 **从未触及“一阶与全部二阶信道统计量对最优语义量化不充分（必须三阶统计量）”**！32 种划分可 100% 精确枚举，且完全不同于第一周期的双包二属性重复/分传 | **入选 → 乱序匿名候选 `#1`** |
| **`R6_B-P1`** | **贝叶斯辅助频率学派推断（`FAB`）**：允许强语言/上下文先验 $\pi_\theta(x\mid C)$ 压缩平均候选集大小 $\mathbb E|\Gamma|$，但施加**逐真值覆盖硬约束** $\forall x,\ \Pr_{Y\mid x,s}\{x\notin\Gamma(Y,C,s)\}\le\alpha$；即使接收后验完全同为 `(0.99, 0.01)`，擦除率 $\epsilon=0.04$ 与 $\epsilon=0.20$ 迫使输出从单值 `{0}` 分岔为 `{0,1}`，并重塑发送端防先验吞噬的有限比特分箱 | 将通信接收端决策变量从“强制单点猜测”升级为**先验辅助且防罕见真值被删的集值置信输出 + 配套信源编码优化**，与 R1–R5 所有点估计分类/重建实验本质不同 | **入选 → 乱序匿名候选 `#2`** |
| **`R6_D-D1`** | **组合矩阵论与二部图环空间（`Nullity`）**：满足行列守恒律的非负整数统计表 $X\in\mathbb Z_{\ge 0}^{m\times n}$ 在相同擦除数（`8` 格）与相同行列擦除度数（`2`）下，因擦除拓扑形成单八边环（自由度 $d(E)=1$）vs 双四边环（$d(E)=2$）产生可辨识性突变，驱动破环生成元编码与请求 | 全新非图像**结构化统计报表模态**（美国人口普查局 `CC-EST` 县级交叉整数表），具备严格的线性代数零空间维度 $d(E)=|E|-|V_E|+\kappa(G_E)$ 与非负整数可行域真值 | **入选 → 乱序匿名候选 `#3`** |
| **`R6_A-3`** | **计算拓扑与最大瓶颈路径超度量闭包**：$c_X(u,v)\ge\min\{c_X(u,w),c_X(w,v)\}$ 下，无噪时零新增信息的**逻辑冗余拓扑环**在独立丢包（$s\in(0.4,0.87)$）下反超树扩展（`2.784 > 2.560`），而在**等均值完全相关丢包**下再次翻转回树扩展 | 全新**二维路径规划占据栅格地图模态**（`Moving AI Lab` 标准房间/迷宫/城市栅格），研究逻辑传递闭包与擦除相关性的双向相变，正面迎战无地址固定地标对与最大生成树纠删码 | **入选 → 乱序匿名候选 `#4`** |
| **`R6_C-C1`** | **贝叶斯最优停时与样本期望信息价值（`EVSI`）**：零反馈、严格等总比特（$B=b_0+2b$）、等阶段到达率 `0.5` 下，正相关马氏擦除（$\rho=0.9$）与负相关交替擦除（$\rho=0.1$）令流式识别停止规则在置信度轴上发生**反单调反转**（$\rho=0.9$ 时高置信等待、低置信反而立即提交！） | 与 `EXP-R5-02`（固定截止期下 GPU 分支算力分配）完全不同：此处接收端决策变量是**何时支付显式时间代价 $c$ 等待下一段尚未采集/到达的因果语音或生理信号前缀**，零反馈开销！ | **入选 → 乱序匿名候选 `#5`** |
| **`R6_A-2`** | **组合覆盖设计与容错否定见证（汉明球交集上包络）**：`12 bit`（`4,096` 码字可精确全局求解）BSC($p$) 下，对单侧高代价稀疏异常集合构造汉明邻域交集不变量 $X\subseteq \bigcap_{d_H(m,y)\le t}U_y$，在 $p=0.004$ 处主动牺牲无噪精度使期望损失从 `>=0.7655` 降至 `<=0.3259` | 全新**稀疏运行状态/航班取消同步模态**（美国交通统计局 `BTS On-Time` 或稀疏告警表），`4,096` 码字空间可精确对决列表译码并集与非对称代价 `COVQ` | **入选 → 乱序匿名候选 `#6`** |

---

## 二、近两年（2024–2026）原文全文 PDF 精读（共 8 篇全文 PDF）与经典先例核查矩阵

| 匿名编号 | 最接近的 2–4 篇原文（含原始 URL 与核实级别） | 重合点 | 实质差异与盲审必测的最强可比基线 |
| :--- | :--- | :--- | :--- |
| **`#1`** 三阶到达依赖驱动有序语义码本重组（两两统计完全相同） | 1. **Lahoud & Khawam, *Semantic Communication for Distributed Spectrum Monitoring over Unreliable Links*** (2026-09, **全文 PDF 精读 9 页**: https://arxiv.org/abs/2609.05791 )<br>2. **Zhu, Zecchin, Park, Guo, Feng, Popovski & Simeone, *Conformal Distributed Remote Inference in Sensor Networks Under Reliability and Communication Constraints*** (2025-02, **全文 PDF 精读 15 页**: https://arxiv.org/abs/2409.07902 )<br>3. *Importance-Aware Resource Allocation for Collaborative Task-Oriented SemCom* (2026-06, 摘要核实: https://arxiv.org/abs/2606.29052 )<br>4. **Marschak & Radner, *Economic Theory of Teams*** / *Quantization for Collaborative Distributed Hypothesis Testing* (IEEE TSP 2012, OpenAlex `W2025899035`: https://doi.org/10.1109/tsp.2012.2200890 ) | `2609.05791` 式 (6)-(10) 研究多传感器整包擦除链路下的置换不变集合融合编码；经典分布式量化研究多节点局部观测融合 | `2609.05791` 假设各节点独立擦除 $\epsilon_i$ 且共享单一固定编码器；既有多终端语义通信未揭示**当各链路一阶擦除率与所有两两二阶联合分布完全恒定时，三阶联合到达参数 $s$ 迫使最优语义量化从交错分组 `101010` 经混合 `110100` 翻转为连续分组 `111000`**；最强基线：**① 全部 32 种二分划分中的全局最优固定码本；② 允许全部三节点在真实带噪观测下联合端到端学习的固定编码器 + 掩码感知贝叶斯融合解码器** |
| **`#2`** `FAB` 逐真值覆盖置信集与防先验吞噬信源编码 | 1. **Cortinovis & Caron (Oxford), *Bayes-assisted Confidence Regions: Focal Point Estimator and Bounded-influence Priors*** (2026-06 v3, **全文 PDF 精读 35 页**: https://arxiv.org/abs/2410.20169 ) & **Yu & Hoff / Bryan & Hoff** (*Bernoulli* 2023, OpenAlex `W3170620680`: https://arxiv.org/abs/2105.14045 ; https://doi.org/10.3150/22-bej1484 )<br>2. **Zecchin, Ganesan, Durisi, Popovski & Simeone, *Prediction-Powered Communication with Distortion Guarantees*** (IEEE JSAIT 2026 / 2025-09, **全文 PDF 精读 35 页**: https://arxiv.org/abs/2509.24373 ; https://doi.org/10.1109/jsait.2026.3668947 )<br>3. **Wang & Simeone, *Capacity-Constrained Delayed Feedback for Online Conformal Risk Control*** (2026-11, **全文 PDF 精读 48 页**: https://arxiv.org/abs/2611.17059 )<br>4. **Wang et al., *Class-Conditional Conformal Prediction for STL Inference with Many Classes*** (2026-10, **全文 PDF 精读 8 页**: https://arxiv.org/abs/2610.14352 ) | `2410.20169` 定理 3.1–3.2 建立利用工作先验 $\pi$ 最小化期望体积同时保持逐参数精确频率覆盖 $\Pr(\theta\in C_\alpha(Y)\mid \theta_0)=1-\alpha$ 的 `FAB` 理论；`2509.24373` 利用在线保形预测在带反馈擦除信道上提供长期序列平均失真上界 | `2509.24373` 与 `2611.17059` 控制的是**序列边际平均失真/风险**（且依赖 ACK 反馈或损失反馈），在强上下文先验偏斜下会系统性牺牲罕见/反先验真值的条件覆盖；`2410.20169` 则是固定高斯观测信道无信源编码设计！`#2` 研究**无反馈离散擦除/误码信道下，逐真值覆盖约束如何既使同后验观测随全局擦除率改变集值输出，又迫使发送端有限比特码本从“合并罕见项的 MAP 分箱”重排为“最小化 FAB 期望集大小的防吞噬分箱”**；最强基线：**① 按类别×信道状态校准的后验阈值 / 类别条件保形预测（`2610.14352`）；② 仅基于信道似然的先验无关置信集；③ 标准香农/贝叶斯 MAP 码本 + 接收端 FAB 解码（检验发送端码本重排是否有独立净收益！）** |
| **`#3`** 守恒约束整数统计表的二部图环空间（`Nullity`）通信 | 1. **Diaconis & Sturmfels, *Algebraic Algorithms for Sampling from Conditional Distributions*** (*Ann. Stat.* 1998, Markov Bases for Contingency Tables: https://doi.org/10.1214/aos/1030563990 )<br>2. **Zecchin et al., *Prediction-Powered Communication*** (**全文 PDF 已读**: https://arxiv.org/abs/2509.24373 ) | 代数统计研究固定行列和下整数列联表可行集 $\mathcal F(r,c)$ 的环基（Markov basis）自由度 | 语义通信领域尚无利用**擦除二部图环空间维度 $d(E)=|E|-|V_E|+\kappa(G_E)$** 指导受限预算表格传输与破环补传的工作；但盲审必须严酷拷问最强基线：**等总比特随机线性校验（如有限域 $\mathbb F_p$ 线性草图 / MDS 纠删校验方程，天然能同时消解任意拓扑的 $k$ 个未知自由度而无需 8-bit 单元格地址索引！）+ 行列守恒整数规划恢复** |
| **`#4`** 最大瓶颈图拓扑见证的“树扩展 vs 冗余环”双向相变 | 1. **Touati & de Lamare, *Knowledge-Enhanced Network Semantic Communication Optimized with Multiple Objectives*** (2026-12, **全文 PDF 精读 6 页**: https://arxiv.org/abs/2612.32688 )<br>2. **Chierchia & Perret, *Ultrametric Fitting by Gradient Descent*** (JMLR / 2019, 摘要与理论核实: https://arxiv.org/abs/1905.10566 ) | `2612.32688` 在收发端引入外部知识图谱子图 GAT 嵌入提升文本 BLEU；`1905.10566` 建立最大瓶颈路径与单链接生成树的超度量等价性 | `2612.32688` 传的是连续黑盒文本特征向量，无传递闭包证明能力；`#4` 利用超度量不等式在 36 bit 小模型上给出“无噪选扩展 $\to$ 独立丢包选冗余环 $\to$ 相关丢包重回扩展”的闭合翻转；但盲审必须重点拷问 **144 bit 预算中高达 108 bit 的无序地标对地址开销**：对比**预共享生成树顺序的无地址定序关系编码**与**最大生成树压缩 + 通用 MDS 擦除纠错码**！ |
| **`#5`** 等均值相反记忆信道下的贝叶斯最优停时与置信阈值反单调反转 | 1. **Pomponi, Merluzzi, Devoto et al., *Goal-oriented Communications based on Recursive Early Exit Neural Networks*** (2024-12, **全文 PDF 精读 5 页**: https://arxiv.org/abs/2412.19587 )<br>2. **Arrow, Blackwell & Girshick (1949)**, *Bayes and Minimax Solutions of Sequential Decision Problems* | `2412.19587` 式 (8)-(12) 研究无线信道下基于置信度裕度 $f^{t_1}_i(x)-f^{t_2}_i(x)>m_{\mathrm{th}}$ 的早退与卸载 RL 策略 | **实质性反直觉冲突**：`2412.19587`（及几乎所有早退网络）遵循“当前置信裕度越高越立即停止（`mk > m_th`），越不确定越继续等待/计算”的单调法则！而 `#5` 预测在正相关马氏擦除信道（$\rho=0.9$）下，因上次丢包同时导致“当前置信度低”与“下次到达条件概率仅 0.1”，最优规则反转为**低置信立即提交、较高置信继续等待**！最强基线：**同时观察完整当前类别后验向量、阶段时刻与当前包到达指示位 $S_t\in\{0,1\}$（但对信道记忆参数 $\rho$ 盲目）的最优混合信道静态非线性停止器 + 温度校准单调阈值器** |
| **`#6`** 汉明邻域交集上包络（容错否定见证）与单侧灾难风险控制 | 1. ** Buhrman, Miltersen, Radhakrishnan & Venkatesh / de Wolf, *Error-Correcting Data Structures*** (STACS / **arXiv:0802.1471**: https://arxiv.org/abs/0802.1471 )<br>2. **Roque et al., *Binary Hashing for Scalable Index Assignment in SemCom*** (2026-11, **第五轮全文 PDF 已读**: https://arxiv.org/abs/2611.21260 )<br>3. **Farvardin, *Channel-Optimized Quantizer Design*** (IEEE TIT 1990: https://doi.org/10.1109/18.340455 ) | `0802.1471` 研究存储位翻转下的近似集合成员查询数据结构；`Farvardin` 研究 BSC($p$) 下的编码划分与重建代表元联合优化 | `#6` 将单点重建改为集合上包络 $U_y\supseteq X$ 并设计汉明球交集安全区；但盲审必须严格检验：**在完全相同的 12-bit（`4,096` 码字）与非对称损失 $L(X,U)=\frac{|U|}{n}+\lambda\mathbf 1[X\nsubseteq U]$ 下，它与直接对该非对称损失运行广义 Lloyd / 精确贝叶斯集值解码（对给定固定码本，接收端已知 BSC($p$) 直接求解贝叶斯最优后验集 $U_y^*=\{i:\Pr(i\in X\mid Y=y)>\frac{1}{n\lambda'}\} $！）相比，发送端随 $p$ 改变码字究竟还剩多少真实增益？**（警惕重蹈第五轮 `#3` 被贝叶斯软后验消解的覆辙！） |

---

## 三、第六轮主动检索与准备的外部公开非图像/强结构数据源（遵循总指令第四节）

先回答总指令第四节核心问题：**“如果本地一张图都没有，我会选什么样本和标注来验证第六轮从通信外迁移的这些跨学科机制？”**
为彻底打破连续在自然图像分类上打转的风险，第六轮主动拓展以下**完全公开、零商业许可壁垒、天然具备硬性客观真值与清晰独立源单位**的非图像/强结构外部数据源：

1. **`US Census Bureau County Population by Characteristics (CC-EST2024/2025-ALLDATA)`（美国人口普查局官方县级人口特征交叉汇总整数表，全新非图像统计报表模态）**：
   - **官方来源**：https://www.census.gov/data/tables/time-series/demo/popest/2020s-counties-detail.html （官方公开政府数据，Public Domain 无版权限制）。
   - **关键真值标注与天然独立源单位**：全美 **3,140+ 个独立县（天然独立单位 = 唯一 `STATE + COUNTY` 5 位 FIPS 代码，同一县跨年份归入同一分组！）**，每个县天然构成严格的 $18\text{ 年龄组}\times 12\text{（6 互斥族裔 × 2 性别）}$ 非负整数表，且满足官方精确行列汇总守恒方程 $X\mathbf 1=r, X^\top\mathbf 1=c$，可直接检验 `#3`（二部图环空间 vs 随机有限域线性校验）及 `#2`（表格罕见数值的 `FAB` 逐真值覆盖保护）。
2. **`Moving AI Lab 2D Grid Pathfinding Benchmarks`（标准二维路径规划占据栅格地图库，全新空间拓扑导航模态）**：
   - **官方来源**：https://www.movingai.com/benchmarks/grids.html ；格式规范 https://movingai.com/benchmarks/formats.html （公开学术基准）。
   - **关键真值标注与天然独立源单位**：包含真实城市街道（`street`）、室内房间（`room`）与迷宫（`maze`）精确占据栅格（**天然独立源单位 = 独立原始地图/城市分组**），可通过精确距离变换与连通分量算法无歧义计算任意公共地标对的最大可通过瓶颈净空 $c_X(u,v)\in\{0..7\}$，支撑 `#4` 的传递闭包与擦除相关性检验。
3. **`WikiText-103` / 结构化长文本事实字段 & 已封存跨人多模态资产协同**：
   - **官方来源**：`Salesforce/wikitext` ( https://huggingface.co/datasets/Salesforce/wikitext ，CC-BY-SA-3.0，天然独立源单位 = 独立维基百科完整词条文章)，可提取真实上下文先验极度偏斜的年份/数值/离散实体字段验证 `#2`（`FAB` 防先验吞噬集值通信）；
   - **多传感器有序语义与因果流式语音**：针对 `#1`（三阶到达依赖码本重组）可采用全新外部多视图/深度或真实多传感器同步观测集（如 `UCI` 多传感器测距/深度或 `NYU Depth v2` 官方标注子集 https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html ），针对 `#5`（零反馈流式最优停时反转）可在严格**字节级去重（清除第四轮审查发现的 65 对同人重复 WAV！）**后的 `Google Speech Commands v0.02` 因果时间前缀流（`dev` 119 名独立说话人）或全新外部公开生理/传感器流上检验，且若在 `Speech Commands` 上晋级必须声明 `dev` 曾用于前轮不同静态任务、并准备全新未触碰外部语音/传感器集做跨域独立确认。
   - **美国交通统计局航班取消表 / 稀疏异常状态集**：https://www.transtats.bts.gov/ （Public Domain，按独立运行日分组），支撑 `#6` 稀疏单侧灾难风险验证。

---

## 四、本阶段检索并核实的完整文献与公开数据源 URL 清单

1. Cortinovis & Caron, *Bayes-assisted Confidence Regions: Focal Point Estimator and Bounded-influence Priors* (2026-06 v3, **全文 PDF 精读**): https://arxiv.org/abs/2410.20169
2. Zecchin, Ganesan, Durisi, Popovski & Simeone, *Prediction-Powered Communication with Distortion Guarantees* (IEEE JSAIT 2026 / 2025-09, **全文 PDF 精读**): https://arxiv.org/abs/2509.24373 ; https://doi.org/10.1109/jsait.2026.3668947
3. Wang & Simeone, *Capacity-Constrained Delayed Feedback for Online Conformal Risk Control* (2026-11, **全文 PDF 精读**): https://arxiv.org/abs/2611.17059
4. Zhu, Zecchin, Park, Guo, Feng, Popovski & Simeone, *Conformal Distributed Remote Inference in Sensor Networks* (2025-02, **全文 PDF 精读**): https://arxiv.org/abs/2409.07902
5. Wang et al., *Class-Conditional Conformal Prediction for Signal Temporal Logic Inference with Many Classes* (2026-10, **全文 PDF 精读**): https://arxiv.org/abs/2610.14352
6. Lahoud & Khawam, *Semantic Communication for Distributed Spectrum Monitoring over Unreliable Links* (2026-09, **全文 PDF 精读**): https://arxiv.org/abs/2609.05791
7. Touati & de Lamare, *Knowledge-Enhanced Network Semantic Communication Optimized with Multiple Objectives* (2026-12, **全文 PDF 精读**): https://arxiv.org/abs/2612.32688
8. Pomponi, Merluzzi, Devoto et al., *Goal-oriented Communications based on Recursive Early Exit Neural Networks* (2024-12, **全文 PDF 精读**): https://arxiv.org/abs/2412.19587
9. Yu & Hoff / Bryan & Hoff, *Bayes-optimal prediction with frequentist coverage control* (*Bernoulli* 2023, OpenAlex `W3170620680`): https://arxiv.org/abs/2105.14045 ; https://doi.org/10.3150/22-bej1484
10. *Class-Conditional Conformal Triage under Class Imbalance* (2026-11): https://arxiv.org/abs/2611.25342
11. *Marginal Conformal Prediction Under-Covers the Minority Class* (2026-07): https://arxiv.org/abs/2607.06605
12. *TRACE-CRC: Trajectory-Adaptive Conformal Risk Control for Multi-Step CSI Prediction* (2026-08): https://arxiv.org/abs/2608.27124
13. *Importance-Aware Resource Allocation for Collaborative Task-Oriented SemCom* (2026-06): https://arxiv.org/abs/2606.29052
14. Chierchia & Perret, *Ultrametric Fitting by Gradient Descent* (2019): https://arxiv.org/abs/1905.10566
15. Buhrman et al. / de Wolf, *Error-Correcting Data Structures* (2008): https://arxiv.org/abs/0802.1471
16. Diaconis & Sturmfels, *Algebraic Algorithms for Sampling from Conditional Distributions* (*Ann. Stat.* 1998): https://doi.org/10.1214/aos/1030563990
17. *Quantization of Prior Probabilities for Collaborative Distributed Hypothesis Testing* (IEEE TSP 2012, OpenAlex `W2025899035`): https://doi.org/10.1109/tsp.2012.2200890
18. *Task-Oriented Mulsemedia Communication Using Unified Perceiver and Conformal Prediction in 6G* (IEEE TMC 2025, OpenAlex `W4410153096`): https://doi.org/10.1109/tmc.2025.3567880
19. 公开数据源官方链接：`US Census CC-EST` ( https://www.census.gov/data/tables/time-series/demo/popest/2020s-counties-detail.html )、`Moving AI Lab Grids` ( https://www.movingai.com/benchmarks/grids.html )、`Salesforce WikiText-103` ( https://huggingface.co/datasets/Salesforce/wikitext )、`NYU Depth v2` ( https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html )、`US DOT BTS` ( https://www.transtats.bts.gov/ )。
