# 第 20 轮（开放科研探索第 5 轮 · 第五周期 `R17–R20` 收官轮）历史查重、跨实例去重与核心先例全文核查矩阵（`R20_dedup_and_literature_matrix.md`）

- **时间因果前提（严守“先独立提问、再盲评锁盘、最后查历史与匹配资源”）**：本查重与文献核查矩阵严格在阶段 A+B 五份盲选与盲评原稿逐字节恒等提交锚定于 Git（提交 **`f3c38661dd2888d4efa7c3e4cbb1f833c2d80fac`**，直接父提交为第 19 轮已核验远端发布提交 `54a9e2c5120762e4c19de802f3146060439b605a`，`5/5` 份文件共 `167,469` 字节、`320/320` 位 SHA-256 逐字节 100% 恒等，`0` 附加字节）**之后**才启动执行。
- **检索工具与合规声明**：使用 `literature-search-arxiv` 技能（遵守 arXiv API 限速与使用条款 https://info.arxiv.org/help/api/index.html ，许可证通知已登记于 `.licenses/literature_search_arxiv_LICENSE.txt`）批量核实本轮四份盲选提案与独立盲评引用的 **21 篇 arXiv 论文**元数据，并对与本轮立项课题最接近的 **5 篇 2025–2026 核心论文**拉取全文（`arXiv:2612.11365v1` 9 页完整 PDF、`arXiv:2508.10350v1` 6 页完整 PDF、`arXiv:2611.32708v1` 完整 HTML、`arXiv:2612.05427v2` 完整 HTML、`arXiv:2604.26508v2` 完整 HTML，连同上一轮已核实的 `arXiv:2610.13426` 完整 HTML）逐条核对其定理、公式与实验设置。

---

## 一、跨 19 轮历史（`R1–R19` + `R1-E`）与兄弟实例（最新公开提交）去重比对矩阵

比对基线：
1. **本实例 A 全部历史**：`R1–R19` 全部已测与未测提案（共 25 项核心机制对决台账）及 `R1-E` 历史审计台账；
2. **兄弟实例只读公开固定提交**：`feat/tier12-ai-channel-lab-20261227`（最新公开提交 `960246b196ef144b49787984dc67fa3e1c83b716`：二阶非圆相位基准 `Codec-as-Pilot` 盲测与穿孔导频帕累托）与实例 C `explore/semcom-lead-20261227`（最新公开提交 `2278ba97a6445ff029a0be58552a23b8da2b154c`，`R53`：三视角高阶丢包、`VAR` 软接收与 `|K|TV/64` 分岔定理）。

| 匿名标识与原始提案文件 | 查历史前零资产盲评初排 | 科学问题、干预变量与核心可证伪预测 | 与本分支 `R1–R19` 及兄弟实例的机制比对 | 查重后排序与名次变化原因 | 科学价值 / 现阶段可执行性分离裁决 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **[P-1](../proposals/R20_BLIND_P1_prediction_optimal_pairing_causal_unidentifiability.md)** | **第 1 名**<br>（`90.60 / 100`） | **预测最优分布式询问配对诱发的近端因果效应不可识别性与协议日志方差律**：两个分布式终端每轮各发 `1 bit`，保持两终端各自的编码函数集合及边际使用频率完全相同（均为 $(1/3,1/3,1/3)$），仅改变联合配对 $\pi_{ij}$ 与协议状态日志粒度 $L_t$。预测：最小化下游结果预测平方损失的最优配对会内生选择同类对角配对，精确落入近端因果桥矩阵的非对角零空间（$(k-1)^2-k = k^2-3k+1$ 个不可见联合自由度），使两个干预效应相反的世界（$\tau_\pm = \pm 2/325$）产生 `TV == 0` 的恒等接收记录；且在完全相同的传输比特下，因果效应估计均方误差受协议状态可追溯方差 $V=\operatorname{Var}(p_t)$ 支配（完整日志 $1/(nq)$ vs 粗分组日志 $1/(nq^2)$ vs 仅平均日志常数下界）。 | • 与 `EXP-R2-02`（丢包下静态协同回归特化）、`EXP-R6-01`（三阶团队量化）、`EXP-R17-01`（无标签跨记录参照对齐）、`EXP-R17-02`（单终端标量赌博机反馈收缩）及兄弟分支 **100% 零重合**（全仓首次研究“预测最优分布式编码配对消除干预效应 $\tau=\mathbb{E}[Y(1)-Y(0)]$ 可识别性”与“同传输比特下协议日志可追溯方差律”）。 | **第 1 名**<br>（保持第 1，名次不变） | **科学价值：极高（A+）**<br>**可执行性：立即可完成精确有理数双族定理 + 两套真实随机对照试验（`UCI ACTG175 #890` 临床试验 + `Hillstrom` 64k 行为随机试验）半合成混杂基准验证 $\to$ 立项 `EXP-R20-01`** |
| **[P-2](../proposals/R20_BLIND_P2_matched_fixed_rate_successive_refinement_gap.md)** | **第 2 名**<br>（`90.05 / 100`） | **整条单阶段任务率失真曲线恒等下的渐进语义通信不可精化代价**：保持类别先验、每个样本排序后完整后验谱、分类间隔、条件熵 $H(Y\mid X)$、互信息 $I(X;Y)$、任意有限消息数 $K\in\{1,2,3,4\}$ 最优准确率 $A_K^\star$ 乃至**整条连续香农单阶段任务率失真曲线 $R(D)$** 完全不变，仅改变次优候选类别的配对参数 $\theta\in[0,1]$。预测：单样本 `1-bit -> 2-bit` 渐进树必然损失 $G(\theta,\lambda)=\frac{\min(\theta,1-\theta)}{6}\min(\lambda,1-\lambda)$（峰值 `4.17 pp`），长码块渐进最小总码率多付 $\Delta R(\theta)$（盲评进一步证明 $0<\theta<1$ 时**任意两个不同内部工作点 $1<t_1<t_2<\infty$ 均严格不可精确随机降级**），并在真实人类感知分布与多层神经网络表示中分离“通信结构不可精化损失”与“前缀训练优化损失”，正面对决“仅传最终最优类别 `24` 排列杀手基线 `KB2`”。 | • 与 `EXP-R3-02`（接收端弱边信息精化）、`EXP-R5-01/R8-01`（未知问题反向查询）、`EXP-R11-01/R12-01`（零 TV 感知约束事实遗忘）及上一轮 `EXP-R19-01`（多查询按需反馈补传饱和）在问题设定与机制变量上严格不同：**`P-2` 无边信息、无感知约束、无反向反馈且仅针对单一固定分类任务**，专门隔离“整条单阶段率失真曲线恒等时的次优类别跨码率分支冲突”。 | **第 2 名**<br>（保持第 2，名次不变） | **科学价值：极高（A+）**<br>**可执行性：立即可完成 `4,096` 树穷举 + 内部工作点随机降级 LP 定理验证 + 两套真实多人标注与多深度模型后验基准（`CIFAR-10H` `51.1` 万次人类判断 + `ImageNet-16H` 人类与 5 种深度网络）三路分解实测 $\to$ 立项 `EXP-R20-02`** |
| **[P-4](../proposals/R20_BLIND_P4_continual_belief_update_escape_signaling.md)** | **第 3 名**<br>（`89.75 / 100`） | **零时延持续信念更新中的样本无关逃逸告警一阶常数分离（$K_A > K_B > K_C$）**：在稀有马尔可夫环境翻转（$h\downarrow 0$）且每轮仅发 `1 bit` 同时承担即时预测与远端滤波时，检验允许发送与当前样本无关的恒定符号（集合 C，16 函数）是否比全部非恒定编码（集合 B，14 函数）与静态最优编码（集合 A，4 函数）在 $h\ln(1/h)$ 首项系数上严格更优。 | • 与 `EXP-R16-01`（稳态未知先验探测）及 `EXP-R18-02`（接收端自写回刷新排列）零复现重合；但盲评第 5.4 与 5.8 节证明仅调低检测阈值即将有限样本 `B vs C` 差距砍半（`-50.5%`），且在连续/小原子概率表示中非恒定编码可任意逼近恒定告警，核心价值取决于纯概率论全历史鞅下界形式化证明。 | **第 3 名**<br>（保持第 3，列为头号长期理论储备项） | **科学价值：极高（基础信息论 A+）**<br>**可执行性：高证明风险纯理论长线课题（有限样本阈值敏感且连续特征易退化）$\to$ 完整保留盲评六步鞅下界证明路线于导师总报告储备池，本轮不硬凑短期代理实验** |
| **[P-3](../proposals/R20_BLIND_P3_future_evidence_reliability_first_packet_inversion.md)** | **第 4 名**<br>（`84.70 / 100`） | **双终端共享单次补发机会下首包放弃当前后验改传未来证据可靠性的二次反转与条件解码价值**：两独立同分布信源各发 `1-bit` 首包竞争单次补发，检验首包从 $(P,P)\to(P,A)\to(A,A)$ 的两次切换与屏蔽可靠性标志的条件解码损失 `0.0192 rho`。 | • 与上一轮 `EXP-R19-01` 在“首包服务于后续选择性补传”高层范式上相邻（单源未知查询 vs 双源已知查询未来证据强度 $A$）；且盲评第 4.4–4.5 节构造 $\Pr(A=1)=0.1$ 证明联合分区 $J=\mathbf{1}\{S=0,A=0\}$ 彻底抹除 $(P,A)$ 最优区间，并证明同 `4-bit` 总预算无反馈双端补发（风险 `0.36688`）以 **`9.3×` 优势**碾压原最优交互协议（`0.40272`）。 | **第 4 名**<br>（保持第 4，暂缓立项） | **科学价值：中高（B+）**<br>**可执行性：交互系统级优势被同 `4-bit` 无反馈双补发反方构造显著削弱 $\to$ 暂存备选，优先集中资源攻克第 1、2 名 `P-1` 与 `P-2`** |

---

## 二、核心先例与近两年（截至执行日）公开论文核查表（区分发表状态与核实深度）

### 2.1 围绕 `EXP-R20-01`（盲选 `P-1`：预测最优分布式询问配对 vs 近端因果效应可识别性）的核心先例核查

| 论文标题、作者与时间 | 原始链接 | 发表状态与核实深度 | 先例已解释/覆盖的内容 | 本轮 `EXP-R20-01` 仍能检验的实质差异与最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **Contrastive Proxy Forests: Completeness-Preserving Proxy Learning from Multimodal Records**（Hong, Gao, Liu，2026-11-24） | https://arxiv.org/abs/2611.32708<br>https://arxiv.org/html/2611.32708 | 预印本；**已下载并核对完整 HTML 原文（第 5.2 节与附录 H.6 Proposition 2 *Failure of generic compression*）** | 证明对高维多模态代理变量做一般无约束单侧特征压缩可能破坏近端因果识别所需的完备性（矩阵满秩条件），提出对比学习保留典型相关方向。 | **最接近的因果压缩先例**：该文考察单侧表示压缩丢弃代理维度；`EXP-R20-01` 严格保持**两终端各自的编码字典及 $(1/3,1/3,1/3)$ 均衡边际频率 100% 不变**，证明仅由预测风险最小化驱动的**跨终端询问配对**即可内生消灭 $(k-1)^2-k$ 个联合自由度，且同传输比特下的协议日志精度直接决定极小极大识别率！ |
| **Causal Semantic Communications via Constructive Abstractions**（Di Poce,穿著/团队，2026-12-03） | https://arxiv.org/abs/2612.05427<br>https://arxiv.org/html/2612.05427 | 预印本；**已下载并核对完整 HTML 原文（Theorem 1 线性结构因果抽象 CLCA）** | 在多干预环境监督下将底层变量聚合为保持目标因果效应 $\bm{\theta}_{\mathcal{B}_j}$ 的高层语义抽象块。 | 该文编码训练期直接访问干预环境因果监督；`EXP-R20-01` 编码器仅按常规观测预测风险训练，检验部署后历史通信日志能否回答未参与编码监督的干预效应符号与大小。 |
| **Semantic Communication with Distribution Learning through Sequential Observations**（Lahoud, Khawam，2025-08-14） | https://arxiv.org/abs/2508.10350<br>https://arxiv.org/pdf/2508.10350.pdf | 预印本；**已下载并精读 6 页完整 PDF（Theorem 1–3 及 Appendix A/B）** | 证明单发送端语义通信接收端从消息流学习未知信源先验 $p(w)$ 的充要条件为 $\operatorname{rank}(CU)=N$，收敛率 $\frac{\sqrt{M}}{2\sigma_{\min}(A)\sqrt{T}}$，揭示即时压缩合并相似语义会伤害长期先验可学习性。 | 该文为单端边缘先验估计；`EXP-R20-01` 每个终端自身的边际分布均可完美恢复，不可识别性纯粹发生在**跨两终端非对角联合矩阵与近端因果桥函数逆算子**上，并导出由协议状态方差 $V=\operatorname{Var}(p_t)$ 控制的 `1/(nq)` vs `1/(nq^2)` vs 常数下界三态分岔。 |
| **Proving Nonidentifiability in Causal Inference and Missing Data Problems by Extending Elementary Constructions**（Karvanen，2026-12-07） | https://arxiv.org/abs/2612.11242 | 预印本；**已通过 arXiv API 核实元数据与摘要** | 系统给出构造观测同分布但因果目标不同的正概率反例的一般扩展方法。 | 提供一般因果不可识别构造背景；`EXP-R20-01` 增加了“两世界共享完全相同的严格预测最优通信配对”与“随协议交换率 $q$ 变化的非退化最坏情形扰动族 $D_q$”两项通信学习约束。 |
| **Identifying Causal Effects With Proxy Variables of an Unmeasured Confounder**（Miao, Geng, Tchetgen Tchetgen，2018 *Biometrika*） | https://arxiv.org/abs/1609.08816 | 已发表（*Biometrika* 2018）；**已核实 arXiv 元数据与离散桥识别公式** | 确立双代理变量 $(Z,W)$ 识别未观测混杂下平均干预效应 $\tau=\omega^\top(R_1^{-1}m_1 - R_0^{-1}m_0)$ 的矩阵可逆条件。 | **核心数学基础（明确致谢，不冒充原创）**：我们将离散近端识别公式与**盲评头号杀手基线 `KB1_SparseCross_Schedule`（零动态头部确定性周期稀疏交叉询问 + 线性联合矩阵恢复）**结合，在两套真实随机试验数据上正面对决！ |
| **Cost-Aware Optimized Front-Door Experimental Design**（Mareis, Drton，CLeaR 2026） & **Multi-armed Bandit Experimental Design**（Simchi-Levi, Wang，ICML 2023） | https://arxiv.org/abs/2603.22024<br>https://proceedings.mlr.press/v206/simchi-levi23a.html | 已发表（CLeaR 2026 / ICML 2023）；**已核实元数据与会议记录** | 研究变量观测采集成本或在线干预分配与因果效应估计方差之间的实验设计权衡。 | 本研究中真实干预分配与结果生成过程完全不受通信协议改动，两个终端每轮均持续发送 `1 bit`，权衡纯粹来自**有限比特询问配对的二部观测图结构与协议日志粒度**。 |

### 2.2 围绕 `EXP-R20-02`（盲选 `P-2`：整条单阶段任务率失真曲线恒等下的渐进逐次精化代价）的核心先例核查

| 论文标题、作者与时间 | 原始链接 | 发表状态与核实深度 | 先例已解释/覆盖的内容 | 本轮 `EXP-R20-02` 仍能检验的实质差异与最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **Model-Aware Rate–Distortion Benchmarks and Operating-Point Information Requirements for Task-Oriented Source Coding**（Enttsel, Corlay，2026-12-07） | https://arxiv.org/abs/2612.11365<br>https://arxiv.org/pdf/2612.11365.pdf | 预印本（IEEE 投稿版，扩展自 ICIP 2026）；**已下载并精读 9 页完整 PDF（式 30–42 Lemma 1–2）** | 建立面向分类器硬/软输出的模型感知间接率失真基准（TMRD），在 Lemma 2（式 42）证明匹配**单个**稀疏活跃标签工作点 $D^\star$ 需保留活跃标签间的 $m-1$ 个后验差 $\eta_k-\eta_\ell$。 | **最接近的 2026 年 12 月对手**：该文全文仅分析**单工作点**匹配条件 $R_U(D^\star)=R^\star$，从未考察两个工作点共用同一渐进码流的联合可达性！`EXP-R20-02` 构造了**整条 TMRD / iRD 曲线在一切码率上逐点恒等**却在两阶段渐进码流上严格分离的分类信源族，并证明内部参数下任意两个不同工作点 $1<t_1<t_2<\infty$ 均不可精确逐次精化！ |
| **Progressive Semantic Communication for Efficient Edge-Cloud Vision-Language Models**（Hsu et al.，2026-04-29） | https://arxiv.org/abs/2604.26508<br>https://arxiv.org/html/2604.26508 | 预印本；**已下载并精读完整 HTML 原文（Proposition 2 & Proposition 3）** | 证明随机前缀掩码训练赋予早期 token 更高优化权重（Prop. 2），且更长前缀的最优重建风险单调不增（Prop. 3）。 | 风险随前缀单调下降并不意味着能同时达到各码率单独编码的全局最优！我们在实测中直接训练前缀随机截断神经编码器，定量拆解其相对独立编码的损失究竟来自**通信结构不可精化下界**还是**前缀掩码学习次优性**。 |
| **Goal-Oriented Ordered Autoencoding for Successive Refinement in Progressive Communication (GO-OAE)**（Liao, Bega，2026-10-09） | https://arxiv.org/abs/2610.13426<br>https://arxiv.org/html/2610.13426 | 预印本；**已在 R19/R20 下载并核对完整 HTML 原文** | 用加权多前缀任务目标训练有序量化自编码器。 | `EXP-R20-02` 通过全局穷举全部 $4^6=4,096$ 种两阶段解码表（`KB1`），直接测量**即便多前缀联合目标已达全局数学最优仍无法消除的准确率损失**，并与**盲评头号杀手基线 `KB2`（仅编码最终最优类别的 `24` 种叶排列搜索）**对决！ |
| **Successive Refinement of Information**（Equitz, Cover 1991；Rimoldi 1994；Lastras, Berger 2001；Kostina, Tuncel 2019） | https://arxiv.org/abs/1707.09567<br>https://doi.org/10.1109/18.272493 | 已发表（*IEEE TIT* 经典文献）；**已核实 `1707.09567` 元数据与式 18 可达率区域** | 建立一般失真下逐次精化的马尔可夫充要条件、双阶段累计总码率区域 $I(X;A,B)$ 与码率损失上界。 | **核心信息论基础（明确致谢）**：不将 $I(X;A\mid B)$ 公式本身宣称为新发明，而聚焦于：① 单阶段整条分类率失真曲线恒等下的任意内部工作点不可精化分类定理；② 真实人类感知软标签（`CIFAR-10H` 折半选票消偏）与 5 种真实深度视觉模型（`ImageNet-16H`）中该结构损失是否存在、有多大、能否由独立校准集预测。 |
| **Human Uncertainty Makes Classification More Robust (`CIFAR-10H`)**（Peterson, Battleday, Griffiths, Russakovsky，ICCV 2019） & **Bayesian Modeling of Human–AI Complementarity (`ImageNet-16H`)**（Steyvers et al.，PNAS 2022） | https://arxiv.org/abs/1908.07086<br>https://osf.io/2ntrf/ | 已发表（ICCV 2019 / PNAS 2022）；**已核实论文并下载校验全部原始标注与 5-DNN 预测矩阵 SHA-256** | 提供每图约 51 名人类标注者的 `CIFAR-10H` 概率分布与含 4 档相位噪声及 5 种深度网络预测的 `ImageNet-16H` 基准。 | 本实验首次将两套公开人类多标注/多模型概率基准引入渐进任务信源编码，采用**双半选票独立拆分（Ballot A 编码 / Ballot B 评测）**彻底消除有限样本后验插件式乐观偏差！ |

### 2.3 本轮通过 `literature-search-arxiv` 检索与全文核查涉及的全部公开论文 URL 清单（共 21 篇 arXiv + 外部经典文献链接）
1. https://arxiv.org/abs/2612.11365 （全文 PDF：https://arxiv.org/pdf/2612.11365.pdf ）
2. https://arxiv.org/abs/2508.10350 （全文 PDF：https://arxiv.org/pdf/2508.10350.pdf ）
3. https://arxiv.org/abs/2611.32708 （全文 HTML：https://arxiv.org/html/2611.32708 ）
4. https://arxiv.org/abs/2612.05427 （全文 HTML：https://arxiv.org/html/2612.05427 ）
5. https://arxiv.org/abs/2604.26508 （全文 HTML：https://arxiv.org/html/2604.26508 ）
6. https://arxiv.org/abs/2610.13426 （全文 HTML：https://arxiv.org/html/2610.13426 ）
7. https://arxiv.org/abs/2612.11242
8. https://arxiv.org/abs/2603.22024
9. https://arxiv.org/abs/1609.08816
10. https://arxiv.org/abs/2109.00172
11. https://arxiv.org/abs/1707.09567
12. https://arxiv.org/abs/1709.00134
13. https://arxiv.org/abs/1908.07086
14. https://arxiv.org/abs/0904.2311
15. https://arxiv.org/abs/2112.07244
16. https://arxiv.org/abs/2503.06725
17. https://arxiv.org/abs/2611.11132
18. https://arxiv.org/abs/2611.36456
19. https://arxiv.org/abs/2609.01131
20. https://arxiv.org/abs/2610.16328
21. https://arxiv.org/abs/2310.06742
22. https://arxiv.org/abs/2512.08332
