# 第 21 轮（开放科研探索第 6 轮 · 第六周期 `R21–R24` 首轮）历史查重、跨实例去重与核心先例全文核查矩阵（`R21_dedup_and_literature_matrix.md`）

- **时间因果前提（严守“先独立提问、再盲评锁盘、最后查历史与匹配资源”）**：本查重与文献核查矩阵严格在阶段 A+B 五份盲选与盲评原稿逐字节恒等提交锚定于 Git（提交 **`6b60cc49aff923b04392faef57ced0721937c0c7`**，直接父提交为第 20 轮已核验远端发布提交 `0e084a987954104651f214963e4d906431c3d85e`，`5/5` 份文件共 `122,421` 字节、`320/320` 位 SHA-256 逐字节 100% 恒等，`0` 附加字节，盲评原稿 `0` 处修改）**之后**才启动执行。
- **检索工具与合规声明**：使用 `literature-search-arxiv` 技能（遵守 arXiv API 限速与使用条款 https://info.arxiv.org/help/api/index.html ，许可证通知已登记于 `.licenses/literature_search_arxiv_LICENSE.txt`）批量核实本轮四份盲选提案与独立盲评引用的 **31 篇 arXiv 论文**元数据，并对与本轮立项课题最接近的 **8 篇核心先例与 2025–2026 前沿论文**下载完整 HTML 原文（`arXiv:2604.26744v2`、`arXiv:2609.37575v1`、`arXiv:2611.07946v1`、`arXiv:2611.00648v1`、`arXiv:1306.1187v2`、`arXiv:2604.09521v1`、`arXiv:2606.21699v1`、`arXiv:2608.10016v2`）逐条核对其定理、公式与实验设置。

---

## 一、跨 20 轮历史（`R1–R20` + `R1-E`）与兄弟实例（最新公开提交）去重比对矩阵

比对基线：
1. **本实例 A 全部历史**：`R1–R20` 全部已测与未测提案（共 27 项核心机制对决台账）及 `R1-E` 历史审计台账；
2. **兄弟实例只读公开固定提交**：实例 B `feat/tier12-ai-channel-lab-20261227`（公开提交 `dcf7e5f955f86ef3412ab366327774eeac9159be` / `960246b196ef144b49787984dc67fa3e1c83b716`：`Codec-as-Pilot` 相位模糊分析与自然上下文事实保护）与实例 C `explore/semcom-lead-20261227`（最新公开提交 `2278ba97a6445ff029a0be58552a23b8da2b154c`，`R53`：三视角高阶丢包 `|K|TV/64` 闭式分岔定理与 `H ∈ {1..64}` 反馈视野相图）。

| 匿名标识与原始提案文件 | 查历史前零资产盲评初排 | 科学问题、干预变量与核心可证伪预测 | 与本分支 `R1–R20` 及兄弟实例的机制比对 | 查重后排序与名次变化原因 | 科学价值 / 现阶段可执行性分离裁决 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **[P-1](../proposals/R21_BLIND_P1_frozen_blind_proposal.md)** | **第 1 名**<br>（`86.85 / 100`） | **接收端边信息下的有限码率表征充分性：零预测增益变量的编码价值、联合混淆行动充分性与交叉熵 vs `0-1` 损失非等价**：发送端辅助变量 $U$ 对标签 $Y$ 满足严格零局部预测增益且零全融合预测增益（$U\perp (Y,T)$ 且 $I(Y;U\mid T,Z)=0$），仅预测接收端边信息 $Z$ 所处的混淆对体制。预测：① 在 `1-bit` 瓶颈下保留 $U$ 在重叠混淆世界（`AB` vs `AC`）严格降低 Bayes 误分率 $\Delta R(s)=(2s-1)_+/60$，而在无重叠世界（`AB` vs `CD`）或 `2-bit` 无损上传时恒等归零；② 盲评证明精确充要判据为**行动充分性交集条件** $\bigcap_{u:P(u\mid t)>0}\arg\min_m C_d(t,u,m)\ne\varnothing$，并构造边缘混淆矩阵 $P(T\mid Y,U), P(Z\mid Y,U)$ `100%` 恒等的 **World A vs World B** 证明收益取决于**跨端联合误差耦合**而非边缘混淆；③ 在连续区间 $s\in(1/2, s_{\mathrm{CE}}\approx 0.8574656893)$ 内，**全局最优条件交叉熵 $H(Y\mid M,Z)$ 严格丢弃 $U$，而全局最优 `0-1` 风险严格保留 $U$**。 | • 与 `EXP-R3-02`（弱边信息 `1+1 bit` 渐进不可精化，无零增益变量 $U$ 亦无损失函数分岔）、`EXP-R17-01`（无接收端同样本边信息 $Z$，依赖跨记录批量 $n\ge 4$ 恢复未知排列规则，已知规则下收益恒为 `0`）、`EXP-R19-02`（未知未来接收端异步升级三世界兼容约束）及兄弟实例 **100% 零机制重合**：`P-1` 在**单一固定已知环境、单样本单次推理、$I(Y;U\mid T,Z)=0$** 下直接击穿点对点充分统计量约简与交叉熵代理一致性！ | **第 1 名**<br>（保持第 1，名次不变） | **科学价值：极高（A+）**<br>**可执行性：立即可做精确有理数/高精度超越根定理验证 + 两套零历史暴露真实物理双子系统/双传感器公开数据（`DS-EXT-UCI-WISDM-507` 51 人智能手表纳秒同步加速度—陀螺仪 + `DS-EXT-UCI-HYDRAULIC-447` 工业液压试验台正交工况循环）零半合成实测 $\to$ 立项 `EXP-R21-01`** |
| **[P-4](../proposals/R21_BLIND_P4_frozen_blind_proposal.md)** | **第 2 名**<br>（`86.35 / 100`） | **有限两比特顶点编码下的分布式二元语义方向同步：任意解码器非线性收缩下界对决空间弧集中反例与共享事件编号哈希**：$N$ 个未知局部极性 $s_i\in\{\pm 1\}$ 的节点在环加随机长程弦图上各观测三个局部二元事件 $(X_A,X_B,X_C)$ 并仅发送 `2 bits`。预测：① 全体 `65,536` 张 `2-bit` 编码表精确满足 $\sum_{a<b}w_{ab}\le 1+4D$，虽有 `5,568` 张表违反朴素线性支配，但盲评修正角点凸上界 $v_{ab}=w_{ab}+\delta$ 在全部 `65,536` 张表上零反例满足 $\sum_{a<b}(v_{ab}-2D)_+\le 1-2D$，给出任意解码器局部树收缩阈值 $\lambda_{\max}\le h\frac{1+\sqrt{1+32D^2}}{2}$（$D_c^{\mathrm{iid}}(\varepsilon)=\Omega(\sqrt{\varepsilon})$）；② 正面检验盲评两项空间异质集中部署反例（连续弧 `CE1` $D=O(\varepsilon)$、双端点落弧 `CE2` $D=O(\varepsilon^2)$）在“弱恢复”与“固定正全局优势 $\mathrm{Acc}_{\mathrm{global}}\ge 1/2+\eta$”两种目标下的分岔，并对决零额外比特共享事件编号确定性哈希杀手基线 `KB1`。 | • 与本分支 `R1–R20` 全部 27 项历史课题及兄弟实例 **100% 零重合**（全仓首次研究多智能体/多传感器未知极性无监督方向同步在有限每顶点编码预算下的临界失真标度指数与空间异质分配反例）。 | **第 2 名**<br>（保持第 2，名次不变） | **科学价值：极高（A+，全轮最高理论突破上限）**<br>**可执行性：立即可完成 `65,536` 表精确有理数角点凸不等式穷举证明 + 大规模环弦图 `CE1/CE2` 全局固定优势反证模拟 + 两套零暴露百节点级真实物理传感网（`DS-EXT-UCI-PEMS-SF-204` 旧金山湾区 `963` 路高速线圈传感网 + `DS-EXT-UCI-ELD-GRID-321` 葡萄牙 `300+` 活跃智能电表配电网）实测 $\to$ 立项 `EXP-R21-02`** |
| **[P-3](../proposals/R21_BLIND_P3_frozen_blind_proposal.md)** | **第 3 名**<br>（`80.90 / 100`） | **事后监督索引在发送端特征缓存淘汰前后到达的在线适应相变与互信息—准确率排序反转**：发送端仅缓存 $N$ 条候选的 $k$ 比特摘要并在时限 $\tau$ 后淘汰原始特征，比较监督编号 $J$ 在 $D<\tau$ 与 $D>\tau$ 到达的在线风险分离（盲评给出 $N=3,b=1$ 多数投票互信息更低 `0.1887 < 0.3333` 却学习准确率更高 `75% > 66.67%`、`1+3` 不对称反馈分裂达 `81.25%` 及一般资源界 $I_{k,f,b}^\star=\sum_{i=1}^{\min(N,k,2^f b)}p_{(i)}$）。 | • 与 `EXP-R5-01/R8-01`（单样本推理截止期查询，无跨时刻缓存淘汰与在线参数适应）无复现冲突；但盲评核查 `arXiv:2604.24806`（版本化延迟物化）、`arXiv:2611.02618`（字节跳动 USDB）与 `RecFlow` 表 1（每请求 `4.1478` 次真实曝光，毛倍数仅 `1.45×–2.41×`）证明：公开推荐日志缺乏真实不可重建瞬时残差与缓存淘汰时间戳，若人为注入不可重建噪声将违反本轮“零半合成包装”红线（`R20-F01..F05`）。 | **第 3 名**<br>（保持第 3，列为条件储备项） | **科学价值：高（B+）**<br>**可执行性：受限于公开日志缺少真实不可重建瞬时特征残差 $\to$ 完整归档盲评闭式资源界与互信息反转算例，在获得真实不可重建流式残差日志前不以半合成模拟凑数** |
| **[P-2](../proposals/R21_BLIND_P2_frozen_blind_proposal.md)** | **第 4 名**<br>（`77.55 / 100`） | **相关丢包/相关到达下多发送端单端异步热更新能垒 $B(q)$ 与协同码本跳变**：当单端替换编码必须保持每步风险不劣于旧状态时，检验协同异或码字所需的额外过渡码率（盲评证明 `0-1` 最优切换点 $q_{\mathrm{acc}}^\star=3/8$ 与互信息切换点 $q_{\mathrm{MI}}^\star\approx 0.2538$ 分离，且训练失败可由二阶对四阶梯度捷径解释）。 | • 与本分支 `EXP-R2-02`、`EXP-R6-01`、`EXP-R11-02` 及第 19 轮 `EXP-R19-02`（单侧异步升级兼容约束）在分布式协同量化与异步升级范式上部分相邻；且盲评第 3.3 节证明零载荷开销的**版本化同步切换或 $1/K$ 分批灰度迁移**无需提高部署码率即可完全消除路径能垒。 | **第 4 名**<br>（保持第 4，缩题归档） | **科学价值：中（B）**<br>**可执行性：核心码率壁垒主张被零额外载荷版本化切换基线消解 $\to$ 记录 $q_{\mathrm{acc}}^\star\ne q_{\mathrm{MI}}^\star$ 解析分离后归档，集中算力攻克第 1、2 名 `P-1` 与 `P-4`** |

*注：本轮两项实测课题（`EXP-R21-01` 与 `EXP-R21-02`）全部来自查重前 Git 锚定（`6b60cc49aff923b04392faef57ced0721937c0c7`）的零背景独立盲选前两名新发现；第五周期头号实证跟进线 `EXP-R17-03`（同池化尺度隔离与极小样本跨库温度校准）单独排入第六周期后续轮次显式跟进槽位，绝不混充本轮盲选发现。*

---

## 二、核心先例与近两年（截至执行日）公开论文全文核查表（区分发表状态与核实深度）

### 2.1 围绕 `EXP-R21-01`（盲选 `P-1`：接收端边信息下零预测增益变量的有限码率编码价值与损失函数非等价）的核心先例核查

| 论文标题、作者与时间 | 原始链接 | 发表状态与核实深度 | 先例已解释/覆盖的内容 | 本轮 `EXP-R21-01` 仍能检验的实质差异与最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **Source-Side Sufficiency for the Information Bottleneck: Exact Reduction and Finite-Block Equivalence**（Joss Armstrong，2026-04-29） | https://arxiv.org/abs/2604.26744<br>https://arxiv.org/html/2604.26744 | 预印本；**已下载并精读完整 HTML 原文（Theorem 6 IB Reduction、Section 6 有限码长对数损失等价与 Section 8 精确有限算例）** | 证明在无接收端边信息的点对点信息瓶颈中，若确定性统计量 $Z=\varphi(T)$ 满足马尔可夫充分性 $C-Z-T$，则一切码率下的 IB 相关性—码率曲线、Lagrangian 下确界及有限码长对数损失操作率失真函数 $D_{T\to C}^{(n)}(L)$ 与约简信源完全相等。 | **最直接的 2026 理论对立面**：`EXP-R21-01` 证明一旦接收端拥有相关边信息 $Z_{\mathrm{rx}}$，即便额外变量 $U$ 满足更强的**双重零预测增益** $U\perp (Y,T)$ 且 $I(Y;U\mid T,Z_{\mathrm{rx}})=0$（无论在发送端单独看还是无损融合后看都提供 `0` 比特标签信息），点对点充分性约简定理在有限码率下严格失效，且 `0-1` 损失与对数损失（交叉熵）在连续区间 $(1/2, s_{\mathrm{CE}})$ 内给出相反的保留/删除决策！ |
| **Decentralized Data Reduction with Quantization Constraints**（Ge Xu, Shengyu Zhu, Biao Chen，*IEEE TSP* 2014） | https://arxiv.org/abs/1306.1187<br>https://arxiv.org/html/1306.1187<br>https://doi.org/10.1109/TSP.2014.2303432 | 已发表（*IEEE Trans. Signal Process.* 2014）；**已下载并精读完整 HTML 原文（Section IV-B Example 4、Theorem 4 HCI 模型与 Section IV-C 乘积分解条件）** | 指出当分布式传感器观测条件相关时，先约简到全局充分统计量再量化可能次优（Example 4），并给出隐条件独立（HCI）与联合分布乘积分解充分条件。 | **核心经典先例（明确致谢）**：该文未隔离满足 $U\perp(Y,T)$ 且 $I(Y;U\mid T,Z)=0$ 的纯混淆体制指示器，未建立**行动充分性交集充要条件** $\bigcap_u \arg\min_m C_d(t,u,m)\ne\varnothing$，未发现**全局最优交叉熵在 $(1/2,0.8575)$ 连续区间内主动删除 $U$ 而 `0-1` 风险保留 $U$** 的代理损失非等价现象，亦未揭示边缘混淆恒等而联合误差耦合相反的 **World A vs World B** 分岔！ |
| **On Task Scope and Information Retention in Source Coding**（Alireza Furutanpey, Kerstin Bunte，2026-09-29） | https://arxiv.org/abs/2609.37575<br>https://arxiv.org/html/2609.37575 | 预印本；**已下载并精读完整 HTML 原文（Section 1 与 Proposition 1 *Prescribed observation* 式 10）** | 证明面向机器编码（CfM）可丢弃的信息取决于任务范围与损失容忍集合，给出限制编码端观测不增加最小码率的边际代价差恒等条件（式 10），并指出多任务扩展时拆分特征编码率不再等于源编码率。 | 该文研究**无接收端边信息下任务集合扩展**导致的信息保留；`EXP-R21-01` 锁定**唯一固定分类任务与固定损失**，证明仅因接收端已持有一份有混淆的边信息 $Z_{\mathrm{rx}}$，发送端就必须保留对任务本身零预测增益的混淆消歧线索 $U$。 |
| **Operational Indirect Rate-Distortion Functions for Classification Tasks**（Yann Miguet, Elsa Dupraz, Philippe Mary，2026-11-05） | https://arxiv.org/abs/2611.07946<br>https://arxiv.org/html/2611.07946 | 预印本；**已下载并精读完整 HTML 原文（Section III-A Definition 1 *Estimate-and-compress* $R_1(D)$ 与 Proposition 1 层级关系）** | 定义并量化点对点分类编码中“先做 MAP 估计 $\tilde{X}=f_B(Z)$ 再压缩”的操作率失真损失 $R_1(D) - R_I(D)$ 及网络架构/训练损失造成的速率间隙。 | `arXiv:2611.07946` 考察点对点无边信息下硬分类压缩 vs 软后验压缩；在 `EXP-R21-01` 的最小模型中，发送端完整后验 $P(Y\mid T,U) = P(Y\mid T)$ 对 $U$ 完全不变（保留完整软后验向量仍会 `100%` 丢弃 $U$！），从而证明边信息有限码率编码充分性严格强于贝叶斯后验充分性！ |
| **Synergy-Aware Symbol Allocation for Distributed Semantic Communication**（Fan Gao, Youzheng Wang, Zhijin Qin, Xiaoming Tao，2026-10-31） & **SynIB**（Kontras et al.，2026-05-12） | https://arxiv.org/abs/2611.00648<br>https://arxiv.org/html/2611.00648<br>https://arxiv.org/abs/2606.09853 | 预印本（ICC 2027 投稿 / arXiv 2026）；**已下载并精读 `2611.00648` 完整 HTML 原文（式 4 协同选符目标与 Section III-B 矩阵 Rényi 协同信用）** | 针对异或奇偶校验类跨端正协同信源（$I(Y;U_1,U_2) > I(Y;U_1)+I(Y;U_2)$），引入互信息协同信用项奖励联合涌现的任务证据。 | **精确区分协同信息与零增益编码引导**：在 `EXP-R21-01` 中 $I(Y;U\mid T,Z)=0$ 且 $I(Y;U)=0$，故一切基于互信息/Rényi 协同增量的特征保留准则给 $U$ 打出的协同信用**恒等于 `0`**，会与经典 IB 一同误删 $U$；而**盲评联合混淆经验 Bayes `0-1` 码表杀手基线 `KB1`** 直接捕获有限码率行动充分性破缺！ |
| **Multiclass Classification, Information, Divergence, and Surrogate Risk**（John C. Duchi, Khashayar Khosravi, Feng Ruan，2016 / *Ann. Statist.* 2018） | https://arxiv.org/abs/1603.00126 | 已发表（*Ann. Statist.* 2018）；**已核实 arXiv 元数据与量化器—代理损失一致性框架** | 证明联合选择有限量化器与多分类器时，标准分类校准（Bayes 一致性）不足以保证不同凸代理损失选出相同的最优量化表示。 | **核心统计基础（明确致谢）**：我们将量化器损失不等价具体落实到“接收端边信息下零预测增益特征 $U$ 是否被编码器完全抹除”的通信现象，在精确闭式根 $s_{\mathrm{CE}}\approx 0.8574656893$ 与两套真实物理多传感系统中直接对决交叉熵选码 `C1` 与 `0-1` 联合混淆码表 `KB1`！ |

### 2.2 围绕 `EXP-R21-02`（盲选 `P-4`：有限两比特顶点编码下的分布式二元语义同步相变与空间集中反例）的核心先例核查

| 论文标题、作者与时间 | 原始链接 | 发表状态与核实深度 | 先例已解释/覆盖的内容 | 本轮 `EXP-R21-02` 仍能检验的实质差异与最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **An Information-Percolation Bound for Spin Synchronization on General Graphs**（Emmanuel Abbe, Enric Boix，*Ann. Appl. Probab.* 2019） & **Exact reconstruction thresholds on hypertrees over a symmetric binary alphabet**（Yuzhou Gu，2026-06-19） | https://arxiv.org/abs/1806.03227<br>https://arxiv.org/abs/2606.21699<br>https://arxiv.org/html/2606.21699 | 已发表（*AAP* 2019）与 2026 预印本；**已核实 `1806.03227` 并精读 `2606.21699` 完整 HTML 原文（Theorem 1 对称二元超树重构阈值 $(r-1)d\lambda^2\le 1$）** | 给出一般图上直接观测带噪边交互时的 $\chi^2$ 信息渗流上界（Abbe–Boix）及 $r$-一致超树广播的 Kesten–Stigum 紧重构阈值（Gu 2026）。 | 上述工作均假设图或超图的边通道外生固定；`EXP-R21-02` 研究每个顶点受 **`2-bit` 发送预算与平均局部任务失真 $D$** 双重约束时**内生选择顶点量化映射** $f_i:\{\pm 1\}^3\to\{0,1,2,3\}$，并用盲评全部 `65,536` 张表的精确有理数非线性角点凸不等式 $\sum_{a<b}(v_{ab}-2D)_+\le 1-2D$ 控制全部 `5,568` 张超线性编码表！ |
| **Semantic Rate-Distortion for Bounded Multi-Agent Communication: Capacity-Derived Semantic Spaces and the Communication Cost of Alignment**（Anthony T. Nixon，2026-04-10） | https://arxiv.org/abs/2604.09521<br>https://arxiv.org/html/2604.09521 | 预印本（34 页）；**已下载并精读完整 HTML 原文（Theorem 18 语义信道容量阈值 $R_{\mathrm{crit}}=\log|\mathcal{Q}_A|-\log|\mathcal{Q}_B|$ 与 Section 7 Wyner–Ziv 归约）** | 证明不同计算容量智能体诱导不同商 POMDP 语义字母表，单向通信低于结构临界码率 $R_{\mathrm{crit}}$ 时意图保持失真存在严格正下界。 | 该文刻画**两智能体非对称状态抽象粒度差**导致的单向临界码率；`EXP-R21-02` 考察 $N$ 个同构分布式节点在未知局部极性 $s_i\in\{\pm 1\}$ 下因“独立随机选码 $q=p^2$ vs 配对协同选码 $q=p$ vs 空间弧集中选码”引发的临界失真指数分岔（$\Omega(\sqrt{\varepsilon})$ vs $\Theta(\varepsilon)$ vs 局部 $O(\varepsilon^2)$）。 |
| **Sheaf-Based Federated Representation Learning**（Gabriele D'Acunto, Sergio Barbarossa, Paolo Di Lorenzo 等，2026-08-08） & **Learning Network Sheaves for AI-native Semantic Communication**（Grimaldi 等，Asilomar 2025） & **Relative Representations**（Hüttebräucker 等，2024） | https://arxiv.org/abs/2608.10016<br>https://arxiv.org/html/2608.10016<br>https://arxiv.org/abs/2512.03248<br>https://arxiv.org/abs/2411.19719 | 2026 预印本与 Asilomar 2025 会议论文；**已下载并精读 `2608.10016` 完整 HTML 原文（Sheaf-Laplacian 粘合正则项与 Theorem H.3 收敛界）** | 利用共享未压缩导频/锚点样本集学习正交 Procrustes 层映射或相对锚点投影，实现无共享标签的异构潜空间对齐。 | 这些工作假设**共享锚点/导频集合本身已被各节点同步选定并传输**；`EXP-R21-02` 正是追问：当每个节点在稀疏共现事件上仅有 `2 bits` 预算且不能免费上传全部局部锚点值时，无协调独立选码是否在低噪声下遭遇 $\Omega(\sqrt{\varepsilon})$ 统计相变壁垒，以及共享事件编号确定性哈希 `KB1` 能否以零额外通信开销直接跨过该壁垒！ |
| **Joins on Samples: A Theoretical Guide for Practitioners**（Dawei Huang, Dong Young Yoon, Seth Pettie, Barzan Mozafari，2019） & **Distributed Gaussian Mean Testing: messages, samples, and coins**（Canonne, Nimitt，2026-05-28） & **Small-World Spin Models**（Nikoletopoulos 等，2004） | https://arxiv.org/abs/1912.03443<br>https://arxiv.org/abs/2605.29426<br>https://arxiv.org/abs/cond-mat/0402504 | 已发表与 2026 预印本；**已通过 arXiv API 核实全部元数据与核心定理** | 揭示独立随机抽样导致表连接二次损失 $p^2$ 而协调哈希抽样保留线性碰撞 $p$（Huang 等）、公共随机性对分布式检验样本—比特权衡的作用（Canonne–Nimitt）及环加随机弦 Ising 相图（Nikoletopoulos 等）。 | **最强杀手基线与反例来源（明确致谢）**：将协调哈希直接实例化为**零额外开销共享事件编号哈希杀手基线 `KB1_SharedEventID_Hash`**，同时正面实测盲评构造的两项无共享编号**空间弧集中反例 `CE1_ContiguousArc` 与 `CE2_EndpointPairInArc`**，检验固定正全局恢复优势 $\mathrm{Acc}_{\mathrm{global}}\ge 1/2+\eta$ 是否严格阻止消失局部弧段投机！ |

### 2.3 本轮通过 `literature-search-arxiv` 检索与全文核查涉及的全部公开论文 URL 清单（共 33 篇 arXiv 原始链接）
1. https://arxiv.org/abs/2604.26744 （全文 HTML：https://arxiv.org/html/2604.26744 ）
2. https://arxiv.org/abs/2609.37575 （全文 HTML：https://arxiv.org/html/2609.37575 ）
3. https://arxiv.org/abs/2611.07946 （全文 HTML：https://arxiv.org/html/2611.07946 ）
4. https://arxiv.org/abs/2611.00648 （全文 HTML：https://arxiv.org/html/2611.00648 ）
5. https://arxiv.org/abs/1306.1187 （全文 HTML：https://arxiv.org/html/1306.1187 ）
6. https://arxiv.org/abs/2604.09521 （全文 HTML：https://arxiv.org/html/2604.09521 ）
7. https://arxiv.org/abs/2606.21699 （全文 HTML：https://arxiv.org/html/2606.21699 ）
8. https://arxiv.org/abs/2608.10016 （全文 HTML：https://arxiv.org/html/2608.10016 ）
9. https://arxiv.org/abs/1603.00126
10. https://arxiv.org/abs/1806.03227
11. https://arxiv.org/abs/1912.03443
12. https://arxiv.org/abs/2109.00172
13. https://arxiv.org/abs/2202.05769
14. https://arxiv.org/abs/2209.07663
15. https://arxiv.org/abs/2302.08494
16. https://arxiv.org/abs/2404.18688
17. https://arxiv.org/abs/2410.20868
18. https://arxiv.org/abs/2411.19719
19. https://arxiv.org/abs/2502.17922
20. https://arxiv.org/abs/2508.05640
21. https://arxiv.org/abs/2510.27382
22. https://arxiv.org/abs/2512.03248
23. https://arxiv.org/abs/2604.21274
24. https://arxiv.org/abs/2604.23197
25. https://arxiv.org/abs/2604.24806
26. https://arxiv.org/abs/2605.29426
27. https://arxiv.org/abs/2606.09853
28. https://arxiv.org/abs/2609.36263
29. https://arxiv.org/abs/2611.02618
30. https://arxiv.org/abs/2612.05004
31. https://arxiv.org/abs/0801.0756
32. https://arxiv.org/abs/cond-mat/0402504
33. https://arxiv.org/abs/quant-ph/9904093
