# 第 14 轮阶段 2：跨十四轮全历史去重（192 项提案 / 33 项实测）、2025–2026 原文全文核查与外部公开新数据源发现矩阵

- **所属周期与轮次**：第四周期第 2 轮（总第 14 轮，跨学科新机制迁移专场）
- **查重基准范围**：全工作树第 1–13 轮累计 **177 项历史提案**、**33 项已执行真实实验**（`EXP-R1-01` 至 `EXP-R13-02`）、`DATASETS.csv` 已登记 **59 条数据源**，以及本轮阶段 1 四间全隔离 `xhigh` 盲室独立提交的 **15 项新提案**（累计 **192 项提案**）。
- **文献检索工具与合规声明**：本阶段检索严格调用 `literature-search-arxiv`（自动限速 API 检索与原文 PDF/HTML 下载全文核读）与 `literature-search-openalex`（学术元数据与 DOI 解析核验），所有用于本报告结论的论文原始 URL 与 DOI 均在第三节与第六节完整列出；区分**已正式发表（Published）**、**预印本全文核实（Preprint — Full-Text PDF/HTML Verified）**与**预印本摘要核实（Preprint — Abstract Verified）**。

---

## 一、全历史 192 项提案去重与本轮 15 项盲室提案筛选处置表

按**研究对象、干预变量、待解释现象、判别实验**四要素与 R1–R13 全部历史记录逐项比对，严格剔除历史结构变体、低余量重命名复现与偏物理层功率渐近问题，保留 **7 项机制真正正交的跨学科候选**（信源/生成第一层与信道决策第二层严格均衡约 50% : 50%），并以确定性随机置换 `PCG64(2026122914)` 匿名编号为 **`候选 #1` 至 `候选 #7`** 送交阶段 3 反方盲审：

| 原始盲室编号 | 核心迁移机制与现象预测 | 所属研究层 | 与 R1–R13 历史记录查重比对 | 阶段 2 处置结果 | 阶段 3 匿名随机编号 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `R14_A-提案一` | **因果推断/主动实验设计**：发送无互信息观测位置指针 $J\perp Y$（$I(J;Y)=0$）对决发送含噪当前判断 $A$，任意联合编码全局切换阈值 $q^\star=\frac{1-2a}{1-a}$，被动历史下 $c$ 不可辨识 | 第一层 + 第二层桥接 | 与 `EXP-R5-01`（接收端私有混淆双步查询）及 `EXP-R12-03`（付费广播回执）均不同：核心变量为发送端编码“零当前互信息但改变未来观测分布的行动指针” | **晋级盲审** | **`候选 #7`** |
| `R14_A-提案二` | **形式化验证共同不变量**：$u\oplus v\oplus w=\theta$ 构造两两事实交集完全相同的双世界，单载荷安全交集 $\bigcap_{x\in C}\mathcal F(x)\ne\varnothing$ 决定冗余分岔 | 第一层 | 底层分布采用与 `EXP-R6-01` 同构的三阶 XOR 奇偶构造，且单载荷安全交集与完整细节恢复权衡已在 `EXP-R7-02` / `EXP-R8-01` 渐进相关性码本中系统检验 | **查重拦截归档** | — |
| `R14_A-提案三` | **群表示论/特征函数相位干涉**：时间同步抖动均值 $\mathbb E[E]=-\frac{1}{6}$、二阶矩 $\mathbb E[E^2]=\frac{9}{2}$、$|E|$ 分布与熵完全相同下，特征函数 $\phi_1=\frac{iq}{\sqrt{3}},\phi_2=\frac{i(1-q)}{\sqrt{3}}$ 使高低频比特分配完全反转，并以香农率失真逆定理严格击败任意跨频非线性联合 VQ（$\Delta D=\frac{7}{75}$） | 第一层 + 第二层桥接 | R1–R13 从未研究群变换参考系抖动在低阶矩与 $|E|$ 分布全不变下的傅里叶有效权重反转及间接率失真下界 | **晋级盲审** | **`候选 #5`** |
| `R14_A-提案四` | **机制设计/贝叶斯说服服从约束**：接收端自主执行 $\Pr(Y=1\mid M,D)\ge 0.85$ 门槛时，$\mathrm{BSC}(\epsilon)$ 上私有随机化披露严格优于全部确定性联合编码（`29.75% > 26.625%`） | 第一层 + 第二层 | 私有随机种子对决确定性编码结构毗邻 `EXP-R9-01` / `EXP-R11-01`，置信门槛选择性发布毗邻 `EXP-R10-02`，且有限样本 Clopper–Pearson 下界校准松弛易吞没 `3.125 pp` 台阶边界收益 | **查重合并归档** | — |
| `R14_B-提案A` | **非平衡弛豫/流式因果条件感知记忆**：仅 $t=0$ 单次丢包、$t\ge 1$ 信道 `100%` 完美恢复下，不可撤回输出与自然转移规律约束 $\Delta_t\le\epsilon_t$ 迫使任意因果生成接收机以 $d_t^\star=[r d_{t-1}^\star-\epsilon_t]_+$ 持续输出错误事实（$D_\infty^\star=\frac{2\pi(1-\pi)}{1-r}$），决定事件持续性加权前置保护 | 第一层主干 + 第二层保护 | 与 `EXP-R1-01`（视频旧记忆融合权重）及 `EXP-R9-01`/`EXP-R11-01`（静态帧独立 `TV=0`）本质不同：揭示信道完全恢复后“已公开生成历史对未来自然动态的不可逆锁定前沿” | **晋级盲审** | **`候选 #6`** |
| `R14_B-提案B` | **统计物理渗流相变与对称性破缺**：跨片段相对对应包 $R_{ij}=X_iX_j$ 接收率上升（$d=d_0 p > 1$）使平均身份错误率单调下降，同时在巨连通分量越过 $d_c=2\ln 2\approx 1.386$（$\tau=0.75$）时触发整段灾难性身份翻转概率相变跃升 $0\to\Phi(-\sqrt{\gamma\rho})$，并决定面向巨分量的 1-bit 反馈锚定 | 第一层主干 + 第二层反馈 | R1–R13 无随机图渗流驱动“平均失真下降与全局灾难错误跃升反向分岔”之机制，理论判别力极强 | **晋级盲审** | **`候选 #3`** |
| `R14_B-提案C` | **部分识别与缺失模态实验设计**：三传感器分布 $P_p(a,b,c)=\frac{1}{8}[1+(2p-1)abc]$ 两两边缘恒为 $1/4$ 致生成先验不可辨识，最优完整三模态调度 $k^\star\sim\sqrt{n/2}$ | 第一层 + 第二层 | 核心数学分布 $P_p(a,b,c)=\frac{1}{8}[1+(2p-1)abc]$ 与第 6 轮 `EXP-R6-01` 完全同源（当时已在真实生物测量集检验两两边缘与三阶奇偶假设边界） | **查重拦截归档** | — |
| `R14_B-提案D` | **稀有事件多重检验与高斯能量分解**：$D_h+I_h\le hE\log M$ 下稀有事实存在性与位置辨认分离，1-bit 及时 CSI 将渐近能量从 $1+\beta/\eta$ 降至 $\max\{\beta/\eta,1+\beta\}$ | 第二层 | 分层存在性/细节与 1-bit CSI 已在 `EXP-R8-03` 实测，且核心推导偏向渐近 AWGN 分块衰落功率系数分配 | **边界与查重归档** | — |
| `R14_C-C1` | **非嵌套语义五级需求量化**：双包边缘到达率同为 $1/2$、联合到达率 $s$ 驱动 $AA\to AB\to AC$ 分区切换，相对固定四码字量化器净收益 $\Delta D=1/156$ | 第一层 + 第二层 | 直接重现 `EXP-R3-01` 与 `EXP-R4-02`（双包擦除下语义划分不相容），且相对固定四码字量化器理论余量仅 `1/156 = 0.64%` | **查重拦截归档** | — |
| `R14_C-C2` | **库存提前期方差与反馈期权价值**：前向信道与平均反馈延迟 $\mathbb E[D]=2$ 完全相同，反馈抖动 $\lambda>\lambda_c=3/7$（$\eta<4/7$）使购买反馈反输前向联合编码 | 第二层 | 付费反馈扣除前向时隙预算已在 `EXP-R4-03` 检验，等均值延迟方差跨越硬截止期已在 `EXP-R5-02` 检验，组合创新度弱于 `C3` 与 `D3` | **查重合并归档** | — |
| `R14_C-C3` | **高阶信念与电子邮件博弈协调反转**：双端收包独立同分布 $(1/2)^2$、到达时间边缘 $(0.3,0.3,0.4)$ 与全部一阶对端可靠性后验（$P(Z_j=1\mid E)=\frac{15}{17}>P(Z_j=1\mid M)=\frac{5}{6}>\frac{4}{13}$）100% 不变，仅改变双端到达时间耦合 $K_t$ 即令最优协同在对端可靠性更低的 `83.33%` 启动、更高的 `88.24%` 停止（同 `4.5%` 算力占空比净胜 `+0.045`） | 第二层主干 | 严格超越 `EXP-R11-02`（后者改变了 $P(Z_2=1\mid Z_1=1)$ 一阶条件送达率）：此处一阶可靠性后验恒定不变，纯由二阶信念诱导局部可靠性单调排序反转 | **晋级盲审** | **`候选 #2`** |
| `R14_D-D1` | **代数统计 Markov 基与列联表纤维一致性悖论**：给定全部二维边缘统计事实 $Ax=s$ 且拥有 `100%` 精确真实生成先验，强制输出全局合法一致表（如三阶拉丁方纤维）将单元格事实错误率从局部 MAP 的 `1/2` 推高至 `7/12`（`+8.33 pp`）；且两条同为 `1 bit` 熵的消息因桶内汉明几何差异产生 `1/2` vs `1/3` 错误率 | 第一层主干 | 与 `EXP-R9-01`/`EXP-R11-01`（跨样本边缘分布 `TV=0` 约束）完全正交：在零感知分布约束、单实例确定性组合约束纤维 $\mathcal F_s$ 上揭示“全局自洽生成损害局部事实准确率” | **晋级盲审** | **`候选 #1`** |
| `R14_D-D2` | **跨传感器几何相位与滞回环有向面积**：$W=\oint F\,dq$ 下单端零互信息，1-bit 倍频相位折叠 $\operatorname{sgn}(\sin 5\theta)$ 达 `100%` 符号准确率（连续弧段量化上限 `60%`）而波形相位 MSE 反恶化 `0.905 > 0.595` | 第一层 | 单谐波相位提取后本质等价于一维模量化 / Wyner–Ziv 陪集分箱，与 `EXP-R8-02`（65,535 胞腔精确离散 Heegard–Berger / Wyner–Ziv 分箱吸收分布式波形函数收益）高度平行 | **查重拦截归档** | — |
| `R14_D-D3` | **数字无冒险共识逻辑与证明路径切换**：$Y=(\neg I\land X_0)\lor(I\land X_1)\lor(X_0\land X_1)$ 在零猜测可验证执行下，首跳反馈及时率 $q < q_c = 2s-1$ 时智能体主动跳过决定分支的索引变量 $I$，直接并发查询 $(X_0,X_1)$ 获取无索引共识证明（等字节等调用净胜 `+12.5 pp`） | 第二层主干 | 与 `EXP-R8-01`（发送端单向渐进打包）和 `EXP-R5-02`（本地投机计算）均不同：信道反馈延迟直接改变多跳交互式工具/数据包查询的布尔证明路径选择 | **晋级盲审** | **`候选 #4`** |
| `R14_D-D4` | **随机场 Ising 模型二部最小割协同**：单端准确率、局部置信度与全局错误相关性均不变，公共模式 $m$ 改变局部标签对共同失效分布（`55.83% > 50.00%`） | 第二层 | 与 `R14_C-C3` 同属单链可靠性不变下的双智能体协同，且依赖行动前额外广播公共模式比特 $m$；被无需公共模式且实现一阶可靠性排序严格反转的 `R14_C-C3` 吸收 | **合并入 `候选 #2`** | — |

---

## 二、晋级 7 项匿名候选的近两年（2025–2026）与经典文献原文核查矩阵

以下对每项晋级候选核对最接近的 2–3 篇文献（重点核查已下载原文 PDF/HTML 中的精确定义与定理公式）：

### 2.1 `候选 #1`（代数统计 Markov 基列联表纤维全局一致性悖论与等熵几何编码）
1. **Diaconis, P., & Sturmfels, B. (1998)**, *"Algebraic algorithms for sampling from conditional distributions"*, **The Annals of Statistics**, 26(1), 363–397. URL: https://projecteuclid.org/journals/annals-of-statistics/volume-26/issue-1/Algebraic-algorithms-for-sampling-from-conditional-distributions/10.1214/aos/1030563990.full （**已发表经典**）
   - **重合点与实质差异**：奠定了给定线性充分统计量 $Ax=s$ 时非负整数列联表纤维 $\mathcal F_s=\{x\in\mathbb N^d: Ax=s\}$ 与环面理想二项式生成元（Markov 基）的代数结构，用于构造不可约 MCMC 条件采样；未研究有限码率通信下“强制解码落入 $\mathcal F_s$ 相对逐格 Bayes 最优查询的事实风险增量 $\Delta_{\mathrm{con}}$”及纤维上最小汉明直径量化划分。
2. **Rapallo, F., & Yoshida, R. (2010)**, *"Markov bases and subbases for bounded contingency tables"*, **Annals of the Institute of Statistical Mathematics** (`arXiv:0905.4841v3`). URL: https://arxiv.org/abs/0905.4841 （**已发表，原文 PDF 全文核实 Eq. (1)–(8)**）
   - **重合点与实质差异**：全文核对第 2 节 Eq. (1)–(5) 对有界列联表与结构零纤维 $F_T=\{n\in\mathbb N^k: A_T(n)=A_T(n_{\mathrm{obs}})\}$ 的刻画：当存在上界或结构零（如三阶拉丁方等价于元素取 $\{0,1\}$ 的三维 $3\times 3\times 3$ 边缘和全 1 表）时，$2\times 2$ 局部子式移动不再连通纤维，最小 Markov 移动度上升至 6。`候选 #1` 将该高阶非局部组合刚性迁移至生成式结构化通信，导出精确一致性代价 $\Delta_{\mathrm{con}}=\frac{1}{N}\min_{\hat x\in\mathcal F_s}\sum_e[\max_k P_e(k)-P_e(\hat x_e)]$ 与同熵 1-bit 消息桶内汉明距离差异（`1/2` vs `1/3`）。
3. **De Loera, J. A., et al. / Zenodo & OpenAlex Record (2011 / 2017 / 2026)**, *"Markov Bases for Sudoku Grids"* (https://doi.org/10.1007/978-3-642-21037-2_28, **已发表**) & *"Random sampling of Latin squares via binary contingency tables"* (https://arxiv.org/abs/1703.08627, **预印本摘要核实**).
   - **最强可比方法**：① 逐单元格独立后验 MAP（放宽全局表合法性约束）；② 纤维 $\mathcal F_s$ 上基于精确查询汉明损失的最小 Bayes 风险（MBR / $k$-medoids）整数规划码本；③ 直接稀疏残差熵编码（将边缘统计量 $s$ 的传输比特严格计入总码率！）。

### 2.2 `候选 #2`（高阶信念与到达时间耦合驱动的协同推理局部可靠性排序反转）
1. **Rubinstein, A. (1989)**, *"The Electronic Mail Game: Strategic Behavior Under 'Almost Common Knowledge'"*, **American Economic Review**, 79(3), 385–391; 及 **Morris, S., & Shin, H. S. (2002)**, *"Coordination, Communication, and Common Knowledge: A Retrospective on the Electronic-mail Game"*, **Oxford Review of Economic Policy**, 18(4), 433–445, https://doi.org/10.1093/oxrep/18.4.433 （**已发表经典**）
   - **重合点与实质差异**：经典电子邮件博弈通过有损确认链长度 $T_1,T_2$ 证明有限阶互知可由逆向归纳全部坍缩至保守动作；而在 `候选 #2` 中，仅单次前向 1-bit 广播、零确认回执，双端收包 $(Z_1,Z_2)\sim\mathrm{Bern}(1/2)^{\otimes 2}$ 独立同分布且每个局部到达时间观测下的一阶对端收包后验 $P(Z_j=1\mid M_i)$ 严格恒定，仅由双端共同到达时的延迟耦合矩阵 $K_t$ 引发**一阶可靠性排序与最优协同决策的严格反转**（`83.33%` 启动而 `88.24%` 停止）。
2. **Rospuskova, O., Tamuz, O., & Zhang, J. (2026.07)**, *"Local Global Games and Network Common Learning"*, `arXiv:2607.28821v1`. URL: https://arxiv.org/abs/2607.28821 （**2026 预印本，原文 PDF 全文核实第 1–4 页**）
   - **重合点与实质差异**：全文核读第 2–3 页“network $q$-belief”与“information boundary”定理：指出即使每个智能体对自然状态的一阶置信度任意高，观测邻域边界几何仍通过迭代高阶信念决定协同能否维持。`候选 #2` 将该高阶信念不动点机制具象化为无线广播到达时间类型耦合，在零拓扑改动与固定 `4.5%` 推理占空比下构造可干预实验。
3. **Reasoner, J., & Bezzo, N. (2026.05)**, *"Higher Order Reasoning for Collaborative Communicationless Mobile Robot Operations"*, `arXiv:2605.21901v1`. URL: https://arxiv.org/abs/2605.21901 （**2026 预印本摘要核实**）
   - **最强可比方法**：① 基于一阶对端收包后验 $P(Z_j=1\mid M_i)$ 的任意单调门限策略及公共随机数混合（同 `4.5%` 算力占空比匹配基线）；② 允许非对称动作表的全局双智能体穷举最优局部映射 $(f_1(M_1),f_2(M_2))$。

### 2.3 `候选 #3`（结构一致性渗流巨分量诱发的平均失真下降与灾难性身份翻转反向相变）
1. **Abbé, E., Bandeira, A. S., Bracher, A., & Singer, A. (2014)**, *"Decoding binary node labels from censored edge measurements: Phase transition and efficient recovery"*, **IEEE Transactions on Network Science and Engineering**, 1(1), 10–22. DOI: https://doi.org/10.1109/TNSE.2014.2368716 （**已发表经典**）
   - **重合点与实质差异**：刻画了 Erdős–Rényi 随机图上带噪/删失边乘积观测 $R_{ij}=X_i X_j$ 的 $\mathbb Z_2$ 同步精确恢复阈值（模全局符号翻转 $\pm X$！）。注意经典 $\mathbb Z_2$ 同步度量默认对全局符号翻转取商空间 $\min(\|\hat X-X\|,\|\hat X+X\|)$；而 `候选 #3` 恰恰抓住语义通信接收机输出不可取商空间的致命现实——当全视频绝对身份提示总能量 $\gamma$ 有限（每片段信号 $\sqrt{\gamma/n}$）时，跨片段对应包增多跨越渗流阈值 $d>1$（尤其 $\rho>2\tau-1 \iff d_c=2\ln 2$）把原本分散在 $1/2$ 附近的小分量独立错误锁死进同一个巨连通分量整体方向歧义，从而**同时压低平均错误率并引爆整段视频超过 $\tau$ 比例认错人的灾难尾部风险**！
2. **Kireeva, A., Bandeira, A. S., & Kunisky, D. (2024.06)**, *"Computational lower bounds for multi-frequency group synchronization"*, `arXiv:2406.03424v1`（URL: https://arxiv.org/abs/2406.03424 ，**原文 PDF 全文核实第 1–4 页**）及 **Li, Z. (2026.01)**, `arXiv:2601.20522v1`（URL: https://arxiv.org/abs/2601.20522 ，**2026 预印本摘要核实**）
   - **重合点与实质差异**：研究全连接高斯加噪下的群同步谱算法与低度多项式计算相变；未涉及稀疏丢包关系图渗流巨分量下的微弱锚点对称性破缺尾部灾难及面向巨分量的 1-bit 有限反馈消歧。
3. **Romanov, E., & Gavish, M. (2020)**, *"The Noise-Sensitivity Phase Transition in Spectral Group Synchronization Over Compact Groups"*, **Applied and Computational Harmonic Analysis**, 49(3), 935–970 (`arXiv:1803.03287v2`, https://doi.org/10.1016/j.acha.2019.05.002, **已发表**).
   - **最强可比方法**：① 放弃硬连通一致性的松弛软信念传播 / 软 Ising 边缘后验解码（检验软化边约束能否在不显著牺牲平均准确率下消除灾难翻转！——这是阶段 3 必须重点追查的杀手基线）；② 随机片段/最高局部不确定性片段 1-bit 反馈查询 vs 巨分量风险加权 1-bit 反馈查询。

### 2.4 `候选 #4`（布尔共识定理无冒险证明路径切换：反馈变慢迫使智能体跳过关键分支变量 $I$）
1. **Huffman, D. A. (1957)**, *"The Design and Use of Hazard-Free Switching Networks"*, **Journal of the ACM**, 4(1), 47–62; 及 **Eichelberger, E. B. (1965)**, *"Hazard Detection in Combinational and Sequential Switching Circuits"*, **IBM Journal of Research and Development**, 9(2), 90–99. （**已发表经典**）
   - **重合点与实质差异**：数字电路无冒险设计利用共识项 $X_0\land X_1$ 消除开关跃迁瞬态毛刺；`候选 #4` 将共识蕴涵项迁移至有延迟反馈的多跳语义工具查询流，在零猜测可验证约束 $\mathcal C_f(O)=1$ 下导出首跳查询从“查分支索引 $I$”向“跳过 $I$ 直查双候选 $(X_0,X_1)$”切换的精确信道阈值 $q_c = 2s - 1$。
2. **Song, Z., Zhao, W., Liu, Y., et al. (2026.12)**, *"Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents (SWAN)"*, `arXiv:2612.00940v1`. URL: https://arxiv.org/abs/2612.00940 （**2026 预印本，原文 PDF 全文核实第 1–6 页**）
   - **重合点与实质差异**：全文核读第 3 节 Definition 1（包含偏序 $\kappa(a)\sqsubseteq r$ 与无损导出 $\pi(a,\mathrm{fetch}(r,s))=\mathrm{obs}(a,s)$）及表 1（SQL 拓宽为 `SELECT *` 或删去谓词合取项）：SWAN 依赖单个工具支持更大字节开销的超集拉取以隐藏推理等待时间；而 `候选 #4` 严格锁死**总调用次数（2 次）与总通信比特（2 bit）不扩容**，利用跨工具布尔共识冗余项在部分变量缺失下构造确定性逻辑证明。
3. **Galbraith, E. (2026.06)**, *"When Does Streaming Tool Use Help? Characterizing Tool-Intent Stabilization in Streaming RAG"*, `arXiv:2606.20113v2`（URL: https://arxiv.org/abs/2606.20113 ，**2026 预印本摘要核实**）及 **Li, H., et al. (2025.03)**, *"Speculative Ad-hoc Querying (Wonder)"*, `arXiv:2503.00714v2`（URL: https://arxiv.org/abs/2503.00714 ，**2025 预印本摘要核实**）.
   - **最强可比方法**：① 基于完整二元决策图（BDD）与延迟概率 $q$ 的精确动态规划策略；② 允许校准弃权惩罚（正确 $+1$、拒答 $0$、无证明错答 $-L$）下的贝叶斯风险最优查询策略（检验有限错答惩罚 $L$ 下 $q_c$ 是否存活）；③ 全部静态二元查询对 $\{I,X_0\},\{I,X_1\},\{X_0,X_1\}$ 穷举上界。

### 2.5 `候选 #5`（等时间误差均值/方差/$|E|$ 分布/熵下群表示特征函数相位抵消与高低频比特分配反转）
1. **Stylianou, E., Gkagkos, M., & Charalambous, C. D. (2024.10)**, *"Indirect Rate Distortion Functions with Side Information: Structural Properties and Multivariate Gaussian Sources"*, `arXiv:2108.13488v3`. URL: https://arxiv.org/abs/2108.13488 （**2024 修订预印本，原文 PDF 全文核实第 1–5 页 Theorem 1 & Theorem 6**）
   - **重合点与实质差异**：全文核读第 2 页 Theorem 1（Eq. 4–8）与第 4 页 Theorem 6：在联合高斯 $(X,S,Y)$ 间接率失真模型中，条件协方差 $Q_{X,S\mid Y}$ 为常数矩阵，编码端未知边信息与已知边信息水填充速率完全相等（$R_{S;Z\mid Y}(\Delta)=R_{S;\hat X\mid Y}(\Delta)$）。`候选 #5` 引入非高斯乘法群作用 $Y_j=R(j\pi S/3)X_j$ 与接收端抖动观测 $Z=S+E\pmod{12}$：此时编码端未知 $S$ 使 Wolf–Ziv 条件均值收缩系数由群特征函数 $\phi_j=\mathbb E[e^{ij\pi E/3}]$ 决定（$w_j=|\phi_j|^2$），从而在误差均值、方差、$|E|$ 分布与熵全部不变时令有效奇异值排序发生 `100%` 翻转！
2. **Miguet, Y., Dupraz, E., & Mary, P. (2026.11)**, *"Operational Indirect Rate-Distortion Functions for Classification Tasks"*, `arXiv:2611.07946v1`（URL: https://arxiv.org/abs/2611.07946 ，**2026 预印本，原文 PDF 全文核实第 1–4 页**）及 **Liu, J., Shao, S., Zhang, W., & Poor, H. V. (2022)**, *"An Indirect Rate-Distortion Characterization for Semantic Sources"*, `arXiv:2201.12477v2`（URL: https://arxiv.org/abs/2201.12477 ，**已发表/全文核对模型**）.
   - **重合点与实质差异**：将间接率失真应用于语义特征恢复与分类任务，采用线性高斯或高斯混合反水填充（Eq. 16, 19）；均未发现周期对称群上低阶误差矩相同而高阶特征函数反相引起的频带分配倒置。
3. **最强可比方法**：① 仅依据同步误差方差 $\operatorname{Var}(E)$ 或 $|E|$ 分布分配码率的传统低频优先水填充基线；② 跨频带任意非线性联合矢量量化器（如全空间 $2^R$-中心 `k-means++` 联合 VQ + 接收端精确经验条件均值解码 $\mathbb E[Y\mid M,Z]$）；③ 等概率双信道混合下的最优静态码率分配 $(r_1,r_2)=(1,1)$。

### 2.6 `候选 #6`（信道恢复后流式因果感知记忆诱发的指数级幻觉持续前沿 $d_t^\star = [r d_{t-1}^\star - \epsilon_t]_+$）
1. **Stavrou, P. A., & He, Z. (2026.09)**, *"Sequential Lossy Compression With Causal Conditional Perception"*, `arXiv:2609.08611v1`. URL: https://arxiv.org/abs/2609.08611 （**2026 预印本，原文 PDF 全文核实第 1–6 页 Eq. (3) & Theorem 1–3**）
   - **重合点与实质差异**：全文核读第 2 页 Eq. (3) 与第 4 页 Theorem 3：该文定义的因果条件感知损失 `PLF-CSA` 为 $\Pi_t = \mathbb E_{\hat X^{t-1}}[D(P_{X_t\mid \hat X^{t-1}}, P_{\hat X_t\mid \hat X^{t-1}})]\le P_t$，即把当前重建分布对齐到**给定错误历史 $\hat X^{t-1}$ 下的条件滤波后验 $P_{X_t\mid \hat X^{t-1}}$**！注意：若 $t=0$ 丢包错猜了 $\hat X_0\ne X_0$，而 $t=1$ 收到完美信息，按 `PLF-CSA` 允许 $\hat X_1$ 以背离自然语音持续规律的跳变率立刻切回 $X_1$；相反，`候选 #6` 约束的是**接收端对外输出的连续流本身必须服从真实马尔可夫自然转移率** $\Delta_t = \mathbb E|P(\hat X_t=1\mid \hat X_{0:t-1}) - P_{\text{true}}(X_t=1\mid X_{t-1}=\hat X_{t-1})|\le \epsilon_t$（对应联合时间真实性 `PLF-JD`），从而在有限二元状态上导出精确分段线性不可逆前沿 $d_t^\star = [r d_{t-1}^\star - \epsilon_t]_+$！
2. **Salehkalaibar, S., Phan, B., Chen, J., Yu, W., & Khisti, A. (2023 / 2025)**, *"On the Choice of Perception Loss Function for Learned Video Compression"*, **NeurIPS 2023** (`arXiv:2305.19301v2`, URL: https://arxiv.org/abs/2305.19301 , **已发表**) & *"Sequential Lossy Compression with Self-Adaptive Perception Loss Function"*, `arXiv:2502.10628v2` (URL: https://arxiv.org/abs/2502.10628 , **2025 预印本摘要与引文核实**); 及 **Zhang, J., Javidi, T., & Bidokhti, S. S. (2026)**, **IEEE ISIT 2026**, DOI: https://doi.org/10.1109/isit62367.2026.11654112 (**已发表**).
   - **关键创新性边界警示（送交阶段 3 盲审重点核查！）**：Salehkalaibar 等在 NeurIPS 2023 (`arXiv:2305.19301`) 与 `arXiv:2502.10628` 中**已经在 Gauss–Markov 连续源上明确命名并分析了 `PLF-JD`（联合分布感知约束）导致的“错误持久现象（error-permanence phenomenon）”**，并为此提出 `PLF-SA` 来规避它！因此，`候选 #6` 绝不能声称首次发现联合感知约束下的错误持久现象；其潜在实质增量仅在于：① 二元语义事实马尔可夫链下无需高斯假设的**精确分段线性紧下界** $d_t^\star=[r d_{t-1}^\star-\epsilon_t]_+$ 与恢复帧单步感知豁免预算分配；② **发送端基于语义事件持续系数 $r$（而非仅按当前丢包率）的异质前置保护阈值** $c < s\cdot 2\pi(1-\pi)\frac{1-r^{T+1}}{1-r}$。阶段 3 盲审须严格裁决该增量是否足以独立立项，或是否被 `PLF-SA` / 单帧过渡交叉淡入（cross-fade）简单消解！

### 2.7 `候选 #7`（发送零当前互信息观测控制指针 $J\perp Y$ 对决发送当前粗答案 $A$）
1. **Song, Y., Li, Z., Li, C., et al. (2026.07)**, *"GO-PRE: Goal-Oriented Next-Best-View Selection via Predictive Rendering Entropy for Active 3D Reconstruction"*, **ICML 2026** (`arXiv:2607.29037v1`). URL: https://arxiv.org/abs/2607.29037 （**ICML 2026 已接收发表，原文 HTML 全文核实第 1–3 节 Eq. (1)–(7)**）
   - **重合点与实质差异**：全文核读第 3 节 Eq. (2)–(7)：主动视角选择在本地最大化目标视角流形上的预测熵减 $\mathcal U(D)-\mathbb E_{y_x}[\mathcal U(D\cup(x,y_x))]$，默认决策者自身拥有全部已采集数据且无首跳通信码率瓶颈；`候选 #7` 研究的是**发送端同时拥有粗答案 $A$ 与零互信息视角线索 $J$（$I(J;Y)=0$），在仅 1-bit 首跳带宽与不可靠后续观测链路 $q$ 下何时应舍弃传答案而改传“去哪里看”**，以及被动历史日志下执行率 $c$ 的因果不可辨识性。
2. **Lindley, D. V. (1956)**, *"On a Measure of the Information Provided by an Experiment"*, **Annals of Mathematical Statistics**, 27(4), 986–1005; 及 **Safety-Aware Goal-Oriented Semantic Sensing, Communication, and Control for Robotics (2026)**, **IEEE Wireless Communications**, DOI: https://doi.org/10.1109/mwc.2026.3724982 （**已发表**）.
   - **最强可比方法**：① 任意联合映射 $f:\{0,1\}\times\{1,\dots,m\}\to\{1,\dots,k\}$ 的精确穷举全局最优编码器（覆盖混合复用编码）；② 按互信息 $I(Z_i;Y)$ 贪心特征选择的常规任务型通信编码器（验证其因 $I(J;Y)=0$ 系统性丢弃 $J$ 的盲区）；③ 真实多视角/多区域视觉数据上 $J$ 与 $A$ 存在自然统计相关（$I(J;Y)>0$ 或高置信 $A$ 无需二次观测）时的自适应置信门限编码器！

---

## 三、理想验证数据先行设计与本地清单外公开新数据源直连核验（遵循总指令第四节）

对全部 7 项晋级候选先回答“若本地一张图都没有，理想样本与标注是什么”，并在 `DATASETS.csv` 现有 59 条记录之外主动检索、实测直连（`HTTP 200 / 206`）以下 **5 套全新外部公开权威数据集**（连同 R13 已下载但 `100%` 未触碰封存的备选集 `Numenta NAB`、`FB15k-237`、`FSC-147`）：

| 对应匿名候选 | 无本地数据时的理想样本与天然独立单位 | 本轮主动检索并实测直连核验的新公开数据源（均不在 `DATASETS.csv` 前 59 行内） | 官方链接、许可与直连状态 | 能验证什么 / 不能验证什么（诚实边界） |
| :---: | :--- | :--- | :--- | :--- |
| **`候选 #1`**<br>（Markov 纤维一致性悖论） | 具备真实稀疏性、离散多级评分及多用户/多属性边缘统计约束的关系表，按**不重叠用户/实体子表**切分 | **1. MovieTweetings Public Rating Snapshots (`10K/100K`)**<br>**2. UCI Car Evaluation Complete 6-Way Relational Table (`#19`)** | • https://github.com/sidooms/MovieTweetings （MIT License，实测 `HTTP 206 OK`）<br>• https://archive.ics.uci.edu/dataset/19/car+evaluation （CC-BY-4.0，实测 `HTTP 200 OK`） | 能精确构造给定行列评分直方图 $Ax=s$ 的可行表纤维 $\mathcal F_s$ 并检验一致表生成 vs 逐格 MAP 及同熵 1-bit 划分；小规模子表可精确枚举纤维，大规模表仅能测 MCMC/ILP 近似上界。 |
| **`候选 #2`**<br>（高阶信念协同反转） | 同一物理事件具备多部位/多视角异质传感器同步观测（双端联合推理显著优于单端），按**独立受试者**切分 | **UCI Daily and Sports Activities 5-IMU Synchronized Suite (`#256`)**（8 名受试者 $\times$ 19 类动作 $\times$ 躯干/双臂/双腿 5 路同步 9 轴 25Hz 传感器） | https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities （CC-BY-4.0，实测直连 `HTTP 200 OK`） | 能用真实多肢体模型（如左臂+右腿协同识别复杂全身运动）检验单端准确率、双端协同收益与到达时间耦合 $K_t$ 反转；注意到达时间耦合 $K_t$ 为受控信道协议层参数，若主张真实无线链路存在该耦合须另测多接收机时间戳轨迹。 |
| **`候选 #3`**<br>（渗流巨分量灾难身份翻转） | 同一长序列内双目标/双对称部位具有长期连续轨迹与局部外观交换歧义，按**独立受试者或独立视频序列**切分 | **UCI Daily and Sports Activities (`#256`)** 左右对称肢体（左臂 vs 右臂 / 左腿 vs 右腿）跨片段对应流 + **ETHZ DAVIS-2017 多实例掩码序列**（仅在晋级且严格核对零历史泄漏时用） | https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities （CC-BY-4.0，实测 `HTTP 200 OK`） | 能在真实双对称轨迹片段上严格测量“跨片段对应包增多 $\to$ 平均错误下降但 $>75\%$ 全局左右身份翻转率相变跃升”及巨分量 1-bit 锚定收益；须同时测试软信念传播基线。 |
| **`候选 #4`**<br>（布尔共识无冒险证明路径） | 具有真实主外键多跳连接、多候选记录一致性率 $s\in(0.5,1)$ 自然变化的跨表关系数据库，按**独立实体簇/客户簇**零交集切分 | **Chinook Multi-Table Relational SQLite Database**（11 张真实关系表：`Customer`–`Invoice`–`InvoiceLine`–`Track`–`Album`–`Artist`）+ 备选零触碰 **FB15k-237** | https://github.com/lerocha/chinook-database （MIT License，`Chinook_Sqlite.sqlite` 实测 `HTTP 206 OK`） | 能在真实 SQLite 主外键二跳/多跳查询上运行零猜测证明检查器，实测 $q_c=2s-1$ 跨数据自然一致率 $s$ 的斜率 2 切换线；须严格测试有限错答代价 $-L$ 下的生存边界。 |
| **`候选 #5`**<br>（等方差时间抖动特征函数频带反转） | 真实周期性人体步态/骑行/划船连续多谐波传感器波形，按**独立受试者**零交集切分 | **1. UCI Daily and Sports Activities (`#256`)**（含跑台步态、骑行、划船等周期运动波形）<br>**2. UCI Daphnet Freezing of Gait (`#245`)**（10 名帕金森患者 64Hz 步态加速度流） | • https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities （`HTTP 200 OK`）<br>• https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait （CC-BY-4.0，实测 `HTTP 200 OK`） | 能在真实多谐波步态/运动轨迹上检验等均值、等方差、等 $|E|$ 分布时间参考误差下的高低频码率反转及相对全空间 `k-means++` 联合 VQ 的净优势；须检验真实非高斯谐波能量偏斜（基频远强于二次谐波）会否淹没反转区间！ |
| **`候选 #6`**<br>（流式感知记忆幻觉指数持续） | 具有高持续性系数 $r\in[0.85,0.99]$ 的真实二元状态时间序列（步态冻结发作段、语音活动段或工业异常窗），按**独立患者/说话人/数据流**切分 | **1. UCI Daphnet Freezing of Gait (`#245`)**（真实临床步态冻结持续事件流）<br>**2. VoxConverse Multi-Speaker Diarization RTTM Corpus**（真实多人会议说话活动时间戳）+ 备选零触碰 **Numenta NAB**（58 条工业流） | • https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait （`HTTP 200 OK`）<br>• https://github.com/joonson/voxconverse （CC-BY-4.0，实测 `HTTP 200 OK`） | 能在真实临床步态事件流与多人会议发言流上精确验证单次丢包恢复后的感知–纠错前沿 $d_t^\star=[r d_{t-1}^\star-\epsilon_t]_+$ 与持续性加权保护决策；须正面对决 Salehkalaibar 等的 `PLF-SA` 与受控单步允许跳变预算 $\epsilon_1$。 |
| **`候选 #7`**<br>（零互信息观测控制指针 vs 粗答案） | 同一实例拥有全局低分辨率/弱观测（给出含噪粗判断 $A$）与 $m$ 个候选局部高分辨率区域/多传感器视角（其中关键位置 $J$ 决定能否看清真值），按**独立场景/物理轨迹/受试者**切分 | **UCI Daily and Sports Activities (`#256`)**（躯干传感器粗判断 + 四肢 4 个候选传感器视角按需唤醒查询）+ 备选零触碰 **FSC-147**（全图粗计数分档 + 四象限高分辨率局部块回传） | https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities （`HTTP 200 OK`） | 能在真实多传感器唤醒与多区域视觉回传中检验发送视角指针 $J$ 对决发送粗判断 $A$ 的信道阈值 $q^\star$；须严格核查真实数据上 $I(J;Y)$ 是否果真接近 0 以及全部联合映射 $f(A,J)$ 穷举上界。 |

---

## 四、本阶段核验使用的全部学术文献原始链接清单（Skill Source Attribution）

1. https://arxiv.org/abs/2609.08611 （`arXiv:2609.08611v1`, Stavrou & He, 2026 — 原文 PDF 全文核实）
2. https://arxiv.org/abs/2502.10628 （`arXiv:2502.10628v2`, Salehkalaibar et al., 2025 — 摘要与引文核实）
3. https://arxiv.org/abs/2305.19301 （`arXiv:2305.19301v2`, Salehkalaibar et al., NeurIPS 2023 — 摘要与引文核实）
4. https://doi.org/10.1109/isit62367.2026.11654112 （Zhang, Javidi & Bidokhti, IEEE ISIT 2026 — OpenAlex DOI 核实）
5. https://arxiv.org/abs/2611.04693 （`arXiv:2611.04693v1`, Wang et al., 2026 — 摘要核实）
6. https://arxiv.org/abs/2108.13488 （`arXiv:2108.13488v3`, Stylianou, Gkagkos & Charalambous, 2024 — 原文 PDF 全文核实）
7. https://arxiv.org/abs/2611.07946 （`arXiv:2611.07946v1`, Miguet, Dupraz & Mary, 2026 — 原文 PDF 全文核实）
8. https://arxiv.org/abs/2201.12477 （`arXiv:2201.12477v2`, Liu, Shao, Zhang & Poor, 2022 — 摘要核实）
9. https://doi.org/10.1109/TNSE.2014.2368716 （Abbé, Bandeira, Bracher & Singer, IEEE TNSE 2014 — 经典文献核实）
10. https://arxiv.org/abs/2406.03424 （`arXiv:2406.03424v1`, Kireeva, Bandeira & Kunisky, 2024 — 原文 PDF 全文核实）
11. https://arxiv.org/abs/2601.20522 （`arXiv:2601.20522v1`, Li, 2026 — 摘要核实）
12. https://doi.org/10.1016/j.acha.2019.05.002 （`arXiv:1803.03287v2`, Romanov & Gavish, ACHA 2020 — 摘要与 DOI 核实）
13. https://arxiv.org/abs/2612.00940 （`arXiv:2612.00940v1`, Song et al., SWAN, 2026 — 原文 PDF 全文核实）
14. https://arxiv.org/abs/2606.20113 （`arXiv:2606.20113v2`, Galbraith, 2026 — 摘要核实）
15. https://arxiv.org/abs/2503.00714 （`arXiv:2503.00714v2`, Li et al., Wonder, 2025 — 摘要核实）
16. https://doi.org/10.1093/oxrep/18.4.433 （Morris & Shin, Oxford Review of Economic Policy 2002; Rubinstein 1989 — OpenAlex DOI 核实）
17. https://arxiv.org/abs/2607.28821 （`arXiv:2607.28821v1`, Rospuskova, Tamuz & Zhang, 2026 — 原文 PDF 全文核实）
18. https://arxiv.org/abs/2605.21901 （`arXiv:2605.21901v1`, Reasoner & Bezzo, 2026 — 摘要核实）
19. https://projecteuclid.org/journals/annals-of-statistics/volume-26/issue-1/Algebraic-algorithms-for-sampling-from-conditional-distributions/10.1214/aos/1030563990.full （Diaconis & Sturmfels, Annals of Statistics 1998 — 经典文献核实）
20. https://arxiv.org/abs/0905.4841 （`arXiv:0905.4841v3`, Rapallo & Yoshida, AISM 2010 — 原文 PDF 全文核实）
21. https://doi.org/10.1007/978-3-642-21037-2_28 （Markov Bases for Sudoku Grids, 2011 — OpenAlex DOI 核实）
22. https://arxiv.org/abs/2607.29037 （`arXiv:2607.29037v1`, Song et al., GO-PRE, ICML 2026 — 原文 HTML 全文核实）
23. https://doi.org/10.1109/mwc.2026.3724982 （Safety-Aware Goal-Oriented Semantic Sensing, Communication, and Control for Robotics, IEEE Wireless Communications 2026 — OpenAlex DOI 核实）
