# 第八轮（第二周期第四轮：集中挑战幸存机制、审计隐藏代价与最强静态基线）阶段 2：跨八轮 101 项提案去重、全文 PDF 精读与全新非图像公开数据源矩阵

- **执行时间**：`2026-12-28 09:07 (+08:00)`
- **文献检索合规声明**：本阶段检索与全文 PDF 下载精读严格通过 `literature-search-arxiv` 与 `literature-search-openalex` 技能完成（遵循速率限制与 `.licenses/` 许可记录），所有引用预印本、期刊论文与公开数据集的原始 URL 完整列于第二节至第四节。
- **输入盲态提案（4 间全新物理隔离盲室独立产出，共 12 项挑战提案、`7,093` 行，日志逐一核验 `cmd_exec = 0`）**：
  - `rounds/round8/proposals/R8_A_sender_stress_proposals.md`（`Q1, Q2, Q3`，`1,853` 行）
  - `rounds/round8/proposals/R8_B_receiver_stress_proposals.md`（`Q1, Q2, Q3`，`1,310` 行）
  - `rounds/round8/proposals/R8_C_channel_stress_proposals.md`（`P1, P2, P3`，`2,056` 行）
  - `rounds/round8/proposals/R8_D_nonimage_stress_proposals.md`（`D1, D2, D3`，`1,874` 行）

---

## 一、跨八轮（累计 101 项提案、17 项实测实验）与经典先例严格去重淘汰表

| 原始提案编号 | 核心机制、干预变量与解析边界 | 对照 R1–R7 全历史记录及经典文献先例 | 阶段 2 处置与理由 |
| :--- | :--- | :--- | :---: |
| `R8_A-Q3` | 块长持续期 $N$ 下的付费 1-bit CSI 回本临界点（$B_{\mathrm{total}}=2N+1$，1-bit 反馈 vs 固定基线将 1 bit 用于块内单样本精确量化，$N_{\min}=7$） | **跨轮直接重复命中**：与第四轮已实测归档的 **`EXP-R4-03`（`E3`）**（每块 $B_{\mathrm{blk}}$ 个样本支付 `1 bit` 反馈 vs 固定基线将 `1 bit` 用于块内单样本 `[1,1]->[2,1]` 正向升级，$B_{\mathrm{blk}}\le 3$ 亏损、$B_{\mathrm{blk}}=8$ 净赚 `+0.68 pp`）在数学账本、干预变量 $N\leftrightarrow B_{\mathrm{blk}}$ 与待解释现象上完全同构，仅将双属性换成三分类天文光谱 | **阶段 2 查重拦截淘汰**（遵守第 3.2 节“仅换模型、数据集或信道名称归入复现”红线） |
| `R8_C-P2` | 6-bit 均匀无结构身份 $X\sim\mathrm{Unif}\{0..63\}$ 在三包顺序擦除下支付 1-bit ACK/NACK 反馈动态改变包长 `(3,3,3)` vs `(3,6,0)` 对决静态 `(4,4,2)` 擦除码（`+7.23 pp`） | **经典先例与非语义退化命中**：提案自身已证明“固定包长仅自适应包内容 $\implies \Delta_2=0$”，且信源为完全无语义层次的独立均匀原始比特串恢复（对应 `P1` 中 $w=0$ 的零语义结构端点），实质退化为经典**单比特 ARQ 可变包长重传调度**，缺乏信源侧语义表示冲突贡献 | **阶段 2 边界拦截淘汰**（属于经典可变包长 ARQ 调度，按第一节改写为语义层问题后已被 `R8_C-P1` 完全覆盖） |
| `R8_C-P3` | 双属性 $(U,V)$（权重 `0.9:0.1`）在 `3-bit` 异质 BSC 下固定于同一子信道 `(0,3)`，随噪声在保留双属性 `(U,V,V)` 与删除次属性重复主属性 `(U,U,U)` 间切换（`+2.19 pp`，次属性错误率 `48.45%`） | **跨轮机制重复命中**：在单一高优先级属性与次要属性间随信道退化从 `(U,V)` 切换为重复 `(U,U)` 并牺牲次属性，与第三轮已确认的 **`EXP-R3-01`**（`(A,B)->(A,A)` 坍缩、次属性牺牲 `+23.56~+59.91 pp`）及第六轮盲审淘汰项 `#4` 属同一核心机制在 BSC 上的复写 | **阶段 2 查重拦截淘汰**（保留真正突破大字母表与自由比特重分配的 `R8_C-P1`） |
| `R8_B-Q2` | 接收端私有侧信息可用概率 $p$ 扫描下反馈预算三段式退化（$0\le p<0.5$ 查询胜 $\to$ $0.5<p<0.6$ 仅 `1+2` 胜 $\to$ $p>0.6$ 单向 `0+3` 条件解码胜） | **解析效应量天花板过低**：核查其定理 4–6 精确公式发现，全区间最大风险差仅 `1/126 = 0.794 pp`，而核心中间相区 $p\in(0.5,0.6)$ 内 `1+2` 优于 $\min(D_0^*, D_{2+1}^*)$ 的理论极值仅为 **$\frac{1}{756} \approx 0.1323\text{ pp}$**（在文档级独立样本上需 $N>10^5$ 份独立文档方具统计功效） | **阶段 2 低功效解析拦截**（定性定理精彩，但 `0.13 pp` 理论天花板在真实数据上不具备可测判别功效） |
| `R8_B-Q3` | 联合优化选择性弃权/列表输出代价 $\lambda\in(0,1/2]$ 下，单向码本把不确定性集中于低频任务弃权，在 $\lambda<2/5$ 时严格击败全部主动查询 | **解析效应天花板过低且与历史弃权族邻近**：其定理 7–10 在 $\lambda=0.5$ 处的最大理论净差仅为 `0.6944% - 0.5556% = 0.1389 pp`（$1/720$），且选择性弃权/列表覆盖刚在第三轮 `EXP-R3-03` 与第六轮 `#2` 审查过 | **阶段 2 低功效解析拦截**（将接收端名额集中于效应量达 `±12.50 pp` 且直击第七轮核心悬念的 `R8_B-Q1`） |
| `R8_D-D3` | 三维网格瓶颈连通性双智能体广播：边缘收包分布同为 `(1/3,1/3,1/3)`，联合收包模式 `(2,2)/(1,0)/(0,1)` vs `(1,1)/(2,0)/(0,2)` 改变双智能体共同拒绝/执行协调决策 | **机制可分离性命中**：其第 4.1 节解析模型显式设几何连通估计误差为 `0`，全部增益来自经典分布式共同知识协调博弈（Rubinstein 1989 电子邮件博弈变体）中的“包计数门控”，与三维网格拓扑压缩相互解耦 | **阶段 2 解耦归档**（`R8_D` 产出的 `D1` 多导联心电波形与 `D2` 守恒计数表在信源代数结构与信道耦合上远更紧密） |
| **`R8_D-D1`** | **多导联临床心电图（`PhysioNet PTB-XL`）参考导联擦除下的分布式函数量化分区翻转**：Einthoven 代数关系 $III = II - I$ 使微伏级独立量化误差造成极性反转 $\operatorname{sgn}(II-I)$；参考导联 $I$ 到达时最优为非连续交错模分箱（`0%` 错误），丢失时交错分箱崩至 `50%` 而连续阈值量化为 `25%`；多窗口共享 1-bit 反馈对决收回反馈比特的静态联合分布式矢量量化 | 全工作区 R1–R7 从未触碰**临床多导联生理电波形模态**（按患者 `patient_id` 严格隔离），且正面挑战经典 **Heegard–Berger (1985)** 缺失侧信息编码与 **Doshi et al. (IEEE TIT 2010)** 图着色函数压缩在有限块含税反馈下的存亡！ | **入选 → 乱序匿名候选 `#1`**（全新临床生理波形模态 + 第二层分布式条件量化） |
| **`R8_C-P1`** | **6-Bit 粗细分层语义二维占用不相容定理（$D+H\ge 64-C^*(M,L)$）对决自由静态比特重分配**：针对第四轮 `(3,3)` 互补表消灭四态自适应的核心质疑，在 `64` 态粗细分层信源上严格证明**包括 `(0,6)` 极端重分配在内的全体非线性静态联合码表**均受困于 $90.05\%$ 上界，而**零模式头部（`0 bit` 索引）**的 `(1,5)` 预测切换在 `10%` 状态预测误差下仍净胜 **`+3.72 pp`**（存活至 $\eta_c=97/256=37.89\%$），且在 $w=0$ 与 $w=1$ 两端精确归零 | 直接正面回答第一、二周期核心理论悬念（“当每包 $\ge 3\text{ bits}$ 且允许自由静态比特重分配时，信道自适应何时不会像 `EXP-R4-02` 和 `EXP-R6-01` 那样归零？”），给出闭合组合几何充要机制！ | **入选 → 乱序匿名候选 `#2`**（第一/二层核心理论突破：抗比特重分配的零头部粗细语义切换） |
| **`R8_A-Q2`** | **多数子群帕累托不退化与 $\mathrm{CVaR}_{0.90}$ 尾部约束下的信道自适应存亡审计**：直接挑战第七轮 `EXP-R7-01` 暴露的“`85.3%` 多数群受损补贴稀有群”软肋；给出两组精确相反的 2-bit 连续物理量分层量化反例（反例 A：严格多数群不退化 $\lambda^*=53/187$ 将 `+12.81%` 总体与尾部收益 **100% 清零**；反例 B：多数群与少数群均值**同时改善**，$\mathrm{CVaR}_{0.90}$ 却恶化 `-0.2009`！） | R1–R7 从未求解过**受多数子群非劣约束 + CVaR 约束的信道自适应帕累托前沿**（对决静态随机时间共享凸包基线），并引入全新地球物理/气象实测模态（`NOAA HURDAT2` 热带气旋完整风暴隔离） | **入选 → 乱序匿名候选 `#3`**（第一/二层交叉：四维风险再分配前沿与帕累托真实性） |
| **`R8_B-Q1`** | **完全对称随机时隙截断（$q_c=2/5$）与等联合熵相关性拓扑反转定理（$F_{\mathrm{block}}$ vs $F_{\mathrm{dense}}$）**：直接审判第七轮 `EXP-R7-02` 的“单向渐进截断税不对称”质疑！证明当 `0+3` 与 `2+1`/`1+2` 承受**完全相同的随机截断 $P(C=1)=q$** 时，即便在理想完全模块化源上 $q>2/5$（含 $q=0.50$！）也令主动查询严格落败；而在 $q=0$、联合熵 $H(X)=4$ 与全部边际完全相同时，局部模块拓扑与两两独立全局奇偶拓扑令查询净收益从 **`+12.50 pp` 反转为 `-12.50 pp`**！ | 正面终结第五轮 `EXP-R5-01` 与第七轮 `EXP-R7-02` 之间的表面对立，给出等截止期、等总比特、等联合熵下的精确充要分界与整数规划全局最优认证程序（`2,795` 种八任务四划分 vs 全局八中位数 VQ） | **入选 → 乱序匿名候选 `#4`**（接收端交互终极审计：对称截止期相变与拓扑判据） |
| **`R8_A-Q1`** | **固定 `5%` 假阳性/假阴性率下的软后验 Blackwell 信息精化对决静态代价敏感量化吸收率**：直接挑战第七轮 `EXP-R7-01` 的“`5%` 观测误差悬崖（收益跌 `93.4%`）”；证明保持 `FPR=FNR=5%` 不变时，恢复 $(p^*, 1/2)$ 区间软后验可救回 `21.54%` 无噪自适应收益（$\Delta_{\mathrm{CSI}}(t)=0.0028t$），但**静态软后验/代价敏感硬阈值已吃掉总改善的 `60%+`** 且多数群仍退化 `-2.86 pp` | 直接在真实连续感知前端（如 `PTB-XL` 12 导联心电诊断校准后验）上定量拆解“观测悬崖恢复率 $\rho_{\mathrm{recover}}$”与“静态软后验吸收率 $\rho_{\mathrm{absorb}}$”，无论正负都能一锤定音回答软后验能否拯救信道自适应！ | **入选 → 乱序匿名候选 `#5`**（发送端软后验感知边界与静态软量化吸收审计） |
| **`R8_D-D2`** | **守恒型整数计数表（`UCI Bike Sharing #275`）零空间方向反转悖论与校验碰撞切换对决 $\mathbb F_q$ 线性校验**：行列和 `100%` 精确的表格仍因零空间扰动 $\Delta=\begin{bmatrix}2&-2\\-2&2\end{bmatrix}$ 导致全部时段增减与份额多数关系 `100%` 颠倒；等边缘擦除率 `1/2` 下双擦除模式要求合并距离 4 的互补表（`R_A=0`），整表擦除模式要求合并距离 2 的相近表（`R_B=8.33%` vs `16.67%`），多表共享 1-bit 模式位对决 $\mathbb F_q$ 范德蒙线性校验与静态约束矢量码本 | 全新**带严格代数守恒约束的结构化运营/科学统计表模态**（按完整日期与连续周/月时间块隔离），专门设计为挑战传统有限域校验与整数规划重建的高判别力压力测试！ | **入选 → 乱序匿名候选 `#6`**（全新守恒结构化表格模态 + 代数校验 vs 有损碰撞相变） |

---

## 二、近两年（2025–2026）全文 PDF 精读（本轮新读 6 篇 + 跨轮复核 5 篇）与经典先例核查矩阵

| 匿名编号 | 最接近的原文全文 PDF 与经典先例（含原始 URL 与核实级别） | 重合点 | 实质差异与阶段 3 盲审必测的最强可比基线 |
| :--- | :--- | :--- | :--- |
| **`#1`** 多导联心电图参考导联擦除下的交错模分箱 vs 连续量化（`PTB-XL`） | 1. **Şener, Kramer, Shamai, Böhnke & Xu, *Polar Coded Quantization for Distributed Source Coding*** (2026-04, **全文 PDF 精读 6 页**: https://arxiv.org/abs/2604.18335 )<br>2. **Şener, Kramer, Shamai & Xu, *Scalar Lattices and Probabilistic Shaping for Dithered Wyner-Ziv Quantization*** (IEEE ISIT 2025, **全文 PDF 精读 6 页**: https://arxiv.org/abs/2506.13162 )<br>3. **Heegard & Berger** (IEEE TIT 1985) / **Timo et al.** (IEEE TIT 2011: https://doi.org/10.1109/tit.2011.2158472 ) / **Liu & Ling** (IEEE TCOMM 2018: https://doi.org/10.1109/tcomm.2018.2832618 )<br>4. **Doshi, Shah, Médard & Effros, *Functional Compression Through Graph Coloring*** (IEEE TIT 2010: https://doi.org/10.1109/tit.2010.2050835 ) | `2506.13162` 第 III-F 节图 3 实测证明无侧信息（$\sigma_y^2=0$）时非模连续量化 `PCQ`（`MSE 0.614`）优于模分箱 `PCQmod`（`0.713`），而有强侧信息时模分箱实现 Wyner–Ziv 增益；`Heegard–Berger` 研究侧信息可能缺失时的静态编码；`Doshi 2010` 用特征图着色求解分布式函数压缩 | 既有工作均针对高斯均方失真或无反馈渐近块长；`#1` 在真实 12 导联心电波形上针对 **Einthoven 差分极性函数 $\operatorname{sgn}(\phi(II)-\phi(I))$**，对决“每块 $K$ 个测量共享 `1-bit` 参考到达反馈（`K+1` bits）”与“将反馈比特全部交还给静态编码器的 **`(K+1)`-bit Heegard–Berger 联合最优非连续/矢量静态量化器**”！盲审必查死穴：**真实 ECG 导联 I 与导联 II 相关性及边缘分布偏斜是否令单一静态 Heegard–Berger 码本（或交还 1 bit 后的 `K+1` bit 静态码本）吃掉几乎全部极性收益？** |
| **`#2`** 6-Bit 粗细分层语义二维占用不相容（$D+H\ge 64-C^*$）对决自由静态重分配 | 1. **Halimi Razlighi, Tillmann, Beck, Matthiesen & Dekorsy, *Semantic-Aware Task Clustering for Constructive and Cooperative Multi-Tasking*** (2026-11 v2, **全文 PDF 精读 7 页**: https://arxiv.org/abs/2607.21426 )<br>2. **Zhan et al., *Proactive Importance-Ordered Restructuring for Enhanced UEP*** (2026-04, **全文 PDF 已读**: https://arxiv.org/abs/2604.00595 )<br>3. **Ergen, *Finite-Bit Predictive Capacity for Sequential Models*** (2026-12, **全文 PDF 精读 16 页**: https://arxiv.org/abs/2612.19128 ) | `2607.21426` 研究公共单元（`CU`）与专用单元（`SU`）的粗细共享表示；多描述编码（`MDC`）研究单路粗恢复与双路细恢复权衡 | 既有分层/多描述语义通信默认固定均匀比特分配 `(3,3)`；`#2` 给出覆盖**全部静态比特重分配 `(0,6)/(1,5)/(2,4)/(3,3)` 与全部非线性多对一映射**的紧组合上界 $V_{\mathrm{fix}} = 1729/1920 = 90.0521\%$（证明最优静态方案实为极端重分配 `(0,6)`！），并构造**零模式头部** `(1,5)` 自适应方案在 $\eta=10\%$ 预测误差下达 `93.7708%`（`+3.72 pp`）！盲审必查死穴：**① 在真实非均匀经验分布与含噪特征后验（而非无噪 64 等概状态）上，允许针对真实先验全局优化的 `(0,6)` / `(1,5)` / `(2,4)` / `(3,3)` 静态联合码表是否突破均匀紧界并大幅压缩 `+3.72 pp`？② 零头部译码在单路仅收到第 2 路时误判率与最差粗类尾部风险如何？** |
| **`#3`** 多数子群帕累托非劣与 $\mathrm{CVaR}_{0.90}$ 双约束下的信道自适应前沿 | 1. **Sagtani & Garg, *The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures*** (2026-12, **全文 PDF 精读 14 页**: https://arxiv.org/abs/2612.24159 )<br>2. **Ginjala et al., *Temporal Taxation Compounds under Post-Training Compression*** (EMNLP Workshop 2026, cited in `2612.24159`)<br>3. **McDowell et al., *Significance-Driven Semantic Communication*** (2026-08, **全文 PDF 已读**: https://arxiv.org/abs/2608.28441 ) | `2612.24159` 第 3.5 节提出预注册配对“压缩差值子群掩蔽审计”，揭示总体均值平稳或改善时压缩损失可在特定子群重分布 | `2612.24159` 仅审计无信道静态权重量化；`#3` 从理论上证明信道自适应量化中 **`(总体均值, 多数群均值, 少数群均值, CVaR_90)` 四者的数学独立性**（反例 A 严格多数群非劣消灭 `100%` 的 `+12.81%` 收益；反例 B 两群均值同降但 `CVaR_90` 恶化），正面审判第七轮 `EXP-R7-01`！最强基线：**在相同 `(多数群非劣 + CVaR_90 非劣)` 约束可行域内重新优化的静态量化器及静态策略时间共享凸组合** |
| **`#4`** 对称随机时隙截断（$q_c=2/5$）与等联合熵相关性拓扑反转（$F_{\mathrm{block}}$ vs $F_{\mathrm{dense}}$） | 1. **Zheng, Deng, Lin & Fang, *More Interactions Make Communications More Efficient (VDIB-JSCC)*** (2026-10, **全文 PDF 已读 16 页**: https://arxiv.org/abs/2610.16328 )<br>2. **Wang, Guan, Deng & Xiong, *Beyond Task Relevance: Interaction-Aware Semantic Communication*** (2026-10, **全文 PDF 精读 5 页**: https://arxiv.org/abs/2610.29299 )<br>3. **Halimi Razlighi et al., *Semantic-Aware Task Clustering*** (2026-11, **全文 PDF 精读**: https://arxiv.org/abs/2607.21426 )<br>4. **Permuter & Weissman, *Source Coding With a Side Information “Vending Machine”*** (IEEE TIT 2011: https://doi.org/10.1109/tit.2011.2145510 ) | `2610.16328` 主张多轮交互提升任务通信效率；`2610.29299` 揭示交互相关性税；`2607.21426` 强调任务聚类模块化结构 | `2610.16328` 未扣除反向地址占用正向早到时隙的对称截断风险；`#4` 严格证明：**① 即使在完全模块化源上，只要双方承受对称随机截断 $P(C=1)=q > 2/5$（含第七轮 $q=0.50$！），全局最优单向渐进码（首比特发 $\operatorname{Maj}(X_1,X_2,X_3)$）严格击败 `2+1` 与 `1+2`；② 在 $q=0$ 且联合熵、边际熵全同下，模块化簇与两两独立高阶奇偶簇发生 `+12.50 pp` 到 `-12.50 pp` 的精确对称反转**！最强基线：**整数线性规划精确认证的全局最优八中心渐进单向码 vs 全 `2,795` 种四划分 `2+1` 与全 `128` 种二划分 `1+2`** |
| **`#5`** 固定 `5%` 假阳性/假阴性率下的软后验精化 vs 静态代价敏感量化吸收 | 1. **Khosravirad, Alkhateeb & van de Voorde, *Generative Decompression*** (2026-02, **全文 PDF 已读**: https://arxiv.org/abs/2602.03505 )<br>2. **McDowell et al., *Significance-Driven SemCom*** (2026-08, **全文 PDF 已读**: https://arxiv.org/abs/2608.28441 )<br>3. **Wolf & Ziv, *Transmission of noisy information to a noisy receiver with minimum distortion*** (IEEE TIT 1970, cited in `2612.19128`) | 经典 **Dobrushin–Tsybakov (1962) / Wolf–Ziv (1970)** 间接率失真定理指出先算后验条件期望失真 $d_{\mathrm{eff}}(p_z, a) = \sum_y p_z(y)L(y,a)$ 再量化是远程信源编码的充分统计量 | `#5` 将 Wolf–Ziv 后验充分统计量直接用于审计第七轮 `5%` 观测误差悬崖：在解析模型中，静态软后验已吸收 `60%` 改善且简单 `2/9` 代价敏感硬阈值即达 `100%` 软后验性能！盲审必查死穴：**既然 `#5` 自己的有限枚举已显示 $\Delta_{\mathrm{CSI}} = 0.0028$（仅 `0.28 pp`！）且代价敏感静态阈值吸收大半收益，该项在真实数据上是否注定效应量 `< 0.5 pp` 而应与 `#3` 合并或直接在阶段 3 淘汰？** |
| **`#6`** 守恒型整数计数表零空间方向反转与校验碰撞切换（`UCI Bike Sharing #275`） | 1. **Doshi, Shah, Médard & Effros, *Functional Compression Through Graph Coloring*** (IEEE TIT 2010: https://doi.org/10.1109/tit.2010.2050835 )<br>2. 本项目第六轮阶段 3 盲审解析淘汰项 **`R6-#3`**（无地址随机 $\mathbb F_{251}$ 线性校验在 8-bit 下达 `99.602%` 满秩恢复） | 第六轮 `R6-#3` 已证明在纯局部擦除模式下，有限域范德蒙线性校验 $S_1 = \sum_i a_i x_i \bmod q$ 可精确消除双擦除零空间歧义 | `#6` 试图引入“局部双擦除模式 A vs 整表全灭模式 B”的碰撞距离冲突（距离 4 互补对 vs 距离 2 邻近对）；**盲审必查死穴**：真实运营计数表（`UCI Bike Sharing #275`）相邻小时具有极强自相关性与昼夜周期先验，**① 已知各小时总量 $T_h=C_h+R_h$ 与全天非注册总数 $C_{\mathrm{day}}$ 时，仅靠训练集经验比例先验 $\hat p_h \cdot T_h$ + 整数守恒投影（零校验比特！）在全灭模式 B 下就已经能极准恢复趋势方向，导致状态切换的真实净收益远低于均匀六态玩具模型的 `1/18 - 1/24 = 1.39 pp` 并在扣除 1-bit 模式税后归零甚至为负！** |

---

## 三、第八轮主动检索与直连核验的全新外部公开非图像数据源（遵循总指令第四节，全部已核验可达）

先回答总指令第四节核心问题：**“如果本地一张图都没有，我会选什么样本和标注来对第二周期幸存机制与全新跨模态假说做终极压力测试？”**
本轮主动检索并核验了以下 **3 个在 R1–R7 从未使用过、具有清晰物理/生理/时间独立源单位的权威公开非图像数据源**：

1. **`PhysioNet PTB-XL v1.0.3`（12 导联临床心电波形权威公开库，开放获取）**：
   - **官方来源与直连入口**：https://physionet.org/content/ptb-xl/1.0.3/ （直连压缩包入口 https://physionet.org/content/ptb-xl/get-zip/1.0.3/ ，已核验 HTTP 301/302 正常跳转至官方开放镜像，CC-BY-4.0 许可，Wagner et al., *Scientific Data* 2020）。
   - **规模、真值与天然物理独立源单位**：**`18,869` 名真实患者**的 **`21,799` 条 10 秒 12 导联临床心电波形**（含 `100 Hz` 与 `500 Hz` 原始毫伏波形、精确 `patient_id`、官方患者零交集十折 `strat_fold 1..10`，以及多标签 `SCP-ECG` 诊断语句与人工复核置信度权重）。**天然独立统计单位 = 唯一患者 `patient_id`**（同一患者的全部记录强制归入同一划分，官方 `fold 1–8` 训练、`fold 9` 验证、`fold 10` 独立确认留出集天然保证跨划分患者交集严格为 `0`！）。
   - **可验证与不可验证边界**：既可精确测量多导联线性代数物理关系（Einthoven 定律 $III = II - I$ 下的差分波形斜率极性事实 $\operatorname{sgn}(\Delta II - \Delta I)$，检验 `#1` 缺失参考导联下的 Heegard–Berger 量化 vs 含税反馈切换），又可用同一批患者的连续波形多标签诊断校准软后验（常见传导/ST-T 异常 vs 稀有肥厚/心梗类别）同时检验 `#2`（粗细层次诊断类别占用冲突）、`#3`（多数群帕累托非劣与 CVaR 约束）及 `#5`（软后验对观测悬崖的吸收率）！如实披露：`SCP-ECG` 报告标签含自动分析与人工复核不同等级，做诊断标签实验时须区分 `100%` 人工验证子集与全量标签，且预设代价权重不解释为临床医疗处方建议。
2. **`UCI Bike Sharing Dataset (#275)`（带严格加法守恒约束的真实运营整数计数表）**：
   - **官方来源与直连入口**：https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset ；直连数据包 https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip （已核验 **`HTTP 200 OK`**，`273 KB`，CC-BY-4.0 许可，Fanaee-T & Gama 2014）。
   - **规模、真值与独立组织单位**：2011–2012 年共 `731` 天、`17,379` 条小时级真实租车计数，严格满足双层非负整数加法守恒 $T_h = C_h + R_h$ 与 $\sum_{h\in d} (C_h, R_h) = (C_d, R_d)$。**独立分组单位 = 完整日期 `dteday` 及连续周时间块**（防止相邻小时自相关跨集泄漏）。直接用于检验 `#6`（守恒零空间趋势方向反转 vs $\mathbb F_q$ 范德蒙校验与先验比例投影）及 `#4`（同一天多时段/多指标结构化查询的对称截止期与相关性拓扑）。
3. **`NOAA / NHC HURDAT2 Atlantic Hurricane Database` 或 `UCI / OpenML 多属性科学测量源`（辅助高动态尾部风险源）**：
   - **官方说明**：美国国家飓风中心最佳路径库 https://www.nhc.noaa.gov/data/ （若容器代理对部分 `.gov` 子路径限流，按第 4.6 节由已直连验证 `HTTP 200 OK` 的 `PhysioNet PTB-XL 1.0.3` 患者级连续心电幅值/心率变异性极值或 `UCI` 物理传感器数据集承担 `#3` 的高偏态尾部风险与子群帕累托前沿验证，并在 `DATASETS.csv` 如实记录网络可达性）。

---

## 四、本阶段检索并核实的完整文献与公开数据源 URL 清单

1. Sagtani & Garg, *The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models* (2026-12, **全文 PDF 精读 14 页**): https://arxiv.org/abs/2612.24159
2. Wang, Guan, Deng & Xiong, *Beyond Task Relevance: Interaction-Aware Semantic Communication for Wireless Agent Collaboration* (2026-10, **全文 PDF 精读 5 页**): https://arxiv.org/abs/2610.29299
3. Halimi Razlighi, Tillmann, Beck, Matthiesen & Dekorsy, *Semantic-Aware Task Clustering for Constructive and Cooperative Multi-Tasking* (2026-11 v2, **全文 PDF 精读 7 页**): https://arxiv.org/abs/2607.21426
4. Şener, Kramer, Shamai, Böhnke & Xu, *Polar Coded Quantization for Distributed Source Coding* (2026-04, **全文 PDF 精读 6 页**): https://arxiv.org/abs/2604.18335
5. Şener, Kramer, Shamai & Xu, *Scalar Lattices and Probabilistic Shaping for Dithered Wyner-Ziv Quantization* (IEEE ISIT 2025, **全文 PDF 精读 6 页**): https://arxiv.org/abs/2506.13162
6. Ergen, *Finite-Bit Predictive Capacity for Sequential Models* (2026-12, **全文 PDF 精读 16 页**): https://arxiv.org/abs/2612.19128
7. 跨轮已精读全文并复核的近两年论文：
   - Zheng, Deng, Lin & Fang, *VDIB-JSCC* (2026-10): https://arxiv.org/abs/2610.16328
   - McDowell, Panebianco, Chakraborty & Sun, *Significance-Driven SemCom* (2026-08): https://arxiv.org/abs/2608.28441
   - Zhan et al., *Importance-Ordered UEP* (2026-04): https://arxiv.org/abs/2604.00595
   - Khosravirad, Alkhateeb & van de Voorde, *Generative Decompression* (2026-02): https://arxiv.org/abs/2602.03505
   - Wei, Mary & Dupraz, *Indirect Wyner-Ziv* (2025-07): https://arxiv.org/abs/2507.17432
8. OpenAlex 核实的经典信息论先例：
   - Timo, Oechtering & Wigger, *Rate Distortion With Side-Information at Many Decoders* (IEEE TIT 2011, Heegard–Berger generalization): https://doi.org/10.1109/tit.2011.2158472
   - Liu & Ling, *Polar Codes and Polar Lattices for the Heegard–Berger Problem* (IEEE TCOMM 2018): https://doi.org/10.1109/tcomm.2018.2832618
   - Permuter & Weissman, *Source Coding With a Side Information “Vending Machine”* (IEEE TIT 2011): https://doi.org/10.1109/tit.2011.2145510
   - Doshi, Shah, Médard & Effros, *Functional Compression Through Graph Coloring* (IEEE TIT 2010): https://doi.org/10.1109/tit.2010.2050835
   - 其他本阶段检索比对文献：https://arxiv.org/abs/2605.25085 、https://arxiv.org/abs/2604.09521 、https://arxiv.org/abs/2510.20241 、https://arxiv.org/abs/2612.10434 、https://arxiv.org/abs/2608.14603 、https://arxiv.org/abs/2612.38721 、https://arxiv.org/abs/2106.10800
9. 全新外部公开数据源官方链接：
   - `PhysioNet PTB-XL v1.0.3` (CC-BY-4.0): https://physionet.org/content/ptb-xl/1.0.3/
   - `UCI Bike Sharing Dataset #275` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
   - `NOAA NHC HURDAT2`: https://www.nhc.noaa.gov/data/
