# 第三轮阶段 2：跨三轮与全历史联合去重、近两年文献全文核查矩阵与天然单源新数据匹配

- **执行时间**：2026-12-28 00:46 (+08:00)
- **输入提案（4 个全新物理隔离盲室独立交卷，均已核验 `shell_exec_count = 0`）**：
  - `rounds/round3/proposals/R3_A_sender_counterexamples.md`（`A1–A3`）
  - `rounds/round3/proposals/R3_B_receiver_counterexamples.md`（`B-A, B-B, B-C`）
  - `rounds/round3/proposals/R3_C_channel_paradoxes.md`（`C1–C3`）
  - `rounds/round3/proposals/R3_D_multimodal_cliff_anomalies.md`（`D1–D3`）
- **去重与审计铁律基准**：全工作区历史审计（`R1_E_history_and_data_audit.md`）+ 第一轮负结果（`R1_ONE_PAGE_SUMMARY_zh.md`）+ 第二轮法医审查结论（`R2_S5_independent_audit_dev.md`）。

---

## 一、12 项原始提案跨三轮严格去重与初筛淘汰表（淘汰/归并 6 项，精选 6 项异质反例）

| 原始编号 | 核心反直觉现象 | 对照历史项目、R1/R2 负结果与理性接收端纪律 | 阶段 2 处置与理由 |
| :--- | :--- | :--- | :---: |
| `R3_D-D2` | 财务文档算术 `subtract` vs `greater` 对相关擦除 $(0.5, 0.5, r)$ 偏好相反 | 底层收益公式 $U(r)=\frac{V_{10}+V_{01}}{2}+r(V_{11}+V_{00}-V_{10}-V_{01})$ 与第一轮 `EXP-R1-02`（两跳/冗余 QA 相关擦除交互项 $I_{ij}$）及第二轮已淘汰的 `R2_B-3` **100% 数学同构**，仅换数据域与运算符名称 | **阶段 2 归入复现淘汰**（严格执行总指令第三节“禁止仅换名字重复跑”） |
| `R3_C-C2` | 精细 CSI 反馈在双智能体自私争用共享链路中的布雷斯悖论 | 单体任务准确率仅为链路吞吐率 $S$ 的仿射缩放 $\frac{15}{16}S+\frac{1}{16}$，无 AI/语义表征结构，本质属于经典 MAC 拥塞博弈信息披露（Kamenica-Gentzkow / Acemoglu 路由悖论） | **阶段 2 淘汰**（超出信源/语义表征边界，退化为网络接入博弈） |
| `R3_B-C` | 两两独立三路证据全部一致时，因三阶错误耦合使理性接收机反向判决 | 数学上在对称两两独立信道出现 `111 -> 0` 反转要求单模态错误率 $p > \frac{3-\sqrt{5}}{2}\approx 38.2\%$（近随机弱分类器）且需人为注入三阶奇偶耦合错误；其自身致命基线“8 状态联合查表”在 8 个计数内即平凡解决 | **阶段 2 淘汰**（现实发生域过窄且被 8 状态查表平凡消解） |
| `R3_B-B` | 到达比特从 1 增至 3 时平均 Brier 下降，但最差 1%/10% Brier `CVaR` 上升 | 提案自身第 4 节已指出：该接收端优化的是**期望 Brier 损失**，若允许接收端直接针对 `CVaR` 优化或简单截断 `clip(q, 0.2, 0.8)`，新增比特绝不会恶化最优尾部风险，属“训练目标与评价目标不一致”伪反常 | **阶段 2 淘汰**（被置信度截断/目标对齐消解） |
| `R3_D-D3` | 两轮交互式多传感器识别中先传零目标互信息 $I(Y;D)=0$ 的身体部位可靠性比特 | 核心信息论机制（$I(Y;D)=0$ 但 $I(Y;D\mid\text{后续/辅助信息})>0$）与 `R3_A-A3` 同源，但 `D3` 额外依赖低延迟双工往返轮询且首选数据集 `REALDISP` 仅 17 名受试者；保留单向前向编码、结构更纯粹的 `R3_A-A3` | **阶段 2 归并入条件互补信息族** |
| `R3_A-A2` | 高代价字段扣除缓存先验后仍更重要，但在缓存命中与链路失效正相关 $r>0.5$ 时应走弱保护位 | 256 布尔穷举清晰，但其自身基线 4“按条件边际风险下降 $(1-r)V_H$ vs $V_L$ 排序”一行乘积即可求得闭式最优分配，且真实无线链路难以自然产生高相关语义缓存命中率 | **阶段 2 暂缓归档**（让位于对 AI 表征结构冲击更深的 6 项） |
| **`R3_C-C1`** | 均值保持扩散下的**信道波动红利**：注意力受限多粒度识别中衰落波动率越大任务准确率越高 | 挑战“信道越平稳越好”直觉；可在**同一个天然多属性样本**（如 `UCI Optdigits #80` / `UCI Multiple Features #72` 单张字符同时含粗属性与 10 类细身份）上直接分离任务价值凸性与感知切换收益 | **入选 → 匿名候选 `#1`** |
| **`R3_A-A1`** | **互信息冠军输掉选择性拒判风险**：同时最大化 $I(X;Z)$ 与 $I(Y;Z)$ 的 1-bit 语义表示在带弃权决策下更差，并随信道翻转率 $\epsilon$ 发生严格排序反转 | 与第二轮被淘汰的 `#2`（无信道翻转下的异质私有阈值枚举）不同：本题固定公开拒判代价 $c$，研究**信道翻转率 $\epsilon$ 驱动最优语义边界从低互信息划分跳变至高互信息划分**，直击 `arXiv:2611.15513` 单调语义 SNR 假定 | **入选 → 匿名候选 `#2`** |
| **`R3_D-D1`** | **带接收端私有弱视图的渐进语义不可逐次精化性**：首包越准，收齐两包后最终理解反而越差 | 与第一轮 `EXP-R1-03`（固定渐进码流下接收端何时停止算力）完全正交：本题在**发送端**证明单包最优划分破坏第二包可精化性，可在 `UCI Multiple Features #72`（接收端持弱形态视图 `mor`，发送端持像素/轮廓视图）单源无拼接检验 | **入选 → 匿名候选 `#3`** |
| **`R3_B-A`** | **更精细且完全校准的真实上下文先验非单调压制罕见事实**（漏报率 `8% -> 41.12% -> 14.62%`）并随信道翻转率排序反转 | 与历史 `prior_override_20261225`（人为拼接失配图像对做变化检测）不同：本题先验 100% 真实校准无失配，可在 `CORD-v2` 真实罕见税费/折扣字段或 `UCI German Credit #144` 官方 `5:1` 非对称代价细粒度模板上正面迎战代价阈值 $\lambda$ 基线 | **入选 → 匿名候选 `#4`** |
| **`R3_A-A3`** | **本地任务充分统计量 $T(X)=P(Y\mid X)$ 的通信失效**：$I(Y;D)=0$ 的本地无用特征在接收端辅助上下文随机到达 $q>q^*$ 时严格击败无损本地贝叶斯后验 | 全工作区从未触及对**任务导向信息瓶颈（Task-Oriented IB，最大化 $I(Y;M)$）**的直接证伪！可在 `UCI Optdigits #80`（30 vs 13 书写人零交集真实位图旋转歧义）及 `UCI HAPT-341`（传感器佩戴朝向歧义）上做单源严格检验 | **入选 → 匿名候选 `#5`** |
| **`R3_C-C3`** | **信道严格变好但最优语义粒度反而变粗**（Blackwell 严格占优信道 $W\to G$ 使全局最优编码类别数从 $K^*=4$ 坍缩至 $K^*=2$） | 与第二轮 `EXP-R2-02`（固定边际到达率 $0.5$ 扫描相关性 $q$、三源拼接 65,536 表过拟合）本质不同：① $G$ 相对 $W$ 平均送达包数翻倍（$2/3\to 4/3$，物理严格退化占优）却迫使发送端**主动丢弃次要语义属性**；② 在**单个天然对象的双属性**上仅 256 个布尔编码器，彻底根除拼接与过拟合 | **入选 → 匿名候选 `#6`** |

---

## 二、精选 6 项候选的近两年（2024–2026）与经典文献核查矩阵

> 合规声明：本矩阵使用 `literature-search-arxiv` 与 `literature-search-openalex` 执行检索，对最接近的 4 篇论文（`arXiv:2611.15513`、`arXiv:2611.06205`、`arXiv:2211.14049`、`arXiv:2605.09897`）下载全文 PDF 逐页核对公式与实验假设。

| 匿名编号 | 最接近的 2–3 篇原文（含原始链接与核实级别） | 重合点 | 实质差异（待盲审拷问） | 最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **`#1`** 均值保持信道波动红利 | 1. **World Models as Non-Fading Diversity** (2026-12, 预印本摘要核实: https://arxiv.org/abs/2612.20446 )<br>2. **MamVSC: CSI-Guided Semantic Mamba** (2026-07, 预印本摘要核实: https://arxiv.org/abs/2607.07293 )<br>3. **McDonnell & Abbott, Stochastic Resonance** (Nature Reviews Physics / IEEE 经典综述) | 均讨论时变衰落/噪声波动下的自适应语义传输或非线性阈值获益 | 既有无线语义通信均将信道衰落视为需对抗的退化（寻求 non-fading diversity）；`#1` 在理性最优编解码下证明有限类别识别的 $2^C/M$ 凸性与感知目标切换使**均值保持扩散（更大衰落方差）严格提升准确率** | ① 最优固定感知目标 + 贝叶斯最优分类码本；② 1-bit 容量阈值切换；③ 同时编码双属性的联合矢量量化（检验没有单次注意力限制时波动红利是否消失） |
| **`#2`** 互信息最优 vs 选择性弃权风险排序反转 | 1. **Singh, Action-Value Control for Task-Oriented SemCom** (2026-11, **预印本全文 PDF 核实**: https://arxiv.org/abs/2611.15513 )<br>2. **Chow, Optimum Recognition Error and Reject Tradeoff** (IEEE TIT 1970, 经典先例: https://doi.org/10.1109/TIT.1970.1054406 )<br>3. **Poor & Thomas / Tsitsiklis** (分散式贝叶斯量化极值阈值定理) | `2611.15513` 定理 1 用交付任务互信息 $I_{\mathrm{rx}}$（Semantic SNR）夹逼任务错误率并带拒判诊断；Chow 定理建立无压缩后验双阈值拒判规则 | `2611.15513` 式 (2) 假定最优错误边界随任务互信息 $I_{\mathrm{rx}}$ 严格单调下降；`#2` 证明在 Chow 选择性拒判风险下，**同时最大化 $I(X;Z)$ 和 $I(Y;Z)$ 的编码器风险严格更差，且随信道翻转率 $\epsilon$ 在 $\epsilon^*$ 发生最优划分反转** | ① 校准连续后验上的 **1-bit 单阈值经验风险最小化（ERM 切点搜索）**；② 最大任务互信息量化 $\max I(Y;Z)$；③ 128 种离散风险桶划分穷举 |
| **`#3`** 带接收端弱视图的渐进语义不可精化性 | 1. **Pei et al., Cross-Modal Semantic Successive Refinement** (2026-11, **预印本全文 PDF 核实**: https://arxiv.org/abs/2611.06205 )<br>2. **Tian & Diggavi, Multistage Successive Refinement for Wyner-Ziv** (IEEE TIT 2007, **已发表全文 PDF 核实**: https://arxiv.org/abs/cs/0605001 , https://doi.org/10.1109/TIT.2007.901190 )<br>3. **Equitz & Cover, Successive Refinement of Information** (IEEE TIT 1991) | 均研究接收端含跨模态/退化边信息时的多阶段渐进压缩与残差精化 | `2611.06205` 式 (19)-(25) 固定首层贪心码本与后续 RVQ 残差叠加，默认首层最优即可渐进精化；`Tian & Diggavi 2007` 研究渐近码率区域；`#3` 聚焦**有限 1+1 bit 真实多视图分类中单包最优语义划分对第二包消歧的结构性锁死** | ① 在平均到达率 $\bar p$ 上联合优化的**单一最佳固定两层渐进码本**；② 针对 1-bit 与 2-bit 分别独立训练的非渐进码本；③ 基于接收端弱视图混淆图谱的启发式二分划分 |
| **`#4`** 校准细粒度上下文先验的罕见事实排斥 | 1. **Wang, Xie & Zhang, Tube-Structured Incremental Semantic HARQ** (2026-05, **预印本全文 PDF 核实**: https://arxiv.org/abs/2605.09897 )<br>2. **Optimally Bridging Semantics and Data via Schrödinger Bridge** (2026-04, 预印本摘要核实: https://arxiv.org/abs/2604.17802 )<br>3. **Blau & Michaeli, Rethinking Lossy Compression: Rate-Distortion-Perception** (ICML 2019) | 均涉及强接收端先验在有损信道观测下的语义恢复偏差 | 既有工作将先验幻觉归咎于生成随机采样或分布失配；`#4` 证明**即便使用 100% 真实校准层次先验与确定性 MAP 解码**，细化上下文仍会令罕见真实事实漏报率呈倒 U 型跳升并随信道噪声反转排序 | ① **代价敏感贝叶斯门限（固定漏报权重 $\lambda$，如 `German Credit` 官方 `5:1` 门限）**；② 先验对数几率温度幂次降权 $\alpha$；③ 先验—观测冲突弃权重传 |
| **`#5`** 本地任务充分统计量 $T(X)$ 在随机辅助上下文下的失效 | 1. **Shao, Zhang & Zhang, Task-Oriented Communication for Edge Video Analytics** (IEEE / 2024 v3, **全文 PDF 核实**: https://arxiv.org/abs/2211.14049 )<br>2. **Shao, Mao & Zhang, Task-Oriented Communication for Multidevice Cooperative Edge Inference** (IEEE TWC 2023, 已发表经典先例)<br>3. **Chechik & Tishby, Extracting Relevant Structures with Side Information** (NIPS 2002) | 均基于信息瓶颈（IB）在边缘端压缩特征并结合服务端侧信息推断 | `2211.14049` 式 (1) 先在本地最大化 $I(Y; \hat Z)$ 剔除本地任务无关特征；`Chechik 2002` 假设边信息 $S$ 100% 恒定在场；`#5` 证明当辅助上下文 $S$ 以概率 $q$ 随机擦除时，**$I(Y;D)=0$ 的本地零预测力特征在 $q>q^*$ 时严格击败精确无损本地后验 $P(Y\mid X)$** | ① 直接针对边缘风险 $\mathbb E_{S\sim\text{Bern}(q)}[\ell]$ 端到端联合训练的**最佳固定单套 1-bit/2-bit 编码器**（检验固定混合编码能否同时兼顾 $q=0$ 与 $q=1$！）；② 无损连续本地后验 $P(Y\mid X)$ 上界；③ 1-bit 本地后验 + 1-bit 方向特征固定拆分 |
| **`#6`** 信道严格变好但最优语义粒度反而变粗（$K^*:4\to 2$） | 1. **Albanese, Blömer, Edmonds, Luby & Sudan, Priority Encoding Transmission** (IEEE TIT 1996, 已发表经典先例: https://doi.org/10.1109/18.556670 )<br>2. **El Gamal & Cover, Achievable Rates for Multiple Descriptions** (IEEE TIT 1982)<br>3. **Tang, Sun, Zhou & Niu** (2026-12, **第二轮全文 PDF 核实**: https://arxiv.org/abs/2612.34111 ) | 均在多包擦除信道下对高/低优先级信息分配跨包冗余或互补描述 | PET 与传统渐进/多描述编码均遵循“信道交付包数增加 $\Rightarrow$ 解锁更多低优先级语义层（粒度单调不减）”；`#6` 构造 **Blackwell 严格占优信道对**（仅把双丢包转为单包到达、平均收包翻倍），证明**全局最优联合语义类别数严格减半（$4\to 2$）** | ① 全部 256 个布尔编码器中的**全局最优固定编码器**；② **连续后验四选一预期风险量化器**（对比离散 256 表与连续后验）；③ 强制粒度随信道质量单调不减的最优约束编码器 |

---

## 三、天然单源零交集新数据集选型对照（彻底根除第二轮人工多源拼接缺陷）

| 公开数据集（官方链接与许可） | 天然独立源单位（`1 行 CSV = 1 个天然源`） | 零交集切分与去重处理 | 支撑的候选问题与局限 |
| :--- | :--- | :--- | :--- |
| **`UCI Multiple Features #72`**<br>https://archive.ics.uci.edu/dataset/72/multiple+features (CC-BY-4.0) | **单个手写数字实体**（自带 6 个同源异质视图：`fou` 76维旋转不变傅里叶形状、`fac` 216维轮廓、`kar` 64维KL、`pix` 240维像素、`zer` 47维泽尼克矩、`mor` 6维形态特征） | 全 649 维哈希去重后按类别分层锁定 `uci_mfeat72_dev.json` vs `uci_mfeat72_confirm_holdout.json`（ID 与 SHA-256 交集 = `0`） | 完美支撑 `#3`（接收端持弱视图 `mor`/`zer`，发送端持强视图 `pix`/`fac` 发 1+1 bit 渐进划分）、`#1` 与 `#6`（同一字符天然兼具粗属性与细类别，**零多源拼接**） |
| **`UCI Optdigits #80`**<br>https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits (CC-BY-4.0) | **按人类书写者严格隔离的单张 `8×8` 灰度手写数字位图** | 严格沿用 NIST 官方书写人隔离：`optdigits.tra`（**30 名书写人** $\to$ `dev`）vs `optdigits.tes`（**13 名完全不重叠书写人** $\to$ `confirm_holdout`），并剔除任何跨集精确位图碰撞 | 完美支撑 `#5`（真实 2D 位图物理旋转/镜像参考方向 $S$ 随机可用下的本地后验 vs 零互信息极性特征相变）及 `#1/#6` 的跨书写人确认 |
| **`UCI Statlog German Credit #144`**<br>https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (CC-BY-4.0) | **单名真实信贷申请人档案**（含账户/用途等天然分层上下文与**官方 `5:1` 非对称违约误判代价矩阵**） | 哈希去重后分层锁定 `dev` vs `confirm_holdout`（交集 = `0`） | 支撑 `#2`（非对称/拒判风险 vs 互信息最大化）与 `#4`（真实分层上下文先验对罕见违约事实的非单调排斥 vs 官方 `5:1` 代价门限基线） |
| **`UCI Spambase #94`（去重版）**<br>https://archive.ics.uci.edu/dataset/94/spambase (CC-BY-4.0) | **去重后的单封唯一特征邮件记录** | 先执行 57 维特征精确 SHA-256 去重剔除重复邮件模板，再分层锁定 `dev` vs `confirm_holdout`（交集 = `0`） | 支撑 `#2`（Chow 选择性拒判风险 vs 互信息最优 1-bit/2-bit 量化随 BSC 翻转率 $\epsilon$ 的排序反转） |
