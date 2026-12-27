# 第一轮阶段 2：全历史查重、近两年文献与经典先例核查及外部公开数据源选型矩阵

- **更新时间**：2026-12-27 22:08 (+08:00)
- **输入盲态提案总数**：16 项（`A1–A4`、`B1–B4`、`C-A–C-D`、`D1–D4`；经日志校验 4 个盲态隔离室 `shell_exec_count = 0`，完全独立无串通）
- **检索工具声明**：本阶段使用了 `literature-search-arxiv` 与 `literature-search-openalex` 技能及网络检索核对截至 2026 年 12 月的文献与数据集许可（合规告知存档于 `.licenses/`；所有引用的论文原始链接与阅读深度均逐条标注）。

---

## 一、全量 16 项提案与历史记录去重比对表（拦截换皮复现）

| 原始编号 | 研究对象与核心干预 | 去重处置结论 | 具体比对依据（历史实验或跨室同构） |
| :--- | :--- | :---: | :--- |
| `B2` | 自回归/VAR 早期错误 Token 跨尺度雪崩传播 | **淘汰（归入历史复现）** | 与 `l1_l2_story_ideas_verify_20261226` 中的 `pilot1_butterfly_token_var.py` 及 `pilot1b_crossscale_butterfly_addendum.py` 研究对象、骨干模型与级联机制高度重合。 |
| `A4` | 状态“先变后回 $0\to 1\to 0$”使 1-bit ACK 逆转刷新价值 | **淘汰（经典理论 + 历史已做）** | 离散马尔可夫状态失配刷新已被经典 **Age of Incorrect Information (AoII)**（Maatouk et al., *IEEE/ACM ToN* 2020, https://arxiv.org/abs/2012.13214 ；SMDP 扩展 https://arxiv.org/abs/2512.04077 ）完整建模；且“先变后回”经验验证已在 `analysis/receiver_memory` 连续跑过 5 轮。 |
| `C-C` | 相同互信息下 $Z\land W$ 与 $Z\lor W$ 1-bit 聚合反馈价值分化 | **合并/归档** | 与 `analysis/112-两张图能共用一位反馈吗.md` 高度相邻，其核心“互信息≠决策边界跨越价值”机制并入更通用的候选 `CAND-P4`。 |
| `C-A`, `A3`, `D4` | 相关擦除 $\rho$ 与二阶效用交互 $\Delta_{AB}$ 的匹配 | **三室独立收敛 → 收窄合并为 `CAND-P3`** | 三个盲态室独立推导出同一偏导数 $\frac{\partial \mathbb{E}[U]}{\partial \rho}=p(1-p)\Delta_{AB}$！但历史 `CommonFade`（`var-comm-l1l2-semcom-lab`）已证明**连续相关特征**因线性 LMMSE 可插值而在 240/240 条件输给交织分集。故剔除连续视觉残差同衰落，**严格收窄至无统计协方差桥梁的离散多跳知识与票据实体-价格绑定**。 |
| `A1`, `B1` | 感知真实性分布约束 / 上下文先验对非对称罕见事实的压制与编码优先级逆转 | **合并为 `CAND-P1`** | 剔除 `pilot3` 已做的“多模态宽泛文本摘要投毒”，聚焦单链路内 **Blau–Michaeli 感知分布匹配约束 $|q-p|\le\varepsilon$ 剥夺非对称贝叶斯对冲并逆转发送端事实编码优先级**。 |
| `D1` | 有限通信校验比特 $b$ 下接收端测试时候选搜索深度 $K$ 的伪阳性非单调相变 | **入选 `CAND-P2`（跨界新对象：文档数字）** | 本地历史完全空白；直击生成式/OCR 接收机在票据与表格金额字段上的测试时算力陷阱。 |
| `D3`, `B4` | 含噪反馈 $\epsilon$ 或异质补传成功率下，决策风险 VoI 与香农信息增益的提问/补传对象翻转 | **合并为 `CAND-P4`** | 区别于 `pilot6`（接收端已知自身残差 vs 发送端显著性），专门检验接收端在未知答案前，“问最大熵/最大互信息”与“问最小期望决策风险”随反馈信道质量改变而发生的**提问对象切换**。 |
| `C-D` | 等丢包率、等窗口丢包数、等全知先知分布下，接收端有限生成修复算力的因果最优停止翻转 | **入选 `CAND-P5`** | 本地历史完全空白；将信道时间相关性转化为接收端昂贵生成推理预算的“立即修 vs 忍住等更关键帧”在线停止决策。 |
| `D2` | 等平均锚点间隔 $\mathbb{E}[D]$ 下，视频接收机“当前输出”与“长期记忆写入”解耦及符号翻转 | **入选 `CAND-P6`（跨界新机制：记忆巩固）** | 区别于 `mimo_semvideo_driftfree`（两帧降噪 `NO-GO`）与 `receiver_memory`（动作变化报警），聚焦目标跟踪/分割模板记忆写入的跨帧短期收益-长期身份污染权衡与锚点间隔方差耦合。 |
| `B3`, `C-B` | 等容量、等源互信息相关差错下的多观测重复计权与后验事实翻转 | **备选池存档（留作第三轮反直觉储备）** | 数学构造精巧，但与经典分布式检测“数据乱伦（Data Incest）/ 协方差交集（Covariance Intersection）”重合度较高，首轮暂让位于更具信源侧表征深度的前 6 项。 |
| `A2` | 等边缘查询频率下的联合查询共现对表示选择的翻转 | **备选池存档** | 与 `CAND-P3` 共享二阶组合效用骨架，首轮由 `CAND-P3` 代表组合机制接受反方审查。 |

---

## 二、入选 6 项候选的近两年文献（2024–2026）与经典先例逐篇核查矩阵

> 阅读深度分级说明：**【全文已核】** 表示已下载 PDF 原文并核对核心公式与实验设定；**【摘要与元数据已核】** 表示通过 arXiv/OpenAlex 官方接口核实摘要与方法边界。

### 1. `CAND-P1`：感知真实性约束剥夺非对称对冲并逆转事实编码优先级（第一层）
- **最近邻文献 1（已发表，全文已核）**：Fang, Mota et al., *The Rate-Distortion-Perception-Classification Tradeoff: Joint Source Coding and Modulation via Inverse-Domain GANs*, IEEE Trans. Signal Processing, 2024（原文：https://arxiv.org/pdf/2312.14792v2 ）。
  - *重合点*：联合考虑码率 $R$、失真 $D$、感知散度 $d(p_X,p_{\hat X})\le P$ 与分类误差 $C$。
  - *公式级实质差异*：原文式 (3)(5) 仅针对**单一类别变量与对称 0–1 分类损失**证明 $R(D,P,C)$ 凸性；完全未发现当存在多个非对称代价事实（$c_-\neq c_+$）时，$D_f = \frac{c_-+c_+}{2}(a+b)+\frac{c_+-c_-}{2}(q-p)$ 中感知约束 $|q-p|\le\varepsilon$ 会锁死接收端保守默认猜测自由度，从而在 $\varepsilon<\varepsilon^*$ 时**逆转发送端应当编码哪个事实的先后顺序**。
- **最近邻文献 2（2026 预印本，全文已核）**：Jeon, Hwang & Lim, *Semantic Transferability of Generative Rate–Distortion–Perception Systems*, Oct 2026（原文：https://arxiv.org/pdf/2610.34697v1 ）。
  - *重合点*：在匹配输出边缘分布 $\|p(\tilde x^n)-q_0(x^n)\|_{\mathrm{TV}}\to 0$ 下分析生成式 RDP 解码器的语义保持能力。
  - *公式级实质差异*：原文定理 3/6 刻画的是**固定预训练 RDP 渲染器 $W_0$ 迁移至新语义条件 $S$ 时的码率惩罚与常返类 $C$**，不涉及非对称事实损失下的贝叶斯对冲坍缩与编码位分配翻转。
- **经典先例（已发表）**：Blau & Michaeli, *Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff*, ICML 2019（https://arxiv.org/abs/1901.07821 ）。确立完美感知下 MSE 翻倍（$2\times$），但未给出多事实非对称决策风险的优先级相变。
- **最强可比方法**：① 按无约束非对称贝叶斯风险排序的固定事实编码；② 按单事实熵或最大单向代价 $\max(c_-,c_+)$ 排序的编码；③ 解码后再做后验阈值偏移（破坏边缘分布真实性）。

### 2. `CAND-P2`：有限通信校验预算下的生成搜索伪阳性相变（第一层×第二层，文档数字）
- **最近邻文献 1（2026 预印本，全文已核）**：Zhang et al., *Best-of-Evidence: Best-of-N Selection under Partial Verification*, July 2026（原文：https://arxiv.org/pdf/2607.20950v1 ）。
  - *重合点*：针对 VLM/文档/图表候选池，利用有限预算的部分证据检查来重排候选答案。
  - *公式级实质差异*：原文式 (1)(7) **固定候选池规模 $K$** 并假设局部检查器可靠，研究如何在候选-因子图上买检查动作；`CAND-P2` 研究的是**验证信道本身只有 $b$ 比特预算（或受擦除截断）时，扩大测试时生成候选规模 $K$ 诱发伪阳性碰撞 $1-(1-2^{-b})^K$ 压倒召回增益的非单调拐点 $K^*(b)$**。
- **最近邻文献 2（2024–2025 预印本，摘要已核）**：Stroebl et al., *The Limits of Inference Scaling Through Resampling*（https://arxiv.org/abs/2411.17501 ）及 *Examining False Positives under Inference Scaling for Mathematical Reasoning*（https://arxiv.org/abs/2502.06217 ）。
  - *重合点*：指出不完美验证器下无限增大 Best-of-N 采样数 $N$ 会选出伪阳性。
  - *实质差异*：上述工作将验证器视为固定黑盒分类器，没有发送端参与；而在语义通信中，发送端持有真值并可**按接收端易混淆邻域动态分配校验比特 $b$**，接收端根据实际收到的有效校验位数自适应裁剪搜索深度 $K$ 与拒答门限。
- **经典先例（已发表）**：Niu & Chen, *CRC-Aided Decoding of Polar Codes*, IEEE Comm. Lett., 2012（DOI: `10.1109/LCOMM.2012.072512.120801`）。列表译码 + CRC 筛选的通信鼻祖，但传统信道译码在均匀码本上运行，不涉及语义生成模型候选概率重尾失准与事实拒识权衡。
- **最强可比方法**：① 直接把 $b$ 比特用于裸传压缩数字文本/ASCII（最致命基线！若直接传结构化数字更省比特，生成候选+校验就无存在必要）；② 固定 $K=1$ 贪心解码 + $b$-bit 奇偶拒识；③ 简单固定比例门限 $K \le \alpha 2^b$。

### 3. `CAND-P3`：离散互补知识与实体绑定的“同生共死”相关擦除分组律（第一层×第二层）
- **最近邻文献 1（经典先例，已发表）**：Goyal, *Multiple Description Coding: Compression Meets the Network*, IEEE Signal Processing Magazine, 2001（DOI: https://doi.org/10.1109/79.952806 ）。
  - *重合点*：研究多数据包擦除信道下的信息拆包与相关性影响。
  - *实质差异*：MDC 建立在**次模/替代型失真（$\Delta_{AB}<0$，收到任一描述即获大部分收益）**之上，结论是尽可能走独立路径分散丢包；`CAND-P3` 证明对**超模/互补型多跳推理与实体-属性绑定（$\Delta_{AB}>0$）**，结论严格反转——同块正相关擦除（命运绑定）优于独立交织。
- **最近邻文献 2（已发表）**：Sundararajan, Dhamdhere & Agarwal, *The Shapley-Taylor Interaction Index*, ICML 2020（https://proceedings.mlr.press/v119/sundararajan20a.html ）。
  - *重合点*：用二阶差分 $\Delta_{ij} = f(S\cup\{i,j\})-f(S\cup\{i\})-f(S\cup\{j\})+f(S)$ 度量特征协同与冗余。
  - *实质差异*：原领域仅做离线可解释归因；本课题将其连接至擦除相关性梯度 $\frac{\partial \mathbb{E}[U]}{\partial \rho}=p(1-p)\Delta_{ij}$，并要求**发送端在未知下游问答真值或接收端黑盒推理状态时预测 $\mathrm{sign}(\Delta_{ij})$**。
- **本地历史强反例对照**：`var-comm-l1l2-semcom-lab` 之 `CommonFade`（连续特征同衰落 `0/240` 败于交织 + 源协方差 LMMSE）。`CAND-P3` 明确划出科学边界：只有不可线性插值的离散互补事实才满足同生共死占优。
- **最强可比方法**：① 经典随机/轮询交织（独立擦除）；② 按单条证据检索相关性/重要性高低的 Top-K 优先打包；③ 简单文本嵌入余弦相似度聚类打包（不建模互补 vs 冗余符号相反性！注意高余弦相似的证据恰恰可能是**冗余替代 $\Delta_{ij}<0$**，聚类同包反而最差！这是极漂亮的区分预测！）。

### 4. `CAND-P4`：反馈/补传信道噪声诱导的最优语义提问与补传对象翻转（第二层）
- **最近邻文献 1（2026 预印本，全文已核）**：Wang, Qin, Lin & Feng, *An Information-Theoretic Metric for Semantic Value of Spatiotemporal Information*, June 2026（原文：https://arxiv.org/pdf/2606.26844v1 ）。
  - *重合点*：量化带噪无线观测下的语义信息价值（SVoI）。
  - *公式级实质差异*：原文定义 1 式 (3) 将 SVoI 严格定义为**香农互信息 $I(X_{s,t}; Y_{m\times n})$**；而在决策型语义通信中，减少最多香农熵的补传包/澄清问题未必改变最优动作边界，且随反馈翻转率 $\epsilon$ 增大，跨属性间接消歧增益比直接属性衰减更快，导致**最优提问对象随 $\epsilon$ 发生切换**，纯互信息准则完全失效。
- **最近邻文献 2（2026 预印本，摘要已核）**：*Reference-Dependent Utility Optimization for Goal-Oriented Communication Systems*（https://arxiv.org/abs/2611.12480 ）与 *Implicit-Reasoning-Enabled Elastic Semantic Communications for AI-Agent Networks*（https://arxiv.org/abs/2611.20399 ）。
  - *实质差异*：聚焦单向弹性码率或参考依赖效用，未揭示含噪反馈/异质擦除下多属性联合后验诱发的提问对象反转相变。
- **经典先例（已发表）**：Howard, *Information Value Theory*, IEEE Trans. Systems Science and Cybernetics, 1966（DOI: `10.1109/TSSC.1966.300074`）。奠定决策论 VoI 与香农熵的分离，但真实深度模型输出的多属性后验往往校准不良且相关性微弱，需实证检验真实模型后验是否真的出现稳定切换。
- **最强可比方法**：① 询问/请求边缘熵最高属性的策略；② 信道可靠性加权的香农互信息最大化 $j^* = \arg\max_j s_j I(F; B_j \mid Y)$；③ 独立属性近似下的噪声修正决策价值（忽略属性间联合后验协方差）。

### 5. `CAND-P5`：等丢包数下接收端生成修复算力的因果最优停止翻转（第二层）
- **最近邻文献 1（2026 预印本，摘要已核）**：*Flow Matching-Based Semantic Communication With Time-Aware Structural Residual Injection*（https://arxiv.org/abs/2610.23922 ）及 *OSD-JSCC-P*（https://arxiv.org/abs/2612.20618 ）。
  - *重合点*：在有损无线传输中使用多步流匹配或单步/渐进扩散做接收端恢复。
  - *实质差异*：现有工作假设每帧均可无限或按单帧当前质量分配生成步数；未考虑**实时窗口总生成算力硬受限（如每 $W$ 帧至多 1 次重型生成精修）**时，信道丢包的时间马尔可夫相关性如何改变“当前丢包是否立即动用精修预算”的最优停止阈值。
- **经典先例（已发表）**：Ferguson, *Who Solved the Secretary Problem?*, Statistical Science, 1989（最优停止经典理论）。与独立同分布秘书问题不同，此处**当前丢包事件本身是未来突发信道状态的贝叶斯观测**，即使两信道每窗口总丢包数与离线全知上界完全相等，在线因果决策仍发生严格反转。
- **最强可比方法**：① 遇到丢包立即调用重型修复的贪心策略（First-Loss Greedy）；② 开发集调优的单一固定内容重要性阈值（不看信道相关性条件）；③ 把相同总推理步数均摊到所有受损帧的浅层生成策略（Equal-Split Low-Step Generation，极强工程基线！）。

### 6. `CAND-P6`：等平均锚点间隔下视频接收机的“当前显示”与“长期记忆写入”解耦翻转（第一层×第二层）
- **最近邻文献 1（经典先例，已发表）**：Cheng & Schwing, *XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model*, ECCV 2022（https://arxiv.org/abs/2207.07115 ）。
  - *重合点*：区分短期工作记忆与长期巩固记忆，抑制长视频特征膨胀与漂移。
  - *实质差异*：XMem 按固定帧间隔与视觉相似度巩固记忆，完全不知道无线信道何时送达下一次无损/高码率可靠锚点。
- **最近邻文献 2（2026 预印本，摘要已核）**：*SAM2Dual: Training-Free, Dual Memory for Long-Term Video Object Segmentation*（https://arxiv.org/abs/2608.18640 ）。
  - *重合点*：免训练双记忆选择策略抗遮挡漂移。
  - *实质差异*：仅基于当前帧分割置信度做门控（对应我们的竞争解释 $H_0$！），无法解释**在完全相同的当前帧与相同的平均锚点间隔 $\mathbb{E}[D]$ 下，锚点等待时间的高方差重尾分布为何反转最优记忆写入决策**。
- **最强可比方法**：① 仅按当前帧视觉置信度/特征相似度门控写入的免训练记忆策略（类似 SAM2Dual 思想）；② 指数移动平均（EMA）软更新 $m_{t+1}=(1-\alpha)m_t+\alpha\phi(z_t)$（在开发集搜最优固定 $\alpha$）；③ 收到锚点前完全冻结首帧/上一锚点模板（`a_t=0` 零写入基线）。

---

## 三、本轮主动引入的外部公开数据源（满足第四节强制要求）

针对“如果本地一张图都没有，我会选什么样本和标注来验证主张？”，本轮审查发现本地缓存几乎全为自然图像（ImageNet/COCO/OpenImages/Kodak）与已多次复用的短视频（DAVIS 90 / Breakfast），缺乏**精确结构化数字/文字真值**与**显式多跳逻辑互补真值**。本轮主动检索并核验引入两个官方许可清晰的外部公开数据集：

1. **`CORD-v2`（Consolidated Receipt Dataset v2）**
   - **官方链接**：https://huggingface.co/datasets/naver-clova-ix/cord-v2 （GitHub 说明：https://github.com/clovaai/cord ）
   - **许可协议**：**CC-BY-4.0**（允许学术研究与衍生实验，无商业闭源限制）
   - **规模与关键标注**：1,000 张真实商店/餐厅扫描票据（官方划分 `train 800 / validation 100 / test 100`），每张含高分辨率原图、逐词多边形框与字符转录、以及结构化语义字段 `gt_parse`（菜品名 `menu.nm`、数量 `menu.cnt`、单价/小计 `menu.price`、总额 `total.total_price`）。
   - **选择理由与重合风险**：直接提供数字金额与商品-价格绑定真值，完美支撑 `CAND-P2`（文档数字候选校验相变）与 `CAND-P3`（跨模态/文档实体-价格绑定），与本地 ImageNet/COCO/OpenImages **100% 零重合**，按**独立原始票据文档**为单位分组切分。
2. **`2WikiMultiHopQA`**
   - **官方链接**：https://huggingface.co/datasets/xanhho/2WikiMultihopQA （官方仓库：https://github.com/Alab-NII/2wikimultihop ）
   - **许可协议**：**Apache License 2.0**
   - **规模与关键标注**：结构化多跳问答数据集，每题不仅含标准答案，还显式标注精确的两跳/四跳实体推理链（`evidences` 三元组）与支撑事实句子（`supporting_facts`）及干扰段落（`context`）。
   - **选择理由与重合风险**：相比 HotpotQA（CC-BY-SA-4.0 且存在大量单跳词汇捷径），`2WikiMultiHopQA`（Apache-2.0）由知识图谱两跳桥接/比较构造，天然可同时提取**严格互补证据对（跳1+跳2）**与**冗余替代证据对（同跳同义重述）**，直接检验 `CAND-P3` 中语义相似度聚类基线与任务交互分组的相反预测！评测时强制测无上下文 `U(empty)` 排除预训练模型参数记忆泄漏。
