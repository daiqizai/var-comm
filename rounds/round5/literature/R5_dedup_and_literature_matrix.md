# 第五轮（第二周期首轮）阶段 2：跨五轮全历史去重、2025–2026 原文全文 PDF 核查与新客观事实数据集选型矩阵

- **执行时间**：`2026-12-28 04:22 (+08:00)`
- **文献检索合规声明**：本阶段检索与全文核查通过 `literature-search-arxiv` 与 `literature-search-openalex` 技能完成，所有引用的预印本与期刊论文原始链接完整列于第二节与第四节。
- **输入盲态提案（4 间全新物理隔离盲室独立产出，共 12 项）**：
  - `rounds/round5/proposals/R5_A_generative_sender_proposals.md`（`A-1, A-2, A-3`）
  - `rounds/round5/proposals/R5_B_generative_receiver_proposals.md`（`B-Q1, B-Q2, B-Q3`）
  - `rounds/round5/proposals/R5_C_equal_budget_adapt_proposals.md`（`C-I, C-II, C-III`）
  - `rounds/round5/proposals/R5_D_multimodal_fact_proposals.md`（`D-D1, D-D2, D-D3`）

---

## 一、跨五轮（累计 64 项提案）与全工作区历史项目（`R1_E_history_and_data_audit.md`）严格去重表

| 原始提案编号 | 核心机制与预测 | 对照全工作区历史项目与 R1–R4 实测结论 | 阶段 2 处置与理由 |
| :--- | :--- | :--- | :---: |
| `R5_B-Q1` | 多尺度视觉自回归（`VAR`）单个粗尺度错误词元引发跨物体事实雪崩与祖先路径阻断 | 对照 `R1_E_history_and_data_audit.md` 模块一第 2 项：历史项目 `l1_l2_story_ideas_verify_20261226`（`pilot1/1b`）**已完成 `VAR-d16` 跨尺度错误扩散（蝴蝶效应）与非可加祖先门控验证** | **阶段 2 查重拦截淘汰**（严格禁止对历史已做正结果换皮重跑） |
| `R5_A-1` | 多尺度词元二阶事实交互项 $I_{ij}$ 与相关擦除 $q_{ij}$ 下的同块/异块分包决策 | 核心公式 $\mathbb E[U]-U(S)=q\Delta_i+q\Delta_j+q_{ij}I_{ij}$ 与第一轮已淘汰的 `EXP-R1-02`、第三轮已查重淘汰的 `R3_D-D2` 及历史 `CommonFade`（`0/240`）完全同构 | **阶段 2 归入同构复现淘汰** |
| `R5_D-D3` | 说话人自我修正诱导等待收益局部凸段，使同均值等待时间抖动产生正价值 | 均值保持等待时间扩散与第一轮 `EXP-R1-01`（等均值锚点等待分布 $D_{\mathrm{reg}}$ vs $D_{\mathrm{bim}}$）机制重合，且首选数据集 `FluencyBank`/`Switchboard` 受 TalkBank 注册与 LDC 商业许可限制 | **阶段 2 淘汰**（机制重合 + 外部语料访问受限） |
| `R5_C-I` | 固定各包送达率 `(0.48,0.42,0.28,0.22)` 下共同送达关系使基础层冗余从 `(B,B,D,D)` 变为 `(B,B,B,D)` | 数学推导严密，但属于第一周期（第 3–4 轮 `EXP-R3-01`、`EXP-R4-03 Exp B` 等投递率相关性）分包优先级—细节多描述家族的 4 包层次扩展 | **作为第一周期理论推论归档**（严格执行反同质化规则，把第二周期名额留给全新机制与新决策变量） |
| `R5_A-3` & `R5_D-D1` | 票据算术自洽自信错误的短摘要反馈纠偏（`A-3`）与票据算术闭合字段顺序翻转（`D-D1`） | `A-3` 中“短反馈摘要 vs 等比特正向校验摘要”与 `R5_B-Q3` 形成极佳的“何时反馈求证能战胜等比特正向校验”统一判别对；`D-D1` 的算术联合 MAP 可作为多字段票据接收端的标准理性基线 | **归并入匿名候选 `#6` 与多字段票据基线** |
| **`R5_D-D2`** | **多实例视频排列群 $S_n$ 身份置换下“未来锚点越可靠（$q>1-w$），当前越应补传历史交换”**，且仅把在途 1-bit 证据从最终身份 $Z$ 换为局部交换 $Y$（熵与送达率不变）翻转即刻消失 | 与历史 `mimo_semvideo_driftfree`（像素特征降噪）及 `EXP-R1-01`（单帧记忆 EMA 写回）完全正交：直接利用多目标互斥排列群异或结构 $Z=X\oplus Y$，16 种布尔函数穷举下界严密 | **入选 → 乱序匿名候选 `#1`** |
| **`R5_C-II`** | **接收端私有侧信息下的候选混淆结构决定等总比特主动查询净价值**：后验熵（`2 bit`）、候选数（`4`）与初始准确率（`25%`）完全相同时，`1 bit 查询 + 2 bit 回复 = 3 bit` 实现 `0%` 错误，严格突破任意 `3 bit` 单向编码的 `6.25%` 理论下界（$G=\frac{\rho}{16}-\frac{3}{4}\epsilon$） | 直接回应第四轮 `EXP-R4-03` 暴露的“反向比特被正向升级吃掉”难题！首次在严格扣除等总比特正向容量后，给出交互式语义查询严格击败**任意非线性单向分箱**的组合信息论下界 | **入选 → 乱序匿名候选 `#2`** |
| **`R5_A-2`** | **离散码本中的事实错误悬崖、风险感知在线码字反转 $p^*$ 与“错传劣于主动省略 $\min_k R_p(k) > R_{\mathrm{omit}}$”** | 与既有离线索引分配（如 `2611.21260` BSA/ITQ 固定编码映射）本质不同：固定码本与索引映射后，**发送端随信道翻转率 $p$ 在线改变所选码字甚至主动省略交给先验补全** | **入选 → 乱序匿名候选 `#3`** |
| **`R5_B-Q2`** | **逐事实完美边际校准下的整条消息高置信度错误接受**：擦除拓扑与生成/结构先验诱导“共享错误模式”与“竞争独立错误模式”，使相同边际置信度 $(0.95, 0.95)$ 需作出相反的整串接受/拒判决策 | 全工作区从未研究**多事实消息的联合校准失效与列置换因果干预**；直接面向真实多数字门牌（`SVHN`）与多字段票据（`CORD-v2`）的整串事实交付可靠性 | **入选 → 乱序匿名候选 `#4`** |
| **`R5_C-III`** | **同均值时延（`1.5 块`）、同早到率（`0.5`）、100% 送达下，相邻更新时延相关性驱动接收机生成计算在“可复用共享前缀 `U`”与“投机多假设展开 `S`”之间切换（$h^*=\frac{b}{a+b}$）** | 与 `EXP-R1-03`（单一确定性路径上的凹词元早停）和 `EXP-R2-01`（发送端 1D 传感器量化配比）完全不同：研究**接收端分支生成计算的可修改性与不可逆承诺** | **入选 → 乱序匿名候选 `#5`** |
| **`R5_B-Q3` (+`A-3`)** | **唯一一次求证预算下“求证零任务价值冲突旁证词元严格优于求证目标事实词元”的反转**（共享异常下损失 `0.55` vs `0.69`，独立异常下反转为 `0.87` vs `0.69`），正面迎战等比特正向摘要基线 | 全新“先验—观测冲突用作共享信道状态探针”机制：保持每位置边际翻转率不变，仅切换异常相关性即发生求证对象反转 | **入选 → 乱序匿名候选 `#6`** |

---

## 二、近两年（2025–2026）原文全文 PDF 精读与经典先例核查矩阵

| 匿名编号 | 最接近的 2–3 篇原文（含原始 URL 与核实级别） | 重合点 | 实质差异与盲审必测的最强可比基线 |
| :--- | :--- | :--- | :--- |
| **`#1`** 多实例视频排列群延迟锚点补传翻转 | 1. **Huang, Guestrin & Guibas, *Fourier Theoretic Probabilistic Inference over Permutations*** (JMLR / ICML 2009, OpenAlex `W1617088490` 核实: https://publications.ri.cmu.edu/efficient-inference-for-distributions )<br>2. **Sun et al., *DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion*** (CVPR 2022: https://dancetrack.github.io/ )<br>3. *Reparameterizing the Birkhoff Polytope for Variational Permutation Inference* (OpenAlex `W2766794470`: https://arxiv.org/abs/1710.09508 ) | 均利用排列群 $S_n$ 互斥结构维护跨遮挡/交叉的联合身份分布 | 既有工作在固定观测流上做接收端滤波平滑，未研究**在途延迟锚点存在时发送端“补传过去交叉 vs 保护当前身份”的逆向切换及语义关系替换消融**；最强基线：**最大单目标熵 $\times$ 未被在途包覆盖概率启发式 + 全 16 种联合布尔编码固定最优策略** |
| **`#2`** 候选混淆结构与等总比特 `1+2=3 bit` 主动消歧 | 1. **Lim & Titov, *ELPAC: Learning Efficient Linguistic Protocols for Agent Communication*** (2026-12, **全文 PDF 精读 32 页**: https://arxiv.org/abs/2612.39676 )<br>2. **Orlitsky & Roche, *Coding for Computing*** (IEEE TIT 2001 / 2007 ISIT `W2112426745`: https://doi.org/10.1109/18.910583 ; https://doi.org/10.1109/isit.2007.4557136 )<br>3. **Gong et al., `ComRSI`** (2026-10, **第四轮全文 PDF 已精读**: https://arxiv.org/abs/2610.29641 ) | `2612.39676` 优化双智能体带私有信息（HiddenBench）的多轮通信长度与接收推理成本；`Orlitsky & Roche` 建立带接收端侧信息的特征图着色码率界 | `2612.39676` 为无噪声提示词压缩，无信道误码与等比特信息论下界；`Orlitsky & Roche` 研究渐近无损分组函数计算；`#2` 在**后验熵与候选数完全相等**下给出有限 `3 bit` 混淆结构决定交互净收益 $G=\frac{\rho}{16}-\frac{3}{4}\epsilon$ 的精确闭合界；最强基线：**遍历/学习最优 `3 bit`（8 箱）非线性单向分箱 + 理性贝叶斯 MAP 接收端** |
| **`#3`** 离散码本事实错误悬崖、在线码字反转与主动省略 | 1. **Roque et al. (Orange Research), *Leveraging Binary Hashing for Scalable Index Assignment in Semantic Communications*** (2026-11, **全文 PDF 精读 6 页**: https://arxiv.org/abs/2611.21260 )<br>2. **Zeger & Gersho, *Pseudo-Gray Coding (BSA)*** (IEEE TCOMM 1990) & **Farvardin, *Channel-Optimized Quantizer Design*** (IEEE TIT 1990 / 1994 `W2098152617`: https://doi.org/10.1109/18.340455 )<br>3. *Markov-Enforced Discrete Diffusion for Digital Semantic Symbol Error Correction* (2026-03, 摘要核实: https://arxiv.org/abs/2603.22983 ) | `2611.21260` 式 (1)-(8) 与表 I 研究 BSC($p$) 下离散语义嵌入的索引分配（`K-means+BSA` vs `CCA-ITQ`）对下游分类的影响；Farvardin COVQ 根据 $p$ 修改编码划分 | `2611.21260` 使用信道无关固定编码器且无主动省略选项；经典 COVQ 优化全空间均方失真，未涉及**强上下文/生成先验下同一码字因局部语义角色不同导致事实悬崖反转及“错传劣于省略（交给先验补全）”**；最强基线：**`BSA` 伪格雷索引重排 + 接收端已知 BSC($p$) 的全码本贝叶斯软后验解码 $\sum_j W_p(y\mid j)\hat f(j) P(j\mid C)$**（重点拷问：一旦接收端做精确贝叶斯软融合而非硬查表，错传是否还会劣于省略？！） |
| **`#4`** 逐事实完美校准下的整串高置信度错误接受 | 1. **Liu et al., *SPAR: Learning VLM Risk from Structured Peer Agreement*** (ICLR 2027 / 2026-12, **全文 PDF 精读 22 页**: https://arxiv.org/abs/2612.39637 )<br>2. *Beyond Binary Correctness: A Surrogate for Confidence Learning in LLMs/VLMs* (2026-11, 摘要核实: https://arxiv.org/abs/2611.30059 )<br>3. **Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks*** (NeurIPS 2017) | `2612.39637` 式 (1)-(2) 证明相同平均分歧度下“一致反对”与“内部歧义”具有截然不同的选择性拒判风险（AURC 下降 7.05%） | `2612.39637` 依赖同时调用 4 个异构大模型（4–90B）对单一答案投票，无通信信道；`#4` 研究**单一接收机在分散擦除 vs 突发擦除下同一条消息内部多个事实之间的错误相关结构**；最强基线：**逐事实边际乘积 $\prod p_j$、最小置信度 $\min p_j$、并集界下界 $\max(0,1-\sum(1-p_j))$ 以及 Top-1/Top-2 整串候选概率差** |
| **`#5`** 同均值时延相关性下的共享前缀 vs 投机展开切换 | 1. **Lu et al., *Control Delayed, Not Denied: Low-Latency Video World Models with Speculative Camera Conditioning and Late-Arrival Correction*** (2026-12, **全文 PDF 精读 27 页**: https://arxiv.org/abs/2612.38546 )<br>2. *RAPID: Relaxed Acceptance for KL-Bounded Speculative Decoding* (2026-12, 摘要核实: https://arxiv.org/abs/2612.36890 ) | `2612.38546` 图 2–5 在等待控制输入到达期间先用预测姿态做投机去噪，真实输入晚到后再做单隐变量重投影修正 | `2612.38546` 假定控制输入按固定周期 $T$ 规律到达且始终采用单条投机轨迹 + 重投影修正；`#5` 研究**平均时延与早到率完全相同但时延马尔可夫相关性相反时，“可低成本修正的共享前缀”与“提前锁定多分支具体假设”之间的最优切换**；最强基线：**开发集最优固定深度共享前缀 + 最终消息贝叶斯重排** |
| **`#6`** 唯一反馈预算下求证零任务价值冲突旁证词元反转 | 1. **Wang, Xie & Zhang, *Tube-Structured Incremental Semantic HARQ*** (2026-05, **第三轮全文 PDF 已精读**: https://arxiv.org/abs/2605.09897 )<br>2. **Singh, *Action-Value Control for Task-Oriented SemCom*** (2026-11, **第三轮全文 PDF 已精读**: https://arxiv.org/abs/2611.15513 ) | 均研究接收端利用不确定性或语义管偏离度触发重传反馈 | 既有 HARQ 始终重传任务权重最高或最不确定的目标特征；`#6` 提出当共享信道突发异常状态未知时，求证一个**与目标事实统计独立但与强先验冲突的旁证词元**更能全局消解所有目标事实风险；最强基线：**① 不求证但利用旁证观测 $Y_A$ 做精确二态贝叶斯信道状态后验更新；② 将求证+回复的总比特直接用于发送端正向附加奇偶校验/摘要位** |

---

## 三、第五轮主动检索与引入的外部公开客观事实数据集（遵循总指令第四节）

先回答总指令第四节核心问题：**“如果本地一张图都没有，我会选什么样本和标注来验证第二周期的生成/结构化事实与主动消歧主张？”**
- 针对 `#4`（多事实整串选择性接受）、`#3`（离散视觉块量化翻转导致字符/数字事实跨界）与 `#6`（多目标块共享异常旁证求证），理想数据必须是**单张真实自然照片中天然包含多个可客观逐位核对真值的离散事实（如多位数门牌号码的完整数字串及逐数字边界框）**，彻底摆脱用 PSNR/LPIPS 冒充事实正确的陷阱；
- 针对 `#2`（接收端残缺观测诱导的 4 候选混淆结构 vs 排列结构），理想数据应是**具备严格官方粗—细语义层级或天然多属性标注的真实自然图像集**（如 `CIFAR-100` 官方 `20` 个粗超类 $\times$ `5` 个细类别，或 `CORD-v2` 真实扫描票据多字段行项目）。

据此，本轮核验并准备以下外部公开权威数据源（均与历史 `ImageNet` / `COCO` / `Optdigits` / `Pendigits` 100% 零交集）：

1. **`SVHN Full Numbers`（斯坦福街景真实门牌完整多位数图像集，全新外部引入）**：
   - **官方来源与镜像**：http://ufldl.stanford.edu/housenumbers/ ；HuggingFace 官方 Parquet 镜像 https://huggingface.co/datasets/ufldl-stanford/svhn （`full_numbers` 配置，学术非商业研究许可）。
   - **天然独立源单位与关键真值标注**：**单张未裁剪真实街景门牌原始照片**（绝非 `cropped_digits` 单字切片！），每张原图自带完整门牌数字序列（如 `2–5` 位数字客观真值）与每个数字的精确像素边界框 `[left, top, width, height, label]`。严格按原图 SHA-256 去重并零交集切分 `svhn_full_dev.json` 与 `svhn_full_confirm_holdout.json`。
2. **`CIFAR-100`（官方 20 粗超类 × 5 细类层次自然图像集，全新外部引入）**：
   - **官方来源**：https://www.cs.toronto.edu/~kriz/cifar.html （`cifar-100-python.tar.gz`，学术研究基准，与 `ImageNet-1K` 和 `COCO` 原图零重合）。
   - **天然独立源单位与关键真值标注**：**单张真实自然彩色图像**，原生带有 `(coarse_label in 0..19, fine_label in 0..99)` 双层精确真值与连续视觉纹理，可直接构造天然具有候选碰撞结构的跨视角/遮挡消歧测试与离散 VQ 码本一比特翻转实验，严格执行字节级 SHA-256 去重与 `dev` / `confirm_holdout` 零交集封存。
3. **本地已封存外部事实/多实例数据集协同调用说明**：
   - `CORD-v2`（https://huggingface.co/datasets/naver-clova-ix/cord-v2 ，CC-BY-4.0，`confirm_holdout` 100% 未触碰）：支撑真实票据多字段事实与算术一致性校验；
   - `ETHZ DAVIS-2017 480p Multi-Instance Masks`（https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip ，`val` 30 段 `confirm_holdout` 100% 未触碰）：含逐帧人工多实例分割 ID（2–5 个交互运动实例），可直接从真实实例空间交叉/遮挡轨迹检验 `#1` 的排列群身份置换预测（同时对 `DanceTrack` 标注了因原始百 GB 视频体积过大暂用 `DAVIS-2017` 多实例交叉轨迹做首轮低成本真实核验的取舍理由）。

---

## 四、本阶段检索并核实的完整文献与数据源 URL 清单

1. Roque et al. (2026-11, 全文 PDF 精读): https://arxiv.org/abs/2611.21260
2. Liu et al., `SPAR` (ICLR 2027 / 2026-12, 全文 PDF 精读): https://arxiv.org/abs/2612.39637
3. Lu et al., *Control Delayed, Not Denied* (2026-12, 全文 PDF 精读): https://arxiv.org/abs/2612.38546
4. Lim & Titov, `ELPAC` (2026-12, 全文 PDF 精读): https://arxiv.org/abs/2612.39676
5. *Dual-Branch VQ-Aided Satellite Digital SemCom* (2026-09): https://arxiv.org/abs/2609.35906
6. *Importance-Aware Constellation Design for SemCom* (2026-05): https://arxiv.org/abs/2605.14940
7. *Markov-Enforced Discrete Diffusion for Digital Semantic Symbol Error Correction* (2026-03): https://arxiv.org/abs/2603.22983
8. *Beyond Binary Correctness* (2026-11): https://arxiv.org/abs/2611.30059
9. *RAPID: KL-Bounded Speculative Decoding* (2026-12): https://arxiv.org/abs/2612.36890
10. Farvardin & Vaishampayan / Trellis & COVQ (IEEE TIT 1990/1994, OpenAlex `W2098152617`): https://doi.org/10.1109/18.340455
11. Zeger & Gersho, *Pseudo-Gray Coding* (IEEE TCOMM 1990): https://doi.org/10.1109/26.64657
12. Orlitsky & Roche, *Coding for Computing* (IEEE TIT 2001 / ISIT 2007 `W2112426745`): https://doi.org/10.1109/18.910583 ; https://doi.org/10.1109/isit.2007.4557136
13. Huang, Guestrin & Guibas, *Inference over Permutations* (2009, OpenAlex `W1617088490`): https://publications.ri.cmu.edu/efficient-inference-for-distributions
14. 公开数据源官方链接：`SVHN` ( http://ufldl.stanford.edu/housenumbers/ , https://huggingface.co/datasets/ufldl-stanford/svhn )、`CIFAR-100` ( https://www.cs.toronto.edu/~kriz/cifar.html )、`CORD-v2` ( https://huggingface.co/datasets/naver-clova-ix/cord-v2 )、`ETHZ DAVIS-2017` ( https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip )。
