# 第四轮阶段 2：跨四轮历史去重、2024–2026/经典文献全文核查与外部新数据集矩阵

> **文献检索工具合规声明**：本阶段检索与全文核查通过 `literature-search-arxiv` 与 `literature-search-openalex` 技能完成，所有检索与精读引用的论文原始链接完整列于第二节与第六节。

---

## 一、对第四轮 12 项盲态挑战提案（`R4_A1..A3, B1..B3, C1..C3, D1..D3`）的跨四轮去重与合并

首先将本轮四间完全隔离盲室（`shell_exec = 0`）产出的 12 项挑战与第一至三轮全部 16+12+12=40 项历史提案及已淘汰实验（`EXP-R1-01..04`、`EXP-R2-01..02`、`EXP-R3-02..03`）逐一按**研究对象、干预变量、待解释现象、判别实验**四维比对：

| 合并后匿名编号（乱序送盲审） | 合并来源 | 核心挑战变量与待检验边界预测 | 与 R1–R3 历史记录的去重判定 |
| :---: | :--- | :--- | :--- |
| **候选 `#1`** | `R4_C1 + C2 + C3` | **双向等总比特机会成本、有限 ACK 历史状态过期与等投递率 $(\bar p,\rho)$ 连续信道相图**：将每块 $B_{\mathrm{blk}}$ 样本消耗的 1-bit 反向反馈折算给固定基线做正向 `[2,1]` 补充（$B_{\mathrm{blk}}\le 3$ 时完美 CSI 亦亏损），并在二态马尔可夫驻留长度 $L$ 与固定平均投递率 $\bar p=0.5$、变化包间相关性 $\rho$ 下测绘真实净盈利面积 $A_+$ | **全新机制成本审计**（R1–R3 均假设完美静态零成本状态已知；本项首次核算双向等比特机会成本与固定 $\bar p$ 下的纯相关性相变） |
| **候选 `#2`** | `R4_A1 + B2 + D1` | **天然属性相关性/层级嵌套衰减律（$V_{\mathrm{adapt}} \le \pi_W p_{11}^W D_{B\mid A}$）与冲突少数群尾部坍缩**：检验临床母婴监护等天然层级耦合数据（$A=1 \implies B=1$）是否令 $V_{\mathrm{adapt}} \to 0$，以及强相关下重复保护是否将错误 100% 集中于罕见冲突样本 | **全新跨域失效边界**（R3 `Optdigits` 的 $A,B$ 近似正交；本项专门检验天然临床层级相关对粒度坍缩与适配价值的解耦） |
| **候选 `#3`** | `R4_B3 + D3` | **单包次属性选择性弃权（$\hat B=\bot$，代价 $c\in[0,0.5]$）与真实票据非对称代价边界**：在次属性失败率约束下允许接收端对单包诚实输出“次属性未知”，检验 $c\le 1/4$ 时 $G$ 的最优粒度是否恢复为 4 类且 $V_{\mathrm{adapt}}(c)\to 0$ | **与 `EXP-R3-03` 严格区分**（`EXP-R3-03` 考察单二元任务上两个互信息压缩特征的排序反转且已淘汰；本项考察双属性任务接收端对未到达次属性的单包弃权如何消除发送端粒度坍缩） |
| **候选 `#4`** | `R4_A2` | **单包字母表相容性不变量与互补三符号 $(3,3)$ 零适配结构反例**：沿 $(2,2)\to(3,2)\to(4,2)$ 与 $(2,2)\to(3,2)\to(3,3)$ 扫描每包可用符号数，检验 $\log_2 3 < H(A,B)=2$ 下互补三符号固定编码是否直接令 $K_G^*=4, V_{\mathrm{adapt}}=0$ | **全新信息论结构不变量**（直接证伪“单包容量低于联合熵即坍缩”的粗糙解释，提炼单描述最优划分与联合最优划分不相容判据） |
| **候选 `#5`** | `R4_B1` | **主属性过度自信诱发的伪坍缩（$V_{\mathrm{deploy}} < 0$）与优先级权重临界线 $w^*=2/3$ 联合相图**：保持分类方向不变、仅做发送端主属性温度失校准 $T_A \in [0.25, 4.0]$ 并扫描 $w \in [0.50, 0.90]$，检验近边界区失校准是否制造负部署收益 | **全新校准因果分离干预**（R1–R3 从未对发送端边际置信度做保方向温度扰动以检验“过自信伪相变”） |
| **候选 `#6`** | `R4_D2 + A3` | **跨模态说话人/书写人聚类前端压力测试（16 kHz 真实语音指令 & 逐人标记动态笔迹轨迹）**：严格在说话人/书写人分组交叉验证与聚类自助法下，对比真值输入、硬标签、校准后验 65,536 表与条件不确定性三码字门控固定基线 | **与 `EXP-R2-02` 严格区分**（`EXP-R2-02` 使用人工三元组拼接且已废止；本项严格 `1行=1条真实录音/1条动态笔迹`，按人分组 CV + 按人聚类 Bootstrap 检验 `EXP-R3-01` 的外部有效性） |

---

## 二、近两年（2024–2026）与经典先例文献核查矩阵（区分发表状态与核实深度）

| 论文 / 作者 / 年份 | 状态与核实深度 | 原始链接 | 重合点 | 本轮六项候选的实质差异与最强可比基线 |
| :--- | :--- | :--- | :--- | :--- |
| **Blackwell (1953)**, *Equivalent Comparisons of Experiments*, Ann. Math. Stat. & ** Goel/EconLet (2024)** *A Simple Proof of Blackwell's Theorem* | **已发表经典 / OpenAlex 核实** | https://doi.org/10.1214/aoms/1177729335 ; https://doi.org/10.1016/j.econlet.2024.112146 | 定义信道/实验的 garbling 偏序 $W \trianglelefteq G$，保证固定信源编码下接收端贝叶斯风险单调不增 | 经典定理固定上游表示结构；本轮聚焦**发送端离散分包编码随信道 Blackwell 升级的内生粒度非单调坍缩**及单包/双包划分相容性条件（候选 `#4`） |
| **Zhang, Nguyen, Wells & Carneiro (May 2026)**, *Multi-agent decision making: A Blackwell's informativeness approach* (`arXiv:2605.06028v1`) | **2026 预印本 / 全文 PDF 精读（29页，精读第1–10页公式1–7及表2/9/10）** | https://arxiv.org/abs/2605.06028 | 用 Blackwell garbling 定理（命题1–2）分析分类决策中的后验聚合，并证明校准（Deep Sets vs 温度缩放）是乘性融合前提 | 该文研究多智能体**固定私有观测在接收端的融合上界**，无分包信道擦除与发送端有限比特率分配；其温度失校准分析直接启发候选 `#5` 的保方向主属性失校准证伪测试 |
| **Chang, Piya, Jiang & Zhang (Nov 2026)**, *Domain-Generalizable Semantic Communications With Pilot-Assisted Adaptation over Wireless Channels* (`arXiv:2611.33758v1`) | **2026 预印本 / 全文 PDF 精读（6页全文，公式1–17）** | https://arxiv.org/abs/2611.33758 | 同时研究观测域偏移与无线信道分布偏移，采用接收端 `kp=512` 导频特征调制（无发送端信道反馈） | 该文采用高维连续复符号 + 接收端导频补偿（发送端不随信道切换语义粒度）；为我们候选 `#1` 与 `#6` 提供了**零反向反馈接收端掩码自适应基线**与“跨域内容×新旧信道”四格验证范式 |
| **Gong, Chu, Chai et al. (Oct 2026)**, *Recursive Code Evolution for Task-Oriented Semantic Communications (`ComRSI`)* (`arXiv:2610.29641v2`) | **2026 预印本 / 全文 PDF 精读（13页，精读第1–10页公式1–15）** | https://arxiv.org/abs/2610.29641 | 采用 2,000 次配对 Bootstrap 门控与 SHA-256 封存测试集；最终架构 `G10` 仅在接收端拼接有效 SNR $\gamma_{\mathrm{eff}}$，发送端固定不随信道适配，且明确声明未计入状态获取与信令开销 | 直接印证 2026 年任务语义通信前沿仍普遍**忽略状态获取与反馈比特机会成本**！本轮候选 `#1` 明确将每块 1-bit 反馈折算为等总比特正向 `[2,1]` 补充并在有限 ACK 窗口下扣减错配损失 |
| **El Gamal & Cover (1982)** / **Venkataramani, Kramer & Goyal (2003)** / **Pradhan, Puri & Ramchandran (2005)**, *Multiple Description Coding* | **已发表经典 IEEE TIT / OpenAlex 核实** | https://doi.org/10.1109/tit.2003.815767 ; https://doi.org/10.1109/tit.2005.844063 ; https://doi.org/10.1109/tit.2002.1013140 | 多描述编码（MDC）中的边际失真 $(d_1,d_2)$ 与联合失真 $d_{12}$ 折中（excess marginal/central rate） | 经典渐近高斯/连续率失真理论研究固定擦除概率下的速率区；本轮候选 `#4` 在有限离散任务决策下给出**精确零过剩率相容条件**（互补三符号 $(3,3)$ 固定码同时达到 $d_1^*, d_2^*, d_{12}^*$ 使 $V_{\mathrm{adapt}}=0$） |
| **Pei et al. (Nov 2026)** `arXiv:2611.06205` & **Shao, Zhang & Zhang (2022/2023)** `arXiv:2211.14049` | **预印本/已发表 / R3 全文 PDF 已精读** | https://arxiv.org/abs/2611.06205 ; https://arxiv.org/abs/2211.14049 | 任务导向变长/多视角信息瓶颈压缩 | 均基于光滑对数似然/VIB 上界，未揭示离散分包下 Blackwell 信道升级诱发的粒度下降及其属性相关衰减边界（候选 `#2`） |
| **GAN-Based Text SemCom Without CSI (IEEE TWC 2024)** & **Goal-Oriented SemCom Under Imperfect CSI (IEEE OJCOMS 2026)** | **已发表期刊 / OpenAlex 元数据核实（未下付费全文，标明核实边界）** | https://doi.org/10.1109/twc.2024.3415363 ; https://doi.org/10.1109/ojcoms.2026.3722709 | 研究免 CSI 文本传输与不完美物理层 CSI 下的性能界 | 物理层 CSI 误差关注复衰落系数估计；本轮候选 `#1` 严格遵守第一/二层红线，完全转化为包级离散 ACK 历史计数 $(n_{11}, n_s, n_{00})$ 与马尔可夫状态驻留寿命 $L$ 的解析决策边界 |

---

## 三、第四轮主动引入的外部公开新数据集与源独立性取证（遵循总指令第四节）

先回答总指令第四节核心追问：**“如果本地一张图都没有，我会选什么样本和标注来挑战前三轮幸存者？”**
1. 为了挑战 `Optdigits #80` 开发集缺乏逐行书写人编号及静态图像单模态局限，理想数据应采集自**完全不同的物理传感机制（如 100 ms 动态手写笔压感平板运动轨迹）**，且**每一条样本都带有精确的真实人类书写人 ID**，支持严格的按人分组交叉验证与按人聚类 Bootstrap；
2. 为了挑战 `Optdigits` 人工定义正交二元属性 $(A,B)$ 的独立均衡假象，理想数据应来自**真实高风险医学/工程监测场景，且原生自带两个具有临床主次优先级和天然统计耦合的专家真值标注**，同时必须能追溯到底层患者/监护录音文件以剔除滑窗重复切片！

据此，本轮主动检索、下载并完成了两个本地清单之外的官方公开权威数据集（`CC-BY-4.0`）取证锁定（详见 `rounds/round4/audits/R4_split_verification_report.json`）：

1. **`UCI Pen-Based Recognition of Handwritten Digits #81`（动态压感笔迹运动学轨迹，逐条书写人精确对齐）**：
   - **官方链接**：https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits （CC-BY-4.0）
   - **取证亮点**：通过联合解析官方原始 UNIPEN `pendigits-orig.{tra,tes}.Z` 中的 `.COMMENT <digit> <writer_id> <seq>` 头信息，与 16 维重采样动态坐标轨迹 $(x_t, y_t)_{t=1}^8$ 实现 **10,992 / 10,992 逐条 100% 精确对齐**！`dev` 锁定官方 30 名书写人（`tra_writer_01..30`，`7,494` 条轨迹，可做严格按书写人分组的 5 折交叉验证——每折 6 名独立书写人！），`confirm_holdout` 锁定完全不相交的 14 名测试书写人（`tes_writer_01..14`，`3,498` 条轨迹），书写人交集、样本 ID 交集、轨迹 SHA-256 交集均为 `0`。
2. **`UCI Cardiotocography #193`（临床胎心宫缩监护仪记录，查获并剔除 6 倍滑窗重叠泄漏）**：
   - **官方链接**：https://archive.ics.uci.edu/dataset/193/cardiotocography （CC-BY-4.0，波尔图大学医学院 SisPorto 2.0）
   - **关键数据排雷发掘**：直接审计原始工作簿第 3 页 `Raw Data` 发现，学界常被当作 `2,126` 个独立样本随机切分的记录，实际上仅来自 **352 个真实临床监护文件（`FileName`）** 的大量时间重叠窗口 `[b, e]`（例如 `Fmcs_1.txt` 同一孕妇同一天存在 `5..632`、`177..779`、`411..1192` 等多段重叠切片）！并且工作簿末尾包含 `A..SUSP` 共 10 列专家形态标签的独热编码列（若误作输入特征将造成 100% 标签泄漏）。
   - **零交集锁定方案**：严格按临床监护文件 `FileName` 去重，每个独立监护文件仅保留 1 条最长主监护段（共 `352` 条真正独立的临床监护源单位：`dev = 175` vs `confirm_holdout = 177`，`FileName` 与 SHA-256 交集均为 `0`），仅提取 `21` 项纯生理测量指标，原生保留高优临床胎儿窘迫预警 $A=\mathbb{I}(\mathrm{NSP}\ge 2)$ 与次优胎心形态异常分类 $B=\mathbb{I}(\mathrm{CLASS}\ge 5)$（天然呈现 `AB=00:89, 01:32, 10:0, 11:54` 的真实医学层级耦合结构！）。
3. **跨模态语音复用说明（`Google Speech Commands v0.02`，说话人零交集已封存）**：
   - **官方链接**：https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz （CC-BY-4.0）
   - 第二轮仅在 `dev` 上测过人工三元组且 `confirm_holdout`（120 名独立说话人）始终 `SEALED_NOT_RUN`。第四轮若采用单条真实语音指令（`1行=1条 16 kHz WAV 语音`，按 `speaker_id` 严格分组 CV 与聚类 Bootstrap），可零成本构成“光学字符位图 + 动态手写运动轨迹 + 真实人类语音波形 + 临床母婴生理监护”四大物理模态联合压力测试矩阵！

---

## 四、检索工具使用记录与完整参考文献 URL 清单

- arXiv 检索与全文 PDF 精读（`literature-search-arxiv`）：
  1. https://arxiv.org/abs/2605.06028 (`2605.06028.pdf`)
  2. https://arxiv.org/abs/2611.33758 (`2611.33758.pdf`)
  3. https://arxiv.org/abs/2610.29641 (`2610.29641.pdf`)
  4. https://arxiv.org/abs/2612.14817
  5. https://arxiv.org/abs/2210.00533
  6. https://arxiv.org/abs/1809.05073
  7. https://arxiv.org/abs/2611.06205
  8. https://arxiv.org/abs/2211.14049
- OpenAlex 经典与期刊文献核查（`literature-search-openalex`）：
  9. https://doi.org/10.1214/aoms/1177729335 (Blackwell 1953)
  10. https://doi.org/10.1016/j.econlet.2024.112146 (OpenAlex `W4405873486`)
  11. https://doi.org/10.1109/tit.2003.815767 (OpenAlex `W2167160216`, Venkataramani, Kramer & Goyal 2003)
  12. https://doi.org/10.1109/tit.2005.844063 (OpenAlex `W2165431017`, Pradhan, Puri & Ramchandran 2005)
  13. https://doi.org/10.1109/tit.2002.1013140 (OpenAlex `W2150328223`)
  14. https://doi.org/10.1109/twc.2024.3415363 (OpenAlex `W4400275634`)
  15. https://doi.org/10.1109/ojcoms.2026.3722709 (OpenAlex `W7202209782`)
