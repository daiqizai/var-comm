# R002 研究轮次报告：跨领域迁移机制的全面压力测试与“单包自包含表示”刺客定律

- **轮次编号**：`R002`（第二轮：优先从通信之外迁移新机制——全员迎战自包含数字/多描述刺客基线）
- **完成时间**：`2026-12-28 00:55 (UTC+8)`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`
- **本轮最终裁决**：**16 项盲态跨界提案 → 去重入围 7 项 → 第 3 阶段反方解析击穿 4 项 → 第 4 阶段三项全新外部真实数据配对实验全部被反方预注册刺客基线正面击败（`0 / 3` 晋级确认，三套物理隔离留出集 100% 保持未触碰锁定；按总指令“一轮无人晋级就切换任务、数据类型或研究假设，不降低标准”自动转向 `R003` 反直觉异常专场）**
- **关联公开产物**：
  - 预注册方案：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md)
  - 脱敏数据与物理分组零交集说明：[DATA_SPLITS_zh.md](DATA_SPLITS_zh.md)（证书：[splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp2_cert.json](splits_exp2_cert.json) · [splits_exp3_cert.json](splits_exp3_cert.json)）
  - 四合一实证诊断总图：[fig_r002_diagnostic.png](figures/fig_r002_diagnostic.png) / [fig_r002_diagnostic.pdf](figures/fig_r002_diagnostic.pdf)（绘图脚本：[plot_r002_summary.py](scripts/plot_r002_summary.py)）
  - 三项实验目录与机器可读摘要：
    1. [exp1_encodec_rvq_geometry/](exp1_encodec_rvq_geometry/)（[dev_summary.json](exp1_encodec_rvq_geometry/dev_summary.json)）
    2. [exp2_middlebury_active_stereo/](exp2_middlebury_active_stereo/)（[dev_summary.json](exp2_middlebury_active_stereo/dev_summary.json)）
    3. [exp3_chartqa_foveated_aoi/](exp3_chartqa_foveated_aoi/)（[dev_summary.json](exp3_chartqa_foveated_aoi/dev_summary.json)）

![R002 三项跨领域迁移实验与刺客基线诊断总图](figures/fig_r002_diagnostic.png)

---

## 一、中文组会核心摘要（原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界）

1. **原有判断**：
   从无线通信外部迁移成熟的数学与感知机制——（a）多级残差向量量化（RVQ）过冲纠偏几何、（b）主动双目视觉在相关链路擦除下的超模实验设计、（c）未知私有查询原始图表栅格在反馈时效约束下的中央凹顺序阅读、（d）大语言模型投机解码耦合与流式 `CountSketch` 校验——有望在高熵语音波形、双目立体图像与原始图表 PNG 像素图上避开 `R001` 的微载荷陷阱，取得超越传统固定策略的信道自适应收益。
2. **意外现象**：
   - **现象 A（神经音频 RVQ 负交叉项普遍存在，却在 99% 真实波形中被细层自身正交新息淹没）**：在 `Mini-LibriSpeech`（`10` 名独立评估说话人、`1,221` 个早期粗码层 $j\in\{0,1,2\}$ 突发丢包窗口）与冻结 `EnCodec 24 kHz` 上，虽然实测确实有 **`74.12%`（`905/1,221`）的事件出现残差反向负内积 $\langle e,u\rangle < 0$**，但归一化比值 $R = \frac{2\langle e,u\rangle}{\|u\|^2}$ 中位数仅为 `-0.1114`（仅 `0.57%` 事件越过 `-1` 伤害阈值）！保留完好细层（`Interp-KeepAll`）将受损段 `SI-SDR` 从丢弃细层的 `-0.31 dB` 大幅拉升至 **`+8.36 dB`**（即便粗层零填充，保留细层 `+5.64 dB` 亦碾压传统前缀截断 `Prefix-Truncate` `+0.37 dB`），`27 / 27` 个条件 Wiener 分箱一致选择 $\alpha_B = 1.0$，方向门控判为有害的 `1,141` 个事件中仅 **`0.96%`** 真实有害。
   - **现象 B（单包自包含双目多描述把超模跨包互补翻转为次模分集并 40/40 全局支配）**：在 `Middlebury Stereo` 真实双目视差基准上，高清单视角分包 `P_A` 确实表现出强正超模立体互补（候选区 $\Gamma_P = +18.47\text{ pp}$，关闭联合立体匹配后反转衰减 `92.96%`，净三角化交互 $I_{\mathrm{stereo}} = +19.77\text{ pp}$）；然而同为 `8,192 Bytes/包` 的反方 **`Killer-Stereo-MultiDescription`（每包以 `0.60–0.67×` 缩放同时装入两目标区的左右双视角）** 呈现巨幅次模负交互 $\Gamma_{\mathrm{MD}} = -45.34\text{ pp}$，在全部 `8/8` 评估场景、全部 $q \in [0, 0.5]$ 上严格支配所有单视角高清动作（`Bad2` `25.58%–48.25%` vs `P_A` `59.09%–68.33%`），使获知真实擦除相关性 $q$ 的自适应净收益精确归零（`0.000 pp`）。同时审计捕获到一个关键反常：在场景 `2006_Midd2` 中，**同时收到两个无误码多描述包做像素平均（`Bad2 = 53.31%`）反而比只收单包 `M1`（`44.44%`）恶化 `+8.87 pp`**！
   - **现象 C（原始图表 PNG 上 `1,400 B` WebP 概览抹毁文字，而发送端在线轻量 OCR 布局以 `~314 B` 跨及时率通杀）**：在物理剥离全部 CSV 路径的 `ChartQA` 原始 PNG 图（`552` 簇 / `1,106` 题，每时隙 `1,400 Bytes`）上，首包低清 WebP 概览因模糊细小图例与坐标文字，仅将 `4-bit` 反馈格命中率从盲猜 `9.76%` 提到 `15.45%`（`+5.69 pp`，CI 跨零），且完全未发生探索-利用反转（$I_{\mathrm{feedback}} = -2.44\text{ pp}$）；而反方 `Killer-Digital-OCR-Layout`（发送端运行冻结 `RapidOCR`，`zlib` 布局字段平均占 `314.4 B` + 剩余字节填高清 ROI，双时隙总前向 `2,674.6 B`）在原图可读评估集上以 **`97.56%` vs `9.76%`（`+87.80 pp`）**、在全部 `806` 道未筛选评估题上以 **`15.76%` vs `2.17%`（`7.26×`）** 彻底击败像素中央凹概览。
3. **竞争解释**：
   - 为什么三项跨界机制全部败给反方基线？统一规律并非“跨界数学公式写错”，而是**“跨包/低清像素脆弱性 vs 单包任务充分统计量自包含性”**：
     - 在 `EXP-1` 中，经过量化器随机丢弃训练的神经 RVQ 已将各码层解耦为近正交细节新息，邻帧插值误差 $\eta = \hat z_{\mathrm{ctx}} - z^\star$ 污染了 $\langle u, w\rangle = \|u\|^2 + \langle u,e\rangle + \langle u,\eta\rangle$，导致方向门控把高频新息误判为有害过冲；
     - 在 `EXP-2` 与 `EXP-3` 中，只要单包字节预算允许装入**任务所需的最小几何/符号充分结构**（`0.60×` 双目立体对或 `314 B` 压缩 OCR 坐标文本），单包自包含策略就能彻底消除“等待跨包配对或等待低清反馈定向”的结构性脆弱。
   - 同时，第五阶段独立审计对 `EXP-3` 的 `7.26×` 全集优势做了关键分层归因：**`98.63%` 的净优势来自原图 `RapidOCR+reader` 本就可读的 `123` 道直接文字题（`120` vs `12`）**；在其余 `683` 道涉及无数字标签柱高插值、连续折线斜率或跨项算术组合的题目上，轻量 OCR 布局准确率仅 `1.02%`（失败率 `84.24%`）。
4. **判别证据**：
   - 第 3 阶段盲态反方用**次可加纠错码三角不等式定理**解析击穿了投机解码平均码长悖论（`Cand-7`），用遮挡光度错位反例击穿了 `E-process` 视差提交（`Cand-3`），用散列碰撞信噪比界击穿了 `CountSketch`（`Cand-4`），用对数几率缩放不变性击穿了 $R_{\mathrm{HC}}$ 语音置信幻觉（`Cand-5`）。
   - 第 5 阶段三路独立只读法医审计在不导入任何作者统计模块的前提下，核验了 `1,809` 个语音擦除窗口（$E_{\max}=5.55\times 10^{-17}$）、`90` 个 `8,192 B` 双目二进制实包（$E_{\max}=2.84\times 10^{-14}$）以及 `5,432` 个图表线包与 `2,802` 个汇总标量（$E_{\max}=0.0$），全部跨集交集与私有路径命中均为 `0`。
5. **适用边界**：
   - `EXP-1` 负结果限定于双端邻帧插值（含 `13.3–53.3 ms` 缺口后首帧等待）与活跃语音单粗层突发丢包，不能外推声称纯左因果零等待或未做 dropout 训练的经典标量级联量化器也有相同性质。
   - `EXP-2` 限定于 `Middlebury 2005+2006`（`6` 个评估物理场景族）及 `8,192 B/包` 预算（未包含 `2003` 集，且仅记录了单场景几何预检 `F-01`）。
   - `EXP-3` 绝不能外推声称“一般 ChartQA 准确率达 `97.56%`”或“纯 `314 B` 独立无 ROI 已达 `97.56%`”（`K50` 总前向均值 `2,674.6 B`）。

---

## 二、基于证据边界的科学故事梳理（应用 `good-story` 校准）

### 最强故事
当把通信之外的精巧机制（RVQ 过冲几何、主动双目超模实验设计、认知视觉中央凹眼跳与投机解码耦合）迁移到语义通信时，单靠跨包或跨时隙协同公式很容易产生虚假的自适应相变幻觉：在三个全新模态的真实配对实验与一项解析定理证明中，只要公平纳入等预算的**单包任务充分统计量自包含基线**（完整保留正交 RVQ 细层、单包中分辨率双目多描述、发送端轻量 OCR 数字布局索引、以及满足三角不等式的最大接受率最小费用耦合），跨包视角拆分、细层衰减门控与低清像素概览探索的净收益便全部归零或大幅转负——同时精确暴露出轻量数字基线真正无能为力的两块硬骨头：多包不同尺度融合时的**高频相消恶化反常**与**无显式文字标签的连续视觉几何/拓扑保真**。

### 这个故事为什么成立
- **核心张力**：跨学科语义通信研究最常见的陷阱，是用受限动作空间（例如只准发单视角高清块、只准发全图低清像素概览、或人为采用非次可加前缀码）制造出一个漂亮的解析交叉点 $q^\star$ 或 $\rho^\star$，却漏掉了等字节下把核心几何/文本结构直接塞进单包的工程强基线。
- **关键转折**：`R002` 先通过双目消融证实 $\Gamma_P = +18.47\text{ pp}$ 与 `74.12%` 负残差内积确实物理存在，随即放开动作空间让反方刺客基线同场竞技，在同一字节账本下展示了 `40/40` 全面支配与 `+87.80 pp` 逆转。这种“先证实局部物理效应存在、再用更强自包含表示将其彻底吸收”的证据链比简单报一个正结果更有穿透力。
- **对领域的实质贡献**：它给出了语义通信信道自适应的一条硬核立项判据——**任何跨包调度或两阶段反馈探索方案，必须先证明单包无法在当前码率下自包含任务充分统计量**；并直接指明了第三轮（`R003`）寻找真实反常现象的突破口。

### 故事主线
1. **跨界发散**：四路空白沙盒独立提出 `16` 项非通信迁移机制，剔除与历史 `Anytime Conformal`、`AsyncTileProvenance` 重叠项后保留 `7` 项并完成 `7` 篇最新文献全文核查。
2. **解析先斩四项**：反方证明次可加代价下最大接受率与最小期望纠错码长可同时达到（斩 `Cand-7`），并凭目标错位与碰撞信噪比界斩落 `Cand-3/4/5`。
3. **实证三战皆墨但机制透彻**：在未污染的 `Mini-LibriSpeech`、`Middlebury Stereo` 与 `ChartQA` 原始 PNG 上，三大刺客基线全面获胜，零留出集被消耗。
4. **意外反常浮出水面**：多描述双包到达像素融合反比单包恶化 `+8.87 pp`（`2006_Midd2`），以及 `84.24%` 非纯文字读取的几何/组合图表盲区，直接引爆 `R003` 反常与反例专场。

### 证据地图

| 核心主张 | 支撑原始证据位置 | 独立核验与限制（证据边界） |
| :--- | :--- | :--- |
| 次可加纠错代价 $c(i,k)\le c(i,j)+c(j,k)$ 下，存在同时最大化草稿接受率 $1-\operatorname{TV}(p,q)$ 且最小化期望纠错码长的最优耦合 | 本报告第三节定理推导（反方审查解析证明） | **精确数学定理**；仅控制期望码长，固定硬截止预算 $B$ 下的尾部超支概率仍可存在局部权衡。 |
| `EnCodec 24 kHz` 单粗层突发丢包（双端邻帧插值）下，虽 `74.12%` 事件满足 $\langle e,u\rangle<0$，但 `99.02%` 解码波形保留全部完好细层更优，`27/27` Wiener 箱选 $\alpha=1$ | [exp1/dev_summary.json](exp1_encodec_rvq_geometry/dev_summary.json)（`Interp-KeepAll` `+8.36 dB` vs `DropFine` `-0.31 dB` vs `Directional-Gate` `+2.66 dB`；独立复算 $E_{\max}=5.55\times 10^{-17}$） | **开发集证伪归档**（留出集 `10` 说话人未触碰）；实际隐藏器使用缺口右侧首帧双端插值（`13.3–53.3 ms` 等待），不可外推为纯左因果零等待结论。 |
| `Middlebury Stereo` 上单视角双包确实具有正立体互补（$\Gamma_P=+18.47\text{ pp}, I_{\mathrm{stereo}}=+19.77\text{ pp}$），但同为 `8,192 B/包` 的双视角多描述 `MD` 在 `8/8` 评估场景全区间 $q\in[0,0.5]$ 严格占优，使真实 $q$ 决策价值归零 | [exp2/dev_summary.json](exp2_middlebury_active_stereo/dev_summary.json)（`MD` 平均 `roi_Bad2` `36.92%` vs `P_A` `63.71%`、`D_LL` `67.48%`；`90/90` 二进制包字节核验通过，$E_{\max}=2.84\times 10^{-14}$） | **开发集证伪归档**（留出集 `8` 场景族未触碰）；主评估为 `6` 个独立物理场景族（未含 `2003` 集），且正式运行前仅记录单场景几何预检（`F-01`）。 |
| `ChartQA` 原始 PNG（双时隙 `1,400 B/包`）上，发送端在线 `RapidOCR + zlib` 数字布局（均值 `314.4 B` + ROI）击败低清 WebP 像素中央凹概览（可读集 `97.56%` vs `9.76%`；`806` 题未筛选集 `15.76%` vs `2.17%`），且 `98.63%` 净优势源自原图可读文字保真 | [exp3/dev_summary.json](exp3_chartqa_foveated_aoi/dev_summary.json)（`5,432` 个实包校验 `0` 违规，独立复算 $E_{\max}=0.0$） | **开发集证伪归档**（留出集 `551` 表簇未触碰）；`97.56%` 受同一原图阅读器可读筛选条件限制，全集仍有 `84.24%` 算术/无标签几何题未解决。 |

### 薄弱点（主动披露的方法学局限）
1. `EXP-1` 的邻帧插值使用了缺口后第一个有效帧，与预注册字面“因果邻帧”存在单突发前瞻等待差异（已在审计中列为 `QUALIFIED` 限定）。
2. `EXP-2` 预检文件仅持久化了 `2006_Bowling1` 单场景视差刻度核验（`0.25 px` 中位误差），未保留 `n=4` 独立预检回执（`F-01`）。
3. `EXP-3` 的 `K50` 首包同时含数字布局与剩余字节高清 ROI，虽及时/超时分支严格准确率完全一致，但若单独声称纯 `314 B` 无 ROI 性能仍需专门剥离消融。

---

## 三、第 1–3 阶段：文献全文核查与反方解析淘汰定理

### 3.1 入围 7 项候选的文献原文核查简表（遵守 arXiv API 条款 https://info.arxiv.org/help/api/index.html ）

| 匿名编号（源提案） | 核查的最接近文献与原始链接 | 文献核实状态 | 第 3–4 阶段最终命运 |
| :--- | :--- | :--- | :--- |
| `Cand-1` (`C1` -> `EXP-2`) | `Stereo on a budget` (https://arxiv.org/abs/1404.7059 ，摘要核对)；`S-BOED Active Visual Reasoning` (https://arxiv.org/abs/2605.01345 ，**2026-05 预印本 HTML 全文已核对**) | 预印本全文 + 经典先例 | **第 4 阶段实测被 `Killer-Stereo-MD` 全面支配淘汰** |
| `Cand-2` (`D2` -> `EXP-1`) | Défossez et al. `EnCodec` *TMLR 2023* (https://arxiv.org/abs/2210.13438 ，**已发表全文已核对**)；`Discrete-Space GenAI Signal Tx` (https://arxiv.org/abs/2602.13556 ，**2026-02 预印本全文已核对**)；`Packet-Loss Speech SemCom` (https://arxiv.org/abs/2512.08203 ，摘要核对) | 已发表全文 + 2026 预印本全文 | **第 4 阶段实测证伪淘汰**（`99.02%` 波形保留完好细层有益，`27/27` Wiener 箱选 $\alpha=1$） |
| `Cand-3` (`A4`) | Howard et al. *Ann. Stat. 2021* (https://arxiv.org/abs/1808.03204 ，**已发表**)；Cohen et al. *ICML 2019* (https://proceedings.mlr.press/v97/cohen19c.html ，**已发表**) | 已发表经典 | **第 3 阶段反方解析淘汰**（遮挡区光度匹配代价与真实视差几何错位，且有限步被高斯组序贯检验支配） |
| `Cand-4` (`D1`) | Charikar et al. `CountSketch` (*ICALP 2002* **已发表**)；`Schrödinger Bridge SemCom` (https://arxiv.org/abs/2604.17802 ，**2026-04 预印本全文已核对**) | 已发表经典 + 2026 预印本全文 | **第 3 阶段反方解析淘汰**（稠密无害配准残差淹没散列桶 $\mathrm{SNR}\approx 0.195$，且被稀疏 OCR 侧信道支配） |
| `Cand-5` (`B1`) | Samuel *JEPG 1981* (https://pubmed.ncbi.nlm.nih.gov/6457110/ ，**已发表**)；`BS-PLCNet` *ICASSP 2024* (https://arxiv.org/abs/2401.03687 )；`STCTS` (https://arxiv.org/abs/2512.00451 ，**2025-11 预印本全文已核对**) | 已发表 + 预印本全文 | **第 3 阶段反方解析淘汰**（$R_{\mathrm{HC}}$ 被对数几率尺度放大 $L'=cL$ 混淆，温度重标定即可吸收） |
| `Cand-6` (`B3+C2` -> `EXP-3`) | `S-BOED Active Visual Reasoning` (https://arxiv.org/abs/2605.01345 ，**2026-05 预印本全文已核对**) | 2026 预印本全文 | **第 4 阶段实测被 `Killer-Digital-OCR-Layout` 击败淘汰**（可读集 `+87.80 pp`，未筛选集 `7.26×`） |
| `Cand-7` (`A3`) | Leviathan et al. *ICML 2023* (https://proceedings.mlr.press/v202/leviathan23a.html ，**已发表**)；Flamich et al. *NeurIPS 2023* (https://arxiv.org/abs/2309.15746 ，**已发表全文已核对**)；`ELIAS` (https://arxiv.org/abs/2612.13901 ，**2026-12 预印本全文已核对**) | 已发表全文 + 2026 预印本全文 | **第 3 阶段反方定理直接击穿**（次可加纠错码下最大接受率与最小期望码长同时达到） |

### 3.2 保留的解析推导：次可加纠错码下的投机耦合兼容性定理（击穿 `Cand-7`）
设共享草稿分布 $q$ 与源条件目标分布 $p$ 定义在有限离散状态集上，纠错码长写成 $\ell(k\mid i) = \ell_0 + c(i,k)$，其中 $c(i,i)=0$ 且满足三角不等式 $c(i,k) \le c(i,j) + c(j,k)$。若某联合耦合 $\pi\in\Pi(q,p)$ 在某状态 $j$ 的对角接受质量 $\pi_{jj} < \min(q_j, p_j)$，则必同时存在流入与流出非对角正质量 $\pi_{ij} > 0, \pi_{jk} > 0$（$i\ne j, k\ne j$）。取 $\delta = \min(\pi_{ij}, \pi_{jk}) > 0$，令：
$$
\pi'_{ij} = \pi_{ij}-\delta,\quad \pi'_{jk} = \pi_{jk}-\delta,\quad \pi'_{ik} = \pi_{ik}+\delta,\quad \pi'_{jj} = \pi_{jj}+\delta,
$$
则 $\pi'$ 保持边际分布 $(q,p)$ 完全不变，对角接受率严格增加 $\delta$（若 $i=k$ 则增加 $2\delta$），而期望纠错码长变化为：
$$
\Delta \mathbb{E}[\ell] = \delta\big[c(i,k) - c(i,j) - c(j,k)\big] \le 0.
$$
有限步消去所有此类中转流后，即得**同时达到理论最大草稿接受率 $\sum_j \pi_{jj} = 1 - \operatorname{TV}(p,q)$ 且达到全局最小期望纠错码长的最优耦合**。原提案的三状态反例（`1 / 3 / 8 bits`）仅因违反次可加性（$8 > 3+3$）才人为制造出接受率与平均码长的冲突。

---

## 四、三项实测配对实验的样本规模、主表与第五阶段法医复算

| 实验 | 外部干净数据源 | 物理聚类单位 | 开发集评估规模（独立单位数） | 锁定留出集状态 | 独立审计复算最大误差 $E_{\max}$ | 最终裁决 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R002-EXP1` | `Mini-LibriSpeech` (`OpenSLR 31`) + `EnCodec 24 kHz` | `speaker_id` | 校准 `6` 说话人（`196` 句 / `588` 事件）；评估 **`10` 说话人**（`407` 句 / `1,221` 事件） | **`10` 说话人（`486` 句）100% 未触碰** | **`5.55e-17`**（72 点估计 + 144 CI 端点） | **归档淘汰** |
| `R002-EXP2` | `Middlebury Stereo` (`2005+2006`) | `scene_family` | 校准 `3` 族（`7` 场景）；评估 **`6` 独立场景族**（`8` 场景，`90` 个 `8,192 B` 实包） | **`8` 场景族（`12` 场景）100% 未触碰** | **`2.84e-14`**（6,523 项统计与积分标量） | **归档淘汰** |
| `R002-EXP3` | `ChartQA` 原始 PNG（零 CSV 暴露） | `table_cluster_id` | 校准 `149` 簇（`300` 题）；评估 **`403` 独立表簇**（`806` 题，其中可读子集 `117` 簇 / `123` 题，`5,432` 个实包） | **`551` 表簇（`1,102` 题）100% 未触碰** | **`0.0`**（2,802 项点估计与 CI 标量） | **归档淘汰** |

---

## 五、最小可复现命令、资源消耗与第三轮（`R003`）转向部署

### 5.1 最小脱敏复现命令（零私有路径）
```bash
# 1. 生成并校验三套零交集开发/留出切分证书
"$PY" rounds/R002/scripts/prepare_r002_splits.py --state-dir "$LOCAL_STATE_DIR" --only all

# 2. 运行并独立校验三项实验（EXP-1 使用单张空闲 GPU，EXP-2/EXP-3 纯 CPU）
(cd rounds/R002/exp1_encodec_rvq_geometry && CUDA_VISIBLE_DEVICES=3 PYTHONPATH="$PYDEPS" \
  "$PY" run_exp1.py --manifest "$LOCAL_STATE_DIR/splits/R002/dev_only/exp1_dev_manifest.json" \
  --audio_root "$LOCAL_STATE_DIR/datasets/librispeech_mini" --encodec_dir "$LOCAL_STATE_DIR/models/encodec_24khz" \
  --out_dir "$LOCAL_STATE_DIR/raw_outputs/R002_exp1" --summary_out dev_summary.json && \
  "$PY" verify_exp1.py --out_dir "$LOCAL_STATE_DIR/raw_outputs/R002_exp1" --summary dev_summary.json)

(cd rounds/R002/exp2_middlebury_active_stereo && CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PYDEPS" \
  "$PY" run_exp2.py --manifest "$LOCAL_STATE_DIR/splits/R002/dev_only/exp2_dev_manifest.json" \
  --stereo_root "$LOCAL_STATE_DIR/datasets/middlebury_stereo" --out_dir "$LOCAL_STATE_DIR/raw_outputs/R002_exp2" \
  --summary_out dev_summary.json && "$PY" verify_exp2.py --out_dir "$LOCAL_STATE_DIR/raw_outputs/R002_exp2" --summary_out dev_summary.json)

(cd rounds/R002/exp3_chartqa_foveated_aoi && CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PYDEPS" \
  "$PY" run_exp3.py --manifest "$LOCAL_STATE_DIR/splits/R002/dev_only/exp3_dev_manifest.json" \
  --png_root "$LOCAL_STATE_DIR/datasets/chartqa_png" --out_dir "$LOCAL_STATE_DIR/raw_outputs/R002_exp3" \
  --summary_out dev_summary.json --workers 10 && \
  "$PY" verify_exp3.py --manifest "$LOCAL_STATE_DIR/splits/R002/dev_only/exp3_dev_manifest.json" \
  --out_dir "$LOCAL_STATE_DIR/raw_outputs/R002_exp3" --summary_out dev_summary.json)

# 3. 重新渲染本轮四面板诊断总图
"$PY" rounds/R002/scripts/plot_r002_summary.py
```

### 5.2 算力消耗账单（6 GPU 小时滚动窗口内）
- **`R002` 本轮消耗**：仅 `R002-EXP1` 使用 A800 GPU 3 约 `3.7 min`（**`0.062 GPUh`**）；`R002-EXP2`、`R002-EXP3` 及三路第五阶段独立审计均为 `0.000 GPUh`（纯 CPU）。
- **跨轮累计消耗（`R001 + R002`）**：**`0.215 / 6.000 GPUh`**（仅消耗 `3.58%` 滚动配额）。

### 5.3 无人晋级后的主动换题与 `R003`（推翻常见直觉与寻找反例专场）任务派发
严格执行第三节规定（“第三轮专门推翻常见直觉，寻找反例和异常……一轮无人晋级就切换任务、数据类型或研究假设，不降低标准”），不再重复任何可被百字节 OCR/文本摘要或简单单包多描述直接吞噬的套路，已将四路全新空白沙盒反常探索任务写入队列并并发启动：
- `R003-A`：发送端与多包合并反常——**为何多收一个合法无误码多描述包（如 `EXP-2` `2006_Midd2` 双尺度包融合恶化 `+8.87 pp`）或多传真实辅助信息反而严格劣化几何对应/瞬态识别，以及何时触发接收端融合算子相变？**
- `R003-B`：接收端非单调与拓扑撕裂反常——**同时提升 `PSNR` 与 `LPIPS` 的生成/离散量化步骤，何时系统性摧毁细小连通拓扑、奇偶计数或出现中等信噪比“错误吸引域驼峰”？**
- `R003-C`：第二层信道信息与分布式协调悖论——**更精细的局部 CSI/反馈或独立丢包分集，何时因预训练编码器分布失配、分散无协调或尾部 SLA 目标反而严格劣于粗粒度反馈与突发共损？**
- `R003-D`：超越 `300 B` 文字侧信道的高熵非文本媒体反常——**无数字标签连续曲线/散点极值削平、双说话人重叠语音在神经 RVQ 低码率下的“弱声源静默吞噬相变”与多尺度几何破坏。**
