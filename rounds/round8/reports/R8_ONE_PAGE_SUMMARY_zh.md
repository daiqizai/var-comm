# 第八轮（第二周期收官抗压轮：精确有限块静态联合码本对决与分群/CVaR 安全前沿）一页中文组会摘要

- **轮次与主题**：第 8 轮（第二周期第 4 轮 —— 集中挑战第二周期幸存机制，审计自由静态比特重分配、65,535 胞腔 Heegard–Berger 联合量化、可认证渐进单向树与分群/$\operatorname{CVaR}_{0.90}$ 安全边界）
- **预注册锁定与代码锚点**：分支 `explore/semcom-scientific-loop-20261227`（阶段 4 运行前硬锁定提交 `dd77c0df3dba83d643d64643edc11169b7ba8a7b`，评审入口同步提交 `32c22d6515b4c235728f777b57387fbb1258dc68`；阶段 5 独立只读审计逐字节核验 `8/8` 份核心锁定文件共 `285,199` 字节 `0` 差异、`14/14` 项 provenance SHA-256 全匹配、全部 6 份 CSV 共 `6,150` 行 / `60,566` 单元格 / `43,644` 浮点值 / `708,528` 字节 **`0 ULP` 零字节误差**、零留出集读取）
- **核心产物相对路径**：
  - 盲态提案（4 间物理隔离盲室，`7,093` 行，`cmd_exec=0`）：`rounds/round8/proposals/R8_{A_sender_stress,B_receiver_stress,C_channel_stress,D_nonimage_stress}_proposals.md`
  - 跨八轮 101 项提案去重与文献矩阵：`rounds/round8/literature/R8_dedup_and_literature_matrix.md`
  - 阶段 3 匿名反方盲审（`2,000` 行，导出 `65,535` 胞腔 HB 精确 `5/32=15.625%` 定理并解析击穿 `#5/#6`）：`rounds/round8/reviews/R8_adversarial_review.md`
  - 阶段 4 预注册协议与三数据集零交集证书：`rounds/round8/protocols/R8_S4_PREREGISTERED_PROTOCOL.md`、`rounds/round8/audits/R8_split_verification_report.json`
  - 阶段 4 开发集产物：`rounds/round8/experiments/EXP-R8-01/`、`rounds/round8/experiments/EXP-R8-02/`、`rounds/round8/experiments/EXP-R8-03/`
  - 阶段 5 独立只读法医审计（`2,124` 行，签发 `0/3` 解封授权并给出 `R8-F01..F08` 严格优化反例）：`rounds/round8/confirmation/R8_S5_independent_audit_dev.md`
  - 第二周期累计四轮导师比较总报告：`rounds/round8/reports/R5_TO_R8_SUPERVISOR_REPORT_zh.md`
  - 出版级四联机制诊断图：`rounds/round8/reports/fig_r8_diagnostic_mechanism.pdf`（及 `300 DPI` 位图 `rounds/round8/reports/fig_r8_diagnostic_mechanism.png`）

---

## 一、组会核心五问与科学故事诊断（遵循科学故事证据边界准则）

### 最强故事
第八轮对第二周期最具代表性的三类交互/反馈/零头部信道自适应机制发起终极压力测试：不再与规则分箱或固定对称比特分配比较，而是直接对决**全局认证的三层渐进单向树（`0+3`）**、**穷举全部 `65,535` 个非空不规则胞腔的有限块 Heegard–Berger 精确动态规划（`Static_HB_Exact3Bit`）** 与**允许跨子信道自由重分配的四种静态联合码表 `(0,6)/(1,5)/(2,4)/(3,3)`**。在均匀对称玩具分布上，三项机制的全部数学分离定理均以 `0 ~ 2.78e-17` 精度精确复现（`#4` 模块化源 $h=0.20$ 查询胜 `+3.25 pp` vs 奇偶稠密源单向胜 `+6.50 pp`；`#1` 双测量 1-bit 到达反馈以 `12.500%` 击败 3-bit 静态全局下界 `5/32 = 15.625%` 净胜 `+3.125 pp`；`#2` 均匀 64 态零头部 `(1,5)` 预测切换在 `10%` 预测误差下以 `93.771%` 突破全体静态分配紧上界 `1729/1920 = 90.052%` 净胜 `+3.719 pp`）。然而，在首次引入的三套临床与连续生理电数据集（`PhysioNet PTB-XL` `18,869` 名独立心电患者、`UCI Arrhythmia #5` `452` 名 12 导联心内科记录、`UCI EEG #264` `2.15 s` 保护带隔离 14 导联脑电块）上，**真实自然分布的边缘偏斜、跨导联相关性与高精度输入自由度系统性地压缩乃至反转了上述理论优势**：① `EXP-R8-01` 揭示真实临床任务先验偏斜（盲猜风险 `26.47%`）与共变相关使单向渐进树首比特即可覆盖主诊断簇，将查询相对于单向树的经验相变临界危险率从均匀模块化理论值 $h_c = \frac{4-\sqrt{10}}{3} \approx 0.2792$ 大幅下压至 **$h_{\mathrm{emp}}^\star \approx 0.147$**（无早截止 $h=0$ 时 `1+2` 确胜 `+2.25 / +2.80 pp`，但在预注册主点 $h=0.20$ 反输 **`-0.73 pp`**，`95% CI [-0.93, -0.53] pp`）；② `EXP-R8-02` 中 `65,535` 胞腔精确静态 HB 码本在训练集上甚至反超 `2+1` 反馈 `-1.66 pp`，验证集净差压缩至 **`+0.83 pp < +1.00 pp`**（`95% CI [-1.94, +3.61] pp`，单侧 $p=0.50$，90 人中 69 人平局），在强相关脑电（$\rho=0.938$）上仅 `+0.35 pp`，且将传感器输入精度从 4 级升至 `8 / 16` 级后反馈收益直接转负（`-0.28 / -1.11 pp`）；③ `EXP-R8-03` 中临床 64 态仅 39 态正质量且高度集中（$V_{32}/V_{64} = 99.993\%$），令均衡静态切分 `Static_(2,4)`（验证风险 `8.078%`）与 `Static_(3,3)`（`8.102%`）反超 `(1,5)` 零头部切换（`8.152%`，`-0.074 pp`），独立审计进一步用精确整数行动谱与单步移格证明哪怕赋予 `(1,5)` 零头部结构完美 CSI 上界，其训练效用仍严格低于已构造的 `(3,3)` 静态码表（认证区间 **`[-0.311, -0.225] pp`**）。阶段 5 独立审计正式裁决 **`0/3` 授权解封**，三份临床/生理确认留出集永久封存（跨八轮 `21/22` 份外部留出集保持 `100% SEALED_NOT_RUN`）。

### 这个故事为什么成立
- **关键矛盾**：小字母表均匀先验定理证明了查询、1-bit 到达反馈与零头部切换都能严格突破任意静态编码上界；但现实信源普遍呈现**边缘偏斜、状态稀疏集中、跨通道物理相关与连续高精度输入**。
- **改变判断的证据**：
  1. **阶段 3 盲审两项精确有限块定理**：独立推导出双测量 `65,535` 胞腔 Heegard–Berger 3-bit 静态全局最优风险恰为 $\frac{5}{32}=15.625\%$（比原提案保守界紧 24 倍），并用 `13-bit` 跨表三元完美 Hamming 覆盖码（`2.554% < 4.167%`）当场淘汰守恒计数表候选 `#6`。
  2. **阶段 4 实测与阶段 5 精确整数规划挑战**：阶段 5 独立审计不仅以 `0 ULP` 复现全部 `60,566` 个 CSV 单元格，更用分母 $Q = 4.807\times 10^{12}$ 的精确整数对偶证书修正了 `EXP-R8-03` 的 $V_4, V_8$ 并构造出更优合法静态 `(2,4)/(3,3)` 码表，在数学上零容差锁死了均衡静态分配对 `(1,5)` 零头部结构的优势。
- **对领域的意义**：为整个第二周期画上清晰句号——在有限离散分包通信中，**何时不能再靠查表式反馈/查询寻找自适应增益，而必须转向生成式率失真感知（RDP）采样几何与无反馈接收端结构决策**。

### 故事主线
1. **原有判断**：既然均匀模块化源 $h=0.20 < 0.2792$ 时 `1+2` 查询必胜、双测量 1-bit 到达反馈净胜静态 HB `+3.125 pp`、均匀 64 态零头部 `(1,5)` 净胜全体静态分配 `+3.72 pp`，三者在真实多导联心电与临床分诊本体上也应跨过 `+1.00 pp` 门槛。
2. **意外现象**：三项实验在全部通过玩具恒等式自检（`G1`）与训练求解精度/前置上界（`G2`）后，在真实临床验证集上分别录得 **`-0.73 pp`**、**`+0.83 pp`（$p=0.50$）** 与 **`-0.074 pp`**，且无一满足多数群、少数群与 $\operatorname{CVaR}_{0.90}$ 同时非劣。
3. **竞争解释**：是优化求解器没找到好自适应码本，还是真实信源分布的偏斜/集中/相关性本身赋予了不规则静态联合码本更强的吸收能力？
4. **判别证据**：见 `fig_r8_diagnostic_mechanism.pdf` 四联图——面板 (a) 完整绘出 $h\in[0, 0.50]$ 连续相变线（$h=0$ 处 `+2.25/+2.80 pp` 到 $h^\star\approx 0.147$ 精确过零反转）；面板 (b) 展示静态 `65,535` 胞腔 HB 与高相关脑电对 `+3.12 pp` 的阶梯压缩；面板 (c) 对比均匀 64 态虚像（`+3.72 pp`）与真实 `PTB-XL` 上 `(1,5)/(2,4)/(3,3)` 静态平台（`~91.9%`）的完全吸收；面板 (d) 揭示分群非劣与混合 $\operatorname{CVaR}_{0.90}$ 安全约束下的真实净空间。
5. **适用边界与下一步决策**：绝不事后改拿 $h=0$（`+2.80 pp`）或高到达率 $p=0.65$（`+2.58 pp`）顶替预注册主点去开封留出集；三项全部按严格机制边界归档，完成第二周期累计导师总报告，并在第九轮（第三周期首轮）全面转向生成式后验采样非单调幻觉几何、时序真实性窗口尺度相变与零反馈接收端决策。

---

## 二、证据地图、主表复算与阶段 5 法医发现（`R8-F01..F08` 透明披露）

| 候选 / 实验 ID | 物理独立源规模（开发集 / 永久封存留出集） | 核心对决指标（`1行 CSV = 1名患者或保护带脑电块`） | 独立复算均值与 `B=10,000` 95% CI | 精确加权符号翻转单侧 $p$ | 最终裁决与机制边界定论 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `#5 / #6`（阶段 3 盲审拦截） | 纯数学复算（零算力消耗） | 软后验残差 `0.28 pp` / `13-bit` 跨表三元完美 Hamming 覆盖码 `2.554% < 4.167%` | 解析严格支配 | 不适用 | **阶段 3 解析淘汰**（`#3` 合并为阶段 4 统一安全审计层） |
| **`EXP-R8-01`**（`PTB-XL` + `Arrhythmia` 随机截止查询拓扑对决 `0+3` 渐进树） | `PTB-XL`：`train=15,023`、`val=1,942` 唯一患者（留出 `1,904` 人封存）；`Arrhythmia`：`train=271`、`val=90`（留出 `91` 封存） | 主点 $h=0.20$ 下 $\Delta_Q = D_{03}^\star - \min(D_{12}^\star, D_{21}^\star)$（附 $h\in[0,0.5]$ 相变曲线） | `Clinical8`：**`-0.7338 pp`**（`[-0.9336, -0.5314]`）；`Modular4x2`：**`-0.9838 pp`**（`[-1.2663, -0.6970]`） | `0.99999999999986`（MESI `1.0`） | **`DENIED_KEEP_PERMANENTLY_SEALED`**：实证揭示任务偏斜将临界危险率从 `0.2792` 压至 **`0.147`**（$h=0$ 胜 `+2.25/+2.80 pp`，$h\ge 0.20$ 反转） |
| **`EXP-R8-02`**（`UCI Arrhythmia #5` + `EEG #264` 1-bit 到达反馈对决 `65,535` 胞腔 HB） | `Arrhythmia`：`train=271`、`val=90`（留出 `91` 封存）；`EEG`：`train=433`、`val=144` 保护带块（留出 `144` 封存） | $K=2, p=0.50$ 下 $\Delta_{\mathrm{FB}} = R_{\mathrm{HB}}^\star(3) - R_{\mathrm{FB}}^\star(2+1)$（附实测 `DIII` 与 `L=4,8,16` 精度扫描） | `ECG 数学`：**`+0.8333 pp`**（`[-1.9444, +3.6111]`）；`EEG K=2`：**`+0.3472 pp`**（`[-2.2569, +3.1250]`） | `ECG`：**`0.5000`**（MESI `0.9006`） | **`DENIED_KEEP_PERMANENTLY_SEALED`**：`65,535` 胞腔 HB 在训练集反胜 `-1.66 pp`；验证集 69/90 平局、打乱反馈 `-0.42 pp` 未退化，`L=8/16` 转负 `-0.28/-1.11 pp` |
| **`EXP-R8-03`**（`PTB-XL` 6-bit 分层分诊零头部预测对决四种静态重分配） | `PTB-XL`：`train=15,023`、`val=1,942` 唯一患者（留出 `1,904` 人封存） | $\Delta_{\mathrm{CSI}} = \min_b R_{\mathrm{static},b} - R_{\mathrm{ZH}}$（对决 `(0,6),(1,5),(2,4),(3,3)`） | `SensorTrack`：**`-0.0745 pp`**（`[-0.1588, +0.0125]`，Holm 下界 `-0.1700 pp`） | `0.998852`（MESI `1.0`） | **`DENIED_KEEP_PERMANENTLY_SEALED`**：临床后验集中使均衡静态 `(2,4)`/`(3,3)` 严格压制 `(1,5)` 零头部上界（修正认证区间 `[-0.311, -0.225] pp`） |

### 薄弱点与阶段 5 独立法医审计登记事项（`R8-F01..F08`）
1. **优化证书与强基线精细修正（`R8-F01..F03`）**：① `EXP-R8-03` 原 HiGHS 选址未显式强制零相对 MIP 间隙，致 $V_4, V_8$ 被微幅低估 $2.32\times 10^{-7}$ 与 $9.69\times 10^{-9}$；独立审计通过精确整数对偶证书消除全部间隙，并构造出严格更优的 `(1,5)/(2,4)/(3,3)` 静态训练码表，将零头部相对于静态编码的认证负区间进一步收紧至 **`[-0.3106, -0.2253] pp`**（冻结零头部两个预测分支实际坍缩为同一静态 `(1,5)` 映射）；② `EXP-R8-01` 中 `Interactive_FRF_1_1_1` 仅搜索前 20+1 对粗中心，独立审计保持其译码树不变仅优化发送端首位期望分支选择即将训练/验证风险再降 `0.124 / 0.107 pp`。
2. **安全前沿与工程门禁改进（`R8-F04..F08`）**：① `EXP-R8-02` 全协议池安全 LP（面板 d 表面 `+1.25 pp`）实际把 `100%` 权重分给了碰巧低损的 `Feedback_ShuffledArrival` 负对照——剔除负对照后，真实反馈与连续阈值静态码 `2:1` 混合的安全增益仅为 **`+0.28 pp`**（`R8-F06`）；② `EXP-R8-02` 不应将验证集冻结经验差标为优化认证区间（训练精确优化差为 `-1.66 pp`，`R8-F05`）；③ 后续轮次确认门禁须校验嵌套冻结字典形状、补齐伴随模型码本全量落盘、将前置淘汰置于验证集评估之前并建立跨实验共享划分全局单锁（`R8-F04, F07, F08`）。

---

## 三、数据覆盖边界、6.0 GPU 小时周期滚动复盘、复现命令与第九轮进展

- **数据覆盖与物理独立性边界**：① `PhysioNet PTB-XL v1.0.3` 按 `patient_id` 收束为 `18,869` 名唯一患者（跨折患者交集 `0`；验证集 `1,942/1,942` 人工复核标志为真；披露 `groupby.first()` 辅助列非空回填细节）；② `UCI Arrhythmia #5` 按 279 维完整特征哈希确认 `452` 条唯一记录且 90 项连续毫伏导联列零缺失（披露公开源无医院病案号主键）；③ `UCI EEG #264` 实测 `train` 与 `val` 间存在 `275` 采样（**`2.148 s >= 2.0 s`**）空白保护带，如实披露来自单次连续采集会话，仅作块级伴随压力诊断。跨八轮 22 套外部公开数据集中 **21 套确认留出集保持 `100% SEALED_NOT_RUN`**。
- **6.0 GPU 小时周期滚动复盘（总指令第六节强制节点）**：第八轮三项精确整数规划与子集动态规划实验全部在 CPU 上完成（`EXP-R8-01` `9,298.6s` + `EXP-R8-02` `112.4s` + `EXP-R8-03` `8.6s`，合计 **`0.000` GPU 小时**）。第一、二周期（R1–R8）在 6.0 GPU 小时滚动窗口内累计消耗 **`5.061 / 6.00` GPU 小时**（R1 `0.22h` + R2 `0.00h` + R3 `1.68h` + R4 `1.15h` + R5 `0.16h` + R6 `0.001h` + R7 `1.850h` [含 `1.335h` 显存分块调试] + R8 `0.000h`），窗口剩余 **`0.939` GPU 小时**，完全运行在已授权配额内；根分区 `/` 新增写入 `0 MB`。
- **可复现命令（仓库根目录相对路径）**：
  ```bash
  python3 scripts/prepare_and_verify_r8_datasets.py
  python3 experiments/exp_r8_01_deadline_query_topology/run_exp_r8_01.py --mode dev
  python3 experiments/exp_r8_02_einthoven_feedback_hb/run_exp_r8_02.py --mode dev
  python3 experiments/exp_r8_03_hierarchical_zero_header_csi/run_exp_r8_03.py --mode dev
  python3 scripts/plot_r8_diagnostic.py
  ```
- **下轮（第九轮 —— 第三周期首轮全面发散）正在执行的任务**：
  1. `R9-A..D-PROPOSE`：4 间全新 `xhigh` 盲室已交卷（16 项提案共 `2,635` 行，`cmd_exec=0`）；
  2. `R9-S2-DEDUP-LIT`：已完成跨九轮 117 项提案去重、5 篇 2026 年最新全文 PDF 精读（`arXiv:2610.34697, 2604.16796, 2609.08611, 2612.11440, 2605.19283`）与 3 套全新外部公开集（`UCI Beijing Multi-Site Air-Quality #501`、`AI4I 2020 #601`、`Appliances Energy #374`）直连核验；
  3. `R9-S3-BLIND-REVIEW`：独立 `xhigh` 匿名反方盲审正在后台运行，聚焦审判**精确校准生成式后验采样的率失真非单调性（$\Delta R=v^\top D v$ vs 最优分布保持传输耦合）**、**时序真实性窗口尺度相变（$w_c\approx n\beta q$）**、**感知约束下多链路共现同观测生成反转**及**预测式接收机突发丢包缓冲反转**。

---

## 四、本轮文献检索与公开数据源完整 URL 清单（`literature-search-arxiv` / `openalex` 合规披露）

- **全文 PDF 精读与经典先例核查论文 URL**：
  1. Sagtani & Garg, *The Compression Tax* (2026-12): https://arxiv.org/abs/2612.24159
  2. Ergen, *Finite-Bit Predictive Capacity for Sequential Models* (2026-12): https://arxiv.org/abs/2612.19128
  3. Halimi Razlighi et al., *Semantic-Aware Task Clustering* (2026-11): https://arxiv.org/abs/2607.21426
  4. Wang, Guan, Deng & Xiong, *Interaction-Aware SemCom* (2026-10): https://arxiv.org/abs/2610.29299
  5. Zheng, Deng, Lin & Fang, *VDIB-JSCC* (2026-10): https://arxiv.org/abs/2610.16328
  6. McDowell et al., *Significance-Driven SemCom* (2026-08): https://arxiv.org/abs/2608.28441
  7. Şener, Kramer, Shamai, Böhnke & Xu, *Polar Coded Quantization for DSC* (2026-04): https://arxiv.org/abs/2604.18335
  8. Zhan et al., *Proactive Importance-Ordered UEP* (2026-04): https://arxiv.org/abs/2604.00595
  9. Khosravirad, Alkhateeb & van de Voorde, *Generative Decompression* (2026-02): https://arxiv.org/abs/2602.03505
  10. Wei, Mary & Dupraz, *Indirect Wyner-Ziv* (2025-07): https://arxiv.org/abs/2507.17432
  11. Şener, Kramer, Shamai & Xu, *Dithered Wyner-Ziv Quantization* (IEEE ISIT 2025): https://arxiv.org/abs/2506.13162
  12. Timo, Oechtering & Wigger (IEEE TIT 2011): https://doi.org/10.1109/tit.2011.2158472 ; Liu & Ling (IEEE TCOMM 2018): https://doi.org/10.1109/tcomm.2018.2832618 ; Permuter & Weissman (IEEE TIT 2011): https://doi.org/10.1109/tit.2011.2145510 ; Doshi, Shah, Médard & Effros (IEEE TIT 2010): https://doi.org/10.1109/tit.2010.2050835
- **本轮实测与核查公开数据源官方 URL**：
  - `PhysioNet PTB-XL v1.0.3` (CC-BY-4.0): https://physionet.org/content/ptb-xl/1.0.3/
  - `UCI Cardiac Arrhythmia #5` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/5/arrhythmia
  - `UCI EEG Eye State #264` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/264/eeg+eye+state
  - 阶段 2 备选公开源：`UCI Bike Sharing #275` ( https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset )、`NOAA NHC HURDAT2` ( https://www.nhc.noaa.gov/data/ )。
