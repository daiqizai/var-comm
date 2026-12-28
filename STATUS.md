# Research Lead Status & Unified Review Entry (`STATUS.md`)

## 评审入口（实例 C · 统一审阅与复算索引）

- **实例与任务标识**：实例 `C` ｜任务 `semcom-research-lead` ｜工作树目录名 `var-comm-semcom-lead-20261227` ｜本地分支 `explore/semcom-lead-20261227`
- **已完成并审计轮次**：**R1–R27（共 27 轮，涵盖第 1–6 大循环及第 7 循环前 3 轮）**
- **当前在研阶段**：**R28（第 7 循环第 4 轮：集中挑战前三轮及前序领跑幸存者 + 交付第 7 次四轮导师比较报告）**——正在编制 `R28` 幸存者挑战案卷并由 `agy-codex --effort xhigh` 执行反方审查 `R28-REV`。
- **累计算力消耗与统计窗口**：
  - 已完结统计窗口（R1–R27）：**`1.4732 / 6.00` A800 GPU 小时（`88.39` GPU 分钟，配额余量 `75.4%`）**（第 27 轮 `R27-P1` 含全部 6 次尝试共耗 `11.63` GPU 分钟，`R27-AUDIT-P1` 跨模型只读审计 `0.0` GPU 分钟）。
- **独立确认集（Holdout）隔离状态**：原有 **`18` 组独立锁定确认集严格保持 `0 / 18` 零开启**；`CIFAR-100` 预留 `5,000` 张测试图与 `COCO2017` 预留 `128` 张图模型评估数均为 `0`（R26 审计指出 `CIFAR-100` 单一 `test` 包曾于内存切分时读取哈希，已如实降级登记并在 R27 起升级为脚本外物理未下载隔离：`LibriSpeech dev-other` `5` 名预留说话人物理零字节未下载）。
- **远端发布状态**：本分支（`explore/semcom-lead-20261227`）采用方案 A 零历史改写白名单脱敏快照发布，完整覆盖 R1–R27（含六份周期导师报告、R25–R27 摘要与可公开复算表），不含内部队列、私有指令、运行日志、原始样本、模型权重或私人服务器路径；后续每轮结项均按白名单增量快进同步。

### 一、周期导师报告与核心轮次导航（纯相对路径）

| 阶段 / 轮次 | 核心报告（摘要 / 导师比较报告） | 代表性可视化图 | 跨模型审计 / 反方审查 | 关键代码与可公开结果表 |
|---|---|---|---|---|
| **第 1–4 轮（周期 1）** | [第 1 次四轮导师报告 (R1–R4)](rounds/R4/summary/ADVISOR_REPORT_R1_R4_zh.md) ｜ [R4 摘要](rounds/R4/summary/R4_summary_zh.md) | [fig_R4](rounds/R4/summary/fig_R4_most_explanatory.png) | [R4 独立审计](rounds/R4/reviews/R4_independent_audit.md) | [R4-C1](experiments/R4-C1_credible_disagreement_hardened/REPORT.md) ｜ [R4-C3](experiments/R4-C3_reward_curvature_speculation/REPORT.md) |
| **第 5–8 轮（周期 2）** | [第 2 次四轮导师报告 (R5–R8)](rounds/R8/summary/ADVISOR_REPORT_R5_R8_zh.md) ｜ [R8 摘要](rounds/R8/summary/R8_summary_zh.md) | [fig_R8](rounds/R8/summary/fig_R8_most_explanatory.png) | [R8 独立审计](rounds/R8/reviews/R8_independent_audit.md) | [R6-P1](experiments/R6-P1_stereo_phase_coherence/REPORT.md) ｜ [R8-C1](experiments/R8-C1_free_ack_continuous_nonrefinability/REPORT.md) |
| **第 9–12 轮（周期 3）** | [第 3 次四轮导师报告 (R9–R12)](rounds/R12/summary/ADVISOR_REPORT_R9_R12_zh.md) ｜ [R12 摘要](rounds/R12/summary/R12_summary_zh.md) | [fig_R12](rounds/R12/summary/fig_R12_most_explanatory.png) | [R12 独立审计](rounds/R12/reviews/R12_independent_audit.md) | [R12-C1 BFCL](experiments/R12-C1_bfcl_execution_coding/REPORT.md) |
| **第 13–16 轮（周期 4）** | [第 4 次四轮导师报告 (R13–R16)](rounds/R16/summary/ADVISOR_REPORT_R13_R16_zh.md) ｜ [R16 摘要](rounds/R16/summary/R16_summary_zh.md) | [fig_R16](rounds/R16/summary/fig_R16_most_explanatory.png) | [R16 独立审计](rounds/R16/reviews/R16_independent_audit.md) | [R14-P3](experiments/R14-P3_procrustes_telemetry/REPORT.md) ｜ [R16-C1](experiments/R16-C1_stateful_vq_challenge/REPORT.md) |
| **第 17–20 轮（周期 5）** | [第 5 次四轮导师报告 (R17–R20)](rounds/R20/summary/ADVISOR_REPORT_R17_R20_zh.md) ｜ [R20 摘要](rounds/R20/summary/R20_summary_zh.md) | [fig_R20](rounds/R20/summary/fig_R20_most_explanatory.png) | [R20 独立审计](rounds/R20/reviews/R20_independent_audit.md) | [run_r20_c1_pilot.py](experiments/R20-C1_rvq_better_search/run_r20_c1_pilot.py) ｜ [pilot_per_speaker.csv](experiments/R20-C1_rvq_better_search/pilot_per_speaker.csv) |
| **第 21–24 轮（周期 6）** | [第 6 次四轮导师报告 (R21–R24)](rounds/R24/summary/ADVISOR_REPORT_R21_R24_zh.md) ｜ [R24 摘要](rounds/R24/summary/R24_summary_zh.md) | [fig_R24](rounds/R24/summary/fig_R24_most_explanatory.png) | [R24-C1 审计](rounds/R24/reviews/R24_audit_C1_codex.md) ｜ [R24-C2 审计](rounds/R24/reviews/R24_audit_C2_codex.md) | [R24-C1](experiments/R24-C1_dinov2_law22/PILOT_REPORT.md) ｜ [R24-C2](experiments/R24-C2_3d_percolation_warframe/PILOT_REPORT.md) |
| **第 25 轮（周期 7·R1）** | [R25 摘要](rounds/R25/summary/R25_summary_zh.md) | [fig_R25](rounds/R25/summary/fig_R25_most_explanatory.png) | [R25-P1 审计](rounds/R25/reviews/R25_audit_P1_codex.md) ｜ [R25-C1-S3A 审计](rounds/R25/reviews/R25_audit_C1_S3A_codex.md) | [R25-P1](experiments/R25-P1_var_causal_spillover/PILOT_REPORT.md) ｜ [R25-C1-S3A](experiments/R25-C1_dinov2_stage3a_factorial/PILOT_REPORT.md) |
| **第 26 轮（周期 7·R2）** | [R26 摘要](rounds/R26/summary/R26_summary_zh.md) | [fig_R26](rounds/R26/summary/fig_R26_most_explanatory.png) | [R26-P1 审计](rounds/R26/reviews/R26_audit_P1_codex.md) ｜ [R26-C1-P1FIX 审计](rounds/R26/reviews/R26_audit_C1_P1FIX_codex.md) | [R26-P1](experiments/R26-P1_team_specialist_multicast/PILOT_REPORT.md) ｜ [R26-C1-P1FIX](experiments/R26-C1_dinov2_s3a_p1fix/PILOT_REPORT.md) |
| **第 27 轮（周期 7·R3）** | [R27 摘要](rounds/R27/summary/R27_summary_zh.md) | [fig_R27](rounds/R27/summary/fig_R27_most_explanatory.png) | [R27-REV 双盲审查](rounds/R27/reviews/R27_adversarial_review.md) ｜ [R27-P1 审计 (`xhigh`)](rounds/R27/reviews/R27_audit_P1_codex.md) | [R27-P1 报告](experiments/R27-P1_speech_burst_inversion/PILOT_REPORT.md) ｜ [summary_tables.csv](experiments/R27-P1_speech_burst_inversion/summary_tables.csv) |
| **第 28 轮（周期 7·R4）** | *在研中（幸存者挑战 + 第 7 次四轮导师报告）* | *待生成* | *`R28-REV`（`--effort xhigh`）准备派发* | *待审查授权后执行* |

- **跨轮数据集台账**：[DATASETS.csv](DATASETS.csv)

---

### 二、当前最强候选主线全景对比（开发集 vs 独立确认集严格分离）

| 排名与方向（层级） | 开发集与独立样本单位 | 同预算强基线对照 | 经审计核定的收益区间（开发集） | 关键失败案例与适用边界 | 独立确认状态 |
|---|---|---|---|---|---|
| **1. 高阶三阶矩丢包感知与互补-冗余拮抗律**（L2 × `DINOv2-wReg-B`；`R22 → R24-C1 → R25-C1-S3A → R26-C1-P1FIX`） | **开发集**：`COIL-100` `100` 物理对象 × `72` 视角（5 随机种子；独立单位 = 物理对象） | 同 1/2 阶矩六统计量贝叶斯、条件打乱（消除 `>= 128.9%`）、`+1` 块交织、全 `INT8` 等比特编码、互联 `RS(3,1)` | `M1` 上 `feature_avg` `5/5` 种子过线（$\kappa_3=+0.690$，统一选 `w=0.23`，`Full−Six = +2.68×10⁻³`）；中度退化 `L1–L3` 全 `4` 类接收机 `5/5` 过线；有序拆解 `M1` 降幅 `-0.5910` = `28.83%` 刚性相位 + `34.02%` 相对视角对齐 + `37.15%` 子集标定（交互 `-0.1908`, 95% CI `[-0.2528, -0.0871]`） | **失败边界**：强几何融合 `common_pose` 压低 $\kappa_3=+0.157 < 0.224$（`0/5` 过线）；若传感器可互联，等码率 `RS(3,1)` 解析上界反超 `+0.059..+0.165`（不含跨相机协作开销）；仅适用于分布式无互联+强单块实时截止物理域 | **未开启确认集**（待补齐 R26 审计两项文档限定后，拟于外部非 `COIL` 库 `ALOI-VIEW` 执行独立 Phase-B 确认） |
| **2. 冻结 `EnCodec-24kHz` 零比特信道自适应 RVQ 搜索与瞬态动力学**（L1+L2；`R20 → R21 → R27-P1`） | **开发集**：`LibriSpeech dev-clean` `8+16` 说话人 + `dev-other` `8+20` 说话人（独立单位 = 说话人） | 原生贪心 RVQ（0 额外比特）、全深束搜索 `J4`、恒定 `Const-4cb`、清零 LSTM 态 | `R20` 零额外比特双深度期望搜索在 `16/16` 说话人同时提升 `1.5/3.0 kbps`（`+0.392 / +0.379 dB SI-SDR`）；`R27-P1` 在 `dev-other` 上以 `0.0` 复算误差确立定律 27（均散增强丢包在 `19–20/20` 说话人上单调胜长突发 `-1.53..-2.95 pp` 且证伪自由包伤害） | **失败边界**：`R20` 纯欧氏 `P2` 未降 `Whisper WER`（`+0.402 pp` CI 跨零）且 `B=16` 开销 `12.25×`；`R27-P1` 原突发反超假说反号证伪并归档（`R27` 因果机制与 `S4` 缓解均未确立） | **未开启确认集**（`16` 名 `dev-clean` 确认说话人及 `5` 名 `dev-other` 预留说话人物理 `0` 触碰） |
| **3. 冻结 `VAR-d16` 轨迹分岔与软信道贝叶斯先验接收机**（L1；`R25-P1`；并列储备 `R12` 在线 `BFCL-V3`） | **开发集**：去重 `COCO2017 val2017` `16` 拟合 + `64` 评估原图（独立单位 = 原始照片） | `Hard-Channel`、`Soft-LLR-Erase-Mean`、`RS(36,32)_SoftFallback`、硬判决 `RS(36,32)/(36,30)`（均严格 `432` 比特 BPSK-AWGN） | `Joint-Bayes-MMSE` 稳健小幅击败 `Hard-Channel`（LPIPS `+0.0021..+0.0064`, PSNR `+0.06..+0.20 dB`，三档 95% CI 全 `>0`）与 `RS(36,32)_SoftFallback`（LPIPS `+0.0049..+0.0051`）；揭示定律 25（`0.001` nat 远端 KL 触发 `175×–365×` 正交轨迹分岔却近乎守恒真图 LPIPS 与 `Qwen2-VL` 类别接地） | **失败边界**：`S2/S3` 均未过原有害溢出/擦除优胜门禁（维持 `KILL_STOP-S2`）；对硬 `RS` 的大额表面优势主要源于译码失败全尺度清零悬崖，且尚未与现代软输入短码 `LDPC/Polar` 正面对决 | **未开启确认集**（`128` 张预留 `COCO` 确认图严格 `0` 评估） |

---

### 三、近期归档负结果与关键纠偏记录（防重复踩坑）

- **R27-P1（冻结 `EnCodec + Whisper` 突发 vs 均散增强层丢包反转 · `LibriSpeech dev-other`）**：经 `--effort xhigh` 跨模型审计（[R27_audit_P1_codex.md](rounds/R27/reviews/R27_audit_P1_codex.md)）维持 **`KILL_STOP-S2`** 并归档（`1,949` 项全量复算误差 `0.0`）——均散丢包在 `19–20/20` 说话人上反号击败突发（`-1.53` 至 `-2.95 pp`）且全部留二说话人/语句检验保号，自由包伤害亦被证伪（`-4.85..-6.27 pp`）；正式撤回因果机制主张并如实记录阶段超时/保留显存越界与 `9` 处表内 `0.01 pp` 舍入笔误。
- **R26-P1（相关多播下非线性专家分工 · `CIFAR-100`）**：经跨模型审计（[R26_audit_P1_codex.md](rounds/R26/reviews/R26_audit_P1_codex.md)）维持 **`KILL_STOP-S2_GENERALIST_DOMINATED`** 并归档——已知双任务（协议 M）紧算力档 `20K/60K` 虽相对同构基线成立（`+2.82 / +3.52 pp`），但未知单域（协议 U）因 OOD 路由税 `0/4` 全败（`-2.22..-3.99 pp`），且零自适应静态异构代理 `Hybrid-ABGG` 在 `20/24` 格反超因果自适应；正式撤回对静态异构部署的普适优势、24/24 软专化胜出（更正 `21/24` 且 `0/24` 过 `+1 pp`）及 `DINOv2` 跨目标注意力机制归因。
- **R24-C2（3D 体素导航渗流 · `Moving AI Warframe`）**：经跨模型审计（[R24_audit_C2_codex.md](rounds/R24/reviews/R24_audit_C2_codex.md)）维持 **`KILL_STOP-SCIENTIFIC`**——静态渗流 `H1`（`81.17%`）全面败于 `H0`（`86.08%`）与解码态增量贪心 `H_greedy`（`88.92%`），且审计揭示 `H_greedy` 全部 `+68` 例净胜 `100%` 来自净空端点保全。

---

### 四、在研进度（R28）
- 第 28 轮（第 7 循环第 4 轮幸存者挑战与第 7 次四轮导师比较报告）已启动：正在编制涵盖 `R28-C1`（`DINOv2` 定律 22/24A 外部 `ALOI-VIEW` 阶段 3B）、`R28-C2`（`VAR-d16` 定律 25 vs `432` 比特软输入短码）与 `R28-C3`（`EnCodec` 定律 20 感知加权搜索 vs `Greedy + RS UEP`）的挑战案卷，由 `agy-codex --effort xhigh --read-only` 执行 `R28-REV` 严苛审查。
