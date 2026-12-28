# Research Lead Status & Unified Review Entry (`STATUS.md`)

## 评审入口（实例 C · 统一审阅与复算索引）

- **实例与任务标识**：实例 `C` ｜任务 `semcom-research-lead` ｜工作树目录名 `var-comm-semcom-lead-20261227` ｜本地与远端分支 `explore/semcom-lead-20261227`
- **已完成并审计轮次**：**R1–R28（共 28 轮，完整覆盖第 1–7 大循环及全部 7 份四轮导师比较报告）**
- **当前在研阶段**：**R29（第 8 循环第 1 轮：全面发散与双盲筛选）**——`R29-A..D`（`16` 项洁净室提案）、`R29-DEDUP`（`7` 篇近两年 arXiv 全文核验）与 `R29-REV`（`agy-codex --effort xhigh` 盲审，放行 `Blind-5` 语音流式自条件与 `Blind-3` 前向-反馈相关信道协议）已完成，即将启动阶段四低成本验证。
- **累计算力消耗与统计窗口**：
  - 已完结统计窗口（R1–R28）：**`1.5007 / 6.00` A800 GPU 小时（`90.04 / 360` GPU 分钟，配额余量 `75.0%`）**（第 7 循环 R25–R28 共耗 `40.49` GPU 分钟；第 28 轮 `R28-C1` 外部监管计费 `99.0417 s` = `1.651` GPU 分钟，`R28-C2/C3` 与全部审查/审计均为 `0.0` GPU 分钟）。
- **独立确认集（Holdout）隔离状态**：原有 **`18` 组独立锁定确认集严格保持 `0 / 18` 零开启**；`R28` 新增官方外部库 `ALOI-VIEW` 之 `ALOI-CONFIRM`（`100` 对象 × `72` 视角）在 `S1` 硬停期间未发现任何启封或窥视证据（须在独立保管核验前继续封存），`800` 个预留对象物理未解压；`LibriSpeech dev-other` `5` 名预留说话人物理零字节未下载；`CIFAR-100` 预留 `5,000` 张测试图与 `COCO2017` 预留 `128` 张图模型评估数均为 `0`。
- **远端发布状态**：遵循实例 C 脱敏白名单快进规则（方案 A，不改写本地原始历史）：`R1–R27` 已同步至远端同名分支 `refs/heads/explore/semcom-lead-20261227`（已核验基线 `94375f4fc4788f2d5f9734249c004affaa15f72f`），`R28`（含 `KILL_STOP_RESOURCE_BREACH` 审计与第 7 次导师报告）正随本轮闭环快进发布。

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
| **第 28 轮（周期 7·R4）** | **[第 7 次四轮导师报告 (R25–R28)](rounds/R28/summary/ADVISOR_REPORT_R25_R28_zh.md)** ｜ [R28 摘要](rounds/R28/summary/R28_summary_zh.md) | [fig_R28](rounds/R28/summary/fig_R28_most_explanatory.png) | [R28-REV 审查](rounds/R28/reviews/R28_adversarial_review.md) ｜ [S2 修正案](rounds/R28/reviews/R28_S2_amendment_codex.md) ｜ [R28-C1 审计 (`xhigh`)](rounds/R28/reviews/R28_audit_C1_codex.md) | [R28-C1 报告](experiments/R28-C1_aloi_phaseb_dinov2/PILOT_REPORT.md) ｜ [sha256_ledger.json](experiments/R28-C1_aloi_phaseb_dinov2/sha256_ledger.json) ｜ [aloi_custodian](rounds/R28/manifests/prepare_r28_c1_aloi_custodian.py) |
| **第 29 轮（周期 8·R1）** | *在研中（全面发散与低成本首验）* | *待生成* | *`R29-REV` 已完成（放行 `Blind-5` 语音自条件与 `Blind-3` 相关反馈协议）* | *待本轮同步后启动阶段四实验* |

- **跨轮数据集台账**：[DATASETS.csv](DATASETS.csv)

---

### 二、当前最强候选主线全景对比（开发集 vs 独立确认集严格分离）

| 排名与方向（层级） | 开发集与独立样本单位 | 同预算强基线对照 | 经审计核定的收益区间（开发集） | 关键失败案例与适用边界 | 独立确认状态 |
|---|---|---|---|---|---|
| **1. 高阶三阶矩丢包感知与互补-冗余拮抗律**（L2 × `DINOv2-wReg-B`；`R22 → R24-C1 → R25-C1-S3A → R26-C1-P1FIX → R28-C1`） | **开发集**：`COIL-100` `100` 物理对象 × `72` 视角（5 种子；独立单位 = 物理对象）；**外部库准备**：官方 `ALOI-VIEW` `100` `CALIB` / `100` `CONFIRM` | 同 1/2 阶矩六统计量贝叶斯、条件打乱（消除 `>= 128.9%`）、`+1` 块交织、全 `INT8` 等比特编码、解析 `RS(3,1)` | `COIL-100` `M1` 上 `feature_avg` `5/5` 种子过线（$\kappa_3=+0.690$，`w=0.23`，`Full−Six = +2.68×10⁻³`）；中度退化 `L1–L3` 全 `4` 类接收机 `5/5` 过线；有序拆解 `M1` 降幅 `-0.5910` = `28.83%` 刚性相位 + `34.02%` 相对视角对齐 + `37.15%` 子集标定（交互 `-0.1908`, 95% CI `[-0.2528, -0.0871]`） | **失败与未验证边界**：强几何融合 `common_pose` 压低 $\kappa_3=+0.157 < 0.224$（`0/5` 过线）；合作 `RS(3,1)` 仅作不含跨相机协作开销的解析上界（反超 `+0.059..+0.165`）；**`R28-C1` 在 `ALOI-VIEW` 上因 `S1` 超时（`85.08 s / 99.04 s > 60 s`）与预处理等价性失配（`0.9881 < 0.995`）硬停，外部迁移尚未验证** | **未完成外部确认**（`ALOI-CONFIRM` 未见窥视证据，须在独立保管核验与修复 `7` 项 P0 工程隐患前保持封存；`18/18` 历史确认集零开启） |
| **2. 冻结 `EnCodec-24kHz` + `Whisper` 低码率语音语义通信与自回归时序机理**（L1+L2；`R20 → R21 → R27-P1 → R29-P1`） | **开发集**：`LibriSpeech dev-clean` `8+16` 说话人 + `dev-other` `8+20` 说话人（独立单位 = 说话人） | 原生贪心 RVQ（0 额外比特）、全深束搜索 `J4`、恒定 `Const-4cb`、零比特缓存重置、等码率非自回归 CTC | `R20` 零额外比特双深度期望搜索在 `16/16` 说话人同时提升 `1.5/3.0 kbps`（`+0.392 / +0.379 dB SI-SDR`）；`R27-P1` 以 `0.0` 复算误差确立定律 27（均散增强丢包在 `19–20/20` 说话人上单调胜长突发 `-1.53..-2.95 pp` 且证伪自由包伤害） | **失败边界**：`R20` 纯欧氏 `P2` 未降 `Whisper WER`（`+0.402 pp` CI 跨零）且 `B=16` 开销 `12.25×`；`R27-P1` 突发反超假说反号证伪归档，因果机制待 `R29-P1` 冻结编码器前缀注入实验直接检验 | **未开启确认集**（`16` 名 `dev-clean` 确认说话人及 `5` 名 `dev-other` 预留说话人物理 `0` 触碰） |
| **3. 冻结 `VAR-d16` 轨迹分岔与软信道贝叶斯接收机**（L1；`R25-P1`；并列 L2 理论储备 `R29-P2` 相关反馈协议与 `R12` `BFCL-V3`） | **开发集**：去重 `COCO2017 val2017` `16` 拟合 + `64` 评估原图（独立单位 = 原始照片） | `Hard-Channel`、`Soft-LLR-Erase-Mean`、`RS(36,32)_SoftFallback`、硬判决 `RS(36,32)/(36,30)`（均 `432` 比特 BPSK-AWGN） | `Joint-Bayes-MMSE` 稳健小幅胜 `Hard-Channel`（LPIPS `+0.0021..+0.0064`, PSNR `+0.06..+0.20 dB`，三档 95% CI 全 `>0`）与 `RS(36,32)_SoftFallback`（LPIPS `+0.0049..+0.0051`）；定律 25 揭示 `0.001` nat KL 诱发 `175×–365×` 正交轨迹分岔却几乎不毁真图 LPIPS 与 `Qwen2-VL` 接地 | **失败边界**：`S2/S3` 未过原溢出/擦除门禁（维持 `KILL_STOP-S2`）；`R28-C2` 因缺乏实测软输入短码库基准资格被 `R28-REV` 暂缓（0 GPU） | **未开启确认集**（`128` 张预留 `COCO` 确认图严格 `0` 评估） |

---

### 三、近期归档负结果与工程止损记录（防重复踩坑）

- **R28-C1（`DINOv2` 外部 `ALOI-VIEW` Phase-B 迁移首战）**：经 `--effort xhigh` 法医审计（[R28_audit_C1_codex.md](rounds/R28/reviews/R28_audit_C1_codex.md)）维持 **`INVALID_OR_KILL_STOP` / `KILL_STOP_RESOURCE_BREACH`**——`S1` 未分项启动导入耗时 `66.90 s` 直接突破 `60.0 s` 红线（进程内 `85.08 s` / 外部监管 `99.04 s`），且黑色补边图像预处理-精度等价性 `0.9881 < 0.995` 失败；`ALOI-CONFIRM` 未发现窥视迹象但独立物理隔离与原始追加回执不可变性尚未获认证；同步提前暴露 `7` 项潜在 P0 工程隐患，须全部整改并获全新立项授权后方可再启。
- **R27-P1（冻结 `EnCodec + Whisper` 突发 vs 均散增强层丢包反转 · `LibriSpeech dev-other`）**：经 `--effort xhigh` 审计（[R27_audit_P1_codex.md](rounds/R27/reviews/R27_audit_P1_codex.md)）维持 **`KILL_STOP-S2`** 并归档（`1,949` 项全量复算误差 `0.0`）——均散丢包在 `19–20/20` 说话人上反号击败突发（`-1.53..-2.95 pp`）且留二检验全部保号，自由包伤害被证伪（`-4.85..-6.27 pp`）。
- **R26-P1（相关多播下非线性专家分工 · `CIFAR-100`）**：经审计（[R26_audit_P1_codex.md](rounds/R26/reviews/R26_audit_P1_codex.md)）维持 **`KILL_STOP-S2_GENERALIST_DOMINATED`** 并归档——未知单域 OOD 路由税 `0/4` 全败，静态异构代理 `Hybrid-ABGG` 在 `20/24` 格胜因果自适应。
- **R24-C2（3D 体素导航渗流 · `Moving AI Warframe`）**：经审计（[R24_audit_C2_codex.md](rounds/R24/reviews/R24_audit_C2_codex.md)）维持 **`KILL_STOP-SCIENTIFIC`**——静态渗流 `H1` 全面败于 `H0` 与 `H_greedy`。

---

### 四、在研进度（R29 · 第 8 循环第 1 轮）
- `R29-A..D` 洁净室发散、`R29-DEDUP` 去重与 `7` 篇近两年 arXiv 全文核验、以及 `R29-REV` 双盲审查（`agy-codex --effort xhigh`）均已完成；将在 R28 远端同步核验后立即执行 `R29-P1`（流式自回归语音接收机短时中断后语言学自条件持续性，`<= 15` GPU-min）与 `R29-P2`（前向-反馈相关擦除信道内容排序与协议边界，纯 CPU `0` GPU-min）。
