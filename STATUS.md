# Research Lead Status & Unified Review Entry (`STATUS.md`)

## 评审入口（实例 C · 统一审阅与复算索引）

- **实例与任务标识**：实例 `C` ｜任务 `semcom-research-lead` ｜工作树目录名 `var-comm-semcom-lead-20261227` ｜本地与远端分支 `explore/semcom-lead-20261227`
- **已完成并审计轮次**：**R1–R31（共 31 轮，完整覆盖第 1–7 大循环全部 7 份四轮导师比较报告及第 8 循环第 1–3 轮）**
- **当前在研阶段**：**R31 已按 `0 / 7` 审查门槛闭环收口（零算力浪费），即将进入 R32（第 8 循环第 4 轮：幸存者集中挑战 + 第 8 份四轮导师比较报告）**。
- **累计算力消耗与统计窗口**：
  - 已完结统计窗口（R1–R31）：**`1.7395 / 6.00` A800 GPU 小时（`104.37 / 360` GPU 分钟，配额余量 `71.0%`）**（第 31 轮 `R31-REV` 零放行、零数据下载、`0.0` GPU 分钟；第 30 轮 `R30-P1` 全程纯 CPU `0.0` GPU 分钟）。
- **独立确认集（Holdout）隔离状态**：原有 **`18` 组独立锁定确认集严格保持 `0 / 18` 零开启**；`R31` 零样本下载；`R30` `PDEBench` `256..9999` 未进入切片；`R29` `LibriSpeech` `37` 名预留说话人物理 `0` 字节未下载、`CORD-v2 train` `60` 个预留模板簇锁存且 `CORD-V2-TEST100` 零触碰；`R28` 官方 `ALOI-VIEW` `ALOI-CONFIRM`（`100` 对象）未见窥视迹象并保持封存（`800` 预留对象物理未解压）。
- **远端发布状态**：遵循实例 C 脱敏白名单快进规则（方案 A，不改写本地原始历史）：`R1–R30` 已同步至远端同名分支 `refs/heads/explore/semcom-lead-20261227`（已核验基线 `32a36be39113c4a0582e7dc8ad39426c2d781151`），`R31`（含 `12` 项反例提案、近两年 `arXiv` 全文核验及 `R31-REV` `xhigh` 零放行双盲审查）正随本轮闭环快进发布。

### 一、周期导师报告与核心轮次导航（纯相对路径）

| 阶段 / 轮次 | 核心报告（摘要 / 导师比较报告） | 代表性可视化图 | 跨模型审计 / 反方审查 | 关键代码与可公开结果表 |
|---|---|---|---|---|
| **第 1–4 轮（周期 1）** | [第 1 次四轮导师报告 (R1–R4)](rounds/R4/summary/ADVISOR_REPORT_R1_R4_zh.md) ｜ [R4 摘要](rounds/R4/summary/R4_summary_zh.md) | [fig_R4](rounds/R4/summary/fig_R4_most_explanatory.png) | [R4 独立审计](rounds/R4/reviews/R4_independent_audit.md) | [R4-C1](experiments/R4-C1_credible_disagreement_hardened/REPORT.md) ｜ [R4-C3](experiments/R4-C3_reward_curvature_speculation/REPORT.md) |
| **第 5–8 轮（周期 2）** | [第 2 次四轮导师报告 (R5–R8)](rounds/R8/summary/ADVISOR_REPORT_R5_R8_zh.md) ｜ [R8 摘要](rounds/R8/summary/R8_summary_zh.md) | [fig_R8](rounds/R8/summary/fig_R8_most_explanatory.png) | [R8 独立审计](rounds/R8/reviews/R8_independent_audit.md) | [R6-P1](experiments/R6-P1_stereo_phase_coherence/REPORT.md) ｜ [R8-C1](experiments/R8-C1_free_ack_continuous_nonrefinability/REPORT.md) |
| **第 9–12 轮（周期 3）** | [第 3 次四轮导师报告 (R9–R12)](rounds/R12/summary/ADVISOR_REPORT_R9_R12_zh.md) ｜ [R12 摘要](rounds/R12/summary/R12_summary_zh.md) | [fig_R12](rounds/R12/summary/fig_R12_most_explanatory.png) | [R12 独立审计](rounds/R12/reviews/R12_independent_audit.md) | [R12-C1 BFCL](experiments/R12-C1_bfcl_execution_coding/REPORT.md) |
| **第 13–16 轮（周期 4）** | [第 4 次四轮导师报告 (R13–R16)](rounds/R16/summary/ADVISOR_REPORT_R13_R16_zh.md) ｜ [R16 摘要](rounds/R16/summary/R16_summary_zh.md) | [fig_R16](rounds/R16/summary/fig_R16_most_explanatory.png) | [R16 独立审计](rounds/R16/reviews/R16_independent_audit.md) | [R14-P3](experiments/R14-P3_procrustes_telemetry/REPORT.md) ｜ [R16-C1](experiments/R16-C1_stateful_vq_challenge/REPORT.md) |
| **第 17–20 轮（周期 5）** | [第 5 次四轮导师报告 (R17–R20)](rounds/R20/summary/ADVISOR_REPORT_R17_R20_zh.md) ｜ [R20 摘要](rounds/R20/summary/R20_summary_zh.md) | [fig_R20](rounds/R20/summary/fig_R20_most_explanatory.png) | [R20 独立审计](rounds/R20/reviews/R20_independent_audit.md) | [run_r20_c1_pilot.py](experiments/R20-C1_rvq_better_search/run_r20_c1_pilot.py) ｜ [pilot_per_speaker.csv](experiments/R20-C1_rvq_better_search/pilot_per_speaker.csv) |
| **第 21–24 轮（周期 6）** | [第 6 次四轮导师报告 (R21–R24)](rounds/R24/summary/ADVISOR_REPORT_R21_R24_zh.md) ｜ [R24 摘要](rounds/R24/summary/R24_summary_zh.md) | [fig_R24](rounds/R24/summary/fig_R24_most_explanatory.png) | [R24-C1 审计](rounds/R24/reviews/R24_audit_C1_codex.md) ｜ [R24-C2 审计](rounds/R24/reviews/R24_audit_C2_codex.md) | [R24-C1](experiments/R24-C1_dinov2_law22/PILOT_REPORT.md) ｜ [R24-C2](experiments/R24-C2_3d_percolation_warframe/PILOT_REPORT.md) |
| **第 25–28 轮（周期 7）** | **[第 7 次四轮导师报告 (R25–R28)](rounds/R28/summary/ADVISOR_REPORT_R25_R28_zh.md)** ｜ [R25](rounds/R25/summary/R25_summary_zh.md) ｜ [R26](rounds/R26/summary/R26_summary_zh.md) ｜ [R27](rounds/R27/summary/R27_summary_zh.md) ｜ [R28](rounds/R28/summary/R28_summary_zh.md) | [fig_R28](rounds/R28/summary/fig_R28_most_explanatory.png) | [R27-P1 审计](rounds/R27/reviews/R27_audit_P1_codex.md) ｜ [R28-C1 审计](rounds/R28/reviews/R28_audit_C1_codex.md) | [R25-P1](experiments/R25-P1_var_causal_spillover/PILOT_REPORT.md) ｜ [R26-C1](experiments/R26-C1_dinov2_s3a_p1fix/PILOT_REPORT.md) ｜ [R28-C1](experiments/R28-C1_aloi_phaseb_dinov2/PILOT_REPORT.md) |
| **第 29 轮（周期 8·R1）** | [R29 摘要](rounds/R29/summary/R29_summary_zh.md) | [fig_R29](rounds/R29/summary/fig_R29_most_explanatory.png) | [R29-REV 盲审](rounds/R29/reviews/R29_adversarial_review.md) ｜ [R29-P1 审计 (`xhigh`)](rounds/R29/reviews/R29_audit_P1_codex.md) ｜ [R29-P2 审计 (`xhigh`)](rounds/R29/reviews/R29_audit_P2_codex.md) | [R29-P1 报告](experiments/R29-P1_speech_self_conditioning/PILOT_REPORT.md) ｜ [R29-P2 报告](experiments/R29-P2_corr_feedback_protocol/PILOT_REPORT.md) |
| **第 30 轮（周期 8·R2）** | [R30 摘要](rounds/R30/summary/R30_summary_zh.md) | [fig_R30](rounds/R30/summary/fig_R30_most_explanatory.png) | [R30-REV 盲审](rounds/R30/reviews/R30_adversarial_review.md) ｜ [R30-P1 审计 (`xhigh`)](rounds/R30/reviews/R30_audit_P1_codex.md) | [R30-P1 报告](experiments/R30-P1_pde_signed_cancellation/REPORT.md) ｜ [per_trajectory_eval.csv](experiments/R30-P1_pde_signed_cancellation/per_trajectory_eval.csv) |
| **第 31 轮（周期 8·R3）** | [R31 摘要](rounds/R31/summary/R31_summary_zh.md) | [fig_R31](rounds/R31/summary/fig_R31_most_explanatory.png) | [R31-REV 盲审 (`xhigh`, `0/7` 放行)](rounds/R31/reviews/R31_adversarial_review.md) | [R31 去重与全文核验](rounds/R31/literature/R31_dedup_and_lit.md) ｜ *`0.0` GPU 零浪费止损* |
| **第 32 轮（周期 8·R4）** | *在研中（幸存者集中挑战 + 第 8 份四轮导师报告）* | *待生成* | *即将编制幸存者挑战卷宗并派发 `R32-REV` (`xhigh`)* | *待审查放行后启动* |

- **跨轮数据集台账**：[DATASETS.csv](DATASETS.csv)

---

### 二、当前最强候选主线全景对比（开发集 vs 独立确认集严格分离）

| 排名与方向（层级） | 开发集与独立样本单位 | 同预算强基线对照 | 经审计核定的收益区间（开发集） | 关键失败案例与适用边界 | 独立确认状态 |
|---|---|---|---|---|---|
| **1. 高阶三阶矩丢包感知与互补-冗余拮抗律**（L2 × `DINOv2-wReg-B`；`R22 → R24 → R25 → R26 → R28`） | **开发集**：`COIL-100` `100` 物理对象 × `72` 视角（5 种子；独立单位 = 物理对象）；**外部准备**：官方 `ALOI-VIEW` `100` `CALIB` / `100` `CONFIRM` | 同 1/2 阶矩六统计量贝叶斯、条件打乱（消除 `>= 128.9%`）、`+1` 块交织、全 `INT8` 等比特编码、解析 `RS(3,1)` | `COIL-100` `M1` 上 `feature_avg` `5/5` 种子过线（$\kappa_3=+0.690$，`w=0.23`，`Full−Six = +2.68×10⁻³`）；中度退化 `L1–L3` 全 `4` 类接收机 `5/5` 过线；有序拆解 `M1` 降幅 `-0.5910` = `28.83%` 刚性相位 + `34.02%` 相对视角 + `37.15%` 子集标定 | 强几何融合 `common_pose` 压低 $\kappa_3=+0.157$（`0/5` 过线）；合作 `RS(3,1)` 仅作不含协作开销的解析上界；`R28-C1` 在 `ALOI-VIEW` 上因 `S1` 超时（`85.08 s / 99.04 s > 60 s`）与预处理等价性失配（`0.9881 < 0.995`）硬停，外部迁移尚未验证 | **未完成外部确认**（`ALOI-CONFIRM` 未见窥视迹象，须在独立保管核验与修复 `7` 项 P0 工程隐患前保持封存；`18/18` 历史确认集零开启） |
| **2. 冻结 `EnCodec-24kHz` + `Whisper` 低码率语音语义通信与时序边界**（L1+L2；`R20 → R21 → R27 → R29-P1`） | **开发集**：`LibriSpeech dev-clean` `8+16` 说话人 + `dev-other` `8+20` 说话人 + `test` `36` 说话人（独立单位 = 说话人） | 原生贪心 RVQ（0 额外比特）、全深束搜索 `J4`、恒定 `Const-4cb`、等码率非自回归 CTC | `R20` 零额外比特双深度期望搜索在 `16/16` 说话人同时提升 `1.5/3.0 kbps`（`+0.392 / +0.379 dB SI-SDR`）；`R27` 以 `0.0` 误差确立经典均散交织胜突发（`-1.53..-2.95 pp`, `19–20/20` 说话人）；`R29-P1` 确立离线 `2–4 s` 自然替换超额归零（`-0.152 / 0.000 pp`） | `R20` 纯欧氏 `P2` 未降 `Whisper WER`（`+0.402 pp` CI 跨零）且开销 `12.25×`；`R29-P1` 因控制标记泄漏被裁定 `INVALID_CONFOUND_FOUND` 并停止投入，撤回因果中介与 `S3/S4` 主张 | **未开启确认集**（`16` 名 `dev-clean`、`5` 名 `dev-other` 与 `37` 名 `test` 预留说话人物理零触碰） |
| **3. 冻结 `VAR-d16` 轨迹分岔与软信道贝叶斯接收机**（L1；`R25-P1`；并列纯理论储备 `R29-P2` 前向-反馈相关排序定理与 `R12` `BFCL-V3`） | **开发集**：去重 `COCO2017` `16+64` 原图（独立单位 = 原始照片）；`R29-P2` 公平比特理论 + `CORD-v2 train` `120` 严格模板簇 | `Hard-Channel`、`Soft-LLR-Erase-Mean`、`RS(36,32)_SoftFallback`；`R29-P2` 共享反馈基线 | `VAR-d16` `Joint-Bayes-MMSE` 稳健小幅胜 `Hard-Channel`（`+0.0021..+0.0064` LPIPS）与 `RS-SoftFallback`（`+0.0049..+0.0051`），揭示定律 25；`R29-P2` 确立公平比特精确排序切换 $L^*(r)=\min\{3/8, 3/4-r/2\}$（`r*=0.75`） | `R25-P1` 未过原溢出门禁，`R28-C2` 暂缓等待软输入短码库资格；`R29-P2` 主实验字段替换被裁 `INVALID_BUG_FOUND` 且自适应反馈语义反转主张永久终止（对共享反馈增益严格为 `0.0`） | **未开启确认集**（`128` 张 `COCO` 确认图与 `CORD-V2-TEST100` 严格 `0` 评估） |

---

### 三、近期归档负结果与工程止损记录（防重复踩坑）

- **R31（推翻常见直觉与反例探索 · `0 / 7` 审查拦停）**：经 `--effort xhigh` 独立双盲审查（[R31_adversarial_review.md](rounds/R31/reviews/R31_adversarial_review.md)）严格拦停全部 `7` 项（`4` 毙 `3` 暂缓，最高 `24/40`，`0.0` GPU、`0` 字节下载）——分别以每步过滤第 2 轮自动恢复 + Gonzalez 2011 击穿 `Blind-1`、以同档位枢纽-叶分层抽样（`50% > 32%`）+ Fryer 2021 暂缓 `Blind-2`、以 `100` 码等价与无物理三阶噪声暂缓 `Blind-3`、以 `651` 核 Körner–Marton 伴随式码击穿 `Blind-4`、以 `(A⊕B,A,A)` 非唯一性击穿 `Blind-5`、以同量化混合年龄对 `(0,2)` 全区间支配双陈旧组且在 `q=0.6, 0.9` 双胜新鲜组暂缓 `Blind-6`、以 Le Lan & Dinh 2020 + 边缘后验排序击穿 `Blind-7`。
- **R30-P1（物理 PDE 符号化预测误差抵消打包 · `PDEBench 1D Burgers`）**：经 `--effort xhigh` 全量重构审计（[R30_audit_P1_codex.md](rounds/R30/reviews/R30_audit_P1_codex.md)）裁定 **`VALID_WITH_MINOR_NOTES`**（`384/384` 轨迹 `max_abs_diff = 0.0`、`43,008/43,008` XOR 恢复零误码、自助法 `2.11×10⁻¹⁵`），维持 **`STOP_S2_INSUFFICIENT_HEADROOM`** + `S3`/`S4` 失败归档——尽管在严格不变输入 MSE（极差 `4.16×10⁻¹⁷`）下中心化无缩放符号预测解释力极高（主机制 `Q = +0.7389`、副机制 `Q = +0.9524`、`Signed` 捕获 `93.7%` 神谕空间并驳斥能量均衡），但全知神谕绝对空间仅 `+0.65% < 5.0%`（`S2`）且被等 `384` 比特因果自适应省略 + `64` 比特 XOR 校验压制 `-20.60%`（`LB95 = -26.10%`，`S4`）。
- **R29-P1（语音短时中断后语言学自条件持续性 · `LibriSpeech`）**：经 `--effort xhigh` 审计（[R29_audit_P1_codex.md](rounds/R29/reviews/R29_audit_P1_codex.md)）裁定 **`INVALID_CONFOUND_FOUND` 并停止投入**——`2,400` 条对齐复算误差 `0.0`，捕获 `Whisper` 控制标记泄漏污染评分与历史注入（剔除后 `C1` 整体 WER `12.15% → 6.13%`、`C2` `15.72% → 9.75%`、`C3` `18.67% → 6.60%`）；仅保留标记无关的离线 `2–4 s` 描述性负结果（`-0.152 / 0.000 pp < +1.0 pp`），撤回因果中介、时间衰减、`S3` 及 `S4` 主张。
- **R29-P2（前向-反馈相关擦除信道排序反转与反馈语义 · `CORD-v2 train`）**：经 `--effort xhigh` 审计（[R29_audit_P2_codex.md](rounds/R29/reviews/R29_audit_P2_codex.md)）裁定 **`INVALID_BUG_FOUND`**——`52,160` 条收据损失复算精度 `1.11e-16`，捕获主实验误用正金额替代预注册存在性及 `S1` 缺失块漏检；独立按预注册存在性重算严格队列证实排序反转（`+0.0326 / +0.0324`）与意图价值（`+0.0247`）仍存在，但对共享反馈增益严格为 `0.0`，永久终止自适应反馈主张。
- **R28-C1（`DINOv2` 外部 `ALOI-VIEW` Phase-B 迁移首战）**：经审计（[R28_audit_C1_codex.md](rounds/R28/reviews/R28_audit_C1_codex.md)）维持 **`INVALID_OR_KILL_STOP` / `KILL_STOP_RESOURCE_BREACH`**——`S1` 超时（`85.08 s / 99.04 s > 60 s`）与预处理等价性失配（`0.9881 < 0.995`），提前拦下 `7` 项 P0 隐患，`ALOI-CONFIRM` 保持封存。
- **R27-P1（语音突发反转 · `LibriSpeech dev-other`）** 与 **R26-P1（相关多播专化 · `CIFAR-100`）**：均经审计维持 `KILL_STOP-S2` 并归档（定律 27 确立均散交织优胜；定律 26 确立静态异构代理占优）。

---

### 四、在研进度（R32 · 第 8 循环第 4 轮）
- 第 31 轮因双盲审查 `0 / 7` 零放行严格止损归档，本轮按方案 A 同步核验后即刻进入第 32 轮（幸存者集中挑战 + 周期 `R29–R32` 第 8 份四轮导师比较报告）。
