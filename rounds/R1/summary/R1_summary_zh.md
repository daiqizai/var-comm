# 第 1 轮中文组会一页摘要：全面发散、数据取证与四项强基线证伪

- **日期**：2026-12-27 ｜ **分支 / 基准版本**：`explore/semcom-lead-20261227`（基线 `origin/main @ f6bbbabbc`）
- **本轮算力消耗**：累计 **2.95 GPU 分钟**（`0.049` / `6.00` GPU 小时滚动窗口；`R1-P4` GPU1 0.74 分钟，`R1-P3` GPU3 2.21 分钟，`R1-P6` / `R1-P1` 纯 CPU 0 分钟）
- **本轮晋级与留出集状态**：**0 / 4 通过预登记门槛（严格不降标准、不硬凑赢家）**；三大干净独立确认留出集（`CORD-V2-TEST100`、`FUNSD-TE50`、`R1-P3 confirm_seeds 10000..10079`）经独立审计确证 **100% 未触碰**，完整保留供后续轮次使用。

---

## 一、核心科学故事（按「原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界」）

### 1. 原有判断（第 1 轮出发点）
在语义通信中，普遍存在四类看似自然且易于写出漂亮公式的直觉：① 语义互补令牌在相关擦除信道上应“捆绑共生存”（`R1-P4`）；② 接收端先验放大与证据衰减可线性分离，并诱导发端比特分配的倒 U 曲线（`R1-P3`）；③ 真实文档的算术/字段耦合会在不同反馈噪声下触发主动核验查询反转（`R1-P6`）；④ 在固定感知真实性约束下，用最优分配替代后验采样能把稀有事实幻觉削减近半（`R1-P1`）。同时，历史分支长期沿用 `Clean300 / Ext400 / Test500 / Kodak24 / COCO 子集 / DAVIS` 作为评测集。

### 2. 意外现象（本轮推翻直觉的四项硬发现）
1. **历史数据重用远超预期（`R1-E` 逐像素哈希取证）**：`ImageNet-Clean300` 100% 包含于 `Ext400`（300/300）；早期 `calibration48`（48/48）、`selection32`（32/32）、`validation256`（256/256）已全部落入 `Ext400` 与 `Test500`；`Tier12 R3` 与 `R2B` 共享全部 120 张 COCO 测试哈希；`Resized640` 与 `COCO train2017` 重合 117,797 张、与 `OpenImages pos` 重合 48,000/48,000 张。
2. **等码率半码率 MDS 全面击溃无编码语义共生存（`R1-P4`）**：在真实 `FUNSD` 表单（冻结 `DINOv2-wReg-B` + 布局）上，将 4 实体各压至半码率 $R/2$ 再做 `GF(4)` `(4,2)` MDS 保护，64 bit 时成对恢复率达 **73.71%**，反超自适应共生存（**60.79%**）达 **+12.91 个百分点**（95% CI `[-14.83, -10.63]` pp），甚至简单对角复制（**61.99%**）也全码率领先自适应共生存。
3. **倒 U 发端收益是 0–1 评分规则产物，且冻结 `SD1.5` 对局部事实几乎盲视（`R1-P3`）**：实跑 67,200 次 `SD1.5 fp16` 条件去噪评估显示，尽管信道提供了准确标定的对数几率对比（1.50 / 3.01 / 5.01），`SD1.5` 中性读出近乎随机（25–27/60），分离 $\alpha/\beta$ 相对全局温度缩放的 NLL 变化为 **−0.0174%**；在能正确读出证据的训练 MLP 对照上（59/60），0–1 准确率确现倒 U（高 SNR 最高 +15.00 pp），但在**对数损失下单调递增（0 → +0.424 nats）**，且分离 $\alpha/\beta$ 发端策略与单参数温度校准基本打平（48.08% vs 48.01%，差 +0.14%，区间跨零）。
4. **真实收据耦合几乎不产生查询反转，且反事实依赖破坏会放大枢纽幻觉；而最优事实分配的收益由“后验上尾形状”而非残余方差决定（`R1-P6` & `R1-P1`）**：在 97 份真实 `CORD-v2` 收据上，有意义查询反转仅 **4/97（4.12%）** 且全部源于 $e=0$ 并列最优，信道感知 VoI 仅比固定 VoI 省 **0.248%**（`0.00122` 字段/张），**等比特前向 FEC 在全部 $e \in [0, 0.30]$ 上全面胜出**（`0.4613` vs `0.4919`），反事实算术破坏时枢纽核验导致 **5.35%** 新错传播（例：收据 40 正确核验总额后反把税额从 34,500 改错为 3,450）。在 `R1-P1` 上，真实细/联合上下文约束把平均收益压至 **10.74%–13.06%** 与 **0.18%–1.30%**（未过 20% 生存门），却意外揭示了精确边界律 $G=(A-V)/(H-V) \le \frac{\sqrt{V/H}}{1+\sqrt{V/H}}$——**两个条件残余方差完全相等（$V=0.106787$）的信道，擦除信道最优分配收益恰为 `0.00%`，而软噪声信道高达 `47.37%`！**

### 3. 竞争解释与判别证据
| 问题 ID（层次） | 竞争解释（H1 vs H2） | 判别证据与独立复算偏差（`R1-AUDIT`） | 本轮处置 |
|---|---|---|---|
| `R1-P4`（L2 共生存） | H1 语义互补 $\Delta_{AB}>0$ vs H2 几何/等码率 MDS 保护 | FUNSD 等距控制下概率差从 48.32 pp 缩至 8.08 pp；MDS 胜出 +12.91 pp；47,544 行 CSV 复算偏差 `8.88e-16` | **归档**（除非限定禁止跨包编码且码率呈断崖失真） |
| `R1-P3`（L1 先验/证据） | H1 独立 $(\alpha,\beta)$ 可辨识+倒 U vs H2 全局温度校准+0–1 评分效应 | SD1.5 NLL −0.0174%；MLP NLL +12.18% 但发端仅 +0.14% 胜温度校准、对数损失单调；7,200 行 CSV 复算偏差 `1.33e-15`（已纠报告两处第 5 位舍入笔误） | **证据不足 / 暂缓**（若再查需换具备真实局部文字读出能力的模型，不再做通用倒 U 主张） |
| `R1-P6`（L2 主动核验） | H1 信道驱动查询反转 vs H2 固定 VoI / 等比特前向 FEC 占优 | 4/97 并列反转、0.248% 降幅、前向 FEC 全 $e$ 占优、反事实枢纽传播 5.35%；3,420 行 CSV 复算偏差 `5.20e-14` | **归档主假设；保留“反事实依赖破坏导致枢纽错误传播”作反例资产** |
| `R1-P1`（L1 事实分配） | H1 感知约束下最优分配仍大幅减幻觉 vs H2 细/联合上下文约束令收益塌缩 | 实测细上下文 10.74–13.06%（未过 20%）、联合 0.18–1.30%；126 格精确有理数复算误差 `2.56e-11` pp，证实擦除 0% vs 软噪声 47.37% | **缩小主张并转入第 2 轮机制迁移**（放弃一般性“47% 减幻觉”，保留精确边界律与软/硬信道分岔机理） |
| 盲审已淘汰 3 项 | `Cand-1`（文档哈希多重检验）、`Cand-5`（XOR 规则等价于任务意图）、`Cand-7`（块脉冲退化为经典 Markov-Middleton 信道推断） | 盲审报告 [R1_adversarial_review.md](../reviews/R1_adversarial_review.md) | **归档** |

### 4. 适用边界与数据覆盖
- **已覆盖**：全新零重合外部文档数据 `CORD-v2 val100`（CC-BY-4.0，97–100 份收据）、`FUNSD train149`（149 份扫描表单 + 冻结 `DINOv2-wReg-B` 视觉特征）、冻结 `SD1.5 fp16` 67,200 次条件 UNet 评估、126 格精确后验解析网格。
- **未覆盖（及未触碰）**：`CORD-V2-TEST100`、`FUNSD-TE50`、`R1-P3 confirm_seeds` 保持完全锁存；语音/音频、非 DAVIS 多目标跟踪视频、真实端到端 VLM/OCR 图像解码器尚未覆盖——将由第 2 轮接力切入。

---

## 二、本轮最具解释力的总图与原始证据入口

![第 1 轮四项机理实验证伪与边界全景图](fig_R1_most_explanatory.png)

- **总图文件与脚本**：[fig_R1_most_explanatory.pdf](fig_R1_most_explanatory.pdf) ｜ [fig_R1_most_explanatory.png](fig_R1_most_explanatory.png) ｜ [plot_R1_summary.py](plot_R1_summary.py)
- **核心过程与审计文件**：[R1_E_audit.md](../audit/R1_E_audit.md) ｜ [R1_dedup_and_lit.md](../literature/R1_dedup_and_lit.md) ｜ [R1_adversarial_review.md](../reviews/R1_adversarial_review.md) ｜ [R1_experiment_plan.md](../R1_experiment_plan.md) ｜ [R1_independent_audit.md](../reviews/R1_independent_audit.md) ｜ [DATASETS.csv](../../../DATASETS.csv)
- **四项原始代码与逐样本日志**：
  - `R1-P4`: [run_experiment.py](../../../experiments/R1-P4_cosurvival/run_experiment.py) ｜ [per_doc_results.csv](../../../experiments/R1-P4_cosurvival/per_doc_results.csv) ｜ [summary.json](../../../experiments/R1-P4_cosurvival/summary.json) ｜ [REPORT.md](../../../experiments/R1-P4_cosurvival/REPORT.md)
  - `R1-P3`: [run_experiment.py](../../../experiments/R1-P3_prior_evidence/run_experiment.py) ｜ [per_template_results.csv](../../../experiments/R1-P3_prior_evidence/per_template_results.csv) ｜ [summary.json](../../../experiments/R1-P3_prior_evidence/summary.json) ｜ [REPORT.md](../../../experiments/R1-P3_prior_evidence/REPORT.md)
  - `R1-P6`: [run_experiment.py](../../../experiments/R1-P6_active_verif/run_experiment.py) ｜ [per_receipt_results.csv](../../../experiments/R1-P6_active_verif/per_receipt_results.csv) ｜ [summary.json](../../../experiments/R1-P6_active_verif/summary.json) ｜ [REPORT.md](../../../experiments/R1-P6_active_verif/REPORT.md)
  - `R1-P1`: [run_experiment.py](../../../experiments/R1-P1_rdp_factuality/run_experiment.py) ｜ [per_doc_results.csv](../../../experiments/R1-P1_rdp_factuality/per_doc_results.csv) ｜ [summary.json](../../../experiments/R1-P1_rdp_factuality/summary.json) ｜ [REPORT.md](../../../experiments/R1-P1_rdp_factuality/REPORT.md)

---

## 三、第 2 轮已入队任务（优先从通信之外迁移新机制，切换任务与数据类型）

已先写入 [QUEUE.json](../../../QUEUE.json) 并立即启动执行：
- **`R2-A`（推测解码 / 草稿-验证迁移）**：将 LLM 推测解码与测试时算力分配迁移至信道自适应语义通信（强制对标等比特直接传输与前向 FEC）。
- **`R2-B`（认知语用学 RSA / 语音与多目标轨迹平滑迁移）**：引入 `google/speech_commands`（CC-BY-4.0）语音或非 DAVIS 多目标轨迹平滑，避开纯静态图像。
- **`R2-C`（无分布保形预测 / e-值序贯检验迁移）**：在平均可靠性相同的信道变化下改变预测集大小、弃权与序贯停止决策（严禁重复 `R1-P6` VoI 与像素 MSE）。
- **`R2-D`（流式草图 / 因果不变性 / 软-硬信道最优传输界面）**：基于第 1 轮唯一意外强定理（等方差擦除 0% vs 软噪声 47.37%），探索通信之外的流式草图与软信道感知-事实耦合机制。
- **`R2-DATA`（新外部公开数据源引入）**：并行拉取并做哈希零交集核验至少一个全新非图像/跨域数据源（优先 `google/speech_commands` `CC-BY-4.0` 或 `SROIE`）。
