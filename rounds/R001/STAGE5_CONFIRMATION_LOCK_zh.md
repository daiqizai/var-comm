# R001 第五阶段：独立复算与干净留出集一次性冻结确认锁（STAGE5_CONFIRMATION_LOCK_zh.md）

> **冻结锁定时间**：`2026-12-27 23:14 (UTC+8)`（在任何 `holdout_locked/exp1_holdout_manifest.json` 首次加载之前锁定）

---

## 一、第四阶段四项实验的晋级与淘汰裁决（不硬凑赢家）

严格对照 [PREREGISTRATION_zh.md](PREREGISTRATION_zh.md) 的最低有意义改善（MMI）与放弃条件：

| 实验 | 第四阶段开发集结论 | 第五阶段处置 |
| :--- | :--- | :--- |
| **`EXP-1`（SVHN 等后验罕见事实抹除）** | **第一层机制显著成立，第二层简单线性退火未过门槛（缩小主张晋级确认）**：<br>1. 固定精确后验 $L^*$ 且对称交换数字身份后，12 步先验引导生成接收机呈现巨幅负惊奇度斜率 $\hat\beta_S = -1.3001$（`[-1.3226, -1.2786]`），虽然重建 `PSNR`（`14.20 -> 14.52 dB`）与特征感知距离（`0.640 -> 0.586`）优于无先验解码，但将罕见事实尾部召回率 `TailRecall@5%FPR` 从无先验 `Fidelity-ML` 的 `21.12%` 压垮至 **`6.46%`**（暴跌逾 3 倍）。<br>2. **意外核心发现（不可逆吸引域坍缩）**：反方 `Killer-Global-2Weight` 虽能把平均线性斜率修正至 `+0.00010` 并消除 `83.00%` 均方后验偏差，但因生成去噪轨迹已在像素解码前将潜变量不可逆推入常见数字模态（$\gamma_L \approx 0.0044$），**事后双权重校准（`6.24%`）与简单局部 SNR 退火 `Adaptive-True-CSI`（`6.16%`，相对双权重 MSE `-0.010%`）均无法救回已被抹除的罕见事实！** | **唯一解锁 `holdout_confirm` 的方向（缩小主张一次性确认）**：<br>不宣称 `Adaptive-True-CSI` 获胜；在从未触碰的 `9,032` 张 `SVHN` 锁定确认集上一次性确认：<br>(H1a) 等后验未校准 $\beta_S \le -1.0$；<br>(H1b) 感知/PSNR 改善同时伴随不可逆尾部召回坍缩（`Killer-Global-2Weight` 与 `Adaptive-True-CSI` 的 `TailRecall@5%FPR` 仍较 `Fidelity-ML` 低 $\ge 10\text{ pp}$）；<br>(H1c) `Adaptive-True-CSI` 相对 `Killer-Global-2Weight` 的空结果可复现。 |
| **`EXP-2`（SD1.5 渐进接收迟滞）** | 连续潜空间无离散颜色绑定锁定（`D=0%`）；提前深去噪恶化 `LPIPS` `+0.1229`，但反方统一重加噪 `Killer-Fixed-Reset`（`23.07 dB`）与 `Wait-Then-Diff`（`23.55 dB`）全面击败分块 CSI 重置（`20.06 dB`）。 | **按预注册放弃条件归档淘汰**（保留 `dev` 日志复算审计，不消耗留出集）。 |
| **`EXP-3`（ChartQA 特定包 VoI 停止）** | `Adaptive-True-VoI` 显著击败标量规则（`-9.98%`）与打乱链路（`-14.78%`），但相对反方 `Killer-Interval-Dependency` 的 `-6.21%` 风险下降 95% CI 跨零（`[-2.11%, +14.19%]`），且精确比特账本证明小 CSV 表头占 `98%` 比特使无损整表压缩反而小 `13.35%`。 | **判定证据不足 / 缩小适用边界至稠密视觉图表**（保留 `dev` 日志复算审计，不消耗留出集以防偷看调参）。 |
| **`EXP-4`（MultiWOZ 2.2 反事实共损）** | 虽证实 `58.15%` 正交互与 `18.75%` 负交互，但 `99.65%` 对话增量紧凑序列化后 `<128 bits`（中位数 `28 bits`），反方单块紧凑序列化+重复原子提交（`92.61%` F1）碾压分包自适应映射（`75.09%`，差距 `+17.51 pp`）。 | **按预注册放弃条件归档淘汰**（保留 `dev` 日志复算审计，不消耗留出集）。 |

---

## 二、`EXP-1` 干净留出集一次性确认的加密哈希锁

独立确认执行者必须在运行 `--eval_only` 前逐一断言以下 SHA-256 完全一致，严禁重训模型、严禁重拟合校准参数、严禁修改阈值或随机种子：

- **代码文件 SHA-256**：
  - `run_exp1.py`: `44e5e6789253058c9c0057b369f5b2565acacbeccfa391e08acb2f79613a03bb`
  - `backbone.py`: `22a04c977e4dd6fdada3ccda445e120a0afb1a378e299d9e0fc00b7597c0c7c4`
  - `receiver.py`: `5c118ba073738566d3df616b7929caf43360d36b6fd69f02e61a2ad091a00cef`
  - `statistics_exp1.py`: `f1627691683ed7a4c2b9c70d7345391e7789334173aa9b49af5c080c7bb942e9`
- **冻结模型权重与开发集校准参数 SHA-256**：
  - `backbone.pt`: `fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a`
  - `calibration.json`: `7a094ae2a928edc5b0648cbc6c74714652c05e35fbddc991af862a0b543884c9`
- **物理隔离留出集清单 SHA-256**：
  - `exp1_holdout_manifest.json`（`9,032` 张唯一像素 SVHN 图像，与 `backbone_train` 及 `dev_explore` 像素哈希交集 = `0`）：`5374927ebfca121f9b6c15dbc990f2f1fa18e85e5ed2887b6cb98b55ecb10f76`
- **固定随机种子**：`SEED = 41703`（留出集信道抽样派生种子 `SEED + 5 = 41708`，配对 Bootstrap 种子 `SEED + 100 = 41803`，`2,000` 次按图像对重采样）。
