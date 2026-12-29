# 第 42 轮组会摘要（第 11 循环第 2 轮收官：跨学科机制迁移、`R42-P1` 实证与独立法医审计）

> **R42-P1 最终裁决为 `KILL_FAIL_PREREG_GATES`。独立审计确认存在基线优化混杂，科学有效性评级为 `INVALID_CONFOUND_FOUND`。**
>
> 在 UCI MSNBC.com 的 12,000 条独立留出序列上，预注册实验的全部模型、逐样本结果、配对统计及干预结果均得到独立复核。P 和 T 的准确率分别为 90.483% 和 90.700%，超过预注册 B2/B3（88.008%）及 B6（87.833%）。P 的强制分离干预产生 573 胜、0 负，全部位于反馈擦除且存在刻意联合恢复的事件中，可靠反馈下差异精确为零。
>
> T 的非置换解码表存在目标值缺失，导致可靠反馈下仍有 158 胜、0 负，触发预先冻结的联合 P7 否决条件。T 在主实验中的 580 个擦除获胜事件中，有 77 个在可靠反馈下仍然获胜。仅有 503 个获胜事件依赖于反馈擦除。
>
> 独立审计进一步发现，采用仅由训练集频率构造的更强初始化后，强制分离基线可达到 91.558%（不同反馈分区）和 91.742%（相同反馈分区），五比特单向任务感知 VQ 可达到 94.833%，均超过预注册 P 和 T。这些结果属于事后反例压力测试，不替换原预注册实验结果，也不构成新的独立确认性证据。
>
> 本轮保留均匀源条件下的解析定理，以及冻结 P 策略中刻意联合恢复的干预证据。真实 MSNBC 分布上的结构必要性、相对于充分优化的碰撞规避与五比特单向编码的优越性、专用编码器创新性均未得到建立。P8 否决专用编码器创新性，不据此启动神经网络扩展。

---

## 一、五段式核心复盘（原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界）

1. **原有判断**：本轮（第 11 循环第 2 轮）从通信之外的学科（微分几何、组合优化、代数统计、竞争风险、分布式容错、贝叶斯实验设计、完美哈希）独立提出 10 项带 Python 见证与轻量 CC-BY-4.0 数据的跨学科方案，去重并完成 arXiv 限速文献审计（[R42_dedup_and_lit.md](../literature/R42_dedup_and_lit.md)）后遴选 7 项送审。独立盲审 `R42-REV`（[R42_adversarial_review.md](../reviews/R42_adversarial_review.md)，`gpt-6.3-astra --effort xhigh`）以 **`32/40` 唯一放行 `Blind-7`（`R42-P1`：不可靠 1 比特反向反馈下的主动冲突哈希检索）**进入纯 CPU 证伪实证（其余 `Blind-5` `27/40` 与 `Blind-1` `24/40` 暂缓，`4` 项淘汰，并揪出 `Blind-2` 精确向量先验公式错误）。在先于数据下载 `26` 秒完成本地 `G01` 锁定提交（`736978b20`）后，我们在官方 `UCI MSNBC.com`（`989,818` 条独立行标识、`24k` 训练 / `12k` 验证 / `12k` 一次性留出）上运行单进程单线程实证（`0.0` GPU 分钟、`12.49` CPU 秒、`283.2 MiB` 峰值 `VmHWM`），并交付独立法医审计 `R42-AUDIT`（[R42_audit_P1_codex.md](../reviews/R42_audit_P1_codex.md)）全量复核。
2. **意外现象（经 `R42-AUDIT` 逐单元零误差复算验证：`252,000 / 252,000` 单元格 0 偏差）**：
   - **现象 A（预注册主表全部精确复现，但 `T` 在 `P7` 暴露非置换解码行缺失）**：在 `12,000` 条留出序列上，注册版 `P`（`90.483%`）与 `T`（`90.700%`）分别超出注册版 `B2/B3`（`88.008%`）`+2.475 / +2.692 pp`（`p <= 1.11×10⁻⁴⁶`）、超出注册版 `B6`（`87.833%`）`+2.650 / +2.867 pp`（`p <= 3.67×10⁻²¹`）；`P` 的强制分离干预实现 `573 W / 0 L`（`+4.775 pp`，`100%` 位于擦除期刻意联合恢复），且在 `P7` 可靠反馈下精确归零（`0/0`）。然而无约束 `T` 在 `s=1` 的第 `3–6` 查询行省略了自身目标值（如 `q=3` 缺失 `3`、在 `q=3` 下占比 `44.03%`），导致 `T vs T^-` 在可靠反馈下仍留有 **`158 W / 0 L`（`+1.317 pp`，`p = 5.47×10⁻⁴⁸`）**，其中 `77` 个与主实验 `580` 个擦除获胜事件重叠，真正依赖反馈擦除的仅 **`503` 胜（`+4.192 pp`）**，直接触发预先锁定的联合 `P7` 否决。
   - **现象 B（事后训练集频率初始化压力测试彻底逆转竞争排序）**：`MSNBC` 真实点击流高度偏态（`M_32 = 99.18%`，5 比特单向神谕上界 `99.59%` 高于交互上界 `98.66%`）。`R42-AUDIT` 仅利用 `24,000` 条训练集频率构造贪心联合覆盖初始化（同等 6 轮交替迭代、同等 5 比特字母表、零额外接收端信息），将 5 比特单向任务感知 VQ **`B6` 从 `87.833%` 推升至 `94.833%`（`11,380/12,000`）**，反杀注册 `P` **`+4.350 pp`**（`p = 1.49×10⁻⁵¹`）、反杀注册 `T` **`+4.133 pp`**（`p = 1.37×10⁻⁴⁷`），甚至反杀同等对称初始化的更强 `T`（`91.850%`）达 **`+2.983 pp`**（`p = 8.11×10⁻³⁴`）；更强冲突规避 `B3` 亦达 `91.558%`（不同划分）与 `91.742%`（同划分），与更强 `T`（`91.850%`，`73/60`，`p = 0.298`）无显著差异。
   - **现象 C（`Ref-XOR` 修正与 `P8` 否决）**：独立审计修正 `REPORT.md` 摘要对 `Ref-XOR` 的夸大——零拟合 `Ref-XOR`（`88.775%`）相对 `B2` 仅高 `+0.767 pp`（`1,090/998`，`p = 0.0464`），`Ref-XOR+B8` 高 `+1.092 pp`（`p = 0.00405`），均未达 `1/56 = 1.786 pp` 门槛；同时无约束 `T` 显著胜于置换 `P`（`54/28`，`p = 0.0054`），`P8` 正式否决专用编码器创新性。
3. **竞争解释**：在真实高度偏态的稀疏历史分布上，注册版 `B6` 与 `B3` 败给 `P/T` 的主导原因并非“主动冲突哈希不可替代”，而是**均匀/随机初始化把偏态任务 VQ 与冲突规避困在了差 `3.7–7.0 pp` 的局部极值**；一旦提供匹配偏态结构的训练集频率初始化，纯单向 5 比特任务 VQ（无需反向反馈链路）反超全部 5 比特交互方案。
4. **判别证据**：完整盲审与数学复算见 [R42_adversarial_review.md](../reviews/R42_adversarial_review.md)，完整原始结果、逐样本表与修正案见 [REPORT.md](../../../experiments/R42-P1_msnbc_deliberate_collisions/REPORT.md) 与 [AUDIT_AMENDMENT.md](../../../experiments/R42-P1_msnbc_deliberate_collisions/AUDIT_AMENDMENT.md)，法医全量复算与压力测试反例见 [R42_audit_P1_codex.md](../reviews/R42_audit_P1_codex.md)，核心四联可视化见 [fig_R42_most_explanatory.png](fig_R42_most_explanatory.png)。
5. **适用边界与处置**：严格执行 **`KILL_FAIL_PREREG_GATES / INVALID_CONFOUND_FOUND`**；仅保留均匀源解析定理（`11/14 vs 43/56 vs 3/4`）与冻结 `P` 策略干预证据（`573/0`，`P7` 精确 `0/0`），永久标注 `MSNBC-R42-HOLDOUT12K` 为已消耗历史证据（`824,190` 条未扫描序列保持封存），不启动神经网络扩展。

---

## 二、本轮审查与实证总表、资源消耗及实例 C 切换点（R43 新分工启动）

| 模块 / 候选 | 审查与审计结论 | 关键数值（留出集 `N=12,000`） | 处置 |
|---|---|---|---|
| **`R42-REV`（7 项盲审）** | `1 ADVANCE` (`Blind-7 32/40`)、`2 DEFER` (`Blind-5 27/40`, `Blind-1 24/40`)、`4 KILL` | `Blind-2` 发现 `4.14 pp` 先验与 11M-DP 错误；`Blind-5` 锐界完好 | 按旧协议执行 `R42-P1` |
| **`R42-P1` 注册运行** | `P1–P6 & P9 PASS`；**联合 `P7 KILL`**（`T` 留 `158/0`）；**`P8 KILL`**（`T > P`） | `P=90.483%`, `T=90.700%`, `B2/B3=88.008%`, `B6=87.833%`, `P vs P^- = 573/0` | `KILL_FAIL_PREREG_GATES` |
| **`R42-AUDIT` 事后压力测试** | 数值复现 `PASS_EXACT`（`0` 偏差）；**基线充分性 `FAIL`（`INVALID_CONFOUND_FOUND`）** | 更强 `B6 = 94.833%`、更强 `B3 = 91.742%`、更强 `T = 91.850%` | 保留均匀定理与 `P` 干预，归档本线 |

- **本轮实际资源消耗**：**`0.0` A800 GPU 分钟**；成功单进程实证耗 `12.49` CPU 秒、进程 `VmHWM` `283.2 MiB`（注：不含首次序列化报错尝试与独立报告写作）；全窗口累计保持 **`1.9664 / 6.00` A800 GPU 小时（`117.98 / 360` GPU 分钟，剩余 `67.2%`）**；原有 `18/18` 历史确认集、`ALOI-CONFIRM`、`StatsBomb WC-2022`、`R36` 留出集、`iBims-1 sealed59` 与 `MSNBC` `824,190` 条未扫描序列 100% 封存。
- **实例 C 新分工切换点（下轮起生效：`R43`）**：本轮按原协议完成审计与方案 A 同步后，立即生效实例 C 深度专攻分工（**约 80% 主攻 `DINOv2` 三视角高阶丢包与多视角融合，约 20% 辅攻 `VAR` 软接收**；停止每轮随机跨领域发散与固定盲审）。已在 `QUEUE.json` 排队 **R43（新分工第一轮）**：复算 `experiments/R26-C1_dinov2_s3a_p1fix/` 全部对象级工具表（区分原归一化指标、原始 nat 与任务准确率）、完成**强子集融合接收端对照**（校准集逐子集冻结选 `feature_avg` vs `common_pose`、视角对 `{110,101,011}`、FP32 vs 真实序列化 INT8、双权重 `w=0.23` 与分档 `0.16` 核查），并推导验证三阶有限差分 $K$ 与切换区间的可证伪理论预测。

---

## 三、原始证据与复算入口（纯相对路径）

- 盲审与文献：[R42_dedup_and_lit.md](../literature/R42_dedup_and_lit.md) ｜ [R42_adversarial_review.md](../reviews/R42_adversarial_review.md)
- 预注册与脚本：[PREREGISTRATION.md](../../../experiments/R42-P1_msnbc_deliberate_collisions/PREREGISTRATION.md) ｜ [env_lock.txt](../../../experiments/R42-P1_msnbc_deliberate_collisions/env_lock.txt) ｜ [run_r42_p1.py](../../../experiments/R42-P1_msnbc_deliberate_collisions/run_r42_p1.py)
- 实证结果、修正案与独立审计：[REPORT.md](../../../experiments/R42-P1_msnbc_deliberate_collisions/REPORT.md) ｜ [AUDIT_AMENDMENT.md](../../../experiments/R42-P1_msnbc_deliberate_collisions/AUDIT_AMENDMENT.md) ｜ [R42_audit_P1_codex.md](../reviews/R42_audit_P1_codex.md) ｜ [final_results.json](../../../experiments/R42-P1_msnbc_deliberate_collisions/final_results.json) ｜ [per_unit_holdout.csv](../../../experiments/R42-P1_msnbc_deliberate_collisions/per_unit_holdout.csv)
- 绘图脚本与成品图：[plot_r42_figure.py](plot_r42_figure.py) ｜ [fig_R42_most_explanatory.png](fig_R42_most_explanatory.png) ｜ [fig_R42_most_explanatory.pdf](fig_R42_most_explanatory.pdf)
- 复算验证命令：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B experiments/R42-P1_msnbc_deliberate_collisions/run_r42_p1.py --stage self_test`
