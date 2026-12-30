# 第 55 轮中文组会摘要（`R55-CONFIRM`：全新未见物理对象盲验一次性成功并获独立 `xhigh` 零误差复算通过）

- **轮次与阶段**：实例 `C` ｜总第 `R55` 轮（授权 `C-R53-VERIFY-01` 第 2 轮 · 唯一一次盲验与独立只读复算）
- **决策分类**：**继续深入（进入第 56 轮收官论文包；不再追加任何 GPU 实验）**
- **算力与配额**：本轮唯一盲验实耗 **`1.7257` A800 GPU 分钟**（评估脚本计时 `103.54 s`，峰值显存 `2.372 GiB`，远低于 `25.0` 分钟单次硬上限）；独立审计 `0.0` GPU 分钟。旧 6.00 GPU 小时窗口（R1–R53）原样封账 `359.9268 / 360.0000`；一次性增补授权 `C-R53-VERIFY-01` 累计 **`17.5874 / 60.0000` GPU 分钟**（**剩余 `42.4126` GPU 分钟**）。
- **独立审计与代码版本**：独立只读审计 `R55-AUDIT-CONFIRM`（`agy-codex --read-only --effort xhigh`, `11m45s`, `0.0` GPU 分钟，[R55_audit_confirm_codex.md](../reviews/R55_audit_confirm_codex.md)）裁定 **`PASS_WITH_AMENDMENTS`**——**`0` 项 `P0` 缺陷**，零导入独立复算 `19,509,100` 个冻结位图决策位、`8,000` 个派生逐对象效用、`5` 份 CSV 共 `5,793` 个数值单元格及报告 `1,050` 个表格条目，全部 **`max_abs_err = 0.0`**；`6` 项科学表述修订（`P1-01..P1-06`）与 `9` 项统计精度标注（`P2`）已逐条落入 [REPORT.md](../../../experiments/R55-CONFIRM_aloi_bifurc_blind/REPORT.md) 与 [AUDIT_AMENDMENT.md](../../../experiments/R55-CONFIRM_aloi_bifurc_blind/AUDIT_AMENDMENT.md)。开封前远端锁定提交为 `f83a949b6a1f01ab2c479b8628a441f300d09810`。

---

## 一、原有判断、意外现象、竞争解释、判别证据与适用边界

### 1. 原有判断（开封前已锁定的预测）
基于 `COIL-100` 训练与 `ALOI-CALIB`（`ranks 1..100`）严格内点冻结的温度和 `H=16` 精确位图，我们预注册了 `Holm-2` 主检验家族（`LearnedAttn_COIL − QualityGate_COIL` 在各自 DEV 冻结中点 `w_mid_dev` 上的 `Δ(Full − Six)`）：预测双骨干均显著大于零且超过预注册最小有意义效应（主骨干 `VGGT-DINOv2-L` `MME = +0.00100 nat`，复现骨干 `DINOv2-wReg-B` `MME = +0.00050 nat`），同时 4 项次级机制预测（`M1 ΔK > 0`, `M2 Δwidth > 0`, `M3 Δw_mid < 0`, `M4 Δ(Full − Static) > 0`）均按预期方向成立。

### 2. 盲验核心证据（`ALOI-BIFURC-CONFIRM`，`ranks 201..300`，`N = 100` 全新物理对象，零重拟合）
- **联合主终点裁决：`BOTH_BACKBONES_CONFIRMED`**（两项均在 `95%` 与 Bonferroni `97.5%` 置信区间下界同时超过各自 MME）：
  - **`E1`（主骨干 `VGGT-DINOv2-L`）**：**`+0.002348` nat**（`95% CI [+0.001619, +0.003098]`，Bonferroni `97.5% CI [+0.001516, +0.003206]`，`Holm-2` 单侧 `p = 2/100001 = 2.00e-5`，`75/100` 对象为正，DEV 预测 `+0.002674`）→ **`CONFIRMED`**。
  - **`E2`（同队列复现骨干 `DINOv2-wReg-B`）**：**`+0.002007` nat**（`95% CI [+0.000882, +0.003167]`，Bonferroni `97.5% CI [+0.000726, +0.003326]`，`Holm-2` 单侧 `p = 37/100001 = 3.70e-4`，`61/100` 对象为正，DEV 预测 `+0.001334`）→ **`CONFIRMED`**。（注：双骨干评测同一 `100` 对象队列，逐对象配对相关 `r = 0.4535`，属共享队列跨骨干配对复现。）
- **次级机制诊断（`M1–M4`，按骨干内 `Holm-4` 校正）：`8 / 8` 全部通过**：
  - `VGGT-L`：`ΔK = +0.5840*`（`4.0e-5`）、`Δwidth = +0.0313*`（`1.0e-4`, `20000/20000` 有效）、`Δw_mid = -0.1360*`（`1.0e-4`）、`Δ(F−St) = +0.01081*`（`9.0e-5`）。
  - `DINOv2-B`：`ΔK = +0.4742*`（`5.8e-4`）、`Δwidth = +0.0553*`（`2.0e-4`, `19999/20000` 有效）、`Δw_mid = -0.1900*`（`2.0e-4`）、`Δ(F−St) = +0.01493*`（`0.00817`）。
- **公平同权重（表 A）与实际代价/应力（表 B）**：
  - 在同权重 **`w = 0.20`** 上，仅 `LearnedAttn_COIL` 在双骨干同时以严格正区间击败事后最佳固定策略 `BestFixedEval*`（`VGGT-L: +5.21 [+2.28, +8.22] mnat`，`D/Full = 99.86%`；`DINOv2-B: +7.71 [+2.84, +13.03] mnat`，`D/Full = 98.98%`）。
  - 在 `w_mid_dev` 上，`LearnedAttn_COIL` 的 `6-bit D = N_1 − N_2` 保留 **`96.57% / 96.61%`** 完整收益，在 `c = 1 mnat/bit` 计费下 `1b`（双骨干 CI 为正）、`6b D` 与 `9b Full` 均保持正净收益点估计（`+11.21 / +5.79 / +3.21` 与 `+9.62 / +4.26 / +1.62 mnat`），且在 `1-bit BSC ε = 0.20` 与 `Markov ρ_stay = 0.90`（平均驻留仅 `10` 块）下探索性条件 95% CI 仍严格为正。

### 3. 意外现象与必须直面的最强反例（严格按审计 `P1-01..P1-06` 校准）
1. **盲验队列上 `DINOv2-B` 三视角识别率未保持近似相等（`P1-06`）**：DEV 上近似接近（`Acc3: 23.71%` vs `24.33%`，`u3: 1.278` vs `1.253`），但在全新 `ALOI-BIFURC-CONFIRM` 上 `LearnedAttn_COIL` 泛化大幅领先（`Acc3: 24.92%` vs `14.48%`，探索性配对差 `+10.44 [+3.56, +17.54] pp`；`u3: 0.969` vs `0.744`，`Δu3 = +0.225 [-0.153, +0.612]` 跨零）。因此“三视角性能相近”的经验前提仅在 DEV `DINOv2-B` 与解析定理（`iso-u3` 偏导）下成立，盲验上 `LearnedAttn_COIL` 是**识别泛化与高阶适配双优**。
2. **对象级负向尾部分布（`P1-01`）**：`25/100`（VGGT-L）与 `39/100`（DINOv2-B）对象上出现 `LA − QG < 0`（双骨干同负 `14` 个）。这并非全是 `LA u3 < 0` 所致：`VGGT-L` 中 `7/25`、`DINOv2-B` 中 `16/39` 的对象满足 `LA u3 >= 0`（如 `oid = 893`：`LA u3 = +0.335`, `LA(F−6) = +1.86 mnat > 0`，仅因 `QG(F−6) = +8.39 mnat` 更大而呈负差）。
3. **权重漂移与表 A `w = 0.34` 的反转（`P1-04`, `P1-06`）**：`DINOv2-B QualityGate_COIL` 的盲验切换中点由 DEV `0.3334` 右漂至 `0.3900`，导致 `w = 0.34` 落于其 DEV 切换带 `[0.3019, 0.3650]` 内、却落于盲验切换带 `[0.3699, 0.4102]` 外；并且 `QualityGate_COIL` 零噪 `Full − Static(dev)` 区间本就跨零（在所有测试应力条件下均未确立显著正增益，而非证明相对零噪显著恶化，`P1-05`）。

### 4. 判别证据：为什么盲验结果不是单纯的识别尺度效应？
- **精确代数恒等式与零次齐次宽度（`P1-02`, `P1-03`）**：对 `pair = 110`（辅助掩码 `001`, `a = u[1]`），`K = 3 u1 - 3 u2 + u3 = u1 · κ3` 严格成立（即使 `u[3] != u[5]`），从而 `W = w_O - w_E = K / (8 u[1]) = κ3 / 8` 对正尺度缩放 `u -> α u` 严格不变。描述性对数分解表明，在 `DINOv2-B` 盲验 `K_LA / K_QG = 4.343×` 中，**尺度无关宽度比 `W_LA / W_QG = 2.373×` 占对数比 `58.8%`**（尺度比 `1.830×` 占 `41.2%`），且 `M2 Δwidth` 在双骨干均以 `p_Holm4 <= 2.0e-4` 盲验通过。
- **事后单调性反例（`QualityGate_COIL` vs `Frozen_FA`，`P1-04`）**：在盲验中，二者单视角效用 `u1` 近似相等（差 `<= 2.68e-8`），`QualityGate_COIL` 在双骨干均显著提升了 `u3`（`+60% / +44%`）与 `Acc3`，却令 `K` 与尺度归一化宽度 `W` 同时缩水 `-65% / -41%`，在各自 DEV 中点上 `Full − Six` 反而远低于 `Frozen_FA`（但在统一权重 `w = 0.34` 上因 `Frozen_FA` 退回静态而发生顺序反转）。这直接否定了“三视角越强则高阶适配必然越大”的朴素单调直觉。

### 5. 数据覆盖与封存边界
- **本次消耗**：`ALOI-BIFURC-CONFIRM`（`ranks 201..300`, `N = 100` 对象，`7,200` 视角）一次性锁已永久落锁（`1/1`），不再重跑或回溯调参。
- **未覆盖域**：仅覆盖室内转盘闭集 `100` 类物体识别与 `L2` 光学退化；未覆盖室外自然场景、开集干扰项、非转盘多机基线或任意未测试神经架构。
- **继续封存队列**：旧 `ALOI-CONFIRM`（`ranks 101..200`, `0/1`）、`COCO` 确认集（`0/128`）及 `18/18` 历史确认集继续 100% 封存（详见 `DATASETS.csv`）。

---

## 二、最有解释力的一张图与复算入口

![R55 Blind Confirmation Summary](fig_R55_most_explanatory.png)

- **核心图与脚本**：[fig_R55_most_explanatory.png](fig_R55_most_explanatory.png) / [fig_R55_most_explanatory.pdf](fig_R55_most_explanatory.pdf)（生成脚本：[plot_r55_figure.py](plot_r55_figure.py)）
- **原始结果与审计路径**：[REPORT.md](../../../experiments/R55-CONFIRM_aloi_bifurc_blind/REPORT.md) ｜ [AUDIT_AMENDMENT.md](../../../experiments/R55-CONFIRM_aloi_bifurc_blind/AUDIT_AMENDMENT.md) ｜ [summary.json](../../../experiments/R55-CONFIRM_aloi_bifurc_blind/summary.json) ｜ [table_a_common_weight.csv](../../../experiments/R55-CONFIRM_aloi_bifurc_blind/table_a_common_weight.csv) ｜ [table_b_dev_midpoint.csv](../../../experiments/R55-CONFIRM_aloi_bifurc_blind/table_b_dev_midpoint.csv) ｜ [R55_audit_confirm_codex.md](../reviews/R55_audit_confirm_codex.md)
- **只读复图命令（严禁重跑 `eval_confirm_blind.py --cohort confirm_201_300`）**：
  ```bash
  python3 -I -B rounds/R55/summary/plot_r55_figure.py
  ```

---

## 三、下一步（第 56 轮 · 纯 CPU `0.0` GPU 分钟论文交付收官）
本轮推送并核验远端 SHA 后，立即进入 **第 56 轮（`R56-PAPER`，`0.0` GPU 分钟）**：基于已完成的 2026-12-30 最新文献全文核验，产出**中文导师决策报告**、**英文论文提纲与摘要**、**主张–证据追溯矩阵与最强反例清单**、**四联核心论文总图与复算脚本**，经独立 `xhigh` 一致性审计 `R56-AUDIT-PAPER` 通过并完成最终方案 A 推送后，**停止追加实验**并向导师/用户汇报最终去留结论与下一步决策选项。
