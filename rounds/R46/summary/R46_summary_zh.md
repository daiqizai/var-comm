# 第 46 轮组会中文摘要（实例 C 新分工第 4 轮：`ALOI-CALIB` 全面修复验收、`VAR-d16` 码本几何零 GPU 诊断、两轮去留评估与 `R47` 启封门禁审查）

- **轮次与分工节点**：第 46 轮（2026-12-29，实例 C `semcom-research-lead` 新分工第 4 轮；同步履约**两轮去留检查 R45–R46**）。
- **核心裁决（独立 `R46-AUDIT` `gpt-6.3-astra --read-only --ephemeral --effort xhigh`，耗时 `18m32s`）**：
  - **主线 `R46-C1`（`ALOI-CALIB` P0/P1 修复与全量 R28 门禁验证）**：**`PASS_WITH_AMENDMENTS`**（全部 15/15 账本哈希、两套 4 步监管链、`108,000` 单视角不变式 `0.000e+00`、60 组 L2 原始分数独立 `brentq` 拟合误差 `<= 1.07e-14`、270 行双轴表、3 档三路径分解、80 行 50/50 物体互斥敏感性表及 576,000 槽配对交织轨迹全部零导入复算通过；已出具独立 [`AUDIT_AMENDMENT.md`](../../../experiments/R46-C1_aloi_calib_remediation_lock/AUDIT_AMENDMENT.md) 完成全部 9 项精确修订）。
  - **辅线 `R46-V0`（纯 CPU `VAR-d16` 码本几何与熵诊断，`0.0` GPU 分钟）**：**`PASS_WITH_AMENDMENTS`**（10 尺度熵、35 行精确 Walsh–Hadamard 几何与 21 行 AWGN 全复算通过；已出具 [`AUDIT_AMENDMENT.md`](../../../experiments/R46-V0_var_codebook_geometry_cpu/AUDIT_AMENDMENT.md) 修正跨映射同源配对说明并附审计独立同源复验数据）。
  - **`R47 ALOI-CONFIRM` 启封预审裁决**：**`NO-GO`（继续 100% 物理封存 `ALOI-CONFIRM`）**。审计指出仅凭文字预注册不足以放行不可逆启封，明确列出 16 项行级补丁（含专用确认版防火墙 `open_audit_confirm.c`、原 R28 完整 6 接收机与 7 分支总判决函数、S5 独立磁盘重放与合成夹具可执行验收）。
- **两轮去留裁决（R45–R46）**：**`GO` —— 下轮（第 47 轮）执行 `0.0` GPU 分钟的 `R47-QUAL` 可执行启封前工程与合成夹具全验收**，16 项补丁全数过审并取得新独立 `xhigh` `GO` 签字后，再于第 48 轮一次性启封 `ALOI-CONFIRM` 并交出第 12 次四轮导师比较报告（R45–R48）。
- **算力与留出集隔离**：
  - 本轮 GPU 消耗：`R46-C1` 尝试 0（后处理非合格 `M1/L3` 分母断言失败，已归档诚实计费 `15.0434` GPU 分钟）+ 尝试 1（干净通过 `VALID_SUPERVISED_REMEDIATION`，`14.8198` GPU 分钟 `<= 20.0` 事前上限）= **`29.8631` GPU 分钟（`0.4977` GPU 小时 `<= 36.0` 联合事前上限）**；`R46-V0` 与 `R46-AUDIT` 均 `0.0` GPU 分钟。
  - 全窗口累计（R1–R46，无清零）：**`2.9874 / 6.00` A800 GPU 小时（`179.25 / 360` GPU 分钟，剩余 `50.21%`）**。
  - **`ALOI-CONFIRM`（`100` 物理物体）及全部 `18/18` 历史锁定确认集继续保持 100% 封存（`0` 次触碰）**。

---

## 一、核心科学故事（按“原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界”）

### 1. 原有判断
在 `R45-C1` 因将 `fixed_beta1` 误写为字面 `1.0` 被审计拦截前，我们曾误以为在 `ALOI-CALIB L2` 上“单靠几何对齐几乎无法抑制 $\kappa_3$，几乎全部抑制都来自子集重校准（$B = +0.453$，$R < 0$）”；同时对于辅线 `VAR-d16`，我们尚未直接实测冻结码本是否存在原生二进制索引几何，也不清楚 `Scale 6`（`432 bit`）的边际熵能否支撑零删减短码 FEC。

### 2. 意外现象
1. **修复 `fixed_beta1 = {1: b1, 2: b1, 3: b1}` 后，三路径机制版图彻底翻转**：在 `ALOI-CALIB L2`（唯一合格 S2 档位，`5972/36000 = 0.165889`）上，全部 `108,000` 次单视角效用比对误差降至 **`0.000e+00`**，三路径分解变为：**总抑制 $T = +0.2927\ [+0.1662, +0.4110]$、有序几何对齐 $A = +0.1240\ [+0.0617, +0.2112]$（逆序 $A' = +0.2021\ [+0.1304, +0.2780]$）、有序刚体表示 $R = +0.0645\ [-0.0108, +0.1598]$、有序重校准 $B = +0.1042\ [-0.0353, +0.1866]$、路径交互 $J = B' - B = -0.0943\ [-0.1519, -0.0005]$**，且完全通过零度对照（$T - T_{0D} = +0.2927$，$T - T_{0I} = +0.3049$）与绝对抑制（$|K_{\rm FA1}| - |K_{C1}| = +0.2488$）。
2. **历史原 R28 门禁（`w=0.23`）与新双轴主线（`w=0.20`）在同一批对象上出现尖锐分叉**：原 R28 锁定门禁 `feature_avg (110, w=0.23)` 在 `ALOI-CALIB L2` 上 `Full − Six = 0.00000`（`Gate A FAIL`、`Gate C INT8 F−S = 0`），因为双轴几何律测得其切换区间上限仅 `0.2286 < 0.23`；而 COIL 事前锚定的 `w=0.20` 上，不仅 `feature_avg` 与混合接收机 `FFCFFCC` 均以 `6/6` 通过 `Gate A` 与 `INT8 Gate C`（`strong_rx INT8 F−S = +0.00328 [+0.00278, +0.00370]`），在**真正物体互斥的 4 组 50/50 划分（独立重拟合 $\beta$）**中，`pair = 110, w = 0.20` 更在全部 `8/8` 组合上取得严格为正的 `Full − Static` 与 `Full − Six` 下界（固定 `FFCFFCC` 稳定在 `+0.01025` 至 `+0.01141 nat`）。
3. **纯 CPU 实测证伪冻结 `VAR-d16` 码本原生几何并定位 `Scale 6` 压缩天花板**：冻结 `VAR-d16` 码本原生 `0..4095` 索引的 1-bit 汉明邻域平方距离为 `1.2487`（随机置换解析值 `1.2510` 的 **`99.81%`**，`cos1 = +0.0016`，`z = -1.51`），确实接近随机；但零额外信道比特的静态双射重排（`PCA-tree + 2-opt`）可把 1-bit 失真砍掉 **`18.34%`**、与贝叶斯 `MMSE` 软接收形成**互补增益**（审计独立同源配对确认：`MMSE` 之上额外再降 **`-7.99%` 至 `-17.46%`** 嵌入 MSE）。同时 `Scale 6` 边际熵高达 **`11.8036 b/tok`**（边际冗余仅 **`1.64%` = `7.07 bit`**），定量钉死了“不利用自回归条件先验或不缩减有效载荷，就不可能在 `432` 信道使用内塞进强短码 FEC”。

### 3. 竞争解释与判别证据
- **竞争解释 A（三路径机制跨库完全一致） vs 竞争解释 B（总抑制与对齐显著，但单分量 $R, B$ 把握度不足）**：修正后的 `R46-C1` 判别证据支持 **B**——$T, A, J, |{\rm FA1}|-|C1|, 0_D, 0_I$ 全部过线，但 $R$ 与 $B$ 的 95% CI 均轻微跨零，且 $A - R$（`[-0.025, +0.149]`）与 $A - B$（`[-0.102, +0.225]`）配对区间同样跨零，因此严格归类为 **`SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED`**，绝不夸大为完整三机制已确认。
- **竞争解释 C（`FFCFFCC` 仅靠同物体过拟合凑出收益） vs 竞争解释 D（跨物体稳健，但对视角对 `101` 敏感）**：4 组真正物体互斥 50/50 独立重拟合 $\beta$ 测试在 `110` 上 `8/8` 显著为正（`refit_route` `4/4`、`fixed_FFCFFCC` `4/4`，`even→odd` 仅 `D/Full = 94.02%` 略低于 95%），但诚实暴露 `101` 对在 `last50→first50` 上不仅 `refit_route` 跨零（`[-0.00787, +0.01005]`），连 `fixed_FFCFFCC` 的 `Full−Static`（`[-0.00364, +0.02428]`）与 `Full−Six`（`[-0.00037, +0.00734]`）双下界同时失守——证实跨库收益依赖校准选定的相邻对 `110` 与区间核心权重 `w=0.20`，而非全参数普适。

### 4. 适用边界与工程诚实边界
- **外部交织仍大幅压制单块高阶适配**：`L2` 576,000 槽配对可逆 `+1` 块交织（已计 `1/24` 冲刷损失）在 `INT8` 上取得 **`lambda_lat* = +0.08519 [+0.08229, +0.08827]`**（`INTERLEAVING_SUPPORTED`，约为 1 块 `Full − Six` 的 26 倍），再次印证单块高阶适配的唯一清晰生态位是“非协作分布式相机 + 严格单块低时延”。
- **所有 `R46` 结论均为 `ALOI-CALIB` 内部验证与代码本级诊断**；在完成 `R46-AUDIT` §25 全部 16 项补丁并通过合成夹具可执行验收前，**绝不启封 `ALOI-CONFIRM`**。

---

## 二、最具解释力的一张图与关键证据索引

![Round 46 解释图](fig_R46_most_explanatory.png)

- **图件脚本与矢量版**：[`plot_r46_figure.py`](plot_r46_figure.py) ｜ [`fig_R46_most_explanatory.pdf`](fig_R46_most_explanatory.pdf)（已按 `R46-AUDIT` §16.3–16.4 更新 Panel D 同源配对数值与“Complementary”措辞并经高分辨率视觉核查，零遮挡）。
- **核心代码与原始结果（纯相对路径）**：
  - 主线 `R46-C1`：[`REPORT.md`](../../../experiments/R46-C1_aloi_calib_remediation_lock/REPORT.md) ｜ [**`AUDIT_AMENDMENT.md`**](../../../experiments/R46-C1_aloi_calib_remediation_lock/AUDIT_AMENDMENT.md) ｜ [`PREREGISTRATION_R47_ALOI_CONFIRM.md`](../../../experiments/R46-C1_aloi_calib_remediation_lock/PREREGISTRATION_R47_ALOI_CONFIRM.md) ｜ [`supervisor_r46_c1.py`](../../../experiments/R46-C1_aloi_calib_remediation_lock/supervisor_r46_c1.py) ｜ [`run_r46_c1.py`](../../../experiments/R46-C1_aloi_calib_remediation_lock/run_r46_c1.py) ｜ [`r46_aloi_calib_twoaxis.csv`](../../../experiments/R46-C1_aloi_calib_remediation_lock/r46_aloi_calib_twoaxis.csv) ｜ [`r46_aloi_calib_decomp.csv`](../../../experiments/R46-C1_aloi_calib_remediation_lock/r46_aloi_calib_decomp.csv) ｜ [`r46_aloi_calib_50_50_sensitivity.csv`](../../../experiments/R46-C1_aloi_calib_remediation_lock/r46_aloi_calib_50_50_sensitivity.csv) ｜ [`r46_gate_a_b_c.json`](../../../experiments/R46-C1_aloi_calib_remediation_lock/r46_gate_a_b_c.json) ｜ [`failed_compute_charge.json`](../../../experiments/R46-C1_aloi_calib_remediation_lock/failed_compute_charge.json) ｜ [`sha256_ledger.json`](../../../experiments/R46-C1_aloi_calib_remediation_lock/sha256_ledger.json)
  - 辅线 `R46-V0`：[`REPORT.md`](../../../experiments/R46-V0_var_codebook_geometry_cpu/REPORT.md) ｜ [**`AUDIT_AMENDMENT.md`**](../../../experiments/R46-V0_var_codebook_geometry_cpu/AUDIT_AMENDMENT.md) ｜ [`run_r46_v0.py`](../../../experiments/R46-V0_var_codebook_geometry_cpu/run_r46_v0.py) ｜ [`r46_v0_scale_entropies.csv`](../../../experiments/R46-V0_var_codebook_geometry_cpu/r46_v0_scale_entropies.csv) ｜ [`r46_v0_codebook_bsc_geometry.csv`](../../../experiments/R46-V0_var_codebook_geometry_cpu/r46_v0_codebook_bsc_geometry.csv) ｜ [`r46_v0_awgn_hard_vs_mmse.csv`](../../../experiments/R46-V0_var_codebook_geometry_cpu/r46_v0_awgn_hard_vs_mmse.csv) ｜ [`sha256_ledger.json`](../../../experiments/R46-V0_var_codebook_geometry_cpu/sha256_ledger.json)
  - 独立 `xhigh` 法证审计：[`R46_audit_codex.md`](../reviews/R46_audit_codex.md)

---

## 三、第 47 轮已排入队列的执行任务（`R47-QUAL` · `0.0` GPU 分钟可执行启封前全验收）

1. **逐项落实 `R46-AUDIT` §25 全部 16 项行级补丁**：
   - 编写并编译专用确认版防火墙 `open_audit_confirm.c`（默认拒绝一切非授权路径，严封 `ALOI_CALIB` 与其他全部留出集，仅放行 `ALOI_CONFIRM`、`aloi_confirm_manifest.json`、冻结模型权重与事前哈希绑定的只读 CALIB 参数传输包）；
   - 编写最终确认版 `supervisor_r47_confirm.py`、`run_r47_confirm.py` 与完全独立的磁盘重放器 `replay_r47_confirm.py`（完整覆盖原 R28 6 接收机 × 3 间距 × $H=4,8,16$ + 全部 7 分支 Track 1 判决 + 严格 6 不等式 `T2-P1` + `Δ > 1e-12` 守卫 + 完整 S5 原始分数与可重构 INT8 字节流落盘 + 5 优先级总判决函数 + 事前正式工程修正预算）；
   - 编写并运行全套合成夹具测试套件（`test_r47_synthetic_fixtures.py`），逐一演练阈值边界相等、缺失拟合、分母退化、预处理失配中止、监控 `UNKNOWN`/超时、字节流损坏、未授权路径拦截与残缺导出；
   - 派发独立 `R47-QUAL-AUDIT`（`agy-codex --read-only --ephemeral --effort xhigh`）审查实际可执行代码与合成测试证据；**仅当新审计明确签发 `GO` 后，第 48 轮才执行唯一一次不可逆 `ALOI-CONFIRM` 外部确认并交付第 12 次四轮导师比较报告（R45–R48）**。
