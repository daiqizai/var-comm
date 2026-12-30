# 第 54 轮科研摘要（实例 C 独立验证预锁轮 · `R54-LOCK` 经 `R54-AUDIT-GO-v7` 获独立 `xhigh` **`GO`** 放行）

- **轮次与状态**：第 54 轮（新一次性授权 **`C-R53-VERIFY-01`** 启动首轮 · 预注册锁定、DEV 冻结、满规模真机预演与独立放行审计闭环；`ALOI-BIFURC-CONFIRM` 与 `ALOI-CONFIRM` 仍 100% 封存，`R55` 尚未开启）
- **独立放行裁决**：经独立只读 `--effort xhigh` 跨模型审计（`v1..v6` 迭代堵漏 + 终审 [`R54_audit_go_v7_codex.json`](../reviews/R54_audit_go_v7_codex.json)）正式签发 **`binding_verdict: "GO"`**（`p0_blockers: []`、`rehearsal_max_abs_err = 0.0`、`gpu_minutes_used = 0.0`）。
- **算力与配额总账**：
  - 原 6.00 GPU 小时滚动窗口（R1–R53，保持封账不清零）：**`359.9268 / 360.0000` A800 GPU 分钟**。
  - 新增一次性授权 **`C-R53-VERIFY-01`（上限 `60.0000` GPU 分钟，绝不重复追加）**：
    - `R54-DEV-FREEZE`（4 组 `COIL-100` 融合头训练 + `10` 接收机 `ALOI-CALIB` 严格内点 `β_cap=5000` 校准与 `100` 组 `H=16` 精确位图冻结，`GPU 0`）：**`12.4599` GPU 分钟**（峰值 `2.372 GiB`）。
    - `R54-REHEARSAL-CALIB`（`eval_confirm_blind.py --cohort rehearsal_calib` 满规模 `N = 100` 端到端真机预演，`GPU 0`）：**`3.4018` GPU 分钟**（峰值 `2.372 GiB`，严格满足 `<= 10.0` 分钟预演上限，且 `20/20` 效用/准确率数组与冻结存档逐比特 `max_abs_err = 0.000e+00`）。
    - 全部 CPU 协议证明、恶意篡改测试与 7 轮独立 `xhigh` 预审：**`0.0000` GPU 分钟**。
    - **`C-R53-VERIFY-01` 剩余余额**：**`44.1383 / 60.0000` GPU 分钟**（约 `10×` 覆盖预计 `~3.5–5` 分钟的 `R55` 单次盲测，严守 `25.0` 分钟单次硬上限）。
- **留出确认集隔离**：
  - 旧 **`ALOI-CONFIRM`（`ranks 101–200`）**：保持 **100% 封存（`0/1` 零开启）**，完整保留旧协议边界与 `R49` 法医记录。
  - 新 **`ALOI-BIFURC-CONFIRM`（`ranks 201–300`，`N = 100` 物理对象，`7,200` PNG）**：经 `SHA-256("R28-ALOI-v1/{id:04d}")` 确定性定义、100% 落于未解压保留池 `aloi_reserved_lock_only.json`（与 `ALOI-CALIB`/`ALOI-CONFIRM`/`COIL-100` 零交集），本轮结束与远端 SHA 核验前保持 **物理零解压、一次性锁 `.r55_bifurc_confirm_oneshot.lock` 缺席**。
  - `COCO` 确认集（`0/128`）与全部 `18/18` 历史留出集零触碰。

---

## 一、核心科学问题、预锁机制与可公开冻结摘要

- **唯一核心问题**：在单包与两包到达率完全锁定、仅三包联合到达律不同（`P_E: 9/32` vs `P_O: 11/32`）的环境下，为何两台最终三视角识别能力相近的接收机（`DINOv2-B` 上 `LearnedAttn_COIL` vs `QualityGate_COIL`：`Acc3 = 23.71%` vs `24.33%`，`u3 = 1.278` vs `1.253`）会产生截然不同的高阶信道自适应收益？能否严格仅凭开发数据事前预测并冻结全部决策，再于全新未见物体 `ALOI-BIFURC-CONFIRM` 上一次性盲验？（诚实限定边界：在主骨干 `VGGT-L` 上 `LearnedAttn_COIL` 本身三视角识别也显著高于 `QualityGate_COIL`，`Acc3 = 18.25%` vs `5.75%`，等识别前提仅严限于 `DINOv2-B`。）
- **双表与主次终点预注册**（详见 [R54_PREREGISTRATION_BIFURC_CONFIRM.md](../R54_PREREGISTRATION_BIFURC_CONFIRM.md) 与 [R54_PREREGISTRATION_AMENDMENT_v1_1.md](../R54_PREREGISTRATION_AMENDMENT_v1_1.md)）：
  - **主检验族（`Holm-2`，$\alpha=0.05$，方向 `LA_COIL − QG_COIL`，`H = 16`，`pair = 110`，使用 DEV 冻结 `β` 与 DEV 冻结位图零重算直接消费）**：
    - `E1`（主骨干 `VGGT-DINOv2-L`）：`Δ(Full − Six)`，MME = `+1.00 mnat`（DEV 预演 `+2.67 [+1.94, +3.45] mnat`, `p_Holm2 = 2/100001`）。
    - `E2`（同队列跨骨干复现 `DINOv2-B`，独立分列报告）：`Δ(Full − Six)`，MME = `+0.50 mnat`（DEV 预演 `+1.33 [+0.32, +2.36] mnat`, `p_Holm2 = 602/100001`）。
  - **次级机制诊断（`M1..M4`，每骨干 `Holm-4`，不得挽救失败主终点）**：`ΔK > 0`、`Δwidth > 0`、`Δw_mid < 0`、`Δ(Full − Static(dev)) > 0` 及信息价值诊断 `Full − MargMatchedRandom`。
  - **公平同权表 A（`w = 0.20` 与对称 `w = 0.34`）与中点机制表 B（`w_mid_dev`）严格分列**，同步输出 `1-bit` 接收端动作反馈 vs `6-bit D = N1 − N2` vs `9-bit Full` 盈亏代价、`c = 1 mnat/bit` 计费净收益、`1-bit BSC` 与精确整数平局马尔可夫漂移。
- **开封前远端锁定的 4 项 64 位 SHA-256 摘要**（真实权重 `.pt` 与完整位图 `frozen_decision_bundle.json` 严格留存本地，不入 Git）：
  - `bundle_file_sha256`: `94ad78f4dccbe27021b44a6f766a06485a13413cc9b464a0aa4a5f1341b47cdb`
  - `public_manifest_v2_sha256`: `3a435bc07360bb73aa5e093746f6a0b6293cbbdd0c0c43d87ab16ad4cc15e73d`
  - `preregistration_sha256`: `c0a04d3fd2e996380dcfbaab902ff150dc2a3fc0bf619c6c5b7cb80d32e61e76`
  - `preregistration_amendment_sha256`: `e490306c62cf63564e92a85fc9af173d32d64626601d9adb50e397256b249480`

---

## 二、最核心可视化与开封前硬核验证闭环

![R54 Pre-Unseal Protocol Lock Three-Panel Figure](fig_R54_most_explanatory.png)

- **精确理论与反例复核（`T1–T4`）**：`108/108` 中心增益律 $G_{\mathcal{S}}^*(H) = |K|\mathrm{TV}_H(\mathcal{S})/64$ 与偏离中点精确三角律 $G_{\text{Oracle}}(w) = \max(0, |K|/64 - (a/4)|w - w_{\text{mid}}|)$ 零误差通过（并证偏离中点须重算倾斜贝叶斯位图）；完整复现 `R49 Gate C` `1-ULP` 正负反转（`-0.003086 FAIL` vs `+0.003086 PASS`）并证冻结位图直读零漂移（`0.000e+00`）。
- **七轮独立 `xhigh` 敌对审计淬炼（`v1..v6 NO-GO -> v7 GO` · 全部 `0.0` 额外 GPU）**：依次关闭了 `P0-A`（权重/骨干/协议全链交叉绑定）、`P0-B`（纯严格 `Decimal` 单次读入 JSON 授权解析，根除 Markdown 歧义与 `1e-324`/`10^309` 浮点下溢/溢出）、`P0-C`（全链路精确整数自助法分位 + 精确整数符号置换 + 精确有理数 MME 裁决，堵死 `2.17e-19` 取消误差、`1e-15` 容差错判与 `2^-64` 均值舍入）、`P0-D`（锁前归档核验 + 不可放宽 `1,500 s` 合作式截断 + 单时钟采样原子提交，根除 `summary/receipt` 微秒级不一致与并发竞态）及 `P0-E`/`P1`/`P2`（`7,200` 视角含跳过校准视图去重与上下文空值校验）。
- **R49 全量 19 项 P0 处置表**：已逐项记录于 [R54_PREREGISTRATION_BIFURC_CONFIRM.md §3](../R54_PREREGISTRATION_BIFURC_CONFIRM.md)，明确区分本轮已修复项、按停止扩建防篡改工程指令退出的安全沙箱项，以及仍阻断旧 `ALOI-CONFIRM` 的共享卡零外部进程独占约束。

---

## 三、下一步动作（R54 远端核验通过后立即自动执行）

1. 完成本轮方案 A 脱敏增量推送与 `git ls-remote` 远端完整 SHA 核验，锁定全部公开协议与 4 项冻结摘要。
2. 立即进入 **第 55 轮（`R55-CONFIRM`）**：主代理唯一启动 `eval_confirm_blind.py --cohort confirm_201_300`（预计 `~3.5–5` GPU 分钟，严守 `25.0` 分钟硬上限），一次性盲验 `ALOI-BIFURC-CONFIRM`（`ranks 201..300`），随后交独立 `--effort xhigh` 审计员仅从封存无损输出只读复算全表并发布。

## 四、可复算原始证据索引（相对路径）

- 预注册与修订：[R54_PREREGISTRATION_BIFURC_CONFIRM.md](../R54_PREREGISTRATION_BIFURC_CONFIRM.md) ｜ [R54_PREREGISTRATION_AMENDMENT_v1_1.md](../R54_PREREGISTRATION_AMENDMENT_v1_1.md)
- 代码与公开冻结清单：[bifurc_core.py](../../../experiments/R54-LOCK_bifurc_confirm_protocol/bifurc_core.py) ｜ [train_and_freeze_dev.py](../../../experiments/R54-LOCK_bifurc_confirm_protocol/train_and_freeze_dev.py) ｜ [eval_confirm_blind.py](../../../experiments/R54-LOCK_bifurc_confirm_protocol/eval_confirm_blind.py) ｜ [test_r54_protocol.py](../../../experiments/R54-LOCK_bifurc_confirm_protocol/test_r54_protocol.py) ｜ [frozen_bundle_public_manifest_v2.json](../../../experiments/R54-LOCK_bifurc_confirm_protocol/frozen_bundle_public_manifest_v2.json) ｜ [REPORT.md](../../../experiments/R54-LOCK_bifurc_confirm_protocol/REPORT.md)
- DEV 满规模预演存档（`0.0` 复算误差）：[summary.json](../../../experiments/R54-LOCK_bifurc_confirm_protocol/rehearsal_calib_v2/summary.json) ｜ [table_a_common_weight.csv](../../../experiments/R54-LOCK_bifurc_confirm_protocol/rehearsal_calib_v2/table_a_common_weight.csv) ｜ [table_b_dev_midpoint.csv](../../../experiments/R54-LOCK_bifurc_confirm_protocol/rehearsal_calib_v2/table_b_dev_midpoint.csv) ｜ [r54_cpu_protocol_tests.json](../../../experiments/R54-LOCK_bifurc_confirm_protocol/r54_cpu_protocol_tests.json)
- 独立 `xhigh` 审计链（`v1..v6` + 终审 `GO`）：[v1](../reviews/R54_audit_go_codex.md) ｜ [v2](../reviews/R54_audit_go_v2_codex.md) ｜ [v3](../reviews/R54_audit_go_v3_codex.md) ｜ [v4](../reviews/R54_audit_go_v4_codex.json) ｜ [v5](../reviews/R54_audit_go_v5_codex.json) ｜ [v6](../reviews/R54_audit_go_v6_codex.json) ｜ **[v7 GO](../reviews/R54_audit_go_v7_codex.json)**
