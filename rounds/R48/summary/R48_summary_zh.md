# 第 48 轮组会中文摘要（实例 C 新分工第 6 轮：`R48-QUAL2` 清洁重构、`10/10` 资格验收、二次 `xhigh` 预解封审计 `NO-GO` 与第 12 次导师比较报告）

- **轮次与分工节点**：第 48 轮（2026-12-29，实例 C `semcom-research-lead` 新分工第 6 轮；同步交付**[第 12 次四轮导师比较报告 R45–R48](ADVISOR_REPORT_R45_R48_zh.md)** 与 **R47–R48 两轮去留裁决**）。
- **核心裁决**：
  - **`R48-QUAL2-AUDIT`（`agy-codex` `gpt-6.3-astra --read-only --ephemeral --effort xhigh`，耗时 `21m53s`，`0.0` GPU 分钟）**：明确签发 **`NO-GO`**（旧 16 项 `P0` 中 **`4 PASS / 12 FAIL_BLOCKER`** + 新检出 **`3` 项 `P0-17..P0-19`**；完整报告见 [`R48_qual2_audit_codex.md`](../reviews/R48_qual2_audit_codex.md)）。
  - **留出集隔离与不可变留痕**：**`ALOI-CONFIRM`（`100` 物理物体、`7,200` 张 PNG）及全部 `18/18` 历史确认集继续 100% 物理封存（`0` 次触碰、`0 / 1` 确认机会消耗）**；已审计的 `R48-QUAL2`（账本 `652a98c9...`）与 `R47-QUAL`（账本 `ea048474...`）均保持 100% 一字未改，已出具独立 [`AUDIT_AMENDMENT.md`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/AUDIT_AMENDMENT.md)。
- **算力消耗**：本轮 GPU 消耗 **`0.45` GPU 分钟**（`27 s` 实时 `CUDA + DINOv2-wReg-B` 默认拒绝防火墙预演，实测 `0` 次 `BLOCKED_EACCES`；10 项资格套件与 `xhigh` 审计均 `0.0` GPU 分钟）。全 48 轮滚动累计 **`179.696 / 360.0` GPU 分钟（`2.9949 / 6.00` A800 GPU 小时，剩余 `180.304` GPU 分钟 / `50.08%`）**。

---

## 一、原有判断、意外现象、竞争解释与判别证据

1. **原有判断**：认为在 `experiments/R48-QUAL2_aloi_confirm_remediation/` 中系统性重写默认拒绝防火墙、统一 `brentq` 求解器、加入精确整数 `D=0` 对称表、两阶段 `0444` 策略冻结与 54 份 S5 全量并行重放，并全部通过 `10 / 10` 对抗资格测试（`1,433 s` 纯 CPU，`T09` 重放误差 `0.000e+00`）与实时 CUDA 预演后，即可通过二次 `xhigh` 审计并当轮启封 `ALOI-CONFIRM`。
2. **意外现象与独立审计核验结果**：
   - **已核实的硬进展**：审计独立重建全部 **`69 / 69` 份合成原始与线级文件（`10,219,585,270` 字节）** 哈希完全一致、提交重放器复算 **`max_err = 0.0`**，`R48` 账本 `11/11`、`R47` 账本 `11/11`、模型 `3/3`、留存 `T09` `18/18` 账本、`QUEUE.json` 分项总账 `179.696` 及 `24,000` 突发编解码全格点均验证通过；`P0-01`、`P0-02`、`P0-05`、`P0-11` 四项彻底闭合（`PASS`）。
   - **拦截的 6 类决定性真缺陷**：
     1. **`P0-17`（科学定义偏移）**：`run_r48_confirm.py:1159` 将诊断量导出为比值 `u2/u1, u3/u1`，偏离原 R28 注册的增量定义 $g_2=(u_2-u_1)/u_1, g_3=(u_3-u_2)/u_1$（`36/36` 行失配，最大差 `2.018`）；另 `P0-18` 在 `v3` 第 16 行手抄遗漏 1 位十六进制字符。
     2. **`P0-10`（隔离边界实破）**：生产 `PARITY_64_DEGRADED_PAIRS` 取视角 `v ∈ {2,20,38,56}`（全部 `v%3 == 2` 属 `eval` 视角），导致在写 `calibration_policy_freeze_receipt.json` 前即提取了 `64` 张 `eval` 图像。
     3. **`P0-03 / P0-04 / P0-19`（底层系统与托管隔离）**：Linux `O_TMPFILE` 与 `O_DIRECTORY` 掩码重叠（`65536`）误将只读目录打开判为写入；缺失审计 FD 静默放行；子进程可写输出目录包含监管证据；挂载核验滞后于执行结束且内层 `transport_bundle` 先于外层 `code_dir` 绑定；`supervisor_r48_confirm.py` 模块导入级 `os.path.realpath()` 提前触碰受保护路径。
     4. **`P0-06 / P0-07 / P0-08`（双求解器与非对称平局）**：相同 `brentq` 容差下 Torch 与 NumPy 梯度归约在极值夹具上仍漂移达 `1.206e-9` 并翻转 `INTERIOR_CONVERGED` 与 `BOUND_UPPER`；非对称精确平局（`[-1,3]`, `[-9,1]`, `[-1,33]`）仍导致 `D`（`0.118–0.156`）、`Six`（`0.0057`）与 `Full`（`0.0420`）动作翻转；单子种子自助法分母异常未全部上抛。
     5. **`P0-09 / P0-12 / P0-15`（重放与突发覆盖缺口）**：24-slot 线级校验仅跑 `1/24,000` 个突发；重放器未直接校验 `gates.gate_b.L2.classification`（篡改该字段可将 Track 1 判决从 `TRANSFER_FAILURE` 翻为 `MECHANISM_WITHOUT_FROZEN_W_POLICY` 而重放仍报 `max_err=0.0`），亦未全量覆盖 `g2/g3` 与监管链。
     6. **`P0-13 / P0-14 / P0-16`（全周期监管与全局一次性锁）**：重放无独立超时边界且 `S4=1350s + 182s = 1532s > 1500s`；一次性锁放在调用者可选目录内；授权使用 `assert`；测试套件删除了 `T09` 原始文件。
3. **竞争解释与决策判断**：
   - *解释 A（继续零碎打补丁）* vs *解释 B（架构降维根治 + 明确一轮止损）*：本轮法证证据明确指向 **B**——保留双求解器、浮点平局和手工字段白名单比对只会反复暴露边界反例；改为**单 CPU NumPy 求解器、全整数 `Fraction` 精确判决、兄弟监管只读目录、预 `exec` 挂载核验、24,000 突发全验与全树递归重放**，可在减少复杂度的同时从数学和操作系统层面一次性封死全部剩余 P0。

---

## 二、最具解释力的一张图与原始证据索引

![R48 核验漏斗、ALOI-CALIB 核心效应与滚动算力图](fig_R48_most_explanatory.png)

- **图件脚本与矢量版**：[`plot_r48_figure.py`](plot_r48_figure.py) ｜ [`fig_R48_most_explanatory.pdf`](fig_R48_most_explanatory.pdf)
- **本轮核心产物（纯相对路径）**：
  - 12th 四轮导师比较报告：[**`ADVISOR_REPORT_R45_R48_zh.md`**](ADVISOR_REPORT_R45_R48_zh.md)
  - 独立 `xhigh` 审计全文：[**`R48_qual2_audit_codex.md`**](../reviews/R48_qual2_audit_codex.md)
  - 已审计保留未改的 `R48-QUAL2` 包（账本 `652a98c9...`）：[`PREREGISTRATION_R48_ALOI_CONFIRM_v3.md`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/PREREGISTRATION_R48_ALOI_CONFIRM_v3.md) ｜ [`QUALIFICATION_REPORT.md`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/QUALIFICATION_REPORT.md) ｜ [**`AUDIT_AMENDMENT.md`**](../../../experiments/R48-QUAL2_aloi_confirm_remediation/AUDIT_AMENDMENT.md) ｜ [`sha256_ledger.json`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/sha256_ledger.json) ｜ [`open_audit_confirm_v2.c`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/open_audit_confirm_v2.c) ｜ [`confirm_core_v2.py`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/confirm_core_v2.py) ｜ [`supervisor_r48_confirm.py`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/supervisor_r48_confirm.py) ｜ [`run_r48_confirm.py`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/run_r48_confirm.py) ｜ [`replay_r48_confirm.py`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/replay_r48_confirm.py) ｜ [`test_r48_qual2.py`](../../../experiments/R48-QUAL2_aloi_confirm_remediation/test_r48_qual2.py)

---

## 三、第 49 轮已入队任务（立即自动接续执行）

1. **`R49-QUAL3`（`0.0` GPU 分钟架构降维最终版，`experiments/R49-QUAL3_aloi_confirm_final_lock/`）**：按导师报告第四节六大架构降维方案一次性关闭全部剩余 P0（含单求解器、全 `Fraction` 精确平局、恢复 R28 增量 `g2/g3`、Phase B 冻结后 `eval` 校验、独立 `supervisor_custody/` 目录、预 `exec` 挂载校验、全 24,000 突发线级核验、100% 全树递归重放、全局原子一次性锁、延迟路径解析与脚本自动生成治理哈希的 `PREREGISTRATION_R49_ALOI_CONFIRM_v4.md`）。
2. **`R49-QUAL3-AUDIT`（独立 `--effort xhigh` 最终止损预审）**：签发 `GO` 后当轮立刻执行唯一一次 `ALOI-CONFIRM` 确认；若仍未获 `GO`，第 50 轮按止损律并行推进科学成文与 `VAR-d16` 强短码端到端实证。
