# 第 47 轮组会中文摘要（实例 C 新分工第 5 轮：`R47-QUAL` 可执行启封前工程构建与独立 `xhigh` 审计 **`NO-GO`** 成功拦停生产隐患）

- **轮次与分工节点**：第 47 轮（2026-12-29，实例 C `semcom-research-lead` 新分工第 5 轮；`0.0` GPU 分钟纯工程与启封前法证资格轮次）。
- **核心裁决（独立 `R47-QUAL-AUDIT` `gpt-6.3-astra --read-only --ephemeral --effort xhigh`，耗时 `12m12s`，`0.0` GPU 分钟）**：
  - **包体完整性与核心数学核验**：**全部通过**——`11/11` 账本哈希（`ea048474...`）、`5/5` 上位治理文件哈希、`3/3` 冻结 DINOv2 权重与配置哈希、`calib_transport_bundle.json`（`30/30` 传输温度、`24/24` 效用、`FFCFFCC` 路由、`0` 图像）、精确有理光学准入（`3307/36000..8707/36000` 与 `5/12` 平局）、R28 `int32` 自助法矩阵（`5b8c6692...`）、7 分支 Track 1 完备判决表（`12/12`）、`T2-P2/P3` 线性非劣效与 `ALOI-CALIB` 历史复算均独立复现无误。
  - **绑定放行裁决**：**`NO-GO`（`3 PASS` / `13 FAIL_BLOCKER`；继续 100% 物理封存 `ALOI-CONFIRM`，`0` 次启封、`0` 次消耗确认额度）**。
  - **为何这是一次极具价值的零算力工程止损**：独立 `xhigh` 审计在零 GPU、零启封成本下直接实测复现了 **2 处必然导致生产启动崩溃的致命缺陷**（`P0-01` 相对 `--out-root` 叠加 `cwd=out_dir` 导致 `mount_receipt.txt` 重定向崩溃、`P0-02` `open_audit_confirm.so` 误拦截 `assets/frozen_namespace_v1/` 下 HuggingFace `_safetensors.py` 导致 `PermissionError`）以及 **3 处隐蔽数值边界反例**（`P0-06` 生产 Brent 与重放 Newton 漂移 `1.840e-12 > 1e-12`、`P0-07` `D=0` 浮点对称破缺致动作率翻转 `0.0748`、`P0-11` 斜率差分抵消放行精确 `1e-12` 平局）和完整的放行清单 `P0-01..P0-16`（详见 [`AUDIT_AMENDMENT.md`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/AUDIT_AMENDMENT.md) 与审计原文 [`R47_qual_audit_codex.md`](../reviews/R47_qual_audit_codex.md)）。
- **算力与留出集隔离**：
  - 本轮 GPU 消耗：**`0.0` GPU 分钟**（`R47-QUAL` 纯 CPU 合成夹具 `1,023.11 s` + `R47-QUAL-AUDIT` `12m12s` 均为 `0.0` GPU）。
  - 全窗口累计（R1–R47，已同步补齐 `QUEUE.json` 顶层 R46 分项，与总额完全闭环）：**`2.9874 / 6.00` A800 GPU 小时（`179.2459 / 360.0` GPU 分钟，剩余 `50.21%`）**。
  - **`ALOI-CONFIRM`（`100` 物理物体）及全部 `18/18` 历史锁定确认集继续保持 100% 封存（`0` 次触碰）**。

---

## 一、本轮研究与工程复盘（按“原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界”）

### 1. 原有判断
在按 `R46-AUDIT` §25 逐项实现 16 项补丁（包括专用确认版防火墙 `open_audit_confirm.c/.so`、确认版监管器/运行器/独立磁盘重放器、修订版预注册锁 `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md`）并让自研 12 项合成夹具套件（`T01–T12`）以 `max_err = 0.000e+00`、`53` 份 S5 原始文件、`1,110` 组 $\beta$ 与 5 种子线字节重放全通过后，我们初步判断该包已基本满足一次性启封条件。

### 2. 意外现象
独立 `--effort xhigh` 法证审计没有停留在文档核对，而是直接对生产启动命令、真实冻结 Python 运行时导入链、浮点对称边界、斜率抵消、监管器轮询竞态与磁盘重放覆盖度做了敌对实测，暴露出**合成测试自身盲区遮蔽了 4 类真实生产级故障**：
1. **生产启动即死（`P0-01` & `P0-02`）**：合成测试传入绝对临时路径且跳过 `transformers` 导入，因而完全没暴露出“相对 `--out-root` + `cwd=out_dir` 导致 `mount_receipt.txt` 重定向目录不存在”，以及“`open_audit_confirm.so` 把位于 `var_comm_runtime_20261010/assets/frozen_namespace_v1/` 的 `_safetensors.py` 与 `METADATA` 当成未授权 `safetensors` 路径拒绝并引发 `PermissionError`”。
2. **数值求解器与浮点对称边界隐患（`P0-06`, `P0-07`, `P0-11`）**：合成测试生成端与重放端共用同一 CPU Newton 求解器，掩盖了生产端 `brentq` 与重放端 Newton 之间高达 **`1.840e-12 > 1.0e-12`** 的跨求解器漂移；`H=16` 下浮点求和令严格对称的 `D=0` 状态出现 `2.5e-16` 差值，在 `dc=[-1,+1]` 上翻转 **`0.0748`** 动作率（`Rep-5` 偏移 `0.0661`）；而用 `f0 - f1` 算斜率的减法抵消则把精确边界 `[1e-12, 1e-12]` 抬成 `1.00000024e-12` 误判有效。
3. **默认拒绝与主裁决接线缺口（`P0-03`, `P0-04`, `P0-12`, `P0-13`, `P0-14`）**：`classify_path()` 对未识别路径默认放行；运行器硬编码 `custody_and_resource_ok=True` 且先写终局账本再重放；监管器先记录迟到的阶段标记再判超时；`QUEUE.json` 顶层明细漏列 R46；且 `S1` `95 s` 预测低估了真实 `FP32` 模型加载 + 单读验证 + 实时图库提取用时。
4. **S5 证据与重放覆盖面不完整（`P0-08`, `P0-09`, `P0-10`, `P0-15`, `P0-16`）**：`PKT_CODEC_FLUSH` 3 冲刷包未做真实字节级调度拼装，RS(3,1) `1,536` 比特填充未按 `4,608 bit × 3 块` 形式化核销；独立重放仅抽检部分控制/两轴字段且未独立重生成信道轨迹（`6c707a1a...`）与校验全部 `1,110` 行 $\beta$、精确 `M1` 及零样本迁移结果；`T12` 临时产物在测试结束被删除。

### 3. 竞争解释与判别证据
- **竞争解释 A（“12/12 自测通过即可安全启封”） vs 竞争解释 B（“只有真实复现生产导入链、真实白名单边界、同求解器契约、精确对称与全字段重放才具备不可逆启封资格”）**：本轮实测复现的 `_safetensors.py` `PermissionError`、相对路径重定向失败与 `1.840e-12` 求解器漂移以无可辩驳的实证支持 **B**——若无独立 `xhigh` 审前拦停，第 48 轮启封将直接触发失败并污染一次性确认信誉。

### 4. 适用边界
- 本轮已审 `R47-QUAL` 全部 11 份文件及 `sha256_ledger.json`（`ea048474...`）**保持一字不改永久留痕**，仅以独立 [`AUDIT_AMENDMENT.md`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/AUDIT_AMENDMENT.md) 记录 `NO-GO` 裁决。
- 所有科学假设与预注册门槛在后续修复中**绝对冻结不改**，仅彻底补齐工程、监管、数值与重放闭环。

---

## 二、最具解释力的一张图与关键证据索引

![Round 47 解释图](fig_R47_most_explanatory.png)

- **图件脚本与矢量版**：[`plot_r47_figure.py`](plot_r47_figure.py) ｜ [`fig_R47_most_explanatory.pdf`](fig_R47_most_explanatory.pdf)（按 `R47-QUAL-AUDIT` 实测结果重绘并经高分辨率视觉复核，零遮挡）。
- **核心代码、预注册锁与独立审计（纯相对路径）**：
  - 独立 `xhigh` 法证审计（binding `NO-GO`）：[**`R47_qual_audit_codex.md`**](../reviews/R47_qual_audit_codex.md)
  - 归属修订说明：[**`AUDIT_AMENDMENT.md`**](../../../experiments/R47-QUAL_aloi_confirm_preunseal/AUDIT_AMENDMENT.md)
  - 原始已审包体（未修改保留）：[`PREREGISTRATION_R48_ALOI_CONFIRM_v2.md`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/PREREGISTRATION_R48_ALOI_CONFIRM_v2.md) ｜ [`QUALIFICATION_REPORT.md`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/QUALIFICATION_REPORT.md) ｜ [`calib_transport_bundle.json`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/calib_transport_bundle.json) ｜ [`open_audit_confirm.c`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/open_audit_confirm.c) ｜ [`confirm_core.py`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/confirm_core.py) ｜ [`supervisor_r47_confirm.py`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/supervisor_r47_confirm.py) ｜ [`run_r47_confirm.py`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/run_r47_confirm.py) ｜ [`replay_r47_confirm.py`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/replay_r47_confirm.py) ｜ [`test_r47_synthetic_fixtures.py`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/test_r47_synthetic_fixtures.py) ｜ [`synthetic_qualification_results.json`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/synthetic_qualification_results.json) ｜ [`sha256_ledger.json`](../../../experiments/R47-QUAL_aloi_confirm_preunseal/sha256_ledger.json)

---

## 三、第 48 轮已排入队列的执行任务（`R48-QUAL2` 完整根治 `P0-01..P0-16` + 独立 `xhigh` 二审 + 第 12 次四轮导师比较报告 `R45–R48`）

1. **`R48-QUAL2`（新建 `experiments/R48-QUAL2_aloi_confirm_remediation/`，`0.0` GPU 分钟，`ALOI-CONFIRM` 保持 100% 封存）**：
   - 逐条彻底根治 `R47-QUAL-AUDIT` 全部 16 项 `P0-01..P0-16`：路径规范化与精确发布命令验收、真白名单拒绝式 `open_audit_confirm_v2.c`（显式放行并校验真实 `frozen_namespace_v1` 导入链）、全只读绑定与严格 `mount_receipt.txt` 核验、真实干净图库对照与完整运行时哈希、统一 `brentq` 数值拟合契约与 `NaN` 拒收、精确有理/对称化 `D=0` 与直接补集掩码斜率、完整 `PKT_CODEC_FLUSH` 调度拼装与 `4,608+1,536` 比特 RS(3,1) 核销、校准前不可变监管见证冻结、单终局主裁决器（消费真实监管/重放结果）、先判超时再记标记的实测看门狗、单次消费锁与保守 `S1–S5` 时间预测、以及 100% 全字段/全 1,110 拟合/轨迹重生成的独立磁盘重放与留存证据合成套件。
2. **`R48-QUAL2-AUDIT`（`agy-codex --read-only --ephemeral --effort xhigh`）**：审查全新 `PREREGISTRATION_R48_ALOI_CONFIRM_v3.md` 与 `sha256_ledger.json`，给出最终 `GO / NO-GO`。
3. **第 12 次四轮导师比较报告（`R45–R48`）与两轮去留评估（`R47–R48`）**：按既定 4 轮节奏于第 48 轮交付（若 `R48-QUAL2-AUDIT` 在第 48 轮签发 `GO`，则同步在同轮或紧接第 49 轮执行唯一一次不可逆 `ALOI-CONFIRM` 确认）。
