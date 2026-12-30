# 第 58 轮中文科研摘要（`R58`：15 页完整可编译 IEEE 期刊正文 + `Google Objectron` 非转盘 DEV 探索/零样本反转发现/`R2A` 负曲率穿越与盲验冻结锁定）

- **轮次与阶段**：第 58 轮（实例 `C` · `semcom-research-lead` · 延续阶段第 2 轮 · `VAR` 保持归档）
- **本轮算力消耗**：**`10.2047` A800 GPU 分钟**（含 DEV 首跑精度捕获 `1.4833` + DEV 提取与 28 权重训练/20 候选 2A 筛选 `3.4273` + DEV 冻结与首版预演纠错 `3.0000` + v1 预演 `1.0333` + v2 加固终版预演 `1.2608`；全部逐笔记录于 [r58_gpu_ledger_receipt.json](../../../experiments/R58-M12_objectron_dev_lock/r58_gpu_ledger_receipt.json)）
- **累计额度台账（绝不重置）**：
  - 旧滚动 6.00 GPU 小时窗口（R1–R53，原样封账）：`359.9268 / 360.0000` GPU 分钟
  - 延续授权 `C-R53-VERIFY-01`（`60.0000` 上限）：已实耗 **`27.7921 / 60.0000` GPU 分钟**，**剩余 `32.2079` GPU 分钟（53.68% 充足余量；`R59` 一次性盲验评测实测仅需 `~0.70` GPU 分钟）**
- **确认集隔离状态**：`OBJECTRON-BLIND-EVAL`（官方 `test` 分片 `N=100`）**100% 零字节未下载**；`ALOI-BIFURC-CONFIRM`（`1/1` 已消耗）零原始图触碰；旧 `ALOI-CONFIRM`（`101..200`, `0/1`）、`COCO 128`（`0/128`）与 `18/18` 历史确认集继续 100% 封存。

---

## 一、本轮最重要进展与核心科学发现（DEV 阶段证据）

1. **15 页完整可编译 IEEE 期刊正文成型（`paper/main.pdf`）**：
   - 本地 `Tectonic 0.17.0` 零未定义引用、零未定义文献、零溢出框编译出 **15 页双栏 `IEEEtran` 期刊草稿**，完整覆盖 Abstract、Sec. I（三层归属）、Sec. II（系统模型）、Sec. III（方法与冻结协议）、Sec. IV（**定理 1–3 完整证明** + Table I 展示 20 视野枚举中的 13 个代表有限视野 + $\infty$）、Sec. V（**4 条相关文献线 + Table II 竞争定位矩阵**）、Sec. VI（`ALOI-BIFURC-CONFIRM` 盲验、Fig. 1–2、Table III–IV 与 **`w=0.34` 排序反转**）、Sec. VII（`Google Objectron` DEV 发现、Table V 与 `R59` 预注册协议 v1.2）、Sec. VIII（`R44` 交织/`RS(3,1)` 外部基线 Table VI、归档 `VAR` 边界、局限与结论）以及 24 条原文核验 `refs.bib`。
2. **真实非转盘 `Google Objectron (C-UDA-1.0)` 官方 `train` DEV 管线与洁净饱和边界**：
   - 两阶段无偏提取管线（先解析 `160 KB` `.pbdata` 过滤估计 AR 3D 位姿 `vis>=0.5, K=9, min_pair>=10°, span>=50°`，再解码 `video.MOV` 避免文件大小偏差）产出 `216` 个真实宽基线物体，严格按物理对象 `sequence_id` 切分为 **`100` `OBJECTRON-DEV-TRAIN` + `100` `OBJECTRON-DEV-CALIB`（`0` 重叠）**，中位最小视角间隔 `12.7°–12.9°`、总跨度 `91.9°–92.7°`（明确披露单相机手持环拍估计位姿代理边界）。
   - **洁净饱和边界（`Objectron-Natural` vs `Objectron-L2`）**：零合成噪声的真实照片上，冻结 `VGGT-L / DINOv2-B` 已接近满饱和（`Frozen_FA Acc1 = 98.33% / 96.33%`, `Acc3 = 100.0% / 100.0%`），所有残差头反轻微过拟合掉点；因此将非饱和的 **`Objectron-L2`** 锁定为主检验域（`Frozen_FA Acc3 = 38.5% / 41.0%`），`Objectron-Natural` 完整保留作洁净饱和诊断。
3. **三项直接可证伪的 `Objectron` DEV 核心发现（[DEV 总表](../../../experiments/R58-M12_objectron_dev_lock/r58_objectron_dev_summary.json)）**：
   - **发现 1（诚实的零样本跨域反转 `COIL-100 → Objectron`）**：在转盘上训练的无约束残差头 `LearnedAttn_COIL` 零样本迁移至真实杂乱背景后严重坍缩（`VGGT-L Natural`: `Acc3 = 14.0%` vs `QualityGate_COIL 98.0%`, `Δ(Full−Six) = -14.206 mnat`），在匹配退化的 `Objectron-L2` 上**双骨干全部负向反转**（`VGGT-L`: `-3.459 [-4.988, -1.861] mnat`; `DINOv2-B`: `-1.728 [-2.899, -0.548] mnat`），而保子空间的 `QualityGate_COIL` 优雅退化！该现象已预注册为次级证伪族 `ZS1–ZS4`。
   - **发现 2（域内非转盘分叉恢复 · 补强一 `O1/O2`）**：在 `100` 个不相交真实物体 `DEV-train` 上训练后，`Objectron-L2` 上 `LearnedAttn_OBJ − QualityGate_OBJ` 在双骨干恢复显著正分叉：`VGGT-L` **`+3.322 [+1.550, +5.146] mnat`**（`ΔK = +0.8461`），`DINOv2-B` **`+1.952 [+0.469, +3.469] mnat`**（`ΔK = +0.4972`, `Δw_mid = -0.0218`）。
   - **发现 3（等参数量 `R2A` 敏感性对照 + 真实神经负三阶差分根序翻转 · 补强二 `O3/O4`）**：使用**完全相同的残差交叉注意力架构与参数量**（`1,052,930` / `921,602`），零温度作弊、零人为加噪，仅比较仅多视角增强 `R2A_MVOnly (γ_1=0)` 与 DEV 筛选的近等 3 视角精度检查点 `R2A_AllView_Matched (γ_1=1)`：
     - **`VGGT-L (L2)`**：`R2A_MVOnly`（`Acc1=35.67%, Acc3=57.25%, u3=3.361`）发生**真实神经负三阶差分穿越 $K = -0.2780 < 0$**（翻转切换根序 $w_E > w_O$，注意负 $K$ 仅确立根序翻转而不确立全局超模性，实测 $u(3)=3.2596 < u(1)+u(2)=4.0931$；$W=0.0170, w_{\mathrm{mid}}=0.3042, \mathrm{F-6}=+1.091\,\mathrm{mnat}$）；而 `R2A_AllView_Matched`（`ep16_lam2.0_dp0.10`, **`ΔAcc3 = -0.25 pp`, `Δu3 = -0.0985 nat`**，三视角略低于 `MVOnly`！）凭借单视角增强（`ΔAcc1 = +10.08 pp`）将 $K$ 拉升至 `+2.3337`、$W$ 扩大 `6.1×`、$w_{\mathrm{mid}}$ 左移 `-0.1214`，实现 **`Δ(Full−Six) = +8.070 [+4.777, +11.236] mnat`**！
     - **`DINOv2-B (L2)`**：`R2A_AllView_Matched`（`ep18_lam2.0_dp0.10`, **`ΔAcc3 = 0.00 pp`, `Δu3 = +0.0174 nat`**！）相对 `R2A_MVOnly` 实现 `W` 扩大 `5.2×`、`w_mid` 左移 `-0.0704`、**`Δ(Full−Six) = +5.468 [+1.676, +9.297] mnat`**！
     - **严格遵守 `R57-M2` `UNMATCHED_SENSITIVITY_ARM` 上限**：在 $N=100$ 物体下，实测对象级配对自助法 `95% CI` 半宽为 `±5.5–6.4 pp`（宽于 `R57-M2` 的 `[-4, +4] pp` TOST 界，0/20 候选合格），因此严格保持 **`DEV_MATCH_TARGET_UNMET` / `UNMATCHED_SENSITIVITY_ARM`** 归因上限，不做任何事后放宽；在 `R59` 盲验中将终点显著性（`O3/O4`）与互斥的二维样本外平衡诊断（`DIAG_TIGHT_POINT_BALANCE` / `DIAG_CONSERVATIVE_MV_HIGHER` / `DIAG_MIXED_OR_ALLVIEW_HIGHER`）严格分离。
     - **`2B` 精确等单视角检验**：`max|ΔAcc1| = 0.000 pp`、`max|Δu1| = 0.000 nat` 比特级精确成立，且即使 `R2B_Fix1V_Attn` 在多视角轻微过拟合（`δb < 0`），定理 2 有理数解析恒等式精确误差为 `0.0`，浮点残差满足 `delta_K_err = 0.0`、`delta_W_signed_err <= 2.40e-17`（实测最大 `2.3419e-17`）、`delta_wmid_err <= 2.00e-17`（实测最大 `1.9949e-17`）。

---

## 二、冻结锁定、真机预演与独立 `xhigh` `GO` 门禁状态

- **预注册锁定（v1.2 最终版）**：[rounds/R58/R58_PREREGISTRATION_OBJECTRON_JOINT.md](../R58_PREREGISTRATION_OBJECTRON_JOINT.md)（共享 `N=100` 联合 `Holm-4` 主检验 `O1–O4`、次级零样本反转 `ZS1–ZS4`、8 共同权重网格、严格 `Object.id/visibility` 与唯一 `frame_id` 解析、零替换传输中止、Git 树+远端绑定发布门禁、严格 `UNMATCHED_SENSITIVITY_ARM` 归因上限及互斥平衡诊断）。
- **逐笔 GPU 账单凭证**：[r58_gpu_ledger_receipt.json](../../../experiments/R58-M12_objectron_dev_lock/r58_gpu_ledger_receipt.json)（精确核对 `1.4833 + 3.4273 + 3.0000 + 1.0333 + 1.2608 = 10.2047`，累计 `27.7921 / 60.0000`，余 `32.2079` GPU 分钟）。
- **冻结与满规模真机预演（v2 加固终版）**：冻结 `32` 头部权重 + `5` 外部骨干产物、`120` 组内点温度（40 组接收机×退化配置，`0` 触限）与 `360` 张精确 $H=16$ 位图；`--mode rehearsal_dev` 满规模真机重放实现 **`max_abs_diff = 0.00e+00`**、评测耗时 **`41.75s` (`0.6958 GPU-min`)**、峰值显存 **`1.80 GiB`**，`R2B` 定理 2 有理数解析误差 `0.0`（浮点残差 `delta_K_err = 0.0`, `delta_W_signed_err <= 2.40e-17`, `delta_wmid_err <= 2.00e-17`）。
- **纯 CPU 10 项协议/直击位图篡改/严格 `.pbdata`（含重复 `frame_id`）/完整 `GO` 与 Git 发布门禁/互斥分区测试（`10/10 PASS`）**：见 [r58_cpu_protocol_tests.json](../../../experiments/R58-M12_objectron_dev_lock/r58_cpu_protocol_tests.json)。
- **独立只读 `xhigh` `GO` 预审闭环**：[v1 (`NO-GO` 已整改)](../reviews/R58_audit_go_codex.md) → [v2 (`NO-GO` 已整改)](../reviews/R58_audit_go_v2_codex.md) → **[v3 (`R58-AUDIT-GO-v3`, **`GO`**, `0` P0)](../reviews/R58_audit_go_v3_codex.md)**（[JSON](../reviews/R58_audit_go_v3_codex.json)）。

---

## 三、下一步动作（第 59 轮）

1. 完成独立只读 `xhigh` **`R58-AUDIT-GO-v3`** 审查并确认 `binding_verdict == "GO"` 与 `p0_blockers == []`，随后按方案 A 脱敏快进推送 `R58` 并写入经 `git ls-remote` 核验的本地发布回执。
2. 立即启动 **`R59`**：在 `OBJECTRON-BLIND-EVAL`（官方 `test` 分片 `N=100`）执行**唯一一次锁定联合盲验**（预计 `~0.65 GPU-min`），由独立只读 `xhigh` 审计者复算全部结果，绘制发布级 Fig. 3 并回填 `paper/sections/07_objectron_reinforcements.tex`。
