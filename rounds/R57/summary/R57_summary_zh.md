# 第 57 轮中文组会摘要（`R57`：可编译 IEEE 英文正文起步、归档证据与 `w=0.34` 反转复算、真实非转盘数据源定型与能力匹配干预设计 · 审计修订版 · `0.0` GPU 分钟）

- **轮次与接续点**：实例 `C`（`semcom-research-lead`）｜分支 `explore/semcom-lead-20261227` ｜接续点：本地未改写研究 HEAD `86584291dbbbf68b42d5a5408543bddb37e77f62` / 远端核验方案 A 快照 `405f093cccece7fd520ae692242ebe2a80bdeff9`（`R56`）→ **第 `R57` 轮**（新阶段第 1 轮，边写英文全文边推进两项补强，四线并行）。
- **审计纠错与修订闭环**：首轮独立只读 `xhigh` 审计（[R57_audit_codex.md](../reviews/R57_audit_codex.md)）确认 `R57-A1` 全部核心数值与 `R55` 主裁决 `0.0` 误差复现，同时精准拦截 3 项 P0、5 项 P1 与 5 项 P2 缺陷——本修订版已**逐项完成修复并重新生成图表与 PDF**：
  1. **`P0-01`（干预 2B 定理 2 条件）**：已按 `R53-v2` 完整恢复有符号宽度（$\delta c < 2\delta b$）、无符号物理宽度压缩（$\delta K(2K+\delta K)<0$）与中点右移（$2\delta b + 5\delta c > 0$）三组充要条件，并将 `Acc3/u3` 提升标为独立实证检查；
  2. **`P0-02`（非转盘数据集许可合规）**：明确区分 `MVImgNet` 代码（`CC BY-NC 4.0`）与数据（需填表的自定义 `MVImgNet Terms of Use`），**正式淘汰 `MVImgNet` 并彻底清理私有缓存中全部非官方镜像压缩包与派生预览图**；改选直接由 Google 官方 GCS 托管、协议为 **`C-UDA-1.0`** 的 **`Google Objectron`**（已验证官方 `v1/sequences/` 纯 Python 解码、真实杂乱场景与基于估计 AR 3D 位姿的贪心 `>=10°` 最小成对夹角筛选）；
  3. **`P0-03`（`refs.bib` 作者名核验）**：逐篇从原始 arXiv 元数据修复全部 7 篇（并补全第 8 篇 `Bo et al.`）完整作者姓名并重编译 [paper/main.pdf](../../../paper/main.pdf)；
  4. **`P1-01..P1-05` 与 `P2`**：校正 `R57-A1` 报告全部 16 项负尾分位数与 JSON 完全一致；修正 `LearnedAttn/QualityGate` 精确参数量（`VGGT-L: 1,052,930 / 180,994 [5.82×]`, `DINOv2-B: 921,602 / 148,226 [6.22×]`）；收紧预训练重合为“无已知显式列出重合”；去除 2A 无条件因果归因表述并补齐无合选候选处理与完整词典序平局打破；修正协议描述（本地冻结包存位图、公开清单存哈希；`100,000` 符号翻转用于线性对比，`20,000` 配对置换用于 `M2/M3`）；扩宽 `fig_R57` Panel (b) 纵轴至 `[-2.1, 5.95]` 消除 `w=0.25` 下界截断；注明 `refs.bib` 共 `23` 篇（本轮引用 `18` 篇）与共同权重格点 `p`/CI 的逐点诊断属性（含 `DINO w=0.34 ΔU_full = +0.2519 [-0.0066, +0.5156] nat`）。
- **算力与余额决算**：
  - 本轮实耗：**`0.0000` A800 GPU 分钟**（全纯 CPU 复算、数据资格核查、方案设计与 `tectonic` 编译）。
  - 旧 6.00 GPU 小时滚动窗口（R1–R53，原样封账）：**`359.9268 / 360.0000` GPU 分钟**（余 `0.0732` 分）。
  - 延续授权 **`C-R53-VERIFY-01`（`60.0000` GPU 分钟，不新增不重置）**：累计实耗 **`17.5874 / 60.0000` GPU 分钟**，**剩余 `42.4126` GPU 分钟（70.7% 完整保留）**。
- **数据封存核验**：`ALOI-BIFURC-CONFIRM`（`ranks 201..300`, `1/1`）严格仅读已发布派生文件复算（`0` 原始图读取、`0` 重推理）；旧 `ALOI-CONFIRM`（`ranks 101..200`, `0/1`）、`COCO` `128`（`0/128`）与 `18/18` 历史确认集继续 **100% 封存**；`VAR` 支线保持归档。

---

## 一、本轮四线并行实质成果

### 1. 可编译 IEEE 英文期刊正文起步（`paper/`）
- 在本地通过 `Tectonic 0.17.0` + `IEEEtran.cls` + `IEEEtran.bst` 编译验证通过（零外部云编译服务），产出 6 页双栏 IEEE PDF（[paper/main.pdf](../../../paper/main.pdf)）与完整可编辑源稿：
  - [paper/main.tex](../../../paper/main.tex) ｜ [paper/refs.bib](../../../paper/refs.bib)（`23` 篇经原始记录逐作者核验的文献，本轮引用 `18` 篇，零虚构）｜ [paper/build.sh](../../../paper/build.sh) ｜ [paper/README_REPRODUCE.md](../../../paper/README_REPRODUCE.md)
  - 已完成完整正文：**Abstract**、[Sec. I 引言与三层新颖性边界](../../../paper/sections/01_intro.tex)、[Sec. II 系统模型与同 1/2 阶矩三包擦除协议](../../../paper/sections/02_system_model.tex)、[Sec. III 神经接收机（精确参数量与冻结/推断口径）、冻结协议与两项补强扩展](../../../paper/sections/03_method_protocol.tex) 及 [Sec. IV 核心图表/主张-证据蓝图](../../../paper/sections/04_roadmap_and_evidence.tex)。

### 2. 历史归档证据复算、共同权重 `w=0.34` 反转与跨骨干一致度（`R57-A1`, `0.0` GPU 分钟）
- 报告与复算脚本：[experiments/R57-A1_archival_reverify/REPORT.md](../../../experiments/R57-A1_archival_reverify/REPORT.md) ｜ [reverify_r55_and_common_w.py](../../../experiments/R57-A1_archival_reverify/reverify_r55_and_common_w.py)
- **主终点精确复现（对数效用差 `mnat`，非准确率百分点，`max_diff = 0.0`）**：`E1 (VGGT-L): +2.3479 [+1.6186, +3.0976] mnat`（`p_Holm2 = 2.00e-5`, `75/100` 正），`E2 (DINOv2-B): +2.0069 [+0.8825, +3.1668] mnat`（`p_Holm2 = 3.70e-4`, `61/100` 正）。
- **共同权重逐点诊断与不支持普遍排序的反例（[r57_common_weight_la_minus_qg.csv](../../../experiments/R57-A1_archival_reverify/r57_common_weight_la_minus_qg.csv)）**：
  - `w = 0.20`：`LA − QG` `Δ(Full−Six)` 为 **`+2.63 [+1.94, +3.32] mnat`**（`VGGT-L`）与 **`+2.69 [+1.40, +4.11] mnat`**（`DINOv2-B`）。
  - **`w = 0.34`（双骨干点估全部反向！）**：`VGGT-L` **`-0.2402 [-1.1304, +0.6144] mnat`**（逐点 CI 跨零，`p_2s = 0.5918`）；`DINOv2-B` **`-1.3928 [-2.4376, -0.4346] mnat`**（逐点负向反转，`p_2s = 0.00704`）——严格证伪“固定共同权重下存在普适排序”；同时与总效用 `ΔU_full`（`VGGT-L: +0.5320 [+0.3461, +0.7215] nat`、`DINOv2-B: +0.2519 [-0.0066, +0.5156] nat`）明确分离！
- **共享 `N = 100` 物体跨骨干一致度（非 200 独立样本！[r57_cross_backbone_concordance.csv](../../../experiments/R57-A1_archival_reverify/r57_cross_backbone_concordance.csv)）**：
  - **双正 (`++`)**：`50` 个物体；**方向相反**：`36` 个（`25` 个 `VGGT+/DINO−` + `11` 个 `VGGT−/DINO+`）；**双非正 (`--`)**：`14` 个；`Pearson r = 0.4535`，`Spearman ρ = 0.3950`。
  - 精确负尾分位数（`mnat`）：`VGGT-L` `min -6.33 / p05 -2.91 / p10 -1.81 / p25 -0.0014 / med +1.98 / p75 +4.31 / p90 +6.98 / max +13.22`；`DINOv2-B` `min -13.33 / p05 -6.41 / p10 -5.20 / p25 -1.10 / med +1.75 / p75 +5.30 / p90 +9.21 / max +24.21`。
- **识别能力差距明细（[r57_recognition_gap_table.csv](../../../experiments/R57-A1_archival_reverify/r57_recognition_gap_table.csv)）**：盲验 `LA − QG`：`VGGT-L` `ΔAcc1 = +11.27 [+6.44, +16.31] pp`, `ΔAcc3 = +12.19 [+6.10, +18.58] pp`, `Δu1 = +0.655`, `Δu3 = +0.688 [+0.427, +0.953]`; `DINOv2-B` `ΔAcc1 = +9.25 [+4.02, +14.62] pp`, `ΔAcc3 = +10.44 [+3.56, +17.54] pp`, `Δu1 = +0.365`, `Δu3 = +0.225 [-0.153, +0.612]`。
- **核心解释图（已修复 Panel (b) `w=0.25` 纵轴无截断）**：[fig_R57_weight_regime_policy_map.png](../../../experiments/R57-A1_archival_reverify/fig_R57_weight_regime_policy_map.png) ｜ [PDF](../../../experiments/R57-A1_archival_reverify/fig_R57_weight_regime_policy_map.pdf)

![R57 Operating-Weight Policy Map](../../../experiments/R57-A1_archival_reverify/fig_R57_weight_regime_policy_map.png)

### 3. 补强一：真实非转盘多视角数据源资格核查与定型（`R57-M1 v2`, `0.0` GPU 分钟）
- 详见 [experiments/R57-M1_non_turntable_data_qual/DATA_QUALIFICATION_REPORT.md](../../../experiments/R57-M1_non_turntable_data_qual/DATA_QUALIFICATION_REPORT.md)。
- 对 `8` 个公开真实数据集完成官方协议、预训练清单重合与实样本检查：
  - **否决**：`MVImgNet`（数据受需填表的自定义 `Terms of Use` 约束，非开放 `CC BY-NC 4.0`，弃用非官方镜像）、`WildRGB-D`（直接位于 `VGGT-1B` 17 数据集训练清单内）、`CO3Dv2`（直接位于 `VGGT-1B` 训练清单内）、`GLDv2`（`train_clean` 位于 `DINOv2 LVD-142M` Table 15）、`SOP`（DEV 样本可视化暴露水印、白底渲染图及零件特写）、`VeRi-776`（需人工邮件审批）；`uCO3D`（`CC BY 4.0`，类转盘环拍轨迹，`20 GB` 块粒度）留作备选。
  - **选定 `Google Objectron`（Ahmadyan et al., CVPR 2021, 官方 **`C-UDA-1.0`** 协议，直连官方 GCS `storage.googleapis.com/objectron/`）**：① 在 `DINOv2` Table 15 与 `VGGT-1B` 17 数据集清单中**均无已知显式列出重合**；② 已从官方 `train` 分片实图核查 4 个类别（`chair/batch-46/2`, `cup/batch-45/30`, `camera/batch-9/1`, `shoe/batch-17/19`，永久排除出盲测集；其中 `2/4` 通过 `>=9` 视角门控），确认 100% 真实杂乱家居/零售场景、阴影、遮挡与大视差；③ 利用官方估计的 6-DoF ARKit/ARCore 3D 位姿（如原论文所述存在一定 AR 估计漂移，非零误差真值）与贪心最远点采样强制 **估计视角间最小成对夹角 `>= 10.0°`**（实测 `12.4°–17.6°` 估计最小成对夹角、`95.5°–111.3°` 总跨度），以过滤连续近重复帧；④ 利用官方 `train`（`11,671` 序列，R58 实测 `train` 筛选留存率）构造 `DEV-train / DEV-cal`，严格保留官方 `test`（`2,912` 序列；`test` 留存率无法在开封前于 DEV 验证，仅在 R59 一次性锁定时按实达标数执行）作为 **`OBJECTRON-BLIND-EVAL`（在 R58 锁定推送前零下载、物理不落盘）**，并明确披露单相机环拍模拟分布式多视角的边界。

### 4. 补强二：控制接收机识别能力的 DEV 配对干预设计（`R57-M2 v2`, `0.0` GPU 分钟）
- 详见 [experiments/R57-M2_capacity_match_design/CAPACITY_MATCH_DESIGN.md](../../../experiments/R57-M2_capacity_match_design/CAPACITY_MATCH_DESIGN.md)。
- 明确区分参数量匹配范围（仅 `2A` 等参数量，`2B` 刻意比较不等参数量的多视角融合头）与机制解释边界（匹配 `Acc3` 构成受控 `Acc3` 匹配对照，而非无条件完全因果隔离），补齐无合格候选退化规则、完整词典序平局打破、`2B` 精确单视角共享要求（同 `f_1`、同图库、同打分、同 `β_1`）及 `R53-v2` 精确三维定理条件（$\delta c < 2\delta b$、$\delta K(2K+\delta K)<0$、$2\delta b + 5\delta c > 0$）。

---

## 二、审计闭环与下一轮动作（自动接续 R58）
- **审计闭环状态**：经四轮独立只读 `xhigh` 审计（[v1](../reviews/R57_audit_codex.md) ｜ [v2](../reviews/R57_audit_v2_codex.md) ｜ [v3](../reviews/R57_audit_v3_codex.md) ｜ [v4](../reviews/R57_audit_v4_codex.md)），全部 `P0` 与 `P1` 项、全部数值、PDF 完整性、四子图纵轴 `Exploratory Pointwise 95% CI` 标注与 `STATUS.md` 链接均 100% 核验 `PASS`；最后一处 `P2`（`reverify_r55_and_common_w.py:472` 逐行控制台输出显式加注 `[exploratory pointwise]`、`pointwise_CI95`、`pointwise_p2s` 与 `ΔU_full` CI）已随本提交修毕并复跑验证。按“无新增证据停止重复审查、转向正文与实验”纪律直接结题推送 `R57` 并转入 `R58`。
- **下一轮（`R58`）立即并行推进**：
  1. **英文正文续写**：补齐 Sec. IV（完整定理 1–3 与严谨证明）、Sec. V（相关工作三层对照表）与 Sec. VI（ALOI 盲验 + `w=0.34` 反转 + 跨骨干一致度 + `Acc1/3` 差距，嵌入 Fig. 1 与 Fig. 2）并重编译 `paper/main.pdf`。
  2. **补强一 + 二联合 DEV 准备与锁定（`Google Objectron` `C-UDA-1.0`）**：仅下载官方 `train` 分片至私有缓存（`test` 分片 100% 零下载！），通过贪心 `>=10°` 最小成对 3D 夹角门槛筛选并锁定 `DEV-train` / `DEV-cal`，在 `DEV` 上完成真实 GPU 特征提取、补强一零样本/新域校准、补强二 `2A/2B` DEV 能力匹配筛选、H=16 位图冻结与真机预演，并通过独立 `xhigh` `R58-AUDIT-GO` 放行与方案 A 锁定推送。
