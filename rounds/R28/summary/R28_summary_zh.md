# 第 28 轮研究摘要（第 7 循环 · 第 4 轮：幸存者挑战与跨数据集外部迁移首战）

- **轮次定位**：第 7 循环第 4 轮（`R28`：集中挑战前三轮及前序领跑幸存者，审计数据隔离、算力红线与强基线，并交付第 7 次四轮导师比较报告）
- **绑定裁决**：
  - `R28-C1`（`DINOv2-wReg-B` 定律 22/24A 阶段 3B 官方 `ALOI-VIEW` 跨数据集迁移）：**`INVALID_OR_KILL_STOP` / `KILL_STOP_RESOURCE_BREACH`（维持原判）**——在 `S1` 阶段触发累计墙钟时间越界（进程内 `85.0786 s` / 外部监管 `99.0417 s` > `60.000 s` 阶段上限）并伴随预处理等价性检查失败（`0.9881 < 0.995`），`S2–S5` 全部 `NOT_RUN`；零私自重试，`ALOI-CONFIRM` 未发现任何启封或窥视证据（须在独立保管核验前继续封存），原有 `18` 组锁定确认集严格保持 `0/18` 触碰。
  - `R28-C2`（`VAR-d16` 定律 25 对比 `432` 比特软输入短码）：**`DEFERRED_SOFT_FEC_NOT_RUN`**（`R28-REV` 26/40 分，0 GPU 授权，须先完成真实短码软译码库基准资格核验）。
  - `R28-C3`（`EnCodec` 感知加权双深度束搜索）：**`KILLED_DESIGN_PERCEPTUAL_SEARCH_NOT_RUN`**（`R28-REV` 18/40 分，0 GPU 授权）。
- **核心证据入口**：
  - 反方审查与修正案：[R28_adversarial_review.md](../reviews/R28_adversarial_review.md) ｜ [R28_S2_amendment_codex.md](../reviews/R28_S2_amendment_codex.md)
  - 独立跨模型法医审计（`agy-codex --effort xhigh --read-only`）：[R28_audit_C1_codex.md](../reviews/R28_audit_C1_codex.md)
  - 实验执行报告与外部哈希台账：[PILOT_REPORT.md](../../../experiments/R28-C1_aloi_phaseb_dinov2/PILOT_REPORT.md) ｜ [sha256_ledger.json](../../../experiments/R28-C1_aloi_phaseb_dinov2/sha256_ledger.json) ｜ [compute_charge.jsonl](../../../experiments/R28-C1_aloi_phaseb_dinov2/compute_charge.jsonl)
  - 离线数据保管脚本与清单：[prepare_r28_c1_aloi_custodian.py](../manifests/prepare_r28_c1_aloi_custodian.py) ｜ [aloi_calib_manifest.json](../manifests/aloi_calib_manifest.json) ｜ [aloi_confirm_manifest.json](../manifests/aloi_confirm_manifest.json)
  - 最具解释力可视化图：[fig_R28_most_explanatory.png](fig_R28_most_explanatory.png) ｜ [fig_R28_most_explanatory.pdf](fig_R28_most_explanatory.pdf)（脚本：[plot_fig_R28.py](plot_fig_R28.py)）
  - 本周期导师比较报告：[ADVISOR_REPORT_R25_R28_zh.md](ADVISOR_REPORT_R25_R28_zh.md)

---

## 一、五段式组会摘要

### 1. 原有判断
在 `R26-C1-P1FIX` 完成 `COIL-100` 阶段 3A 有序机制分解与两项文档/范围限定闭环（`P1-2` 解析合作上界限定、`P2-2` `R25` 缺失探针披露）后，领跑主线 `DINOv2-wReg-B` 定律 22/24A 最大的未解质疑是**外部泛化性**：所有经审计的实证均来自单一百类转盘库 `COIL-100`。`R28-REV` 审查组（`34/40` 条件授权）要求在全新官方独立库 `ALOI-VIEW`（`1,000` 个物理对象 × `72` 视角，严格按 `SHA-256` 排名物理切分为 `100` 个 `ALOI-CALIB`、`100` 个分阶段封存 `ALOI-CONFIRM` 与 `800` 个物理未解压 `RESERVED`）上执行单次 `<= 12.0` GPU 分钟的 Phase-B 迁移检验，并要求先由 `R28_S2_amendment_codex.md` 修正 `COIL M1` 基准精度（`6007/36000 = 0.1669`）与原 `[0.30, 0.85]` 区间交集为空的数学漏洞。

### 2. 意外现象
本轮暴露了两项在正式动用 `ALOI-CONFIRM` 前极具价值的工程与治理意外：
1. **启动与导入开销直接击穿 `S1` 阶段上限**：外部监管器记录显示，从进程启动到首条 `S1` 校验回执之间的未分项初始化间隔（导入 `torch`/`transformers`/`scipy` 及 CUDA 初始化）即耗去 **`66.8981 s`**，单该项便超出 `S1` 累计红线 `60.000 s` 达 `+6.90 s`；全流程进程内累计 `85.0786 s`、外部监管含退出清理累计 `99.0417 s`（实计 `0.027512` A800 GPU 小时）。
2. **预处理-精度组合等价性在黑色补边 `ALOI` 图像上失配**：在 `S1` 对 `8` 张 `ALOI-CALIB` 黑色上下补边（`192×144 → 192×192 → 128×128`）样本核对 `AutoImageProcessor`（FP32）与 GPU 双三次缩放 + `BF16` 推理特征时，最小 `CLS` 余弦相似度仅为 **`0.988095`**，低于从 `COIL-100` 沿用的 `0.995` 门禁（差额 `-0.006905`），直接抛出 `ValueError`。
3. **独立法医审计提前拦截了 `7` 项潜在 P0 工程与回执缺陷**：`R28_audit_C1_codex.md` 在核验 `8/8` 哈希一致、`CALIB/CONFIRM` `0` 重叠及未发现任何 `CONFIRM` 窥视的同时，通过静态全量代码审计捕获了执行脚本中尚未触发的 `7` 项 P0 级隐患（包含：阶段内缺少中途截断检查导致超限后仍继续执行 `18.04 s`、异常路径漏采 CUDA 峰值导致 `gpu_s=0.0`、事后手工覆写回执破坏原始追加不可变性、S2/S3 浮点均值边界反例 `[662,662,661,661,661]/7200`、Gate C 未冻结同一策略对比、INT8 字节流与 S5 导盘/复算覆盖不全，以及 `set_stop` 状态机在 `S5` 失败时可能吞掉错误）。

### 3. 竞争解释
- **对 `S1` 终止的归因辨析**：
  - 解释一（基础运行环境与协议工程缺陷）：共享并行文件系统上的 Python/PyTorch/Transformers 冷导入耗时叠加 `S1` 缺少外部逐阶段看门狗及 `BF16` 预处理路径差异导致 `S1` 失败，与 Law 22/24A 的科学真伪无关。
  - 解释二（潜在数据或工作点失效）：`ALOI-VIEW` 的黑色补边几何或暗背景分布可能天然改变 `DINOv2` 特征统计与等价性误差，从而影响后续光学工作点迁移。
- **对保管状态的审慎辨析**：现有日志与时间戳未见任何 `ALOI-CONFIRM` 被读取或窥视的迹象（`access_receipts.jsonl` 仅含 `DENIED_PRE_S2_CONFIRM_SEALED` 预检），但因本轮防火墙属于脚本内路径守卫且原始回执曾在事后重整，不能宣称“已完成系统级绝对物理封存认证”。

### 4. 判别证据
- **哈希与切分复算（`R28_audit_C1_codex.md` §1–§2）**：`sha256_ledger.json` 列出的 `8/8` 交付物字节数与 `SHA-256` 全部一致；离线保管器生成的 `ALOI-CALIB`（排名 `1–100`，`7,200` 图，`186,728,992 B`）与 `ALOI-CONFIRM`（排名 `101–200`，`7,200` 图，`187,703,567 B`）物理对象重叠 `0`、图像哈希重叠 `0`，余下 `800` 对象（排名 `201–1000`）按代码与清单记录未解压。
- **算力与时间线核对（§3）**：`supervisor_start_receipt.json`、`access_receipts.jsonl` 与 `compute_charge.jsonl` 五处 UTC/单调时钟偏差 `<= 38 μs`；`99.0417 / 3600 = 0.027512` A800 GPU 小时核算精确；采样到的 `peak_allocated_gib = 0.3225 GiB`、`peak_reserved_gib = 0.3340 GiB`（异常路径漏采后段推理峰值，已如实披露不可据此认证全生命周期峰值）。
- **理论对照独立复算（§4）**：审计方用精确整数独立重构了 `H=4/8/16` 的 `330 / 6,435 / 245,157` 类直方图与 `329 / 6,105 / 194,769` 类六统计量等价类（全量状态准确率 `0.743652 / 0.825058 / 0.907321` vs 六统计量 `0.740356 / 0.784056 / 0.781697`），并验证了 `729` 组合成构型上的有序分解与交互恒等式——明确该项仅确认数学公式自洽，不构成任何 `ALOI` 实证迁移证据。
- **R26 两项行政闭环核验（§5）**：`P1-2`（`CLOSED_BY_RESTRICTED_CLAIM`）与 `P2-2`（`CLOSED_BY_DISCLOSURE`）均已准确写入注册与报告。

### 5. 适用边界与处置决定
- **严格维持原证据等级，零夸大**：`R28-C1` 裁定为 **`INVALID_OR_KILL_STOP`（`KILL_STOP_RESOURCE_BREACH`）**。Law 22 与 Law 24A 的跨数据集迁移、机制分解、INT8 保真度及交织收益均**尚未完成验证**；继续保留 `R26` 在 `COIL-100` 上确立的 `PHASE_A_MIXED` 边界，**严禁**将本次资源硬停解释为“迁移成功”、“迁移失败”或“工作点不适用”。
- **最强反例 / 风险暴露**：若无 `S1` 硬停与 `xhigh` 法医审计，上述 `7` 项潜在 P0 漏洞（尤其是浮点均值边界反例与 Gate C 策略重校准偏差）可能在耗尽确认集之后才被发现，造成不可逆的数据污染；此次仅花费 `1.651` GPU 分钟即提前止损并保住了 `ALOI-CONFIRM` 零观测记录。
- **数据覆盖与未覆盖范围**：本轮仅下载并切分了官方 `aloi_red4_view.tar`（`1,913,379,328 B`，已登记至 [DATASETS.csv](../../../DATASETS.csv)），`S1` 仅核对 `100` 张并解码 `8` 张 `ALOI-CALIB` 图像；`ALOI-CONFIRM`（`100` 对象）与 `RESERVED`（`800` 对象）及 `18/18` 历史锁定确认集均零评估。跨数据集实证迁移仍属空白。

---

## 二、复现元信息、资源消耗与下轮队列

| 项 | 实际记录 |
|---|---|
| **代码基线（本地分支）** | `explore/semcom-lead-20261227`（R27 本地基线 `db4b81732ff65e80b94c2992116c1130df9fcdb5`；远端 Plan-A 基线 `94375f4fc4788f2d5f9734249c004affaa15f72f`，本轮闭环后将增量快进同步） |
| **关键执行命令** | 离线保管：`python rounds/R28/manifests/prepare_r28_c1_aloi_custodian.py`；GPU 1 监管启动：`CUDA_VISIBLE_DEVICES=1 python experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1_supervisor.py`；跨模型只读审计：`CUDA_VISIBLE_DEVICES='' agy-codex run --read-only --ephemeral -m gpt-6.3-astra --effort xhigh` |
| **本轮实耗算力** | `R28-C1`: **`1.651` A800 GPU 分钟（`0.027512` GPU 小时，GPU 1）**；`R28-C2/C3`: `0.0` GPU 分钟；`R28-DATA-PREP`（CPU 网络下载与校验）：`1,628.55 s` 墙钟、`0.0` GPU 分钟；`R28-REV` + `S2 修正案` + `R28-AUDIT-C1`：`0.0` GPU 分钟 |
| **累计滚动算力（R1–R28）** | **`1.5007 / 6.00` A800 GPU 小时（`90.04` / `360` GPU 分钟，余量 `75.0%`）** |
| **已入队并推进中的第 29 轮（第 8 循环·第 1 轮）** | `R29-A..D`（`16` 项洁净室发散）与 `R29-DEDUP`（`7` 篇近两年 arXiv 全文核验）及 `R29-REV`（`agy-codex --effort xhigh` 双盲审查）已完成：`R29-REV` 精准放行 **`Blind-5`（流式自回归语音接收机短时丢包后的语言学自条件因果持续性，31/40，`<= 15` GPU-min）** 与 **`Blind-3`（前向-反馈相关擦除信道下内容排序与隐式确认协议反转，28/40，纯 CPU `0` GPU-min）**，淘汰/搁置其余 `5` 项；将在本轮 Plan-A 同步核验完成后立即启动 `R29` 阶段四小规模验证。 |
