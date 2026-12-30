# 第 23 轮（`round23` · 新分工切换首轮：开放盲选新发现 + 双历史线索真实 AI 实证与资格核查）阶段 4 事前锁定实验协议（`R23_S4_PREREGISTERED_PROTOCOL.md`）

- **协议锁定性质与三轨并行边界**：
  1. 本轮为 `2026-12-30` 新持续执行指令生效首轮（第六周期第 3 轮），严格按规定将**零背景开放盲选新发现（`Track N`：`EXP-R23-01`）**与**历史线索跟进任务（`Track FU-1`：`EXP-R23-02`；`Track FU-2`：`R23_FU2` 渐进传输跨粗类歧义资格核查）**分列推进、独立分配资源、分开汇报，绝不将历史跟进冒充盲选发现，也绝不让跟进任务挤占新问题的独立实验资源。
  2. 本协议在运行任何第 23 轮正式开发集（`--mode dev`）实验前一次性提交 Git 锁仓；整个阶段 4 执行、阶段 5 独立只读 `xhigh` 法医审计与阶段 6 发布期间，所有受控协议、统计核心、数据准备与实验源码文件必须保持 **`0` 字节改动**，所有四套新建确认留出集（`*_confirm_holdout.json`）与全历史留出集严格保持 **`100% SEALED_NOT_RUN`（`0` 次打开、`0` 个传感器或图像浮点数解析）**。
  3. **单线程确定性与历史法医缺陷永久闭合**：统一设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`，通过 `CallLevelSeedLedgerR23`（`R23_CHILD_RNG_V1`）管理全部伪随机流；永久闭合 `R17-F03/F31..F45`（零留出集读取重建历史排除并纳入 R1 更宽 `441` 图隔离集、实测视觉包 SHA-256 同一性、四因子正交剥离、发送端直接回答强对照与独立目标域校准池）及 `R22-F01..F19`（禁用无阻尼 IRLS 改用 L2 正则凸 `L-BFGS-B`、严格 `fit-only` 选列与分位非并列检查、同族接收机融合控制、逐终端消息熵非坍缩门禁）。

---

## 一、`EXP-R23-01`（`Track N` 盲选新发现第 1 名 `R23_BLIND_P4` 第一题，初排 `86/100`）：即时决策损失约束下发送端有限记忆对跨终端环境变化可检测性、检测时延与在线切换收益的分离检验

### 1.1 会改变去留的科学问题、竞争解释与移除通信约束后的变化
- **一句话科学问题（不含模型名称）**：当两个带宽受限终端各自观测同一过程的部分冗余线索、接收端在事后才获得真实结果标签时，在严格限制变化前即时决策损失的前提下，发送端 `1 bit` 历史记忆（延迟一步补发旧私有线索）能否识别所有零损失无记忆编码永久漏检的跨终端关系变化，并在真实多子系统物理工业流上将检测优势转化为固定误报率下的更短检测时延或更高的在线决策准确率？
- **拿掉通信约束后的变化**：若解除每端每步 `1 bit` 的上行容量限制（`UB_Full3Bit_NoCommLimit`，每步直传 `(X_t, B_t, C_t)`），接收端在每一时刻均可同时维持最优即时推断并观测完整跨终端配对 `(B_t, C_t, Y_t)`，即时决策与跨终端变化学习之间的资源冲突及 `1-bit` 补发记忆的特殊价值恒等消失。
- **两种竞争解释与相反预测**：
  - **解释甲（同一事件跨终端证据配对机制）**：变化主要发生在同一时刻两子系统私有线索 $(B_t, C_t)$ 与结果 $Y_t$ 的联合耦合结构上；在 `2 bits/step` 上行约束下，对齐补发上一时刻私有线索 `P4_Stale1Bit_Aligned`（奇数步 `(B_t, X_t)`、偶数步 `(X_t, C_{t-1})`）在不牺牲即时 `X_t` 预测的同时恢复同事件配对 $(B_{t-1}, C_{t-1}, Y_{t-1})$，显著优于零记忆最新上报 `B0_LatestOnly_0Mem`、错位滞后缓存 `C1_Stale1Bit_Misaligned`（偶数步发 `C_{t-3}`）及同误报率下的无记忆周期探测 `KB1_MemorylessProbe_CUSUM`。
  - **解释乙（单端边缘漂移或跨时刻慢动态足够解释——即提案第一放弃条件）**：真实物理流中的工况切换要么已经伴随单端边缘/即时错误率显著变化（使 `B0_LatestOnly_0Mem` 无需跨端配对即可提前检出），要么高度自相关使错位缓存 `C1_Stale1Bit_Misaligned` 与对齐补发表现无异，或者无记忆低频探测 `KB1_MemorylessProbe_CUSUM` 在计入切换误报代价后取得同等或更高的在线累计准确率。

### 1.2 轨道设计与参比方案（对齐每端 `1 bit/step` 上行、接收端族与 `cal` 误报率）
1. **轨道 A（三项精确解析枚举与序贯检验边界核验）**：
   - `A1`：穷举对称二元信源全部 $16\times 16 = 256$ 对确定性无记忆单步编码，核实变化前达最优 `70%` 准确率的 `60` 对编码 `100%` 满足观测 `KL == 0` 且 `TV == 0`；核实无记忆公开时间混合在平均即时损失 $\delta = 0.70 - \overline{\mathrm{Acc}}_0$ 下的最大单步散度线性斜率上界 $\overline{D}_{\mathrm{memoryless}}(\delta) \le 3.406564\,\delta\text{ bits/step}$，而 `1-bit` 记忆 `P4_Stale1Bit_Aligned` 在 $\delta = 0$ 处达到 $\overline{D}_{\mathrm{memory}} = 0.197908\text{ bits/step}$（无记忆探测须牺牲 $\delta_{\mathrm{cross}} = 5.8096\text{ pp}$ 即时准确率方可追平该散度率）；
   - `A2`：核实盲评 `19` 对矛盾事件检验（误报率 `4.5599%`、零噪声检出率 `100%` vs 原提案 `30` 对二项检验 `4.9369% / 97.4384%`），并在标签噪声 $\eta \in \{0.0, 0.02, 0.05, 0.10\}$ 与共享线索不一致率 $\xi \in \{0.0, 0.02, 0.05\}$ 下通过匹配 `240` 步零假设存活率 `95%`（等效 `ARL0 >= 500` 步）的精确对数似然比 Page-CUSUM 比较检测时延；
   - `A3`：检验盲评边界三（严格 `70%` 零损失保持与有限时域自动切换冲突）：在 $T=240$ 步（含无变化世界 $\tau=\infty$ 与变化世界 $\tau=60$）上定量测量 `P4_Stale1Bit_CUSUM_Switch`、`B0`、`C1_Misaligned` 与 `KB1_MemorylessProbe`（$\delta=1.0\text{ pp}$）的变化前误切换损失与变化后在线净收益。
2. **轨道 B（双零重叠真实工业多子系统流式实测：`DS-EXT-UCI-STEEL-ENERGY-851` `val=32` 段 & `DS-EXT-UCI-GAS-TURBINE-551` `val=32` 段，零半合成标签生成）**：
   - 严格仅在 `fit` 集训练 L2 正则凸 `L-BFGS-B` 共享 `1-bit` 预测器 $X_t$、两终端私有残差 `1-bit` 量化器 $B_t, C_t$（强制 `fit` 与 `cal` 逐终端熵 $H_{\mathrm{emp}} \ge 0.30$ bits）、五态安全条件似然比表与同族离散贝叶斯决策表；严格在 `cal_null_regime0_episodes`（`16` 条纯变化前流）上将所有方案的 Page-CUSUM 报警门限 $h_{\mathrm{scheme}}$ 统一校准至相同经验零假设误报分位（`90%` 分位，目标误报率 $\le 12.5\%$），并在 `cal_transition_episodes`（`24` 段）上锁定 `KB1` 最优无记忆探测周期 $P^\star \in \{4, 6, 8, 10\}$；
   - 在未见 `val_transition_episodes`（两库各 `32` 段独立物理工况切换流，精确 $2^{32}$ 符号翻转）上一次性配对比较 `B0_LatestOnly_0Mem`、`P4_Stale1Bit_Aligned`、`C1_Stale1Bit_Misaligned`、`KB1_MemorylessProbe_CUSUM`（及计入 `1-bit` 下行模式切换信令后的在线自动切换准确率）与无通信约束参照 `UB_Full3Bit_NoCommLimit`。

### 1.3 预注册门禁（`G1–G7`）
- **`G1`（数据零重叠与留出集零触碰）**：两数据集跨划分行/年份零交集，`HoldoutZeroAccessMonitorR23` 全程 `0` 违规；
- **`G2`（`fit-only` 非退化、逐终端消息熵非坍缩、同族接收机与双遍重复性）**：`X_t, B_t, C_t` 在 `fit` 与 `cal` 集上的经验熵均 $\ge 0.30$ bits，`fit` L-BFGS-B 全部收敛（$\|\nabla\|_\infty \le 10^{-4}$），全部参比方案共享同族离散贝叶斯接收机且在 `val` 双遍独立重放 `max_abs_diff == 0`；
- **`G3`（逐主对比独立统计功效）**：两数据集 `val`（各 `32` 段）上主时延对比 `Delay(B0) - Delay(P4)` 与 `Delay(KB1) - Delay(P4)` 非零差异段数均 $\ge 10$；
- **`G4`（主数据集 `Gas Turbine #551` 零即时损失下的检测时延优势，直接检验提案第一放弃条件）**：在 `Gas Turbine #551` `val`（`32` 段）上，`P4_Stale1Bit_Aligned` 变化前即时准确率不低于 `B0_LatestOnly_0Mem`（差值 $\ge -0.50\text{ pp}$），且变化后平均检出时延相对 `B0_LatestOnly_0Mem` 缩短 $\ge 1.50$ 步（单侧 97.5% Bootstrap LCB $> 0$，精确 $2^{32}$ 符号翻转 $p \le 0.025$；若单端 `B0` 已能同样快检出，则触发提案放弃条件判 `G4` 失败！）；
- **`G5`（事件对齐判别与击败无记忆周期探测强基线 `KB1`）**：在 `Gas Turbine #551` `val` 上，`P4_Stale1Bit_Aligned` 检出时延严格短于错位缓存 `C1_Stale1Bit_Misaligned`（排除慢自相关解释）且在平均总比特预算一致下显著优于或在线总准确率显著击败无记忆周期探测 `KB1_MemorylessProbe_CUSUM`（单侧 LCB $> 0$，$p \le 0.025$）；
- **`G6`（检测优势转化为计入 `1-bit` 下行切换信令后的在线决策净收益）**：自动切换后 `P4` 的全段在线决策准确率显著高于不切换的 `B0_LatestOnly_0Mem` 至少 `1.00 pp`（单侧 LCB $> 0$，$p \le 0.025$）；
- **`G7`（跨工业领域 `Steel #851` 复现）**：在 `Steel #851` `val`（`32` 段）上，`P4_Stale1Bit_Aligned` 相对 `B0_LatestOnly_0Mem` 与 `C1_Stale1Bit_Misaligned` 复现显著检出时延缩短（精确 $2^{32}$ 单侧符号翻转 $p \le 0.025$）。

---

## 二、`EXP-R23-02`（`Track FU-1` 历史跟进任务一，承接 `EXP-R17-03` 与 `R17-F31..F45`）：真实视觉骨干上低比特筛选前摘要的四因子正交解耦、发送端直接回答强基线与目标域小样本校准

### 2.1 会改变去留的科学问题、竞争解释与预注册判别结构
- **一句话科学问题（不含模型名称）**：在查询已知且带宽仅允许传输局部视觉裁剪的场景下，发送端在丢弃整幅图像前附带的极低比特摘要究竟是因为保留了**同读出尺度下的整图周边上下文**而提升判别，还是仅仅源于**特征读出池化差异、同模型择优偏差或直接传递了问题答案本身**——且其跨数据库迁移时的对数损失退化能否在不触碰测试集的目标域极小样本（`4` 对 / `16` 对）温度—偏置重校准下在所有参比方法同享同等校准预算时被消除并继续保持正净增益？
- **四项严格对应总指令第三节的实验模块**：
  1. **模块一（总指令 3.1：R17 已暴露开发数据复算与 `{1, 2, 3, 4}` bit 合并档位 vs 重学量化器对照，仅用于复现与生成假设）**：在 R17 开发集上完整复算纯视觉 `{1,2,3,4}` bit 直接合并原 `16` 档（`b_k = b_4 >> (4-k)`）与在 R17 `cal` 上重新学习 `2^k` 档折外分位量化器的排序（`AUROC`）和对数损失（`log-loss`）；
  2. **模块二（总指令 3.2：全新零历史暴露 `DS-COCO2017-DISENTANGLE-R23` 与 `DS-OPENIMAGES-DISENTANGLE-R23` 真实双骨干 `CLIP ViT-L/14` & `SigLIP2-B/16` 四因子正交剥离）**：
     - 固定完全相同的选中窗口 $k^\star$、经 SHA-256 逐包核验完全一致的视觉 JPEG 包、相同的 `MaskCLIP 16x16` 特征层、相同的 `224x224` 整图坐标尺度与相同的 `4x4` 双线性窗口池化规则，正交对比 **`FullSurround_SameReadout_4b`（可见周边）** vs **`MaskedSurround_SameReadout_4b`（窗口 $k^\star$ 外部像素全部置为 CLIP 均值 RGB 屏蔽周边）** vs **`IsoCrop_CLS_4b`（孤立裁剪送入 CLS 塔）**；
     - 正交对比三种选区器：**同模型选区 `Sel_SameCLIP`** vs **异构独立模型选区 `Sel_IndepSigLIP2`**（由 `SigLIP2` `14x14` 稠密图独立选出 $k^\star_{\mathrm{Sig}}$，消除选区与打分同源偏差 `R17-F33`）vs **预先固定中心区域 `Sel_FixedCenter`**（`0` 空间索引比特）；
     - 固定局部裁剪空间分辨率为 `96x96`，单独改变无损原像素 vs JPEG 质量 `q in {35, 55, 75, 95}`，并与原始裁剪分辨率对比（闭合 `R17-F34`）；
     - 精确 `1:1` 类别平衡下单独报告仅靠 **`query_name`（恒 `50.000000%`）**、仅靠**空间坐标 `(cx*, cy*)`** 与仅靠 **`6-bit` 区域索引 `k*`** 可达的基线成绩；
  3. **模块三（总指令 3.3：发送端直接回答强对照、等新增比特直投视觉载荷与上传后才知新问题的零查询泄漏表示）**：
     - 显式核算发送端知晓查询时点、`6-bit` 区域索引（同时列明精确位打包 `+6 bits` 与整字节对齐 `+8 bits`，闭合 `R17-F43`）、模型共享与计算墙钟开销；
     - 正面对决：**`DA_1Bit_Decision`（发送端 `1 bit` 直接判决）**、**`DA_4Bit_Posterior`（同 `4-bit` 预算发送端融合后验置信度）**、纯摘要 `{1..4} bit`、纯视觉 `B1`、摘要加视觉 `Vis+FullSurround_{1..4}b`、**把相同小额新增预算直接给视觉载荷 `Vis_MatchedExtra32Bit_CropJPEG`（每图至多 `+32 bits = 4 bytes` 自适应提升局部 JPEG 质量）**、高成本视觉参考 `JPEG q=75 / q=95`；
     - **上传后才知新问题场景（`UnknownQuery_Agnostic16Bit` vs `UnknownQuery_PureVisual`）**：发送端在完全不知查询词（`0` 查询输入）时按查询无关显著性选区并附带仅在 `cal` 图像上无监督学习的 `16-bit` 全局 PCA 量化视觉上下文向量，检验无查询泄漏下的跨问题复用能力；
  4. **模块四（总指令 3.4：严格分离的目标域 `OpenImages` 校准池 `{0, 4, 16}` 对样本配对校准对比）**：
     - 在与 `oid_indomain_cal`、`oid_val` 及 `oid_confirm_holdout` 100% 零交集的独立目标域校准池 `oid_target_cal_pool`（`64` 对 = `128` 张原图）上，抽取 `R = 50` 组配对随机子集，使**所有参比方法享有完全相同的 `0` 样本、`4` 对（`8` 图）与 `16` 对（`32` 图）目标域标签及相同的 L2 正则温度—偏置逻辑校准预算**，在同一批未见 `oid_val`（`120` 对 = `240` 图）上配对评估跨库 **对数损失（主指标）**、`AUROC`、`10-bin ECE`、`cal` 固定 `80%` 召回阈值下的误报率与实际召回率，并同时报告**配对 `pair_id` 聚类 Bootstrap** 与**按 `query_name` 问题类别聚类 Bootstrap 敏感性**（明确声明双骨干共享同一批照片，不计为两次独立外部验证）。

### 2.2 预注册门禁（`G1–G7`）
- **`G1`（全历史零重合［含 R1 更宽 `441` 图隔离集］、零留出集读取与精确 `50.0%` 名称平衡）**：`COCO` 与 `OpenImages` 四划分零交集、全对 `8x8` 灰度余弦 `< 0.990`、`HoldoutZeroAccessMonitorR23` 全程 `0` 违规；
- **`G2`（实测视觉包 SHA-256 逐字节同一性、非坍缩与全样本双遍推理重复性）**：`B1` 与所有附加 `4-bit` 分支的视觉 JPEG 数据包 `100%` 经 SHA-256 摘要实测一致（闭合 `R17-F41`），域内 `cal` 基线准确率 $\ge 62\%$，且 `COCO val` 全 `320` 次查询双遍 GPU 推理 `max_abs_diff <= 1e-6`；
- **`G3`（逐主对比独立统计功效）**：`COCO val`（`160` 对）与 `OpenImages val`（`120` 对）主对比非零配对数均 $\ge 20$；
- **`G4`（同读出尺度屏蔽周边干预 + 异构独立选区下的纯周边上下文净收益，闭合 `R17-F32/F33`）**：在 `COCO` 与 `OpenImages` 域内 `CLIP` 上，① 固定完全相同 `MaskCLIP 16x16` 窗口读出时，`Vis + FullSurround_4b` 相对屏蔽周边的 `Vis + MaskedSurround_4b` 取得显著对数损失改善（均值 $\ge 0.010\text{ nats}$，单侧 97.5% LCB $> 0$，$p \le 0.025$）；② 换用独立异构选区器 `Sel_IndepSigLIP2` 后，`Vis + FullSurround_4b` 相对同选区纯视觉仍保持显著对数损失改善（单侧 LCB $> 0$，$p \le 0.025$）；
- **`G5`（已知查询下与发送端直接回答 `DA_4Bit_Posterior` 及同预算直投视觉 `Vis_MatchedExtra32Bit` 的支配性边界检验）**：`Vis + FullSurround_4b` 必须显著优于 `Vis_MatchedExtra32Bit`（单侧 LCB $> 0$，$p \le 0.025$），**且必须严格检验其是否能在已知查询上击败发送端直接回答 `DA_4Bit_Posterior`（或纯 `4-bit` 摘要）至少 `0.010 nats`**（按总指令 3.3：若简单直接回答已满足或支配已知查询准确率/对数损失，则 `G5` 如实判负，明确将复杂“视觉+摘要”方案收窄至需要保留局部视觉像素供人工复核或上传后未知新查询复用的场景！）；
- **`G6`（独立目标域 `16` 对同预算校准后的跨库 `COCO -> OpenImages` 对数损失净收益）**：在所有方法同享 `16` 对目标域温度—偏置校准的公平条件下，跨库 `CLIP` 与 `SigLIP2` 上 `Vis + FullSurround_4b` 相对同样经 `16` 对校准的纯视觉 `B1` 及 `Vis + MaskedSurround_4b` 均取得严格为正的对数损失改善（均值 $\ge 0.015\text{ nats}$，配对与类别聚类 97.5% LCB 均 $> 0$，$p \le 0.025$）；
- **`G7`（上传后未知查询零泄漏场景的查询无关上下文净增益）**：在发送端 `0` 查询输入的后上传新问题评测中，`UnknownQuery_Agnostic16Bit` 在双库上均显著优于同选区纯视觉 `UnknownQuery_PureVisual`（单侧 LCB $> 0$，$p \le 0.025$）。

---

## 三、机器核验可执行常量块（`R23_EXECUTABLE_CONSTANTS_JSON`）

<!-- R23_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R23_01": {
    "experiment_id": "EXP-R23-01",
    "num_memoryless_rules_256": 256,
    "optimal_pre_acc_zero_kl_rules": 60,
    "theory_pre_acc_opt": "7/10",
    "theory_post_acc_joint_opt": "4/5",
    "contradiction_min_pairs_alpha005": 19,
    "cusum_target_null_quantile": "9/10",
    "probe_periods_grid_csv": "4,6,8,10",
    "min_encoder_entropy_bits": "3/10",
    "steel851_val_episodes": 32,
    "gt551_val_episodes": 32,
    "min_discordant_episodes": 10,
    "max_allowed_pre_acc_drop_pp": "1/2",
    "min_delay_reduction_steps_gt551": "3/2",
    "min_online_acc_gain_pp": "1/1",
    "n_bootstrap": 4000,
    "alpha_each_tail": "1/40"
  },
  "EXP_R23_02": {
    "experiment_id": "EXP-R23-02",
    "coco_cal_pairs": 80,
    "coco_val_pairs": 160,
    "oid_indomain_cal_pairs": 60,
    "oid_target_cal_pool_pairs": 64,
    "oid_val_pairs": 120,
    "pool_m64": 64,
    "crop_side_fraction": "7/20",
    "global_preview_px": 32,
    "local_crop_px": 96,
    "full_frame_px": 224,
    "jpeg_quality_global": 35,
    "jpeg_quality_crop": 55,
    "jpeg_quality_high_ref": 75,
    "jpeg_quality_ultra_ref": 95,
    "matched_extra_visual_max_bytes": 4,
    "spatial_index_bits_exact": 6,
    "spatial_index_bits_byte_aligned": 8,
    "sender_summary_max_bits": 4,
    "agnostic_pca_dims": 8,
    "agnostic_bits_per_dim": 2,
    "oof_folds_cal": 5,
    "target_cal_repeats": 50,
    "min_cal_b1_acc": "31/50",
    "min_discordant_pairs": 20,
    "min_surround_logloss_gain_nats": "1/100",
    "min_direct_answer_margin_nats": "1/100",
    "min_calibrated_cross_gain_nats": "3/200",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R23_EXECUTABLE_CONSTANTS_JSON_END -->
