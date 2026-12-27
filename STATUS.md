# 语义通信自主科研探索进展（STATUS.md）

## 最新动态总览
- **任务标识**：`autonomous-semcom-labnew-20261227`（主代理：Antigravity 科研负责人）
- **最新完成轮次**：`R002`（已完成全部 6 个阶段、三项外部新模态真实实验、三路独立法医复算与归档推送；本轮 `0 / 3` 晋级，按高标准零凑数全部归档淘汰，三套锁定留出集 100% 未触碰）
- **当前运行轮次**：`R003`（运行中 — 阶段 1：专门推翻常见直觉、寻找非单调反例与异常现象的四路盲态独立探索）
- **最近更新时间**：`2026-12-28 00:56 (UTC+8)`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`（起点提交 `f6bbbabbcf3acc8ab25195c87980d93a0a9a6634`，全程唯一推送与远端核验目标 `refs/heads/feat/autonomous-semcom-labnew`）
- **滚动算力账单**：当前 `6.0 GPUh` 窗口累计消耗 **`0.215 GPUh`**（`R001` `0.153 GPUh` + `R002` `0.062 GPUh`，占 `3.58%`）。

### 最新关键发现（R002“单包自包含刺客定律”与两个意外反常线索）
1. **神经音频 RVQ 粗层丢包残差几何（`R002-EXP1`，`Mini-LibriSpeech` `16` 名开发说话人 + 冻结 `EnCodec 24 kHz`）**：
   - 推翻了“粗层丢包后完好细层因反向过冲纠偏而有害（`Cand-2`）”与“遇首个丢层即前缀截断（`Prefix-Truncate`）”双重假说：虽然 `74.12%` 擦除窗口存在负残差内积 $\langle e,u\rangle < 0$，但细层自身正交新息能量 $\|u\|^2$ 在 `99.43%` 潜空间窗口与 `99.02%` 真实解码波形中占绝对主导（`Interp-KeepAll` `+8.36 dB` vs `Interp-DropFine` `-0.31 dB`；粗层零填充下保留细层 `+5.64 dB` 亦远胜前缀截断 `+0.37 dB`），`27/27` 个条件 Wiener 分箱一致选 $\alpha=1.0$（独立审计 $E_{\max}=5.55\times 10^{-17}$）。
2. **主动双目立体采集 vs 单包自包含双目多描述（`R002-EXP2`，`Middlebury Stereo` `2005+2006`）**：
   - 高清单视角双包确实具有强正超模立体互补（候选区 $\Gamma_P = +18.47\text{ pp}$，净立体三角化交互 $I_{\mathrm{stereo}} = +19.77\text{ pp}$），但同为 `8,192 B/包` 的 `Killer-Stereo-MultiDescription`（每包自带 `0.60–0.67×` 双视角多描述，$\Gamma_{\mathrm{MD}} = -45.34\text{ pp}$）在 `8/8` 评估场景、全部共损相关性 $q\in[0,0.5]$ 上严格占优，使真实 $q$ 的自适应增益归零（独立审计核验 `90/90` 二进制包，$E_{\max}=2.84\times 10^{-14}$）。
   - **意外反常线索（驱动 `R003`）**：在 `2006_Midd2` 等场景中，**同时收到两个无误码不同尺度多描述包做像素平均（`Bad2 = 53.31%`）反而比仅用单包 `M1`（`44.44%`）恶化 `+8.87 pp`**（多尺度重采样相消涂抹立体对应峰值）。
3. **未知查询原始图表 PNG 中央凹阅读 vs 数字 OCR 布局索引（`R002-EXP3`，`ChartQA` 原始 PNG，零 CSV 暴露）**：
   - 在双时隙 `1,400 B/包` 下，首包低清 WebP 概览因模糊文字仅提升反馈命中率 `+5.69 pp`（CI 跨零），而发送端在线 `RapidOCR + zlib` 数字布局（布局均值 `314.4 B` + 高清 ROI，总前向 `2,674.6 B`）在可读集（`97.56%` vs `9.76%`）与 `806` 题未筛选全集（`15.76%` vs `2.17%`）全面胜出（独立审计核验 `5,432` 个实包，$E_{\max}=0.0$）。
   - **结构性盲区发现（驱动 `R003`）**：数字布局 `98.63%` 的净优势来自原图直接可读文字保真，而其余 **`84.24%` 涉及无数值标签几何插值、连续曲线走势与跨项组合的视觉任务**仍无法被轻量 OCR 布局解决。
4. **投机解码次可加耦合兼容性定理（第 3 阶段解析发现）**：严格证明当纠错码长满足三角不等式 $c(i,k)\le c(i,j)+c(j,k)$ 时，始终存在同时达到最大草稿接受率 $1-\operatorname{TV}(p,q)$ 与最小期望纠错码长的最优耦合。

### 尚未解决的核心问题（跨 R001–R002 沉淀，交由 R003–R004 攻坚）
1. **第一层已确认留出集效应的坍缩前拯救**：`R001-EXP1` 已在 `9,032` 张 `SVHN` 留出池确认等后验负惊奇度偏置（$\hat\beta_S = -1.291$）与高冲突视觉罕见事实翻转（`60.2% -> 12.7%`）；什么坍缩前多假设或非破坏性机制能在不损失感知质量下救回罕见事实？
2. **反直觉非单调反常与高熵非文本几何保真（`R003` 核心）**：在 `300 B` 文本/OCR 侧信道无法替代的连续几何、拓扑连通性、立体对应与混合语音上，何时“多收一个合法包 / 更高平均质量 / 更细局部 CSI”反而严格劣化下游事实决策？

### 下一轮（R003：推翻常见直觉与寻找反例专场）正在执行的任务
- `R003-A`（运行中）：多包/多尺度合法描述合并的相消干涉反常（“双包全到劣于单包”）与真实辅助提示拖累反例。
- `R003-B`（运行中）：接收端非单调信噪比/码率陷阱、感知-失真改善伴随拓扑/计数撕裂及多样本平均嵌合体悖论。
- `R003-C`（运行中）：第二层精细 CSI/反馈诱发冻结模型分布失配及尾部/时序一致性下“突发共损反胜独立丢包”悖论。
- `R003-D`（运行中）：超越 `300 B` OCR 摘要的高熵非文本媒体反常（无标签连续曲线极值削平、重叠语音在神经 RVQ 下的弱声源静默吞噬相变）。

---

## 历轮研究索引（仓库相对链接）

| 轮次 | 主题定位 | 当前状态 | 轮次主报告 | 代码、脚本与配置 | 结果摘要、数据说明与诊断图 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `R001` | 第一轮：全面发散、历史数据法医清查、刺客基线证伪与 `SVHN` 等后验事实抹除留出确认 | **已完成** | [rounds/R001/REPORT_zh.md](rounds/R001/REPORT_zh.md) | [exp1](rounds/R001/exp1_matched_posterior_surprisal/) · [exp2](rounds/R001/exp2_sd15_progressive_hysteresis/) · [exp3](rounds/R001/exp3_chartqa_packet_voi/) · [exp4](rounds/R001/exp4_multiwoz_atomic_census/) · [scripts](rounds/R001/scripts/) | [PREREGISTRATION_zh.md](rounds/R001/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R001/DATA_SPLITS_zh.md) · [STAGE5_CONFIRMATION_LOCK_zh.md](rounds/R001/STAGE5_CONFIRMATION_LOCK_zh.md) · [fig_r001_diagnostic.png](rounds/R001/figures/fig_r001_diagnostic.png) · [exp1_holdout](rounds/R001/exp1_matched_posterior_surprisal/holdout_confirm_summary.json) |
| `R002` | 第二轮：跨领域新机制迁移压力测试与“单包自包含表示”刺客定律（语音 RVQ、主动双目、原始图表 PNG，全员严审淘汰） | **已完成** | [rounds/R002/REPORT_zh.md](rounds/R002/REPORT_zh.md) | [exp1](rounds/R002/exp1_encodec_rvq_geometry/) · [exp2](rounds/R002/exp2_middlebury_active_stereo/) · [exp3](rounds/R002/exp3_chartqa_foveated_aoi/) · [scripts](rounds/R002/scripts/) | [PREREGISTRATION_zh.md](rounds/R002/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R002/DATA_SPLITS_zh.md) · [fig_r002_diagnostic.png](rounds/R002/figures/fig_r002_diagnostic.png) · [splits_exp1](rounds/R002/splits_exp1_cert.json) · [splits_exp2](rounds/R002/splits_exp2_cert.json) · [splits_exp3](rounds/R002/splits_exp3_cert.json) |
| `R003` | 第三轮：专门推翻常见直觉，寻找非单调反例与高熵非文本几何/音频异常 | **运行中（阶段 1/6）** | `rounds/R003/REPORT_zh.md`（待生成） | `rounds/R003/`（进行中） | 待阶段 4–5 验证后归档 |
| `R004` | 第四轮：集中挑战前三轮幸存者 + 四轮导师汇报比较报告 | 计划中 | `rounds/R004/REPORT_zh.md`（计划中） | `rounds/R004/`（计划中） | 计划中 |
