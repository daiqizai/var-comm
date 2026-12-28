# 第 36 轮中文组会摘要（第 9 循环第 4 轮：真实公开数据集中挑战与独立法医审计）

> **R36 三项真实数据 CPU 挑战均未达到预设晋级条件，晋级数为 0/3。独立审计从逐单位 CSV 复算确认了三项负向门控结果，同时发现预注册存证、部分实现一致性、完整解码计费及辅助诊断留档方面的缺陷。因此本轮结果保留为 DEV 阶段负向证据，三项实验均暂不具备完整预注册合规验收资格。未进行独立留出集确认。**

- **轮次定位**：第 9 大循环第 4 轮（集中挑战循环 9 全部头号近线候选，并在独立法医审计后收官第 9 次四轮导师比较报告 [ADVISOR_REPORT_R33_R36_zh.md](ADVISOR_REPORT_R33_R36_zh.md)）。
- **算力与隔离状态**：本轮实耗 **`0.0` A800 GPU 分钟**（累计 R1–R36 维持 **`1.8005 / 6.00` GPU 小时 = `108.03 / 360` GPU 分钟，余量 `70.0%`**）；全部原有 `18 / 18` 历史锁定确认集、`ALOI-CONFIRM`、`StatsBomb WC-2022` 与本轮三套新公开数据集的 `SEALED_HOLDOUT`（`MassBank 1,790` 群、`Fluvius 650` 户、`ETOPO 40` 陆块）均未做任何实验评估或确认。
- **原始证据链**：预注册与审查（[R36_survivors_challenge_dossier.md](../reviews/R36_survivors_challenge_dossier.md)、[R36_adversarial_review.md](../reviews/R36_adversarial_review.md) `xhigh`）、锁文件（[R36_PREREG_LOCK.json](../../../experiments/R36_PREREG_LOCK.json)）、独立法医审计（[R36_audit_codex.md](../reviews/R36_audit_codex.md) `xhigh`，三项逐单位 CSV 独立重构误差 $\le 2.08 \times 10^{-6}$）及核心可视化（[fig_R36_most_explanatory.png](fig_R36_most_explanatory.png)｜[PDF](fig_R36_most_explanatory.pdf)）。

---

## 一、三项真实数据挑战的审计校准结论（严格按 `R36-AUDIT` 第 8 节审定措辞）

### 1. `R36-C3`（`MassBank Europe 2026.03` 质谱指派市场松弛上界预筛）— `KILL_ALL_6_PRIMARY_CELLS`（审计：`INVALID_BUG_FOUND`，负向结论高可信）
> 在固定的 512 组 MassBank 参考库、600 个 DEV 化学分组、预处理后的峰质量与全谱归一化强度、固定查询支持集及参考峰独立可用率 0.70 条件下，六个 0.02 Da 主筛选单元的平均松弛差为 0.000146–0.000970，三源及以上连通分量的匹配得分占比为 0.98%–2.34%，均未达到 0.010 和 5% 的预设阈值。使用统一化学分组 bootstrap 重算后，最大单侧上界分别约为 0.001608 和 3.58%，筛选结论保持不变。审计发现质量容差边界浮点比较及跨单元重采样配对问题，原始谱图级影响尚未完成复核。本结果仅支持当前固定表示与查询无关峰子集选择类下的负向预筛选结论。

- **机制解释与止损价值**：`91.6%–97.6%` 的匹配得分落于孤立单源峰分量（$M_1$），且 `50` 化合物受限候选贪心基线在 `6/6` 单元上平均均低于解析松弛优化器 $T_0$（`-0.00016` 至 `-0.00156`）。仅耗 `242` CPU 秒即以高置信度关闭该宽泛方向（不推论普适不可能、独立参考库泛化或已验证的比特率性能），避免投入数周开发第二阶段编码器。

### 2. `R36-C2`（`MODERATE Fluvius` 笛卡尔树精确 $Q_1$ 与单孔 $Q_2$ 权衡）— `KILL_CHALLENGER_INFEASIBLE_Q1_EXCEEDS_5PCT`（审计：`INVALID_BUG_FOUND`，淘汰结论高可信）
> 在 Fluvius 2022 年 390 个 DEV 记录电表的 47,190 个完整 72 小时块上，冻结候选 TOPHEAVY-7BAND-CANON 的成对排序误差为 12.94%，相对已实现的精确树与可行直接编码对照分别改善 4.84 和 6.14 个百分点，但连续区间最大值查询误差达 13.76%，超过 5% 约束，故候选淘汰。探索性结果显示，CT-ADAPT 的实际单缺口查询误差为 6.42%，4BAND-16-24-CANON 为 74.56%；在缺口覆盖整个 72 小时块全局最大值的条件子集上，TOPHEAVY 的误差为 18.00%，低于 CT-ADAPT 的 20.45%。上述结果依赖已共享的训练解码参数及当前查询定义。CT-PRUNE 使用较弱的日历权重与固定结构启发式，且干预验证、日历敏感性和部分预注册竞争方案尚不完整。

- **意外现象与深度洞察**：真实居民用电块的结构不可比度 $D(T) = 0.7956$（介于均匀卡特兰 `0.6546` 与随机排列 `0.8350` 之间，线性扩张残余熵 $H_{\rm LE} = 201.87$ 比特，精确窗口不可比率 $H_{\rm window} = 32.78\%$）。实验暴露出**“成对排序指标与真实单缺口最大值查询之间的剧烈背离”**：`4BAND-16-24-CANON` 把成对误差压到 `10.63%`，却因合并前 `16` 名峰值导致真实单缺口误差崩塌至 `74.56%`（比精确树 `CT-ADAPT` 的 `6.42%` 差 **`68.14 pp`**，`390/390` 电表全胜，审计单侧 95% 下界 `67.90 pp`）；但在**缺口恰好覆盖整个 72 小时块全局最大值**的条件子层，`TOPHEAVY-7BAND` 以 `18.00%` 优于 `CT-ADAPT` 的 `20.45%`（`317/390` 电表胜，审计单侧 95% 下界 `2.20 pp`）。此外审计证实 `96.8%` 的真实块含相等读数，简单保多重集反序交换仅在 `350 / 7,927`（`4.42%`）的打平块上保持树结构不变，进一步印证了预注册审查的风险预判。

### 3. `R36-C1`（`NOAA ETOPO 2022` 地表地形蓄水合并树）— `KILL_INSUFFICIENT_HIDDEN_STORAGE`（审计：`INVALID_CONFOUND_FOUND`，第一阶段淘汰高可信）
> 在 40 个经空间缓冲筛选的 ETOPO 2022 地表高程 DEV 图块上，隐藏储量占比的图块均值为 1.83%，汇总占比为 1.28%，均远低于 10% 的预设阈值，原始 PROP 假设在本工作负载下淘汰。探索性比较中，事件索引组件体积编码 COMP-EVENT 的记录 NMAE 相对本次实现的 DCT/Haar 地形回放降低 39.8%–81.2%。审计发现组件类解码器使用了未计费的真实有效区域总面积，影响含非正高程单元的图块，因此该全样本比较不能作为严格等比特优势证据。在 38 个全正高程图块的次级分析中，相对降幅仍为 30.5%–77.2%。该发现仅适用于当前实现、地表高程数据及查询分布，尚未与更强地形压缩器或独立留出区域进行确认。

- **机制校准与审计复算**：全 `40` 个图块中 **`0 / 40`** 达到 `10%` 隐藏蓄水门槛（最大值仅 `6.45%`，审计补算 `30° × 30°` 留一地理格敏感性区间 `1.64%–1.94%`），且 `4,096` 比特下 `PROP`（`5.88%`）甚至不如仅看激活高度的 `ACT-ONLY`（`5.04%`），彻底证伪“隐藏洼地蓄水主导收益”的原假设。而在 `38` 个全正高程图块（有效面积严格可由公开坐标几何导出，不受混合掩码计费缺陷影响）上，独立审计补算的探索性配对自助法显示：**事件索引组件体积编码 `COMP-EVENT`** 相对本次实现的 `DEM-DCT` 与 `DEM-HAAR` 地形回放，在 `4,096` 比特降幅达 **`30.48%`**（95% LCB `7.19%`）与 **`45.27%`**（LCB `26.07%`），在 `8,192` 比特达 **`77.17%`**（LCB `65.60%`）与 **`73.98%`**（LCB `58.55%`）；但需特别声明：该观察仅属探索性记录，且当前实现使用割线斜率（存在跨事件非单调跳变），尚未在严格等比特全掩码编码下对标 JPEG2000/LERC 及高分辨率 DEM。

---

## 二、审计发现的工程与协议教训（第 10 循环强制整改清单）

| 缺陷编号 | 所在实验 | 独立审计定位的实质问题 | 第 10 循环强制修复条款 |
|---|---|---|---|
| `G01/G04/G05` | 全部三项 | `prereg_config.json` 与锁文件未在数据下载前提交本地 Git；缺少独立实验访问审计日志与前-DEV 代码哈希锁 | 任何新数据下载前，先提交纯预注册本地 commit（含配置与实验脚本哈希），并由外部包装脚本留存访问回执 |
| `C1-ActiveArea` | `R36-C1` | 5 个组件解码器接收了未计费的真实有效区总面积 `total_active_area`（影响 2 个含海/非正像元图块） | 解码器只接收公开全图块几何面积或把有效区面积/掩码严格计入比特流；禁止任何源衍生标量透传 |
| `C2-Prune/Cal` | `R36-C2` | `CT-PRUNE` 用较弱日历权重而非 36 维树特征；漏实现 `KENDALL-HYBRID`；27 天分块尾块超重 `2.25×`；干预未全量落盘 | 所有对比基线必须共享同等级训练特征容量；日历块严格按精确天数等权加权；干预逐块留存反转计数 |
| `C3-Tol/Boot` | `R36-C3` | 区间端点重排引发浮点边界漏边；6 单元未共享同一重采样矩阵 | 容差比较直接按原始绝对值表达式求值并保留容差边界单测；全表共用单份配对重采样索引矩阵 |

---

## 三、最具解释力的一张图

![第 36 轮三项真实数据挑战与独立审计核心图](fig_R36_most_explanatory.png)

- **图解要点**：图 A 以对数纵轴呈现 `R36-C3`（`MassBank 2026.03`）`6/6` 单元松弛上界及审计共享重采样 `95%` 上界全线低于 `0.010` 门槛 `6–42` 倍；图 B 展示 `R36-C2`（`Fluvius` `47,190` 块）在 `152` 比特下成对误差 $e_2$ 与真实单缺口查询误差 $Q_2$ 的剧烈反转及 `TOPHEAVY` 违背 `Q_1 ≤ 5%` 约束的淘汰事实；图 C 在审计洁净的 `38` 个全正高程 `ETOPO 2022` 图块上对比 `PROP` 淘汰（$H_g = 1.83\%$）与探索性 `COMP-EVENT` 领先本次实现的 `DCT/Haar` 地形回放。

---

## 四、实际资源消耗、复现路径与下轮衔接

- **实际资源消耗**：A800 GPU **`0.0` 分钟**（累计 R1–R36 **`1.8005 / 6.00` GPU 小时，余量 `70.0%`**）；纯 CPU 实测总墙钟：`R36-REV` `10.4` 分钟、`R36-C3` `4.0` 分钟、`R36-C1` `2.2` 分钟、`R36-C2` `12.8` 分钟、`R36-AUDIT` `14.8` 分钟。
- **复现与原始产物路径**：
  - 预注册与审计：[R36_PREREG_LOCK.json](../../../experiments/R36_PREREG_LOCK.json) ｜ [R36_adversarial_review.md](../reviews/R36_adversarial_review.md) ｜ [R36_audit_codex.md](../reviews/R36_audit_codex.md)
  - `R36-C3`：[prereg_config.json](../../../experiments/R36-C3_massbank_screen/prereg_config.json) ｜ [intake_manifest.json](../../../experiments/R36-C3_massbank_screen/intake_manifest.json) ｜ [results_summary.json](../../../experiments/R36-C3_massbank_screen/results_summary.json) ｜ [per_source_metrics.csv](../../../experiments/R36-C3_massbank_screen/per_source_metrics.csv)
  - `R36-C2`：[prereg_config.json](../../../experiments/R36-C2_fluvius_cartesian/prereg_config.json) ｜ [intake_manifest.json](../../../experiments/R36-C2_fluvius_cartesian/intake_manifest.json) ｜ [results_summary.json](../../../experiments/R36-C2_fluvius_cartesian/results_summary.json) ｜ [per_meter_metrics.csv](../../../experiments/R36-C2_fluvius_cartesian/per_meter_metrics.csv)
  - `R36-C1`：[prereg_config.json](../../../experiments/R36-C1_etopo_hydro_merge/prereg_config.json) ｜ [intake_manifest.json](../../../experiments/R36-C1_etopo_hydro_merge/intake_manifest.json) ｜ [results_summary.json](../../../experiments/R36-C1_etopo_hydro_merge/results_summary.json) ｜ [per_tile_metrics.csv](../../../experiments/R36-C1_etopo_hydro_merge/per_tile_metrics.csv)
  - 第 9 次四轮导师报告：[ADVISOR_REPORT_R33_R36_zh.md](ADVISOR_REPORT_R33_R36_zh.md) ｜ 跨轮台账：[DATASETS.csv](../../../DATASETS.csv)
- **下轮衔接（第 10 循环 · 第 37 轮）**：已将 `R37` 正式入队——主动切换研究对象与决策变量，同时把本轮的两项探索性观察（`COMP-EVENT` 事件索引地形存储与 `Q_1`/单缺口极端值感知排序）保留在候补池，严守“先提交预注册 commit、零未计费解码侧信息、强工业基线对决”的新合规标准，在下一轮全面发散（覆盖新对象与第二层真实物理/系统驱动信道决策）中寻找真正经得起 `28/40` 双盲与独立审计考验的长期课题。
