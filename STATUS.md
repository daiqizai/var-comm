# 语义通信自主科研探索进展（STATUS.md）

## 最新动态总览
- **任务标识**：`autonomous-semcom-labnew-20261227`（主代理：Antigravity 科研负责人）
- **最新完成轮次**：`R004`（**第一组四轮循环圆满收官**——已完成前三轮幸存者极限挑战、数据跨轮零交集法医清查、完整成本账单对决、两项独立留出集一次性 CPU 确认与 `31,682` 项从零复算核验，并同步交付 **[累计四轮导师汇报比较报告](rounds/R004/ADVISOR_COMPARISON_R001_R004_zh.md)**）
- **当前运行轮次**：`R005`（运行中 — 第二组四轮探索循环首轮：聚焦**高密度多事实流、真实细结构拓扑见证、集合值/弃权接收推断与流式因果信道记忆决策反转**；`R005-A..D` 四路洁净室盲态提案已交卷，正进入阶段 2 去重与近两年文献原文核查）
- **最近更新时间**：`2026-12-28 03:45 (UTC+8)`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`（起点提交 `f6bbbabbcf3acc8ab25195c87980d93a0a9a6634`，全程唯一推送与远端核验目标 `refs/heads/feat/autonomous-semcom-labnew`）
- **滚动算力账单**：当前 `6.0 GPUh` 窗口累计消耗 **`0.728 GPUh`**（`R001` `0.153 GPUh` + `R002` `0.062 GPUh` + `R003` `0.088 GPUh` + `R004` `0.425 GPUh`，占配额 `12.13%`；`R004` 第五阶段留出集确认与独立审计全程运行于 `128` 核空闲 CPU，零抢占同组在跑 GPU）。

### 最新关键发现（R004“挑战前三轮幸存者专场”与累计四轮导师比较裁决）
1. **幸存者 #1（等后验罕见事实抹除）在全新 `SVHN-New` 留出集（`1,800` 图 × 双信道）一次性确认机制与救援边界（`R004-EXP1`，`1,726` 项独立复算 $E_{\max}=6.66\times 10^{-16}$）**：
   - 在剔除官方 `SVHN` 训练集与测试集隐藏逐字节重复图后，确认高冲突罕见事实损失几乎 100% 源自条件先验引导：**`AWGN` $\Delta_{\mathrm{cond}} = +45.83\text{ pp}$ (`[44.27, 47.45]`)、`8 块瑞利衰落+双块突发擦除` $\Delta_{\mathrm{cond}} = +43.15\text{ pp}$ (`[41.57, 44.72]`)**，而无条件生成损失仅 `+1.37 / +2.13 pp`。
   - 即便关闭 `CFG` 超额放大退回精确无引导条件得分 $\gamma=1$ 或步方差匹配似然，负惊奇度斜率仍高达 $\hat{\beta}_S = -0.6887 / -0.7230$（`AWGN`）与 $-0.7483 / -0.7583$（衰落），占 $\gamma=2$ 总斜率（$-1.3116 / -1.3226$）过半；**`0 / 9` 种零重训接收机同时通过 6 项联合救援门槛**，`4/16` 局部 CSI 路由仅比随机时间共享高 `+1.40 / +0.78 pp`；而在等 `256` 次信道使用、零真值泄漏与单数字稀疏载荷下，发送端冻结 `Reader(x)` + `64-bit` `(8,4)` 汉明码 BPSK 数字旁路在衰落+擦除下将罕见数字准确率从 `38.89%` 拉升至 **`57.50%`（`+18.61 pp`）**（`MNIST` 因冻结编码器 OOD 可读率 `69.22% < 85%` 触发预注册门限，保持封存并标注跨域未确认）。
2. **稠密自然文档罕见事实击碎“1%–2% 廉价发送端 UEP 万能论”（`R004-EXP4`，`UD-English-EWT` 官方测试留出集 `316` 篇文档、`2,079` 个 `64 B` 线包，`29,956` 项独立复算 $E_{\max}\le 7.11\times 10^{-15}$）**：
   - 等擦除似然下统计补全呈现巨幅罕见→常见方向性覆写（**$D_{\mathrm{text}} = +88.06\text{ pp}$** `[85.60, 90.43]`，主要由全局词频驱动，$D_{\mathrm{ctx}} = -5.63\text{ pp}$）；但因真实文档中 `NUM + PROPN + NEG` 触及 **`66.52%`** 的 `60 B` 源包（低频 `count<=2` + `OOV` 亦触及 `39.49%` 源包），完整计入包头与 `GF(256)` 校验字节后，全部可部署方案 `T1–T8` 在 `1% / 2%` 预算下的错误消除率被硬容量墙锁死在 **`<= 8.21% / 15.51%`（全子集 95% UCB `<= 17.95% / 27.15% << 90%`）**，且简单正则 `T3` 在 `2%` 预算下反超完整 5-gram 惊奇度 `T5`。
3. **幸存者 #2（神经音频 RVQ 重叠弱声源吞噬）被 `375 B` 宽带 Bark-MDCT 与 `69` 组固定分层 UEP 正面击败否决（`R004-EXP2`，`10,233` 项审计 $E_{\max}=5.55\times 10^{-16}$）**：
   - 同为 `375 / 750 / 1,500 B` 的正交宽带 Bark-MDCT 跨码率弱声源恢复交互达 **$+0.2898$（`T_Energy`）与 $+0.1797$（`T_Mask`）**，双双反超 `EnCodec` 的 $+0.1506$；扣减 `1 B/包` 自适应头后，盲自适应输给 `69` 组固定 `MDS/UEP` 前沿 `-0.0039`，果断归档并 100% 保住 `15` 对语音留出集。
4. **`SD1.5` 假桥粘连的 `87.5%` 有向 UNet 得分闭合归因（`R004-EXP3`，`8,418` 项审计 $E_{\max}=3.55\times 10^{-14}$）**：
   - 固定混合比 $\eta=0.70$ 下，$\sigma=0.20$ 的 `+6.67 pp` 额外假桥被精确分解为 **`Δ_UNet = +5.83 pp [+3.17, +8.50]`（`35/40 = 87.5%`）** 与 `Δ_VAE = +0.83 pp [-1.50, +3.17]`（`5/40 = 12.5%`），超越等范数置换残差 `+6.33 pp`，形态学闭运算与像素 MSE 门控均无法复现或消除（`BSDS300` `100` 测试图保持封存）。

### 尚未解决的核心问题（转入 R005–R008 第二组四轮循环攻坚）
1. **高事实占用率（$p_{\mathrm{occ}} > 0.35$）与多属性视觉/多词场景下的抗覆写架构**：当微预算发送端硬摘要/UEP 因事实高密度撞上容量墙，而单点条件生成又必然覆写罕见事实，压缩校验见证（亚包级奇偶/哈希约束）与接收端集合值/列表保持或选择性弃权能否突破单点生成与均匀纠删码包络？
2. **真实拓扑真值（血管/路网/电路）上的扩散闭合偏置复现与极小对偶割见证救援**：在具有物理连通性真值的外部细结构图像上，“少断真桥、多粘假桥”是否复现？能否以亚百字节对偶割见证或各向异性线积分似然检验砍掉假桥而不牺牲真桥？
3. **跨时刻因果流式序列中的第二层信道决策硬反转**：在静态单帧自适应被固定分层 UEP 清场后，具有预测误差累积漂移的真实视频/时序状态流在相同平均丢包率、不同突发擦除结构下，能否真正击败最佳固定周期 Intra-refresh + 固定分层纠删码？

### 下一轮（R005：第二组循环首轮——高密度事实流、拓扑见证与因果流式自适应）正在执行的任务
- `R005-A`（盲态提案已交卷 → 待阶段 2 查重核查）：发送端高密度多事实流的选择性见证摘要与因果刷新准则。
- `R005-B`（盲态提案已交卷 → 待阶段 2 查重核查）：接收端放弃单点高感知坍缩、转向多假设列表保持/各向异性似然检验与信道条件弃权。
- `R005-C`（盲态提案已交卷 → 待阶段 2 查重核查）：等平均可靠性下因果流式时序序列/交互通信的信道结构决策反转（正面迎战计费控制头与最佳固定周期刷新+分层 UEP）。
- `R005-D`（盲态提案已交卷 → 待阶段 2 查重核查）：从计算拓扑（平面图对偶割见证）、差分同步与保形预测迁移低算力可证伪机制及新模态公开外部数据源。

---

## 历轮研究索引（仓库相对链接）

| 轮次 | 主题定位 | 当前状态 | 轮次主报告与阶段专报 | 代码、脚本与配置 | 结果摘要、数据说明与诊断图 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `R001` | 第一轮：全面发散、历史数据法医清查、微载荷刺客证伪与 `SVHN` 等后验罕见事实抹除留出确认 | **已完成** | [rounds/R001/REPORT_zh.md](rounds/R001/REPORT_zh.md) | [exp1](rounds/R001/exp1_matched_posterior_surprisal/) · [exp2](rounds/R001/exp2_sd15_progressive_hysteresis/) · [exp3](rounds/R001/exp3_chartqa_packet_voi/) · [exp4](rounds/R001/exp4_multiwoz_atomic_census/) · [scripts](rounds/R001/scripts/) | [PREREGISTRATION_zh.md](rounds/R001/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R001/DATA_SPLITS_zh.md) · [STAGE5_CONFIRMATION_LOCK_zh.md](rounds/R001/STAGE5_CONFIRMATION_LOCK_zh.md) · [fig_r001_diagnostic.png](rounds/R001/figures/fig_r001_diagnostic.png) · [exp1_holdout](rounds/R001/exp1_matched_posterior_surprisal/holdout_confirm_summary.json) |
| `R002` | 第二轮：跨领域新机制迁移与“单包自包含表示”刺客定律（语音 RVQ、主动双目、原始图表 PNG，全员严审淘汰） | **已完成** | [rounds/R002/REPORT_zh.md](rounds/R002/REPORT_zh.md) | [exp1](rounds/R002/exp1_encodec_rvq_geometry/) · [exp2](rounds/R002/exp2_middlebury_active_stereo/) · [exp3](rounds/R002/exp3_chartqa_foveated_aoi/) · [scripts](rounds/R002/scripts/) | [PREREGISTRATION_zh.md](rounds/R002/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R002/DATA_SPLITS_zh.md) · [fig_r002_diagnostic.png](rounds/R002/figures/fig_r002_diagnostic.png) · [splits_exp1](rounds/R002/splits_exp1_cert.json) · [splits_exp2](rounds/R002/splits_exp2_cert.json) · [splits_exp3](rounds/R002/splits_exp3_cert.json) |
| `R003` | 第三轮：推翻常见直觉与反例专场（解析导出 $p_0^*\approx 0.3418$，证伪复核反转与双精度共损，发现神经音频 RVQ 弱声源吞噬与扩散假桥粘连） | **已完成** | [rounds/R003/REPORT_zh.md](rounds/R003/REPORT_zh.md) | [exp1](rounds/R003/exp1_encodec_weak_source_swallowing/) · [exp2](rounds/R003/exp2_bsds_snr_review_quota/) · [exp3](rounds/R003/exp3_bsds_burst_sla_envelope/) · [exp4](rounds/R003/exp4_sd15_topological_catastrophe/) · [scripts](rounds/R003/scripts/) | [PREREGISTRATION_zh.md](rounds/R003/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R003/DATA_SPLITS_zh.md) · [fig_r003_diagnostic.png](rounds/R003/figures/fig_r003_diagnostic.png) · [splits_exp1](rounds/R003/splits_exp1_cert.json) · [splits_exp234](rounds/R003/splits_exp234_cert.json) |
| `R004` | 第四轮：集中挑战前三轮幸存者（双信道 `SVHN-New` 确认、宽带 Bark-MDCT 否决音频线、UNet 假桥归因、`UD-EWT` 稠密事实容量墙确认）+ **四轮导师比较报告** | **已完成** | [rounds/R004/REPORT_zh.md](rounds/R004/REPORT_zh.md) · **[ADVISOR_COMPARISON_R001_R004_zh.md](rounds/R004/ADVISOR_COMPARISON_R001_R004_zh.md)** | [exp1](rounds/R004/exp1_survivor1_cfg_hull_sidechannel/) · [exp2](rounds/R004/exp2_survivor2_mdct_8afc_uep/) · [exp3](rounds/R004/exp3_sd15_vae_vs_unet_attribution/) · [exp4](rounds/R004/exp4_ud_ewt_rare_fact_uep/) · [scripts](rounds/R004/scripts/) | [PREREGISTRATION_zh.md](rounds/R004/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R004/DATA_SPLITS_zh.md) · [STAGE5_CONFIRMATION_LOCK_zh.md](rounds/R004/STAGE5_CONFIRMATION_LOCK_zh.md) · [stage5_audit](rounds/R004/stage5_attempt2_audit/README.md) · [fig_r004_diagnostic.png](rounds/R004/figures/fig_r004_diagnostic.png) · [exp1_holdout](rounds/R004/exp1_survivor1_cfg_hull_sidechannel/holdout_svhn_confirm_summary.json) · [exp4_holdout](rounds/R004/exp4_ud_ewt_rare_fact_uep/holdout_summary.json) |
| `R005` | 第五轮（第二组循环首轮）：高密度多事实流见证、真实细结构拓扑保真、集合值接收与因果流式信道决策反转 | **运行中（阶段 2/6）** | `rounds/R005/REPORT_zh.md`（规划中） | `rounds/R005/`（待阶段 3 盲审立项后创建） | 四路盲态提案已完成，正在执行查重与文献原文核查 |
