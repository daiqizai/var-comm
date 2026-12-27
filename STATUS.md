# 语义通信自主科研探索进展（STATUS.md）

## 最新动态总览
- **任务标识**：`autonomous-semcom-labnew-20261227`（主代理：Antigravity 科研负责人）
- **最新完成轮次**：`R003`（已完成全部 6 个阶段、13 项反直觉提案去重与 9 篇 2024–2026 原文 HTML 核查、阶段 3 盲审解析击杀 3 项、阶段 4 四项外部干净数据真实配对实验与阶段 5 四路独立只读法医复算；按严苛预注册复合门槛 `0 / 4` 解锁留出集，`BSDS300` `100` 图与双语音语料 `15` 对/`30` 人留出集 100% 保持封存；同时捕获 **神经音频 RVQ 弱重叠说话人强非线性吞噬** 与 **扩散先验假桥粘连反向异常** 两大高价值线索转入 `R004` 极限挑战）
- **当前运行轮次**：`R004`（运行中 — 第四轮专场：集中挑战前三轮幸存者，审计数据、成本和强基线，并同步编制累计四轮导师汇报比较报告）
- **最近更新时间**：`2026-12-28 01:49 (UTC+8)`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`（起点提交 `f6bbbabbcf3acc8ab25195c87980d93a0a9a6634`，全程唯一推送与远端核验目标 `refs/heads/feat/autonomous-semcom-labnew`）
- **滚动算力账单**：当前 `6.0 GPUh` 窗口累计消耗 **`0.303 GPUh`**（`R001` `0.153 GPUh` + `R002` `0.062 GPUh` + `R003` `0.088 GPUh`，仅占配额 `5.05%`）。

### 最新关键发现（R003“推翻常见直觉专场”实测与解析裁决）
1. **冻结神经音频 RVQ 对重叠弱说话人的强非线性吞噬（`R003-EXP1`，`28` 对严格不共享说话人源对 = `56` 人，独立法医审计 $E_{\max}=0.0$）**：
   - 通过将同一说话人分别置于强角色与弱角色测量方向有限差分增益差 $D_K = G_{\mathrm{strong}} - G_{\mathrm{weak}}$（任意线性滤波器 + 零均值噪声下恒为 `0`，实测匹配 MSE 加性白噪声 $|D|\le 0.0043$），发现在 `-18 dB` 强弱比、低码率 `K=2`（`1.5 kbps`, `375 B / 2s`）下，冻结 `EnCodec 24 kHz` 保留强说话人 `0.7850`（满频带 `AudioMNIST` 达 `0.8226`），却将弱说话人因果响应压制至 `0.3900`（**$D_2 = +0.3949$，95% CI `[+0.3584, +0.4302]`**；`-24 dB` 更升至 `+0.4537`），`28/28` 个源对一致呈现深层 RVQ 救回弱声源的正交互（$I_7 = +0.1860$，95% CI `[+0.1583, +0.2130]`），且原生低码率与 `6 kbps` 前缀截断逐索引 `0.0` 差异。
   - **严守预注册纪律不硬凑晋级**：因 `16 kHz` `Mini-LibriSpeech` 拉低 `1.5 kbps` 强源均值至 `0.785 < 0.80` 且 `-18 dB` 2AFC 受 `87.5% -> 96.4%` 天花板压缩使下界 `+1.79 pp < +5.0 pp`（复合门槛 `2/4`），叠加审计指出 `375 B` 传统 DCT 基线频带过窄（`G_strong=0.221`），本轮严禁解锁 `15` 对留出说话人，将其列为 **`R004` 头号待决挑战对象**（升级宽带 MDCT/`Opus` 强基线与盲重叠检测丢包 UEP 后决战留出集）。
2. **多人类感知分歧下“高 SNR 优先分配稀缺复核配额”被人类自身分歧削弱（`R003-EXP2`，`BSDS300` `480,000` 次块决策，独立审计 $E_{\max}=1.11\times 10^{-16}$）**：
   - `5%` 稀缺复核预算下，自由价值排序确实反直觉地将 **`65.99%`** 真实第二人类复核名额分给 `+12 dB` 高 SNR 信道并统计显著降险（`+0.0446 pp`，95% CI `[+0.0102, +0.0808]`），但因高 SNR 揭示的边界歧义区连第二名真人标注者也存在 `17.20%` 分歧错误，吞噬了 `37.43%` 理想收益，远未达 `+0.20 pp` 工程门槛，按标准归档淘汰。
3. **自然图像跨图纹理异质性压扁双精度 SLA 突发共损优势（`R003-EXP3`，`BSDS300` `1,800` 个 `2,048 B` 实包，独立审计 $E_{\max}=0.0$）**：
   - 尽管 `9/9` 个 PSNR 双精度格点上突发共损均值均高于独立丢包（`30/32 dB` $D_5 = +0.0920$），但高纹理 `50` 张图双包全到仍 `0%` 达 `32 dB`，平滑图单包重复 WebP 已高概率达标，导致 `0/4` 个 `2×2` 区块通过同时置信下界、`0/9` 格反转事前行动，归档淘汰。
4. **预训练扩散先验的反向拓扑不对称——少断真桥、多粘假桥（`R003-EXP4`，`BSDS300` `1,200` 对锚点，独立审计 $E_{\max}=0.0$）**：
   - 精确匹配背景 MSE 改善（相对误差 `< 3.5e-11`）后，冻结 `SD1.5` 单步先验在 `+6.40 dB` PSNR 与 `-0.321` LPIPS 同步改善下，**彻底推翻了“比传统滤波更易断桥”的原假设**（$D_4 = -2.50\text{ pp}$，95% CI `[-5.00, -0.08]`）：它比双边滤波少切断 `11.67 pp` 真细桥（`37.67%` vs `49.33%`），却把真实窄缝粘连成假桥的比例翻了近一倍（`14.50%` vs `7.83%`）。
5. **离散潜码“语义重入”SNR 驼峰消失先验定理（阶段 3 解析裁决）**：严格证明对称三元码本在非连通边界事实下的硬 MAP 信噪比错误率驼峰仅在共面先验 $p_0 < p_0^* \approx 0.34176640$ 时存在，在自然图像高共面先验下恒单调不增。

### 尚未解决的核心问题（交由 R004 集中挑战并输出四轮导师比较报告）
1. **幸存者 #1（`R001-EXP1` 已确认等后验罕见事实抹除）的跨域 `2×2` 普适性与坍缩前低成本拯救边界**：换用非 `SVHN` 跨域字符/结构与分块衰落/擦除新信道后，$\hat\beta_S < 0$ 是否依然成立？是否存在零重训的似然锚定或保真旁路机制能在对齐完整比特/NFE 成本下同时保住罕见事实与感知质量？
2. **幸存者 #2（`R003-EXP1` 神经音频 RVQ 重叠弱声源非线性吞噬）能否击败工程级宽带传统音频编码并兑现第二层丢包 UEP 反转**：换成跨帧共享包络的高增益宽带 MDCT / 心理声学编码后，$I_7 > 0.10$ 是否依然存活？发送端仅凭混合波形盲检测重叠动态调整 `(RVQ 深度, FEC)` 能否在 `15` 对封存留出说话人上一次性通过独立确认？
3. **`R003-EXP4` 假桥粘连的机制归因**：`14.50%` 假桥究竟源于 `SD1.5` VAE `8×` 空间瓶颈混叠，还是扩散 UNet 闭合得分先验？

### 下一轮（R004：集中挑战前三轮幸存者 + 四轮导师比较报告）正在执行的任务
- `R004-A`（运行中）：挑战幸存者 #1（`R001-EXP1`）——零重训坍缩前似然锚定刺客基线、NFE/比特成本曲线与 `2×2`（跨域新内容 × 新信道）压力测试。
- `R004-B`（运行中）：挑战幸存者 #2（`R003-EXP1`）——高增益宽带传统 MDCT/感知掩蔽强基线、无复用独立干扰源读出与第二层盲重叠检测 RVQ-FEC 丢包自适应。
- `R004-C`（运行中）：跨 `R001–R003` 数据独立性、预训练重合与完整成本账单总审计，起草导师三分钟汇报比较框架（含最强质疑与决定去留的 Go/No-Go 实验）。
- `R004-D`（运行中）：剥离 `R003-EXP4` `VAE 8× 混叠` vs `UNet 闭合先验`，并在零触碰 `UD-English-EWT` / `Middlebury Stereo V3` 上设计高惊奇度事实不等错误保护（UEP）终极刺客检验。

---

## 历轮研究索引（仓库相对链接）

| 轮次 | 主题定位 | 当前状态 | 轮次主报告 | 代码、脚本与配置 | 结果摘要、数据说明与诊断图 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `R001` | 第一轮：全面发散、历史数据法医清查、微载荷刺客证伪与 `SVHN` 等后验罕见事实抹除留出确认 | **已完成** | [rounds/R001/REPORT_zh.md](rounds/R001/REPORT_zh.md) | [exp1](rounds/R001/exp1_matched_posterior_surprisal/) · [exp2](rounds/R001/exp2_sd15_progressive_hysteresis/) · [exp3](rounds/R001/exp3_chartqa_packet_voi/) · [exp4](rounds/R001/exp4_multiwoz_atomic_census/) · [scripts](rounds/R001/scripts/) | [PREREGISTRATION_zh.md](rounds/R001/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R001/DATA_SPLITS_zh.md) · [STAGE5_CONFIRMATION_LOCK_zh.md](rounds/R001/STAGE5_CONFIRMATION_LOCK_zh.md) · [fig_r001_diagnostic.png](rounds/R001/figures/fig_r001_diagnostic.png) · [exp1_holdout](rounds/R001/exp1_matched_posterior_surprisal/holdout_confirm_summary.json) |
| `R002` | 第二轮：跨领域新机制迁移与“单包自包含表示”刺客定律（语音 RVQ、主动双目、原始图表 PNG，全员严审淘汰） | **已完成** | [rounds/R002/REPORT_zh.md](rounds/R002/REPORT_zh.md) | [exp1](rounds/R002/exp1_encodec_rvq_geometry/) · [exp2](rounds/R002/exp2_middlebury_active_stereo/) · [exp3](rounds/R002/exp3_chartqa_foveated_aoi/) · [scripts](rounds/R002/scripts/) | [PREREGISTRATION_zh.md](rounds/R002/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R002/DATA_SPLITS_zh.md) · [fig_r002_diagnostic.png](rounds/R002/figures/fig_r002_diagnostic.png) · [splits_exp1](rounds/R002/splits_exp1_cert.json) · [splits_exp2](rounds/R002/splits_exp2_cert.json) · [splits_exp3](rounds/R002/splits_exp3_cert.json) |
| `R003` | 第三轮：推翻常见直觉与反例专场（解析导出 $p_0^*\approx 0.3418$，证伪复核反转与双精度共损，发现神经音频 RVQ 弱声源吞噬与扩散假桥粘连） | **已完成** | [rounds/R003/REPORT_zh.md](rounds/R003/REPORT_zh.md) | [exp1](rounds/R003/exp1_encodec_weak_source_swallowing/) · [exp2](rounds/R003/exp2_bsds_snr_review_quota/) · [exp3](rounds/R003/exp3_bsds_burst_sla_envelope/) · [exp4](rounds/R003/exp4_sd15_topological_catastrophe/) · [scripts](rounds/R003/scripts/) | [PREREGISTRATION_zh.md](rounds/R003/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R003/DATA_SPLITS_zh.md) · [fig_r003_diagnostic.png](rounds/R003/figures/fig_r003_diagnostic.png) · [splits_exp1](rounds/R003/splits_exp1_cert.json) · [splits_exp234](rounds/R003/splits_exp234_cert.json) |
| `R004` | 第四轮：集中挑战前三轮幸存者（强基线、成本曲线、`2×2` 跨域新内容×新信道）+ **累计四轮导师汇报比较报告** | **运行中（阶段 1/6）** | `rounds/R004/REPORT_zh.md` & `ADVISOR_COMPARISON_R001_R004_zh.md`（进行中） | `rounds/R004/`（进行中） | 待阶段 4–5 验证后随 `R004` 一并推送 |
