# R004 研究轮次报告：集中挑战前三轮幸存者——条件引导斜率分解、宽带 MDCT 与固定 UEP 否决、UNet 闭合归因及稠密事实容量墙

- **轮次编号**：`R004`（第四轮专场：集中挑战前三轮幸存者，审计数据、完整成本账单与工程强基线，并同步交付累计四轮导师比较报告）
- **完成时间**：`2026-12-28 03:45 (UTC+8)`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`
- **算力消耗账单**：本轮阶段 4 四项实验共消耗 **`0.425 GPUh`**（`EXP1` `0.075 GPUh` + `EXP3` `0.350 GPUh`；`EXP2`、`EXP4`、四路开发审计及阶段 5 两项留出集一次性确认全部在 `128` 核空闲 CPU 上完成，消耗 `0.000 GPUh`，零抢占同组在跑 GPU 任务）；`6.0 GPUh` 滚动窗口四轮累计消耗 **`0.728 / 6.000 GPUh`（`12.13%`）**。
- **关联公开产物**：
  - **累计四轮导师汇报比较报告**：[ADVISOR_COMPARISON_R001_R004_zh.md](ADVISOR_COMPARISON_R001_R004_zh.md)
  - 预注册方案：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md)
  - 脱敏数据与物理零交集证书：[DATA_SPLITS_zh.md](DATA_SPLITS_zh.md)（证书：[splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp2_cert.json](splits_exp2_cert.json) · [splits_exp3_cert.json](splits_exp3_cert.json) · [splits_exp4_cert.json](splits_exp4_cert.json)；切分脚本：[prepare_r004_splits.py](scripts/prepare_r004_splits.py)）
  - 第五阶段一次性确认加密哈希锁与恢复记录：[STAGE5_CONFIRMATION_LOCK_zh.md](STAGE5_CONFIRMATION_LOCK_zh.md)
  - 第五阶段独立从零复算公开审计包：[stage5_attempt2_audit/README.md](stage5_attempt2_audit/README.md) · [intervals.svg](stage5_attempt2_audit/intervals.svg)
  - 四联出版级诊断总图：[fig_r004_diagnostic.png](figures/fig_r004_diagnostic.png) / [fig_r004_diagnostic.pdf](figures/fig_r004_diagnostic.pdf)（生成脚本：[plot_r004_summary.py](scripts/plot_r004_summary.py)）
  - 四个实验目录与机器可读摘要：
    1. [exp1_survivor1_cfg_hull_sidechannel/](exp1_survivor1_cfg_hull_sidechannel/)（[dev_summary.json](exp1_survivor1_cfg_hull_sidechannel/dev_summary.json) · [holdout_svhn_confirm_summary.json](exp1_survivor1_cfg_hull_sidechannel/holdout_svhn_confirm_summary.json)）
    2. [exp2_survivor2_mdct_8afc_uep/](exp2_survivor2_mdct_8afc_uep/)（[dev_summary.json](exp2_survivor2_mdct_8afc_uep/dev_summary.json)）
    3. [exp3_sd15_vae_vs_unet_attribution/](exp3_sd15_vae_vs_unet_attribution/)（[dev_summary.json](exp3_sd15_vae_vs_unet_attribution/dev_summary.json)）
    4. [exp4_ud_ewt_rare_fact_uep/](exp4_ud_ewt_rare_fact_uep/)（[dev_summary.json](exp4_ud_ewt_rare_fact_uep/dev_summary.json) · [holdout_summary.json](exp4_ud_ewt_rare_fact_uep/holdout_summary.json) · [holdout_verification.json](exp4_ud_ewt_rare_fact_uep/holdout_verification.json)）

![R004 四项幸存者极限压力测试诊断总图](figures/fig_r004_diagnostic.png)

---

## 一、中文组会核心摘要（原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界）

1. **原有判断**：
   - 经过 `R001–R003` 三轮大筛查，我们带入第四轮的核心工作假说有三项：（a）**幸存者 #1（`R001-EXP1`）** 的等后验罕见事实抹除或许只是 `CFG` $\gamma=2$ 过度放大先验、或步噪方差失配所致，零重训逐步投影/步方差匹配与 `4/16` 局部 CSI 路由有望在保持感知收益的同时救回罕见事实；（b）**幸存者 #2（`R003-EXP1`）** 的低码率重叠弱说话人非线性吞噬（$D_2=+0.395$）属于神经音频 RVQ 特有现象，升级宽带传统编解码基线后仍能保留超额跨层交互并支撑盲重叠检测丢包 UEP；（c）对于跨模态自然文本（`UD-English-EWT`），既然生成/语言先验同样用高频词覆写罕见数字与专名，那么发送端仅用 `1%–2%` 额外冗余的惊奇度不等错误保护（UEP）或许像稀疏单数字图像旁路一样，能消除 `>= 90%` 的罕见事实错误。
2. **意外现象**：
   - **现象 A（幸存者 #2 被 `285 B` 宽带 Bark-MDCT 与 `69` 组固定分层 UEP 正面击穿否决，`15` 对语音留出集严格保持封存）**：在 `R004-EXP2` 中，一旦修复 `R003` 分块 DCT 的尺度头浪费，采用真正字节打包（`375 / 750 / 1,500 B`，`1.5 kbps` 下含 `285 B` 频谱载荷，完美重建误差 $3.33\times 10^{-15}$）的宽带 Bark 尺度正交重叠 MDCT，其强说话人增益即达 `0.840`（`T_Energy`）与 `0.796`（`T_Mask`），且跨码率弱声源恢复交互分别高达 **$I_D = +0.2898$ 与 $+0.1797$，双双反超 `EnCodec` 的 $+0.1506$**（神经超额交互 $J = -0.1392$ 与 $-0.0291$，单次解码 8AFC $\Delta R_w = -0.0053$）！同时在 `12×125 B` 丢包信道上完整枚举 `69` 种固定分层 `MDS/UEP` 并如实扣减 `1 B/包` 自适应头后，盲自适应（`-0.0039`）乃至付费先知（`-0.0034`）全部劣于最佳固定分层 UEP。
   - **现象 B（幸存者 #1 在全新 `SVHN-New` 留出集 `1,800` 图 × 双信道上一次性确认：无 `CFG` 放大的纯条件得分 $\gamma=1$ 已吞噬过半斜率，`0/9` 零重训救援突围失败）**：在与 `R001` 全部 `26,032` 张图 SHA-256 零交集的 `SVHN train_32x32` 独立留出集（`900` 对 = `1,800` 图，每信道 `86,400` 条匹配观测）上，高冲突罕见事实（$L^*=2, S=3.6, X=+1$）的无条件扩散损失几乎为零（`AWGN` $\Delta_{\mathrm{uncond}} = +1.37\text{ pp}$，衰落+擦除 `+2.13 pp`），**破坏几乎 100% 来自条件先验引导**：$\Delta_{\mathrm{cond}} = +45.83\text{ pp}$ (`[44.27, 47.45]`) 与 **$+43.15\text{ pp}$** (`[41.57, 44.72]`)；即便关掉 `CFG` 超额放大退回精确条件得分 $\gamma=1$ 或步方差匹配 `VarMatched` $\gamma=1$，负惊奇度斜率仍高达 $\hat{\beta}_S = -0.6887 / -0.7230$（`AWGN`）与 $-0.7483 / -0.7583$（衰落），占 $\gamma=2$ 总斜率（$-1.3116 / -1.3226$）的 **`52.5%–57.3%`**。`0 / 9` 种零重训接收机同时通过预注册 6 项联合救援门槛；`4/16` 局部 CSI 路由仅比随机时间共享高 `+1.40 / +0.78 pp`（未过 `+3.0 pp` 门槛）。
   - **现象 C（稀疏单事实数字旁路大胜 vs 稠密文档多事实 `1%–2%` 发送端 UEP 撞上组合占用容量墙——双留出集联合确认）**：在 `R004-EXP1` 严格对齐 `256` 次实信道使用、`256.0` 能量、零索引开销与发送端冻结 `Reader(x)` 下，因整幅图仅含 **1 个 `4-bit` 目标数字事实**，`64-bit` 全槽位 `(8,4)` 汉明码 BPSK 数字旁路将罕见数字 Top-1 准确率从 `γ=2` 的 `59.48% / 38.89%` 大幅拉升至 **`78.96%`（`+19.48 pp`）与 `57.50%`（`+18.61 pp`，衰落+突发擦除）**（代价是整体 Top-1 因缺少上下文先验辅助下降 `3.68 / 15.35 pp`）。然而在 `R004-EXP4`（`UD-English-EWT` 官方测试留出集 `316` 篇文档、`2,079` 个 `64 B` 线包）上，目标事实（`NUM + PROPN + NEG`）触及了 **`66.52%`（`1,383 / 2,079`）** 的 `60 B` 源包（低频 `count<=2` + `OOV` 亦触及 **`39.49%`** 的源包！），导致完整计入包头与 `GF(256)` 校验字节后，全部可部署方案 `T1–T8` 在 `1%` 与 `2%` 预算下的事实错误消除率 $Q_b$ 最高仅为 **`8.21%`（95% UCB `<= 11.30%`）与 `15.51%`（95% UCB `<= 19.72%`，各罕见子集最高 UCB `<= 27.15% << 90%`）**，且零语言模型的简单正字法正则 `T3` 在 `2%` 预算下反超完整 5-gram 惊奇度排序 `T5`！
   - **现象 D（`SD1.5` 假桥粘连的 `87.5%` 有向 UNet 得分闭合归因）**：在 `R004-EXP3`（`BSDS300` `100` 评估图，`1,200` 锚点对，固定混合比 $\eta=0.70$）中，$\sigma=0.20$ 下生成先验相对双边滤波多粘连的 `+6.67 pp` 假桥（`40` 座净增假桥）被精确加性分解为 **`Δ_VAE (γ=0) = +0.83 pp [-1.50, +3.17]`（`5/40 = 12.5%`）与 `Δ_UNet (γ=1 - γ=0) = +5.83 pp [+3.17, +8.50]`（`35/40 = 87.5%`）**，随 $\gamma \in \{0, 0.25, 0.50, 1.0\}$ 严格单调上升（`8.67% -> 10.00% -> 11.00% -> 14.50%`），而等范数块置换残差仅 `8.17%`（同时把真桥切断率恶化至 `67.67%`），证明假桥粘连主要源于有向扩散得分场的轮廓闭合先验而非 VAE `8×` 下采样混叠。
3. **竞争解释**：
   - 针对 `EXP1`：排除了“无条件潜流形压缩抹除”（$\Delta_{\mathrm{uncond}} \approx 1.4\text{–}2.1\text{ pp}$）与“纯粹 `CFG` $\gamma>1$ 启发式放大”单一解释，确立了**“早期高噪阶段多峰条件均值漂移（占 `~53%–57%`，对应 Jin et al. `arXiv:2509.22007` 阶段 I）+ `CFG` 先验二次计数放大（占 `~43%–47%`）”**的双层机制。
   - 针对 `EXP2`：排除了“神经音频 RVQ 独有弱说话人吞噬”的强主张，证明低码率（`1.5 kbps`）下有限比特预算优先服务高能量/掩蔽主导频带是**宽带变换编码与神经 RVQ 共有的率失真能量分配现象**（仅相位/符号结构敏感度 $Q=+0.0564$ 与免量化编码器瓶颈 $D=+0.1426$ 保留描述性差异）。
   - 针对 `EXP4`：排除了“5-gram 局部语法上下文额外放大罕见词覆写”（留出集 $D_{\mathrm{ctx}} = -5.63\text{ pp} < 0$，全局词频 `Unigram` 本身已达 $+93.69\text{ pp}$）以及“廉价 `1%–2%` 发送端 UEP 可保护自然文档全部罕见事实”的刺客假说。
4. **判别证据**：
   - 四路开发集独立只读法医审计（`EXP1` `3,400` 项 $E_{\max}=1.11\times 10^{-15}$、`EXP2` `10,233` 项 $E_{\max}=5.55\times 10^{-16}$、`EXP3` `8,418` 项 $E_{\max}=3.55\times 10^{-14}$、`EXP4` `37,632` 次 `GF(256)` 译码重放 $E_{\max}=1.11\times 10^{-15}$）+ 阶段 5 留出集 **`31,682` 项从零独立复算（$E_{\max} \le 7.11\times 10^{-15}$）** 全数通过。
   - 发现并剔除斯坦福官方 `SVHN train_32x32.mat` 与 `test_32x32.mat` 之间隐藏的 **`1` 张逐字节完全相同重复图像**，确保 `R004` 留出集与 `R001` 全部 `26,032` 张图像绝对零交集。
5. **适用边界**：
   - `R004-EXP1` 仅在同域 `SVHN-New`（匹配与衰落双信道）上确认；跨域手写体 `MNIST` 因冻结 `SVHN` 编解码器无噪重构分类率 `69.22% < 85%` 触发预注册 `OOD_ENCODER_COLLAPSE` 门限，**跨域视觉内容轴普适性明确标为未确认（`MNIST` 留出集保持封存）**。
   - `R004-EXP1` 部署协议中 `γ=2` 的高整体 Top-1（留出集 `79.07% / 72.82%`）在很大程度上受实验双候选上下文先验 $c$ 本身（无观测仅靠先验即达 `78.52% / 79.91%`）支撑，不能外推为无候选先验下的 `10` 类盲识别率。
   - `R004-EXP3` 仅在 `BSDS300` 开发评估集（`100` 图）完成归因，`100` 张官方测试留出图因 64 相位扫描超出单轮确认算力配额保持封存，列为开发集机制归因结论。

---

## 二、基于证据边界的科学故事梳理（应用 `good-story` 校准）

### 最强故事
把前三轮幸存的两大先验失真与跨模态文本保护放到最严苛的工程强基线与完整字节账本下对决后，语义通信的真假边界被彻底廓清：曾经看似惊人的神经音频重叠弱说话人吞噬，在同为 `375 B` 的宽带 Bark-MDCT 与 `69` 组固定分层纠删码面前失去了神经独特性与自适应净收益（`R004-EXP2` 诚实否决）；真正经受住全新独立留出集与双信道考验的，是**条件生成先验对高惊奇度事实与窄间隙的结构性覆写（`R004-EXP1` 留出集 $\Delta_{\mathrm{cond}} = +45.8 / +43.2\text{ pp}$，无 `CFG` 放大的 $\gamma=1$ 已占过半负斜率；`R004-EXP3` `87.5%` 假桥源于有向 UNet 闭合得分）**，以及一条决定系统架构生死的分水岭——**当目标事实稀疏（每帧单数字 `4 bits`）时，`64-bit` 数字旁路可在衰落突发擦除下救回 `+18.6 pp` 罕见事实；而一旦进入真实多事实稠密流（`UD-EWT` 文档中 `66.5%` 数据包内含事实），`1%–2%` 完整计费发送端 UEP 即撞上 `<= 8.2% / 15.5%` 的硬容量天花板（`R004-EXP4` 留出集确认）**。

### 这个故事为什么成立
- **关键矛盾**：学界对生成式语义通信的“先验幻觉/罕见事实丢失”常有两种轻率乐观态度——要么认为“把 `CFG` 调回 $\gamma=1$ 或做零重训似然投影就能免费修好”，要么认为“发送端拿 `1%–2%` 比特做个惊奇度 UEP 数字旁路就能一劳永逸解决”。
- **改变判断的证据**：`R004` 用两套一次性解锁的独立留出集同时击碎了这两种幻想：`EXP1` 证明 $\gamma=1$ 仍有 $\hat{\beta}_S \approx -0.69 \sim -0.75$ 且 `0/9` 零重训接收机能跳出“保真—感知”凸包；`EXP4` 证明在真实自然语言文档中罕见与关键事实并非稀疏点缀，而是占据了近三分之二的 `60 B` 数据包，使微预算发送端 UEP 在数学传输上界与实测上双双卡死在 `< 20%`。
- **对审稿人与领域的意义**：既主动砍掉了站不住脚的神经音频伪独特主张（展现极高证据诚实度），又为后续研究锁定了真正不可被平凡数字旁路吞掉的核心战场——**高事实密度流与亚像素几何拓扑下的预算受限先验冲突控制与集合值/弃权接收决策**。

### 故事主线
1. **前三轮悬念**：`R001–R003` 筛掉 8 项伪自适应提案后，留下视觉等后验罕见事实抹除、音频重叠弱声源吞噬与扩散假桥粘连三大线索。
2. **宽带强基线无情试金（`EXP2`）**：用 `285 B` 频谱载荷的宽带 Bark-MDCT 替换窄带 DCT，发现传统宽带编码产生更强的跨码率弱源交互（$+0.290 / +0.180$ vs $+0.151$），枚举 `69` 组固定分层 UEP 后盲自适应净输 `-0.0039`，果断归档音频线并保住留出集。
3. **生成偏置深层解剖（`EXP1` & `EXP3`）**：在全新 `SVHN-New` 留出集与双信道上证实条件引导抹除达 `+45.8 / +43.2 pp`（$\gamma=1$ 占过半），并在 `BSDS300` 上将 `87.5%` 假桥粘连精确归因于有向 UNet 得分步。
4. **稀疏旁路 vs 稠密容量墙（`EXP1` vs `EXP4`）**：同场对比证明单数字图像上 `64-bit` 数字旁路有效（`+18.6 pp`），但真实 `UD-EWT` 文档上 `66.5%` 的包事实覆盖率使 `1%–2%` 发送端 UEP 被锁死在 `<= 15.5%`。
5. **开启下一循环（`R005`）**：全面转向高密度多事实流、拓扑窄缝见证与时序/集合值接收决策。

### 证据地图

| 核心主张 | 支撑原始证据位置 | 独立核验与限制（证据边界） |
| :--- | :--- | :--- |
| 全新 `SVHN-New` 留出集双信道上，高冲突罕见事实损失主要由条件引导造成（$\Delta_{\mathrm{cond}} = +45.83 / +43.15\text{ pp}$），$\gamma=1$ 仍具强负斜率（$-0.689 / -0.748$），`0/9` 零重训救援通过联合门槛 | [exp1/dev_summary.json](exp1_survivor1_cfg_hull_sidechannel/dev_summary.json) · [exp1/holdout_svhn_confirm_summary.json](exp1_survivor1_cfg_hull_sidechannel/holdout_svhn_confirm_summary.json) | **已通过 `1,800` 图留出集一次性独立确认**（`1,726` 项复算 $E_{\max}=6.66\times 10^{-16}$）；`MNIST` 因冻结编码器 OOD 坍缩（`69.22% < 85%`）未确认跨域内容普适性。 |
| 等 `256` 次实信道使用与零真值泄漏下，`4/16` 局部 CSI 路由增益 `< +1.5 pp`，而 `64-bit` 汉明 BPSK 数字旁路在衰落+擦除下将单数字罕见事实准确率提升 `+18.61 pp`（`38.89% -> 57.50%`） | [exp1/holdout_svhn_confirm_summary.json](exp1_survivor1_cfg_hull_sidechannel/holdout_svhn_confirm_summary.json) | **已通过留出集一次性独立确认**；数字旁路仅传单数字类别硬摘要，整体 Top-1 因放弃候选先验软融合下降 `3.68 / 15.35 pp`，特征感知距离劣于全生成。 |
| `375 B` 宽带 Bark-MDCT 的跨码率弱说话人恢复交互（$+0.2898 / +0.1797$）反超 `EnCodec`（$+0.1506$），且计入 `1 B/包` 头后盲自适应输给 `69` 组固定分层 UEP 前沿（`-0.0039`） | [exp2/dev_summary.json](exp2_survivor2_mdct_8afc_uep/dev_summary.json) | **开发集证伪否决**（`10,233` 项审计 $E_{\max}=5.55\times 10^{-16}$；`15` 对留出说话人未触碰）；仅保留相位敏感度 $Q=+0.0564$ 与免量化瓶颈 $D=+0.1426$ 描述性记录。 |
| 固定混合比 $\eta=0.70$ 下，`SD1.5` 在 $\sigma=0.20$ 的 `+6.67 pp` 额外假桥粘连中 `87.5%`（`+5.83 pp`）来自有向 UNet 去噪得分步，VAE `8×` 瓶颈仅占 `12.5%`（`+0.83 pp`，跨零） | [exp3/dev_summary.json](exp3_sd15_vae_vs_unet_attribution/dev_summary.json) | **开发集机制归因通过**（`8,418` 项审计 $E_{\max}=3.55\times 10^{-14}$）；`BSDS300` `100` 测试图因确认算力预算限制保持封存，未做留出集终审。 |
| `UD-English-EWT` 测试留出集上统计补全存在强罕见→常见覆写（$D_{\mathrm{text}}=+88.06\text{ pp}$，源于全局词频而非 5-gram 放大 $D_{\mathrm{ctx}}=-5.63\text{ pp}$）；因目标事实触及 `66.52%` 的 `60 B` 源包，`1% / 2%` 完整计费发送端 UEP 最高仅消除 `8.21% / 15.51%` 错误（全部子集 95% UCB `< 90%`） | [exp4/dev_summary.json](exp4_ud_ewt_rare_fact_uep/dev_summary.json) · [exp4/holdout_summary.json](exp4_ud_ewt_rare_fact_uep/holdout_summary.json) | **已通过 `316` 篇测试文档留出集一次性独立确认**（`29,956` 项独立复算 $E_{\max}\le 7.11\times 10^{-15}$）；接收端基于 5-gram 统计语言模型，未运行数十亿参数神经 LLM。 |

### 薄弱点（主动向审稿人与导师披露的局限）
1. **跨域视觉编码器瓶颈**：`EXP1` 原本设计了 `SVHN × MNIST` 跨域内容检验，但冻结 `SVHN` 卷积潜自编码器在 `MNIST` 上无噪编解码可读率仅 `69.22%`（未达 `85%` 准入门），说明当前视觉生成偏置实验仍局限于单一训练域模型，后续需用天然支持多域图像的预训练视觉基础模型（如冻结 `SD-VAE / Flux-VAE / VQGAN` + 多属性/OCR 真值图像）检验跨域泛化。
2. **确认阶段工程中断透明留痕**：首次启动留出集确认脚本时，`EXP1` 在写出无噪健康检查文件后、进入任何信道评分前遭遇 PyTorch OpenMP `fork` 互斥锁死锁（`0` 条信道观测被评分），`EXP4` 在文本空白符对齐预检时遭遇测试集第 52 篇文档内的 UTF-8 不换行空格 `U+00A0` 断言中断（`0` 个包被编码或评分）。我们严格按总指令第四节第 3 条与第八节保留了首次启动标记与法医回执，在零参数、零权重、零阈值改动下以 `spawn` 多进程与 `U+00A0` 空白兼容包装器一次性完成尝试 #2 并通过 `31,682` 项独立复算（详见 [STAGE5_CONFIRMATION_LOCK_zh.md](STAGE5_CONFIRMATION_LOCK_zh.md) 与 [stage5_attempt2_audit/README.md](stage5_attempt2_audit/README.md)）。

---

## 三、阶段 1–3：四路盲态提案、近两年文献全文核查与反方审查

### 3.1 盲态隔离与近两年/经典文献全文核查（遵守 arXiv API 说明 https://info.arxiv.org/help/api/index.html ）
本轮 `R004-A..D` 在空白沙盒内提出 `12` 项针对幸存者与新模态的压力测试方案，去重整合为 `Cand-R4-1..5`，并对全部核心对照文献下载 arXiv HTML 原文核查公式与实验设置：

| 候选编号 | 核查的最接近文献与原始链接 | 文献核实状态 | 重合点与本轮实质差异 | 第 3–5 阶段裁决 |
| :--- | :--- | :--- | :--- | :--- |
| `Cand-R4-1` (`EXP1`) | Jin et al. *Stage-wise Dynamics of Classifier-Free Guidance* (https://arxiv.org/abs/2509.22007v2 )；Chung et al. `DPS` *ICLR 2023* (https://arxiv.org/abs/2209.14687 )；`FreqNO-DPS` (https://arxiv.org/abs/2606.03936v1 ) | **2025–2026 预印本 HTML 全文已核对** + 已发表经典 | `2509.22007` 揭示 `CFG` 早期高噪均值漂移，但无无线信道似然锁定 $\Lambda(Y)=L^*+S$、无零重训凸包检验与 `256` 符号数字旁路同账本对决 | **开发集 + `1,800` 图 `SVHN-New` 留出集一次性独立确认**（1A 机制与 1C 数字旁路确认，1B 零重训救援与局部 CSI 路由判负） |
| `Cand-R4-2` (`EXP2`) | Défossez et al. `EnCodec` *TMLR 2023* (https://arxiv.org/abs/2210.13438 )；`Opus` RFC 6716 (https://www.rfc-editor.org/rfc/rfc6716.html )；`TokCom-UEP` (https://arxiv.org/abs/2511.22859v1 ) | 已发表全文/标准 + **2025 预印本 HTML 全文已核对** | 既有神经编解码分离或 token UEP 未与同字节宽带 Bark-MDCT 及完整枚举的固定分层 MDS/UEP（扣减 `1 B/包` 头）做同源强弱互换对决 | **第 4 阶段实测被宽带 Bark-MDCT 与固定 UEP 正面击败归档**（`15` 对留出说话人封存） |
| `Cand-R4-3` (`EXP3`) | `SD1.5` Rombach et al. *CVPR 2022* (https://arxiv.org/abs/2112.10752 )；`clDice` *CVPR 2021* (https://arxiv.org/abs/2003.07311 ) | 已发表顶会经典 | 既有线结构拓扑损失聚焦分割训练，未在固定像素混合权重 $\eta$ 下剥离预训练潜扩散 `VAE 8× 混叠` vs `UNet 闭合得分` | **第 4/5 阶段开发集机制归因确认**（`87.5%` 源自有向 UNet 得分；`BSDS300` 测试集封存） |
| `Cand-R4-4` (`EXP4`) | Kim et al. *Unequal Error Protection for Digital Semantic Communications* (https://arxiv.org/abs/2508.03381v3 )；`ISFR SI-UEP` (https://arxiv.org/abs/2604.00595v1 ) | **2025–2026 预印本 HTML 全文已核对** | 既有语义 UEP 研究模型比特重要性分配，未审计真实自然文档中事实包覆盖密度（`>62%`）对 `1%/2%` 完整计费 RS-UEP 造成的硬传输容量墙 | **开发集 + `316` 篇 `UD-EWT` 测试文档留出集一次性独立确认**（确认负向部署容量墙 `< 20% << 90%`） |
| `Cand-R4-5` | Scharstein et al. `Middlebury V3` *GCPR 2014* (https://vision.middlebury.edu/stereo/submit3/ ) | 已发表数据集论文 | 拟在 `Middlebury V3` `.pfm` 视差场上传 `1%–2%` 遮挡边界残差 | **第 3 阶段盲态反方直接淘汰**（`15` 景 QuarterRes 压缩视差底数仅 `~15–30 KB`，`1%` 仅 `150–300 B` 不足编码边界坐标，且依赖特权 `.pfm` 真值发送端） |

---

## 四、阶段 4–5：四项实验主结果、Holm 家族多重检验控制与独立法医复算

### 4.1 四项预注册主假设的 Holm-Bonferroni 家族多重校正总表（$\alpha_{\mathrm{FWER}} = 0.05$）

| 排序 | 实验与主假设 | 开发集主统计量与 95% CI | 留出集一次性确认结果 | Holm 校正裁决与阶段 6 分类 |
| :---: | :--- | :--- | :--- | :--- |
| `1` | **`R004-EXP1` 命题 1A**：条件先验引导导致高冲突罕见事实损失 $\Delta_{\mathrm{cond}} > +3.0\text{ pp}$ 且 $\gamma=1$ 斜率显著为负 | `AWGN`: **`+46.46 pp`** (`[44.94, 48.02]`), $\hat\beta_{S,\gamma=1}=-0.692$；衰落: **`+44.72 pp`** (`[43.16, 46.21]`), $\hat\beta_{S,\gamma=1}=-0.757$ | `SVHN-New` 留出 (`1,800` 图)：`AWGN` **`+45.83 pp`** (`[44.27, 47.45]`), $\hat\beta_{S,\gamma=1}=-0.689$；衰落 **`+43.15 pp`** (`[41.57, 44.72]`), $\hat\beta_{S,\gamma=1}=-0.748$ | **显著通过（Holm $p < 10^{-4}$）→ 核心机制确认；缩小救援主张**（1B `0/9` 通过，1C 局部 CSI 未过、`64b` 数字旁路单数字救回 `+18.61 pp`） |
| `2` | **`R004-EXP4` 阶段 A + B 负向容量墙**：文本罕见事实正向覆写 $D_{\mathrm{text}} \ge +5\text{ pp}$，但 `1%/2%` 完整计费 UEP 全方案 `95% UCB < 90%` | `318` 开发文档：$D_{\mathrm{text}} = +87.78\text{ pp}$ (`[84.49, 90.57]`), $D_{\mathrm{ctx}} = -5.69\text{ pp}$；`1%/2%` 全集 $Q_b \le 9.49\% / 17.44\%$（罕见 IV 最大 UCB `40.45%`） | `316` 测试文档：**$D_{\mathrm{text}} = +88.06\text{ pp}$** (`[85.60, 90.43]`), $D_{\mathrm{ctx}} = -5.63\text{ pp}$；`1%/2%` 全集 **$Q_b \le 8.21\% / 15.51\%$**（全子集最大 UCB `17.95% / 27.15% << 90%`） | **显著通过（Holm $p < 10^{-4}$）→ 确认稠密事实保护容量墙**（开启 `R005` 高密度事实流新架构） |
| `3` | **`R004-EXP3` 有向 UNet 假桥归因**：固定 $\eta=0.70$ 下 $\Delta_{\mathrm{UNet}} > \Delta_{\mathrm{VAE}}$ 且超越等范数置换残差 | `100` 评估图 (`1,200` 对)：**$\Delta_{\mathrm{UNet}} = +5.83\text{ pp}$** (`[+3.17, +8.50]`, `87.5%`) vs $\Delta_{\mathrm{VAE}} = +0.83\text{ pp}$ (`[-1.50, +3.17]`, `12.5%`)；超置换残差 **`+6.33 pp`** (`[+3.33, +9.50]`) | 按审计预算守则未开启 `BSDS300` `100` 图留出集（**100% 保持封存**） | **开发集机制显著（Holm 校正后置信区间严格大于零）→ 标记为开发集已核实、留出集未确认** |
| `4` | **`R004-EXP2` 神经音频超额吞噬与盲 UEP**：宽带 MDCT 下超额交互 $J > +0.05$ 且盲 UEP 胜固定前沿 | `28` 源对 (`56` 人)：`T_Energy` $J = -0.1392$ (`[-0.1754, -0.0968]`)，`T_Mask` $J = -0.0291$ (`[-0.0598, +0.0025]`)；盲 UEP 相对固定前沿 **`-0.0039`** (`[-0.0049, -0.0028]`) | 因 `B1/B2/B3` 预注册门全数否决，**严禁开启 `15` 对留出说话人** | **彻底证伪归档**（保住 `30` 人干净语音留出集） |

---

## 五、数据覆盖、独立性审计与留出集消耗台账

1. **官方 `SVHN` 跨集隐藏重复图像捕获**：[prepare_r004_splits.py](scripts/prepare_r004_splits.py) 对斯坦福官方 `train_32x32.mat`（`73,257` 张）与 `R001` 使用过的 `test_32x32.mat`（`26,032` 张）做全量原始 RGB 字节 SHA-256 碰撞扫描时，**抓出 `1` 张官方训练集与测试集逐字节完全相同的重复图像并自动剔除**，写入 [splits_exp1_cert.json](splits_exp1_cert.json)（`svhn_overlap_vs_R001_test32x32_all_26032 = 0`）。
2. **已一次性使用并登记消耗的留出集（后续严禁给改进方案当干净确认集）**：
   - `SVHN test_32x32` `9,032` 张留出池（`R001-EXP1` 已消耗）；
   - `SVHN train_32x32` `holdout_1800` 留出池（本轮 `R004-EXP1` 已一次性确认消耗）；
   - `UD-English-EWT` 官方 `en_ewt-ud-test.conllu` `316` 篇文档（本轮 `R004-EXP4` 已一次性确认消耗）。
3. **100% 保持物理封存、零触碰的干净留出集资产（可供 `R005–R008` 终极确认使用）**：
   - `BSDS300` 官方测试集 `100` 张多人类标注自然图；
   - `Mini-LibriSpeech + AudioMNIST 48 kHz` `15` 对（`30` 名独立说话人）语音留出集；
   - `MNIST` 手写体 `1,800` 张留出集；
   - `ChartQA` `551` 个独立表簇/原始 PNG 留出集；
   - `Middlebury Stereo 2005–2006` `8` 个物理场景族（`12` 景）+ `Middlebury Stereo V3` `15` 个浮点 `.pfm` 高清视差场景；
   - `MultiWOZ 2.2` `1,000` 段测试对话 + `spatstat bei` `3,605` 棵热带雨林空间点位。

---

## 六、可复现配置与脱敏执行命令（仓库根目录相对路径）

```bash
# 1. 重建并核验 R004 四项实验零交集划分证书（外部官方原始数据置于本地非版本控制目录 $LOCAL_DATA_DIR）
python -B rounds/R004/scripts/prepare_r004_splits.py --local-dir "$LOCAL_DATA_DIR" --worktree .

# 2. 运行 R004 四项开发集实验与内置自检（所有大体积逐样本原始日志输出至本地非版本控制目录 $LOCAL_OUT_DIR）
python -B rounds/R004/exp1_survivor1_cfg_hull_sidechannel/run_exp1.py \
  --mode dev --svhn_train_mat "$LOCAL_DATA_DIR/datasets/svhn/train_32x32.mat" \
  --mnist_images "$LOCAL_DATA_DIR/datasets/mnist/t10k-images-idx3-ubyte.gz" \
  --mnist_labels "$LOCAL_DATA_DIR/datasets/mnist/t10k-labels-idx1-ubyte.gz" \
  --ckpt_dir "$LOCAL_OUT_DIR/R001_exp1/ckpt" --out "$LOCAL_OUT_DIR/R004_exp1" \
  --dev_cal_manifest "$LOCAL_DATA_DIR/splits/R004/dev_only/exp1_visual_dev_cal_manifest.json" \
  --dev_eval_manifest "$LOCAL_DATA_DIR/splits/R004/dev_only/exp1_visual_dev_eval_manifest.json" \
  --summary_out rounds/R004/exp1_survivor1_cfg_hull_sidechannel/dev_summary.json

python -B rounds/R004/exp2_survivor2_mdct_8afc_uep/run_exp2.py \
  --split dev --manifest "$LOCAL_DATA_DIR/splits/R004/dev_only/exp2_audio_dev_pairs.json" \
  --out-dir "$LOCAL_OUT_DIR/R004_exp2" \
  --public-summary rounds/R004/exp2_survivor2_mdct_8afc_uep/dev_summary.json

python -B rounds/R004/exp3_sd15_vae_vs_unet_attribution/run_exp3.py \
  --mode dev --manifest "$LOCAL_DATA_DIR/splits/R004/dev_only/exp3_bsds_dev_manifest.json" \
  --out-dir "$LOCAL_OUT_DIR/R004_exp3" \
  --public-summary rounds/R004/exp3_sd15_vae_vs_unet_attribution/dev_summary.json

python -B rounds/R004/exp4_ud_ewt_rare_fact_uep/run_exp4.py \
  --mode dev --splits_dir "$LOCAL_DATA_DIR/splits/R004" \
  --local_out "$LOCAL_OUT_DIR/R004_exp4" \
  --public_dir rounds/R004/exp4_ud_ewt_rare_fact_uep

# 3. 从公开机器可读 JSON 一键重绘 R004 出版级四联诊断图
python -B rounds/R004/scripts/plot_r004_summary.py
```
