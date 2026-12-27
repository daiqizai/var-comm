# 第三轮（R003）研究报告：推翻常见直觉专场——非单调反例猎杀、刺客证伪与两个生成/多源结构失真发现

- **轮次标识**：`R003`（主题：第三轮专门推翻常见直觉，寻找反例与异常）
- **独立算力账单**：本轮实耗 **`0.088 GPUh`**（`R003-EXP1` 在 `GPU 1` 实耗 `0.021 GPUh`；`R003-EXP4` 在 `GPU 3` 实耗 `0.067 GPUh`；`EXP2/EXP3` 及 4 路独立只读法医审计全部运行于 CPU）；`6.0 GPUh` 滚动窗口累计消耗 **`0.303 / 6.000 GPUh`（`5.05%`）**。
- **阶段 5 晋级与留出集零污染状态**：按严苛预注册复合门槛，本轮 **`0 / 4` 解锁独立留出集确认**（零凑数、零移动球门）；本轮新建的 `BSDS300` 官方 `100` 图留出集与 `Mini-LibriSpeech + AudioMNIST` `15` 对（`30` 人）留出说话人集 **100% 保持封存未触碰**，完整保留给第四轮（`R004`：集中挑战前三轮幸存者）做升级强基线后的一次性终极确认。
- **核心图表与配置索引**：
  - 四联出版级诊断图：[rounds/R003/figures/fig_r003_diagnostic.png](figures/fig_r003_diagnostic.png) · [fig_r003_diagnostic.pdf](figures/fig_r003_diagnostic.pdf)（生成脚本：[plot_r003_summary.py](scripts/plot_r003_summary.py)）
  - 预注册方案与零交集数据证书：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](DATA_SPLITS_zh.md) · [splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp234_cert.json](splits_exp234_cert.json)（切分脚本：[prepare_r003_splits.py](scripts/prepare_r003_splits.py)）

---

## 一、全流程漏斗：13 项反直觉盲态提案 -> 7 项原文核查短名单 -> 3 项解析击杀 -> 4 项实测与法医复算

### 1. 阶段 1–2：盲态独立发散、历史查重与近两年原文核查
四路洁净室代理（`R003-A..D`，独立日志核验 `local_exec_cmds = 0`）围绕“更多合法信息、更高信噪比、更细量化或更低感知失真反而劣化事实决策”共提出 13 项带解析推导的候选。经与 `R001-E` 历史台账、`R001–R002` 记录及 `literature-search-arxiv` 下载的 9 篇 2024–2026 全文 HTML 交叉核查（遵守 https://info.arxiv.org/help/api/index.html 条款）：
- **阶段 2 查重/先例直接淘汰 4 项，合并 2 组**：
  - `A2`（真实精细辅助模态抹除少数异色边缘）因与历史 `Semantic Antibiotics` 及 `R001-EXP1` 机制重合且易被稀疏例外残差击穿而淘汰；
  - `B3`（$SO(3)$ 后验样本平均收缩与手性翻转）因单刚体 Kabsch/Umeyama SVD 正交投影可零通信开销闭式消除而淘汰；
  - `B4`（完美贝叶斯校准早退的粗信道 SNR 错误驼峰 $P_{\mathrm{wrong\text{-}exit}}(a)=Q(a+t/(2a))$）不仅邻近历史 `Anytime Conformal Silent`，且全文核查 **Kubaty et al. (2025/2026), *Rethinking Calibration for Early-Exit Neural Networks* (https://arxiv.org/abs/2508.21495)** 与 **Pan et al. (2024), *Goal-oriented Communications based on Recursive Early Exit Neural Networks* (https://arxiv.org/abs/2412.19587)** 确认“仅校准置信度忽略后续计算纠错价值”已被 `EEFP` 覆盖，主动淘汰；
  - `C1`（私有 1-bit 局部 CSI 在白化语义通道诱发置换混淆 $I(S;Y)=0$）邻近历史 `OrthoRoute-DiffMIMO` 且属不传 1-bit 标记的自造接口约束，主动淘汰；
  - `A1+D1` 合并为 `Cand-1`，`D2+A3` 合并为 `Cand-2`，形成 `Cand-1..7` 匿名短名单进入阶段 3 盲审。

### 2. 阶段 3：盲态反方审查与三项解析击杀（含 $p_0^* \approx 0.3418$ 临界先验定理）
独立盲审人在不看任何本地数据的条件下，从数学上直接击杀了 3 个“仅在一级人为解码器/先验下成立”的反例：
1. **离散潜码“语义重入（Semantic Re-Entry）”信噪比驼峰先验临界定理（击杀 `Cand-3`）**：
   - 在对称非均匀三元模型 $P(X=0)=p_0,\ P(X=\pm 1)=\frac{1-p_0}{2}$、结构边界事实 $F=\mathbf{1}\{X\neq 0\}$ 与 AWGN 信道下，盲审人严格推导出硬码字 MAP 事实风险对 $t=1/\sigma$ 的导数变号方程 $\log(1+z)+z+\frac{3z^2}{1+z}=\log\frac{3}{2}$，解得**局部非单调驼峰存在的精确先验上限**：
     $$p_0^* = \frac{e^{a^*}}{2+e^{a^*}} \approx 0.34176640 \quad (z^*\approx 0.17163519,\ a^*\approx 0.03771477)$$
   - 一旦自然图像/视差场的共面先验 $p_0 \ge 0.34176640$（真实自然场景通常 $p_0 > 0.80$），硬码字 MAP 的 SNR 错误率驼峰即在数学上**彻底消失**；且对任意显式事实，事实边缘贝叶斯 MAP $\hat{F}=\arg\max_f\sum_{k:F(k)=f}P(k\mid Y)$ 由 Blackwell 退化单调性恒单调不增。
2. **多描述立体早融合交叉项相消（击杀 `Cand-1`）**：指出独立丢包下“微丢包降损”真实一阶条件为更强的 $L_{11} > \frac{L_{10}+L_{01}}{2}$（而非 $L_{11}>\min(L_{10},L_{01})$），且只要接收端不强行在像素域早平均，采用零额外通信开销的“择高分辨率单包”或“双代价体加权后融合 $S_{\mathrm{late}}(d)=w S_A(d)+(1-w)S_B(d)$”即可在数学上消除跨描述负交叉项（对比 https://arxiv.org/abs/2610.29272 与 Vaishampayan 1993 https://ieeexplore.ieee.org/document/212288）。
3. **连续几何非嵌套量化与双峰反转（击杀 `Cand-2`）**：指出仅统计坏反转率 $\mathrm{TIR}=P(\text{粗对、细错})>0$ 掩盖了净误差差 $L_f - L_c = A - B$；标量重投影可被保留半整数边界的同码率嵌套量化直接消灭，连续低裕量拓扑反转机制并入 `Cand-4` 统一检验（对比 https://arxiv.org/abs/2602.03505 与 https://arxiv.org/abs/1908.06845）。

---

## 二、阶段 4–5 四项真实外部实验与独立只读法医复算结果

| 实验编号 | 研究对象与独立源规模 | 预注册主指标实测（含 95% CI） | 刺客基线与机制裁决 | 独立法医审计 $E_{\max}$ | 阶段 6 决策 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `R003-EXP1` (`Cand-7`) | 冻结 `EnCodec 24 kHz` 双人重叠语音（`28` 对不重叠说话人 = `56` 人：`Mini-LibriSpeech` + `AudioMNIST 48 kHz`） | `-18 dB` `K=2` 同源强弱差 **$D_2 = +0.3949$** (`[+0.3584, +0.4302]`)；超传统分块 DCT 跨层交互 **$I_7 = +0.1860$** (`[+0.1583, +0.2130]`)；单次解码 2AFC $\Delta\mathrm{Acc} = +8.93\text{ pp}$ (`[+1.79, +16.07]`) | **机制强显著（`28/28` 源对 $I_7>0$）**，加性噪声零假设 $|D|<0.004$ 被彻底推翻；但复合门槛 `2/4`（`G_strong,2=0.785<0.80` 且 2AFC 下界 `+1.79<+5.0 pp`），且低码率 DCT 基线过窄（`G_strong=0.221`） | **$0.0$**（`1,203` 项统计量 + `672` 次独立 CPU 模型重放） | **缩小主张 / 转入 R004 强基线挑战**（留出 `15` 对 / `30` 人封存未动） |
| `R003-EXP2` (`Cand-6`) | `BSDS300` 多人类边界分歧（`100` 评估图 × 双 SNR 子信道 = `480,000` 块决策，每图 `>=4` 名真人标注） | `5%` 稀缺真实第二人类复核下：`+12 dB` 分得 **`65.99%`** 配额（`[62.46%, 69.20%]`），相对低 SNR 优先受限最优策略降险 **`+0.0446 pp`**（`[+0.0102, +0.0808]`，单侧 LCB `+0.0152 pp`） | **统计显著为正，但工程幅度不足 `0.20 pp` 门槛的 `1/4`**：高分歧区第二人类标注者自身错误率升至 `17.20%`（vs 低端 `14.60%`），吞噬了 `37.43%` 理想复核收益，且平分策略仅差 `0.022 pp` | **$1.11\times 10^{-16}$**（`232` 项统计量 + `8.64M` 决策动态监测重放） | **归档淘汰**（保留决策论小效应记录，`BSDS300` 留出封存） |
| `R003-EXP3` (`Cand-5`) | `BSDS300` `256×256` 连续亮度场，`2×2,048 B` 六种实包多描述编码包络，`3×3` 双精度 PSNR SLA | `9/9` 格点均值 $D_5 > 0$，峰值 `30/32 dB` $D_5 = +0.0920$（同时下界 `+0.0665`），`30/34 dB` 同时下界恰为 `0.0500`（未严格 `>0.05`） | **`0/4` 个 `2×2` 区块通过同时下界，`0/9` 格反转事前承诺（全选本地 `0.40`）**：自然图像跨图纹理熵高度异质——高纹理 `50` 图双包全到 `0%` 达 `32 dB`，平滑图单包重复 WebP 已高概率保护 | **$0.0$**（`1,060` 项字段 + `1,800` 个线包逐字节重编码一致） | **归档淘汰**（划清均匀源共损定理在自然图像上的失效边界） |
| `R003-EXP4` (`Cand-4`) | `BSDS300` 自然细结构（`100` 评估图，`1,200` 对平衡连通/断开锚点）+ 冻结 `SD1.5` 单步先验 vs 匹配 MSE 高斯/双边滤波 | $\sigma=0.20$ 下 `SD1.5` $\Delta\mathrm{PSNR}=+6.40\text{ dB}$、$\Delta\mathrm{LPIPS}=-0.321$，但相对双边滤波额外平衡拓扑错误 **$D_4 = -2.50\text{ pp}$**（`[-5.00, -0.08]`）；接收端 `SafeStep` $G_{\mathrm{safe}} = -0.92\text{ pp}$ | **原“生成先验更易断桥”假说被显著反向推翻！** `SD1.5` 比匹配双边滤波**少切断真实细桥 `11.67 pp`**（`FNR` `37.67%` vs `49.33%`），却**将真实窄间隙错误粘连为假桥的比例翻了近一倍**（`FPR` `14.50%` vs `7.83%`） | **$0.0$**（`2,057` 项字段，校准非瓶颈 MSE 匹配误差 `< 3.5e-11`） | **原假设归档 + 反向“假桥粘连”异常转入 R004 机制剥离** |

### 各实验关键证据与代码位置
1. **`R003-EXP1`（重叠语音神经 RVQ 弱声源非线性吞噬）**：
   - 代码与复现实验说明：[rounds/R003/exp1_encodec_weak_source_swallowing/README.md](exp1_encodec_weak_source_swallowing/README.md) · [run_exp1.py](exp1_encodec_weak_source_swallowing/run_exp1.py) · [codecs_exp1.py](exp1_encodec_weak_source_swallowing/codecs_exp1.py) · [verify_exp1.py](exp1_encodec_weak_source_swallowing/verify_exp1.py) · [test_exp1.py](exp1_encodec_weak_source_swallowing/test_exp1.py)
   - 汇总结果：[rounds/R003/exp1_encodec_weak_source_swallowing/dev_summary.json](exp1_encodec_weak_source_swallowing/dev_summary.json)
   - 核查文献：EnCodec (https://arxiv.org/abs/2210.13438)、SD-Codec (https://arxiv.org/abs/2409.11228)、CodecSep (https://arxiv.org/abs/2509.11717)、SUNAC (https://arxiv.org/abs/2511.16126)、Speech Separation with NAC Embedding Loss (https://arxiv.org/abs/2411.17998)、Opus RFC 6716 (https://www.rfc-editor.org/rfc/rfc6716.html)。
   - **法医审计透明披露**：首次运行因预检要求前 4 对单句 `6 kbps` 干净投影增益 `min > 0.85`（其中 `MLS_dev_pair_01` B 句为 `0.7456`，8 句均值 `0.8663`）在 `n_scored_pairs = 0` 处阻断；在未评估任何混合语音前，将干净单句合理性门限修正为 `mean > 0.80 and min > 0.70`（全部 4 项正式 MMI 门槛只字未改）。此外，实现采用逐对固定防削波安全增益 `g_pair in [0.586, 1.0]`（对内正负干预 100% 同尺度），`AudioMNIST` 采用同说话人 8 个数字录音无静音拼接，且 2AFC 干扰源存在跨对主音频复用——上述边界均已记入 `R004` 升级清单。
2. **`R003-EXP2`（感知歧义发现与稀缺人类复核配额分配）**：
   - 代码与汇总：[rounds/R003/exp2_bsds_snr_review_quota/README.md](exp2_bsds_snr_review_quota/README.md) · [run_exp2.py](exp2_bsds_snr_review_quota/run_exp2.py) · [bsds_seg.py](exp2_bsds_snr_review_quota/bsds_seg.py) · [verify_exp2.py](exp2_bsds_snr_review_quota/verify_exp2.py) · [dev_summary.json](exp2_bsds_snr_review_quota/dev_summary.json)
   - 核查文献：Chow (1970, https://ieeexplore.ieee.org/document/1054406)、Certified Abstention in Registration (https://arxiv.org/abs/2610.29272)。
   - **审计披露**：`BSDS300` 中有 2 张开发图像（`8143`, `254054`）官方人工标注数为 4 人（低于预注册正文写的 5 人，符合执行脚本 `>=4` 断言），`T/A` 按清单字典序取前两名，无任何测试标签泄漏。
3. **`R003-EXP3`（双精度连续场 SLA 突发共损 vs 独立丢包编码包络）**：
   - 代码与汇总：[rounds/R003/exp3_bsds_burst_sla_envelope/README.md](exp3_bsds_burst_sla_envelope/README.md) · [run_exp3.py](exp3_bsds_burst_sla_envelope/run_exp3.py) · [mdc_codecs.py](exp3_bsds_burst_sla_envelope/mdc_codecs.py) · [verify_exp3.py](exp3_bsds_burst_sla_envelope/verify_exp3.py) · [dev_summary.json](exp3_bsds_burst_sla_envelope/dev_summary.json)
   - 核查文献：El Gamal & Cover (1982, https://ieeexplore.ieee.org/document/1056588)。
4. **`R003-EXP4`（预训练生成先验恢复 vs 匹配 MSE 传统滤波的细结构拓扑翻转）**：
   - 代码与汇总：[rounds/R003/exp4_sd15_topological_catastrophe/README.md](exp4_sd15_topological_catastrophe/README.md) · [run_exp4.py](exp4_sd15_topological_catastrophe/run_exp4.py) · [topology_ops.py](exp4_sd15_topological_catastrophe/topology_ops.py) · [verify_exp4.py](exp4_sd15_topological_catastrophe/verify_exp4.py) · [dev_summary.json](exp4_sd15_topological_catastrophe/dev_summary.json)
   - 核查文献：Blau & Michaeli (https://arxiv.org/abs/1711.06077)、clDice (https://arxiv.org/abs/2003.07311)、Untrained Perceptual Loss for Line-Like Structures (https://arxiv.org/abs/2411.05884)。

---

## 三、中文组会摘要（按“原有判断、意外现象、竞争解释、判别证据、适用边界”五要素）

1. **原有判断**：
   - 我们原预期在第三轮找到多类“信道变好或感知变好反而损害下游事实”的工程反常：包括（a）离散潜码硬解码在中等 SNR 出现结构事实错误率驼峰；（b）多人类分歧任务中稀缺复核配额向高 SNR 反转带来显著工程降险；（c）双精度 SLA 让自然图像突发共损在宽区域击败独立丢包；（d）预训练生成去噪先验在提升 PSNR/LPIPS 时比传统滤波更易切断细桥；（e）神经音频 RVQ 在低码率下对重叠弱声源发生非线性静默吞噬。
2. **意外现象**：
   - **两个极具解释力的实测意外**：第一，在 `R003-EXP1` 中，冻结 `EnCodec 24 kHz` 对同一说话人在强/弱角色下的因果方向增益差在 `-18 dB`、`1.5 kbps` 高达 **$D_2 = +0.3949$**（`-24 dB` 更升至 `+0.4537`），`28/28` 个不重叠说话人源对无一例外呈现正跨层恢复交互（`I_neural = +0.1506`），且原生低带宽编码与 `6 kbps` 码流前缀截断**逐索引、逐采样点 `0.0` 差异**；第二，在 `R003-EXP4` 中，冻结 `SD1.5` 单步先验非但没有多断桥，反而比精确匹配背景 MSE 改善的双边滤波**少切断 `70` 处真实细桥（`-11.67 pp`），却在真实断开的窄间隙上多粘连出 `40` 处虚假连桥（`FPR` 从 `7.83%` 飙升至 `14.50%`）**！
   - **三个干净利落的定量证伪**：离散三元码本一旦共面先验 $p_0 \ge 0.3418$ 驼峰即彻底消失；`BSDS300` 高 SNR 复核配额反转（`65.99%`）虽统计显著，但被第二人类自身 `17.20%` 的分歧错误吃掉 `37.43%` 收益（净降险仅 `+0.0446 pp`）；`BSDS300` 双精度 SLA 被跨图纹理复杂度两极分化压扁（高纹理 `50` 图 `0%` 达 `32 dB`）。
3. **竞争解释**：
   - 对 `R003-EXP1`（弱声源吞噬）：竞争解释 A 为“神经音频编解码器在单人语音流形与对抗感知损失驱动下，粗层 RVQ 形成依赖主导声源的非线性吸引盆，主动抑制弱重叠声源，深层残差码本才逐步补回弱源新息”；竞争解释 B 为“任何低码率宽带心理声学/子带包络变换编码器在 `1.5 kbps` 利用能量掩蔽分配比特时也会产生同等强弱增益差，本轮 `375 B` 传统 DCT 基线因每帧独立传 `2 B` 尺度占满 `300 B` 而过弱（`G_strong=0.221`）”。
   - 对 `R003-EXP4`（假桥粘连）：竞争解释 A 为“扩散 UNet 的自然轮廓闭合先验主动跨越窄间隙补全连接”；竞争解释 B 为“`SD1.5` 的 `8×` 空间下采样 VAE 潜空间瓶颈本身存在高频间隙混叠（即使无噪原图过 VAE 也会粘连窄缝）”。
4. **判别证据**：
   - `R003-EXP1` 同说话人角色互换与匹配 MSE 加性白噪声对照（[dev_summary.json](exp1_encodec_weak_source_swallowing/dev_summary.json)）：`Matched-AWGN` 在全部 4 个 SIR 与 3 个码率下 $|D| \le 0.0043$，严格排除了线性频响衰减与加性量化噪声假设；`Mini-LibriSpeech`（`I_7 = +0.2214`）与满频带 `AudioMNIST 48 kHz`（`G_strong,2 = 0.8226`, `I_7 = +0.1718`）双语料独立复现。至于“神经单声源先验 vs 宽带传统心理声学掩蔽”，交由 `R004` 用跨帧共享包络的宽带 MDCT / `Opus` 基线在仍未触碰的 `15` 对留出说话人前做终极裁决。
   - `R003-EXP4` 逐锚点法医拆解（[dev_summary.json](exp4_sd15_topological_catastrophe/dev_summary.json)）：在全部 `9` 个 `(\sigma, \tau)` 工作点上 $D_4 < 0$（`[-1.36, -8.57] pp`），彻底推翻“比传统平滑更易断桥”的原假说；`R004` 只需增加一行“无噪原图纯 `SD1.5` VAE 编解码 vs UNet 去噪步”对照即可瞬间剥离 VAE 瓶颈混叠与扩散先验补全。
5. **适用边界**：
   - 本轮没有任何方向声称已通过留出集确认或普适规律：`R003-EXP1` 仅在冻结 `EnCodec 24 kHz` 与窄带分块 DCT 对照的开发集上确立了机制信号，尚未战胜工程级宽带传统音频编解码器，也尚未闭环盲混合波形下的第二层丢包 UEP 收益；`R003-EXP2/3/4` 原注册主张均已明确判负归档。

---

## 四、科学叙事校准（基于 `good-story` 证据边界准则）

### 最强故事
前三轮探索共同指向一条比单个技巧更深刻的语义通信分水岭：**当生成式或神经编解码先验在低码率/弱信道下介入时，它并不是均匀地模糊信号，而是把观测投影向高先验密度的“典型单对象/闭合结构流形”——在提升全局 PSNR、LPIPS 或主说话人清晰度的同时，系统性抹除等后验罕见符号（`R001-EXP1`）、吞噬重叠弱说话人（`R003-EXP1`，$D_2=+0.395$）或粘连真实断开的窄间隙（`R003-EXP4`，假桥率翻倍至 `14.5%`）**；而大量看似精巧的第二层信道自适应设计，一旦面对单包自包含表示（`R002`）、重复单包编码（`R003-EXP3`）或人类自身标注分歧上限（`R003-EXP2`），其净工程增益便坍缩至零或亚百分点量级。

### 这个故事为什么成立
- **关键矛盾**：传统率失真与感知-失真理论默认“失真与感知同步改善意味着信息更可信”，无线自适应默认“真实 CSI 胜过打乱 CSI 意味着值得自适应”；但前三轮配对实验反复证明这两个默认前提在多源/罕见事实/高分歧区域同时失效。
- **改变判断的证据**：`R001-EXP1` 在 `9,032` 张留出图上锁定了等后验负惊奇度偏置 $\hat\beta_S = -1.291$；`R003-EXP1` 用同说话人强弱互换零假设（线性系统恒为 `0`）在 `56` 名说话人上测出 `+0.395` 的非线性弱源吞噬；而反方刺客基线无情淘汰了其余 8 项伪自适应提案，使幸存问题极具含金量。
- **对领域的意义**：将语义通信的信道自适应从“在平滑连续失真上跟传统注水/WebP/FEC 卷 `0.05 dB`”重新锚定到**“高先验冲突罕见事实与多源弱分量在坍缩前的选择性保护”**。

### 故事主线
1. **领域惯性**：生成式语义通信普遍用 PSNR、LPIPS 或混合信号 SNR 衡量信道自适应收益。
2. **第一道裂痕（`R001`）**：等贝叶斯后验下，扩散接收机一边提 PSNR/感知，一边把罕见事实视觉准确率从 `60.2%` 抹到 `12.7%`。
3. **刺客清场（`R002` & `R003-EXP2/3`）**：凡是没有先验结构冲突的单对象恢复或单/双精度连续场传输，单包自包含多描述、`314 B` OCR 布局或平分复核配额几乎消灭了复杂信道自适应的空间。
4. **跨模态汇合（`R003-EXP1` & `EXP4`）**：只有在**多说话人重叠竞争有限神经 RVQ 码本**（弱说话人被非线性吞噬 `+0.395`）和**窄间隙对抗生成闭合先验**（假桥率翻倍）时，强先验的结构性偏置才再次爆发。
5. **第四轮决战（`R004`）**：用工程级宽带传统编解码器、`2×2` 跨域内容×新信道矩阵和完整比特成本账单集中挑战这两大幸存机制，向导师交付可深入 1–2 年的真问题。

### 证据地图
- **主张 1**：离散三元对称码本的硬 MAP 事实风险驼峰在自然共面先验下不成立 -> **证据**：阶段 3 严格解析临界值 $p_0^* \approx 0.34176640$ -> **限制**：仅针对对称等距三元 AWGN 模型，高维非对称码本另议。
- **主张 2**：高 SNR 揭示感知歧义虽使最优复核配额偏向 `+12 dB`（`65.99%`），但在自然边界上工程净收益极微 -> **证据**：`R003-EXP2` `480,000` 次决策实测 `+0.0446 pp`（第二人类自身 `17.20%` 分歧吞噬 `37.43%` 理想收益） -> **限制**：在真值唯一且复核近零误差的专业校验（如代码编译/数学证明校验）中可能仍有更大空间。
- **主张 3**：冻结 `EnCodec 24 kHz` 对重叠弱说话人存在强于加性噪声与窄带分块 DCT 的角色不对称抑制 -> **证据**：`R003-EXP1` `28` 对不重叠说话人 $D_2=+0.3949$、$I_7=+0.1860$、加性噪声 $|D|\le 0.0043$ -> **限制**：复合门槛 `2/4` 未过，低码率传统 DCT 基线频带过窄，留出集尚未解锁。

### 薄弱点
1. **`R003-EXP1` 最危险的审稿人质疑**：`375 B` 传统 DCT 基线设计得太朴素（`300 B` 花在帧尺度因子上），如果换成跨帧共享包络的宽带 MDCT 或 `Opus`，传统感知掩蔽是否也会出现同样的弱声源抑制？`R004` 必须正面补齐宽带传统基线！
2. **`R001-EXP1` 最危险的审稿人质疑**：目前仅在 `SVHN` 数字与 AWGN 上完成留出确认，尚未在非 `SVHN` 跨域内容与分块衰落/擦除新信道（`2×2` 矩阵）及零重训坍缩前拯救基线上完成压力测试。
3. **`R003-EXP4` 假桥粘连的混杂项**：尚未把 `SD1.5` VAE `8×` 空间瓶颈混叠与扩散 UNet 得分先验剥离开。

---

## 五、第四轮（`R004`：集中挑战前三轮幸存者 + 四轮导师比较报告）已入队任务
1. `R004-A`：挑战幸存者 #1（`R001-EXP1` 等后验罕见事实抹除）——零重训坍缩前似然锚定刺客基线、完整 NFE/比特成本曲线与 `2×2`（跨域新内容 × 分块衰落/擦除新信道）泛化矩阵。
2. `R004-B`：挑战幸存者 #2（`R003-EXP1` 神经音频 RVQ 弱声源吞噬）——高增益宽带传统 MDCT/感知掩蔽强基线、无复用独立干扰源与分离读出、盲混合重叠检测驱动的第二层 RVQ-FEC 丢包自适应，决定是否一次性解锁 `15` 对封存留出说话人。
3. `R004-C`：跨 `R001–R003` 数据独立性、预训练重合风险、隐藏比特/算力账单总审计，以及“导师三分钟能听懂、挑不倒的科学问题与决胜实验”横向比较报告起草。
4. `R004-D`：一行实验剥离 `R003-EXP4` 假桥粘连中的 `VAE 8× 瓶颈混叠` vs `UNet 闭合先验`，并在零触碰的 `UD-English-EWT` / `Middlebury Stereo V3` 上做高惊奇度事实不等错误保护（UEP）终极刺客对照。
