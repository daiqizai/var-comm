# 论文叙事架构与证据核验卡（IEEE TCCN Major Revision 全面去混淆修订版）

**英文题目**：*Single-Checkpoint Prefix-Nested QAM for Digital Semantic Image Transmission With Soft Posterior Restoration and Spatial-Variance Subband Routing*  
**投稿合规指标**：双栏正式版严格控制在 **13 页整**（含全部 7 幅双栏矢量图、独立 `Algorithm 1`、7 张原生字号表与 52 篇核验参考文献，**零图表侵入参考文献区**）、英文摘要 **< 200 词**、关键词 **5 个**，单/双栏均 **0 `Overfull \hbox` / 0 编译警告**。  
**定位层级**：第一层（语义表征压缩与感知—失真折中）× 第二层（标准数字方形 QAM 星座嵌套映射、一维软后验单步瓶颈恢复与 3GPP 多径子带空间方差路由）。

---

## 单主线核心故事（方案 A：部署约束下的单模型数字语义收发机）

商用数字无线前端要求发射符号严格落在 3GPP 标准方形 QAM 星座格点上，同时系统需在射频硬件阶数上限（EVM ceiling）、固定传输比特预算（`Iso-Bit`）与 3GPP 多径频选衰落之间无缝适配。本文在预训练 `SwinJSCC` 骨干上构建了**零码本二进前缀嵌套 QAM 收发机（`Swin-NQ`）**，通过 $\tanh$ 压扩与 $2^b$ 级二进均匀标量量化，使单一模型无需任何 VQ 码本或承诺损失即可原生输出 `{QPSK, 16-QAM, 64-QAM, 256-QAM}`；接收端利用方形 QAM 的正交可分性将二维软解调降至 $2\sqrt{M}$ 次一维贝叶斯评估，输出闭式条件均值与融合后验方差及 $1/(3\cdot 2^{2b})$ 格内底噪的不确定度代理（全量 `300` 张 `ImageNet-Clean300` 共 `4,800` 个子带 Spearman 秩相关 $\rho_{\mathrm{cube}} = 0.9920$），驱动**单步（`N=1`，模块耗时 `4.30 ms`、端到端 `30.90 ms`）**瓶颈恢复器（`UCLR`）；在 3GPP `TDL-C`（24 径）与 `TDL-A`（23 径）多径 OFDM 链路下，零新增参数的块内空间方差路由通过显式计费的 `45 bit` 5G NR `CRC-6` 辅助 Polar 短码控制头（占用同样的 `80` 个保留 QPSK 控制槽位，计费速率 `3.9609 bit/sym`）显著超越零开销**符号级频域交织（`SymInterleave`，`4.0000 bit/sym`）**，并在 FDD 量化信道反馈失配（`-15 dB`）下避免隐式零控制头排序路由超过 `10 dB` 的失步崩溃。

---

## 六大审稿质疑闭环与关键证据地图

| 核心论断 | 论文对应章节与公式/引理 | 对应图表 | 精确核验指标（`6,600` 步从头训练） |
| :--- | :--- | :--- | :--- |
| **同阶去混淆全面胜出**（去除 `FM` 损失干扰 + 逐帧匹配 $P_{\mathrm{frame}}/N_0$ + `6,600` 步收敛） | 第 III-A、IV-A、VI-B 节，式 (2)–(3), (7)–(10) | `Table I`–`Table III`, `Fig. 2`, `Fig. 3(e),(g)`, `Fig. 4` | Stage-1 同阶 `16-QAM`（`36.65M`）在 `Kodak24` **全部 7/7 个 AWGN SNR** 上 `PSNR/LPIPS/DISTS` 逐点配对 95% CI 均严格排除零（`4 dB +0.29 dB`, `10 dB +0.23 dB` vs `VQ-16QAM`），在 `Clean300` 上 `DISTS` 7/7、`PSNR/LPIPS` 6/7（`1~18 dB`）显著（`-2 dB` 统计持平）；对 Swin 骨干 `DeepJSCC-Q` 适配基线在两套数据集全部 **7/7 个 SNR** 显著占优（`+0.20~+0.49 dB`） |
| **单模型多阶切换真实价值（`Iso-Bit` 跨阶交叉）** | 第 VI-C 节 | `Table IV(a),(b)`, `Fig. 2(d)`, `Fig. 3(f)` | 固定总比特载荷 `0.250 bpp`（`16,384 bits`）：中低 SNR（`4–7 dB`）宽通道 `QPSK (k=64)` 领先 `16-QAM (k=32)` `+0.25~+0.26 dB`，中高 SNR（`10–18 dB`）`16-QAM (k=32)` 反超 `+0.43 dB`（`Kodak24`）/ `+0.73 dB`（`Clean300`）；`0.375 bpp` 下 `QPSK (k=96)` 与 `64-QAM (k=32)` 呈现 `+0.85 dB -> -0.48 dB` 显著交叉 |
| **多尺度自适应 `BPG + 5G NR LDPC` 强数字基线** | 第 VI-A、VI-B2 节 | `Table II`, `Table III(c)`, `Fig. 2`, `Fig. 4` | 允许 `1×, 1/2×, 1/4×` 降采样回退将 `-2 dB` BPG 中断率从 `37.5%/87.7%/94.5%` 清零至 `0.0%` 并恢复 `PSNR`（`23.91 dB`），但粗尺度量化导致 `LPIPS` 劣化 `2.5×`（`0.607 vs 0.244`）、`Clean300 Top-1` 跌至 `1/3`（`11.0% vs 33.0%`） |
| **独立 `6,600` 步重训的接收端消融与单步 `UCLR`** | 第 IV-B~C、VII-A 节，式 (11)–(18) | `Table V`, `Fig. 5(a)–(d)` | 1D 软后验较独立重训 `Hard-ML` 在 `-2 dB QPSK` 提升 `+0.57~+0.74 dB`、在 `3GPP TDL-C` 提升 `+0.24~+0.48 dB`；单步 `N=1`（`30.90 ms` AWGN GPU）与两步 `N=2`（`34.91 ms`）在 32 个 `Kodak24` AWGN 工况平均绝对差仅 `0.008 dB`，较无 `UCLR`（`33.15M`）提升 `+0.04~+0.19 dB`；独立重训 `w/o Uncert.` 表明去显式不确定度特征后可通过 $\mu_c$ 贝叶斯收缩恢复绝大部分可靠性信息（而仅去掉格内底噪 `w/o 1/(3L^2)` 在自适应 `TDL-C` 损失 `0.03~0.04 dB`） |
| **3GPP `TDL-C`/`TDL-A` 多径归因与 `CA-Polar-160` 控制码** | 第 V-A~B、VII-B 节，`Lemma 1`, `Remark 1`, `Algorithm 1`, 式 (19) | `Table VI`, `Fig. 6`, `Fig. 7(c)–(j)` | 共享单一 Stage-2 权重下，将多径主导增益归因于**固定 `16-QAM` 零参数空间方差路由**（降级原命题/定理并引用 HLP 1952、Fox 1966、Chow 1995、Campello 1998，如实说明 `16 dB` 混合阶存在 `+0.08 dB` 微弱残差收益）；单码字 `[160, 45+CRC6] CA-Polar`（CPU 辅助 `CA-SCL` 总耗时 `43.41 ms`）将 `4 dB` 控制头 FER 降低 `4.1×`（`15.3%->3.7%`）、`8 dB` 降至 `0/432`（Clopper-Pearson 上界 `0.69%`；`0/300` 为 `0.99%`），在 `8 dB` 超越零开销符号交织 `A_sym` `+0.48 dB`（`Kodak24 TDL-C`）与 `+0.42/+0.43/+0.39 dB`（`Clean300 TDL-C/TDL-A/4-Tap`） |
| **标准正交 MMSE 非理想 CSI 与 TDD/FDD 双工交叉** | 第 III-B、VII-B3 节，式 (5)–(6) | `Table VII`, `Fig. 7(a),(b)` | 采用标准正交分解 $h_s = \hat{h}_s + e_s$（$\hat{h}_s \perp e_s$）：互易 TDD 下隐式零头 `A_hlp` 全程有效；而在含 `-15 dB` 加性反馈噪声的 FDD 下，隐式 `A_hlp` 在 `0` 至 `-15 dB` CSIR NMSE 下暴跌 `>10 dB`（`-10 dB` 处跌 `9.75 dB`），显式 `45 bit` Polar 路由在 `Kodak24 TDL-C` 直至 `-15 dB` CSIR NMSE 保持 `+0.20~+0.48 dB` 显著增益，在 `Clean300 TDL-C` 直至 `-20 dB` 保持 `+0.26~+0.42 dB` 显著增益并在 `-15 dB` 与符号交织统计持平 |
