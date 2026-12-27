# 语义通信（层次一 × 层次二）全量调研、科学故事规划与三路旗舰论文实证总报告

> [!IMPORTANT]
> **研究边界与学术检索合规声明**：本课题严格坚守“**层次一（信源语义表示 / 生成先验 / 失真—感知权衡）× 层次二（PyTorch 原生衰落、非理想信道状态信息与 MIMO 奇异值子信道），零层次三硬核物理层（无 3GPP LDPC 校验矩阵、无 OAMP、无非凸交替松弛优化）**”的战略定位，且与工作区既有尝试完全正交。本报告前沿调研使用了 `literature-search-arxiv` 技能检索公开预印本，请查阅并遵守 arXiv API 使用条款（https://info.arxiv.org/help/api/index.html），并在后续复用具体论文材料前核实各论文许可协议限制（完整文献原始链接见第七节）。

---

## 一、全局研究全景：从去伪存真筛选到三篇完整旗舰论文落地

围绕“偏 AI / 信源侧研究者如何做出兼具物理深度与生成模型特色的信道自适应语义通信”，**Antigravity（总方向规划与科学故事架构）× 多路并行 Codex `gpt-6.3-astra` 子智能体（三卡 A800 GPU 隔离编码、多随机种子训练、`< 10⁻¹¹` 统计复算审计与双栏 LaTeX 论文编译）** 在 [var-comm](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/VAR_COMM) 全新独立分支 **`feat/l1-l2-generative-channel-adaptive`**（统一工作树：[var-comm-l1l2-semcom-lab](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab)）上完成了两阶段完整工程闭环：

```mermaid
flowchart TD
    Phase1["第一阶段（Waves 1–3，986 组配对工况）：严苛无情基线去伪存真"]
    Kill1["诚实证伪 1：ShellCSI 盲球壳功率估计虽强 30.5 倍，但受困于复数残差相位短板"]
    Kill2["诚实证伪 2：CommonFade 反分集潜差分虽吻合闭式解，但全败给交织 + 协方差感知 LMMSE"]
    TrackA["旗舰主线 A（1,263 组工况 + 10 页论文）：OrthoRoute-DiffMIMO 源谱路由与功率分配对偶律"]
    TrackB["旗舰主线 B（888 组 3 种子工况 + 11 页论文）：2Bit-Kappa-Matryoshka 谱熵条件套娃 MIMO"]
    TrackC["旗舰主线 C（51 组 3 种子前沿工况 + 9 页论文）：Context-AdaRDP 空间失真感知门控与相位伪纹理机理"]

    Phase1 --> Kill1
    Phase1 --> Kill2
    Phase1 --> TrackA
    Phase1 --> TrackB
    Phase1 --> TrackC
```

### 全仓交付规模与审计精度一览

| 阶段 / 旗舰路线 | 核心突破结论 | 覆盖数据集与基础模型 | 审计工况数与统计复算误差 | 已编译双栏论文 PDF 与报告 |
| :--- | :--- | :--- | :--- | :--- |
| **路线 A（首选旗舰）**<br>`OrthoRoute-DiffMIMO` | 揭示**接收机功率策略对偶律**：线性维纳偏好经典注水（`20.35 dB`），而少步扩散下注水因关停弱模导致纹理幻觉（砖墙变平滑木板！）；**零边信息确定性校准等功率预白化（$\beta=0$）**将噪声各向异性压缩 `8.09×`，**2 步预白化 `DDIM`（`0.3335` LPIPS）以 `1/6` 算力击败 12 步注水（`0.4148`）**；跨 **32 通道 `VQVAE`** 斩获 **`+5.71 dB`** PSNR 并锁定“未收缩异方差弱模噪声敏感度”普适根源。 | `Kodak24 (512²)`、`OpenImages (512²)`、`ImageNet-Clean300`、`COCO2017`<br>模型：`SD1.5` + `32-ch VQVAE` | **1,263 组工况**、154 张分层表<br>最大复算偏差 **$2.84 \times 10^{-14}$** | [main.pdf (10 页)](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/main.pdf)<br>[REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/REPORT_zh.md) |
| **路线 B（工程与理论并重）**<br>`2Bit-Kappa-Matryoshka` | 攻克无反馈套娃编码的满秩均衡折中：仅引入 **2 比特量化奇异谱熵反馈**（发送端仅增 `+0.98%` 参数、零接收端元数据），即挽回均衡信道 **`74.8%`** 的逐次精炼代价（距专化模型仅 `0.102 dB`），同时在低秩退化信道族保持 **`+0.908 dB`**（针孔 `+1.409 dB`）优势，在 **全 3 个训练种子**、`15%` 反馈误码率与多码率下稳居第一。 | `COCO2017`、`ImageNet-Clean300`、`Kodak24`、`OpenImages`<br>模型：45 个 3 种子端到端 `ConvNeXtMIMO` | **888 组工况**、392,507 项统计量<br>最大复算偏差 **$4.92 \times 10^{-14}$** | [main.pdf (11 页)](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/main.pdf)<br>[REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/REPORT_zh.md) |
| **路线 C（机理与门控突破）**<br>`Context-AdaRDP` | 破解前序块级 MLP 失效之谜：升级噪声匹配生成端点与整图端到端 `MSE + λ·LPIPS` 多尺度 U-Net 门控后，在六大迁移评测中相对全局标量降低 LPIPS **`7.39%–23.88%`**，**挽回块理想参考差距的 `73.5%–106.4%`**（像素域混合 `51/51` 胜潜域）；并首次定量分离出**纯相位旋转诱发跨通道生成伪纹理**（LPIPS 恶化 `+0.133` 至 `+0.148`）的核心物理机制。 | `COCO2017`（1,040 训练/校准 + 120 测试）、`ImageNet`、`Kodak24 (512²)`、`OpenImages (512²)` | **51 组 3 种子前沿工况**<br>最大复算偏差 **$0.0$** | [main.pdf (9 页)](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/main.pdf)<br>[REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/REPORT_zh.md) |
| **前序基座（Waves 1–3）**<br>预筛选与两条反例边界定理 | 建立统一复数衰落 / MIMO 库与两条严格负向边界定理（`ShellCSI` 盲球壳相位瓶颈定理、`CommonFade` 交织协方差接收统治定理）。 | `COCO2017`、`ImageNet-Clean300`、`Kodak24` | **986 组工况**<br>最大复算偏差 **$2.08 \times 10^{-14}$** | [wave1](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/wave1_empirical_summary.md) · [wave2](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/wave2_empirical_summary.md) · [wave3](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/wave3_empirical_summary.md) |

---

## 二、三大旗舰路线核心成果主图巡礼（可交互翻阅）

````carousel
![路线 A 主图 1：正交时空子带能量紧致化对比与 Kodak01 同信道直观证据 —— 注意经典 MMSE 注水配合扩散（第 4 列）因关停弱模把石砖墙幻觉成了平滑横木板，而零开销确定性预白化 EqCal（第 6 列）完美还原每一道石砖缝隙！](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/trackA_fig1_mechanism_and_basis.png)
<!-- slide -->
![路线 A 主图 2：功率分配取决于接收机 —— 连续白化指数 β 扫描、线性维纳与四步 DDIM 的全指标双向镜像反转，以及 2 步预白化击败 12 步经典注水](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/trackA_fig2_power_duality_and_steps.png)
<!-- slide -->
![路线 A 主图 4：跨第二基础模型（32 通道 VQVAE）泛化与无扩散条件下的机理剥离 —— 联合 KLT 暴涨 +5.71 dB，且移除维纳收缩直接复现白化功率偏好的正负翻转](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/trackA_fig4_cross_backbone_vqvae.png)
<!-- slide -->
![路线 B 主图 1：仅需 2 比特谱熵反馈即可弥合满秩与低秩谱折中 —— 奇异谱熵分布、高/低熵二维前沿（含 3 种子标准差）与 11 类受控及物理 MIMO 信道表现](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/trackB_fig1.png)
<!-- slide -->
![路线 B 主图 3：实际无线链路压力测试 —— 0 至无穷比特量化饱和曲线（2 比特即达饱和）、15% 反馈误码率稳健性、时间老化与非理想导频 CSI 交叉点](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/trackB_fig3.png)
<!-- slide -->
![路线 C 主图 1：填平空间失真—感知理想鸿沟 —— 噪声匹配生成端点升级、多尺度像素域完整门控相对全局标量降低 7.4%–23.9% LPIPS（挽回 74%–106% 块参考差距）且 51/51 工况优于潜域混合](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/trackC_fig1.png)
<!-- slide -->
![路线 C 主图 3 & 4（上：相位旋转诱发生成失准机理；下：Kodak03 与 OpenImages 空间权重热力图）—— 在 Kodak03 上像素完整门控（23.78 dB / 0.278 LPIPS）同时在 PSNR 上击败保真端点并在 LPIPS 上追平生成端点，清晰恢复帽檐 Bahamas 字样且保持天空零幻觉](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/trackC_fig4.png)
<!-- slide -->
![前序第一阶段诚实证伪主图：ShellCSI 的 30.5 倍功率估计优势为何输给相位导频，以及 CommonFade 潜差分优势为何被交织协方差接收机全面反超](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/fig1_wave1_falsification_laws.png)
````

---

## 三、三大旗舰论文的 `Good-Story` 终版科学故事与证据地图

### 1. 旗舰论文 A：`OrthoRoute-DiffMIMO` —— 面向生成式与线性 MIMO 接收机的源谱路由与功率对偶定律

- **投稿定位**：`ICLR / CVPR / NeurIPS` 或 `IEEE JSAC / IEEE TWC`
- **完整编译论文**：[papers/trackA_orthoroute_diffmimo/main.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/main.pdf)（源文件 [main.tex](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/main.tex)，中文详报 [REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/REPORT_zh.md)）
- **最强故事**：当连续视觉潜空间通过多天线奇异值子信道传输时，线性均方误差接收机与少步扩散生成接收机遵循**相反的最优功率分配律**。我们证明：首先通过零在线边信息的可分离时空正交变换（`2×2 Haar ⊗ 4-ch PCA` 或 `4×4 DCT ⊗ PCA`，主模能量紧致度逼近无约束全协方差 KLT 至 `0.28%` 以内）将低通语义核心锚定于最强奇异模，可在 `SD1.5`（**`+4.17 dB`** 维纳 PSNR）与 32 通道 `VQVAE`（**`+5.71 dB`** 连续维纳 PSNR）两大基础模型上彻底消除原始通道切分的色彩与结构崩塌；进而，经典闭式 MMSE 功率注水虽最大化线性接收 PSNR，却因截断弱奇异模迫使少步扩散模型凭空捏造高频几何（如将石砖墙面幻觉为平滑木板，LPIPS 恶化 `+0.0847`），而**基于离线统计量的确定性等功率预白化（`EqCal, β=0`，零每图元数据开销）**将接收潜空间的噪声各向异性压缩 `8.09×`，在四步 `DDIM` 下实现 PSNR（`+0.578 dB`）、MS-SSIM（`+0.0247`）、LPIPS（`-0.0428`）与 DINOv2（`+0.0545`）的全维度反转胜出（配对交互效应达 **`+0.752 dB [0.692, 0.805]`**），并在 $2\times 2 / 4\times 4 / 8\times 8$ 天线规模、`-10 dB` 非理想 MIMO CSI 以及无扩散的 `VQVAE` 多尺度残差量化对照中得到一致验证。
- **证据边界与诚实限定**：在 `0 dB` 极低信噪比下，固定 PSNR 最优指数由 $\beta=0$ 温和移动至 $\beta=0.25$（LPIPS 仍以 $\beta=0$ 最优 `0.4563`）；在 `-10 dB` 严重 MIMO CSI 失配下，`DDIM` 与线性收缩之间存在 `+0.302 dB` 平滑 PSNR 与 `-0.091` 感知 LPIPS 的正常率失真感知分化，已在论文第五节透明呈现。

---

### 2. 旗舰论文 B：`2Bit-Kappa-Matryoshka` —— 仅用 2 比特奇异谱熵反馈弥合神经 MIMO 满秩与塌缩折中

- **投稿定位**：`IEEE Transactions on Wireless Communications (TWC)` 或 `IEEE TCOM`
- **完整编译论文**：[papers/trackB_kappa_matryoshka_mimo/main.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/main.pdf)（源文件 [main.tex](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/main.tex)，中文详报 [REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/REPORT_zh.md)）
- **最强故事**：无反馈有序谱前缀神经 MIMO 编码虽能消除低秩信道下的断崖式塌缩，却受制于单遍共享编码器的逐次精炼结构约束而在满秩均衡信道付出显著保真代价；反之，完整发送端信道状态信息（CSIT）反馈又带来高昂开销与移动老化脆弱性。我们提出仅反馈 **2 比特量化归一化奇异谱熵** $\hat{h} \in \{0.125, 0.375, 0.625, 0.875\}$，在发送端编码器内（仅增 `+0.977%` 参数，接收端无需获知反馈比特）平滑调控特征包的嵌套冗余度。跨越 **45 个三随机种子模型、四大数据集与 11 类 MIMO 信道**的审计实验证明：`2Bit-Kappa-Matryoshka` 在全部 3 个种子上夺得全局最高平均 PSNR（`23.068 ± 0.016 dB`），将满秩均衡信道的折中消除了 **`74.8%`**（`+0.303 dB`），同时在低秩退化信道族大胜标准 MIMO **`+0.908 dB`**、击败同分布随机丢弃 **`+0.626 dB`** 及保主模细粒度随机丢弃 **`+0.196 dB`**；参数匹配零信息对照证实 **`95.7%` 的增益严格源于 2 比特谱熵信息**，且在 `15%` 反馈误码率下仍保留 `91.6%` 增益，与精确注水结合后在退化信道上释放出标准模型 **`3.3×`** 的注水协同增益。
- **证据边界与诚实限定**：当接收端导频 CSI 恶化至 `-10 dB` 严重失配时，噪声虚高弱奇异值使估计谱熵产生向上偏置（论文命题 3 给出严格下界证明），此时零反馈前缀反超 `0.031 dB`（两者仍均领先标准模型近 `+0.5 dB`）；此外在纯 MSE 训练下零反馈前缀保持略优约 `0.0036` 的 LPIPS。

---

### 3. 旗舰论文 C：`Context-AdaRDP` —— 像素域多尺度空间失真—感知导航与相位旋转下的生成失准

- **投稿定位**：`IEEE Transactions on Multimedia (TMM)`、`IEEE TWC` 或 `NeurIPS / ICLR`（可信生成通信方向）
- **完整编译论文**：[papers/trackC_context_adardp/main.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/main.pdf)（源文件 [main.tex](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/main.tex)，中文详报 [REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/REPORT_zh.md)）
- **最强故事**：在频率选择性衰落信道上混合保真重建与扩散生成重建时，为何前序轻量逐块门控几乎无法超越全局常数混合，而理想分块搜索却预示着巨大的感知红利？我们证明症结在于**跨块感知感受野割裂与全局固定扩散入口失配**。通过构建局部噪声匹配四步 `DDIM` 生成端点，并在整图可微 `MSE + λ·LPIPS` 目标下训练 $\lambda$ 条件化多尺度上下文门控（`Context-AdaRDP`），像素域平滑空间混合在六大零样本迁移评测中相对全局标量大幅降低等 PSNR 下的 LPIPS **`7.39%–23.88%`**（挽回分块参考差距的 **`73.5%–106.4%`**），并在 **`51/51` 个共同 PSNR 预算工况**下全面击败单次解码的潜域空间混合。更进一步，通过严格分布对齐（KS 统计量 `0.000`）的自然瑞利等有效 SINR 干预与幅度—相位正交分解实验，我们揭示了两个深刻机理：① 在正常衰落迁移中，双端点图像分歧本身已编码了约九成局部链路退化强度，显式解耦 CSI 在受控噪声源切换（`C2` `35/45` 胜出）中发挥关键纠偏作用；② **纯乘性相位旋转**会将复数基带 I/Q 潜通道混叠为看似锐利的**结构化生成伪纹理**（较等能量幅度误差使生成 LPIPS 暴增 `+0.133` 至 `+0.148`），导致盲目依赖高频边缘活度的潜域门控在 $50^\circ$ 相位抖动下发生过度信任生成的反向越界。

---

## 四、统一分支目录导航与一键复现索引

当前统一主分支 `feat/l1-l2-generative-channel-adaptive`（工作树：[var-comm-l1l2-semcom-lab](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab)）已整洁集成全部基础模块、三路深度扩展代码、12 份审计 JSON 结果、17 组出版级矢量 PDF/PNG 主图及 3 篇完整编译论文：

- **仓库总入口**：[README.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/README.md)
- **三篇编译完成的英文双栏学术论文（PDF + LaTeX 源码 + 中文深度技术报告）**：
  1. **路线 A（`OrthoRoute-DiffMIMO`）**：[main.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/main.pdf) · [main.tex](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/main.tex) · [REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackA_orthoroute_diffmimo/REPORT_zh.md)
  2. **路线 B（`2Bit-Kappa-Matryoshka`）**：[main.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/main.pdf) · [main.tex](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/main.tex) · [REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackB_kappa_matryoshka_mimo/REPORT_zh.md)
  3. **路线 C（`Context-AdaRDP`）**：[main.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/main.pdf) · [main.tex](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/main.tex) · [REPORT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/papers/trackC_context_adardp/REPORT_zh.md)
- **源码与独立统计审计器**：
  - 基础库与前序实验：[src/l1l2_core](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/l1l2_core) · [verify_wave1.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/verify_wave1.py) · [verify_wave2.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/verify_wave2.py) · [verify_wave3.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/verify_wave3.py)
  - 路线 A：[src/trackA_orthoroute](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/trackA_orthoroute) · [experiments/trackA](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/trackA) · [verify_trackA.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/trackA/verify_trackA.py)
  - 路线 B：[src/trackB_matryoshka](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/trackB_matryoshka) · [experiments/trackB](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/trackB) · [verify_trackB.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/trackB/verify_trackB.py)
  - 路线 C：[src/trackC_adardp](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/trackC_adardp) · [experiments/trackC](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/trackC) · [verify_trackC.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/trackC/verify_trackC.py)

---

## 五、公开检索文献原始链接归属清单

以下列出本课题通过 `literature-search-arxiv` 技能及公开检索参考的全部学术文献链接（请遵守 arXiv API 条款 https://info.arxiv.org/help/api/index.html 并核查各论文具体许可协议）：

- *OSD-JSCC: Neural Joint Source-Channel Coding with One-Step Diffusion* (2026): https://arxiv.org/abs/2611.06437
- *OSD-JSCC-P: Progressive Joint Source-Channel Coding with One-Step Diffusion* (2026): https://arxiv.org/abs/2612.20618
- *Restoration Flow Matching-Based Channel Refinement and Equalization Correction for MIMO Semantic Communications* (2026): https://arxiv.org/abs/2607.23615
- *FlowSem: Flow Matching for Adaptive Wireless Image Transmission in Semantic Communication* (2026): https://arxiv.org/abs/2608.21651
- *Flow Matching-Based Semantic Communication With Time-Aware Structural Residual Injection* (2026): https://arxiv.org/abs/2610.23922
- *DM-MIMO: Diffusion Models for Robust Semantic Communications over MIMO Channels* (2024): https://arxiv.org/abs/2407.05289
- *Training-Free Channel Denoising for Semantic Communication via Orthogonal Precoding* (2026): https://arxiv.org/abs/2612.06743
- *SRNLJSCC: Adaptive Deep Joint Source-Channel Coding with Self-Referential Nested Learning* (2026): https://arxiv.org/abs/2612.14817
- *Bandwidth-Agile Image Transmission with Deep Joint Source-Channel Coding* (Kurka & Gündüz): https://arxiv.org/abs/2009.12480
- *STCC: A Unified Source-Channel Semantic Token Coding Framework for Semantic Communications* (2026): https://arxiv.org/abs/2606.11819
- *Domain-Generalizable Semantic Communications With Pilot-Assisted Adaptation over Wireless Channels* (2026): https://arxiv.org/abs/2611.33758
- *Adaptive Semantic Communication with Residual Quantization for Resilient Vehicular Networks* (2026): https://arxiv.org/abs/2610.10886
- *Token Importance-Aware Semantic Communication Enabled Robust Video Transmission* (2026): https://arxiv.org/abs/2611.12928
- *On Perceptual Lossy Compression: The Cost of Perceptual Reconstruction and an Optimal Training Framework* (Yan et al., ICML 2022): https://proceedings.mlr.press/v162/yan22b.html
