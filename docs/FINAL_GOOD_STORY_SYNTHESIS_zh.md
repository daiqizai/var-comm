# 语义通信（层次一 × 层次二）前沿调研、科学故事规划与多方向实证总报告

> [!IMPORTANT]
> **研究边界与学术检索合规声明**：本课题严格遵循“**坚守层次一（信源语义表示 / 生成先验 / 失真—感知权衡）× 层次二（PyTorch 原生衰落、非理想信道状态信息与 MIMO 奇异值子信道），零层次三硬核物理层（无 3GPP LDPC 校验矩阵、无 OAMP、无非凸交替松弛优化）**”的战略定位，且与工作区既有尝试完全正交。本报告文献调研部分使用了 `literature-search-arxiv` 技能检索公开预印本，请查阅并遵守 arXiv API 使用条款（https://info.arxiv.org/help/api/index.html），并在后续引用或复用具体论文材料前核实各论文的许可协议限制（完整文献链接清单见文末第七节）。

---

## 一、战略破局：AI / 信源侧研究者如何做“信道自适应”而不掉进层次三泥潭？

从 AI 与生成模型视角切入语义通信时，面对“增加无线信道自适应”的课题要求，最核心的战略抉择不是“要不要学传统物理层凸优化”，而是**重新定义无线信道在论文叙事中的角色**：

```mermaid
flowchart TD
    L1["层次一：信源与生成先验 (VAE / 扩散 / 失真—感知权衡)"]
    L2["层次二：线性代数无线结构 (块衰落 / CSI 不确定度 / 4x4 MIMO 奇异谱)"]
    Trap1["误区一：退回纯 AWGN 加噪层 (通信顶刊拒稿：无无线结构)"]
    Trap3["误区二：滑入层次三非凸交替优化与 3GPP 链路矩阵 (扬短避长)"]
    Sweet["黄金生态位：用极简 5 行 PyTorch 无线信道结构撞击生成表示几何"]

    L1 --> Trap1
    L2 --> Trap3
    L1 --> Sweet
    L2 --> Sweet
```

1. **为什么不必碰层次三？** 只要无线信道具备**空间/频率非均匀性**（如 $4\times 4$ MIMO 奇异值分解后四条特征流信噪比悬殊 $s_1 \ge s_2 \ge s_3 \ge s_4$，或块衰落子载波深浅交替）以及**信道状态信息（CSI）不确定度**（$\hat{h}_b = h_b - e_b$），仅用 5–10 行 PyTorch 复数矩阵运算就能刻画无线通信最本质的物理矛盾。
2. **什么才是层次一 × 层次二的好问题？** 当传统通信教条（如“功率注水最优”“最大交织分集最优”“有效信干噪比决定一切”）遇上**连续潜空间几何、非线性神经网络编解码器与少步扩散生成先验**时，哪些经典规律依然统治全局（从而必须诚实避坑），哪些经典规律发生了**根本性的反转**（从而诞生高影响力论文）？

围绕这一核心问题，**Antigravity（总方向把控与科学故事构建）× Codex `gpt-6.3-astra`（严苛审稿把关、代码架构与 A800 `GPU 2` 实验执行）** 在 [var-comm](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/VAR_COMM) 的全新独立分支 `feat/l1-l2-generative-channel-adaptive`（工作树目录 [var-comm-l1l2-semcom-lab](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab)）上从零构建了完整实验框架 [l1l2_core](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/l1l2_core)，在 `COCO2017`、`ImageNet-Clean300` 与 `Kodak24` 三大真实数据集上完成了 **三轮递进、7 组实验套件、共 986 项配对评估工况** 的实证与统计审计（2,000 次配对自助法置信区间独立复算最大偏差 $\le 2.08 \times 10^{-14}$）。

---

## 二、2025–2026 前沿脉络与全量实证裁决总表

结合 2025–2026 年最新文献检索（单步/少步扩散 JSCC 如 `OSD-JSCC` / `OSD-JSCC-P`、流匹配无线传输 `FlowSem` / `RFM-MIMO`、无训练正交预编码 `2612.06743`、多天线扩散恢复 `DM-MIMO` 等），我们对全部候选方向设定了**预注册无情基线**与**一票否决判据**，最终实证裁决如下：

| 实验编号与方向 | 核心科学问题（层次一 × 层次二交叉点） | 关键实测证据（三数据集配对检验） | 最终裁决 |
| :--- | :--- | :--- | :--- |
| **主线一（5 / 5B）**<br>`OrthoRoute-DiffMIMO` | 冻结潜空间通过 $4\times 4$ MIMO 传输时，**线性保真接收机**与**少步生成扩散接收机**是否需要截然相反的源谱路由与功率分配策略？ | 自然能量正交时空路由在 **27/27 工况**全胜原始映射（维纳 PSNR **`+3.33 dB`**，`DDIM` LPIPS **`-0.074`**）；更发现**功率策略对偶律**：维纳接收偏好经典 MMSE 注水/带先验自然能量（`19.45–19.57 dB`），而 4 步 `DDIM` 下经典注水反而伤感知，**等功率白化联合路由**（零每图尺度开销）夺得 `23/27` 盲测与 `25/27` 精确尺度第一（LPIPS **`0.3937`**，DINOv2 **`0.4584`**，较原始提升 **`+43.1%`**）。 | **首选旗舰主推**<br>（冲刺 `ICLR / CVPR` 或 `IEEE JSAC / TWC`） |
| **主线二（4 / 4B）**<br>`Matryoshka-MIMO-JSCC` | 单一前向神经编解码器能否通过有序谱前缀嵌套训练，在无反馈、不切码率下抵御强相关/莱斯/针孔低秩 MIMO 秩塌缩？ | 在严格对齐连续奇异值训练谱后，等权谱前缀在全部病态物理信道上显著击败**谱匹配随机丢弃**（莱斯 **`+0.877 dB`**，强相关 $\rho=0.92$ **`+0.747 dB`**）及谱无关前缀（莱斯 **`+0.622 dB`**），消除标准 MIMO 在针孔/近秩-1 下 **`-1.82 dB`** 的塌缩断崖；同时诚实测出无反馈共享编码器在满秩均衡信道存在 **`-0.708 dB`** 的逐次精炼内生代价（裂项容量差权重 `4B` 亦证伪了仅靠损失重加权即可消除该代价的设想）。 | **第二稳健主推**<br>（冲刺 `IEEE TWC / TCOM`，附带明确满秩边界定理） |
| **辅证/储备（3）**<br>`AdaRDP-JSCC` | 在等有效信干噪比（SINR）下，局部“失真—感知”混合门控是否对热噪声与乘性 CSI 误差呈现不同响应？ | 等有效 SINR（3 dB）对照证实完整门控对 CSI 误差方差呈现强烈响应（门控均值 $\Delta\bar{\alpha} = +0.564$ 至 $+0.642$），且块级理想上界存在约 `-0.029` LPIPS 的巨大局部调控空间；但在混合衰落等 PSNR 约束下，轻量局部特征门控相对有效 SINR 门控的 LPIPS 降幅仅 `0.0023–0.0039`（`<1%`），未达 5% 预注册门槛。 | **暂缓独立成文**<br>（机制现象成立，需更强局部感知代理网络才可释放理想上界） |
| **诚实证伪（1）**<br>`ShellCSI-JSCC` | 局部超球壳恒能量约束（$\|Z_b\|^2 = LP$）能否以 1 个实径向自由度换取整块零导频信道估计增益？ | 球壳能量融合确实将信道功率估计 NMSE 暴降 **865 倍**（`0.2717 → 0.000314`，较显式导频仍低 **30.5 倍**），端到端重训也追回 `+0.081 dB` 干净损失；但在复数相干衰落下，盲能量球壳对**残差相位旋转**完全失明，在 `99/99` 含噪工况下负于同时校准相位与幅度的等开销显式正交导频（`-5 dB` CSI 误差下落后 `1.85 dB`）。 | **果断止损**<br>（沉淀为“盲球壳相位瓶颈”反例定理） |
| **诚实证伪（2）**<br>`CommonFade-JSCC` | 在乘性 CSI 误差下，让正相关特征“共享同一衰落块”（反分集）能否保护差分语义结构？ | 潜差分误差正负相关符号反转与闭式公式 $2\sigma_e^2\operatorname{Re}(z_1 z_2^*)$ 精确吻合至小数点后三位（实测 `+0.316 / -0.315` 对比理论 `+0.314 / -0.314`），且在 52 个冻结工况下优于普通交织；但面对**最大交织 + 信源协方差感知 LMMSE 接收机**无情基线时在 **240/240 工况全败**。 | **果断止损**<br>（沉淀为“发送端保分集、接收端挖协方差”准则） |
| **附带证伪（5）**<br>`LocalPrecision` 逐步锚定 | 在 4 步 `SD1.5` 扩散解码中，每步按子带与局部方差做高斯精度回拉能否优于无锚定噪声匹配进入？ | 局部信源—信道双精度虽在 `12/12` 工况击败纯信道精度锚定（类 `DM-MIMO` 硬回拉），但在 **`12/12` 工况全败给无回拉的正交路由 4 步 `DDIM`**（LPIPS `0.542` 对比 `0.386`）——反复向冻结 UNet 注入高噪弱模观测会破坏扩散流形并产生高频硬伪影。 | **果断剥离**<br>（做减法后使主线一更加纯粹有力） |

---

## 三、五组核心实验主图巡礼（可交互翻阅）

````carousel
![图 5：第三轮决胜消融 —— 线性维纳接收与四步扩散接收的功率策略对偶定律（上）及频谱匹配下俄罗斯套娃前缀编码的抗塌缩检验（下）](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/fig5_wave3_clinchers.png)
<!-- slide -->
![图 4：主线一（实验 5）—— 4x4 MIMO 上正交时空子带路由的四步生成恢复定量增益与 Kodak01 同信道同噪声直观视觉对比](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/fig4_exp5_subband_mimo_diff_and_visuals.png)
<!-- slide -->
![图 3：主线二（实验 4）—— 谱前缀俄罗斯套娃 MIMO-JSCC 在总增益归一化、主奇异值固定、真实物理信道族下的抗塌缩表现与乱序因果代价](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/fig3_exp4_matryoshka_mimo_collapse.png)
<!-- slide -->
![图 2：探索方向（实验 3）—— AdaRDP-JSCC 的失真—感知非支配前沿、DINOv2 语义保持、等 PSNR 对比与等有效 SINR 下的信道不确定度门控响应](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/fig2_exp3_adardp_pareto_and_isosinr.png)
<!-- slide -->
![图 1：第一阶段诚实证伪定律（实验 1 & 2）—— ShellCSI 的 30.5 倍功率估计优势为何输给相位导频，以及 CommonFade 潜差分优势为何被交织协方差接收机反超](/root/.liulu-isolated/home/.gemini/antigravity/brain/47ca7cb6-1c17-4c8b-918e-2537e5c99ee6/fig1_wave1_falsification_laws.png)
````

---

## 四、两大高价值推进方向的 `Good-Story` 完整规划卡片

以下严格依据 `good-story` 规范（中文学术叙事体系、受众契约与证据边界校准），为经过三轮实验去伪存真后脱颖而出的**两大主推方向**制定可直接用于开题与论文撰写的科学故事卡片。

---

### 主线一（首选旗舰）：生成式 MIMO 语义通信中的“源谱对齐与功率分配对偶定律”

- **建议投稿目标**：`ICLR / NeurIPS / CVPR`（聚焦冻结基础生成先验与无线特征子空间的几何反直觉对偶）或 `IEEE JSAC / IEEE TWC`（聚焦免重训零开销 MIMO 生成式语义传输）
- **核心代码与数据**：[run_exp5_subband_mimo_diff.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/run_exp5_subband_mimo_diff.py)、[run_exp5b_orthoroute_dissection.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/run_exp5b_orthoroute_dissection.py)、[exp5b_orthoroute_dissection.json](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/results/exp5b_orthoroute_dissection.json)

#### 1. 最强故事
将预训练连续潜变量（如 `SD1.5-VAE`）通过 $4\times 4$ MIMO 奇异值子信道传输时，现有方法默认沿潜通道直接切分特征流，并套用经典线性均方误差理论进行跨模功率注水或在每个扩散步强行拉回信道观测。然而我们通过系统的反事实消融发现：**线性保真接收机与生成式扩散接收机遵循截然相反的最优传输定律**。首先，原始潜通道在空间频率上是宽带混叠的，弱奇异模一旦衰落就会抹除整幅图像的色彩或亮度通道，导致扩散模型产生严重色彩幻觉（见图 4C `Raw DDIM`）；仅需在发送端施加一个离线标定、**零在线边信息比特**的 $2\times 2$ 空间哈尔（Haar）× 4 通道主成分正交变换（将 `60.3%` 的低通语义能量紧致汇聚至主奇异模 $s_1$），即可在全部 **27/27 个跨数据集物理信道工况**下同时大幅提升线性维纳均衡（PSNR **`+3.33 dB`**）与四步 `DDIM` 生成恢复（LPIPS **`-0.074`**）。更出人意料的是关键转折：**经典闭式 MMSE 功率注水虽在线性维纳接收下夺得最高保真度（`19.45 dB`），但在四步扩散接收下反而劣化感知与语义质量（LPIPS 从 `0.430` 退步至 `0.437`）**——因为注水算法在低信噪比下关停或抽干了弱奇异模（0 dB 时平均仅激活 `2.24` 个模），剥夺了生成模型急需的高频结构锚点；相反，**对联合正交子带实施等功率白化发送**（配合离线统计盲反缩放，零每图元数据开销）既利用主奇异模保护了高方差低通骨架，又为高频纹理子带注入了 $3.4\times$ 的发射功率，从而在四步 `DDIM` 下横扫全部对比方案（LPIPS 降至 **`0.3937`**、盲反缩放 **`0.4034`**，DINOv2 语义相似度从 `0.3204` 跃升至 **`0.4584`**）。

#### 2. 这个故事为什么成立
- **关键矛盾（阻力）**：经典通信原理认为“已知子带方差与奇异值谱时，闭式 MMSE 注水永远优于等功率发送”，而生成式 MIMO 先前工作（如 `DM-MIMO` 类采样）又认为“扩散每一步都应利用信道精度把预测拉回接收观测”。我们的实验同时推翻了这两条直觉。
- **改变判断的关键转折**：图 5A 与图 5B 的左右镜像反转——同一套 8 种正交映射与功率策略，左边（线性维纳 PSNR）的最优解是“MMSE 功率注水 / 带先验空间 Haar”，右边（四步 `DDIM` LPIPS 与 DINOv2）的最优解却跳到了“联合时空正交 + 等功率白化”，且逆序映射（`Joint reversed`）直接崩塌 `6.12 dB` PSNR 与 `0.198` LPIPS，形成了无懈可击的双向因果闭环。
- **受众契约**：
  - **编辑**：一眼看到“面向生成式接收机的 MIMO 功率分配与面向线性接收机存在本质对偶”这一兼具简洁性与普适性的新结论；
  - **审稿人**：看到 8 路严格正交剥离（原始恒等、随机 $16\times 16$ 正交全息打散、仅通道 PCA、仅空间 Haar、联合等功率白化、联合自然能量、联合闭式 MMSE 注水、联合逆序）以及精确尺度 vs. 离线盲校准尺度的诚实区分；
  - **领域读者**：一年后仍能用一句话复述——“给线性接收机发 MIMO 要注水保低频，给扩散接收机发 MIMO 要先做时空 KLT 排序再白化等功率喂高频，且千万别在少步 UNet 中间步硬拉回高噪弱模”。

#### 3. 故事主线（建议论文六节结构）
1. **引言（开场与缺口）**：指出现有生成式 JSCC 要么退化为标量 AWGN 去噪，要么在 MIMO 下照搬线性时代的通道切分、MMSE 注水与逐步硬投影，忽视了连续潜空间频谱与扩散得分场（Score Field）的耦合几何。
2. **系统模型与可分离时空正交路由**：在 $4\times 4$ 奇异值 MIMO 上定义零边信息 $16\times 16$ 可分离正交块变换（$2\times 2$ 空间 Haar $\otimes$ 4 通道 PCA），证明其主模低通投影算子与纯空间 Haar 在 $1.23 \times 10^{-8}$ 内代数一致，而高频三模实现了跨通道边缘去相关。
3. **保真接收与生成接收的功率对偶理论分析**：推导线性维纳 MSE 下的闭式注水截断效应（弱模关停），阐明为何少步扩散去噪需要高频条件线索以抑制纹理幻觉，导出“排序保核 + 白化保细节”的设计准则。
4. **实验一（路由与采样器解耦，图 4）**：在 `Kodak24 (512×512)` 与 `ImageNet-Clean300` 上证明自然正交路由 `12/12` 全胜，同时展示噪声匹配单次进入的四步无锚定 `DDIM` 为何全面击败逐步信道精度/局部精度回拉。
5. **实验二（8 路因果剥离与功率对偶验证，图 5A–B）**：扩展至三大数据集 × 三类物理 MIMO（瑞利、强相关克罗内克 $\rho=0.85$、莱斯 $K=10\text{ dB}$）共 27 组工况，完整呈现盲校准与精确尺度下的对偶反转。
6. **讨论与适用边界**：诚实指出在 `0 dB` 极低信噪比强相关（$\rho=0.85$）极端工况下自然能量路由仍有微弱优势（`2/27` 工况），给出按平均信噪比切换白化强度的简单工程推论。

#### 4. 证据地图

| 核心主张 | 支撑证据（来自 `exp5` / `exp5b` 审计数据） | 限制与证据边界 |
| :--- | :--- | :--- |
| 零开销时空正交路由显著消除原始潜通道切分的跨模崩塌 | 自然能量路由在 **27/27 工况**显著击败原始映射：维纳 PSNR `+3.330 dB [3.081, 3.607]`，`DDIM` LPIPS `-0.0739 [-0.0844, -0.0644]`；亦全面击败随机 $16\times 16$ 正交打散（`+2.971 dB` PSNR，`-0.0460` LPIPS）。 | 实验基于冻结 `SD1.5-VAE` 潜空间（CBR = `1/32` 复符号/像素），若换用其他自编码器（如 `SDXL` / `Flux` VAE）需离线重算一次 $16\times 16$ 协方差矩阵。 |
| 线性接收机与少步扩散接收机遵循相反的最优功率分配策略 | 维纳 PSNR 下闭式 MMSE 注水（`19.454 dB`）与带先验空间 Haar（`19.565 dB`）领跑；四步 `DDIM` 下等功率白化联合路由夺得最低 LPIPS（精确尺度 `0.3937`、**零元数据离线盲尺度 `0.4034`**，较自然能量再降 `0.0270 [0.0233, 0.0309]`）与最高 DINOv2（`0.4584`）。 | 精确每图尺度反演隐含 3 个实比例因子；正文主结论应以**零额外比特的离线校准盲反演（`0.4034` LPIPS，`23/27` 胜出）**作为严格公平主指标，精确尺度（`0.3937`）作为上界对照。 |
| 少步冻结扩散接收不宜做逐步信道硬精度投影 | 在全部 `12/12` 工况下，噪声匹配进入的无锚定路由 `DDIM`（LPIPS `0.386`）均大幅优于逐步信道精度回拉（`0.571`）与局部双精度回拉（`0.542`）。 | 该结论针对**免训练冻结 `SD1.5 UNet` 的 4 步快速确定性采样**；若针对特定信道端到端微调专用扩散网络（数十步采样），中间步引导的表现可能不同，主张范围须精确限定于免微调基础生成先验。 |

#### 5. 薄弱点与迈向正式投稿的补强建议
1. **增加第二个基础潜空间验证**（耗时约 30 分钟）：在现有代码上增加 `SDXL-VAE` 或 `FLUX/SD3` 16 通道潜空间的 $8\times 8$ / $4\times 4$ MIMO 实验，证明“排序 + 白化对偶律”跨越不同通道数的现代生成模型普遍成立。
2. **补充完整与 `DM-MIMO` 论文复现协议的对齐讨论**：明确区分“免训练通用基础扩散先验 + 4 步低时延传输”与“针对特定信道训练的多步扩散解码器”。

#### 6. 故事诊断（24 分制量表自评：**22 / 24 分**）
- 核心聚焦度 `3/3` · 议题分量 `3/3` · 内在矛盾张力 `3/3` · 证据充分性 `2.5/3`（补齐第二潜空间即满分） · 推理逻辑链 `3/3` · 改变信念的转折 `3/3` · 主张边界校准 `2.5/3` · 一句话可传播性 `2/3`。

---

### 主线二（高稳健工程与理论并重）：面向病态低秩退化 MIMO 的有序谱前缀嵌套编码（`Matryoshka-MIMO-JSCC`）

- **建议投稿目标**：`IEEE Transactions on Wireless Communications (TWC)` 或 `IEEE Transactions on Communications (TCOM)`
- **核心代码与数据**：[run_exp4_matryoshka_mimo.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/run_exp4_matryoshka_mimo.py)、[run_exp4b_tele_matryoshka_mimo.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/experiments/run_exp4b_tele_matryoshka_mimo.py)、[exp4b_tele_matryoshka_mimo.json](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/results/exp4b_tele_matryoshka_mimo.json)

#### 1. 最强故事
当移动终端或无人机从富散射环境驶入走廊强相关、莱斯强视距（LoS）或针孔（Keyhole）传播环境时，$4\times 4$ MIMO 信道矩阵迅速趋于病态低秩，标准 `DeepJSCC-MIMO` 因弱奇异模上的特征切片丢失而遭遇超过 `3 dB` 的性能断崖；而若采用随机特征包丢弃（Random Dropout）训练抗损编码，又会因强迫所有数据包对称冗余备份粗粒度信息而在全谱信道上损失编码效率。我们利用奇异值分解天然的**确定性单调序**（$s_1 \ge s_2 \ge s_3 \ge s_4$），提出在连续奇异值集中度谱下训练单一共享编码器的有序谱前缀嵌套架构（`Matryoshka-MIMO-JSCC`），打破包间置换对称性，使四个特征包内生分化为“主模语义骨架 $\to$ 次模高频残差”。在严格控制相同网络参数量（`304,544` 参数）、相同码率（CBR $\approx 1/12$）与**完全相同的连续奇异值训练谱分布**后，等权谱前缀编码在全部 11 类受控与真实物理信道族上**全线击败谱匹配随机子集丢弃**（莱斯信道 **`+0.877 dB [0.830, 0.930]`**、强相关克罗内克 $\rho=0.92$ **`+0.747 dB [0.695, 0.802]`**），并在强相关与莱斯信道上显著超越与奇异谱无关的常规渐进前缀编码（`+0.561` 至 `+0.622 dB`）；同时，通过与无超参裂项容量差加权（`TeleMatryoshka`）的对照实验，我们定量揭示了单遍无发送端 CSI 共享神经编码器的**逐次精炼内生代价定律**（在完全均衡满秩信道上相对专化非嵌套模型付出约 `0.71 dB` 的结构性折中，换取低秩退化下最高 `+1.82 dB` 的抗塌缩保护）。

#### 2. 证据地图与关键控制

| 核心主张 | 支撑证据（来自 `exp4` / `exp4b` 审计数据） | 限制与下一步正式投稿补强建议 |
| :--- | :--- | :--- |
| 有序前缀嵌套对随机丢弃的优势并非源于训练信道分布差异 | `4B` 引入严格同奇异谱分布的 `SpecMatched-RandomDropout` 后，等权谱前缀在 11 类信道全胜：Rician `+0.877 dB`、Kron0.92 `+0.747 dB`、Rayleigh `+0.813 dB`、Balanced `+0.680 dB`。 | 随机子集掩码在训练时可能丢弃强模；若在正式论文中再增设一组“仅在弱端随机扰动”的细粒度掩码对照，因果隔离将更加严密。 |
| 连续奇异谱联合训练显著优于离散无谱渐进前缀编码 | 在强相关 $\rho=0.92$（`8/9` 工况置信区间为正，均值 `+0.561 dB`）与莱斯 $K=10\text{ dB}$（`9/9` 工况为正，均值 `+0.622 dB`）上显著胜过 `AgnosticPrefix`。 | 在极端秩-1 针孔（Keyhole）信道上（仅第 1 个包存活，不存在中间奇异值衰减过渡），离散前缀与连续谱前缀打平（差值 `-0.063 dB`），符合物理预期。 |
| 无发送端 CSI 的单遍嵌套编码存在不可靠损失重加权消除的满秩逐次精炼折中 | 即使采用在满秩极限下满足 $w_4 \to 1$ 的裂项容量差损失（`TeleMatryoshka`），因连续随机谱下精确满秩测度为零，共享参数在均衡信道仍保留 `-0.790 dB` 折中。 | **绝佳后续突破口**：若允许发送端获知 1 个标量条件数 $\kappa(H)$（或奇异值熵）驱动编码器末层的轻量正交旋转门，即可在不增加反馈维度的前提下按信道秩在“满秩联合模式”与“低秩套娃模式”间平滑插值！ |

---

## 五、高价值“避坑指南”：本轮被我们诚实证伪的三条迷人陷阱

> [!TIP]
> 在科研探索中，用严苛基线提前排掉“看似数学很美、实则存在隐蔽物理短板”的方向，能够为您节省数月无效投入。本轮完整保留在分支中的三项证伪结果具有极高的理论参考价值：

1. **陷阱一：盲能量球壳自估计信道（`ShellCSI-JSCC`）的“相位短板定理”**
   - **表面诱惑**：让每块长度 $L=32$ 的语义符号落在恒定能量球壳上，接收端确实能把信道功率估计误差降低 **865 倍**（`0.000314`），若只和普通导频均衡比，PSNR 还能微涨 `+0.08 dB`。
   - **致命真相**：无线复数基带信道 $h_b = |h_b|e^{j\theta_b}$ 的均衡瓶颈在 `-5 dB` CSI 误差下由**相位旋转** $\Delta\theta_b$ 主导（导致 I/Q 两路语义正交串扰）。任何对旋转不变的球壳都无法感知相位；而任何能锚定相位的线性子空间投影 $u^H Z_b = c \in \mathbb{R}_+$ 在酉变换下**恒等价于插入 1 个显式正交导频符号**——实测显式导频直接大胜 `1.85 dB`。**结论：在相干复数衰落信道中，永远不要用牺牲球壳自由度去换纯幅度盲估计。**
2. **陷阱二：同衰落反分集编组（`CommonFade-JSCC`）的“接收端协方差遮蔽效应”**
   - **表面诱惑**：把正相关特征放进同一衰落块确实能精确消除 $2\sigma_e^2\operatorname{Re}(z_1 z_2^*)$ 的乘性 CSI 差分抖动（潜差分误差实测下降 `24.35%`，在 52 个冻结工况下 LPIPS 显著优于常规交织）。
   - **致命真相**：一旦接收端升级为**信源协方差感知的多坐标 LMMSE 均衡器**，最大交织分集能让落在强子载波上的相关邻居去“跨块救援”深衰落坐标，在 **240/240 工况**全面反超同块编组。**结论：发送端应永远保持最大物理交织分集，把信源相关性留给接收端联合均衡器或生成先验利用。**
3. **陷阱三：轻量局部失真—感知门控（`AdaRDP-JSCC`）的“代理鸿沟”**
   - **实测诊断**：虽然等有效 SINR 实验漂亮地证明了“热噪声 vs. 乘性 CSI 误差”会触发截然不同的最优生成介入权重（图 2D），且块级真值理想门控（Patch Oracle）拥有高达 `-0.029` LPIPS 的巨大提升潜力（图 2C 红柱），但仅靠 3,506 参数的局部块统计门控在混合衰落下几乎无法兑现该红利。**结论：除非引入具备跨块感受野的深度不确定度预测器（如直接预测局部扩散后验方差与语义漂移风险），否则简单局部插值门控在混合信道上难以显著超越调优后的全局插值。**

---

## 六、全新分支工程交付清单与一键复现指南

所有代码、7 份完整审计 JSON 数据集、19 项数学不变量单元测试、3 份独立统计审计器及 5 组出版级矢量 PDF/PNG 主图均已整洁提交至您指定的 [daiqizai/var-comm](https://github.com/daiqizai/var-comm) 仓库全新本地分支 **`feat/l1-l2-generative-channel-adaptive`**（独立工作树路径：[var-comm-l1l2-semcom-lab](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab)，未改动主工作区任何既有分支，亦未擅自推送到远端）：

- **仓库总览与复现说明**：[README.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/README.md)
- **预注册科学故事蓝图**：[GOOD_STORY_BLUEPRINT_zh.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/GOOD_STORY_BLUEPRINT_zh.md)
- **Codex `gpt-6.3-astra` 首轮审稿级推演原稿**：[astra63_brainstorm_critique.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/astra63_brainstorm_critique.md)
- **三轮分阶段详尽实证报告**：
  - 第一轮（实验 1 & 2）：[wave1_empirical_summary.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/wave1_empirical_summary.md)
  - 第二轮（实验 3, 4 & 5）：[wave2_empirical_summary.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/wave2_empirical_summary.md)
  - 第三轮（决胜实验 4B & 5B）：[wave3_empirical_summary.md](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/docs/wave3_empirical_summary.md)
- **核心模块库**：[channels.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/l1l2_core/channels.py)、[models.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/l1l2_core/models.py)、[ddim.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/l1l2_core/ddim.py)、[grouping.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/l1l2_core/grouping.py)、[metrics.py](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src/l1l2_core/metrics.py)
- **五组出版级矢量主图（PDF + 300 DPI PNG）**：
  - [fig1_wave1_falsification_laws.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/figures/fig1_wave1_falsification_laws.pdf)
  - [fig2_exp3_adardp_pareto_and_isosinr.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/figures/fig2_exp3_adardp_pareto_and_isosinr.pdf)
  - [fig3_exp4_matryoshka_mimo_collapse.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/figures/fig3_exp4_matryoshka_mimo_collapse.pdf)
  - [fig4_exp5_subband_mimo_diff_and_visuals.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/figures/fig4_exp5_subband_mimo_diff_and_visuals.pdf)
  - [fig5_wave3_clinchers.pdf](file:///mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/figures/fig5_wave3_clinchers.pdf)

---

## 七、本轮检索与参考的公开学术文献清单（附原始链接）

以下列出本轮通过 `literature-search-arxiv` 技能及公开学术检索参考的全部相关文献链接（请遵守 arXiv API 条款 https://info.arxiv.org/help/api/index.html 并核查各论文具体许可协议）：

1. **单步与渐进扩散 JSCC**：
   - *OSD-JSCC: Neural Joint Source-Channel Coding with One-Step Diffusion* (2026): https://arxiv.org/abs/2611.06437
   - *OSD-JSCC-P: Progressive Joint Source-Channel Coding with One-Step Diffusion* (2026): https://arxiv.org/abs/2612.20618
2. **流匹配与 MIMO 扩散恢复 / 先前相关工作排查**：
   - *Restoration Flow Matching-Based Channel Refinement and Equalization Correction for MIMO Semantic Communications* (2026): https://arxiv.org/abs/2607.23615
   - *FlowSem: Flow Matching for Adaptive Wireless Image Transmission in Semantic Communication* (2026): https://arxiv.org/abs/2608.21651
   - *Flow Matching-Based Semantic Communication With Time-Aware Structural Residual Injection* (2026): https://arxiv.org/abs/2610.23922
   - *DM-MIMO: Diffusion Models for Robust Semantic Communications over MIMO Channels* (2024, 撞车排查关键对照文献): https://arxiv.org/abs/2407.05289
3. **无训练正交预编码与自适应嵌套/多码率 JSCC**：
   - *Training-Free Channel Denoising for Semantic Communication via Orthogonal Precoding* (2026): https://arxiv.org/abs/2612.06743
   - *SRNLJSCC: Adaptive Deep Joint Source-Channel Coding with Self-Referential Nested Learning* (2026): https://arxiv.org/abs/2612.14817
   - *Bandwidth-Agile Image Transmission with Deep Joint Source-Channel Coding* (Kurka & Gündüz): https://arxiv.org/abs/2009.12480
4. **令牌编码、导频辅助域泛化与失真—感知理论基础**：
   - *STCC: A Unified Source-Channel Semantic Token Coding Framework for Semantic Communications* (2026): https://arxiv.org/abs/2606.11819
   - *Domain-Generalizable Semantic Communications With Pilot-Assisted Adaptation over Wireless Channels* (2026): https://arxiv.org/abs/2611.33758
   - *Adaptive Semantic Communication with Residual Quantization for Resilient Vehicular Networks* (2026): https://arxiv.org/abs/2610.10886
   - *Token Importance-Aware Semantic Communication Enabled Robust Video Transmission* (2026): https://arxiv.org/abs/2611.12928
   - *On Perceptual Lossy Compression: The Cost of Perceptual Reconstruction and an Optimal Training Framework* (Yan et al., ICML 2022): https://proceedings.mlr.press/v162/yan22b.html
