# R023 预注册实验方案（实例 B｜生成先验与关键事实保护 · 专项第 4 轮 · 经阶段三 `--effort xhigh` 反方盲审修订冻结版）

## 一、本轮核心科学问题与阶段三反方盲审揭示的竞争解释

在 `R022`（发布提交 `6a7f34d05d3d0d790973edccde339623a0f1773e`）完成对整牌混合前缀-陪集码（被双 `GF(16)` Reed–Solomon 综合征 `C3` 击败）、各向异性全局模糊硬判决充分性（先验校正对称校准 `D1` 在高歧义槽位达无噪对数池化的 `96.25%/96.72%`）以及后验熵衰减扩散引导（被同覆盖率选择性错误检验与 $\gamma^*=1.60$ 强常值引导证伪）的严格定量裁定后，本轮吸收阶段三独立盲审（`session_id = 01a2c30a-a7fd-7ce2-9a65-af48e5055f82`, `--effort xhigh`，零仓库访问）的全部阻断性意见，聚焦以下两道可因果拆解的深层机制锋面：

1. **锋面一（`R023-EXP1`：零边界框整牌通信中“消息已解对却写不出可读像素”的 $48.50\% \to 20.40\%$ 书写鸿沟——显式笔画拓扑 vs 无字形空间寻址广播 vs 单教师快捷适应）**：
   - **经核实的经验反常**：在 `R022-EXP1` `B=24 C0`（`16+8` 维）上，`C3` 的接收端整串消息完全匹配率已达 `48.50%`（`485 / 1,000` 牌），但进程隔离异构盲评器 `IsolatedSepPyramidWholePlateReader` 在生成像素上的整牌完全匹配率仅 `20.40%`（`204 / 1,000` 牌），即条件正确书写上界 $W_{\mathrm{correct}} = P(R=D \mid D=T) \le 204 / 485 = 42.06\%$——**至少 `281` 张（逐牌实数 `287` 张，另有 `6` 张来自 $D\neq T$ 视觉被动纠错）接收机已经把整串号码完全解对的门牌，在像素生成阶段未能写成跨架构可读的清晰门牌**（即便在无噪 `24-D` 瓶颈下，辅助教师槽位读出 `82.08%` vs 隔离盲评槽位读出 `48.49%` 亦存在逾 `33 pp` 落差）。
   - **三种竞争解释（阶段三盲审要求严格解耦）**：
     - **解释 A1（空间槽位寻址缺失）**：现有解码器仅把 `24-D` 全局潜向量上采样至全图，只要提供接收端自预测的槽位空间支撑窗口 $w_j(u,v;\hat{\theta})$ 并广播无字形的 `11` 类后验嵌入（**无字形空间后验广播 `B0/B1`**），无需任何显式数字笔画模板即可弥合书写鸿沟；
     - **解释 A2（显式笔画拓扑结构先验必要性）**：在仅 `0–16` 个含噪视觉维的超低预算下，卷积解码器难以仅凭局部像素重建损失稳定生成跨位抗粘连的笔画拓扑；提供零额外线比特、仅由接收端预测布局放置的纯解析几何笔画画布（**标准字形画布 `C0/C1`**）能在匹配无字形空间广播的条件下显著提升条件正确书写率 $W_{\mathrm{correct}}$；
     - **解释 A3（单一辅助分类教师快捷适应 vs 普通重建域失配）**：解码器训练中的单一分类教师交叉熵正则诱导了针对特定教师架构的高频或判别捷径（通过双异构开发教师 $T_A, T_B$ 的对称交互项 $S_{\mathrm{teacher}} = \frac{1}{2}[(a_{A\mid A}-a_{A\mid B}) + (a_{B\mid B}-a_{B\mid A})]$ 及温和低通滤波干预直接检验），同时必须量化“强字形重写把解码错误的号码 $D \neq T$ 也写得更逼真（推高 $W_{\mathrm{wrong}} = P(R=D \mid D\neq T)$ 并削弱视觉纠错 $C_{\mathrm{visual}} = P(R=T \mid D\neq T)$）”的事实安全代价。

2. **锋面二（`R023-EXP2`：推翻“条件伙伴熵 $H(J\mid K)$ 普适二分”直觉——接收端条件伙伴决策增益 $\Delta_{\mathrm{partner}}$、似然比否决窗与实例异质局部遮挡检验 + 固定像素三读出器解耦的 `AURC_[0.4, 1.0]` 选择性风险检验）**：
   - **主动修正理论主张（吸纳阶段三盲审 World-1 / World-2 精确反例与似然比否决窗命题）**：阶段三盲审构造了精确十数字反例——两个世界中 $A_{\mathrm{tx}}=72.00\%$、$A_z=69.57\%$、Top-2 召回率 $100\%$ 且条件伙伴熵均达最大值 $H(J\mid K)=\log_2 9 \approx 3.17\text{ bits}$，但在接收边信息已隐含伙伴身份的 World 1 中传输第二候选 $J$ 的贝叶斯增益为 **`0.00 pp`**，而在独立辅助噪声的 World 2 中增益达 **`+17.05 pp`**！因此**无条件宣称“高 $H(J\mid K)$ 必然打开硬判决缺口”在数学上不成立**。真正的判别量是扣除实例置信度统计量 $S_{\mathrm{conf}}$ 与接收端全部可见观测 $(Z, V)$ 后的**接收端条件伙伴决策增益**：
     $$\Delta_{\mathrm{partner}} = \mathbb{E}\!\left[\max_d P(T=d \mid W, J)\right] - \mathbb{E}\!\left[\max_d P(T=d \mid W)\right], \qquad W = (K, S_{\mathrm{conf}}, Z, V),$$
     同时闭式分析揭示：在双侧似然比区间 $\frac{p_{(1)}}{p_{(2)}} \le \mathrm{LR}_Z \le \frac{p_{(1)}+p_{(2)}}{2 p_{\mathrm{other}}}$（即 $1.30 \le \mathrm{LR}_Z \le 46.0$）上，无序对 `{K, J}` 在真值属于 `{K, J}` 且边信息落入对外的条件事件上精确损失 $\frac{1}{2}(p_{(1)}-p_{(2)})P(Z\notin\{K,J\}\mid T\in\{K,J\}) = \frac{1}{2}(p_{(1)}-p_{(2)})\frac{8(1-p_z)}{9}$ 的首二排序信息（当 $1 \le \mathrm{LR}_Z < p_{(1)}/p_{(2)}$ 时有向对另享有对内额外优势 $\max(0, p_{(1)}\frac{1-p_z}{9}-p_{(2)}p_z)$；而保序伙伴对 $(K, J)$ 在边信息似然比落入否决窗 $p_{(1)}/p_{(2)} < \mathrm{LR}_Z < p_{(1)}/\bar{p}_{\mathrm{nb}}$ 时严格占优，并在上界拐点 $p_z^* = 26/89$ 取得连续解析峰值）。
   - **竞争解释 B1（实例可靠性 vs 实例伙伴身份）**：在等源端识别率（$A_{\mathrm{tx}}\approx 72\%$）的**实例异质局部笔画遮挡退化**（随机方位局部遮挡条使同一 Top-1 猜测 $K$ 在不同样本上对应不同遮挡混淆伙伴 $J$，且接收端正交模糊观测 $Z$ 不获知遮挡掩码）下，若 `16` 态伙伴编码跑赢 `10` 态硬标签 `D1`，更简单的解释是“多出的 `6` 个状态只是传递了实例级低置信度标志，让接收端在难例上信赖边信息 $Z$”——必须同时用**完全屏蔽非 Top-1 类别身份的 `16` 态伙伴盲置信分裂基线 `D3b_PartnerBlind16`** 以及**保持 $(K, \text{margin})$ 不变但在层内条件随机打乱伙伴身份的反事实对照 `REG3_RandPartner`** 双重夹击检验！
   - **竞争解释 B2（`ECE` 改善不蕴含 `AURC` 排序改善 + 像素自评耦合）**：任何严格单调递增的置信度变换均不改变拒绝排序与风险-覆盖面积 `AURC`（即便大幅改变 `ECE`）。因此“$\gamma^*=1.60$ 强引导生成清晰像素 + 离散校准后验 `S_disc` 负责选择性拒答”是否真优于用独立视觉 OCR 置信度 `S_ocr` 在同一批生成像素上拒答，必须在**固定生成像素 + 三路完全分离读出器（通信融合读出器 / 独立 OCR 置信打分器 / 物理隔离最终像素判卷器）**下通过部分风险-覆盖面积 $\mathrm{AURC}_{[0.4, 1.0]}$ 与超额风险面积 $\mathrm{eAURC}_{[0.4, 1.0]}$ 实测裁决。

---

## 二、近两年全文文献与经典先例核查（`literature-search-arxiv` HTML 全文核对）

1. **两阶段字形结构引导场景文字超分 `TiGeSR`**：Luo et al., *"Restore Text First, Enhance Image Later: Two-Stage Scene Text Image Super-Resolution with Glyph Structure Guidance"*, `arXiv:2510.21590v3`（2026-08，`CC-BY-4.0`，全文 HTML 核对：https://arxiv.org/html/2510.21590v3 ）。其第一阶段用 `MSE + Focal + Dice` 恢复高分辨率二值文字骨架掩码再引导第二阶段图像增强，但假定高维空间特征图直连（无 `16/24` 维带噪信道瓶颈），且未设置**无字形空间后验广播对照（`B0/B1`）**以剥离“空间寻址”与“字形笔画拓扑”，亦未检验消息出错时强字形重写导致的错误事实固化率 $W_{\mathrm{wrong}}$。
2. **连续流匹配与离散词元扩散耦合生成 `DualTSR`**：Niu et al., *"Coupled Continuous–Discrete Generation for Scene Text Image Super-Resolution"*, `arXiv:2608.04525v1`（2026-08，全文 HTML 核对：https://arxiv.org/html/2608.04525v1 ）及 **需求感知混合分辨率扩散 `DMRD`**：Chi et al., *"Demand-Aware Mixed Resolution Diffusion for Scene Text Image Restoration"*, `arXiv:2612.25817v1`（2026-12，全文 HTML 核对：https://arxiv.org/html/2612.25817v1 ）。二者验证了文本概率分支与视觉生成分支协同及引导尺度的敏感性，但均未针对有限码长信道译码输出建立 $P(R=T)=P(D=T)W_{\mathrm{correct}}+P(D\neq T)C_{\mathrm{visual}}$ 的精确因果分解，亦未通过双异构教师交互项 $S_{\mathrm{teacher}}$ 审计分类器梯度过拟合。
3. **有限字母表动作风险语义通信与双边压缩分布式假设检验外界**：Zhang & Su, *"Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures"*, `arXiv:2612.26515v1`（2026-12，全文 HTML 核对：https://arxiv.org/html/2612.26515v1 ）指出任务语义准确率不能唯一识别下游动作风险；Yasutada Oohama, *"New Outer Bound for Distributed Hypothesis Testing in the Case of Two Sides Data Compression"*, `arXiv:2612.26903v1`（2026-12，全文 HTML 核对：https://arxiv.org/html/2612.26903v1 ）及经典先例 Berger (1979), Han & Amari (1998), Geifman & El-Yaniv (2017, SelectiveNet / Risk-Coverage `AURC`)。本轮首次给出伙伴熵反例、似然比否决窗与接收端条件伙伴决策增益 $\Delta_{\mathrm{partner}}$，并在带噪 `[8,4,4]` 信道上用条件随机化伙伴与固定像素三读出器 `AURC_[0.4, 1.0]` 完成实证判别。

---

## 三、数据治理、校准预锁定铁律与外部公开源审计

1. **数据集与严格“先锁 `dev_cal`、后读 `dev_eval`”代码级防火墙**：继续使用 `DS-057` 开发池（`dev_train` `2,400` 牌、`dev_cal` `600` 牌、`dev_eval` `1,000` 牌 [`2,718` 字]）。**硬性工程约束**：两场实验脚本必须在仅加载 `dev_train` 与 `dev_cal`（且不反序列化任何含 `dev_eval` 统计的证书文件！）的情况下完成全部模型训练、五折按牌分组样本外（5-fold OOF）统计、超参数与代表候选选择并落盘 `dev_cal_selection_lock.json`（`locked_before_dev_eval_touch: true`），**此后才允许在代码中首次调用 `load_wp_pool("dev_eval")` / `load_dev_pool("dev_eval")`**！`holdout_locked.npz`（`1,000` 牌）保持 `0o400` 物理密封；`dev_eval` 已在 `R020–R022` 用于开发评估，全部结论如实标定为同开发评估集严格配对机制验证。
2. **外部公开场景文字源增量审计（详见 [DATA_SPLITS_zh.md](DATA_SPLITS_zh.md)）**：本轮新增审计 **Google Research `HierText`**（https://github.com/google-research-datasets/hiertext ，标注许可 `CC-BY-SA-4.0`，`11,639` 张高密度层次化自然场景文字图，每图平均 `>100` 词，底图源自 `Open Images v6`，与实验室历史 `OpenImages` 存在潜在底图同源需先按 `image_id` 排重，且版式密度远超 `2–4` 位短门牌）以及 **`UZ-ST` 超远变焦真实光学退化场景文字集**（Luo et al. `TiGeSR`, https://github.com/OpenVeraTeam/TiGeSR / HuggingFace `mxluocv/UZ-ST`，代码 `Apache-2.0`，`5,036` 对 `×14.29` 真实光学变焦图像对，主体为中文商铺招牌而非纯阿拉伯数字门牌且需核查上游图像再分发条款），说明暂不混入主数字协议而登记为后续跨域扩展候选的科学依据。

---

## 四、`R023-EXP1` 冻结实验设计（整牌 $3\times 2$ 空间字形因子实验 + 双异构教师交互审计）

### 4.1 100% 冻结前向波形、接收后验与零真值泄漏自监督墨迹矩布局头
- **完全复用 `R022` 冻结种子通信前端与预锁定校准参数**：按与 `R022-EXP1` 严格相同的固定随机种子序列在 `dev_train` 重建前端（`T_A`, `Codec24`, `Score24`）并**直接只读加载 `rounds/R022/exp1_whole_plate_hybrid_and_mbr/results/dev_cal_selection_lock.json` 中已预锁定的通信超参 `(E_prot, alpha_prot, tx_posterior_marginal, rx_mbr_lambda)`（零通信前端重调参，与 `R022` 已发布解码结果及 `Legacy` 盲评读出逐牌零偏差复现）**，在完全相同的配对信道抽样下评测三个代表通信体制：① 主检验体制 **`B=24` `[16+8]` 双 `GF(16)` 综合征 `C3_ControlNR16_DoubleGF16_MDS_16D`**（`C0_AWGN` 与 `C1_Fading_BurstErasure`）；② 低预算辅助体制 **`B=16` `[8+8]` 单 `GF(16)` 陪集 `W4b_GF16_Coset_8D`**（`C0_AWGN` 与 `C1_Fading_BurstErasure`）；③ 无信道噪声上界对照 **`Stage2_Noiseless_24D`**（干净 `z_24` + 源端自预测后验）。所有参评渲染器接收**逐比特完全恒等的接收端可见输入 $(z_{\mathrm{denoised},24}, M_{\mathrm{rx}} \in [0,1]^{4\times 11}, q_{\mathrm{len,rx}} \in [0,1]^3)$，零额外线比特**，且对应的接收端 `DEC_JOINT_MBR` 解码串 $D$ 在训练渲染器前完全冻结！
- **零真值泄漏的接收端布局预测器 `RxLayoutPredictor`**：
  - 训练期仅在 `dev_train` 干净 `32×64` 原图上提取无监督局部高对比度墨迹二阶矩（归一化水平/垂直重心 $(c_x, c_y)$ 与半宽 $(w_x, w_y) \in [0,1]^4$，**零读取数据集人工 `digits.bbox` 标注**！）作为回归目标，训练接收端小多层感知机 $\hat{\theta} = g_{\mathrm{layout}}(z_{\mathrm{denoised},24}, q_{\mathrm{len,rx}})$；测试期 `100%` 使用接收端预测 $\hat{\theta}$ 与接收端边缘后验 $(M_{\mathrm{rx}}, q_{\mathrm{len,rx}})$，严禁触碰真值串长 $L$、真值数字 $T$ 或原图矩！（另在评估期单独记一格显式标注的诊断干预 `DIAG_CLEAN_THETA_ONLY`，用于定量拆解 `C1` 下布局偏移与后验扩散各自的真实贡献。）

### 4.2 主实验 $3 \times 2$ 六格因子矩阵（逐参数精确相等 $\Delta\text{params}=0$，共享多尺度像素 + `3×3` Sobel 边缘损失）与双教师诊断
- **因子一（空间语义表示：三水平，全部先构造零可训练参数的 `16` 通道空间条件张量再经完全同构的 `1×1 Conv + BatchNorm + SiLU` 投影层注入主干，使 `A, B, C` 可训练参数量逐整数严格相等 $\Delta\text{params} \equiv 0$；外加 `R022` 原始无后验直注解码器 `Legacy_R022_Dec24` 历史锚点）**：
  1. **`A`（`GlobalCond`：全局后验条件解码器）**：将整牌汇总的 `10` 类数字后验质量、`4` 个槽位活跃度及全局归一化坐标 $(u,v)$ 广播为无槽位窗口掩码的 `16` 通道全局空间特征图；
  2. **`B`（`SpatialBroadcast_NoGlyph`：阶段三反方最致命控制——无字形空间后验广播）**：利用预测布局 $\hat{\theta}=(\hat{c}_x, \hat{c}_y, \hat{w}_x, \hat{w}_y)$ 与预测位数分布 $q_{\mathrm{len,rx}}$ 构造可微软矩形槽位支撑窗口 $w_j(u,v;\hat{\theta}, q_{\mathrm{len,rx}})$，在窗口内广播 `10` 类数字后验常数平面 $\sum_{j=0}^{3} w_j(u,v)\,M_{\mathrm{rx}, j, d}\cdot 1$、`4` 个槽位窗口掩码及槽内局部归一化坐标（**拥有与 `C` 完全一致的 `16` 通道结构、`1×1` 投影层、空间槽位寻址与后验信息，但严格不含任何预设笔画几何模板**！）；
  3. **`C`（`CanonicalGlyphCanvas`：显式解析几何笔画画布引导）**：在完全相同的预测槽位窗口 $(u,v;\hat{\theta}, q_{\mathrm{len,rx}})$ 内，仅将 `B` 前 `10` 个通道中的常数 `1` 替换为纯解析数学坐标定义的 `0..9` 标准几何线段/圆弧笔画模板 $G_d(\tilde{u}_j, \tilde{v}_j) \in [0,1]$（零外部字体文件、零基于评测器调优！），合成 `10` 通道逐数字笔画概率画布 $\sum_{j=0}^{3} w_j(u,v)\,M_{\mathrm{rx},j,d}\,G_d(\tilde{u}_j,\tilde{v}_j)$ 拼接同组 `4` 槽位掩码与 `2` 局部坐标，经完全同构的 `1×1` 投影层注入完全同参数量（$\Delta\text{params}=0$）的卷积残差渲染网络！
- **因子二（辅助分类器梯度：二水平 + 第二异构教师随机化）**：
  - **`0`（`ZeroCE`：零分类器梯度 -> `A0, B0, C0`）**：仅优化多尺度像素 `L1/MSE` + 标准 `3×3` Sobel 卷积核空间梯度边缘重建损失；
  - **`1_TA`（`SingleTeacher_TA`：单一开发教师 `T_A` 交叉熵辅助损失 -> `A1_TA, B1_TA, C1_TA`）**：每一步优化均叠加权重 $\lambda_{\mathrm{ce}}=0.15$ 的 `T_A`（`IndependentWholePlateBlindReader`）像素读出交叉熵；
  - **`1_TB`（双异构教师对称随机化诊断 -> `A1_TB, B1_TB, C1_TB`）**：在 `dev_train` 上独立训练架构异构的第二开发教师 `T_B`（逐图零均值单位方差强度归一化 + `GroupNorm` + 空洞分组残差卷积 + `Conv1d` 序列头 `DilatedWholePlateTeacherB`），用完全相同超参训练 `A1_TB, B1_TB, C1_TB`，计算每一空间架构下的双教师对称交互项：
    $$S_{\mathrm{teacher}} = \frac{1}{2}\left[(a_{A\mid A} - a_{A\mid B}) + (a_{B\mid B} - a_{B\mid A})\right],$$
    并对生成图像及干净原图施加温和固定高斯低通滤波（$\sigma_{\mathrm{LP}}=0.75\text{ px}$）检验 $S_{\mathrm{teacher}}$ 的高频特异性。
- **单槽位反事实局部可控性干预与评估防火墙**：
  - 在 `B=24 C0` 上固定 $(z_{\mathrm{denoised},24}, \hat{\theta}, q_{\mathrm{len,rx}})$ 与其余槽位不变，仅将槽位 `1` 的后验翻转为 $(d_1 + 5)\bmod 10$，测量隔离盲评器在槽位 `1` 的目标翻转跟随率、相邻槽位 `0` 的保持不变率及槽内外像素 `L1` 扰动集中比；
  - `dev_cal` 在 Phase A 仅利用重建 `PSNR` 非劣门限（相对 `A1_TA` 下降不超过 `0.35 dB`）与**交叉开发教师准确率**（`0` 与 `1_TA` 组用未参与训练的 `T_B` 评分，`1_TB` 组用未参与训练的 `T_A` 评分，**全程零触碰 `IsolatedSepPyramidWholePlateReader`**！）唯一锁定代表渲染器并落盘 `dev_cal_selection_lock.json`；Phase B 加载 `dev_eval` 后落盘 `0o400` 重建数组并由独立子进程调用 `IsolatedSepPyramidWholePlateReader`（`SHA-256 = 6160d6c6...`）一次性判卷！

### 4.3 `H1a_R023` 与 `H1b_R023` 精确分解确认门
对每个格子精确分解 $P(R=T) = P(D=T)W_{\mathrm{correct}} + P(D\neq T)C_{\mathrm{visual}}$，同时报告整牌级与逐槽位级的 $W_{\mathrm{correct}} = P(R=D \mid D=T)$、$W_{\mathrm{wrong}} = P(R=D \mid D\neq T)$、$C_{\mathrm{visual}} = P(R=T \mid D\neq T)$、整牌 `PSNR` 及墨迹前景加权 `PSNR_fg`：
- **`H1a_R023`（显式笔画拓扑超越无字形空间广播门）**：在主体制 `B=24`（`C3`, `16+8`）的 `C0` 与 `C1` 双信道上，由 `dev_cal` 预锁定的字形画布代表方案相对**同教师配置下的无字形空间广播控制（`C` vs `B`）**及全局条件基线 `A1_TA`：
  1. 在隔离盲评器的条件正确整牌书写率 $W_{\mathrm{correct}}^{\mathrm{plate}}$ 上**同时击败无字形空间广播 `B` 与全局基线 `A1_TA` 至少 $+3.00\text{ pp}$**（`10,000` 次整牌自助法 `95% CI` 下界 $> 0$），且总体隔离盲评整牌 `EM` 与逐槽位准确率相对两者均净增 $> 0$（`95% CI` 下界 $> 0$）；
  2. 整牌 `PSNR` 点估计相对 `A1_TA` 下降不超过 `0.35 dB`（前景 `PSNR_fg` 不下降超过 `0.50 dB`）；若 `B` 与 `C` 均大幅击败 `A` 但 `C - B < +3.00 pp`，**如实判 `H1a_R023` 显式笔画必要性失败，收窄结论为“空间槽位寻址即可解释主要书写增益”**，并如实报告 $W_{\mathrm{wrong}}$ 上升与 $C_{\mathrm{visual}}$ 下降的事实安全权衡！
- **`H1b_R023`（单教师快捷适应因果识别门）**：在 `B=24 C0` 上双教师对称交互项 $S_{\mathrm{teacher}} \ge +3.00\text{ pp}$（`95% CI` 下界 $> 0$），**且**去除单教师梯度（`ZeroCE` vs `SingleTeacher_TA`）在同空间架构下使隔离盲评整牌 `EM` 或逐槽位准确率净提升 $> 0$（`95% CI` 下界 $> 0$）；若 $S_{\mathrm{teacher}} > 0$ 但去除教师梯度反而降低隔离盲评准确率，如实判 `H1b_R023` 强形式失败并定性为“存在教师特异性适应，但辅助语义监督对跨架构可读性仍有净正贡献”。

---

## 五、`R023-EXP2` 冻结实验设计（条件伙伴决策增益 $\Delta_{\mathrm{partner}}$ 与固定像素三读出器 `AURC`）

### 5.1 因子 A：三档等源准确率退化体制 $\times$ 伙伴盲置信分裂与条件随机化伙伴对照
- **三档严格匹配 $A_{\mathrm{tx}}\approx 72\%$ 的源端退化体制（所有退化参数仅在 `dev_cal` 锁定，识别与视觉支路输入完全相同的退化图 $x_{\mathrm{tx}}$，零清晰像素旁路，零遮挡掩码泄漏给接收端！）**：
  1. `REG1_HomogHorizBlur`：沿用 `R022` 冻结的全局水平模糊（$\beta^*=2.25$，`dev_eval` $A_{\mathrm{tx}}=72.11\%$，低条件伙伴熵，伙伴关联完整）；
  2. `REG2_HeterogLocalStrokeOcc_Intact`：**实例异质局部笔画遮挡条退化**——由确定性实例种子在每张源端单字图上施加随机方位（水平横梁/垂直竖柱/正反对角笔画带四类之一）的局部遮挡高光带与轻微散焦（遮挡带半宽与对比度参数仅在 `dev_cal` 网格校准以匹配 `REG1` 的 `dev_cal` `Reader_R001` Top-1 准确率 `|ΔAcc_cal| <= 1.0 pp`），使同一 Top-1 猜测 $K$ 因被遮挡笔画部位不同而具有更高的实例伙伴熵 $H(J\mid K)$（同步报告全体类频、源端 margin 分位数、Top-2 召回率、第二候选命中率 $P(T=J\mid T\neq K)$、样本外 $H(J\mid K)$ 及样本外估计的接收端条件伙伴决策增益 $\widehat{\Delta}_{\mathrm{partner}}$）；
  3. **`REG3_HeterogLocalStrokeOcc_RandPartner`（阶段三反方决定性因果干预）**：保持 `REG2` 的源端图像、Top-1 决策 $K=Y_{(1)}$、排序后验幅值 $(p_{(1)}, p_{(2)}, \dots)$、`8-D` 视觉潜变量波形及接收端边信息 $Z$ 逐样本完全不变，仅在信道编码前将第二候选身份 $J$ 替换为从 `dev_train` 样本外同 `(K, margin_tertile)` 层内条件随机抽样的 $\tilde{J}$（并用同样条件随机化后的 `dev_train` 5 折 OOF 消息重新拟合接收端转移似然 $T(m\mid d)$，绝不让接收端承受模型失配）！
- **两档正交接收边信息强度扫描（直接实测 `Proposition-1b` 似然比否决窗效应，且发送端阈值与功率 $E_{\mathrm{prot}}$ 全程在无边信息 `WZ0 dev_cal` 上一次性盲锁定！）**：
  - `WZ1_WeakOrthoVert`（弱正交垂直模糊边信息，`dev_cal` 单独识别率 `~55%`，对应中等似然比否决窗区域）与 `WZ2_MatchedOrthoVert`（匹配正交垂直模糊边信息，`dev_cal` 单独识别率 `~72%`）。
- **同预算参评编码器（`16` 次实数信道使用，每槽位严格能量 `16.0`）**：
  - `D0_Analog16_JointWZ`（`0+16` 纯模拟基线，`T_post = 1.0`）；
  - `D1_Hard4Bit_CalibratedJoint_8p8`（`10` 态硬标签先验校正联合校准基线）；
  - **`D3b_PartnerBlind16_8p8`（阶段三反方最致命同码本基线——`16` 态伙伴盲置信自适应分裂码）**：同样使用扩展汉明码 `[8,4,4]` 的全部 `16` 个码字，编码函数代码级仅接收 $(K, p_{(1)}-p_{(2)})$（**物理屏蔽一切非 Top-1 类别身份 $J$**！），源端温度统一固定为不相交 `dev_cal` 拟合的 $T_{\mathrm{src,cal}}$（全程对 `dev_train` 真标签 `y_tr` 零直接或间接依赖），由 `dev_train` 无标签源后验歧义质量选出最易混淆的 `6` 个 Top-1 类别赋予独立的“低 margin 可靠性分裂态”（源端折内无标签候选集诊断、`margin` 三分位切点、验证折分层及折内层随机化伙伴身份均对 `dev_train` 真标签 `y_tr` 零直接或间接依赖；接收端序列语法与扩散先验严格执行五折按牌交叉拟合——每折 `HousePlateSequenceGrammar` 仅在训练折 `y_tr[s_tr]` 上拟合序列语法并对持出验证折真标签 `y_tr[s_val]` 零依赖，验证折邻字仅输入无标签 `Reader_R001` 后验，随后 `y_tr` 仅用于统计 OOF 条件转移频次 $P(M\mid Y)$ 与扩散得分场训练）；
  - `P2u_UnorderedPair16_8p8`（`10` 个高置信单类 + `dev_train` 零标签样本外后验混淆质量选出的 Top-6 无序混淆对，共 `16` 态 `[8,4,4]`）；
  - `P2o_OrderedPartner16_8p8`（`10` 个高置信单类 + `dev_train` 零标签样本外后验混淆质量选出的 Top-6 **有向有序对 $(K \to J)$**，保留首二排序方向以消除 `Proposition-1b` 揭示的无序对抹序损耗，共 `16` 态 `[8,4,4]`；`dev_cal` 在 `{P2u, P2o}` 中唯一预锁定 1 个主伙伴编码代表 $P^*$）；
  - `D2c_SoftHammingSuperpos_8p8`（连续球面软汉明叠加对照，单列连续调制自由度）；
  - `D1_NR16_FullDigital_16p0`、`Q2o_NR16_Ordered100_16p0`（探索性无截断 `100` 码字全 `90` 有序对诊断端点，专门检验 `Proposition-2` 的 `6/90` 码本截断效应）与 `Q8_NR16_OrdPairConf190_16p0`（`16+0` 全数字端点对照）。

### 5.2 因子 B：固定像素三读出器解耦的风险-覆盖前沿（`AURC_[0.4, 1.0]` & `eAURC_[0.4, 1.0]`）
- **三路读出器严格职责物理分离（彻底堵死 OCR 自评耦合）**：
  1. `Reader_R001`（通信链路源端退化观测、校准与接收端潜变量视觉特征融合）；
  2. **`Reader_OCR_Scorer`（仅在 `dev_train` 独立训练的异构深度可分离宽卷积单字读出器 + `dev_cal` 温度校准）**：负责 Phase A `dev_cal` 上的生成策略/融合权重代理校准（`G3`, `S_joint`）以及 Phase B 对生成像素图 $\hat{x}_i$ 输出图像侧 OCR 接受置信度 $s_{\mathrm{ocr}}(\hat{x}_i) = \max_d p_{\mathrm{ocr}}(d \mid \hat{x}_i)$；
  3. **`Reader_Blind_Eval`（`IndependentBlindReader`，与 `Reader_OCR_Scorer` 架构和种子均不同）**：**代码级严格专属职责**——在 Phase A 与 Part A 中**零调用**，仅在 Phase B Part B 固定生成像素 $\hat{x}_i$ 落定后判定真实像素事实错误 $e_i = \mathbf{1}\{R_{\mathrm{eval}}(\hat{x}_i) \neq T_i\}$，严禁提供任何校准或拒答打分！
- **正交固定像素打分矩阵**：在 `REG1` 与 `REG2` 的 `WZ2_MatchedOrthoVert · C1_Fading_BurstErasure` 下，对 `D1`、`D3b_PartnerBlind16`、锁定的伙伴编码 $P^*$ 及 `D2c` 存档三套引导生成像素（`G0` $\gamma=1.0$、`G3` 后验熵门控 $\gamma(H)$、`G1` 预锁定强常值引导 $\gamma^*=1.60$；共 `24` 组固定生成像素数组统一落盘至本地 `0o400` 密封归档并在 `dev_summary.json` 记录 `SHA-256` 校验摘要），在同一组生成像素上对比四套拒答分数（全部采用 `10,000` 次整牌自助法计算 `95% CI`）：
  - `S_disc`：校准后的接收端离散语义后验最大概率 $\max_d q_{\mathrm{rx}}(d)$；
  - `S_ocr`：独立 `Reader_OCR_Scorer` 在生成像素上的最大概率 $\max_d p_{\mathrm{ocr}}(d \mid \hat{x})$；
  - `S_joint`：在 `dev_cal` 锁定的双源对数线性融合置信度 $\alpha_{\mathrm{cal}} \log S_{\mathrm{disc}} + (1-\alpha_{\mathrm{cal}})\log S_{\mathrm{ocr}}$；
  - **`S_disc_cubed_NegCtrl`（阶段三强制负控制）**：对 `S_disc` 施加严格单调递增立方变换 $S_{\mathrm{disc}}^3$，验证全部 `24` 组配置上有符号像素校准偏差 $100\cdot\mathbb{E}[s-\mathbf{1}\{R_{\mathrm{eval}}(\hat{x})=T\}]$ 发生显著单向偏移（$|\Delta\mathrm{SignedBias}| \ge 10.0\text{ pp}$；避免 `S_disc` 过度自信与 `S_disc^3` 置信不足跨 `conf = acc` 对角线对称折叠时的无符号 `|ΔECE|` / 二次 `Brier` 假阴性），同时 $\mathrm{AURC}_{[0.4, 1.0]}$ 与 $\mathrm{eAURC}_{[0.4, 1.0]}$ 在确定性槽位索引破平规则下**差值严格为 `0.0`**！

### 5.3 `H2a_R023` 与 `H2b_R023` 确认通过门
- **`H2a_R023`（实例伙伴身份因果决策价值门）**：在 `REG2_HeterogLocalStrokeOcc_Intact`（在 `dev_cal` 预锁定主目标边信息档 `WZ_target` 的 `C0` 与 `C1` 双信道预固定高歧义槽位 `margin < 0.35`）上，`dev_cal` 锁定的 `16` 态伙伴编码代表 $P^*$ 必须同时满足：
  1. 击败硬判决 `D1` **以及 `16` 态伙伴盲置信分裂基线 `D3b_PartnerBlind16`** 至少 **$+2.00\text{ pp}$**（`10,000` 次整牌自助法 `95% CI` 下界 $> 0$），且全体槽位准确率不低于两者（`95% CI` 下界 $> -0.50\text{ pp}$）；
  2. **双重因果交互均显著为正**：令 $G_r := A_{P^*, r} - A_{\mathrm{PartnerBlind16}, r}$，要求异质遮挡相对同质模糊的超额增益 $G_{\mathrm{REG2, intact}} - G_{\mathrm{REG1, homog}} > 0$（`95% CI` 下界 $> 0$），**且完整伙伴相对层内条件随机化伙伴的因果增益 $A_{P^*, \mathrm{REG2, intact}} - A_{P^*, \mathrm{REG3, randomized}} > 0$（`95% CI` 下界 $> 0$）**！（若 `D3b_PartnerBlind16` 追平 $P^*$ 或随机化伙伴保留增益，立即判负并如实裁定“增益主要源于实例可靠性传输或有限码长噪声吸收了伙伴价值”）。
- **`H2b_R023`（强引导像素渲染 + 离散不确定性拒答降低固定像素选择性风险门）**：在 `REG2`（及 `REG1` 对照）的 `WZ2 C1` 信道上，对锁定方案 $P^*$：
  1. **渲染效应（固定打分规则）**：$\gamma^*=1.60$ 强常值引导 `G1` 相对 `G0`（$\gamma=1.0$）与 `G3`（熵衰减引导）显著提升全覆盖率（$c=1.0$）`Reader_Blind_Eval` 像素准确率并降低归一化 $\mathrm{AURC}_{[0.4, 1.0]}$（`95% CI` 不跨零，且 `PSNR_vs_clean` 不下降）；
  2. **排序效应（固定 $\gamma^*=1.60$ 同一批生成像素）**：离散后验置信度 `S_disc` 相对纯视觉 `S_ocr` 在全体槽位及高歧义子集上显著降低归一化部分风险面积 $\mathrm{AURC}_{[0.4, 1.0]}$ 与超额风险面积 $\mathrm{eAURC}_{[0.4, 1.0]}$ 至少 **`0.80` 个百分点风险单位（`95% CI` 上界 $< 0$）**，且 $P^* + S_{\mathrm{disc}}$ 的 $\mathrm{eAURC}_{[0.4, 1.0]}$ 显著低于硬判决 `D1 + S_disc`（`95% CI` 上界 $< 0$；若 `S_ocr` 或 `S_joint` 优于纯 `S_disc`，如实报告“由于渲染器自身存在像素实现误差，生成后独立视觉打分或双源融合比纯译码后验更能捕获最终像素错误”！）。
