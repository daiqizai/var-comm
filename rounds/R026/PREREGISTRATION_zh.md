# `R026` 预注册实验方案（实例 `B`｜生成先验与关键事实保护 · 专项第 7 轮：源端观测歧义与经济先验冲突、逐帧等能量预算分配及双轨选择性风险与簇级保形预测集）

- **任务标识与分支**：`autonomous-semcom-labnew-20261227`（实例 `B`，工作树 `var-comm-autonomous-semcom-labnew`，唯一研究与发布分支 `feat/autonomous-semcom-labnew`，父提交锚点 `R025` `03c8e08c39d434333a0a61b5638116295ee8e466`）。
- **本轮预注册锁定原则**：完整吸纳 `R026` 阶段三 `--effort xhigh` 隔离洁净室只读反方盲审确立的**逐帧严格等符号等能量硬约束（$B = \dim(\mathbf{x}) = 24.0000,\; E = \|\mathbf{x}\|_2^2 = 24.0000$）**、**`CORD-v2` 四层泄漏图与无视觉捷径探针**、**四大源端歧义竞争刺客（`A1` 源混淆收缩边缘化、`A2` `InferCom` 量化置信度旁路、`A3` 直接软综合征后验期望、`A4` `2` 符号重复保护计费模式切换）**、**双轨选择性拒绝评估（轨道一同底模零预测差异排序 + 轨道二计费端到端绝对风险 $\mathrm{AURC}_{[0.4,1.0]}^{\mathrm{abs}}$）**、**零比特视觉—综合征内部对数贝叶斯因子不一致度刺客 `D_VS`** 及 **按独立连通簇交换的 `90%` 全词表分裂保形预测集**。所有参数拟合（`dev_fit`）、超参与最强刺客锁定（`dev_cal` 落盘 `dev_cal_selection_lock.json`）以及保形分位数标定（`dev_conformal`）严格在首次加载 `dev_eval` 之前完成。四套 `0o400` 物理密封留出集（`DS-057`、`DS-058`、`DS-059`、`DS-060` `holdout_locked.npz`）全程零样本读取；除非全轮六项主假设在 `Holm` 逐步递减族错误率 $\alpha_{\mathrm{FWER}} = 0.05$ 下全部通过，否则严禁启封（`UNLOCK_HOLDOUT = NO`）。

---

## 一、会改变去留的核心科学问题与阶段三反方竞争解释

### 1.1 问题一（`R026-EXP1`：源端固有/受控识别歧义与字段经济先验冲突——实例级候选商集+局部笔画路由对决接收端源混淆边缘化与廉价软发送）

- **待检验的核心现象**：`R020–R025` 证明在源端读出可靠时，整串 `GF(16)` `RS` 综合征能高效抵抗无线突发擦除；然而在真实票据或街景实拍中，源端图像 $X_{\mathrm{deg}}$ 本身面临热敏褪色、折痕、散焦或局部遮挡，发送端识别器无法确知唯一真值 $T$（$P_{\mathrm{correct}}^*(Y, C) \le \mathbb{E}[\max_t P(T=t\mid X_{\mathrm{deg}}, C)]$）。若接收端仍沿用传统失配硬核 $K_0(z\mid t)=\mathbf{1}\{z=M_r(t)\}$，任何源端错猜 $\hat{T}_{\mathrm{tx}}\neq T$ 在权重 $\le r$ 时 `100%` 落入异桶，并在税费/服务费等非圆整冲突层诱发高置信度错串锁死（$\mathrm{Lock}_{0.99}$）与新增先验顺从圆整改写（$\mathrm{CRR}_{\mathrm{new}}$）。
- **四种阶段三竞争刺客解释 vs 本轮实例级软商集方案**：
  1. **接收端统计失配与源混淆收缩边缘化充分说（刺客 `A1a / A1b`，零额外前向比特）**：高置信锁死只是接收端把 $M_r(\hat{T}_{\mathrm{tx}})$ 误当成 $M_r(T)$ 所致；无需改动发送端 `16+8` 或 `24+0` 帧，仅在接收端用拟合集样本外残差收缩核 $\widehat{K}_r(z\mid t, C)$ 对源混淆边缘化并校准分支权重 $(\lambda^*,\beta^*,\gamma^*)$（或依法使用字段条件先验 $P_3$），即可消除锁死并吸收 `>= 80%` 事实恢复收益。
  2. **廉价 `2/4` 比特实例置信度旁路说（刺客 `A2`，对位 `InferCom` `arXiv:2612.45920`）**：发送端只需挤出 `2` 或 `4` 个符号传输实例顶层概率或对数间隔 $Q_b(u)$ 供接收端动态退火综合征权重（测试 `16+6+2`、`16+4+4`、`14+8+2`、`12+8+4`），无需传输候选对或局部切片。
  3. **直接软综合征后验期望说（刺客 `A3`，零头部税 `16+8`）**：直接发送前 $K$ 候选 `Hadamard` 综合征码字的后验均值 $\mathbf{x}_D = \mathcal{N}_{16}(\sum_{k=1}^K w_k c_2(M_2(t_k)))$ 配 $\mathbf{x}_V = \mathcal{N}_8(V)$，无需模式位或槽位索引即可传递实例多候选软信息。
  4. **合法计费 `2` 符号重复保护模式切换说（刺客 `A4`）**：以距离 `12` 的双符号重复头 $x_0 = x_{12} = (-1)^m$（抗任意连续 `6` 符号擦除）按源端无真值置信门限在 `2H+16D+6V` 与 `2H+22V` 间切换。
  5. **实例级双候选软商集与歧义槽位局部高频视觉路由说（主测方案 `P1`）**：在逐帧严格 $B=E=24.0000$ 内，以 `12` 维均衡删余双综合征传输前二候选加权叠加 $\mathcal{N}_{12}(\Pi_{12}[w_1 c_2(M_2(t_1)) + w_2 c_2(M_2(t_2))])$、`6` 维传全局视觉潜特征、剩余 `6` 维传源端最大熵槽位局部笔画高频切片（槽位位置由正交子空间签名隐式承载并在接收端五假设盲译码完整计费）。

### 1.2 问题二（`R026-EXP2`：事实错误选择性拒绝与 `90%` 簇级分裂保形预测集——付费前向不确定性摘要对决零比特视觉—综合征内部不一致度 `D_VS`）

- **待检验的核心现象**：无线译码器原生后验估计的是 $P(M(\hat{T}_{\mathrm{tx}})=z\mid Y)$ 而非真实事实正确概率 $P(\hat{T}_{\mathrm{rx}}(Y)=T\mid Y, C)$；更严重的是，挤占主载荷传输前向置信度摘要虽可能让超额风险 $\mathrm{eAURC}$ 下降，却可能因底模准确率受损使真实绝对风险 $\mathrm{AURC}_{[0.4,1.0]}^{\mathrm{abs}}$ 反而恶化（命题 3 十样本精确反例：`eAURC -100%` vs `AURC^abs +47.37%`）。
- **三种阶段三刺客基线与双轨 + 保形联合检验**：
  1. **零比特源混淆边缘化后验 `S_marg`（刺客 `B1`，$\Delta B = 0$）**：直接在 `16+8` 满载荷帧上取双层边缘化后验 $q_{A1b}(\hat{t}_0(Y)\mid Y, C)$。
  2. **零比特视觉—综合征对数预测贝叶斯因子内部不一致度融合 `S_VS_0bit`（头号刺客 `B2`，$\Delta B = 0$）**：不花任何前向置信度符号，在接收端计算视觉支路对数字综合征的预测检验量 $D_{\mathrm{VS}} = \log[p(y_D\mid C)/p(y_D\mid y_V, C)]$ 及詹森—香农散度 $D_{\mathrm{JS}}$，与 $\operatorname{logit}(1-S_{\mathrm{marg}}), H(q_V), H(q_D), \hat{\rho}, n_{\mathrm{erased},V}$ 共 `7` 项可见特征在 `dev_fit` 上按簇交叉拟合正则化逻辑回归。
  3. **等成本无实例信息摘要控制 `P_const` 与 `P_perm`（刺客 `B3`）**：保持与付费摘要 `P_paid`（`m in {2, 4}`）完全相同的载荷切分 `(D_16, V_{8-m}, Q_m)`，分别发送固定等能量导频常量符号与分层内置换摘要，剥离导频信道估计与能量重分配效应。

---

## 二、近期（`2025–2026`）与经典文献核查对位表（通过 `literature-search-arxiv` 检索与全文核查）

| 文献与原始链接 | 发表状态与核查深度 | 核心机制与公式要点 | 与本轮两组实验的重合点及实质判别差异 |
| :--- | :--- | :--- | :--- |
| *Inference-Centric Semantic Communication for Foundation-Model-Assisted Wireless Inference*（简称 `InferCom`）, `IEEE INFOCOM 2027` / `arXiv:2612.45920`（2026-12-29，https://arxiv.org/abs/2612.45920 ） | 已录用会议论文（`Accepted at IEEE INFOCOM 2027`，**全文 `HTML` 核查**） | 面向无线推断的预测不确定性感知编码与带宽/置信度协同分配 | 直接启发并实例化为阶段三刺客 `A2` 与 `EXP2` 付费前向摘要方案，正面接受零比特 `A1b` 与 `D_VS` 的绝对风险与吸收检验 |
| Seo, Lee, Kim & Bennis, *Semantic Communication over Noisy Channels: Semantics-Native Speaker–Listener Design*, `arXiv:2612.20472`（2026-12-13，https://arxiv.org/abs/2612.20472 ） | 2026 预印本（**全文 `HTML` 核查**） | 在说话者观测含不确定性与带噪物理信道级联下推导最优贝叶斯听者边缘化结构与交替优化 | 直接支撑 `R026-EXP1` 接收端源混淆收缩核双层边缘化刺客 `A1a / A1b` 与软综合征期望 `A3` 的理论对位 |
| *SealSense: Spatially Supervised Seal Text Recognition with Constrained Entity Correction*, `arXiv:2612.44173`（2026-12-28，https://arxiv.org/abs/2612.44173 ） | 2026 预印本（提交 `IEEE` 审稿中，**全文 `HTML` 核查**） | 退化弯曲印章文本的空间监督识别与受限实体词表纠错，指出视觉退化下强词表纠错易引发近似实体误替 | 印证受限词表先验在源端退化下的近似实体误改写风险；本轮在 `24` 维无线短帧下量化接收端新增圆整改写 $\mathrm{CRR}_{\mathrm{new}}$ |
| *When VLMs Trust Context: Evaluating Scene Text Recognition under Misleading Context*（简称 `SceneFaith`）, `arXiv:2609.34781`（2026-09-28，https://arxiv.org/abs/2609.34781 ） | 2026 预印本（**全文 `HTML` 核查**） | 构建 `781` 个生成渲染的常规与误导上下文场景文本基准（原文注明真实相机自然图像泛化仍待验证），量化视觉退化越重模型越盲信上下文先验的冲突机制 | 直接启发在真实相机票据 `DS-060` 菜单整千价格 vs 税费/服务费非圆整先验冲突分层上开展实证及退化 $\times$ 先验双因素交互检验 $I_{\mathrm{int}}$ |
| *HarmonyText: Harmonious Scene Text Editing via Reverse-to-Refined Pair Synthesis and Region-Decoupled Frequency Learning*, `SIGGRAPH Asia 2026` / `arXiv:2611.17733`（2026-11-13，https://arxiv.org/abs/2611.17733 ） | 已录用会议论文（`Accepted to SIGGRAPH Asia 2026 Conference Papers`，**全文 `HTML` 核查**） | 区域解耦高低频学习保留场景文本局部高频笔画结构与背景协调性 | 启发 `P1` 仅对源端最大歧义槽位抽取局部高频笔画残差切片，并在 `24` 维预算内与全局低维视觉特征分工 |
| Franc, Prusa & Voracek, *Optimal Strategies for Reject Option Classifiers*, `JMLR 2023`（`v24/21-0048`，https://jmlr.org/papers/v24/21-0048.html ）；Traub et al., *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*, `NeurIPS 2024`（https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract-Conference.html ）；Dunn, Wasserman & Ramdas, *Distribution-Free Prediction Sets for Two-Layer Hierarchical Models*, `JASA 2023`（`arXiv:1809.07441`，https://arxiv.org/abs/1809.07441 ）；Lee, Barber & Willett, *Distribution-free inference with hierarchical data*, `ACM/IMS J. Data Sci. 2026`（`DOI: 10.1145/3786352`，`arXiv:2306.06342`，https://arxiv.org/abs/2306.06342 ） | 已发表期刊/会议论文（理论公式核查） | 选择性拒绝最优排序由真实条件错误概率决定；`eAURC` 掩盖底模精度损失缺陷；两层聚类层级数据交换性与分裂保形分位数有效覆盖条件 | 直接固化为 `EXP2` 轨道一/轨道二双轨评测、十样本反例证书（命题 3）及按独立商户簇标定的 `90%` 全词表分裂保形协议（命题 4） |

---

## 三、物理信道不变量与全轮六项预注册主假设（`Holm` `FWER = 0.05`，`20,000` 次整群自助法）

- **逐帧物理预算硬约束与标准无线信道**：全部正式竞争方案逐帧严格满足 $B = \dim(\mathbf{x}) = 24.0000,\; E = \|\mathbf{x}\|_2^2 = 24.0000$（任意非零子向量按 $\mathcal{N}_m(u) = \sqrt{m}\,u/\|u\|_2$ 归一化，零向量映射至固定等能量正交基，所有模式头、槽位签名与置信度位全额占用该 `24` 符号预算）。主工作点固定为单帧瑞利块衰落 $H^2 \sim \mathrm{Exp}(1)$ + 连续循环 `6` 符号突发擦除 $J \sim \mathrm{Unif}\{0..23\}$ + 加性高斯白噪声 $10\log_{10}(1/\sigma^2) = 5\text{ dB}$（擦除位置可见、衰落幅度 $H$ 未知并在接收端数值积分边缘化；另附 `{-5, 0, 5, 10, 15} dB` 扫描及已知 $H$ 理想对照）。

| 假设编号 | 预注册核心可测预测 | 对比刺客基线（`dev_cal` 预锁定） | 最小有意义差异、非劣约束与 `80%` 吸收否决门 |
| :--- | :--- | :--- | :--- |
| `H1a_R026` | **自然实拍原图（零人工退化 $d=0$）跨源恢复优势**：在 `DS-060` 与 `DS-057` 自然原图上，`P1` 在冲突层（`DS-060` 税费/非圆整层，`DS-057` 低频先验冲突层）及天然源端可恢复错题集 $\mathcal{S}_{\mathrm{nat,rec}}$ 上提升整串 `EM` 且总体不退化 | `A1a / A1b`（源混淆边缘化）、`A2`（`2/4-bit` 旁路）、`A3`（软综合征期望）、`A4`（`2` 符号模式切换）中 `dev_cal` 最强者 | 两集自然总体 `lower95(EM_P - EM_A) > -0.50 pp`，冲突层 `EM_P - EM_A >= +2.00 pp`（`lower95 > 0`），`DS-060` $\mathcal{S}_{\mathrm{nat,rec}}$ 恢复率 `>= +5.00 pp`，且两集均拒绝 `80%` 吸收（`upper95(C_80) < 0`） |
| `H1b_R026` | **抑制接收端新增先验顺从改写 $\mathrm{CRR}_{\mathrm{new}}$ 与高置信错串锁定 $\mathrm{Lock}_{0.99}$**：在 `DS-060` 自然及中度退化层上，`P1` 实质减少源端未圆整而接收端新改写为圆整的比例并压低错串锁定 | 同上 `dev_cal` 预锁定最强刺客（含合法字段条件先验对照） | $\mathrm{CRR}_{\mathrm{new}}$ 绝对下降 `>= 1.00 pp` 且相对下降 `>= 20%`（`lower95 > 0`），$\mathrm{Lock}_{0.99}$ 低于锁定刺客，且拒绝 `80%` 吸收（`upper95(C_80) < 0`） |
| `H1c_R026` | **源端退化 $\times$ 误导先验正向耦合交互与无几何捷径稳健性**：固定图像与信道噪声执行退化强度 $d$ 与先验强度 $\lambda$ 双因素干预，`P1` 相对锁定刺客呈现正向耦合交互且在等宽去宽高比裁剪下保持正收益 | 同一预锁定刺客 + 无视觉捷径探针 `P_0..P_3` / 等宽裁剪对照 | 耦合交互量 $I_{\mathrm{int}} = [\Delta(d^*,\lambda^*) - \Delta(0,\lambda^*)] - [\Delta(d^*,0) - \Delta(0,0)]$ 满足 `lower95(I_int) > 0`，且等宽去宽高比裁剪下冲突层 `lower95(EM_P - EM_A) > 0` |
| `H2a_R026` | **轨道一同底模零预测差异排序增益**：在完全相同缩减主载荷 `(D_16, V_{8-m})` 与零点预测差异（$\sum_i \mathbf{1}\{\hat{t}_{i,A}\neq\hat{t}_{i,P}\} \equiv 0$）下，付费摘要融合分数降低固定排序绝对风险面积并击败无实例信息控制 | 缩减主载荷零比特融合 `S_VS_red`、等成本常量导频 `P_const` 及分层置换 `P_perm` | 两集 $\mathrm{AURC}_{[0.4,1.0]}^{\mathrm{fixed}}$ 较 `S_VS_red` 下降 `>= 0.0030`（即区间平均风险降 `>= 0.50 pp`，`lower95 > 0`），显著优于 `P_const` 与 `P_perm`，且拒绝 `80%` 吸收（`upper95(C_80) < 0`） |
| `H2b_R026` | **轨道二计费端到端系统绝对风险 $\mathrm{AURC}_{[0.4,1.0]}^{\mathrm{abs}}$ 净胜出**：计入挤占视觉或数字载荷代价后，`dev_cal` 选定最佳付费摘要系统击败满预算 `16+8` 零比特内部不一致度融合系统且不牺牲全覆盖准确率 | 满预算 `16+8` 零比特 `A1b + S_VS_0bit`（含对数贝叶斯因子 `D_VS` 与 `D_JS` 的 `7` 特征逻辑回归） | 两集端到端绝对 $\mathrm{AURC}_{[0.4,1.0]}^{\mathrm{abs}}$ 下降 `>= 0.0030`（`lower95 > 0`），全覆盖 `R(1.0)=1-EM` 满足 `lower95(EM_paid - EM_full) > -0.50 pp`，且拒绝 `80%` 吸收（`upper95(C_80) < 0`） |
| `H2c_R026` | **按簇交换 `90%` 全词表分裂保形预测集有效覆盖下的集合收缩**：使用 `dev_conformal` 冻结分位数在全词表（无 `Top-K` 截断）上构造预测集 $\Gamma(Y)$，在满足目标覆盖率前提下显著缩小平均集合大小 | 满预算 `16+8` 零比特 `A1b + S_VS_0bit` 同协议全词表分裂保形预测集 | `dev_eval` 按簇目标覆盖率 `>= 90.0%`（或单侧 `95%` 下界 `>= 88.0%`）且双方覆盖率差 `<= 1.00 pp`，平均预测集大小 $\mathbb{E}|\Gamma(Y)|$ 相对下降 `>= 10.0%`（`lower95 > 0`）并拒绝 `80%` 吸收（`upper95(C_80) < 0`） |
