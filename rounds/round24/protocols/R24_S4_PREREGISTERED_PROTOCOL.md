# 第 24 轮（`round24` · 第六周期 `R21–R24` 收官轮：开放盲选新发现 + `Track FU-2` 渐进传输真实 AI 验证）阶段 4 事前锁定实验协议（`R24_S4_PREREGISTERED_PROTOCOL.md`）

- **协议锁定性质与多轨独立边界**：
  1. 本轮为第六周期（`R21–R24`）收官轮及新分工切换第 2 轮，严格按总指令将**零背景开放盲选新发现（`Track N`：`EXP-R24-01`，对应盲选初排第 1 名 `R24_BLIND_P1` 第一题，`87/100`）**与**历史线索跟进任务二（`Track FU-2`：`EXP-R24-02`，承接 `EXP-R20-02` 并逐条落实第 23 轮阶段 5 法医审计 `R23-F01` 及第 `6.6` 节全部 `10` 项强制修复）**分列推进、独立分配实验资源、分开汇报。盲选 `P-1` 第二题（`81/100`）经查重确认为第 19 轮 `EXP-R19-01` 同构机制复现，按规归入历史复现不再重复立项。
  2. 本协议在运行任何第 24 轮正式开发集（`--mode dev`）实验前，与统计核、数据划分证书及两项实验源码一次性提交 Git 锁仓；整个阶段 4 执行、阶段 5 独立只读 `xhigh` 法医审计与阶段 6 发布期间，`6` 份受控锁仓文件保持 **`0` 字节改动**，所有新建确认留出集（`*_confirm_holdout.json`）及 `R1–R23` 全部历史留出集在 `HoldoutZeroAccessMonitorR24` 下严格保持 **`100% SEALED_NOT_RUN`（`0` 次打开、`0` 个留出样本特征/文本/序列解析）**。
  3. **第 23 轮阶段 5 法医缺陷（`R23-F01 .. R23-F37`）源码级永久闭合**：
     - 闭合 `R23-F01 [S0]` 与 `R23-F20 [S1]`：`EXP-R24-02` 主评测全面转向两套 **`100%` 零历史暴露外部公开层次分类基准**（`DS-EXT-20NEWSGROUPS-BYDATE` 与 `DS-EXT-TREC50-HIER`），并将 `DS-EXT-IMAGENET16H-OSF` 严格降格为 `SourceRecordWhitelistFilterR24` **解析前白名单拦截**的历史暴露开发诊断集（仅允许已暴露的 `844` 张开发底图进入解析，`120` 张 `R20` 原封存补集底图［含 R23 误触的 `77` 张］与 `236` 张未触碰 `other8` 底图在解析选票或概率前 **`100%` 跳过且实测导出跳过计数**）；
     - 闭合 `R23-F02 [S0]` 与 `R23-F12 [S1]`：全部预注册验证门禁统一调用 `evaluate_conjunctive_contrast_clause_r24` 原子化核验 `均值 >= SESOI`、`主聚类 97.5% LCB > 0`、`次级聚类 97.5% LCB > 0`（凡存在二级聚类结构时）与 `单侧符号翻转 p <= 0.025`，杜绝部分条件漏判；
     - 闭合 `R23-F05 [S1]`、`R23-F13 [S1]`、`R23-F18 [S1]`、`R23-F21 [S1]`、`R23-F22 [S1]`、`R23-F23 [S2]`、`R23-F26 [S2]`、`R23-F27 [S2]` 与 `R23-F31 [S2]`：`cal_a / cal_b` 子池严格零交集、全部主表指标由落盘无损 CSV 现场回读 `0 ULP` 核验、`ImageNet-16H` DNN 修正 `category` 列并加非空断言、人类投票严格执行 `Ballot A` 选码/发送 $\to$ 独立 `Ballot B` 评分、`TREC-50` 细类与多子集敏感性严格仅凭 `fit` 计数前置锁定、`6/6` 锁仓文件统一哈希监看、全数据集多方法双遍重复性校验、正温度约束 `T >= 0.05` 及非零差异分辨率筛查准确命名。

---

## 一、`EXP-R24-01`（`Track N` 盲选头号新题 `R24_BLIND_P1` 第一题，独立得分 `87/100`）：压缩历史下接收端边信息升级的反事实换码可识别性、零遗憾奇偶探测与自然特征相关泄漏边界

### 1.1 会改变去留的科学问题、竞争解释与移除通信约束后的变化
- **一句话科学问题（不含模型名称）**：当发送端受限于极低码率只能发送部分特征的压缩摘要，而接收端单侧新增了一条本地边信息线索并持续获得真实任务标签反馈时，旧编码下的被动历史记录（消息、任务、新线索、真值标签）何时完全无法区分“换码显著获益”与“换码严重受损”两种升级环境，结构化奇偶探测编码能否在不牺牲单侧世界即时性能的前提下打破标准最优臂识别的遗憾代价，而在真实多视图数据中自然跨视图相关性在什么边界上让被动日志无需主动探索即可识别升级？
- **拿掉通信约束后的变化**：一旦解除 `1 bit/样本` 的上行瓶颈（`UB_Full2Bit_NoCommLimit`，每样本传输 `(q_1(X_1), q_2(X_2))` 共 `2 bits`），接收端在两种升级环境下均无需换码即可同时达到全局最优风险，被动不可识别性与主动探测遗憾恒等归零。
- **两种竞争解释与相反预测**：
  - **解释甲（量化截断诱导的反事实联合分布不可观测性与结构化奇偶探测优势）**：当发送端两路视图近似正交（如基因剪接位点上下游独立侧翼序列）时，`1-bit` 旧编码彻底抹去了被丢弃视图与接收端新线索的条件耦合，使被动似然比检验 `B0_PassiveLogLLR` 在有限样本窗口内近乎盲猜；同时，利用接收端线索代数互补性的奇偶探测 `P1_ZeroRegret_XORProbe`（及盲评推演的最优最小最大遗憾混合探测 `KB1_MinimaxRegret_InfoProbe`）在不发生换码的世界 $\theta=0$ 中显著降低原提案朴素替换探测 `C1_NaiveAltProbe` 的探索损失，并在双世界总准确率上显著击败被动日志 `B0_PassiveLogLLR`。
  - **解释乙（真实连续特征残余相关性使被动日志无损可识别——盲评核心证伪边界）**：真实物理/生理系统的不同视图之间天然存在非零相关性 $\rho_{\mathrm{phys}} \neq 0$（如帕金森患者同一发声器官的基频抖动 `Jitter` 与振幅微颤 `Shimmer`），使旧消息与新线索之间泄漏足够强的统计散度 $I^{\mathrm{passive}}(\rho_{\mathrm{phys}}) \propto \rho_{\mathrm{phys}}^2$，令零探索开销的 `B0_PassiveLogLLR` 直接识别升级方向并追平甚至反超承担探索税的主动探测方案。

### 1.2 双轨实验与参比方案设计（对齐 `1 bit/样本` 预算、同族五态安全贝叶斯接收机与配对噪声流）
1. **轨道 A（三项精确解析定理与序贯 SPRT 边界核验）**：
   - `A1`：穷举二元双任务系统全部 `16` 个确定性 `1-bit` 编码，精确有理数验证旧最优码 $f_{\mathrm{old}}(A,B)=A$ 下 $P_0(M,T,W,Y)\equiv P_1(M,T,W,Y)$（`TV == 0`），验证盲评发现的奇偶探测码 $f_{\oplus}(A,B)=A\oplus B$ 在 $\theta=0$ 下实现 **`0` 即时遗憾**（`25%` 最优错误率）且单步揭示概率为 `1/4`，并核实全部 `8` 个有信息编码（去除取反对称后 `4` 类）满足精确加权单步遗憾守恒下界 $3r_0(f)+r_1(f)\ge \frac{3}{8}$，证明零错误最小最大累计额外错误下界 $\inf_\pi \max_\theta C_\theta = \frac{3}{8} = 0.375$（由 $\frac{3}{4}B + \frac{1}{4}(A\oplus B)$ 精确达到）；
   - `A2`：推导并核验含噪本地线索 $\varepsilon \in \{0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30\}$ 下的信息—遗憾前沿（证明对一切 $\varepsilon \in [0, 1/2)$ 旧编码被动 `KL == 0`，而 $0<\varepsilon<1/4$ 时 $f_{\oplus}$ 在保持最大单步散度 $\frac{1}{4}d_{\mathrm{KL}}(1-\varepsilon\Vert\varepsilon)$ 的同时令 $r_0(f_\oplus,\varepsilon)=\frac{\varepsilon}{2} < \frac{1}{8}=r_0(B,\varepsilon)$，明确区分于 Yang–Tan–Jin *JMLR 2026* `arXiv:2409.18909` 标准独立臂定理 5），并在序贯 Wald SPRT（$\delta=0.05$）下对比 `B0`、`C1`、`P1`、`KB1` 与 `UB_2Bit`；
   - `A3`：定量刻画跨视图相关性 $\rho \in \{0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70\}$（$\varepsilon=0.05$）下被动旧日志散度 $I^{\mathrm{passive}}(\rho)$ 从 `0` 到超越主动探索门槛的精确交点规律。
2. **轨道 B（双零历史暴露真实多视图流实测：低跨视图相关 `DS-EXT-UCI-SPLICE-69` `val=32` 基因座隔离段 vs 高生理相关 `DS-EXT-UCI-PARKINSONS-189` `val=14` 未见患者/`28` 保护带段）**：
   - 严格仅在 `fit` 上训练 L2 正则凸 `L-BFGS-B` 双视图 `1-bit` 编码器 $(q_1(X_1), q_2(X_2))$（`Splice #69`：上游 `5'` 30-bp 侧翼预测受体 `IE` vs 下游 `3'` 30-bp 侧翼预测供体 `EI`；`Parkinsons #189`：基频 `Jitter` 5 维视图预测 `motor_UPDRS` 升高 vs 振幅 `Shimmer` 6 维视图预测 `NHR` 声学失调升高；确定性任务权重 $P(T=1)=0.60, P(T=2)=0.40$），核验 `fit` 与 `cal` 逐码字熵 $\ge 0.30$ bits；
   - 严格在 `fit + cal_a` 上拟合五态安全条件似然与解码表，在完全不相交的 `cal_b` 上锁定探测窗口长度 $K_{\mathrm{probe}}^\star \in \{4, 6, 8\}$ 与 `KB1` 最优混合比例 $\gamma^\star \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$；
   - 在未见 `val` 段上对决：`Static_KeepOld`、`B0_PassiveLogLLR`（零主动探测被动似然比换码）、`C1_NaiveAltProbe`（原提案试发 $q_2$）、`P1_ZeroRegret_XORProbe`（奇偶探测 $q_1\oplus q_2$）、`KB1_MinimaxRegret_InfoProbe`（盲评最优遗憾信息比混合探测）及无通信约束上界 `UB_Full2Bit_NoCommLimit`（线索噪声 $\varepsilon = 0.05$）。

### 1.3 预注册门禁（`G1–G6`）
- **`G1`（基因座/患者严格零交集、子池零重叠与留出集零触碰）**：`fit / cal_a / cal_b / val / confirm_holdout` 跨池单位交集严格为 `0`，`HoldoutZeroAccessMonitorR24` 全程 `0` 违规；
- **`G2`（`fit-only` 非退化、编码熵非坍缩、同族接收机、CSV 零 ULP 可重构与全库双遍重复性）**：两库 `q_1, q_2, q_1 XOR q_2` 在 `fit` 与 `cal` 经验熵均 $\ge 0.30$ bits，同族接收机校验通过，两库全部主方案双遍重放 `max_abs_diff == 0`，落盘 CSV 零 ULP 回读一致；
- **`G3`（主对比最低非零差异单位筛查）**：`Splice #69`（`32` 段）与 `Parkinsons #189`（`28` 段）主对比非零差异段数均 $\ge 10$；
- **`G4`（低跨视图相关基因流 `Splice #69` 上主动探测显著击败被动旧日志 `B0_PassiveLogLLR`）**：在 `Splice #69` `val`（`32` 个基因座隔离段）上，`P1_ZeroRegret_XORProbe` 与 `KB1_MinimaxRegret_InfoProbe` 的双世界平均准确率均相对被动日志 `B0_PassiveLogLLR` 提升 $\ge 1.50\text{ pp}$（单侧 97.5% LCB $> 0$，精确 $2^{32}$ 符号翻转 $p \le 0.025$）；
- **`G5`（奇偶探测 `P1` 相对原提案朴素探测 `C1` 的 $\theta=0$ 世界保真优势，及对盲评最强混合基线 `KB1` 的双世界净胜检验）**：在 `Splice #69` `val` 上，① `P1_ZeroRegret_XORProbe` 在无需换码的 $\theta=0$ 世界准确率相对 `C1_NaiveAltProbe` 提升 $\ge 1.00\text{ pp}$（LCB $> 0$，$p \le 0.025$）；② 严格检验单一奇偶探测 `P1` 能否在双世界平均准确率上反超盲评混合基线 `KB1_MinimaxRegret_InfoProbe` 至少 `0.50 pp`（LCB $> 0$，$p \le 0.025$；若 `KB1` 追平或反超 `P1`，`G5` 如实判负以确认盲评最小最大混合理论！）；
- **`G6`（跨领域高生理相关患者流 `Parkinsons #189` 被动泄漏边界检验）**：在 `Parkinsons #189` `val`（`28` 段 / `14` 名未见患者，同时要求段级与患者聚类 `97.5%` LCB $> 0$ 及 $p \le 0.025$）上，检验主动探测相对被动日志 `B0_PassiveLogLLR` 是否仍能维持 $\ge 1.50\text{ pp}$ 双世界准确率净增益（若自然生理相关性使 `B0_PassiveLogLLR` 被动识别成功导致差值缩窄，`G6` 如实判负并定量确立相关性泄漏边界）。

---

## 二、`EXP-R24-02`（`Track FU-2` 历史跟进任务二，承接 `EXP-R20-02` 并闭合 `R23-F01, F18..F22`）：等前缀与总码率下渐进传输结构代价、精确 MILP 顶类排列对决、GO-OAE 神经嵌套量化与四路误差分解

### 2.1 会改变去留的科学问题、竞争解释与移除通信约束后的变化
- **一句话科学问题（不含模型名称）**：在相同前缀长度（`2 bits`）和总码率（`4 bits`）以及相同训练与搜索预算下，自然存在跨粗语义组次优歧义的真实层次分类任务，是否会产生可在校准集提前预测的前缀结构损失，并且利用次优候选分布的渐进编码或可训练加权条件信息瓶颈嵌套量化器，能否在独立任务真值上显著击败仅编码最高概率类别的全局精确最优排列基线？
- **拿掉通信约束后的变化**：若允许分阶段独立重传而不强制低码率消息充当高码率消息的前缀（`UB_Sep`），或总预算直接放宽至高码率全传，前缀兼容性引起的结构约束代价 $G_{\mathrm{struct}}$ 恒等归零。
- **两种竞争解释与相反预测**：
  - **解释甲（真实跨粗组次优概率携带可迁移前缀路由价值）**：当校准集跨粗组次优概率质量 $\mathcal{A}_{\mathrm{cross}}(\mathrm{cal})$ 显著升高时，不仅前缀结构代价 $G_{\mathrm{struct}} = U(\mathrm{UB\_Sep}) - U(\mathrm{P2})$ 增大，而且完整利用次优分布的渐进树 `P2_RunnerUpTree`（及 `GO-OAE` `arXiv:2610.13426` 加权条件信息瓶颈嵌套神经编码器 `C2_GO_OAE_WCIB`）能在独立任务真值 $y_{\mathrm{gold}}$ 上稳定击败仅看顶类的全局精确最优排列 `KB2_Top1Perm_ExactMILP`（$\ge 0.50\text{ pp}$）。
  - **解释乙（顶类排列充分性与自后验评估偏差假象）**：在真实预训练神经表征（`CLIP ViT-L/14` / `SigLIP2-B/16`）下，即便校准集次优熵升高并推高前缀结构损失 $G_{\mathrm{struct}}$，经过 `HiGHS` 精确 `0` 间隙求解的最强顶类排列 `KB2_Top1Perm_ExactMILP` 已吸收绝大多数可泛化的粗细层级结构；次优候选的额外优势主要存在于发送端**自后验期望效用**（评估偏差 $G_{\mathrm{eval\_bias}} > 0$）中，而在独立人工真值 $y_{\mathrm{gold}}$（及独立半选票 `Ballot B`）上缩小至 `< 0.50 pp` 或统计不显著，同时神经嵌套优化赤字 $G_{\mathrm{learn}}$ 主导剩余差距。

### 2.2 数据隔离、参比方法与四路误差分解（全面落实 `R23_S5` 第 `6.6` 节 `1–10` 条）
1. **三套严格分级数据源**：
   - **主零暴露套件 1（`DS-EXT-20NEWSGROUPS-BYDATE`）**：`4` 官方粗层级（`comp, rec, sci, talk`）$\times 4$ 细类 $= 16$ 类，按讨论主题词干（`thread_stem_id`）严格零交集切分 `fit=4,633 / cal=2,016 / val=2,106`（官方 `20news-bydate-test` `0` 文本解码封存）；由 `A800 GPU` 冻结 `CLIP ViT-L/14` 与 `SigLIP2-B/16` 文本 Transformer 提取表征，在同一批文档上配对评测**高跨粗组歧义去头正文摘要（`20NG_HighAmbig16`）**与**同源低歧义完整标题+正文对照（`20NG_LowAmbig16`）**（明确声明双骨干共享相同验证文档，仅作配对骨干敏感性，不翻倍计作两次独立外部验证，`R23-F37`）；
   - **伴随零暴露套件 2（`DS-EXT-TREC50-HIER`）**：官方人工双层标注问题库，严格仅凭 `fit=2,691` 样本计数前置锁定 `4` 粗类 $\times 4$ 细类 $= 16$ 类主任务 + `6` 组多子集 `4x4` 敏感性切片 + **`K=38` 大字母表（`3-bit -> 6-bit`）精确 `HiGHS` 线性规划上界验证套件**（`cal=1,345, val=1,340`；官方 `test.parquet` `0` 行读取封存）；
   - **隔离历史开发诊断套件 3（`DS-EXT-IMAGENET16H-OSF` `844` 底图解析前白名单诊断，标记 `HISTORICALLY_EXPOSED_DEV_DIAGNOSTIC_ONLY`，不纳入确认门禁）**：由 `SourceRecordWhitelistFilterR24` 在解析任何人类回答或模型概率前强制拦截全部 `120` 张 `R20` 原封存补集底图与 `236` 张未触碰 `other8` 底图，在 `fit_diag=422 / cal_diag=211 / val_diag=211` 底图上完成 `16` 类双半选票人类（`Ballot A` 发送/选码 $\to$ 独立 `Ballot B` 评分，覆盖 `{80°, 95°, 110°, 125°}`）与修正 `category` 列后的 `5` 深度网络正温度校准诊断。
2. **等码率（`2-bit` 前缀 $\to$ `4-bit` 全码，主停止权重 $\lambda = 1/2$，期望前向码率 `3.0 bits/样本`）参比方法与精确界**：
   - `UB_Sep_Exact1820`：分码率独立最优参考（`2-bit` 阶段穷举全部 $\binom{16}{4}=1,820$ 个四类子集达 `0` 间隙全局最优，`4-bit` 阶段精确 `16` 类双射；`K=38` 大字母表同时给出 `HiGHS` 单纯形精确 LP 松弛上界 `UB_Sep_LP` 与对偶间隙证书）；
   - `KB2_Top1Perm_ExactMILP`：仅编码发送端最高概率类别 $b_i = \arg\max_c \eta_{i,c}$ 的最强排列/树基线，在 `fit+cal` 上通过 `HiGHS` 混合整数线性规划（`128` 个二元决策变量）求解至**可证明 `0.0000` 最优性间隙**；
   - `C1_KB2Tree_PosteriorRouting`：固定 `KB2` 最优树码本，仅在发送端开启完整次优后验路由；
   - `P2_RunnerUpTree`：在 `fit+cal` 上等预算联合优化前缀代表类、叶子分配与完整次优后验路由的渐进码；
   - `C2_GO_OAE_WCIB`：复现 `GO-OAE`（Liao & Bega 2026，`arXiv:2610.13426v2`）加权条件信息瓶颈可训练 `4-bit` 嵌套神经量化器（仅在 `fit` 训练、`fit+cal` 提取最优离散读出表，固定 `4` 次随机重启与相同迭代预算）；
   - **四路精确分解**：在独立真值 $y_{\mathrm{gold}}$（及 `Ballot B`）上同时量化：① 前缀结构约束 $G_{\mathrm{struct}} = U(\mathrm{UB\_Sep}) - U(\mathrm{P2})$；② 次优候选相对最强顶类排列增益 $G_{\mathrm{runnerup}} = U(\mathrm{P2}) - U(\mathrm{KB2})$；③ 神经嵌套优化不足 $G_{\mathrm{learn}} = U(\mathrm{P2}) - U(\mathrm{C2\_GO\_OAE})$；④ 模型失配 $G_{\mathrm{mismatch}}$（未校准 vs `cal` 正温度校准）与自后验评估偏差 $G_{\mathrm{eval\_bias}} = [U_{\mathrm{self}}(\mathrm{P2}) - U_{\mathrm{self}}(\mathrm{KB2})] - [U_{\mathrm{gold}}(\mathrm{P2}) - U_{\mathrm{gold}}(\mathrm{KB2})]$。

### 2.3 预注册门禁（`G1–G7`，仅依据两套零历史暴露外部基准裁决晋级资格）
- **`G1`（零历史暴露、前置白名单零越界与留出集零触碰）**：`20 Newsgroups` 词干零交集、`TREC-50` 问题哈希零交集、`ImageNet-16H` 解析前白名单拦截 `120` 张原封存补集与 `236` 张未触碰底图（解析计数严格为 `0`），`HoldoutZeroAccessMonitorR24` 全程 `0` 违规；
- **`G2`（`fit-only` 锁定、非坍缩、`HiGHS` 精确求解收敛、CSV 零 ULP 可重构与全套件双遍重复性）**：各零暴露套件 `cal` 4-bit 准确率高出均匀基率至少 `25.0 pp`，`KB2` MILP 与 `K=38` LP 100% 收敛，正温度 `T > 0`，编码熵非坍缩，落盘 CSV 零 ULP 回读一致，双遍重放 `max_abs_diff == 0`；
- **`G3`（主对比最低非零差异单位筛查）**：`20NG_HighAmbig16` 与 `TREC_Hier16` 验证集主对比非零差异样本数均 $\ge 25$；
- **`G4`（校准集跨粗组次优歧义指标跨新来源预测前缀结构损失 $G_{\mathrm{struct}}$）**：① 在零暴露高歧义主套件 `20NG_HighAmbig16`（`CLIP`）上，真实标签前缀结构损失 $G_{\mathrm{struct}} = U(\mathrm{UB\_Sep}) - U(\mathrm{P2}) \ge 1.00\text{ pp}$（配对与讨论词干聚类 `97.5%` LCB 均 $> 0$，$p \le 0.025$），且显著高于同文档低歧义对照 `20NG_LowAmbig16`；② 跨全部零暴露套件（含 `TREC` 多子集），仅由 `cal` 计算的跨粗组次优质量 $\mathcal{A}_{\mathrm{cross}}(\mathrm{cal})$ 与未见 `val` 实测 $G_{\mathrm{struct}}$ 的 Spearman 秩相关 $\rho_s \ge 0.60$；
- **`G5`（次优候选渐进树 `P2_RunnerUpTree` 在独立真值上击败精确最优顶类排列 `KB2_Top1Perm_ExactMILP`）**：在 `20NG_HighAmbig16`（要求单样本与词干聚类双 `97.5%` LCB $> 0$）与 `TREC_Hier16` 两个零暴露主任务（`CLIP`）的独立人工真值 $y_{\mathrm{gold}}$ 上，`P2_RunnerUpTree` 相对 `KB2_Top1Perm_ExactMILP` 均取得 $\ge 0.50\text{ pp}$ 的渐进准确率净提升且单侧符号翻转 $p \le 0.025$（若 `KB2` 在真实真值上追平 `P2`，`G5` 如实判负以确立顶类排列充分性边界！）；
- **`G6`（可训练嵌套神经量化器 `C2_GO_OAE_WCIB` 在独立真值上超越顶类排列 `KB2`）**：在两套零暴露主任务上，端到端训练的 `C2_GO_OAE_WCIB` 相对 `KB2_Top1Perm_ExactMILP` 均取得 $\ge 0.50\text{ pp}$ 真实真值净提升（全部聚类 LCB $> 0$，$p \le 0.025$）；
- **`G7`（跨异构 Transformer 骨干 `SigLIP2-B/16` 与 `TREC` 多子集稳健性）**：在 `SigLIP2-B/16` 骨干及 `TREC` 6 组敏感性子集均值上复现显著结构损失（LCB $> 0$）及相对 `KB2` 的正向次优收益（LCB $> 0$，$p \le 0.025$）。

---

## 三、机器核验可执行常量块（`R24_EXECUTABLE_CONSTANTS_JSON`）

<!-- R24_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R24_01": {
    "experiment_id": "EXP-R24-01",
    "num_deterministic_1bit_codes": 16,
    "num_informative_1bit_codes": 8,
    "exact_minimax_zero_error_regret": "3/8",
    "task1_schedule_prob": "3/5",
    "side_info_flip_noise_eps": "1/20",
    "sprt_target_error_delta": "1/20",
    "probe_window_grid_csv": "4,6,8",
    "mixture_gamma_grid_csv": "0/1,1/4,1/2,3/4,1/1",
    "min_encoder_entropy_bits": "3/10",
    "splice_val_episodes": 32,
    "parkinsons_val_episodes": 28,
    "parkinsons_val_patients": 14,
    "min_discordant_episodes": 10,
    "min_active_over_passive_gain_pp": "3/2",
    "min_xor_world0_over_naive_gain_pp": "1/1",
    "min_xor_over_kb1_dual_gain_pp": "1/2",
    "n_bootstrap": 4000,
    "alpha_each_tail": "1/40"
  },
  "EXP_R24_02": {
    "experiment_id": "EXP-R24-02",
    "num_classes_k16": 16,
    "num_coarse_groups_4": 4,
    "stage1_prefix_bits": 2,
    "stage2_total_bits": 4,
    "large_alphabet_prefix_bits": 3,
    "large_alphabet_total_bits": 6,
    "exact_stage1_subsets_1820": 1820,
    "primary_stop_prob_lambda": "1/2",
    "min_excess_over_baserate_pp": "25/1",
    "min_discordant_samples": 25,
    "min_structural_gap_sesoi_pp": "1/1",
    "min_runnerup_over_kb2_sesoi_pp": "1/2",
    "min_wcib_over_kb2_sesoi_pp": "1/2",
    "min_cal_val_spearman_rho": "3/5",
    "wcib_hidden_dim": 32,
    "wcib_restarts": 4,
    "wcib_epochs": 180,
    "p2_search_restarts": 8,
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R24_EXECUTABLE_CONSTANTS_JSON_END -->
