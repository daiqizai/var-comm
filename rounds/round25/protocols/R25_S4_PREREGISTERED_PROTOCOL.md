# 第 25 轮（`round25` · 第七周期 `R25–R28` 首轮：两项零背景开放盲选新发现的理论与真实 AI 判别验证）阶段 4 事前锁定实验协议（`R25_S4_PREREGISTERED_PROTOCOL.md`）

- **协议锁定性质与第七周期（`R25–R28`）探索边界**：
  1. 第 24 轮已完成第六周期（`R21–R24`）收官及总指令第三、四节两项指定历史跟进任务（`Track FU-1` 低比特裁剪前摘要与 `Track FU-2` 渐进传输次优歧义）的全部实测结题与独立审计。第 25 轮作为第七观察窗口首轮，将 `100%` 实验资源投向**在查看任何项目历史或资产前已完成 Git 锚定（`c0a78964b9`）的两项非重复零背景盲选新问题**：
     - **`EXP-R25-01`（`Track N-1`：盲评初排第 1 名 `R25_BLIND_P1` 第一题，零资产权重独立得分 `86/100`）**：每样本 `1-bit` 通信瓶颈下“当下预测保真 vs 备用线索环境变化可辨识性”的决策边界几何相变、平滑对数几率分类器普适临界比 $\Lambda_0$、未知基线漂移秩一坍缩与反馈区块计数逃逸；
     - **`EXP-R25-02`（`Track N-2`：盲评推荐最高实验杠杆潜马 `R25_BLIND_P4` 第一题，独立得分 `76/100`；注：`P-4` 第二题经查重与第 16 轮 `R16_BLIND_P4` 无损变长编码截止时间选择偏差同构，按规归入历史重复不予立项）**：连续丢包下预训练掩码语言模型生成式跨度补全制造的“语境先验高置信幻觉”是否颠倒单跨度选择性重传（`Selective ARQ`）优先级（`Shapley` 置信度跳变优先 vs 补全后低置信优先），以及盲评最强杀手基线“不含跳变量的校准净纠错价值预测器 `KB1_CalibratedNetVoI_NoJump`”是否完全吸收该收益。
  2. 本协议在运行任何第 25 轮正式开发集（`--mode dev`）实验前，与统计核 `experiments/r25_exact_stats.py`、数据准备脚本 `scripts/prepare_and_verify_r25_datasets.py`、零交集隔离证书 `rounds/round25/audits/R25_split_verification_report.json` 及两项实验源码一次性提交 Git 锁仓；整个阶段 4 执行、阶段 5 独立只读 `xhigh` 法医审计与阶段 6 发布期间，`6` 份受控锁仓文件保持 **`0` 字节改动**，全部新建与历史（`R1–R24`）确认留出集在 `HoldoutZeroAccessMonitorR25` 下保持 **`100% SEALED_NOT_RUN`（`0` 次打开、`0` 个留出样本特征或标签解析）**。
  3. **第 24 轮阶段 5 法医审计经验（`R24-F01 .. R24-F48`）源码级全面前置固化**：
     - 闭合 `R24-F01 [S1]`：`EXP-R25-01` 在进入任何 `val` 评测前，由 `verify_post_shift_cue_utility_premise_r25` 在 `fit` 与 `cal_a` 上强制核验变化后备用线索确实带来 $\ge 2.0\text{ pp}$ 的真实准确率净增益，杜绝“识别出世界变化后两世界最优动作仍相同”的动作退化；
     - 闭合 `R24-F02 [S1]`：`EXP-R25-01` 全套 `4` 个数据集均内置预先锁定的**段内随机重排顺序对照（`within_episode_shuffle_perm`）**，剥离任何段内样本顺序效应；
     - 闭合 `R24-F07 [S2]`：`verify_minimum_nonzero_discordant_screen_r25` 强制校验 `required_formal_contrast_keys` 覆盖 `100%` 正式门禁对比项；
     - 闭合 `R24-F12 / F20 / F41 [S2]`：两项实验均调用 `write_lossless_npz_certificate_r25` 将全套连续中间量（边际置信度、编码流、逐跨度 MLM 补全置信度、Shapley 置信度跳变分解与 `KB1` 预测分数）无损落盘并写入 SHA-256 摘要，支持阶段 5 只读 `0 ULP` 端到端重算；
     - 闭合 `R24-F36 [S2]` 与 `R24-F39 [S3]`：`verify_all_suites_csv_reconstructible_r25` 对**全部主评测套件**执行落盘 CSV 回读 `0 ULP` 核验；全部正式门禁阈值无一遗漏写入 `R25_EXECUTABLE_CONSTANTS_JSON`。

---

## 一、`EXP-R25-01`（`Track N-1` 盲选头号新题 `R25_BLIND_P1` 第一题，`86/100`）：`1-Bit` 受限通信下当下预测与备用线索变化辨识的边界几何相变、平滑对数几率临界比 $\Lambda_0$ 与未知漂移秩一坍缩

### 1.1 会改变去留的科学问题、竞争解释与移除通信约束后的变化
- **一句话科学问题（不含模型名称）**：当发送端掌握主观测判断、决策把握与一条当前休眠的备用物理线索，而接收端每次仅收到一个比特并在事后获得真实标签时，在固定当下预测损失预算下，究竟是“隐藏在低把握决策边界样本中的无标记探测”更能及早发现备用线索已变得有预测价值，还是“双方公开约定少量时隙的定时探测 / 双阈值分时混合探测”更优，而真实平滑分类器的边界概率结构与未知基线漂移会如何改写这一排序？
- **拿掉通信约束后的变化**：一旦解除 `1 bit/样本` 峰值瓶颈（`UB_Full2Bit_NoCommLimit`，每步同时发送主判断与联合/备用线索共 `2 bits`），接收端在不牺牲任何当下预测准确率（`0` 探测税）的同时直接拥有完整变化辨识统计量，即时预测与未来可学习性之间的资源冲突恒等消失。
- **两种竞争解释与相反预测**：
  - **解释甲（任意幂律边界指数 $\alpha = 1$ 主导无标记边界探测优势——原提案主预测）**：原提案证明当 $P(R < t) \propto t^\alpha$ 时，$J_{\mathrm{boundary}}(\delta) = \Theta(\delta^{2\alpha/(1+\alpha)})$ 而 $J_{\mathrm{timed}}(\delta) = \Theta(\delta^1)$，预测在低把握样本较多的真实任务中无标记边界探测 `P1_UnflaggedBoundary` 将普遍在等预测损失下击败公开定时探测 `B1_PublicTimed`。
  - **解释乙（平滑对数几率 $\alpha \equiv 1$ 普适退化、无量纲临界比 $\Lambda_0 \gtrless 1$ 分岔与未知干扰秩一坍缩——本轮理论深化 + 盲评核心证伪预测）**：
    1. 对任何具有正连续边界对数几率密度 $f_Z(0) \in (0, \infty)$ 的真实平滑概率分类器，$R = |2\sigma(z)-1| = \tanh(|z|/2)$ 的一阶雅可比线性化强制令 **$\alpha \equiv 1$ 普适成立**（$f_R(0^+) = 4 f_Z(0)$），使渐近指数差消失；小损失极限下胜负改由**仅凭校准集即可提前算出的无量纲边界集中度临界比**决定：
       $$\lim_{\delta \to 0^+} \frac{J_{\mathrm{boundary}}(\delta)}{J_{\mathrm{timed}}(\delta)} = \Lambda_0 \triangleq \frac{2 f_R(0^+)\mu}{1 - \mu^2} = \frac{8 f_Z(0)\mu}{1 - \mu^2}.$$
       单峰重叠特征（$\Lambda_0 > 1$，如水稻光学短轴宽长比视图 `DS-EXT-UCI-RICE-545`）上边界探测占优；而双峰分离特征谷（$\Lambda_0 < 1$，如帕克斯射电望远镜脉冲星巡天 `DS-EXT-UCI-HTRU2-372` 与真实邮件字符统计 `DS-EXT-UCI-SPAMBASE-94`）上公开定时探测反超无标记边界探测！
    2. 一旦环境同时存在未知基线相关性漂移 $u \neq 0$，任何单一无标记编码器的二维 Fisher 矩阵 $\mathbf{I}(\theta, u)$ 发生**秩一奇异坍缩**（$\det \mathbf{I}(\theta, u) = 0$，Schur 有效信息 $J_{\mathrm{eff}}(\theta \mid u) = 0$），导致虚警失控；唯有盲评提出的**双阈值公开分时上凹包编码 `KB1_TwoRegime_ConcaveHull`**（或公开定时探测 / 带延迟标签反馈区块计数 `KB2_FeedbackBlockAccum`）能恢复满秩可辨识性并在两类世界中稳定占优。

### 1.2 双轨实验设计（严格 `1:1` 类别平衡消除先验多数类混杂、对齐 `1 bit/步` 前向速率与预校准虚警上限）
1. **轨道 A（三组精确数学机制与上下界验证）**：
   - `A1`：精确复算原提案置信度扰动表（$R=0.6U^2, \eta=0.01, \rho \in \{0, 5\%, 10\%, 15\%\}$），并在一般幂律边界族 $\alpha \in \{0.4, 0.5, 0.75, 1.0, 1.5, 2.0\} \times \eta \in \{0.002, 0.005, 0.01, 0.02, 0.04\}$ 上用离散化线性规划/上凹包精确求解全体无记忆随机化一比特编码器全局上界，核验 $\alpha = 1$ 阶数分界及平滑高斯对数几率分类器上 $\lim_{\delta\to 0} J_{\mathrm{boundary}}/J_{\mathrm{timed}} = \Lambda_0$；
   - `A2`：精确计算未知基线漂移 $u$ 下的 $2\times 2$ Fisher 信息矩阵与 Schur 补有效 Fisher 信息 $J_{\mathrm{eff}}(\theta \mid u)$，验证单一无标记边界编码 $\det \mathbf{I} = 0$ vs 双状态分时 `KB1_TwoRegime_ConcaveHull` 与 `B1_PublicTimed` 恢复 $\det \mathbf{I} > 0$；
   - `A3`：量化带延迟标签反馈的发送端区块累积协议 `KB2_FeedbackBlockAccum` 在 $B_{\mathrm{blk}} \in \{1, 8, 16, 32, 64\}$ 下的“预测损失—发现延迟—反馈开销”三维前沿。
2. **轨道 B（四套零历史暴露严格 `1:1` 类别平衡多视图流序贯检测与换码适应实测：`3` 套真实物理/自然观测 + `1` 套高能物理切伦科夫跨体制基准）**：
   - 四套数据集均严格 `1:1` 类别平衡（消除非平衡多数类免费预测混杂）：① `DS-EXT-UCI-RICE-545`（真实光学米粒图像，`val=24` 段，$\widehat{\Lambda}_0(\mathrm{fit}) > 1$）；② `DS-EXT-UCI-SPAMBASE-94`（真实邮件语料，`val=24` 段，$\widehat{\Lambda}_0(\mathrm{fit}) < 1$）；③ `DS-EXT-UCI-HTRU2-372`（帕克斯射电望远镜真实脉冲星观测，`val=20` 段，$\widehat{\Lambda}_0(\mathrm{fit}) < 1$）；④ `DS-EXT-UCI-MAGIC-159`（高能物理切伦科夫簇射跨体制基准，标注 `PHYSICS_MC_CHERENKOV_CROSS_REGIME_BENCHMARK`，`val=32` 段，$\widehat{\Lambda}_0(\mathrm{fit}) > 1$）。
   - 世界 $\mathcal{W}_0$（备用线索休眠）：保持真实 $(X_{\mathrm{prim}}, Y)$ 完全不变，在相同 $(A, R)$ 十分位层内置换 $X_{\mathrm{aux}}$，从而**同时严格保持发送端无标签联合分布 $P(A, R, Z)$ 与被动接收端旧编码分布 $P(A, Y)$（`TV == 0`）**；世界 $\mathcal{W}_1$（备用线索激活）：到达真实同步配对观测 $(X_{\mathrm{prim}}, X_{\mathrm{aux}}, Y)$。一旦序贯似然比越过 `cal_b` 锁定的 `10%` 虚警阈值，接收端发送 `1 bit` 换码标志，发送端切换至 `fit` 训练的联合 `1-bit` 编码器 $q_{\mathrm{joint}}(X_{\mathrm{prim}}, X_{\mathrm{aux}})$。
   - 等速率同族接收机对决（主探测预算 $\eta = 0.12$，辅预算 $\eta = 0.06$）：`Static_KeepOld`、`B0_PassiveOldBit`、`B1_PublicTimed`、`P1_UnflaggedBoundary`、`KB1_TwoRegime_ConcaveHull`（盲评双阈值上凹包分时基线）、`KB2_FeedbackBlockAccum`（单列延迟标签反馈，区块 $B_{\mathrm{blk}}=16$）与无通信限制上界 `UB_Full2Bit_NoCommLimit`，并同步执行未知漂移 $u = 0.08$ 压力测试与段内随机重排顺序对照（`R24-F02`）。

### 1.3 预注册门禁（`G1–G7`）
- **`G1`（零历史暴露、跨池零交集、`1:1` 类别严格平衡与留出集零触碰）**：四库 `fit / cal_a / cal_b / val / confirm_holdout` 零交集，各开发池正类比例严格为 `0.5000`，`HoldoutZeroAccessMonitorR25` 全程 `0` 违规；
- **`G2`（`fit-only` 非退化、变化后线索增益前提 `>= 2.0 pp`、编码熵 `>= 0.50 bits`、同族接收机、全套件 CSV 零 ULP 回读与双遍重复性）**：四库 `fit` 与 `cal_a` 上变化后联合编码相对旧主编码准确率增益均 $\ge 2.00\text{ pp}$（`R24-F01`），各 `1-bit` 码熵均 $\ge 0.50$ bits，全四库落盘 CSV `0 ULP` 回读一致（`R24-F36`），双遍重放 `max_abs_diff == 0`；
- **`G3`（全部正式门禁对比项最低非零差异段数筛查 `>= 8`）**：`G4–G7` 涉及的全部正式对比项纳入筛查且非零差异段数均 $\ge 8$（`R24-F07`）；
- **`G4`（三套真实观测数据上主动探测显著击败被动旧编码日志 `B0_PassiveOldBit`）**：在 `Rice #545`、`Spambase #94` 与 `HTRU2 #372` 三套真实观测 `val` 段上，最优无反馈主动 `1-bit` 探测方案（`KB1_TwoRegime_ConcaveHull`）的双世界平均准确率相对被动旧消息 `B0_PassiveOldBit` 均提升 $\ge 1.00\text{ pp}$（`97.5%` LCB $> 0$，精确符号翻转 $p \le 0.025$），且段内打乱顺序对照保持一致结论；
- **`G5`（原提案普适边界探测假说检验 vs 平滑分类器 $\Lambda_0 \gtrless 1$ 方向反转检验）**：① 严格检验原提案“无标记边界探测 `P1_UnflaggedBoundary` 在全部三套真实观测集上均优于公开定时探测 `B1_PublicTimed` $\ge 0.50\text{ pp}$”是否成立（若在 $\widehat{\Lambda}_0 < 1$ 的双峰真实集上反转则如实判负！）；② 同步核验校准集预判符号 $\operatorname{sign}(\widehat{\Lambda}_0(\mathrm{cal}) - 1)$ 在全部四套零暴露数据集上与 `val` 实测 Fisher 信息比 $\operatorname{sign}(J_{\mathrm{boundary}}/J_{\mathrm{timed}} - 1)$ 是否 `4/4` 完全一致；
- **`G6`（未知基线漂移 $u = 0.08$ 下单一无标记边界探测坍缩与双状态分时 `KB1` 稳健优势）**：在注入未知基线漂移 $u = 0.08$ 的双世界评测中，双状态公开分时 `KB1_TwoRegime_ConcaveHull` 在主真实高密度套件 `Rice #545` 与跨体制高密度套件 `MAGIC #159` 上的双世界准确率均超越单一无标记 `P1_UnflaggedBoundary` 至少 `1.00 pp`（`97.5%` LCB $> 0$，$p \le 0.025$）；
- **`G7`（盲评单策略超越检验：无反馈无标记 `P1` 能否在四库上击败盲评上凹包分时基线 `KB1_TwoRegime_ConcaveHull`）**：检验 `P1_UnflaggedBoundary` 能否超越 `KB1_TwoRegime_ConcaveHull` $\ge 0.50\text{ pp}$（若 `KB1` 追平或全面支配 `P1`，`G7` 如实判负以确认盲评上凹包混合定理）。

---

## 二、`EXP-R25-02`（`Track N-2` 盲评头号实验潜马 `R25_BLIND_P4` 第一题，`76/100`）：多跨度丢包下生成式掩码补全的语境幻觉、Shapley 置信度跳变重传反转与校准净纠错价值杀手基线对决

### 2.1 会改变去留的科学问题、竞争解释与移除通信约束后的变化
- **一句话科学问题（不含模型名称）**：当一条用户操作指令在传输中丢失多个连续片段，而接收端只能请求发送端重传其中一个片段时，接收端对缺失片段做生成式语境补全是否会因语言先验注入虚假高把握而系统性颠倒重传优先级（使“优先重传补全后把握显著跃升的片段”反而比“优先重传补全后最没把握的片段”减少更多误执行），还是说保留明确缺口标记并直接预测净纠错价值的简单校准器已完全吸收该效应？
- **拿掉通信约束后的变化**：若所有原始指令数据包均无损及时到达，或重传预算足以重传全部丢失片段（`UB_FullRetransmit_AllSpans`），生成式补全与真实观测之间的证据混淆及重传名额错配恒等归零。
- **两种竞争解释与相反预测**：
  - **解释甲（生成式语言先验制造高置信替换幻觉并普遍颠倒自然丢包下的重传排序）**：预训练掩码语言模型用高频语境词填补关键缺失槽位后，下游分类置信度剧烈跳升（`Shapley` 跨度置信度跳变 $\Delta c_i(O) \gg 0$），欺骗传统不确定性重传 `B1_GenInfill_LowMLMConfFirst` / `B2_GenInfill_LowTaskConfFirst` 把重传名额浪费在次要修饰词上；因此按置信度跳变优先重传 `P1_GenInfill_ShapleyJumpFirst` 不仅在违反高频语境的成对关键槽位指令上大幅降低误执行率，而且在真实人类自然多跨度丢包指令上也稳定胜出，并对盲评校准基线提供显著增量价值。
  - **解释乙（反语境关键槽位局部成立，但自然丢包下被缺口蒙特卡洛信息价值与校准净纠错预测器 `KB1` 吸收——盲评核心证伪预测）**：在满足马尔可夫链 $Y \to O \to \widetilde{X}$ 的接收端，补全本身不创造新观测信息（$I(Y; \widetilde{X} \mid O) = 0$）；虽然在**违反高频语境的关键槽位反事实对（`Regime C`）**中生成补全确实诱发高置信误执行并使 `P1_GenInfill_ShapleyJumpFirst` 显著击败朴素低置信重传 `B1`，但在**真实人类自然丢包分布（`Regime N`：`CLINC150` 与 `Banking77`）**中高频语境先验往往猜对常规意图词，且保留明确缺口标记的蒙特卡洛信息价值 `B0_NoInfill_GapMCVoI` 或盲评杀手基线“不含跳变量的校准净纠错价值预测器 `KB1_CalibratedNetVoI_NoJump`”已捕获跨度长度、位置、缺口不确定性与多样本一致性，使置信度跳变 $\Delta c_i(O)$ 在 `KB1` 之上的独立增量收益（`KB1_Plus_ShapleyJump - KB1_NoJump`）低于最小有意义阈值。

### 2.2 双体制严格分列评测与参比方案（两套异构离线预训练掩码语言模型 `ALBERT-base-v2` + `ELECTRA-small-generator`）
1. **严格分列的两类数据体制（遵循盲评第 `五.5` 节与总指令第四节，严禁混表平均）**：
   - **`Regime N`（两套 `100%` 零历史暴露真实人类指令自然双跨度丢包主基准，决定晋级门禁）**：
     - 主套件 `DS-EXT-CLINC150-COMMANDS`：`150` 个具体可执行语音助手意图，按近重复改写连通分量（内容词 `Jaccard >= 0.65`）严格零交集切分 `fit / cal_a / cal_b / val`（`val_eval = 1,200` 条独立指令，官方 `test.parquet` `0` 行解析封存）；
     - 伴随套件 `DS-EXT-BANKING77-COMMANDS`：`77` 个细粒度银行交易操作意图，同样按 `Jaccard >= 0.65` 改写簇零交集切分（`val_eval = 900` 条独立指令，官方 `test.parquet` `0` 行解析封存）；
   - **`Regime C`（成对语境一致 vs 违反高频语境关键槽位机制基准 `DS-SYNTH-PAIRED-SLOT-ARQ-R25`，标注 `CONTROLLED_COUNTERFACTUAL_MECHANISM_SUITE`，单列报告机制检验）**：`24` 类高风险操作模式 $\times 2$ 相反关键槽位 $= 48$ 个联合可执行动作类，修饰词词库跨池完全不交，`val = 240` 对（`480` 条）共享相同残存上下文 $O$ 与相同双丢包位置（`Span 0` 关键动作槽 vs `Span 1` 高熵边缘修饰词）的配对指令。
2. **冻结下游执行器、四种信号处理与精确 `1` 跨度重传预算（同步核算重传 UTF-8 字节数与 `10%` 拒识率诊断）**：
   - 仅在干净完整 `fit` 指令上训练冻结 Transformer（主模型 `ALBERT-base-v2`，异构复现模型 `ELECTRA-small-generator`）均值+最大池化表征的凸 `L-BFGS-B` 多类执行头，并在不相交 `cal_a` 上拟合严格正温度 $T^\star > 0$；
   - 对每条双跨度丢包观测 $O$（接收端仅见未丢词与丢包位置 `Span 0, Span 1`，**零真值访问**），精确计算 4 种接收端处理与二元 Shapley 跨度置信度跳变：
     $$\Delta c_i(O) = \frac{1}{2}\Big[\big(c_{\mathrm{infill}}^{(i)}(O) - c_{\mathrm{gap}}(O)\big) + \big(c_{\mathrm{full}}(O) - c_{\mathrm{infill}}^{(-i)}(O)\big)\Big], \quad \Delta c_0(O) + \Delta c_1(O) \equiv c_{\mathrm{full}}(O) - c_{\mathrm{gap}}(O).$$
   - 等重传名额（每条指令仅重传 `1` 个丢失跨度，补回真实跨度后在一致接收特征上执行最终决策）参比策略：
     - `NoARQ_GapMarker` / `NoARQ_FadeToNeutral`（类 WaveNetEQ 中性嵌入衰减，0 重传基线）/ `NoARQ_GenInfill`（0 重传生成补全）；
     - `B0_NoInfill_GapMCVoI`：保留缺口标记，基于 $K=5$ 次 MLM 随机采样补全计算贝叶斯期望决策信息价值 $\widehat{V}_i^{\mathrm{MC}}(O)$ 排序重传；
     - `B1_GenInfill_LowMLMConfFirst`：生成式补全后，优先重传 MLM 跨度补全置信度 $\bar{p}_{\mathrm{MLM}}(S_i \mid O)$ 最低的跨度；
     - `B2_GenInfill_LowTaskConfFirst`：生成式补全后，优先重传留空时下游置信度最低（即 $c_{\mathrm{infill}}^{(-i)}(O)$ 最低 / 单补另一跨度后仍最不确定）的跨度；
     - `B3_FadeToNeutral_LowConfFirst`：中性衰减嵌入灵敏度重传对照；
     - `P1_GenInfill_ShapleyJumpFirst`（原提案策略）：优先重传生成补全引起下游任务置信度跳变 $\Delta c_i(O)$ **最大**的跨度；
     - `KB1_CalibratedNetVoI_NoJump`（盲评杀手基线）：在独立 `cal_b` 上拟合岭正则线性/逻辑净纠错价值预测器，仅用跨度词长、字节数、相对位置、缺口置信度、中性衰减置信度、补全后校准置信度、MLM 跨度概率与 $K=5$ 采样一致率（**严格剔除置信度跳变特征**）预测真实净纠错收益 $V_i = \mathbf{1}\{\mathrm{err}\to\mathrm{ok}\} - \mathbf{1}\{\mathrm{ok}\to\mathrm{err}\}$；
     - `KB1_Plus_ShapleyJump`：在 `KB1` 特征上仅新增 Shapley 置信度跳变特征，直接测量跳变量的独立增量重传价值；
     - `UB_OracleSingleSpan`（单跨度真值上界，仅作诊断标尺）与 `UB_FullRetransmit_BothSpans`（无通信限制完整恢复参考）。

### 2.3 预注册门禁（`G1–G7`，晋级资格严格由零暴露自然人类指令 `Regime N` 决定）
- **`G1`（零历史暴露、改写簇零交集、官方 `test.parquet` 零行解析封存与 `HoldoutZeroAccessMonitorR25` 零违规）**：`CLINC150`、`Banking77` 与 `PairedSlot` 跨池单位及改写簇交集严格为 `0`，两份官方 `test.parquet` 解析行数严格为 `0`；
- **`G2`（`fit-only` 收敛、干净准确率超均匀基率 `>= 25.0 pp`、正温度校准、全套件 CSV 零 ULP 回读与双遍重复性）**：两套 MLM 骨干在全部三套任务上 `L-BFGS-B` 严格收敛、干净验证集准确率高出基率 $\ge 25.0\text{ pp}$、温度 $T^\star \ge 0.05$、全套件落盘 CSV `0 ULP` 回读一致、双遍重放 `max_abs_diff == 0`；
- **`G3`（全部正式门禁对比项最低非零差异样本筛查 `>= 15`）**：`G4–G7` 涉及的全部正式对比项均纳入筛查且非零差异指令数 $\ge 15$（`R24-F07`）；
- **`G4`（反事实机制门禁 `Regime C`：违反高频语境关键槽位下生成式补全确实诱发重传排序反转）**：在 `DS-SYNTH-PAIRED-SLOT-ARQ-R25` 的 `Context-Violating` 验证指令（主模型 `ALBERT-base-v2`，同时要求单样本与 `24` 模式聚类 `97.5%` LCB $> 0$ 及 $p \le 0.025$）上，`P1_GenInfill_ShapleyJumpFirst` 相对传统低 MLM 置信优先 `B1_GenInfill_LowMLMConfFirst` 将误执行率降低 $\ge 2.00\text{ pp}$（即执行准确率提升 $\ge 2.00\text{ pp}$），且该反转优势显著大于同上下文 `Context-Consistent` 配对指令；
- **`G5`（真实人类自然双跨度丢包门禁 `Regime N`：`P1_ShapleyJumpFirst` 能否在 `CLINC150` 与 `Banking77` 上普遍击败低置信优先 `B1`）**：在 `CLINC150`（`1,200` 条）与 `Banking77`（`900` 条）两套自然丢包验证集（主模型 `ALBERT-base-v2`，同时要求单指令与意图聚类 `97.5%` LCB $> 0$ 及 $p \le 0.025$）上，`P1_GenInfill_ShapleyJumpFirst` 均比 `B1_GenInfill_LowMLMConfFirst` 降低误执行率 $\ge 1.00\text{ pp}$（若自然语境先验多数正确使 `B1` 或 `B0` 不落下风，`G5` 如实判负以界定现象的自然频率边界！）；
- **`G6`（盲评杀手基线决定性门禁：置信度跳变相对 `KB1_CalibratedNetVoI_NoJump` 的独立增量价值）**：在 `CLINC150` 与 `Banking77` 自然丢包集上，`KB1_Plus_ShapleyJump` 相对不含跳变量的 `KB1_CalibratedNetVoI_NoJump` 均降低误执行率 $\ge 0.50\text{ pp}$（单指令与意图聚类双 `97.5%` LCB $> 0$，$p \le 0.025$；按盲评停止判据，若 `KB1_NoJump` 已吸收收益则如实拒绝独立跳变增量假说）；
- **`G7`（跨异构预训练架构 `ELECTRA-small-generator` 复现门禁）**：在异构 WordPiece 生成器 `ELECTRA-small-generator` 上同时复现 `G4` 反语境机制反转（$\ge 2.00\text{ pp}$）与 `G6` 自然丢包增量收益（$\ge 0.50\text{ pp}$）。

---

## 三、机器核验可执行常量块（`R25_EXECUTABLE_CONSTANTS_JSON`）

<!-- R25_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R25_01": {
    "experiment_id": "EXP-R25-01",
    "alpha_grid_csv": "2/5,1/2,3/4,1/1,3/2,2/1",
    "eta_grid_csv": "1/500,1/200,1/100,1/50,1/25",
    "primary_probing_eta": "3/25",
    "secondary_probing_eta": "3/50",
    "feedback_block_len": 16,
    "nuisance_drift_u": "2/25",
    "target_type1_false_alarm_max": "1/10",
    "min_encoder_entropy_bits": "1/2",
    "min_post_shift_cue_gain_pp": "2/1",
    "rice_val_episodes": 24,
    "spambase_val_episodes": 24,
    "htru2_val_episodes": 20,
    "magic_val_episodes": 32,
    "min_discordant_episodes": 8,
    "min_active_over_passive_gain_pp": "1/1",
    "min_lambda0_directional_diff_pp": "1/2",
    "min_kb1_over_unflagged_under_drift_pp": "1/1",
    "n_bootstrap": 4000,
    "alpha_each_tail": "1/40"
  },
  "EXP_R25_02": {
    "experiment_id": "EXP-R25-02",
    "num_dropped_spans_per_utterance": 2,
    "arq_retransmit_span_budget": 1,
    "mc_infill_samples_k": 5,
    "mc_sampling_temperature": "1/1",
    "clinc150_num_classes": 150,
    "banking77_num_classes": 77,
    "paired_slot_num_classes": 48,
    "clinc150_val_eval_count": 1200,
    "banking77_val_eval_count": 900,
    "paired_slot_val_pairs_count": 240,
    "min_clean_val_excess_over_baserate_pp": "25/1",
    "min_discordant_units": 15,
    "min_counterfactual_inversion_sesoi_pp": "2/1",
    "min_natural_inversion_sesoi_pp": "1/1",
    "min_jump_incremental_over_kb1_sesoi_pp": "1/2",
    "selective_abstention_rate": "1/10",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R25_EXECUTABLE_CONSTANTS_JSON_END -->
