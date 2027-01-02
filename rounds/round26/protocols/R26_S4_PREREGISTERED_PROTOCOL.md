# 第 26 轮（`round26` · 第七周期 `R25–R28` 第二轮：分布式对称量化抹除偏好环流与预提交受限压缩诱发信息老化反转）阶段 4 事前锁定实验协议（`R26_S4_PREREGISTERED_PROTOCOL.md`）

- **协议锁定性质与第七周期（`R25–R28`）去重边界**：
  1. 第 26 轮在查阅任何候选提案、本分支历史或兄弟分支公开进展之前，已将零背景隔离盲选四份原稿（`R26_BLIND_P1..P4`）与零本地资产权重独立盲评（`R26_S2_blind_initial_review.md`）原字节锚定于提交 `5a29fcff349fe88940f838e6af49773fc87abacb`（父提交为第 25 轮已核验远端发布版本 `62765e06f57276aedd07227dfc359d7197273c86`）。
  2. 经阶段 C 严格历史去重：
     - `R26_BLIND_P3` 第一题（语音跨度补全置信度跳变重传排序反转）与第 25 轮 `EXP-R25-02` 机制完全同构，归入历史重复不予重复立项；
     - `R26_BLIND_P4` 第二题（等单阶段率失真曲线下正六边形 vs 双三角形渐进共享前缀损失）与 `EXP-R20-02 / EXP-R24-02` 同构，保留渐近 $O(\frac{\log n}{n})$ 消失注记并归档；
     - `R26_BLIND_P4` 第一题（盲评 `85/100`，`1-bit` 任务码 + 接收端侧信息 $Z$ + 延迟标签反馈下变化检测主动探测）与本分支连续三轮（`EXP-R23-01`、`EXP-R24-01`、`EXP-R25-01`）同属“一比特压缩日志变化检测主动探测”同质化邻域，按总指令第三、四节反同质化规则（避免连续四轮在同一 `1-bit` 变化检测对象上打转）降级保存其三臂信息导向采样理论注记，将本轮 `100%` 实证名额分配给**两项全新科学机制的盲选高分非重复课题**：
       - **`EXP-R26-01`（`Track N-1`：去重后第 1 名 `R26_BLIND_P1`，盲评独立得分 `81/100`）**：分布式成对偏好学习与部署路由中，对称 `1-bit` 量化对组合/连续 Hodge 偏好旋度（非传递环流）的完全零可辨识性抹除定理、$K=2 \to K=3$ 对称多级相变、非对称交错 `1-bit` vs 独立随机符号草图 `KB1` 的样本复杂度—部署保真权衡，以及真实人类成对偏好自然旋度占比检验；
       - **`EXP-R26-02`（`Track N-2`：去重后第 2 名 `R26_BLIND_P2` 第一题，盲评独立得分 `75/100`）**：未知查询时域下采集时刻不可逆受限比特预提交压缩制造的非单调信息老化（旧包优于新包）、`256` 联合编码—缓存年龄策略精确全局最优定理、连续欠阻尼振子临界阻尼—相移定律 $\rho^\delta > |\cos(\delta\theta_0)|$，以及真实昼夜物联网遥测中的“零比特接收端本地时钟混杂（`KB0_FreeReceiverWallClock`）”剥离检验。
  3. **第 25 轮阶段 5 法医审计经验（`R25-F01 .. R25-F42`）源码级全面前置固化**：
     - 闭合 `R25-F01 / R25-F02 [S0]`：两项实验轨道 A 全部理论公式均内置精确有理数（`Fraction`）/ 穷举枚举 / `SVD` 代数恒等断言（包括 `Fishburn (1992)` 随机效用线性序多面体 $\mathrm{LOP}_3$ 精确有理凸组合验证、$9,261$ 网格点 `1,024` 策略穷举核验、`4,096` 周期编码+双槽年龄组合有理数全局最优核验），彻底杜绝理论附表数值偏差；
     - 闭合 `R25-F13 / R25-F26 / R25-F29 [S2]`：`verify_explicit_communication_accounting_r26` 对每个参比方案强制登记前向比特数、公共随机种子/时隙奇偶可见性、反馈比特、接收端本地时钟侧信息与接收端缓存槽位数；`EXP-R26-02` 专门设立 `KB0_FreeReceiverWallClock` 剥离昼夜时钟免费信息；
     - 闭合 `R25-F14 [S2]`：`HoldoutZeroAccessMonitorR26` 同时拦截 `confirm_holdout` 与 `validation_holdout`；外部官方留出集 `nvidia_helpsteer2/validation_holdout.parquet` 在数据准备脚本与两项实验运行器中均保持**`0` 次运行时打开与 `0` 行解析**，全部 `R1–R26` 确认留出集保持 `100% SEALED_NOT_RUN`；
     - 闭合 `R25-F15 / R25-F24 [S1/S2]`：`verify_minimum_nonzero_discordant_screen_r26` 强制核验 `G4–G7` 涉及的 **`100%` 正式门禁对比项键集精确匹配（`exact_formal_key_set_match == True`）**，杜绝部分对比项漏筛；
     - 闭合 `R25-F16 / R25-F17 [S2]`：`verify_multi_method_repeatability_r26` 强制覆盖 **`100%` 验证集完整分母（`coverage_fraction == 1.0`）**，并将全部逐样本/逐段连续中间观测量落盘至 `.npz`（登记 SHA-256 摘要），支持阶段 5 只读 `0 ULP` 端到端重算。

---

## 一、`EXP-R26-01`（`Track N-1` 去重后头号盲选新题 `R26_BLIND_P1`，`81/100`）：分布式对称量化对 Hodge 偏好环流的零可见度抹除、$K=2 \to K=3$ 相变与真实人类偏好旋度边界检验

### 1.1 会改变去留的科学问题、竞争解释与移除通信约束后的变化
- **一句话科学问题（不含模型名称）**：当两个分布式终端各自独立持有左右候选对象的局部信息，且仅能分别向汇聚中心发送一个比特的局部摘要以配合人类的一比特成对胜负反馈学习和路由时，为何让两端使用任何相同（哪怕随轮次自适应变化）的一比特编码规则都会彻底抹除所有非传递循环偏好关系，而只需在一比特下打破两端编码对称性（或升至三档对称编码）即可恢复完整循环结构，且真实人类成对偏好数据中究竟是否存在足以让非对称一比特编码实际胜出的非传递旋度？
- **拿掉通信约束后的变化**：若两端解除比特上限（`UB_FullPrecision_NoCommLimit`，$B = \infty$，直接上传完整候选标识或完整连续表征向量），汇聚中心可直接观测完整反对称成对比较算子 $D = -D^\top$（兼具传递梯度分量 $D_{\mathrm{grad}}$ 与零散度非传递旋度分量 $D_{\mathrm{curl}}$），对称与非对称编码之间的可辨识性鸿沟及单侧无限精度部署瓶颈恒等消失。
- **两种竞争解释与相反预测**：
  - **解释甲（非对称 `1-bit` 交错量化不仅在理论上恢复 Hodge 旋度，且在真实人类多维/LLM 成对偏好中普遍显著优于对称 `1-bit` 量化）**：人类对复杂回复或物品的偏好融合多重冲突属性（准确性、简洁性、复杂度等），产生显著非传递 Condorcet/Hodge 旋度；由于对称 `1-bit` 量化对整个 $\frac{(n-1)(n-2)}{2}$ 维旋度子空间恒为 `KL == 0`，非对称交错 `1-bit` 方案 `P1_AsymmetricStaggered_1Bit` 将在有环机制基准与真实人类成对偏好（`LMSYS MT-Bench Human`、`Kamishima Sushi3a`、`NVIDIA HelpSteer2` 多维人类评分）上全面超越对称 `1-bit` 基线 `B0/B1` 与独立随机符号草图 `KB1_IndependentRandomSign_1Bit`。
  - **解释乙（对称 `1-bit` 旋度抹除定理、`Fishburn` 随机效用多面体内不可辨识性与 $K=2\to 3$ 相变精确成立，但真实无条件人类偏好呈 `85%–97%` 强传递梯度主导——盲评第 `4.1` 节核心证伪预测）**：
    1. 数学机制上，对任意反对称算子 $D = -D^\top$（以及任意连续表征空间 $L^2(\mathcal{X}, \mu)$ 上的反对称双线性/奇核偏好函数），任何自适应时变对称 `1-bit` 量化序列 $(q_t, q_t)$ 的观测均值 $s_t^\top D(\mathbf{1}-s_t) = s_t^\top D\mathbf{1}$ 仅依赖散度向量 $D\mathbf{1}$，在严格满足 `Fishburn (1992)` 三角不等式的随机效用混合模型 $\mathrm{LOP}_3$ 内部亦对全部旋度保持 `KL == 0, TV == 0`；升至 $K=3$ 档对称时变量化（`1.585 bits`）或保持 `1 bit` 改用非对称交错 `P1` / 独立随机符号 `KB1` 均可恢复满秩 $\binom{n}{2}$，且在 `1-bit` 部署路由时 `P1` 凭借与旋度奇异向量对齐的非对称分割显著击败未对齐随机符号 `KB1`，而仅将单侧终端升级至无限比特 $(\infty, 1\text{ bit})$ 相对 $(1\text{ bit}, 1\text{ bit})$ 非对称编码收益严格为 `0.00 pp`；
    2. 但在**真实无条件人类成对偏好分布（`Regime N1`：`MT-Bench Human`、`Sushi3a`；`Regime N2`：`HelpSteer2` 真实人类单维与三利益相关方投票）**中，由于人类质量评价存在强公共传递主因子，样本外 Hodge 旋度能量占比远低于旋度交叉阈值 $\lambda_{\mathrm{curl}}^\star$，对称 `1-bit` Borda 量化已捕获绝大部分可行动偏好信号，使非对称 `1-bit` 编码在无条件自然人类偏好集上无法取得 $\ge 1.00\text{ pp}$ 的普遍净优势（从而精确界定该机制适用于零和博弈、对抗策略匹配及高旋度多目标冲突场景）。

### 1.2 双轨实验设计（两套离线预训练 Transformer `ALBERT-base-v2` + `TinyRoBERTa` + 三套零历史暴露真实人类偏好库）
1. **轨道 A（三组零误差精确代数与相变验证）**：
   - `A1`：在 $n \in \{3, 4, 6, 8, 10\}$ 上精确验证全体对称 `1-bit` 分割测量算子秩恒为 $n-1$（零空间维数恒为 $\frac{(n-1)(n-2)}{2} \in \{1, 3, 10, 21, 36\}$），并在 `Fishburn` 严格随机效用多面体 $\mathrm{LOP}_3$ 内给出 $H_1 = (\frac{41}{100}, \frac{50}{100}, \frac{59}{100})$ 与 $H_2^{\mathrm{RUM}} = (\frac{55}{100}, \frac{64}{100}, \frac{73}{100})$（$\sum p = \frac{48}{25} \le 2$）的精确有理排列混合权重，验证全体对称 `1-bit` 调度下逐步与多步 `KL == 0.0, TV == 0.0`；
   - `A2`：在 $n \in \{3, 4, 6, 8, 10\}$ 上精确核验 `B0_FixedSymmetric_1Bit`（秩 $\le 1$）、`B1_TimeVaryingSymmetric_1Bit`（秩 $n-1$）、`B2_TimeVaryingSymmetric_3Level`（$K=3$，满秩 $\binom{n}{2}$ 对称相变）、`KB1_IndependentRandomSign_1Bit`（`1 bit`，满秩 $\binom{n}{2}$）与 `P1_AsymmetricStaggered_1Bit`（`1 bit`，满秩 $\binom{n}{2}$）在有限预算 $T \in \{120, 360, 1080, 3240\}$ 下的算子重构均方误差与旋度恢复率；
   - `A3`：在 $21^3 = 9,261$ 个加权循环锦标赛网格点上与 `1,024` 种端到端编解码策略穷举逐点核对：最优非对称 `1-bit` 部署路由损失恒为 $\Delta_{\mathrm{deploy}} = \min_e q_e(p_e - \frac{1}{2})$，且单侧无限比特 $(\infty, 1\text{ bit})$ 与 $(1\text{ bit}, 1\text{ bit})$ 非对称路由准确率差值在 `9,261/9,261` 点上恒为 `0.000000`。
2. **轨道 B（严格分列的三类实证体制：`Regime N1` 自然人类锦标赛、`Regime N2` 真实 `HelpSteer2` 预训练 Transformer 分布式路由、`Regime C` 受控旋度比例扫描）**：
   - **`Regime N1`（零暴露真实人类成对/全排序锦标赛）**：① `DS-EXT-LMSYS-MTBENCH-HUMAN`（`6` 个大语言模型跨 `80` 道多轮题目的人类成对评判，按 `question_id` 零交集切分，`val = 20` 题）；② `DS-EXT-KAMISHIMA-SUSHI3A`（`5,000` 名受访者对 `10` 种寿司的真实完整偏好排序，按受访者零交集切分，`val = 25` 个不相交 `50` 人评测块）；
   - **`Regime N2`（零暴露 `DS-EXT-NVIDIA-HELPSTEER2-PAIRS` 预训练 Transformer 分布式候选响应路由：`albert/albert-base-v2` 主模型 + `deepset/tinyroberta-squad2` 异构复现，官方 `validation_holdout.parquet` `0` 次打开封存）**：按归一化 `prompt` SHA-256 严格零交集切分（`fit=1,600, cal_a=400, cal_b=400, val=1,200` 对 = `24` 个 `50` 对评测块），仅在 `fit` 上提取冻结 Transformer 池化表征的前 `12` 个正交主轴（`12` 个传递梯度参数 + `66` 个反对称旋度参数），分别评测**真实人类单维有用性**与**真实人类三利益相关方正交多数决**（技术深度 `correctness+complexity`、简洁连贯 `coherence-verbosity`、易懂有用 `helpfulness-complexity`）；
   - **`Regime C`（受控旋度比例交叉扫描 `HelpSteer2_CurlSweep`，单列报告机制判别）**：在同一批 `HelpSteer2` 真实 Transformer 响应表征上扫描旋度能量权重 $\lambda_{\mathrm{curl}} \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$，直接测定 `P1_AsymmetricStaggered_1Bit` 反超 `B0/B1` 与 `KB1_IndependentRandomSign_1Bit` 的临界旋度分界点 $\lambda_{\mathrm{curl}}^\star$。

### 1.3 预注册门禁（`G1–G7`，确认晋级资格严格要求自然人类偏好 `G5` 与 `G6` 同时过线）
- **`G1`（零历史暴露、跨池零交集与留出集零打开封存）**：三套偏好库 `fit / cal_a / cal_b / val / confirm_holdout` 零交集，`validation_holdout.parquet` 与全部确认留出集在 `HoldoutZeroAccessMonitorR26` 下 `0` 次打开；
- **`G2`（`fit-only` 正交降维无泄漏、全部 `1-bit` 编码器熵 `>= 0.15 bits`、同族接收机、全套件 CSV 零 ULP 回读与 `100%` 完整分母双遍重复性）**：编码器无坍缩，全套件 CSV `0 ULP` 回读一致，双遍完整验证集重放 `max_abs_diff == 0`；
- **`G3`（`100%` 正式门禁对比项最低非零差异单元筛查 `>= 8`）**：`G4–G7` 全部 `9` 项正式统计对比键 `100%` 精确匹配且非零差异单元数均 $\ge 8$（闭合 `R25-F15/F24`）；
- **`G4`（反对称旋度机制门禁 `Regime C`）**：在高旋度（$\lambda_{\mathrm{curl}} = 1.0$）`HelpSteer2` 预训练 `ALBERT-base-v2` 分布式 `1-bit` 学习与部署路由上，① `P1_AsymmetricStaggered_1Bit` 部署准确率超越 `B1_TimeVaryingSymmetric_1Bit` $\ge 3.00\text{ pp}$；② `P1_AsymmetricStaggered_1Bit` 部署准确率超越盲评随机符号草图 `KB1_IndependentRandomSign_1Bit` $\ge 1.50\text{ pp}$；③ 学习阶段 `KB1` 重构算子全精度路由准确率超越旋度盲的 `B1` $\ge 2.00\text{ pp}$（均要求 `97.5%` LCB $> 0$，$p \le 0.025$）；
- **`G5`（真实人类锦标赛门禁 `Regime N1`）**：在 `LMSYS MT-Bench Human`（`20` 题）与 `Kamishima Sushi3a`（`25` 块）两套自然人类成对偏好集上，`P1_AsymmetricStaggered_1Bit` 相对 `B1_TimeVaryingSymmetric_1Bit` 的 `1-bit` 部署准确率均提升 $\ge 1.00\text{ pp}$（`97.5%` LCB $> 0$，$p \le 0.025$；若自然人类偏好以传递梯度为主导致净增益 $< 1.00\text{ pp}$，如实判负！）；
- **`G6`（真实 `HelpSteer2` 多维人类评分门禁 `Regime N2`）**：在 `HelpSteer2` 三利益相关方真实人类投票（`ALBERT-base-v2`，`24` 个不相交 prompt 块）上，`P1_AsymmetricStaggered_1Bit` 相对 `B1_TimeVaryingSymmetric_1Bit` 提升 $\ge 1.00\text{ pp}$ 且相对 `KB1_IndependentRandomSign_1Bit` 提升 $\ge 0.50\text{ pp}$（`97.5%` LCB $> 0$，$p \le 0.025$）；
- **`G7`（跨异构 BPE 预训练架构 `TinyRoBERTa` 复现门禁）**：在 `deepset/tinyroberta-squad2` 上同时复现 `G4` 旋度机制优势（$\ge 3.00\text{ pp}$）与 `G6` 自然三利益相关方人类评分优势（$\ge 1.00\text{ pp}$）。

---

## 二、`EXP-R26-02`（`Track N-2` 去重后第二项盲选新题 `R26_BLIND_P2` 第一题，`75/100`）：未知查询时域下预提交受限压缩诱发的信息老化反转、全局联合编码最优定理与接收端本地时钟混杂剥离

### 2.1 会改变去留的科学问题、竞争解释与移除通信约束后的变化
- **一句话科学问题（不含模型名称）**：当传感器在尚不知道接收端未来会询问哪个预测时域的采集时刻，就必须不可逆地将完整的局部物理状态压缩为一个或少数几个比特发送，接收端缓存中的旧数据包为何及在何种动力学条件下会比刚到达的新数据包对当前预测任务更有信息量，而这一现象在真实物理系统中究竟是源于自主欠阻尼相位旋转，还是仅仅源于忽略了接收端免费拥有的本地日历时钟？
- **拿掉通信约束后的变化**：若移除采集时刻的比特率上限（`UB_Uncompressed_FullState`，$B = \infty$，每包传输完整局部马尔可夫物理状态——含位置与瞬时速度），由马尔可夫链的数据处理不等式（Blackwell 序），最新状态包在任何查询时域上恒不劣于（且在有噪声时严格优于）任何历史旧状态包，信息价值随包龄单调递减，所谓“旧包胜新包”恒等消失。
- **两种竞争解释与相反预测**：
  - **解释甲（采集时刻受限预提交压缩在各类周期/耦合真实物理与物联网遥测中普遍制造稳健的单槽旧包优选优势）**：当每包仅允许 `1 bit` 且发送端须优先兼顾主时域 $d_2$ 时，相位旋转使旧包在辅时域 $d_1 = d_2 - \delta$ 上自然对齐目标投影方向；因此无论在人体步态运动学还是智能家居/大气监测物联网遥测中，从双槽缓存中自适应挑选旧包 `P1_PreCommitted_1Bit_CalibratedAgeSelect` 都将普遍击败最新包策略与常规基线。
  - **解释乙（自主欠阻尼临界律 $\rho^\delta > |\cos(\delta\theta_0)|$ 与 `256` 策略联合最优定理精确成立，但昼夜物联网遥测受接收端零比特本地时钟 `KB0` 强力吸收，且双槽联合译码 `KB3` 支配单槽选龄——本轮理论深化 + 盲评第 `4.2` 节核心证伪预测）**：
    1. 在离散交换坐标马尔可夫链（$\varepsilon = 0.1$）上，穷举全部周期 `1-bit` 编码器与双槽选龄策略可严格证明：当 $q = P(d_t=1) < \frac{4}{9}$ 时，全局联合最优系统唯一编码 $M_\tau = U_\tau$ 并在 $d_t=1$ 时严格选取旧包 $M_{t-1}$（$q=\frac{1}{3}$ 时全局最优混合误差 `18.00% < 19.60%` 击败一切不选旧包方案，直接回答盲评联合编码质疑）；在连续二维欠阻尼高斯振子上，精确 Sheppard 反正弦定律给出纯压缩诱发旧包反超新包的充要相界 **$\rho^\delta > |\cos(\delta\theta_0)|$**，且随每包速率增至 $B \ge 2\text{ bits}$ 或采集时已知时域（`KB1_KnownHorizon_1Bit_Fresh`）迅速消失；
    2. 在**相位与 UTC 时钟无关的自主欠阻尼生物力学振荡（`DS-EXT-UCI-MULTIVARIATE-GAIT-760` 跨受试者双侧步态关节角+角速度完整状态）**上，无压缩新包不劣于旧包，而预提交 `1-bit` 旧包大幅反超新包；在**自主过阻尼机器人导航（`DS-EXT-UCI-WALL-ROBOT-194`，$\hat{\rho}_{\mathrm{fit}}^\delta < |\cos(\delta\hat{\theta}_{0,\mathrm{fit}})|$）**上则如理论预判无老化反转；
    3. 关键混杂剥离：在**外源日照锁相的真实物联网遥测（`DS-EXT-UCI-AIR-QUALITY-360` 与 `DS-EXT-UCI-SML2010-274`）**中，若接收端不使用本地时钟，预提交 `1-bit` 旧包看似反超新包 `+20..+30 pp`；但一旦计入接收端免费拥有的**零通信比特本地 UTC 时钟侧信息 `KB0_FreeReceiverWallClock`**，`> 75%` 的表观老化反转立即坍缩消失！同时，既然接收端已缓存 $(M_t, M_{t-\delta})$ 两个槽位，直接对两槽联合译码 `KB3_Joint2SlotCacheDecoder_1Bit`（同等 `1 bit/步` 无线速率与同等 `2` 槽缓存）即可追平或支配单槽选龄 `P1`！

### 2.2 双轨实验设计（四套零历史暴露真实动力学时间序列 + 完整 `2x2` 状态/时域知情拆解 + 速率扫描）
1. **轨道 A（精确有理数全局联合优化与连续欠阻尼相图验证）**：
   - `A1`：在交换坐标马尔可夫链（$\varepsilon = \frac{1}{10}$，$q \in \{\frac{1}{10}, \frac{1}{5}, \frac{1}{3}, \frac{2}{5}, \frac{4}{9}, \frac{1}{2}, \frac{3}{5}, \frac{4}{5}\}$）上用精确 `Fraction` 算术穷举全部 `4,096`（`16x16` 周期 `1-bit` 编码对 $\times 16$ 奇偶时域选龄策略）组合，核验临界点 $q^\star = \frac{4}{9}$ 及 $q < \frac{4}{9}$ 时选旧包的严格全局唯一最优性，并与大样本轨迹蒙特卡洛交叉复核；
   - `A2`：在连续二维欠阻尼振子 $\rho \in \{0.65, 0.80, 0.90, 0.96, 0.99\} \times \delta\theta_0 \in \{0, \frac{\pi}{6}, \frac{\pi}{4}, \frac{\pi}{3}, \frac{\pi}{2}\}$ 与比特预算 $B \in \{1, 2, 3, 4, \infty\}$ 上核验精确 Sheppard 反正弦相界 $\rho^\delta > |\cos(\delta\theta_0)|$ 及 $B \ge 2$ 时的反转消失曲线。
2. **轨道 B（四套零历史暴露真实多传感器动力学基准，严格显式核算无线比特、时钟侧信息、时隙奇偶与缓存槽位）**：
   - ① `DS-EXT-UCI-MULTIVARIATE-GAIT-760`（自主欠阻尼生物力学振子，`10` 名受试者完全不交，`fit=Subj{1,2,3}, cal_a=Subj{4}, cal_b=Subj{5}, val=Subj{6,7,8}` 共 `27` 个不相交步态周期段、`9` 个物理受试者-护具试验簇，`confirm_holdout=Subj{9,10}` 封存；$\hat{\rho}_{\mathrm{fit}}^{25} = 0.8957 > |\cos(25\hat{\theta}_{0,\mathrm{fit}})| = 0.4492$）；
   - ② `DS-EXT-UCI-AIR-QUALITY-360`（外源昼夜锁相道路化学气象监测，`120` 小时净空护城河隔离，`val = 24` 段）；
   - ③ `DS-EXT-UCI-SML2010-274`（外源昼夜锁相智能家居热工监测，`48` 小时净空护城河隔离，`val = 20` 段）；
   - ④ `DS-EXT-UCI-WALL-ROBOT-194`（自主过阻尼 `24` 超声波移动机器人导航，`60` 步净空护城河隔离，`val = 20` 段；$\hat{\rho}_{\mathrm{fit}}^6 = 0.0160 < |\cos(6\hat{\theta}_{0,\mathrm{fit}})| = 0.9663$，预判无反转负对照）。
   - 每套数据同步运行完整 `2x2`（`FullState` 位置+瞬时速度二次相空间状态 vs `PartialState` 仅当前标量快照）$\times$（未知时域预提交 `B0/B1/P1/KB2/KB3` vs 采集已知时域 `KB1_KnownHorizon_1Bit_Fresh`）、接收端免费本地时钟对照（`NoClock` vs `KB0_FreeReceiverWallClock`）及 $B \in \{1, 2, 3, 4, \infty\}$ 速率扫描。

### 2.3 预注册门禁（`G1–G7`）
- **`G1`（零历史暴露、受试者/净空护城河零交集与留出集零触碰）**：四库跨池交集严格为 `0`，`HoldoutZeroAccessMonitorR26` 全程 `0` 违规；
- **`G2`（`fit-only` 收敛、全编码器熵 `>= 0.20 bits`、显式元数据台账完整、全四库 CSV 零 ULP 回读与 `100%` 完整分母双遍重复性）**：全部 `1-bit` 编码器非坍缩，全四库落盘 CSV `0 ULP` 回读一致，完整验证集双遍重放 `max_abs_diff == 0`；
- **`G3`（`100%` 正式门禁对比项最低非零差异段数筛查 `>= 8`）**：`G4–G7` 全部 `8` 项正式统计对比键 `100%` 精确匹配且非零差异段数均 $\ge 8$（闭合 `R25-F15/F24`）；
- **`G4`（自主欠阻尼运动学老化反转与联合收益门禁）**：在无时钟锁相的 `DS-EXT-UCI-MULTIVARIATE-GAIT-760` 完整生物力学状态（`FullState`）上，① 无压缩完整状态新包不劣于旧包（排除非马尔可夫欠观测假象）；② 预提交 `1-bit` 旧包在辅时域 $d_1$ 上准确率超越新包 $\ge 3.00\text{ pp}$（同时要求 `27` 段与 `9` 物理试验簇双 `97.5%` LCB $> 0$，$p \le 0.025$）；③ 校准选龄 `P1_PreCommitted_1Bit_CalibratedAgeSelect` 在混合时域（$q = 0.35$）上超越仅用新包最优 `1-bit` 编码器 `B1_PreCommitted_1Bit_FreshOnly_MixOpt` $\ge 1.50\text{ pp}$（双 LCB $> 0$，$p \le 0.025$）；④ 过阻尼负对照 `Wall-Robot #194` 实测无显著反转（`Stale - Fresh < 2.00 pp`），与 `fit` 相界预判一致；
- **`G5`（昼夜物联网遥测中的零比特本地时钟混杂剥离门禁）**：在 `Air-Quality #360` 与 `SML2010 #274` 上，无时钟接收端下预提交 `1-bit` 旧包在 $d_1$ 上均显著反超新包 $\ge 5.00\text{ pp}$，而一旦引入接收端免费本地 UTC 时钟侧信息 `KB0_FreeReceiverWallClock`，两库上的表观旧包优势被吸收削减比例均 $\ge 75.0\%$（且被吸收量 `NoClock_Reversal - WithClock_Reversal` 的 `97.5%` LCB $> 0$，$p \le 0.025$）；
- **`G6`（跨全部三套振荡套件的免时钟普适反转门禁）**：检验在已赋予接收端免费本地时钟（`WithClock`）的公平条件下，`1-bit` 旧包反超新包 $\ge 2.00\text{ pp}$ 能否在 `Gait #760`、`Air-Quality #360` 与 `SML2010 #274` 全部三套数据集上普适成立（若锁相物联网遥测被 `KB0` 吸收至 $< 2.00\text{ pp}$，`G6` 如实判负以严格收窄结论至非锁相自主欠阻尼系统！）；
- **`G7`（同预算双杀手基线门禁：单槽选龄 `P1` 能否同时击败盲评分时交替编码 `KB2_TimeMultiplexed_Alternating_1Bit` 与双槽联合概率译码 `KB3_Joint2SlotCacheDecoder_1Bit`）**：在 `Multivariate Gait #760` 混合时域上检验：① `P1` 混合 `0/1` 准确率能否超越盲评分时交替编码 `KB2_TimeMultiplexed_Alternating_1Bit` $\ge 0.50\text{ pp}$；② 单槽选龄 `P1` 的恰当概率校准得分（`1 - Brier`）能否超越同双槽缓存联合后验译码 `KB3` $\ge 0.25\text{ pp}$（按 Rao–Blackwell 凸性，若双槽联合后验在概率校准上追平或支配单槽选龄，`G7` 如实判负以区分 `0/1` 硬判决等价区与概率校准双槽优势）。

---

## 三、机器核验可执行常量块（`R26_EXECUTABLE_CONSTANTS_JSON`）

<!-- R26_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R26_01": {
    "experiment_id": "EXP-R26-01",
    "n_grid_track_a_csv": "3,4,6,8,10",
    "learning_budget_T_grid_csv": "120,360,1080,3240",
    "pca_embed_dim_m": 12,
    "curl_sweep_lambdas_csv": "0/1,1/4,1/2,3/4,1/1",
    "helpsteer2_val_blocks": 24,
    "sushi3a_val_blocks": 25,
    "mtbench_val_questions": 20,
    "distributed_learning_rounds_per_suite": 2400,
    "min_encoder_entropy_bits": "3/20",
    "min_discordant_units": 8,
    "min_cyclic_mechanism_gain_sesoi_pp": "3/1",
    "min_cyclic_over_kb1_deploy_gain_pp": "3/2",
    "min_kb1_over_sym_cyclic_learning_gain_pp": "2/1",
    "min_natural_routing_gain_sesoi_pp": "1/1",
    "min_natural_over_kb1_gain_pp": "1/2",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  },
  "EXP_R26_02": {
    "experiment_id": "EXP-R26-02",
    "swapped_markov_eps": "1/10",
    "swapped_markov_q_grid_csv": "1/10,1/5,1/3,2/5,4/9,1/2,3/5,4/5",
    "primary_horizon_d1_weight_q": "7/20",
    "rate_sweep_bits_csv": "1,2,3,4",
    "gait_val_episodes": 27,
    "air_quality_val_episodes": 24,
    "sml2010_val_episodes": 20,
    "wall_robot_val_episodes": 20,
    "min_encoder_entropy_bits": "1/5",
    "min_discordant_episodes": 8,
    "min_autonomous_aoi_reversal_sesoi_pp": "3/1",
    "min_autonomous_mix_gain_sesoi_pp": "3/2",
    "max_overdamped_control_reversal_pp": "2/1",
    "min_raw_diurnal_reversal_pp": "5/1",
    "min_clock_confound_absorption_fraction": "3/4",
    "min_universal_all_suites_clock_immune_sesoi_pp": "2/1",
    "min_single_slot_over_kb2_alt_sesoi_pp": "1/2",
    "min_single_slot_over_joint2slot_brier_pp": "1/4",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R26_EXECUTABLE_CONSTANTS_JSON_END -->
