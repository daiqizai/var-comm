# 第 20 轮阶段 4 事前锁定预注册实验协议（`R20_S4_PREREGISTERED_PROTOCOL.md`）

- **轮次与性质**：第 20 轮（`round20`，开放科研探索第 5 轮 · 第五周期 `R17–R20` 收官轮）
- **查重前阶段 A+B 逐字节恒等 Git 锚定提交**：`f3c38661dd2888d4efa7c3e4cbb1f833c2d80fac`
- **零重叠划分证书**：[R20_split_verification_report.json](../audits/R20_split_verification_report.json)（SHA-256 `1f487ac7acc90b0d169a8571e6d842eabf62bc05cc2122705aad234ddc8f86ca`）
- **第 18–19 轮阶段 5 审计整改硬性执行条款（全面闭合 `R19-F01..F38`）**：
  1. **五态条件桶安全解码与完整分支留痕（闭合 `R19-F01 [S0]`, `R19-F02 [S0]`, `R19-F30 [S2]`）**：所有按离散码字/区间切片的条件频率与多数类解码统一调用 `safe_conditional_bucket_summary_r20`，严格区分 `empty_fallback`、`pure_negative`、`pure_positive`、`single_counterexample` 与 `mixed_empirical` 五种分支（非空纯负类桶永远输出 `0` 而绝不回退至全局正类多数），并将各桶正负样本数与分支标签完整归档于 `frozen_params_dev.json`。
  2. **带约束校准零可行硬阻断（闭合 `R19-F03 [S1]`, `R19-F04 [S1]`）**：所有受预测损失容忍度约束的校准搜索统一调用 `select_constrained_cal_candidate_r20`；若 `0` 个候选满足容忍上限，显式标记 `CAL_INFEASIBLE` 并令前置门禁 `G2` 直接失败（严禁静默回退至默认初值继续宣称兼容）。
  3. **对称折外估计、统一非零差异容差与真实破坏性因果擦除（闭合 `R19-F09, F21, F33`）**：交叉拟合对比严格采用同折对称折外口径；非零差异统计单位计数与符号翻转检验统一采用 `DISCORDANT_ZERO_TOL_R20 = 1e-12`；因果隔离断言对真实测试标签翻转与禁止访问的对端特征清零执行实时破坏性反事实核验，且 `HoldoutZeroAccessMonitorR20` 严格在退出 `/proc/self/fd` 扫描后导出持久化记录。

---

## 一、`EXP-R20-01`（盲选 `P-1`：预测最优分布式询问配对 vs 近端因果效应可识别性与协议日志方差律）

1. **核心科学问题与竞争解释**：
   - *解释甲（有限量化测量误差，或确定性周期稀疏交叉询问 `KB1` 已在零动态头部开销下充分恢复因果识别）*：两个分布式终端各发 `1 bit` 时的因果效应估计误差主要来自三值代理特征本身的粗量化损耗而非预测配对零空间；或者即便预测最优配对存在秩亏损，盲评提出的**零动态头部确定性周期稀疏交叉询问 `KB1_DeterministicSparseCross`** 在不增加任何协议标志比特的前提下已能匹配甚至超越动态随机交叉配对 `P1_AdaptiveDynamicCross_FullLog`。
   - *解释乙（预测驱动配对内生消灭跨源因果方向 + 协议状态日志可追溯方差支配识别率）*：保持两终端各自的 `1-bit` 询问集合与 $(1/3,1/3,1/3)$ 均衡边际频率完全不变，最小化结果预测 Brier 风险会内生锁定同类对角配对，精确消除近端因果桥逆算子所需的非对角联合自由度；掺入小比例交叉询问（`cal` 预测 Brier 退化 $\le 0.0020$）可在完整逐时隙日志下显著恢复干预效应估计，而在**完全相同的已发送 2-bit 消息流**上抹去逐时隙配对日志（仅保留平均交换率 $q^\star$）会再次摧毁因果恢复，且动态随机配对在计入同步/标志成本后仍能击败确定性周期时间表 `KB1`。
2. **三轨道实验与盲评反方定理 / 杀手基线矩阵**：
   - **轨道 A（精确有理数双族定理、二部图不可见自由度与日志方差律 $nV$ 验证）**：
     - 精确有理数（`Fraction`）核验三状态反例（$t=\pm 1/24$）：验证 $Q_a, H_a, B-H_a > 0$、相反真实因果效应 $\tau_\pm = \pm \frac{2}{325}$、全部 `6` 种均衡排列中对角配对严格预测最优（$L_{\mathrm{diag}} \approx 0.2493964335$，交换税 $\Delta L = 9.0742790\times 10^{-6} q$）且两世界观测分布 `TV == 0`；
     - 精确核验盲评两项理论推进：① 固定扰动 $C$ 在 $q=0.1$ 仅平均日志下仍留有单步 `KL = 2.5522e-5 > 0`，而协议自适应扰动 $D_q$ 及**盲评 $q=1/2$ 非退化修复族 $(R_0', F_1')$**（$\tau'(\pm 1/24, 1/2) = \mp 1/800 \ne 0$）在仅平均日志下精确实现 **`KL == 0.0`**、粗两组日志 $O(q^2)$、完整日志 $O(q)$；② 精确有理高斯消元验证 $k\in\{3,4,8,16\}$ 均衡排列配对的不可见联合自由度恒等于二部图循环空间维数 **$(k-1)^2 - k = k^2 - 3k + 1 \in \{1, 5, 41, 209\}$**；
     - 在非退化修复族上对同一批实际发送的 `2-bit` 比特流（$n\in\{4000, 16000, 64000\}, q\in\{0.05, 0.10, 0.20\}$，每格 `400` 次独立试验）同时构造 `FullLog`（$V=q(1-q)$）、`CoarseGroupLog`（$V=q^2$）与 `MeanOnlyLog`（$V=0$），检验经验均方误差与 $1/(nV)$ 标度律及 `MeanOnlyLog` 常数下界。
   - **轨道 B1（主实证随机试验 `DS-EXT-UCI-ACTG175-890`：`2,139` 名独立 HIV 临床试验受试者，`fit=539`, `cal=400`, `val=800` 人含 `20` 个 `40` 人独立试验队列）** & **轨道 B2（大规模行为随机试验 `DS-EXT-HILLSTROM-RCT`：`42,613` 名独立随机化客户，`fit=10,613`, `cal=8,000`, `val=16,000` 人含 `32` 个 `500` 人独立客户队列）**：
     - **零泄漏两终端三值代理提取与半合成选择性混杂观测基准（严格遵循 `P-1` 第七节实验四）**：
       - 仅在 `fit` 上用两终端各自的干预前基线特征（`ACTG175`：终端 1 流式免疫 `cd40, cd80` vs 终端 2 临床病史 `age, wtkg, karnof, preanti, symptom, z30, str2`；`Hillstrom`：终端 1 交易 RFM `recency, history, newbie` vs 终端 2 渠道画像 `mens, womens, zip_code, channel`）分别拟合对称折外基线结果倾向分数并按 `fit` 三分位点冻结为三值代理 $Z_i, W_i \in \{0, 1, 2\}$。
       - 依据 `fit` 真实随机试验个体记录估计的条件概率核与未观测严重度潜变量 $U\in\{0,1,2\}$（控制干预倾向 $\Pr(A_{\mathrm{obs}}=1\mid U)$ 制造真实临床/营销中“重症患者或高活跃客户更易接受干预”的选择性混杂偏倚，同时每个 `val` 队列保留其真实随机试验基准效应与精确近端结构真值 $\tau_{\mathrm{true}}^{(c)}$），所有通信方案在每名个体上严格发送 **`2.0 bits` 前向回答**（终端 1 发 $M_Z=\mathbf{1}\{Z=i_t\}$，终端 2 发 $M_W=\mathbf{1}\{W=j_t\}$，且两终端在每个协议下的三类别询问边际频率均严格为 $(1/3, 1/3, 1/3)$）：
         1. `B0_PredOpt_BalancedPerm`（`2.0 bits` 前向，`0` 动态标志位）：从全部 `6` 种均衡排列中由 `fit` 选出的最小预测 Brier 风险排列 + 边缘与对角最小范数矩阵补全近端桥估计；
         2. **`KB1_DeterministicSparseCross`（`2.0 bits` 前向，`0` 动态标志位——盲评头号杀手基线）**：确定性周期时隙表在 `1 - q*` 比例时隙运行 `B0`、在 `q*` 比例时隙（由 `cal` 从 `{0.05, 0.10, 0.15, 0.20, 0.30}` 中满足预测 Brier 退化 `<= 0.0020` 且因果误差最小选定，硬校验 `calibration_feasible == True`）运行交叉排列，直接线性恢复 $3\times 3$ 联合概率矩阵并代入同一 `cal` 正则化近端桥公式估计干预效应；
         3. `P1_DynamicStochasticCross_FullLog`（`2.0 bits` 前向回答；若无共享种子需 `h_2(q*)` 动态日志开销，单独核算）：以相同比例 `q*` 独立随机触发交叉询问并向分析端提供完整逐样本配对记录 $L_t$；
         4. `C1_SameBits_MeanLogOnly`（**与 `P1` 逐比特 `100%` 相同的实际传输内容**，但分析端仅获知平均交换率 `q*` 与首端询问类别，$V=0$）；
         5. `C2_SameBits_CoarseGroupLog`（**与 `P1` 逐比特 `100%` 相同的实际传输内容**，前半段 `0` 交换、后半段 `2q*` 交换且仅保留分组标签，$V=(q^\star)^2$）；
         6. `C3_Uniform9Pair_FullLog`（`2.0 bits` 前向，均匀独立随机询问 $1/9$，测量完全放弃预测配对优化的预测精度损失）与 `UB_Uncompressed_3x3`（`3.170 bits` 无压缩完整 $(Z,W)$ 基准）。
3. **预注册门禁（`G1..G7`，按独立试验队列聚类［`ACTG175` `N=20` 队列精确 $2^{20}$ 符号翻转；`Hillstrom` `N=32` 队列精确 $2^{32}$ 符号翻转］，全部通过方可申请解封确认集）**：
   - `G1`（零重叠与零确认集触碰）：两套随机试验跨四划分个体 ID 交集全为 `0`，确认集特征解析行数为 `0`，且 `HoldoutZeroAccessMonitorR20` 退出后零违规；
   - `G2`（非坍缩、带约束校准可行性与 `100%` 全样本重复性）：两数据集 `cal` 上完整 $(Z,W)$ 近端因果估计误差显著低于未调整混杂均值差，`select_constrained_cal_candidate_r20` 均满足 `calibration_feasible == True`（至少 1 个候选满足预测 Brier 退化 $\le 0.0020$），且 `val` 双次独立推理不一致率为 `0.0`；
   - `G3`（最低队列统计功效）：`ACTG175 val` `20` 个独立队列上非零差异队列数 $\ge 14$，且 `Hillstrom val` `32` 个独立队列上非零差异队列数 $\ge 20$；
   - `G4`（相对预测最优均衡配对 `B0` 恢复因果效应识别且预测退化受控）：在 `ACTG175 val`（`20` 队列）上，`P1_DynamicStochasticCross_FullLog` 相对 `B0_PredOpt_BalancedPerm` 的因果效应绝对误差 $|\hat{\tau}-\tau_{\mathrm{true}}|$ 降低至少 `2.00 pp`（`1/50`），单侧 97.5% LCB $>0$、精确 $2^{20}$ 单侧符号翻转 $p\le 0.025$，且 `val` 预测 Brier 损失增加 $\le 0.0020$；
   - `G5`（同传输比特流下完整协议日志显著击败仅平均日志 `C1`）：在 `ACTG175 val` 同一批传输比特上，`P1_DynamicStochasticCross_FullLog` 相对 `C1_SameBits_MeanLogOnly` 的因果效应绝对误差降低至少 `1.50 pp`（`3/200`），单侧 97.5% LCB $>0$ 且精确 $2^{20}$ 单侧 $p\le 0.025$；
   - `G6`（击败盲评零动态头部确定性稀疏交叉询问杀手基线 `KB1_DeterministicSparseCross`）：在 `ACTG175 val` 上，`P1_DynamicStochasticCross_FullLog` 相对零动态头部 `KB1_DeterministicSparseCross` 的因果效应绝对误差再降低至少 `1.00 pp`（`1/100`），单侧 97.5% LCB $>0$ 且精确 $2^{20}$ 单侧 $p\le 0.025$（**若零动态头部 `KB1` 达到与 `P1` 相当或更低的因果误差，则诚实判定确定性周期稀疏交叉时隙表已足以在不增加任何动态协议标志开销下解决该识别障碍，拒绝解封确认集！**）；
   - `G7`（大规模行为随机试验 `Hillstrom` 跨领域复现）：在 `Hillstrom val`（`32` 个 `500` 人独立客户队列）上，`P1` 相对 `B0` 与 `C1` 的因果绝对误差降低均满足单侧 97.5% LCB $>0$（精确 $2^{32}$ 单侧 $p\le 0.025$），且相对 `KB1` 亦满足单侧 97.5% LCB $>0$。

---

## 二、`EXP-R20-02`（盲选 `P-2`：整条单阶段任务率失真曲线恒等下的渐进逐次精化代价与真实后验三路分解）

1. **核心科学问题与竞争解释**：
   - *解释甲（真实视觉与人类感知中的次优混淆天然成对嵌套 $\theta\approx 0$，渐进损失主要来自前缀网络训练次优或仅需编码最终最优类别 `KB2`）*：尽管人工构造的 $\theta=1/2$ 四分类信源存在严格 `4.17 pp` 有限码长损失与全内部工作点不可精化定理，但在真实自然图像的人类感知分布（`CIFAR-10H`）与深度视觉网络软后验（`ImageNet-16H` 5 种架构）中，次优候选往往集中在固定语义近邻对（如 `cat <-> dog`、`deer <-> horse`），使全局最优渐进树 `P2_GlobalPosteriorTree_4096` 相对独立单阶段编码的结构损失 $G_{\mathrm{struct}} < 0.50\text{ pp}$，或盲评提出的**仅编码最终最优类别 `24` 种叶排列杀手基线 `KB2_Top1LabelPerm_24`** 已逼近全局最优树（差值 $<0.50\text{ pp}$），实际神经渐进编码器的损失主要来自随机前缀截断训练 $G_{\mathrm{learn}}$。
   - *解释乙（真实人类与深度模型后验普遍存在跨簇次优交叉 $\theta>0$，产生显著不可消除的渐进通信结构代价且保留次优类别身份严格优于 `KB2`）*：在经过双半选票独立拆分消除有限样本插件偏差的 `CIFAR-10H` 及跨底图相位噪声 `ImageNet-16H` 上，即便使用全局穷举全部 `4,096` 种两阶段解码表的最优渐进量化器，仍存在 $\ge 0.50\text{ pp}$ 的不可消除结构损失 $G_{\mathrm{struct}}$（并在增加第 3 比特解除叶分支冲突后消失 $\ge 80\%$），同时利用次优候选概率的 `P2_GlobalPosteriorTree_4096` 以 $\ge 0.50\text{ pp}$ 显著击败仅编码最终类别的 `KB2_Top1LabelPerm_24`，且校准集条件互信息诊断量 $I_{\mathrm{cal}}(X;A^\star\mid B)$ 能跨模型与噪声条件准确预测测试集结构损失。
2. **三轨道实验与盲评内部工作点不可精化定理 / 杀手基线矩阵**：
   - **轨道 A（`4,096` 树全局枚举、Blahut–Arimoto 额外码率与盲评全内部工作点随机降级 LP 定理验证）**：
     - 在 $17\times 5 = 85$ 组 $(\theta,\lambda)$ 参数上全局穷举全部 $4^6=4,096$ 种两阶段解码表，验证 $A_1^\star=1/4, A_2^\star=1/2, A_3^\star=7/12, A_4^\star=2/3$ 与 $\theta$ 无关，且渐进损失与闭式公式 $G(\theta,\lambda)=\frac{\min(\theta,1-\theta)}{6}\min(\lambda,1-\lambda)$（中心点 `1/24 = 4.1667 pp`）偏差 $\le 10^{-15}$；
     - 运行高精度 Blahut–Arimoto 核验单阶段连续率失真曲线与 $\theta$ 无关、额外码率 $\Delta R(\theta)=\frac{2}{7}[h_2(1/4+\theta/2)-h_2(1/4)]$（`0.05392054 bits/sample`）及最小兼容首阶段码率 $R_{1,\mathrm{comp}}=0.6278677481\text{ bits/sample}$（$s^4-4s-3=0$）；
     - **精确线性规划验证盲评第 3.4 节强化定理**：对 $\theta\in\{0, 0.1, 0.25, 0.5, 0.75, 0.9, 1\}$ 与 `6` 组内部工作点对 $1<t_1<t_2<\infty$，采用 HiGHS 精确单纯形求解随机降级矩阵可行性残差 $\min_{K\ge 0, K\mathbf{1}=\mathbf{1}}\|Q_{t_1} - Q_{t_2}K\|_1$，验证 $\theta\in\{0,1\}$ 时残差精确为 `0`（`<=1e-14`），而全部 `30` 组内部参数 $(\theta\in(0,1), t_1<t_2)$ 均严格不可精确随机降级！
   - **轨道 B1（`DS-EXT-CIFAR10H-HUMAN` 双半选票无偏人类感知分布：主集 `mammal4 = {cat, deer, dog, horse}` `fit=1,200`, `cal=800`, `val=1,200` 张唯一原图 + 伴随集 `vehicle4 = {airplane, automobile, ship, truck}` `val=1,200` 张唯一原图）** & **轨道 B2（`DS-EXT-IMAGENET16H-OSF` 跨底图 5 种深度网络与人类相位噪声基准：`animal4` + `vehicle4` 共 `val=180` 张未见底图 / `720` 张测试图，涵盖 `ResNet-152` 主表示及 `VGG-19, DenseNet-161, GoogLeNet, AlexNet`）**：
     - **双半选票零插件偏差机制（`CIFAR-10H`）**：发送端编码器仅观测 `Ballot A` 人类半选票经验后验 $\hat{\eta}^{(A)}(X_i)$，主评价指标在**独立留出的人类半选票 `Ballot B`** 上计算精确期望分类正确率 $\sum_{y=0}^3 \eta_y^{(B)}(X_i)\mathbf{1}\{\hat{y}=y\}$（同时单独列出相对于官方单一黄金标签 $Y_{\mathrm{gold},i}$ 的分类准确率，严格区分人类歧义任务与单一标签任务！）。
     - 在主停止概率 $\lambda = 1/2$（期望前向有效载荷恒为 **`1.50 bits/图`**，另附 $\lambda\in\{0, 0.25, 0.50, 0.75, 1\}$ 全曲线）上，仅用 `fit+cal` 锁定全部码表与网络参数后在 `val` 上一次性配对评测 6 种方案，完成精确三路分解 $U_{\mathrm{sep}} - U_{\mathrm{neural}} = G_{\mathrm{struct}} + G_{\mathrm{learn}}$：
       1. `UB_Separate_1Bit_2Bit`：独立优化的 `1-bit` 单阶段码表与 `2-bit` 单阶段码表加权准确率（提前已知最终预算基准）；
       2. `P2_GlobalPosteriorTree_4096`（`1.50 bits` 前向，`0` 反馈）：遍历全部 $4^6=4,096$ 种两阶段解码表选出的全局最优后验决策树量化器（定义真实通信结构损失 $G_{\mathrm{struct}} = U_{\mathrm{UB\_Separate}} - U_{\mathrm{P2\_Global4096}}$）；
       3. **`KB2_Top1LabelPerm_24`（`1.50 bits` 前向——盲评头号工程杀手基线）**：完全丢弃次优候选概率，仅将最终最优类别 $B(X)=\arg\max_y \hat{\eta}_y(X)$ 按 `fit+cal` 最优叶节点排列（穷举全部 $4!=24$ 种排列及最优 `1-bit` 前缀解码标签）编码（定义次优候选身份渐进增益 $\Delta_{\mathrm{runnerup}} = U_{\mathrm{P2\_Global4096}} - U_{\mathrm{KB2\_Top1Perm24}}$）；
       4. `C1_Stage1Greedy_FixedPrefix`（`1.50 bits` 前向）：首比特强制锁定单阶段 `1-bit` 最优输出对，仅优化第二比特 `256` 种叶表（测量死保首阶段最优所牺牲的终态准确率）；
       5. `C2_LearnedNeural_PrefixDropout`（`1.50 bits` 前向）：仅在 `fit` 上采用多起点随机前缀掩码（$\lambda=1/2$，直通二值瓶颈 `4 -> 16 -> 2`）端到端训练的渐进神经编码器与双阶段解码头（定义神经学习与前缀优化损失 $G_{\mathrm{learn}} = U_{\mathrm{P2\_Global4096}} - U_{\mathrm{C2\_LearnedNeural}}$）；
       6. `UB_3Bit_BranchRelief`（期望前向 `2.00 bits`）：首阶段 `1 bit` + 补充阶段 `2 bits`（每个前缀下容纳全部 4 个最终类别，验证解除分支冲突后的恢复率）。
3. **预注册门禁（`G1..G7`，`CIFAR-10H` 按唯一测试图像聚类［`N=1,200`］、`ImageNet-16H` 按唯一未见底图 `base_image_name` 聚类［`N=180`］，全部通过方可申请解封确认集）**：
   - `G1`（零底图重叠与零确认集触碰）：`CIFAR-10H` 与 `ImageNet-16H`（含跨 4 档噪声级同一底图）跨四划分 ID 交集严格为 `0`，确认集导出票数/概率行数为 `0`，且 `HoldoutZeroAccessMonitorR20` 退出后零违规；
   - `G2`（双数据集非坍缩与 `100%` 全样本重复性）：`CIFAR-10H mammal4` 与 `ImageNet-16H ResNet-152` 在 `cal` 上的完整两比特准确率均超出 `25.0%` 均匀基率至少 `25.0 pp`（`1/4`，数学上限 `75.0 pp` 可达），且 `val` 全样本双次推理不一致率为 `0.0`；
   - `G3`（最低非零差异样本功效）：`CIFAR-10H mammal4 val`（`1,200` 图）上非零差异照片数 $\ge 25$，且 `ImageNet-16H ResNet-152 val`（`180` 张未见底图）上非零差异底图数 $\ge 15$；
   - `G4`（双半选票无偏人类感知分布上存在实质性不可精化结构代价，且 `3-bit` 分支扩容消除该代价）：在 `CIFAR-10H mammal4 val`（`1,200` 图，独立留出 `Ballot B` 评测，$\lambda=1/2$）上，真实结构损失 $G_{\mathrm{struct}} = U_{\mathrm{UB\_Separate}} - U_{\mathrm{P2\_Global4096}} \ge 0.50\text{ pp}$（`1/200`，与提案原文预注册阈值一致），单侧 97.5% LCB $>0$、单侧符号翻转 $p\le 0.025$，且 `UB_3Bit_BranchRelief` 消除至少 `80%` 的 $G_{\mathrm{struct}}$；
   - `G5`（次优候选身份编码击败盲评仅传最终类别 `24` 排列杀手基线 `KB2`）：在 `CIFAR-10H mammal4 val`（留出 `Ballot B`，$\lambda=1/2$）上，`P2_GlobalPosteriorTree_4096` 相对 `KB2_Top1LabelPerm_24` 平均准确率提升 $\Delta_{\mathrm{runnerup}} \ge 0.50\text{ pp}$（`1/200`），单侧 97.5% LCB $>0$ 且单侧 $p\le 0.025$；
   - `G6`（`ImageNet-16H` 未见底图与深度分类器后验跨库复现）：在 `ImageNet-16H val`（`180` 张未见底图，`ResNet-152` 主软后验，$\lambda=1/2$）上，$G_{\mathrm{struct}} \ge 0.50\text{ pp}$（单侧 97.5% LCB $>0$，$p\le 0.025$）且 `P2_GlobalPosteriorTree_4096 - KB2_Top1LabelPerm_24 >= 0.50 pp`（单侧 97.5% LCB $>0$，$p\le 0.025$）；
   - `G7`（跨 `12` 个数据域-模型架构组合的事前可预测性）：跨 `12` 个独立评估套件（`CIFAR-10H mammal4/vehicle4` + `ImageNet-16H` 5 种深度网络 $\times 2$ 四分类簇），仅由 `fit+cal` 计算的条件互信息诊断量 $I_{\mathrm{cal}}(X;A^\star\mid B)$ 与未见 `val` 实测结构损失 $G_{\mathrm{struct, val}}$ 的 Spearman 秩相关系数 $\rho_s \ge 0.60$（`3/5`）。

<!-- R20_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP-R20-01": {
    "experiment_id": "EXP-R20-01",
    "proxy_cardinality_k": 3,
    "per_terminal_bits": 1,
    "total_forward_bits": 2,
    "num_balanced_permutations": 6,
    "num_total_query_pairs": 9,
    "max_cal_brier_degradation_tol": "1/500",
    "actg175_val_patients": 800,
    "actg175_val_cohorts": 20,
    "hillstrom_val_customers": 16000,
    "hillstrom_val_cohorts": 32,
    "min_discordant_cohorts_actg": 14,
    "min_discordant_cohorts_hill": 20,
    "min_ate_err_reduction_vs_b0": "1/50",
    "min_ate_err_reduction_vs_meanlog": "3/200",
    "min_ate_err_reduction_vs_kb1": "1/100",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  },
  "EXP-R20-02": {
    "experiment_id": "EXP-R20-02",
    "num_classes_k": 4,
    "stage1_bits": 1,
    "stage2_total_bits": 2,
    "branch_relief_total_bits": 3,
    "num_exhaustive_2bit_trees": 4096,
    "num_top1_permutations": 24,
    "primary_stop_prob_lambda": "1/2",
    "cifar10h_val_images": 1200,
    "imagenet16h_val_base_photos": 180,
    "min_excess_over_baserate": "1/4",
    "min_discordant_cifar10h": 25,
    "min_discordant_imagenet16h": 15,
    "min_structural_gap_sesoi": "1/200",
    "min_runnerup_gain_over_kb2": "1/200",
    "min_branch_relief_recovery_frac": "4/5",
    "min_spearman_diag_corr": "3/5",
    "neural_hidden_dim": 16,
    "neural_restarts": 4,
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R20_EXECUTABLE_CONSTANTS_JSON_END -->
