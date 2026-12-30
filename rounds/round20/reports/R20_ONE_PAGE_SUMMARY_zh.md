# 第 20 轮（开放科研探索第 5 轮 · 第五周期 `R17–R20` 收官轮）一页中文组会总结报告（`R20_ONE_PAGE_SUMMARY_zh.md`）

- **实例与分支**：实例 A ｜ `var-comm-sci-explore` ｜ 分支 `explore/semcom-scientific-loop-20261227`
- **关键提交锚点**：第 19 轮发布基线 `54a9e2c5120762e4c19de802f3146060439b605a` $\to$ 查重前阶段 A+B 五份原稿逐字节恒等盲选锚定 `f3c38661dd2888d4efa7c3e4cbb1f833c2d80fac`（`167,469` 字节、`320/320` 位 SHA-256 零附加字节恒等，盲评原稿本身 `0` 处改动）$\to$ 阶段 4 事前单次纯净锁仓 `76220c2c72c0c3fdfd30b577ed4e63c7019d5a5a`（运行全过程 6 份受控源码与协议 `0` 字节改动）
- **独立审计与确认集裁决**：阶段 5 只读 `xhigh` 法医终审（[R20_S5_independent_audit_dev.md](../confirmation/R20_S5_independent_audit_dev.md)，`2,770` 行，**`0` 项 `S0` 软件数值伪影**，独立重算两实验全部 `10` 份 CSV 共 **`2,798` 行 / `44,313` 个单元格最大浮点误差 `0 ULP`**，为 `42/42` 个随机降级线性规划补齐**精确有理数原始—对偶最优证书**，同时登记 `19` 项 `S1` 与 `19` 项 `S2–S3` 机制/归因边界 `R20-F01..F38`）签发 **`0 / 2` 解封授权**——本轮四份确认留出集（`actg175_890`、`hillstrom_rct`、`cifar10h_human`、`imagenet16h_osf`）全部维持 **`100% SEALED_NOT_RUN`**。
- **本轮与累计资源消耗**：本轮 GPU 耗时 **`0.000` GPU 小时**（纯 CPU 精确有理数线性代数、`4,096` 树穷举、HiGHS 单纯形线性规划与四套公开数据配对检验）；6.0 GPU 小时滚动窗口累计消耗维持 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**）。

---

## 一、科学故事诊断（中文规范结构）

### 最强故事
在受限语义通信中，**分布式终端面向即时预测风险的编码配对**与**单终端整条单阶段任务率失真曲线恒等下的跨码率逐次精化**，在数学上均存在此前未被文献揭示的**精确零空间/内部工作点断裂定理**；但当把这两条漂亮的信息论机制放到精心设计的**零动态头部周期时间表（`KB1`）**、**零次优概率的最终类别叶排列基线（`KB2`）**以及独立只读法医反事实审查面前时，工程结论得到了极清晰的收窄与划界：**第一**，在两个分布式终端各发 `1 bit` 且单终端三类别询问频率严格均衡为 $(1/3,1/3,1/3)$ 的近端因果推断（`EXP-R20-01`）中，精确有理数证明最小化预测 Brier 风险会内生锁定同类对角配对（交换税仅 $\frac{5042329}{555672686625}q \approx 9.07\times 10^{-6}q$），精确消灭二部图循环空间的 **$(k-1)^2-k = k^2-3k+1 \in \{1,5,41,209\}$** 个联合自由度，使两个干预效应相反的世界（$\tau_\pm = \pm\frac{2}{325}$）产生 `TV == 0` 的恒等接收记录，且盲评构造的 $q=1/2$ 非退化修复族 $(R_0', F_1')$（$\tau'=\mp\frac{1}{800}\ne 0$）在同传输比特下实现仅平均日志 `KL == 0`、粗分组日志 $O(q^2)$ 与完整逐时隙日志 $O(q)$ 的严格分离；在锚定于 `Hillstrom` 随机试验（`val=32` 个 `500` 人队列）的半合成混杂流上，虽然完整日志 `P1` 相对 `B0`（`5.98 -> 2.57 pp`, $p=6.95\times 10^{-5}$）及**逐比特 `100%` 相同的仅平均日志 `C1`**（`5.81 -> 2.57 pp`, $p=8.03\times 10^{-5}$）大幅压低了最小范数桥估计误差，但**盲评零动态头部确定性周期稀疏交叉询问 `KB1`（`3.07 pp`）与确定性循环九配对 `C3`（`2.51 pp`）无需任何动态标志开销即已恢复满秩观测**（`P1 vs KB1` 差值仅 `+0.51 pp`, $p=0.1849$），且阶段 5 法医审计明确指出该半合成核未接入第二终端真实协变量 $W$、全部 `52/52` 队列 $\tau_{\mathrm{true}}>0$ 且 `ACTG 175` 校准集 `G2` 精确检验未达显著（$p=27/256=0.1055$）。**第二**，在单一固定分类任务的渐进传输（`EXP-R20-02`）中，我们对全部 `4,096` 棵两阶段树与 `42` 个随机降级线性规划给出精确有理数原始—对偶证书，严格证明当两个四分类信源在所有有限消息数 $A_1^\star..A_4^\star$ 及整条连续香农单阶段率失真曲线 $R(D)$ 上逐点恒等时，只要次优候选存在跨簇交叉 $0<\theta<1$，**任意两个不同有限非零工作点 $1<t_1<t_2<\infty$ 均严格不可精确随机降级**（内部最小 $L_1$ 残差精确为 `4/575`，有限码长峰值损失 `1/24 = 4.17 pp`）；然而在 `51.1` 万次人类感知判断 `CIFAR-10H` 的双半选票消偏评测（`mammal4` 与 `vehicle4` 各 `val=1,200` 张原图）上，自然语义四分类后验高度集中（最大类平均概率 `95.96% / 97.49%`）且混淆成对嵌套，使真实结构损失虽然统计为正（`+0.0705 pp`, 精确离散单侧 $p=0.01149$），幅度却比理论最坏界小 `60` 倍（`< 0.50 pp`），**完全丢弃次优候选概率的 `24` 种叶排列杀手基线 `KB2` 在 `1,200` 张图中有 `1,199`（主集）与 `1,200`（伴随集）张与 `4,096` 全局后验树 `P2` 给出完全一致效用**；而在 `ImageNet-16H` 5 种深度网络相位噪声基准上，阶段 5 三组内存反事实彻底澄清：归档黄金标签口径下的微弱负 $G_{\mathrm{struct}}$ 与负 $G_{\mathrm{learn}}$ 源于“未校准发送端后验选叶 vs 单热真标签计分”的目标错配——一旦将发送、选码与评分统一校准至同一温度分布，全部 `10/10` 个套件的 $G_{\mathrm{struct}}$、$G_{\mathrm{runnerup}}$ 与冻结神经 $G_{\mathrm{learn}}$ 全部转正，但 `ResNet-152` 真实结构代价（`+0.447 pp`）与次优候选增益（`+0.161 pp`）依然低于 `0.50 pp` 工程门槛。

### 这个故事为什么成立
- **关键矛盾**：学界普遍默认“每个分布式终端均衡覆盖全部局部状态且联合预测最优，历史日志就足以回答干预问题”以及“整条单阶段任务率失真曲线相同就具有相同的渐进可精化性”。本轮先用无可辩驳的有理数与原始—对偶证书推翻了这两条理论直觉，再用零开销杀手基线（`KB1` 周期交叉表、`KB2` 顶类叶排列）和双半选票/反事实审计诚实划定了它们在真实数据中的工程效应边界。
- **改变判断的证据**：① 第 19 轮沉淀的五态条件桶与校准硬阻断防呆在本轮经 `44,313` 格独立复算实现 **`0` 项 `S0` 缺陷**；② `CIFAR-10H` 双半选票将自评插件乐观偏差砍半（`0.171 -> 0.071 pp`）并证明 `1,199/1,200` 张自然照片无需编码次优候选身份；③ 阶段 5 对 `ImageNet-16H` 的温度一致化反事实把 `10/10` 个套件从“表观负结构损失”干净还原为“全正但 `<0.50 pp` 的温和结构代价”，对 `EXP-R20-01` 的强制对角与 $W$ 置零测试则精准剥离了半合成生成核与真实双终端外部有效性的界限。
- **受众价值**：理论信息论与因果推断读者可直接采纳 **6 项 A 级零近似定理**（二部图循环零空间 $k^2-3k+1$、修复族日志方差分离、恒等单阶段 $R(D)$ 下全内部工作点不可精化定理）；系统与机器学习读者则获得两条极简零开销工程准则——分布式询问用**确定性周期稀疏交叉表 `KB1`** 破除秩亏损，常规四分类渐进量化直接用 **`24` 排列顶类映射 `KB2`** 并把优化算力集中于消除前缀网络训练损失。

### 故事主线
1. **查重前零背景盲选与盲评锚定**：四间禁用本地 Shell 的 `xhigh` 盲选室独立提出 `P-1..P-4`，经 `0%` 本地资产权重盲评初排（`P-1 [90.60] > P-2 [90.05] > P-4 [89.75] > P-3 [84.70]`）并推导出非退化修复族与全内部工作点不可精化定理后，`167,469` 字节原稿零修改锚定于 `f3c38661dd2888d4efa7c3e4cbb1f833c2d80fac`。
2. **精确理论突破一（预测最优配对的因果零空间与日志方差律）**：有理数证明三状态预测最优对角配对使 $\tau_\pm = \pm 2/325$ 两世界 `TV == 0`，一般 $k$ 态均衡配对消灭 $k^2-3k+1$ 个二部图循环自由度，修复族 $(R_0', F_1')$ 在 $q=1/2$ 保持 $\tau'=\mp 1/800\ne 0$ 且仅平均日志单时隙 `KL == 0`。
3. **精确理论突破二（整条单阶段 $R(D)$ 恒等下的全内部工作点不可精化定理）**：`4,096` 树穷举与 `42/42` 个有理数原始—对偶 LP 证书证明单阶段 $R(D)$ 与 $\theta$ 无关，但一切 $0<\theta<1$ 与 $1<t_1<t_2<\infty$ 均严格违反马尔可夫随机降级（最小残差 `4/575`）。
4. **四套公开数据与两大杀手基线正面对决**：`Hillstrom` 半合成流上同传输比特呈现 `Full (2.57) < Coarse (4.85) < MeanOnly (5.81 pp)`，但零动态头部 `KB1`（`3.07 pp`）与循环表 `C3`（`2.51 pp`）已消除动态标志需求；`CIFAR-10H` 双半选票上 $G_{\mathrm{struct}} = +0.071 / +0.109\text{ pp} < 0.50\text{ pp}$，`KB2` 完全追平 `P2`。
5. **独立法医审计反事实排雷与确认集封存**：阶段 5 复算 `44,313` 格 `0 ULP`，揭示 `EXP-R20-01` 半合成核未接入真实 $W$ / 未翻转 $\tau$ 符号 / `ACTG cal G2` 未过（`2/7` 过门禁），揭示 `EXP-R20-02` `ImageNet-16H` 发送—评分错配与神经基线 `maxiter=140` 截断（`3/7` 过门禁），裁定 `0/2` 解封，四份确认留出集 `100% SEALED_NOT_RUN`。

### 证据地图
| 核心主张 | 支撑证据与原始产物路径 | 限制与证据边界 |
| :--- | :--- | :--- |
| **主张 1**：单终端编码频率均衡 $(1/k,\dots,1/k)$ 下，预测最优配对可精确落入近端因果桥非对角零空间（不可见自由度 $k^2-3k+1 \in \{1,5,41,209\}$，三状态 $\tau_\pm=\pm 2/325$ 两世界 `TV == 0`），且修复族 $(R_0', F_1')$ 在全 $q\in[0,1]$ 非退化并实现单时隙仅平均日志 `KL == 0` | `EXP-R20-01` 轨道 A 精确 `Fraction` 核算（[track_a_three_family_kl_table_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/track_a_three_family_kl_table_dev.csv)、[track_a_log_variance_scaling_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/track_a_log_variance_scaling_dev.csv)、[summary_dev.json](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/summary_dev.json)，阶段 5 独立复算等级 A） | 轨道 A 蒙特卡洛模拟采用固定双点 Bayes 检验（非局部渐近极小极大 `1/(nV)` 下界直接证明，`R20-F26`），且固定确定性双区块下总计数二阶协方差与逐时隙独立混合存在微弱高阶区别（`R20-F27`） |
| **主张 2**：在特定半合成混杂流与最小范数桥估计器下，交叉询问与完整日志可恢复满秩（`Hillstrom` `5.98/5.81 -> 2.57 pp`），但**零动态头部确定性周期表 `KB1`（`3.07 pp`）与循环表 `C3`（`2.51 pp`）无需动态标志开销即可达成同等秩恢复** | [per_cohort_actg175_metrics_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/per_cohort_actg175_metrics_dev.csv)、[per_cohort_hillstrom_metrics_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/per_cohort_hillstrom_metrics_dev.csv)、[R20_S5_independent_audit_dev.md](../confirmation/R20_S5_independent_audit_dev.md) | 半合成核未使用第二终端真实 $W$（`R20-F01`）、`52/52` 队列 $\tau_{\mathrm{true}}>0$ 且 `TV > 0`（`R20-F03, F05`）、`ACTG cal G2` $p=0.1055$ 未过（`R20-F15`）、强制对角 `B0` 下 `Hillstrom` 差值归零（`-0.0034 pp`，`R20-F09`），**不声称已证实真实双终端外部有效性** |
| **主张 3**：整条单阶段任务率失真曲线 $R(D)$ 与全部有限消息准确率 $A_1^\star..A_4^\star$ 恒等时，次优候选交叉参数 $0<\theta<1$ 使**一切**内部工作点对 $1<t_1<t_2<\infty$ 严格不可精确逐次精化（最小有理数 $L_1$ 残差 `4/575`；`1b->2b` 闭式峰值损失 `1/24 = 4.17 pp`） | `EXP-R20-02` 轨道 A `4,096` 树穷举、多点 BA 与 `42/42` 有理数原始—对偶 LP 证书（[track_a_4096_tree_and_shannon_curve_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/track_a_4096_tree_and_shannon_curve_dev.csv)、[track_a_interior_degradation_lp_theorem_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/track_a_interior_degradation_lp_theorem_dev.csv)，等级 A） | 严格成立于四分类对称次优交叉信源族与任务 `0-1` 失真度量 |
| **主张 4**：双半选票消偏人类感知分布（`CIFAR-10H`）与校准一致化深度视觉后验（`ImageNet-16H`）上，自然四分类后验集中与语义成对嵌套使真实结构损失 `< 0.50 pp`（人类 `+0.071 / +0.109 pp`），仅传最终类别的 `KB2` 追平 `P2` | [twelve_suite_progressive_decomposition_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/twelve_suite_progressive_decomposition_dev.csv)、[per_image_cifar10h_mammal4_metrics_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/per_image_cifar10h_mammal4_metrics_dev.csv)、[per_base_photo_imagenet16h_resnet152_metrics_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/per_base_photo_imagenet16h_resnet152_metrics_dev.csv) 及阶段 5 第十章三组反事实 | 归档 `ImageNet-16H` 存在未校准 $\eta_{\mathrm{sender}}$ 与黄金标签计分错配（`R20-F18..F21`）；神经基线 `144/144` 阶段触及 `maxiter=140` 且具跨环境非凸敏感性（`R20-F22, F23`）；`3-bit` 恢复属构造性恒等（`R20-F25`）；12 套件共享底图（`R20-F35`） |

### 薄弱点
1. **半合成观测环境对真实多终端协变量结构的脱钩风险（`R20-F01..F05 [S1]`）**：若半合成数据生成器仅提取真实数据的单端边缘与效应标量，而用人工桥矩阵重采样另一端代理，就会丢失检验真实跨终端特征耦合的核心外部效度。
2. **软后验发送决策与硬标签评价目标的不对称错配（`R20-F18..F21 [S1]`）**：当编码器按未校准模型概率做线性效用选叶、评估器按单热真标签打分时，非线性对数几率变换会产生隐式重校准收益，干扰“纯通信结构代价 vs 学习优化损失”的正交分解。
3. **非凸神经基线的固定迭代预算未收敛（`R20-F22 [S1]`）**：温度退火 L-BFGS 在 `140` 步上限截断且残余梯度最高 `0.240`，不能将当前 `G_learn` 解读为神经网络渐进编码的渐近表达极限。

### 重写目标
- **完整保留两套 A 级信息论基础定理**：将 `EXP-R20-01` 轨道 A（预测最优配对的二部图循环零空间 $k^2-3k+1$ 与非退化修复族日志方差分离）与 `EXP-R20-02` 轨道 A（整条单阶段 $R(D)$ 恒等下的全内部工作点不可精化分类定理及 `42/42` 有理数 LP 证书）沉淀为第五周期收官理论成果；
- **严守否定性实证边界并同步交付 `R17–R20` 导师比较总报告**：四份确认留出集维持 `100% SEALED_NOT_RUN`，将阶段 5 后续整改清单（真实双端联合观测无重采样检验、发送/选码/评分同目标对齐、优化器梯度收敛门禁）写入第六周期准入规范，立即转入已完成阶段 A 零背景盲选锁盘的第 21 轮。

---

## 二、原有判断、意外现象、竞争解释、判别证据与适用边界（组会五要素速览）

1. **原有判断**：① `P-1` 预期真实双终端随机试验构造的选择性混杂流会普遍重现预测最优配对的因果不可识别坍缩，且动态随机交叉询问 `P1` 在计入同步标志后仍能显著超越确定性周期时间表 `KB1`；② `P-2` 预期真实人类多标注视觉感知分布（`CIFAR-10H`）与深度视觉网络后验（`ImageNet-16H`）普遍存在 $\ge 0.50\text{ pp}$ 的渐进不可精化结构损失，且编码次优候选身份的 `P2` 将显著击败仅传最终类别的 `KB2`。
2. **意外现象**：① `Hillstrom` 半合成流虽重现同传输比特下 `Full (2.57 pp) < Coarse (4.85 pp) < MeanOnly (5.81 pp)` 的日志层级，但零动态头部的 `KB1`（`3.07 pp`）与循环表 `C3`（`2.51 pp`）直接追平/微超 `P1`，且 `ACTG 175` 上 `B0`（`2.90 pp`）反而略优于 `P1`（`3.67 pp`）；② `CIFAR-10H` 双半选票消偏后真实结构损失仅 `+0.071 / +0.109 pp`，`1,200` 张图中 `KB2` 与 `P2` 仅 `1` 张（主集）和 `0` 张（伴随集）有效用差；`ImageNet-16H` 部分套件甚至出现微弱负 $G_{\mathrm{struct}}$ 与神经编码器反超 `P2`（负 $G_{\mathrm{learn}}$）。
3. **竞争解释与判别证据**：
   - 对 `EXP-R20-01`：秩与反事实分析（`R20-F06..F14`）证明 `KB1` 与 `C3` 已将联合观测算子秩从 `8` 提升至满秩 `9`，消除了动态随机化的额外结构必要性；同时阶段 5 揭示半合成核总体预测最优实为 `[2,0,1]`、未接入真实 $W$ 且未翻转 $\tau$ 符号（强制对角 `B0` 下 `Hillstrom` 差值仅为 `-0.0034 pp`），彻底区分了“特定补全估计器对秩亏损排列的偏差”与“真实双端普遍不可识别”。
   - 对 `EXP-R20-02`：`CIFAR-10H` 四类最大后验均值高达 `96%–97.5%` 证明自然类别混淆高度集中且成对嵌套（解释甲胜出！）；而在 `ImageNet-16H` 上，阶段 5 温度一致化内存反事实令 `10/10` 个套件 $G_{\mathrm{struct}}, G_{\mathrm{runnerup}}, G_{\mathrm{learn}}$ 全部转正且 `ResNet-152` $G_{\mathrm{struct}} = +0.447\text{ pp} < 0.50\text{ pp}$，一锤定音地证明表观负值源于发送与评价目标错配，而真实结构代价本身温和。
4. **适用边界**：6 项精确有理数/LP 定理严格成立于各自数学模型；实证结论严格限定为开发集机制诊断与预注册负结果（`EXP-R20-01` `2/7`、`EXP-R20-02` `3/7` 过门禁），四份确认留出集 `100% SEALED_NOT_RUN`。
5. **最有解释力的一张图**：[fig_r20_diagnostic_mechanism.pdf](fig_r20_diagnostic_mechanism.pdf) / [fig_r20_diagnostic_mechanism.png](fig_r20_diagnostic_mechanism.png)（面板 A 展示同传输 `2-bit` 下仅平均日志 `50%` 符号误判地板 vs 粗日志/完整日志衰减；面板 B 展示双随机试验半合成流上 `Full < Coarse < MeanOnly` 及零头部 `KB1` 的 `3.07 pp` 追平；面板 C 展示恒等单阶段 $R(D)$ 下 `4.17 pp` 闭式峰值与全内部工作点 LP 正残差；面板 D 展示 `12` 套件上人类双半选票 `0.071/0.109 pp` 嵌套集中与 `KB2 == P2`）。

---

## 三、本轮候选全表（按实测、仅有构造、文献已覆盖、待测四类状态划分）

| 候选标识与题目 | 盲评初排（`0%` 资产权重） | 查重后状态分类 | 科学裁决与下一步处置 |
| :--- | :---: | :---: | :--- |
| **`R20_BLIND_P1`（`EXP-R20-01`）**：预测最优分布式询问配对诱发的近端因果效应不可识别性与协议日志方差律 | 第 1 名（`90.60`） | **已实测（A 级双族与 $k^2-3k+1$ 定理确认 + 开发集零头部 `KB1` 追平与半合成核边界收窄）** | **保留精确三状态反例、非退化修复族与二部图不可见自由度定理；收窄并归档当前半合成实证线**（严格审计 `2/7` 过门禁，确认集封存） |
| **`R20_BLIND_P2`（`EXP-R20-02`）**：整条单阶段任务率失真曲线恒等下的渐进逐次精化代价与真实后验三路分解 | 第 2 名（`90.05`） | **已实测（A 级全内部工作点不可精化 LP 定理确认 + 人类双半选票 `<0.50 pp` 与 `KB2` 追平证伪工程显著性）** | **保留 `4,096` 树闭式与全内部工作点不可精化分类定理（`42/42` 有理数 LP 证书）；归档常规自然四分类次优编码工程线**（`3/7` 过门禁，确认集封存） |
| **`R20_BLIND_P4`**：零时延持续信念更新中发送样本无关逃逸告警的一阶常数分离（$K_A > K_B > K_C$） | 第 3 名（`89.75`） | **仅有构造 + 待测跨周期头号纯理论储备项** | 有限样本对检测阈值敏感（`-50.5%`），完整保留盲评六步换测度鞅下界证明路线于第五周期导师报告理论储备池 |
| **`R20_BLIND_P3`**：双终端共享单次补发下首包放弃当前后验改传未来证据可靠度的二次反转与条件解码价值 | 第 4 名（`84.70`） | **仅有构造（被盲评等 `4-bit` 无反馈双端补发 `9.3×` 优势削弱暂存）** | 盲评证明 $\Pr(A=1)=0.1$ 下联合分区抹除 $(P,A)$ 且同预算无反馈双补发显著占优，不追投实验预算 |

---

## 四、数据覆盖范围、复算入口与第 21 轮（第六周期首轮）正在执行的任务

- **数据覆盖与封存审计**（详见 [R20_split_verification_report.json](../audits/R20_split_verification_report.json)［SHA-256 `1f487ac7acc9...`］与 [DATASETS.csv](../../../DATASETS.csv)）：
  - **`DS-EXT-UCI-ACTG175-890`**（全新引入）：`2,139` 名独立 HIV 随机对照临床试验受试者（`fit=539 / cal=400 / val=800`［`20` 个 `40` 人队列］已用于半合成锚定；`confirm_holdout=400` 人［`0` 特征浮点解析，SHA-256 `33a7fceda297...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-HILLSTROM-RCT`**（首次启封零触碰备选集）：`42,613` 名 `Mens E-Mail vs No E-Mail` 随机试验记录（`fit=10,613 / cal=8,000 / val=16,000`［`32` 个 `500` 人队列］已评，注明公开表含 `4,349` 条同值行无显式客户 ID；`confirm_holdout=8,000` 条［`0` 特征解析，SHA-256 `eefff3270bfd...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-CIFAR10H-HUMAN`**（全新引入）：剔除 `16` 名注意力题 `<75%` 标注者后 `10,000` 张唯一图像 `511,000` 次人类判断，奇偶拆分为逐格精确相加恒等的独立双半选票 `Ballot A + Ballot B`（`mammal4` 与 `vehicle4` 各 `fit=1,200 / cal=800 / val=1,200` 已评；合计 `confirm_holdout=1,600` 张原图［`0` 票数导出，SHA-256 `a9eb30c8b306...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-IMAGENET16H-OSF`**（全新引入）：严格按唯一底图 `base_image_name` 分层隔离 `4` 档相位噪声与 `5` 种深度网络预测（`animal4` 与 `vehicle4` 合计 `fit=180 / cal=120 / val=180` 张未见底图已评；`confirm_holdout=120` 张未见底图［`0` 概率导出，SHA-256 `22a60d892e39...`］保持 `100% SEALED_NOT_RUN`）。
- **可独立重现与复算命令**（在仓库根目录执行，全程零确认集访问）：
  ```bash
  python experiments/r20_exact_stats.py
  python scripts/prepare_and_verify_r20_datasets.py --verify-only
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/run_exp_r20_01.py --mode dev
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiments/exp_r20_02_matched_rd_successive_refinement_gap/run_exp_r20_02.py --mode dev
  python scripts/plot_r20_diagnostic.py
  ```
- **原始结果、审计与第五周期导师比较总报告路径**：
  - **第五周期（`R17–R20`）累计导师比较总报告**：**[R17_TO_R20_SUPERVISOR_REPORT_zh.md](R17_TO_R20_SUPERVISOR_REPORT_zh.md)**
  - 预注册协议、查重矩阵、公开选题记录与独立法医终审：[R20_S4_PREREGISTERED_PROTOCOL.md](../protocols/R20_S4_PREREGISTERED_PROTOCOL.md) · [R20_dedup_and_literature_matrix.md](../literature/R20_dedup_and_literature_matrix.md) · [R20_OPEN_TOPIC_SELECTION_RECORD_zh.md](R20_OPEN_TOPIC_SELECTION_RECORD_zh.md) · [R20_S5_independent_audit_dev.md](../confirmation/R20_S5_independent_audit_dev.md)
  - `EXP-R20-01`：[summary_dev.json](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/frozen_params_dev.json) · [track_a_three_family_kl_table_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/track_a_three_family_kl_table_dev.csv) · [track_a_log_variance_scaling_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/track_a_log_variance_scaling_dev.csv) · [per_cohort_actg175_metrics_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/per_cohort_actg175_metrics_dev.csv) · [per_cohort_hillstrom_metrics_dev.csv](../experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/per_cohort_hillstrom_metrics_dev.csv)
  - `EXP-R20-02`：[summary_dev.json](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/frozen_params_dev.json) · [track_a_4096_tree_and_shannon_curve_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/track_a_4096_tree_and_shannon_curve_dev.csv) · [track_a_interior_degradation_lp_theorem_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/track_a_interior_degradation_lp_theorem_dev.csv) · [twelve_suite_progressive_decomposition_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/twelve_suite_progressive_decomposition_dev.csv) · [per_image_cifar10h_mammal4_metrics_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/per_image_cifar10h_mammal4_metrics_dev.csv) · [per_image_cifar10h_vehicle4_metrics_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/per_image_cifar10h_vehicle4_metrics_dev.csv) · [per_base_photo_imagenet16h_resnet152_metrics_dev.csv](../experiments/exp_r20_02_matched_rd_successive_refinement_gap/per_base_photo_imagenet16h_resnet152_metrics_dev.csv)
- **下轮（第 21 轮 · 开放科研探索第 6 轮 & 第六周期 `R21–R24` 首轮）正在执行的任务**：
  - 在本轮阶段 4–5 运行期间，已在中性空临时目录并行完成第 21 轮阶段 A 四间零背景 `xhigh` 盲选题室（`4/4` 室 `0` 次本地 Shell 调用，合计 `1,260` 行、`63,915` 字节），在未与任何项目历史查重前只读锁盘匿名包 `P-1..P-4`（`packet_sha256 = fe97c0b8ab96f84355644c4c06a3deff5606008a690d00d26be16058ae76b1e9`），并正在后台运行阶段 B 无项目背景 `0%` 本地资产权重独立盲评；
  - 本轮白名单推送并完成 `git ls-remote` 核验后，立即在最新远端发布 SHA 之上执行第 21 轮阶段 A+B 五份原稿逐字节恒等 Git 锚定，随后开展跨 20 轮历史查重与第六周期高判别实验。
