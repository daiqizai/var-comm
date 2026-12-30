# 第 21 轮（开放科研探索第 6 轮 · 第六周期 `R21–R24` 首轮）一页中文组会总结报告（`R21_ONE_PAGE_SUMMARY_zh.md`）

- **实例与分支**：实例 A ｜ `var-comm-sci-explore` ｜ 分支 `explore/semcom-scientific-loop-20261227`
- **关键提交锚点**：第 20 轮发布基线 `0e084a987954104651f214963e4d906431c3d85e` $\to$ 查重前阶段 A+B 五份原稿逐字节恒等盲选锚定 `6b60cc49aff923b04392faef57ced0721937c0c7`（`122,421` 字节、`320/320` 位 SHA-256 零附加字节恒等，盲评原稿本身 `0` 处改动）$\to$ 阶段 4 事前单次纯净锁仓 `0bfa32ba515f4eb06dec10d3eb67c4b1883b030a`（运行与终审全过程 6 份受控源码与协议 `269,870` 字节 `0` 改动）
- **独立审计与确认集裁决**：阶段 5 只读 `xhigh` 法医终审（[R21_S5_independent_audit_dev.md](../confirmation/R21_S5_independent_audit_dev.md)，`2,598` 行，`0` 次确认集样本清单打开，从五份原始 ZIP 独立重算两实验全部 `9` 份 CSV 共 **`3,223 / 3,223` 个数据单元格**、`3,328 / 3,328` 个冻结参数叶节点与 `4,397 / 4,397` 个确定性摘要数值叶节点最大浮点误差 **`0 ULP`**，独立枚举 `729,088` 个行动充分性解码器实例、`112` 位 `mpmath` 交叉熵临界根与 `65,536` 张 `2-bit` 顶点角点不等式，同时查明并透明登记 `R21-F01..F50` 方法学边界与强简单基线反事实）签发 **`0 / 2` 解封授权**——本轮四份确认留出集（`hydraulic_447`、`wisdm_507`、`pems_sf_204`、`eld_grid_321`）及备选集 `steel_energy_851` 全部维持 **`100% SEALED_NOT_RUN`**。
- **本轮与累计资源消耗**：本轮 GPU 耗时 **`0.000` GPU 小时**（纯 CPU 精确整数/有理数枚举、`85/112` 位高精度根证书、L-BFGS-B 解析梯度优化、半边因子图信念传播及五套新公开集核验）；6.0 GPU 小时滚动窗口累计消耗维持 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**）。

---

## 一、科学故事诊断（中文规范结构）

### 最强故事
在受限语义通信中，**接收端持有相关边信息时的信源预测充分性**与**无监督分布式传感网中的每顶点两比特局部编码同步**，在精确有限状态信息论层面均展现出反直觉的**精确破缺与分岔定理**；但当把这两套理论机制推向零半合成包装的真实工业液压台（`UCI #447`）、51 人同源纳秒同步智能手表（`WISDM #507`）、旧金山 `963` 路高速公路传感器网（`PEMS-SF #204`）与葡萄牙 `329` 户智能电表网（`ELD #321`），并接受独立法医反事实与极简零开销基线的正面对决时，我们得到了极具警醒价值的**理论成立、代理目标坍缩与极简基线统治**三重科学边界：**第一**，在接收端边信息编码（`EXP-R21-01`）中，精确有理数与 `85/112` 位交叉核验严格证明：即便辅助变量 $U$ 对标签与发送特征完全独立（$U\perp(Y,T)$）且在无损融合后条件互信息精确为零（$I(Y;U\mid T,Z)=0$），只要盲评提出的**行动充分性交集条件 $\exists d^\star,\forall t,\mathcal{A}_{d^\star}(t,0)\cap\mathcal{A}_{d^\star}(t,1)\ne\varnothing$** 破缺，`1-bit` 传输保留 $U$ 仍能精确降低误分率 $\frac{(2s-1)_+}{60}$（在同边缘 `TV == 0` 的 World A/B 间产生 $+0.05\text{ pp}$ vs `0` 分岔），而**全局最优交叉熵准则在宽广连续区间 $s\in(0.5, 0.8574656893)$ 内主动删除 $U$**；然而在四套真实物理双子系统上，`fit` 集因样本内高可分性（液压 `TX` `360/360` 正确）或主导混淆一致，使经验 `0-1` 联合混淆码表 `KB1` 全部选出删除 $U$ 的掩码（`KB1 == B0`，尽管 `WISDM Wrist4` 在 `val` 上事后存在 `+2.25 pp` 的分布漂移交集破缺，`KB1` 亦在 `Wrist4` 上胜过交叉熵选码 `C1` `+1.95 pp`［`95% CI [+0.10, +3.91] pp`，$p=0.0449$］），更关键的是，**`40/40` 次梯度严格收敛至 $\|\nabla\|_\infty < 10^{-7}$ 的平滑 `0-1` 连续瓶颈 `P1` 在 `3/4` 个真实套件上发生未正则化偏置饱和，退化为发送常数比特（逐样本恒等于 `0-bit RX-only`，在 `Hydraulic Accum` 上暴跌 `-13.13 pp`），揭示平滑代理损失本身会偏好硬分类更差的常数消息驻点**。**第二**，在分布式 `2-bit` 顶点同步（`EXP-R21-02`）中，精确有理数穷举全部 `4^8 = 65,536` 张 `2-bit` 编码表（复现 `5,568` 张超线性表、最大超额 $\Delta=1/12$，覆盖 `340,200` 个可去角点奇点），证明盲评非线性角点凸支配不等式 $\sum_{a<b}(v_{ab}-2D)_+\le 1-2D$ **`0 / 65,536` 违背**，且 $N=6,000$ 环弦图实验证实零共享编号的空间连续弧 `CE1` 在固定全局优势 $\eta=0.05$（`55%`）下因口袋面积平方惩罚停在 `50.08%–50.21%` 而配对协同 `KB1` 达 `62.87%–69.98%`；但在 `PEMS-SF`（`963` 传感器，`32` 个未见队列）与 `ELD`（`329` 电表）受控图评测中，`KB1` 虽在 `PEMS-SF` 上统计显著优于 `B0`（`+0.48 pp`, 精确 $2^{32}$ $p=0.00333$）、`CE1`（`+0.50 pp`, $p=0.00157$）与付费 `1-bit` 标志 `C2`（`+0.60 pp`, $p=4.32\times 10^{-6}$）并追平预共享随机币 `P4`（`-0.23 pp`），幅度却远低于 `+3.00 pp` 工程门槛，且阶段 5 法医审计一针见血地查明：**无需任何 BP 同步的局部既有观测参照规则 $X_A$（`50.97% / 50.15%`）与含同事件配对时的恒报同向规则（`52.34% / 51.00%`）均反超当前阻尼 BP 下的 `KB1`**，而 `ELD` 的近随机表现源于 $\hat{\rho}=0.366$ 触发阻尼 BP 线性强收缩（$0.15+1.7\hat{\rho}=0.772<1$，终态信念中位数 $10^{-42}\sim 10^{-35}$）及有限节点自配对 $1/N$ 相关估计偏置对校准 `G2` 的翻转敏感性。

### 这个故事为什么成立
- **关键矛盾**：直觉认为“无预测增益的辅助特征在压缩时必可安全丢弃、交叉熵与分类错误率选码一致、梯度收敛到 $10^{-8}$ 的端到端瓶颈一定优于粗糙查表”以及“局部超线性二比特编码或无协调空间弧集中能在稀疏图上逃逸独立选码同步障碍”。本轮先用零近似数学证书推翻了上述理论盲点，再用严苛的法医反事实将“真实数学定理”与“训练过拟合、平滑代理坍缩、阻尼消息收缩及零同步局部参照基线”彻底剥离。
- **改变判断的证据**：① `729,088` 个解码器实例零反例核实行动作充分性交集判据与存在量词 $\exists d^\star$，以及 `65,536` 张 `2-bit` 表零违背核实角点凸支配不等式；② 阶段 5 内存反事实直接捕获平滑 `0-1` 代理目标对常数消息解（`0.35558`）优于非退化热启动解（`0.36307`，硬准确率高 `+8.75 pp`）的内生错位；③ 阶段 5 排除传感器自配对修正 $\hat{\rho}_{\mathrm{pair}}$ 直接令 `ELD` 校准选择由 $0.30\to 0.12$ 且 `cal` $p: 0.0196\to 0.0404 > 0.025$，并构造零 BP 的 $X_A$ 局部参照基线一举击败两套图上的 `KB1`。
- **受众价值**：信息论读者获得 **8 项经独立 `0-ULP` 与高精度复核的有限码率定理/反例**；机器学习与通信系统读者则获得三条硬核防坑准则——**端到端离散瓶颈必须显式监控消息熵 $H(M)$ 防范偏置饱和退化、有限码率边信息码表必须用交叉拟合折外混淆估计取代同集拟合、分布式同步解码必须先对齐单观测局部参照与无自配对相关估计并监控 BP 消息收缩尺度**。

### 故事主线
1. **查重前零背景盲选与盲评逐字节锚定**：四间禁用本地 Shell 的 `xhigh` 盲选室独立提出 `P-1..P-4`，经 `0%` 本地资产权重盲评初排（`P-1 [86.85] > P-4 [86.35] > P-3 [80.90] > P-2 [77.55]`）并推导出行动充分性交集判据与 `65,536` 表角点凸不等式后，`122,421` 字节原稿零改动锚定于 `6b60cc49aff923b04392faef57ced0721937c0c7`。
2. **精确理论突破一（边信息下双重零预测增益特征的 `1-bit` 价值与交叉熵连续删除区间）**：严格证明 $U\perp(Y,T)$ 且 $I(Y;U\mid T,Z)=0$ 下 $\Delta R_{\mathrm{I}}(s)=(2s-1)_+/60$、行动充分性交集充要定理（`729,088` 解码器实例 `0` 反例）、同边缘 World A/B 分岔（$p_E\le 1/17$）及 `85/112` 位交叉熵删除临界根 $s_{\mathrm{CE}}=0.857465689349\dots$。
3. **精确理论突破二（全部 `65,536` 张 `2-bit` 顶点表的角点凸支配不等式与空间弧面积约束）**：整数化穷举 `65,536` 张表确认 `5,568` 张超线性表全部受控于 $\sum_{a<b}(v_{ab}-2D)_+\le 1-2D$（`0` 违背），且 $N=6,000$ 下空间连续弧 `CE1` 在固定全局优势 `55%` 下全部落败（`0/4` vs `KB1` `3/4`）。
4. **四套零暴露真实传感器数据与杀手基线实测**：`EXP-R21-01` 四套件 `fit` 上 `KB1 == B0`（`Wrist4` 上 `KB1` 胜 `C1 CE` `+1.95 pp`，而连续 `P1` 在 `3/4` 套件退化为常数消息）；`EXP-R21-02` 在 `PEMS-SF` 上 `KB1` 显著胜过 `B0/CE1/BrokenChord/PaidFlag`（`+0.48~+0.60 pp`, $p\le 0.0033$）并追平 `P4`，但远低于 `+3.00 pp` 门槛。
5. **独立法医复算排雷与确认集封存**：阶段 5 复算 `3,223` 个 CSV 单元格与 `7,725` 个确定性 JSON 数值叶节点 `0 ULP`，揭露平滑 `0-1` 常数退化、`fit` 样本内满分消除混淆、$1/N$ 自配对相关偏置翻转 `ELD G2`、零 BP 局部参照基线 $X_A$ 反超 `KB1` 及阻尼 BP 强收缩（`R21-F01..F50`），裁定 `0/2` 解封，五套外部数据集留出集/备选集 `100% SEALED_NOT_RUN`。

### 证据地图
| 核心主张 | 支撑证据与原始产物路径 | 限制与证据边界 |
| :--- | :--- | :--- |
| **主张 1**：即便 $U\perp(Y,T)$ 且 $I(Y;U\mid T,Z)=0$，只要行动充分性交集 $\exists d^\star,\forall t,\mathcal{A}_{d^\star}(t,0)\cap\mathcal{A}_{d^\star}(t,1)\ne\varnothing$ 破缺，`1-bit` 编码保留 $U$ 即获严格收益 $(2s-1)_+/60$（同边缘 World A/B 分岔 $p_E(2s-1)_+/60$ vs `0`，$p_E\le 1/17$），而全局最优交叉熵在 $(0.5, 0.8574656893)$ 内严格删除 $U$ | `EXP-R21-01` 轨道 A 精确整数/有理数与 `85/112` 位核验（[track_a_world12_and_ce_threshold_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/track_a_world12_and_ce_threshold_dev.csv)、[track_a_world_ab_equal_marginal_bifurcation_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/track_a_world_ab_equal_marginal_bifurcation_dev.csv)、[R21_S5_independent_audit_dev.md](../confirmation/R21_S5_independent_audit_dev.md) 第 5 章，等级 A） | 全局定理量词必须为存在量词 $\exists d^\star$（World II $s=1$ 处 `112` 个最优解码器中 `96` 个满足交集、`16` 个不满足）；离散表穷举不自动涵盖任意连续实值编码特征 |
| **主张 2**：真实工业液压台与 51 人智能手表上，同集 `fit` 经验 `0-1` 表 `KB1` 全部选出删除 $U$ 的码表（`KB1 == B0`），`Wrist4` 上 `0-1` 选码较交叉熵选码 `C1` 高 `+1.95 pp`（`CI [+0.10, +3.91] pp`, $p=0.0449$），而平滑 `0-1` 连续瓶颈 `P1` 在 `3/4` 套件发生梯度收敛下的常数消息退化 | [four_suite_sufficiency_overview_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/four_suite_sufficiency_overview_dev.csv)、[per_sweep_hydraulic447_metrics_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/per_sweep_hydraulic447_metrics_dev.csv)、[per_subject_wisdm507_metrics_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/per_subject_wisdm507_metrics_dev.csv) 及阶段 5 第 7 章反事实 | 真实数据经验 $I(Y;U\mid T,Z)>0$（`R21-F06`）；`fit` 同集训练 `TX` 过拟合（液压 `360/360`）掩盖了 `val` 上的交集破缺（`Wrist4` 事后联合收益 `+2.25 pp`，`R21-F07, F09`）且 `KB1-C2 = +3.33 pp` 受平滑与并列排序驱动（`R21-F10`）；`G3` 与补算 `G4–G7` 均未过 |
| **主张 3**：全部 `4^8 = 65,536` 张 `2-bit` 顶点编码表（含精确 `5,568` 张超线性表，最大超额 `1/12`）均严格满足非线性角点凸支配不等式 $\sum_{a<b}(v_{ab}-2D)_+\le 1-2D$（`0` 违背），且 $N=6,000$ 固定全局优势 `55%` 下指定空间弧 `CE1/CE2` 全部失败（`0/4` vs `KB1` `3/4`） | `EXP-R21-02` 轨道 A1/A2（[track_a1_exhaustive_65536_corner_bounds_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/track_a1_exhaustive_65536_corner_bounds_dev.csv)、[track_a2_spatial_arc_vs_global_phase_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/track_a2_spatial_arc_vs_global_phase_dev.csv) 及阶段 5 第 8–9 章分母 `840` 独立整数证明，等级 A） | 有限顶点角点证书成立，延伸至任意全局解码器渐近不可恢复定理仍需补齐随机图局部树化极限与边界条件独立证明（`R21-F46`）；轨道 A2 仅检验指定弧配置（`R21-F48`） |
| **主张 4**：在受控随机极性与环弦调度下，`PEMS-SF`（`963` 传感器）上 `KB1` 相对 `B0/CE1/BrokenChord/PaidFlag` 有 `+0.48~+0.60 pp` 可复现改善（$p\le 0.0033$）且追平 `P4`，但远低于 `+3.00 pp` 门槛，且被零 BP 局部参照规则 $X_A$（`50.97%`）超越；`ELD` 则因 $\hat{\rho}=0.366$ 进入阻尼 BP 强收缩区 | [per_cohort_pems963_sync_metrics_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/per_cohort_pems963_sync_metrics_dev.csv)、[per_cohort_eld329_sync_metrics_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/per_cohort_eld329_sync_metrics_dev.csv) 及阶段 5 第 11–13 章反事实 | 修正自配对 $1/N$ 偏置后 `ELD cal` $p=0.0404 > 0.025$（`R21-F01`）；含 $e_1=e_2$ 时恒报同向达 `52.34% / 51.00%`（`R21-F21`）；弦序号占主导且 `CE2` 达 `50.57%`（`R21-F17`）；`ELD` `50.21%` 仅证当前 BP 收缩而非任意解码器不可能恢复（`R21-F26, F27`） |

### 薄弱点
1. **同集拟合前端分类器与混淆码表掩盖真实错误结构（`R21-F07, F09, F10 [S1]`）**：在同一 `fit` 集上训练 `TX/RX` 并估计 8 状态联合混淆，使训练混淆过于干净（液压 `TX` `360/360` 正确），既抹平了训练期联合误差耦合，又无法预判 `val` 分布上的行动充分性交集破缺。
2. **未加消息熵保护的平滑 `0-1` 代理目标内生诱导常数比特坍缩（`R21-F11, F12 [S1]`）**：当发送偏置不受正则约束而接收表与权重受 $L_2$ 正则时，将全体样本推入饱和侧发送常数消息反而获得比有效双消息解更低的平滑正则目标值，仅检查 $\|\nabla L\|_\infty \le 10^{-4}$ 完全无法拦截此类表征坍缩。
3. **分布式图评测中的自配对相关偏置、阻尼 BP 消息收缩与零同步局部参照基线缺位（`R21-F01, F04 [S0]`, `R21-F15..F27 [S1]`）**：$\mathbb{E}[m_e^2]$ 的 $1/N$ 正偏置在中等规模节点（$N=329$）上足以翻转校准门禁；阻尼因子 $0.15+1.7\rho<1$ 令信念指数收缩至 $10^{-42}$；且包含 $e_1=e_2$ 的未来同向任务未预设恒定多数与单观测 $X_A$ 局部参照基线。

### 重写目标
- **完整沉淀两套 A 级精确有限状态信息论证书**：将 `EXP-R21-01` 轨道 A（双重零增益下的有限码率破缺、行动充分性交集充要定理、同边缘 World A/B 分岔与 `85/112` 位交叉熵连续删除区间）与 `EXP-R21-02` 轨道 A1（全部 `65,536` 张 `2-bit` 顶点编码表角点凸支配零违背证书）作为第六周期首轮核心理论收获归档；
- **严守否定性实证裁决并把阶段 5 三项 P0 准则写入第 22 轮硬性准入规范**：五套外部公开集留出集/备选集维持 `100% SEALED_NOT_RUN`；下一轮凡涉及多阶段混淆估计一律采用**聚类折外交叉拟合**，凡涉及离散/连续瓶颈或迭代消息传递一律预登记**消息熵 $H(M)$ / 消息幅度非坍缩诊断**与**排除自配对的无偏统计量及最简零交互基线**，并立即在远端发布 SHA 之上锚定已并行完成的第 22 轮阶段 A+B 零背景盲选与盲评原稿。

---

## 二、原有判断、意外现象、竞争解释、判别证据与适用边界（组会五要素速览）

1. **原有判断**：① `P-1` 预期真实双子系统传感器中的零互信息物理工况（如全因子液压台冷却器/蓄能器）或手腕重力线索会在 `1-bit` 下稳定触发行动充分性破缺（`KB1 > B0 >= 1.00 pp`），且端到端平滑 `0-1` 瓶颈 `P1` 可进一步击败 8 状态离散表 `KB1`；② `P-4` 预期在 `963` 传感器真实高速网与 `329` 户真实电表网上，配对协同 `2-bit` 顶点编码相对独立选码 `B0` 和空间弧 `CE1` 能取得 $\ge 3.00\text{ pp}$ 的宏观同步跃升，或预共享随机币 `P4` 能超越公共事件哈希 `KB1`。
2. **意外现象**：① 四个真实套件 `fit` 上冻结 `KB1` 全部选出与 `B0` 完全一致的 $U$-不变码表（`diff_KB1_minus_B0 = 0.00 pp`），而 `40/40` 次梯度收敛至 $<10^{-7}$ 的连续平滑 `0-1` 模型 `P1` 在 `3/4` 个套件上输出恒定单一比特（在 `Hydraulic Accum` 上比 `KB1` 低 `-13.13 pp`）；② `PEMS-SF` 上 `KB1` 虽以精确 $2^{32}$ $p=0.0033\sim 4.3\times 10^{-6}$ 一致击败 `B0/CE1/BrokenChord/PaidFlag` 且 `UB_3Bit` 达 `65.41%`，`2-bit` 增益却仅 `+0.48 pp`（且 `P4 - KB1 = -0.23 pp`），而 `ELD` 上连 `UB_3Bit` 也仅 `50.21%`。
3. **竞争解释与判别证据**：
   - 对 `EXP-R21-01`：阶段 5 穷举 `524,288` 个经验解码器实例发现 `Hydraulic fit` 因同集 `TX` `360/360` 正确抹平了误差耦合（解释了 `KB1-C2 = +3.33 pp` 实为平滑与并列排序效应），而 `WISDM Wrist4` 在 `val` 事后最优上确有 `+2.25 pp` 联合收益但 `fit` 最小裕度仅 `1` 个样本未能跨受试者锁定；同时 `24` 次多重启与热启动内存反事实直接证明平滑 `0-1` 代理目标赋予常数饱和解更低目标值（`0.35558 < 0.36307`）。
   - 对 `EXP-R21-02`：阶段 5 记录 140 轮阻尼 BP 终态最大信念发现 `PEMS-SF` 在 `p=0.30 < q_c=0.731` 下处于弱残差区（中位信念 $3.89\times 10^{-8}$），`ELD` 在 $\hat{\rho}=0.366$ 下线性收缩因子 $0.15+1.7\hat{\rho}=0.772<1$ 压至 $10^{-42}\sim 10^{-35}$，且补算零 BP 的 $X_A$ 局部参照基线（`50.97% / 50.15%`）与排除自配对的 $\hat{\rho}_{\mathrm{pair}}$ 反事实（翻转 `ELD cal` $p=0.0404>0.025$）彻底澄清了效应边界。
4. **适用边界**：`EXP-R21-01` 四项精确理论定理与 `EXP-R21-02` `65,536` 表角点凸支配证书严格成立于各自数学模型；实证结论严格限定为开发集机制诊断与预注册负结果（两实验前置/断言短路，独立补算 `G4–G7` 均为 `0/4` 通过），全部确认留出集 `100% SEALED_NOT_RUN`。
5. **最有解释力的一张图**：[fig_r21_diagnostic_mechanism.pdf](fig_r21_diagnostic_mechanism.pdf) / [fig_r21_diagnostic_mechanism.png](fig_r21_diagnostic_mechanism.png)（面板 A 展示双重零增益下 $(2s-1)_+/60$ 收益与 $(0.50, 0.857466)$ 交叉熵连续删除带；面板 B 展示四套真实双子系统传感器上 `KB1 == B0`、`Wrist4` `KB1 > C1` `+1.95 pp` 及连续 `P1` 常数退化；面板 C 展示 `65,536` 表角点零违背证明与 $N=6,000$ 固定全局优势 `55%` 下 `KB1` 对 `CE1/CE2/B0` 的分离；面板 D 展示双百节点传感网未来日配对差值区间、`KB1 >= P4` 与阻尼 BP 收缩边界）。

---

## 三、本轮候选全表（按实测、仅有构造、文献已覆盖、待测四类状态划分）

| 候选标识与题目 | 盲评初排（`0%` 资产权重） | 查重后状态分类 | 科学裁决与下一步处置 |
| :--- | :---: | :---: | :--- |
| **`R21_BLIND_P1`（`EXP-R21-01`）**：接收端边信息下零预测增益变量的有限码率编码价值、联合混淆行动充分性与交叉熵删除区间 | 第 1 名（`86.85`） | **已实测（A 级四项精确定理与 `729,088` 解码器核验确认 + 四套真实双子系统 `fit` `KB1==B0` 与平滑 `0-1` 常数退化诊断）** | **保留双重零增益反例、行动充分性交集充要判据、同边缘 World A/B 分岔与 `85` 位交叉熵临界根；归档当前同集拟合实证线**（补算 `0/4` 过 `G4–G7`，确认集封存） |
| **`R21_BLIND_P4`（`EXP-R21-02`）**：有限两比特顶点编码下的分布式二元语义同步、`65,536` 表角点凸支配不等式与空间弧集中反例 | 第 2 名（`86.35`） | **已实测（A 级 `65,536` 表角点零违背证书确认 + `PEMS-SF` 微弱配对正差 `+0.48 pp < 3.00 pp`、零开销 `KB1` 追平 `P4` 与零 BP 局部参照基线反超）** | **保留全部 `65,536` 张 `2-bit` 表角点凸支配证书与 $N=6,000$ 固定全局优势标度证据；归档当前合成环弦阻尼 BP 实证线**（补算 `0/4` 过 `G4–G7`，确认集封存） |
| **`R21_BLIND_P3`**：流式在线学习中延迟事后监督跨越发送端缓存淘汰期限的适应风险跃迁 | 第 3 名（`80.90`） | **仅有构造 + 条件储备项（缺公开不可重建瞬时残差日志）** | 完整归档盲评闭式资源界 $I_{k,f,b}^\star=\sum_{i=1}^{\min(N,k,2^f b)}p_{(i)}$ 与 $N=3$ 互信息—准确率反转定理，不以人工注入残差替代真实数据 |
| **`R21_BLIND_P2`**：相关到达下多发送端逐端安全异步升级的过渡码率能垒 | 第 4 名（`77.55`） | **仅有构造（被盲评零载荷版本化同步切换 / $1/K$ 分批迁移消解）** | 记录 $q_{\mathrm{acc}}^\star=3/8\ne q_{\mathrm{MI}}^\star\approx 0.2538$ 解析结论后缩题归档 |

---

## 四、数据覆盖范围、复算入口与第 22 轮（开放科研探索第 7 轮）正在执行的任务

- **数据覆盖与封存审计**（详见 [R21_split_verification_report.json](../audits/R21_split_verification_report.json)［SHA-256 `6a5a39202fe2...`］与 [DATASETS.csv](../../../DATASETS.csv)）：
  - **`DS-EXT-UCI-HYDRAULIC-447`**（全新引入）：`36` 个完整全因子 40 循环物理宏扫描（`fit=9 / cal=9 / val=12` 宏扫描共 `1,200` 循环已评，硬件精确 $I(Y_{\mathrm{Valve}};U_{\mathrm{Cooler/Accum}})\equiv 0$，披露同设备相邻扫描间隔与 `Accum` 比例跨期变化 `R21-F39`；`confirm_holdout=6` 宏扫描 `240` 循环［`0` 特征解析，SHA-256 `fd294c6c913a...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-UCI-WISDM-507`**（全新引入）：`51` 名独立受试者同手表三轴加速度计+陀螺仪 `<50 ms` 纳秒同步流与 `>=4.0s` 段内清空护城河（`fit=13 / cal=12 / val=16` 人每套件 `2,624` 窗已评，披露变步长 FFT/Jerk 与两套件共享受试者边界 `R21-F40`；`confirm_holdout=10` 人［`0` 特征解析，SHA-256 `9887c6840015...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-UCI-PEMS-SF-204`**（全新引入）：经 `randperm` 逆置换还原真实时间序的 `440` 个湾区 `963` 传感器观测日与 `10/10/12` 观测日清空护城河（`fit=100 / cal=80`［`20` 队列］`/ val=128`［`32` 队列］已评，披露 `10` 处星期跳空、整日相干筛选与合成环弦调度边界 `R21-F15, F24, F36`；`confirm_holdout=100` 观测日［`0` 矩阵解析，SHA-256 `1ee60b9780fa...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-UCI-ELD-GRID-321`**（全新引入）：仅依 `fit` 期 $\ge 98\%$ 正负荷筛选的 `329` 户葡萄牙智能电表 `2013–2014` `730` 日序列与 `14` 天两周清空护城河（`fit=150 / cal=120`［`20` 队列］`/ val=192`［`32` 队列］已评，披露 `125/329` 户全时步严格正值与自配对 $1/N$ 相关偏置敏感性 `R21-F01`；`confirm_holdout=226` 日［`0` 负荷解析，SHA-256 `7a4dff706896...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-UCI-STEEL-ENERGY-851`**（全新引入未触碰备选集）：韩国光阳钢铁厂 `35,040` 条十五分钟能耗集（原始 ZIP SHA-256 `d82d28b33780...`），保持 `100%` 零运行未触碰备选封存。
- **可独立重现与复算命令**（在仓库根目录执行，全程零确认集访问）：
  ```bash
  python experiments/r21_exact_stats.py
  python scripts/prepare_and_verify_r21_datasets.py --verify-only
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/run_exp_r21_01.py
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python experiments/exp_r21_02_vertex_coding_semantic_sync/run_exp_r21_02.py
  python scripts/plot_r21_diagnostic.py
  ```
- **原始结果与审计档案路径**：
  - 预注册协议、查重矩阵、公开选题记录（含 `R21-F01..F50` 勘误）与独立法医终审：[R21_S4_PREREGISTERED_PROTOCOL.md](../protocols/R21_S4_PREREGISTERED_PROTOCOL.md) · [R21_dedup_and_literature_matrix.md](../literature/R21_dedup_and_literature_matrix.md) · [R21_OPEN_TOPIC_SELECTION_RECORD_zh.md](R21_OPEN_TOPIC_SELECTION_RECORD_zh.md) · [R21_S5_independent_audit_dev.md](../confirmation/R21_S5_independent_audit_dev.md)
  - `EXP-R21-01`：[summary_dev.json](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/frozen_params_dev.json) · [track_a_world12_and_ce_threshold_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/track_a_world12_and_ce_threshold_dev.csv) · [track_a_world_ab_equal_marginal_bifurcation_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/track_a_world_ab_equal_marginal_bifurcation_dev.csv) · [four_suite_sufficiency_overview_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/four_suite_sufficiency_overview_dev.csv) · [per_sweep_hydraulic447_metrics_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/per_sweep_hydraulic447_metrics_dev.csv) · [per_subject_wisdm507_metrics_dev.csv](../experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/per_subject_wisdm507_metrics_dev.csv)
  - `EXP-R21-02`：[summary_dev.json](../experiments/exp_r21_02_vertex_coding_semantic_sync/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r21_02_vertex_coding_semantic_sync/frozen_params_dev.json) · [track_a1_exhaustive_65536_corner_bounds_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/track_a1_exhaustive_65536_corner_bounds_dev.csv) · [track_a2_spatial_arc_vs_global_phase_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/track_a2_spatial_arc_vs_global_phase_dev.csv) · [per_cohort_pems963_sync_metrics_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/per_cohort_pems963_sync_metrics_dev.csv) · [per_cohort_eld329_sync_metrics_dev.csv](../experiments/exp_r21_02_vertex_coding_semantic_sync/per_cohort_eld329_sync_metrics_dev.csv)
- **下轮（第 22 轮 · 开放科研探索第 7 轮 & 第六周期 `R21–R24` 第 2 轮）正在执行的任务**：
  - 在本轮阶段 4–5 运行期间，已在中性空临时目录并行完成第 22 轮阶段 A 四间零背景 `xhigh` 盲选题室（`4/4` 室 `0` 次本地 Shell 调用，合计 `1,428` 行、`75,127` 字节，匿名包 `packet_sha256 = e03420e71b7214ca147d644d84580cbec4f5685809c654efbf5318559719d528`）与阶段 B 无项目背景 `0%` 本地资产权重独立 `xhigh` 盲评只读锁盘（`1,225` 行、`44,673` 字节，`0` 次本地 Shell 调用，`review_sha256 = 4b2ae0400f81a2ff9f0f392b537e7b2d548e8dee012e6aef254d8a1cdc777096`）；
  - 本轮白名单推送并完成 `git ls-remote` 核验后，立即在最新远端发布 SHA 之上执行第 22 轮阶段 A+B 五份原稿（`119,800` 字节、`320/320` 位 SHA-256）逐字节恒等 Git 锚定，随后严格执行跨 21 轮历史查重与植入本轮阶段 5 三项 P0 方法学准则的高判别实验。
