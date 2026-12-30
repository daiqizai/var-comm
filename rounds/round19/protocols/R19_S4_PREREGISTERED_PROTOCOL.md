# 第 19 轮阶段 4 事前锁定预注册实验协议（`R19_S4_PREREGISTERED_PROTOCOL.md`）

- **轮次与性质**：第 19 轮（`round19`，开放科研探索第 4 轮 · 第五周期第 3 轮）
- **查重前阶段 A+B 逐字节恒等 Git 锚定提交**：`3c146b8eb817f79b768dcf7ad19b8c27eef1232e`
- **零重叠划分证书**：[R19_split_verification_report.json](../audits/R19_split_verification_report.json)（SHA-256 `bf44fbe79dcd79fbe73fecd78dfc2f43965da73950d4719d849f58b886ca8bdd`）
- **第 18 轮阶段 5 审计整改强制执行条款（`R18-F01..F46`）**：
  1. **全历史与本轮 `confirm_holdout` 进程级硬阻断及退出后持久化（`R18-F03/F04`）**：两项实验全程在 `HoldoutZeroAccessMonitorR19(forbidden_substrings=("confirm_holdout",))` 监控下运行（同时拦截 `builtins.open`、`io.open`、`Path.open` 与 `os.open`），且必须在退出上下文完成最终 `/proc/self/fd` 扫描**之后**调用 `export_audit_record(require_exited=True)` 写入 `summary_dev.json`（如实注明其覆盖范围为进程级 Python/`os.open`/FD 检查，不冒充内核 ptrace）。
  2. **前置门禁与可执行断言双重短路保护（`R18-F06/F07`）**：`run_confirmatory_stage_with_short_circuit_r19` 同时检查 `prerequisite_all_passed` 与 `executable_assertions_passed`（全部预算与零泄漏因果断言均须返回实时测量的非布尔数值见证）；任一未过则确认性回调调用次数严格为 `0` 且 `holdout_opening_requested = False`。
  3. **协议正文、可执行 JSON 与运行器代码 100% 精确一致及基率可达性校验（`R18-F12/F13/F16/F17/F46`）**：所有维度、码本容量、桶上限、超额阈值与抽样规模在本文正文、下方 `R19_EXECUTABLE_CONSTANTS_JSON` 及运行器代码中逐字一致，并由 `verify_non_collapse_against_baserate_r19` 硬校验超额阈值严格小于 $1 - \mathrm{baserate}$。
  4. **零标签泄漏、100% 全局对称穷举与凸优化收敛梯度留痕（`R18-F14/F15/F20/F23/F38`）**：测试期接收端与发送端输入均绝对不含真实标签 $Y$（通过实时翻转 `Y_val -> 1 - Y_val` 或擦除对端未来特征校验 `0` 预测漂移），两数据集全样本双次独立推理不一致率严格为 `0.0`，且全部 L2 正则逻辑回归优化器均采用多起点 L-BFGS-B 求解并验证最大无穷范数梯度 $\|\nabla L\|_\infty \le 10^{-6}$。

---

## 一、`EXP-R19-01`（盲选 `P-1`：未知下游查询下的选择性补传前缀编码 vs 首包独立最优性）

1. **核心科学问题与竞争解释**：
   - *解释甲（接收端停止策略不足或首包近似并列解经验选码不稳定）*：固定完整信源码本不变时，首包按独立任务性能最优选择并不会系统性损失后续通信决策信息；观察到的选择性补传差距要么在配备交叉拟合监督补传收益估计器（`CLIC` `arXiv:2612.13387` 式 8）后消失，要么在保留首包准确率统计容忍区间内的近似最优候选择优（盲评杀手基线 `KB1`）或显式发送 `1-bit` 可纠错标记（盲评杀手基线 `KB2`）后消除。
   - *解释乙（固定预算任务价值与后续选择性补传决策价值的严格冲突）*：当多问题信源同时包含“补传完整码字可纠正的截断误差”与“完整码字下仍不可消除的固有信源歧义”，且仅允许比例 $b = 3/8$ 的交互获得补传时，最大化首包独立任务准确率的前缀划分会合并两类同置信度样本，压平条件补传收益分布 $G(M_1, Q)$ 的上分位尾部；即便所有前缀均配备相同的 5 折交叉拟合 `CLIC` 增益估计器并在全部 `2,450` 种可行前缀上零近似全局寻优，面向选择性补传的前缀重排仍能在完全相同的完整码本与序列化比特成本下稳定超越 `B0`、`KB1` 与 `KB2`。
2. **三轨道实验与盲评杀手基线矩阵**：
   - **轨道 A（精确有理数穷举与有限样本选码不稳定性分解）**：
     - 对五状态二问题信源穷举全部 `32` 种 `1-bit` 首包映射：验证 $q=1/2, b=3/8$ 时编码 A 与编码 B 具有完全相同的首包分布、后验 $P(Y=1\mid M_1)=(1/3,4/5)$、首包准确率 `75.00%`、完整包准确率 `87.50%` 与随机补传准确率 `79.6875%`（且全局最小条件熵为 `~0.60684 bits` vs A/B 的 `~0.79557 bits`），但最优选择性补传准确率相差精确 **`5.00 pp`**（`87.50%` vs `82.50%`）；
     - 扫描精确有理数网格验证盲评推导的**连续严格冲突区间 $\frac{7}{16} < q < \frac{1}{2}$**（其中 $q = 23/50 = 0.46$ 时编码 A 首包准确率 `74.00% < 76.00%`，但其选择性补传准确率 `86.500%` 严格超越**全部**首包最优编码的统一上界 `85.375%` 达精确 **`1.125 pp`**），以及歧义消除概率 $t\in[0,1]$ 负对照分段闭合曲线（$t=1$ 时差距归零）；
     - 在 $N\in\{512, 2048, 8192, 32768\}$ 各 `1,000` 次有限样本学习模拟中同时运行“单样本单问题标注”与盲评发现的“单样本双问题标注 + `1-SE` 近似最优择码”，定量拆解总体严格冲突（`1.125 pp`）与并列解选码不稳定性。
   - **轨道 B1（主实证集 `DS-EXT-UCI-DRUG-373`：`12` 维特征、`12` 道物质十年使用二元问题，`fit=557`, `cal=360`, `val=600` 名唯一受访者）** & **轨道 B2（工业伴随集 `DS-EXT-UCI-STEEL-FAULTS-198`：`27` 维特征、`8` 道钢板缺陷质检二元问题，`fit=601`, `cal=360`, `val=620` 块唯一物理钢板）**：
     - **严格冻结同一完整信源码本（`0` 完整表示差异）**：仅在 `fit` 上标准化特征、训练 $J$ 个 L2 正则逻辑回归头（`logistic_l2_reg = 1`，3 起点 L-BFGS-B）并在标准化多问题对数赔率空间运行 `32` 起点 k-means++ 冻结 $K = 8$（`3-bit`）完整信源码本 $Z_{\mathrm{full}}(X)\in\{0..7\}$ 及完整包预测表 $\hat{y}_{\mathrm{full}}(z,q)$。
     - **100% 对称穷举全部 `2,450` 种固定长度 `2-bit` 首包 + `2-bit` 无损补充包前缀（`0` 搜索不对称）**：穷举将 $K=8$ 个完整码字划分为至多 $4$ 个首包前缀桶且**每个桶大小 $\le 4$** 的全部 **`2,450` 种规范前缀划分** $\pi:\{0..7\}\to\{0,1,2,3\}$。因任意桶内至多 `4` 个完整码字，首包恒为固定长度 `2.0 bits`，按需补充包恒为固定长度 `2.0 bits`（桶内条件索引，100% 无损恢复 $Z_{\mathrm{full}}$），反向请求反馈恒为 `1.0 bit`；在主补传比例 $b = 3/8 = 0.375$ 下，所有方法精确前向有效载荷恒为 `2.75 bits`、总序列化开销恒为 **`3.75 bits`**（同时扫描完整预算网格 $b\in\{0, 1/8, 2/8, 3/8, 4/8, 5/8, 6/8, 1\}$）。
     - **每个前缀统一配备 `fit` 5 折交叉拟合 `CLIC` 监督增益估计器** $\hat{G}_{\mathrm{CLIC}}^{(\pi)}(m_1, q)$，仅在 `fit+cal` 上选定并冻结五种方案后在 `val` 上一次性配对评测：
       1. `P1_AdaptiveGainPrefix_CLIC`：在 `cal` 上最大化 $b=3/8$ `CLIC` 选择性补传准确率的前缀；
       2. `B0_FirstPacketOpt_CLIC`：在 `fit+cal` 上最大化首包独立任务准确率的前缀 + `CLIC` 补传；
       3. `C_MinBCEFirstPacket_CLIC`：在 `cal` 上最小化首包独立交叉熵的前缀 + `CLIC` 补传；
       4. **`KB1_NearOptFirstPacket_CLIC`（盲评头号杀手基线）**：保留首包独立准确率落在 `B0` 统计容忍区间 $\max(1.0\cdot\mathrm{SE},\, 0.50\text{ pp})$ 内的全部近似最优前缀，从中选出 `cal` 上 `CLIC` 自适应准确率最高者；
       5. **`KB2_ExplicitCorrectabilityBit_CLIC`（盲评二号杀手基线）**：第 1 比特传 `fit` 最优 `1-bit` 首包任务划分，第 2 比特显式传各桶内按跨问题平均可纠错收益二分的高/低可纠错标记（满足桶大小 $\le 4$，完全同码率）+ `CLIC` 补传；
       6. 另附接收端停止策略对照（`B0` 置信度延迟、`B0`/`P1` 随机补传负对照）以及按 `fit` 完整包清晰度二分的低歧义问题半集 vs 高歧义问题半集机制拆解。
3. **预注册门禁（`G1..G7`，按独立受访者 / 独立物理钢板聚类，全部通过方可申请解封确认集）**：
   - `G1`（零重叠与零确认集触碰）：`drug373` 与 `steel198` 跨四划分 ID 及特征 SHA-256 交集均为 `0`，且 `HoldoutZeroAccessMonitorR19` 退出后核验零违规；
   - `G2`（双数据集非坍缩、优化收敛与 `100%` 全样本重复性）：`drug373` 与 `steel198` 在 `cal` 上的完整码本 $K=8$ 多问题准确率均超出各自多数类基率至少 `5.0 pp`（`1/20`），全部逻辑回归头 $\|\nabla L\|_\infty \le 10^{-6}$，且 `val` 全样本双次推理不一致率均为 `0.0`；
   - `G3`（最低统计功效）：`drug373 val` `600` 名独立受访者上 `P1` 与 `B0` 的非零差异受访者数 $\ge 25$；
   - `G4`（主数据集超越首包最优编码）：在 `drug373 val`（$b=3/8$，总序列化 `3.75 bits`）上，`P1_AdaptiveGainPrefix_CLIC` 相对 `B0_FirstPacketOpt_CLIC` 的精确等预算平均准确率提升 $\ge 1.00\text{ pp}$（`1/100`），受访者聚类单侧 97.5% LCB $>0$、单侧符号翻转 $p\le 0.025$，且因果 `cal` 阈值口径下 97.5% LCB 亦 $>0$；
   - `G5`（击败盲评近似最优首包择码杀手基线 `KB1`）：在 `drug373 val` 上，`P1_AdaptiveGainPrefix_CLIC` 相对 `KB1_NearOptFirstPacket_CLIC` 平均准确率提升 $\ge 0.50\text{ pp}$（`1/200`），单侧 97.5% LCB $>0$ 且单侧 $p\le 0.025$（若 `KB1` 消除差距至 $<0.50\text{ pp}$，则诚实判定有限样本近似并列解择优已足以解决自然任务瓶颈，拒绝解封确认集）；
   - `G6`（击败显式可纠错位基线 `KB2` 且通过随机补传负对照）：在 `drug373 val` 上，`P1_AdaptiveGainPrefix_CLIC` 相对 `KB2_ExplicitCorrectabilityBit_CLIC` 提升 $\ge 0.50\text{ pp}$（97.5% LCB $>0$，$p\le 0.025$），且随机补传下的 `|P1 - B0|` 幅度不超过选择性补传收益的一半；
   - `G7`（跨领域工业钢板伴随集复现）：在 `steel198 val`（`620` 块物理钢板）上，`P1_AdaptiveGainPrefix_CLIC` 相对 `B0_FirstPacketOpt_CLIC` 提升 $\ge 1.00\text{ pp}$（97.5% LCB $>0$，$p\le 0.025$）且相对 `KB1` 的 97.5% LCB $>0$。

---

## 二、`EXP-R19-02`（盲选 `P-3`：接收端非同步单侧升级、无差异样本重新分组与三世界不可保护边界）

1. **核心科学问题与竞争解释**：
   - *解释甲（接收端解码失配，或低旧版决策差异样本仅代表低历史改码代价而非未来升级风险，简单旧后验量化 `KB1` 已占优）*：升级退化在接收端执行 `Generative Decompression`（`arXiv:2602.03505`）式的有监督最优条件融合重训后即基本消失；即便存在压缩接口损失，如盲评第三升级世界定理与第 4.6 节所指出，$|d_0(x)|$ 小只说明“改动历史代价低”而非“包含未来所需信息”，直接量化发送端独立旧后验 $P(Y=1\mid X)$（`KB1_OldPosteriorQuantizer`）或等改码率随机化即可匹配甚至击败针对无差异样本的重新分组。
   - *解释乙（历史信源分组互补性抵消与前瞻性无差异样本重分组保护）*：即使每个升级接收端 $V_m$ 在完整观测下更强且对 $(M, V_m, Y)$ 完成最优条件融合重训，针对旧接收端 $U$ 训练的 `1-bit` 编码仍会因合并旧版无差异样本而损失升级收益；仅凭旧版训练数据识别低 $|d_0(x)|$ 样本并沿正交动态轴重新分组，可在旧版性能下降 $\le 0.50\text{ pp}$ 的约束下，比等改码率随机化与旧后验量化 `KB1` 显著降低跨未知升级族的最坏情况压缩损失 $\max_m \Delta_{\mathrm{compression}}(m)$。
2. **三轨道实验与盲评三世界 / 杀手基线矩阵**：
   - **轨道 A（精确有理数 16 编码穷举与盲评三世界不可保护边界定理）**：
     - 穷举四状态信源全部 `16` 种确定性 `1-bit` 编码及扰动唯一最优变体（`58.25% -> 55.00%` vs `57.75% -> 70.00%`），精确验证 $P(Y,A,U)\equiv P(Y,B,U)$ 与 $P(A,U,V)\equiv P(B,U,V)$ 逐格恒等、三阶矩 $\mathbb{E}[YMV]=0.4p$、分段路径 $A_V(p)$ 与最小改码率 $D_{\min}=20\%$；
     - 精确验证**盲评第三升级世界 $s^{(3)}=(0.50,-0.30,-0.30,0.50)$**（所有条件概率 $\in[0.01,0.99]$、逐状态 $|s_x^{(3)}|\ge |r_x|$、完整 $X$ 准确率同为 `70%`）下**全部严格保持旧联合分布的随机编码 $p\in[0,1]$ 恒满足 $A_V^{(3)}(p)\equiv 55.00\% < 58.00\%$**，而放宽消息分布兼容性的 **`KB1_OldPosteriorQuantizer`** 在旧版达 `58.00%` 且在三个升级世界分别达 **`63.00% / 63.00% / 58.25%`**！
   - **轨道 B1（主实证队列 `DS-EXT-UCI-HARTH-779-EXT31`：`31` 名健康成人右大腿发送端 $X\in\mathbb{R}^{12}$ + 下背部接收端 $S_{\mathrm{rx}}\in\mathbb{R}^{12}$，`8.0s` 护城河，按人隔离 `fit=7`, `cal=4`, `val=14` 名未见受试者）** & **轨道 B2（高龄长者伴随队列 `DS-EXT-UCI-HAR70PLUS-780`：`18` 名 70–95 岁长者相同双传感器，`4.0s` 护城河，按人隔离 `fit=4`, `cal=2`, `val=8` 名未见长者）**：
     - **严格前瞻性时间隔离**：旧接收端 $U\in\{0,1\}$ 为仅基于 `fit` 下背部静态倾角与幅值均值 `back_12[:, [0, 6]]` 训练的 `1-bit` 低功耗姿态判别器；发送端**在接触任何升级接收端 $V_1..V_6$ 之前**，仅利用 `fit`（并在 `cal` 校验旧版容忍度 $\le 0.50\text{ pp}$）训练并永久冻结 6 套固定长度 `1-bit` 编码器（外加 `2-bit` 码率扩展对照与接收端保留 $U$ 的双版本融合上界）：
       1. `B0_OldTaskOpt_Frozen`：最大化旧版 $(M,U)$ 联合融合准确率的经验贝叶斯最优 `1-bit` 编码 $M_0(x)=\mathbf{1}\{\hat{d}_0(x)\ge 0\}$；
       2. `P3_Indifferent_OrthoRegroup`：仅在 `fit` 低决策差异样本池 $|\hat{d}_0(x)|\le \tau_{\mathrm{indiff}}$（池上限 `50%`，目标改码率 $\rho = 25\%$，`cal` 旧版退化 $\le 0.50\text{ pp}$）上沿与 $\hat{d}_0$ 正交的大腿动态第一主轴确定性重分组（另附 `P3b_Indifferent_Random50` 同切片 $p=0.5$ 随机重分组诊断）；
       3. `C1_EqualRate_UniformRandom`：在全样本上以与 `P3` 完全匹配的经验改码比例均匀随机翻转码字；
       4. `C2_HighSensitivity_NegControl`：在最高 $|\hat{d}_0(x)|$ 敏感切片上做等比例重分组的反向负对照；
       5. **`KB1_OldPosteriorQuantizer`（盲评头号杀手基线）**：直接量化发送端独立后验 $\mathbf{1}\{\hat{P}_{\mathrm{fit}}(Y=1\mid X=x)\ge 0.5\}$；
       6. `Rate2Bit_PosteriorQuartile`（`2-bit` 码率扩展检验）与 `UB_DualVersion_B0_RetainU`（接收端同时保留旧 $U$ 与新 $V_m$ 的双版本融合上界）。
     - **6 种未见接收端单侧升级族 $\{V_1..V_6\}$ 与最优 `Generative Decompression` 重训**：覆盖三轴下背部姿态（`V1`）、动态振幅（`V2`）、50Hz 冲击率与高频谱比（`V3`）、姿态加频谱（`V4`）、9 维全动态冲击（`V5`）与完整 12 维下背部特征替换 $U$（`V6`）。对每一满足完整观测不退化的升级 $V_m$ 与每一冻结编码 $M$，接收端均在 `fit+cal` 上对 $(M, V_m, Y)$ 执行按码字条件化的多起点凸 L2 逻辑回归最优重训（$\|\nabla L\|_\infty \le 10^{-6}$），在每位未见 `val` 受试者上测量盲评第 4.6 节定义的主指标——**压缩接口升级损失**：
       $$\Delta_{\mathrm{compression}}(i, m; e) = \big[A_{V_m}^{(i)}(X) - A_U^{(i)}(X)\big] - \big[A_{V_m}^{(i)}(e(X)) - A_U^{(i)}(e(X))\big]$$
       及其跨合格升级族的最坏情况值 $\max_{m} \Delta_{\mathrm{compression}}(i, m; e)$。
3. **预注册门禁（`G1..G7`，按未见人类受试者聚类并采用精确 $2^N$ 折半查找符号翻转，全部通过方可申请解封确认集）**：
   - `G1`（跨受试者与跨队列零重叠及零确认集访问）：`harth779`（31 人）与 `har70plus780`（18 人）跨四划分及跨队列受试者交集均为 `0`，确认集受试者浮点采样解析行数为 `0`，且 `HoldoutZeroAccessMonitorR19` 退出后核验零违规；
   - `G2`（双队列非坍缩与 `100%` 全样本重复性）：两队列发送端 `cal` 准确率均超出多数类基率至少 `10.0 pp`（`1/10`），全部融合优化器 $\|\nabla L\|_\infty \le 10^{-6}$，且 `val` 全窗口双次编码不一致率为 `0.0`；
   - `G3`（未见受试者最低统计功效）：`harth779 val` `14` 名未见受试者上 `P3` 与 `C1` 最坏升级压缩损失差的非零受试者数 $\ge 10$（精确符号翻转理论下限 $p_{\min}\le 2^{-10} < 0.001$）；
   - `G4`（旧版兼容约束下击败等改码率随机化）：在 `harth779 val`（$N=14$ 人）上，`P3_Indifferent_OrthoRegroup` 相对 `B0` 的平均旧版准确率下降 $\le 0.50\text{ pp}$（`1/200`），且将最坏升级压缩损失 $\max_m \Delta_{\mathrm{compression}}$ 相对 `C1_EqualRate_UniformRandom` 降低至少 `1.00 pp`（`1/100`），受试者聚类单侧 97.5% LCB $>0$、精确 $2^{14}$ 单侧符号翻转 $p\le 0.025$（同时相对 `B0` 单侧 97.5% LCB $>0$）；
   - `G5`（击败盲评旧后验量化杀手基线 `KB1_OldPosteriorQuantizer`）：在 `harth779 val` 上，`P3_Indifferent_OrthoRegroup` 将最坏升级压缩损失相对 `KB1_OldPosteriorQuantizer` 再降低至少 `1.00 pp`（`1/100`），单侧 97.5% LCB $>0$ 且精确 $2^{14}$ 单侧符号翻转 $p\le 0.025$（若 `KB1` 持平或反超 `P3`，则诚实裁定盲评“旧后验量化足以消除对旧接收端特异耦合”的反方解释获胜，拒绝解封确认集）；
   - `G6`（码率扩展与双版本保留理论边界验证）：在 `harth779 val` 上，提高码率至 `2-bit`（`Rate2Bit_PosteriorQuartile`）以及接收端保留旧输出 $U$（`UB_DualVersion_B0_RetainU`）的最坏升级压缩损失均低于 `1-bit B0_OldTaskOpt_Frozen`；
   - `G7`（跨年龄高龄长者队列复现）：在 `har70plus780 val`（$N=8$ 名未见 70–95 岁长者）上，`P3_Indifferent_OrthoRegroup` 相对 `C1_EqualRate_UniformRandom`（单侧 97.5% LCB $>0$ 且精确 $2^8$ 单侧 $p\le 0.025$）及相对 `KB1_OldPosteriorQuantizer`（单侧 97.5% LCB $>0$）均保持同向正改善。

<!-- R19_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP-R19-01": {
    "experiment_id": "EXP-R19-01",
    "full_codebook_k": 8,
    "first_packet_bits": 2,
    "supplement_packet_bits": 2,
    "max_prefix_bucket_size": 4,
    "num_exhaustive_feasible_prefixes": 2450,
    "feedback_bits": 1,
    "primary_refinement_fraction_b": "3/8",
    "drug373_feature_dim": 12,
    "drug373_num_questions": 12,
    "drug373_val_respondents": 600,
    "steel198_feature_dim": 27,
    "steel198_num_questions": 8,
    "steel198_val_plates": 620,
    "clic_cv_folds": 5,
    "kmeans_restarts": 32,
    "logistic_l2_reg": "1/1",
    "kb1_near_opt_se_multiplier": "1/1",
    "kb1_min_tol_acc": "1/200",
    "min_excess_over_baserate_drug": "1/20",
    "min_excess_over_baserate_steel": "1/20",
    "min_discordant_units": 25,
    "min_adaptive_gain_over_b0": "1/100",
    "min_adaptive_gain_over_kb1": "1/200",
    "min_adaptive_gain_over_kb2": "1/200",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  },
  "EXP-R19-02": {
    "experiment_id": "EXP-R19-02",
    "primary_sender_bits": 1,
    "rate_scaling_check_bits": 2,
    "target_recode_fraction_rho": "1/4",
    "indifferent_pool_fraction": "1/2",
    "max_old_version_acc_drop_tol": "1/200",
    "num_unseen_receiver_upgrades": 6,
    "harth779_val_subjects": 14,
    "har70plus780_val_subjects": 8,
    "thigh_feature_dim": 12,
    "back_feature_dim": 12,
    "logistic_l2_reg": "1/1",
    "min_excess_over_baserate_harth": "1/10",
    "min_excess_over_baserate_har70": "1/10",
    "min_discordant_subjects_harth": 10,
    "min_worst_upgrade_relief_over_random": "1/100",
    "min_worst_upgrade_relief_over_kb1": "1/100",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R19_EXECUTABLE_CONSTANTS_JSON_END -->
