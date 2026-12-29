# 第十二轮（第三周期第四轮：前三轮幸存机制 `S1`–`S4` 集中抗压挑战、数据血缘/校准漂移/付费信息价值审计与去留决断专场）一页中文组会摘要

- **轮次与主题**：第 12 轮（第三周期第 4 轮 —— 集中挑战前三轮幸存者 `S1`–`S4`：真实高维连续表示感知矢量量化 vs 嵌套树形量化、Hadamard 等能量旋转物理噪声核 vs 原始空间多中心量化与同信道不均匀保护、以及实测 50 节点 IEEE 802.15.4 多接收端广播轨迹下付费因果空间相关性探测 vs 零反馈重传机会成本决断）
- **预注册锁定与代码锚点**：分支 `explore/semcom-scientific-loop-20261227`（阶段 4 主锁仓提交 `5323fb67329bee0c7b9d54d3662304f66f0ce7e7` 位于 `rounds/round12/experiments/` 生成之前，`EXP-R12-01` 与 `EXP-R12-02` 在主锁仓下一次运行完成且零字节改动；`EXP-R12-03` 在生成摘要前仅对入口文件 `run_exp_r12_03.py` 执行两次窄范围修复 `b1bdab5d5`［一维 Platt 校准器独立 L-BFGS 求解］与 `ebbbcc08ba9ca73369210973a8b4382bf783cbd2`［第 11 轮 CSV 列名对齐］；阶段 5 独立只读 `xhigh` 法医审计逐字节核验 `10/10` 份冻结核心文件相对 `ebbbcc08ba9ca73369210973a8b4382bf783cbd2` 差异为 `0`、`20/20` 项源码登记 SHA-256 一致、`4/4` 份开发集清单 SHA-256 一致、`48/48` 项机读常数与求解器声明一致、全部开发集 CSV 中位统计与 `EXP-R12-03` 全部 `366` 项策略统计及 `6,528` 个 CSV 单元格达 **`0 ULP`** 一致、`396,324` 次策略突发预算核查零违规、留出集消费锁/读取/哈希均为 `0`）
- **核心产物相对路径**：
  - 盲态抗压提案（4 间物理隔离 `xhigh` 盲室，`3,759` 行 12 项挑战提案，`cmd_exec=0`）：[R12_A_sender_stress_proposals.md](../proposals/R12_A_sender_stress_proposals.md) · [R12_B_receiver_stress_proposals.md](../proposals/R12_B_receiver_stress_proposals.md) · [R12_C_channel_stress_proposals.md](../proposals/R12_C_channel_stress_proposals.md) · [R12_D_crossdomain_stress_proposals.md](../proposals/R12_D_crossdomain_stress_proposals.md)
  - 跨十二轮 161 项提案全历史查重与 8 篇全文 PDF 精读矩阵：[R12_dedup_and_literature_matrix.md](../literature/R12_dedup_and_literature_matrix.md)
  - 阶段 3 匿名反方盲审（解析裁决 `#2` 与 `#6`，严格设门放行 `#5 -> E1`、`#3 -> E2`、`#1+#4 -> E3`）：[R12_adversarial_review.md](../reviews/R12_adversarial_review.md)
  - 阶段 4 预注册协议与四数据集零泄漏划分证书：[R12_S4_PREREGISTERED_PROTOCOL.md](../protocols/R12_S4_PREREGISTERED_PROTOCOL.md) · [R12_split_verification_report.json](../audits/R12_split_verification_report.json)
  - 阶段 4 开发集产物：[EXP-R12-01 汇总JSON](../experiments/exp_r12_01_dev_summary.json) / [冻结参数](../experiments/exp_r12_01_frozen_params_dev.json) / [HAR受试者CSV](../experiments/exp_r12_01_har240_dev_per_subject.csv) / [气体批次CSV](../experiments/exp_r12_01_gas224_dev_per_batch.csv) · [EXP-R12-02 汇总JSON](../experiments/exp_r12_02_dev_summary.json) / [冻结参数](../experiments/exp_r12_02_frozen_params_dev.json) / [HAR受试者CSV](../experiments/exp_r12_02_har240_dev_per_subject.csv) / [气体批次CSV](../experiments/exp_r12_02_gas224_dev_per_batch.csv) · [EXP-R12-03 汇总JSON](../experiments/exp_r12_03_dev_summary.json) / [冻结参数](../experiments/exp_r12_03_frozen_params_dev.json) / [Mercator三元组CSV](../experiments/exp_r12_03_mercator_dev_per_triple.csv) / [Mercator日单元CSV](../experiments/exp_r12_03_mercator_dev_per_day_unit.csv)
  - 阶段 5 独立只读法医审计（`2,767` 行，签发 `0/3` 留出集解封授权并登记 `R12-F01..F24`）：[R12_S5_independent_audit_dev.md](../confirmation/R12_S5_independent_audit_dev.md)
  - 出版级四联机制诊断图与第三周期四轮累计导师总报告：[fig_r12_diagnostic_mechanism.pdf](./fig_r12_diagnostic_mechanism.pdf)（及 `300 DPI` 位图 [fig_r12_diagnostic_mechanism.png](./fig_r12_diagnostic_mechanism.png)） · **[R9_TO_R12_SUPERVISOR_REPORT_zh.md](./R9_TO_R12_SUPERVISOR_REPORT_zh.md)**

---

## 一、组会核心五问与科学故事诊断（严格遵循科学故事证据边界准则）

### 最强故事
第三周期前三轮（第 9–11 轮）在零共享随机性（$R_c=0$）输出分布保持与多接收端无线广播中筛出四条局部成立的机制（`S1` 精确后验采样率失真非单调性 vs 最优传输反耦合、`S2` 物理 $\mathrm{BSC}(p)$ 噪声直充生成创新核、`S3` 有限消息完美感知下 `1 -> 2 bit` 增比特关键事实遗忘、`S4` 等边缘送达率广播中的空间擦除相关性决策价值）。第十二轮按第四轮抗压规程，剥离离散手工分布表、各向同性合成源与免费先知相关性假设，在真实高维连续特征与实测 50 节点 IEEE 802.15.4 多接收端广播轨迹上对 `S1`–`S4` 执行集中去留决断。阶段 3 匿名盲审首先在纯代数层面终结了两项脆弱扩展（`#2` 证明允许编码端同成本重分桶 `{0,2}|{1,3}` 或允许粗基线同享 $\mathrm{TV}\le\tau$ 松弛即消解 `S1` 逐簇无损优势，而 `S3` 四态离散表在 $\tau > \tau_{\mathrm{switch}} = \frac{43}{11400} \approx 0.3772\%$ 时因 $K=2$ 自身放弃保事实发生“共同事实坍缩”；`#6` 证明分层编码前缀前向纠错校验子已免费提供同相干块误码率估计，无需牺牲创新载荷发导频），随后三项开发集实测给出了一组高度清晰、正反边界分明的第三周期收官定论：

1. **真实高维连续空间未出现普遍增比特事实遗忘，且强制嵌套树形矢量量化以 `+1.565%` 极低失真代价严格保证事实保留单调不减（`EXP-R12-01`，终止连续遗忘工程主线）**：在 `UCI HAR #240`（`18` 名与 `fit` 不相交受试者，其中 `9` 人在第二轮同源 `HAPT` 开发集中亦完全未见；561 维连续特征）与 `UCI Gas Sensor Array Drift #224`（`6` 个跨月验证批次，128 维连续特征）上，编码器在测试期完全不接触稀有事实标签。体制一（无监督等权量化）的事实保留率 $J_K$ 随 $K=2\to 4\to 8$ 严格单调上升（`HAR` 中位数 `0.1915 -> 0.4245 -> 0.4886`，$\Delta = J_2 - J_4 = -0.2473$）；体制二（任务加权表示 $\lambda=6/5$）虽在 $K=2$ 高效捕获稀有事实（`HAR` 中位数 $J_2 = \frac{18390919}{19395090} \approx 0.9482 \ge 0.25$，`G1` 通过），但从 $K=2\to 4\to 8$ **中位遗忘量精确为 `0`**（$J_4 = 0.9421, J_8 = 0.9418$，四分位区间 `[-0.0710, 0.0000]`，9 名第二轮未见受试者中位数 `-0.000515`；相对 `0.10` 效应门槛仅 `1/18` 为正，精确单侧符号检验 $p = \frac{262143}{262144} \approx 0.999996$；`20 x 11 = 220` 对近优解最坏配对中位数仍为 `0`；`Gas #224` 中位数 `-0.4691`）。更关键的是，强制树形嵌套量化 `B_nested_K4` 在精确有理数算术下满足 `0/18` 与 `0/6` 违背单调性（$J_4^{\mathrm{nested}}\ge J_2$），在 `HAR` 与 `Gas` 上仅付出 **`+1.565%`（`<= 5%`）** 与 **`+0.430%`** 的中位相对失真代价，彻底封死了离散非嵌套遗忘向连续工程系统外推的空间。
2. **Hadamard 等能量物理噪声核在各向同性乘积源上确有严格信息论分离定理，但在真实各向异性连续流形上被原始空间 16 中心量化与同信道不均匀重复全面击败（`EXP-R12-02`，淘汰工程主线、校准保留分离定理）**：理论层面，在等香农容量约束（$m=8$ 次 $\mathrm{BSC}(p_0)$ 物理传输 vs $k=4\text{ bit} / K=16$ 无误数字索引，$R_c=0, \mathrm{TV}=0$）下，物理直充核 `P2` 对一切分离式数字索引方案均存在严格分离：① 在双峰乘积次高斯源（$\sigma_{\mathrm{SG}}^2=1$）上 $D_{\mathrm{phy}}/V = 0.560103 < 0.613706 = 2(1-\ln 2) \le D_{\mathrm{index}}^\star/V$（严格余量 **`+0.053603`**，七阶奇偶重编号 `P3` 恶化至 `1.675875`）；② 在标准八维高斯源上，**正式撤回原求解器遗漏因子 2 的错误下界 `1.306853`（`R12-F01`）**，改采阶段 5 独立证明的球帽重排精确有效下界 $D_{\mathrm{index}}^\star/V \ge 2 - \frac{\lambda_{1/16}^2}{4} = 1.031997 > 1.006944 = D_{\mathrm{phy}}/V$（严格有效余量 **`+0.025053`**）；同时阶段 5 独立完整枚举了 `S3` 容差相变的全部 `440 x 4 = 1,760` 项整数 Bernstein 系数（负系数 `0` 项，`R12-F02`）。然而在真实非各向同性数据（`HAR #240` 前 8 主成分占总方差 `67.05%`，`Gas #224` 占 `86.01%`）上，原始全空间 16 中心量化后验重采样 `D3`（`HAR` `0.5200`、`Gas` `0.0812`）将码字集中切分高方差流形，在 **`18/18` 名受试者（中位差 `-0.4310`）与 `6/6` 个批次（`-0.6292`）** 上一致击败 Hadamard 物理核 `P2`（`0.9622` 与 `0.7066`），且同物理信道 `[3,1,1,1,1,1]` 不均匀奇重复 `D4/D5`（`0.7968` 与 `0.6035`）、Reed–Muller 最优传输 `D7`（`0.9178` 与 `0.6879`）乃至未旋转主成分核 `P1`（`0.8377` 与 `0.6735`）均优于 `P2`；跨受试者冻结部署（层级 B）更出现中位劣势 `-0.5465` 与严重分区总变差漂移（`0.326 ~ 0.610 >> 0.005`）。
3. **在实测 50 节点 IEEE 802.15.4 广播轨迹与机会成本核算下，校准冻结的信息价值策略主动购买 `0` 次回执并精确退化为零反馈双槽动态规划重传（`EXP-R12-03`，淘汰冻结付费探测组合）**：引入 **UC Berkeley / Inria OpenWSN Mercator `lille` 50 节点真实无线广播逐包轨迹**（`509` 组在 `fit` 期满足精确边缘送达率 $q_1,q_2\in[3/4,17/20]$ 且 $|q_1-q_2|\le 1/20$ 的固定射频信道三元组，验证集 `10,689` 个百包突发对应 `420` 次独立物理广播事务，实测空间擦除相关 $\rho=0.4498$）配对 `Tetouan #849` 负荷跃升任务。由于 8 步前瞻探测信息价值（环境 A `0.000057`，环境 B `0.001462` / 精确步长 `0.001384`）严格低于低价回执成本（`0.0146`）与双槽零反馈重传影子收益（`0.02357`），`cal` 冻结选出的主策略 `S8` 在全验证集上理性购买 **`0` 次回执**，逐任务动作与零反馈双槽动态规划重传基线 `S10` 完全恒等（**$\Delta_{\mathrm{net}} = 0.00000$**，7 日移动块置信下界 `0.00000 < 0.015`，$p=1$）。即便纵览全部付费回执策略：单槽付费滤波 `S4` 净亏 `-0.00993`（低价）/ `-0.05373`（高价），最佳稀疏探测 `S6` 仅微赢 `+0.00229 < 0.015`；双槽 `S4` 虽因跨日信道漂移（`fit` $q\approx 0.804 \to$ `val` $q\approx 0.990$）比静态均值共现 `S2` 高 `+0.00468`，但其零校准漂移名义增益仅 `0.00613 < 0.015`（安全半径 $\delta_{\mathrm{safe}}=0$），而在边缘恒定 $q=0.80$ 的环境 A 中，连免费离线状态先知 `S11` 单槽增益也仅有 `+0.00138`，零反馈重传 `S10`（`0.91085`）直接反超付费 `S4`（`0.89615`）达 `+0.01470`；连续与四级离散二次控制动态增益均为负值（`-0.00336` 与 `-0.00071`）。

遵照预注册家族 Holm–Bonferroni 门禁（$p_{\mathrm{adj}}=(1,1,1)$），阶段 5 独立法医审计正式签发 **`HOLDOUT_AUTHORIZATION_DENIED_ALL_THREE_KEEP_PERMANENTLY_SEALED (0/3)`**，本轮全部 4 份确认留出集继续永久封存。跨十二轮（完整三周期）累计登记 **41 套外部公开数据集（`DS-EXT-*`），其中 40 套确认留出集保持 `100% SEALED_NOT_RUN` / 未触碰封存**。

### 这个故事为什么成立
- **关键矛盾**：语义通信研究最容易陷入“把低维离散或各向同性玩具上的漂亮定理直接当作高维真实系统的工程收益”的陷阱——最近率失真感知理论（Tian 2026 `arXiv:2612.11440`, `arXiv:2611.38320`; Jeon et al. 2026 `arXiv:2610.34697`; Yan et al. ICML 2021 `arXiv:2106.02782`）与信息价值路由理论（Subramanian et al. 2026 `arXiv:2612.21516`）分别给出了晶格感知量化、$2e_K(P_X)$ 全局下界和两阶段付费探测准则，但此前尚无实验在同一套零调参协议下同时检验这三条机制能否跨越**连续特征嵌套编码、真实非各向同性协方差几何、以及真实无线链路漂移与重传机会成本**三道工程大关。
- **改变判断的证据**：
  1. **用树形嵌套量化直接测量“消除事实遗忘的真实失真价格”（`EXP-R12-01`）**：不仅证明真实连续任务加权表示下自由量化中位遗忘为 `0`，更用强制嵌套分裂 `B_nested_K4` 给出结构性终局——只需 `+1.565%`（`HAR`）与 `+0.430%`（`Gas`）相对失真代价即可从数学上根绝任何非单调遗忘。
  2. **在同一批受试者上并排放置双峰/高斯理论分离下界与真实各向异性 `D3/D4` 杀手基线（`EXP-R12-02`）**：既保住了等香农容量下物理噪声突破分离式数字瓶颈的严格定理（次高斯 `0.5601 < 0.6137`、高斯 `1.0069 < 1.0320`），又无可辩驳地揭示了真实信号能量集中时（前 8 轴占 `67%~86%`）Hadamard 均匀混轴为何在 `18/18` 名受试者上惨败于原始空间 `k-means++`（`-0.4310`）与不均匀保护（`-0.1585`）。
  3. **把回执开销折算为同预算前向双槽重传（`EXP-R12-03`）**：若只和固定盲策略比，付费回执看似有微弱正增益；一旦放入同预算零反馈动态规划重传 `S10` 与真实 `Mercator` 跨日链路漂移，信息价值比较器当场给出 `0` 次购买的理性裁决。
- **对领域的意义**：为第三周期画上了诚实、干净的句号——**在低维特征矢量量化与标量广播门限问题上，树形嵌套码本、原始流形不规则量化与零反馈重传已几乎吃尽适应红利**；语义通信真正不可替代的主战场，必须转向**接收端持有刚性预训练高维生成先验（如多尺度视觉自回归 `VAR`、结构化文档票据、多跳知识推理与音视频生成模型）且在块擦除下爆发先验—观测冲突与高置信事实幻觉**的第四周期新问题。

### 故事主线
1. **原有判断**：① 第 11 轮离散表 `+20 pp` 增比特事实遗忘可能会在任务加权连续特征的自由 Voronoi 重组中重现；② 用归一化 Hadamard 正交旋转修复第 10 轮轴对齐中位数白化的几何损失后，物理噪声核有望在真实连续数据上击败多中心数字重采样；③ 按 `arXiv:2612.21516` 仅在决策分裂带按信息价值稀疏请求回执，或能以极小探测成本挽回空间相关性广播收益。
2. **意外现象**：① `EXP-R12-01` 任务加权连续量化在 $K=2$ 达到 `0.9482` 高事实保留后，$K=2\to 4\to 8$ 中位遗忘精确为 `0`；② `EXP-R12-02` Hadamard 核虽大幅击败奇偶重编号 `P3`（`+0.4813`），却反而不如未旋转主成分核 `P1`（`0.9622` vs `0.8377`），更在全部 `18/18` 名受试者上输给原始空间 `D3`（`0.5200`）；③ `EXP-R12-03` 信息价值混合策略 `S8` 在全部 `534,450` 次评估任务上购买回执次数恒为 `0`。
3. **竞争解释**：① `E1` 零遗忘是因 $K=2$ 根本没学到事实，还是任务加权子空间在连续欧氏几何中天然保持分割稳定？② `E2` `P2` 输给 `P1` 与 `D3` 是因代码实现失误，还是各向异性谱被 Hadamard 均匀摊平后一阶 Walsh 能量占比 $\zeta_1$ 反而下降？③ `E3` `S8` 零购买是因回执定价过高，还是免费相关性本身的理论信息价值天花板已低于重传影子价格？
4. **判别证据**：见 [fig_r12_diagnostic_mechanism.pdf](./fig_r12_diagnostic_mechanism.pdf) 四联图与阶段 5 审计——面板 `(a)` 显示体制二 $J_2=0.9482 \gg 0.25$ 且 `220` 对近优解最坏中位遗忘仍为 `0`，嵌套树仅付 `+1.565%` 失真即严格单调；面板 `(b)` 与 `exp_r12_02_dev_summary.json` 证实 Walsh 快速变换与 `256x256` 显式矩阵误差仅 `4.44e-16`（`<= 6 ULP`），但真实 `HAR` 数据上 Hadamard 混轴把一阶 Walsh 能量占比从 `P1` 的 `0.5516` 拉低至 `0.3835`，而 `D3` 利用 `561` 维聚簇低维结构将 $D/V$ 压至 `0.5200`；面板 `(c)-(d)` 显示即便在边缘恒定 $q=0.80$ 的环境 A 中离线状态先知单槽增益也仅 `+0.00138`，导致 8 步探测 VoI（`0.00006 ~ 0.00146`）比低价回执与重传影子收益低一个数量级以上。
5. **适用边界与下一步决策**：本轮 4 份留出集永久封存；同步交付第三周期四轮累计导师比较总报告 **[R9_TO_R12_SUPERVISOR_REPORT_zh.md](./R9_TO_R12_SUPERVISOR_REPORT_zh.md)**；立即启动 **第 13 轮（第四周期第 1 轮：面向高维预训练生成先验 `VAR`/VQGAN、结构化文档 `CORD-v2`、多跳推理 `2WikiMultiHopQA` 与多模态序列的全面独立发散）**！

---

## 二、证据地图、主表复算与阶段 5 法医发现（`R12-F01..F24` 全量透明披露）

### 证据地图（核心主张 $\to$ 独立复算实证 $\to$ 严格限制条件）

| 候选 / 实验 ID | 物理独立源规模（开发集 / 永久封存留出集） | 核心对决指标（开发集逐受试者/批次/三元组与日单元精确复算） | 独立复算点估计与四分位区间 / 置信界 | 精确检验统计量 / Holm $p_{\mathrm{adj}}$ | 最终裁决与机制边界定论 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `#2, #6`（阶段 3 盲审代数终结） | 纯代数与整数 Bernstein 证书核验（零算力消耗） | `#2` `S1` 重分桶 `{0,2}|{1,3}` 或同容差粗基线消解逐簇优势；`S3` $\tau_{\mathrm{switch}}=\frac{43}{11400}$ 共同事实坍缩（`1,760` 项 Bernstein 系数全非负）；`#6` 前缀 FEC 校验子免费估计块误码率 | 封闭解析严格裁决 | 不适用 | **阶段 3 盲审解析终结**（保留 $\tau_{\mathrm{switch}}=43/11400$ 相变定理，无需浪费实验位） |
| **`EXP-R12-01`**（`#5` `UCI HAR #240` + `Gas Drift #224` 连续特征感知 VQ vs 嵌套树形 VQ 事实遗忘检验） | `HAR #240`：`fit=6` 人/`1,860` 窗、`val=18` 人/`6,159` 窗［9 人 R2 未见］（留出 `6` 人 `[20,21,25,28,29,30]`/`2,280` 窗与 R2 零交集封存）；`Gas #224`：`fit=2` 批/`1,689`、`val=6` 批/`8,151`（留出 `2` 批/`4,070` 封存） | 体制二（$\lambda=6/5$）自由感知 VQ 事实保留退化 $\Delta = J_2 - J_4$、`220` 对近优解最坏退化、以及嵌套树 `B_nested_K4` 单调性与相对失真代价 | `HAR`：$J_2=\mathbf{0.9482}\to J_4=\mathbf{0.9421}\to J_8=\mathbf{0.9418}$，**中位 $\Delta = 0.0000$**（Q1–Q3 `[-0.0710, 0.0000]`，R2 未见 9 人 `-0.000515`，最坏近优 `0.0000`）；嵌套树 `0` 违背，失真代价 **`+1.565%`**。<br>`Gas`：中位 $\Delta=\mathbf{-0.4691}$，嵌套树代价 **`+0.430%`** | `HAR` 相对 `0.10` 单侧符号检验 $p=\frac{262143}{262144}\approx 0.999996$（加权符号翻转 $p=\frac{131071}{131072}$）；**Holm $p_{\mathrm{adj}}=1$** | **`DENIED`（终止连续遗忘主线）**：`G1, G2` 通过，`G3..G5` 拒绝；连续空间无普遍遗忘且树形嵌套以 `<=1.6%` 代价根除遗忘 |
| **`EXP-R12-02`**（`#3` `UCI HAR #240` + `Gas Drift #224` Hadamard 等能量物理噪声核 vs 原始空间 `k-means++` 与同信道保护） | 同上（两实验仅读取同一冻结只读开发清单，零留出集接触） | 等容量 $m=8$ $\mathrm{BSC}(p_0)$ 物理核 `P2` 相对 `fit` 冻结最佳数字基线 `D3`（原始空间 16 中心量化重采样）及同信道保护 `D4..D7` 的归一化失真优势 $\Delta_{\mathrm{phy}} = (D_{\mathrm{dig}}-D_{\mathrm{P2}})/V$ | **理论分离**：双峰次高斯 `0.560103 < 0.613706`（余量 **`+0.0536`**）；高斯有效重排界 `1.006944 < 1.031997`（余量 **`+0.0251`**，撤回 `1.3069`）。<br>**实测 `HAR`**：`P2` `0.9622` 输 `D3` `0.5200`（**中位 `-0.4310`**，`18/18` 全负）及 `D4` `0.7968`（`-0.1585`）；`Gas`：输 `D3` **`-0.6292`**（`6/6` 全负）；冻结部署 `-0.5465` | `HAR` 与 `Gas` 相对 `+0.02` 单侧符号检验与加权符号翻转均为 $p=1.0$；**Holm $p_{\mathrm{adj}}=1$** | **`DENIED`（淘汰工程主张、校准保留分离定理）**：`G1, G2` 通过，`G3..G5` 拒绝；真实各向异性聚簇流形被原始空间多中心 VQ 统治 |
| **`EXP-R12-03`**（`#1+#4` `OpenWSN Mercator` 50 节点 802.15.4 广播轨迹 + `Tetouan #849` 付费因果空间相关性探测 vs 零反馈重传） | `Mercator`：`509` 组固定信道三元组，`fit=7,126`、`cal=3,563`、`val=10,689` 百包突发［`420` 物理广播事务，跨 3 场次/4 自然日］（留出 `3,563` 突发封存）；`Tetouan`：`168h` 保护带 `val=12,092`（留出 `4,028` 封存） | 双槽低价 $c_L=1/16$ 下 `cal` 冻结信息价值策略 $\gamma^\star=\mathrm{S8}$ 相对冻结最佳零反馈策略 $\gamma_0^\star=\mathrm{S10}$ 的净收益 $\Delta_{\mathrm{net}}$、安全半径 $\delta_{\mathrm{safe}}$ 及二次控制动态增益 | 冻结主终点：`S8` 购买 **`0` 次回执**，逐任务恒等于 `S10`，**$\Delta_{\mathrm{net}} = 0.00000$**（7 日块重抽样 `1/60` 下界 `0.00000 < 0.015`）；双槽 `S4` 相对 `S2` 实测 `+0.00468`（名义零漂移 `0.00613 < 0.015`，$\delta_{\mathrm{safe}}=0$）；环境 A 先知 `+0.00138`；二次控制 `-0.00336 / -0.00071` | 84 任务日相对 `0.015` 单侧检验 $p=1.0$；**Holm $p_{\mathrm{adj}}=1$** | **`DENIED`（淘汰冻结付费探测组合）**：预算零违规，所有付费回执与二次控制均低于 `0.015` 门槛，零反馈重传或静态共现胜出 |

### 薄弱点与阶段 5 独立法医审计登记事项（`R12-F01..F24` 全量坦诚披露）
1. **高斯数字索引下界公式更正与 Bernstein 证书完整枚举（`R12-F01, R12-F02`）**：① `hadamard_phy_core.py` 中双峰乘积次高斯下界 $2(1-\ln 2)\approx 0.613706 > 0.560103$ 完全正确，但辅助**标准高斯**函数误将 $2(1-\frac{2\ln 16}{8})$ 内层的因子 2 遗漏而写出 `1.306853`；阶段 5 审计构造合法 16 消息最大坐标符号重采样方案达到 $D/V = 1.204900 < 1.306853$ 反驳该旧数值，**并独立给出了基于高斯球帽上尾重排的有效严格下界 $D_{\mathrm{index}}^\star/V \ge 2 - \frac{\lambda_{1/16}^2}{4} = 1.031997 > 1.006944$（有效分离余量 `+0.025053`）**——本文与总报告正式撤回 `1.306853` 并统一采用双峰次高斯界与阶段 5 有效高斯重排界；② 原代码仅检验了 `S3` 相变端点恒等式，阶段 5 审计已独立跑完 `440 x 4 = 1,760` 项整数 Bernstein 系数完整枚举（最小系数 `0`，最大 `455,101,800`，负系数 `0` 项）。
2. **`EXP-R12-03` 错位对照离线属性、无线物理独立单位与策略恒等边界（`R12-F03..F10, R12-F21, R12-F22`）**：① `S12` 采用整列循环平移 `np.roll(..., 37)` 在双槽模式下会接触原始时间轴未来奇数槽包结果，必须严格界定为**破坏即时空间共现的离线反事实对照**而非在线严格因果策略（`R12-F03, F04`）；② `Mercator` 验证集 `509` 组三元组共享 `420` 次物理百包广播事务、横跨 `3` 个采集场次 / `4` 个自然日（`2017-06-21..24`），且电力验证任务被平铺配对、78 个七日移动块中有 18 个跨越季度保护带边界（`R12-F05..F08`，因主终点逐任务恒为零未影响拒绝裁决，但严禁将 `509` 组三元组宣称为 `509` 个独立无线站点）；③ `S8 == S10` 淘汰的是当前冻结信息价值选择规则，不宣称一切潜在探测函数在任意分布下均无正收益（`R12-F09`）；④ 第 11 轮电网第 8 校准箱真实事件率精确有理数值为 `102/186 ≈ 0.548387`（纠正协议正文 `0.53125` 笔误），且第 9 箱亦对第 11 轮总收益有正贡献（`R12-F10`）；⑤ 连续二次解析上界的后验二阶矩前提与真实跨日边缘漂移不完全匹配，保留实测负收益而收窄理论上界适用族（`R12-F21`）；⑥ 披露 `run_exp_r12_03.py` 两次摘要前窄修复及一维 Platt L-BFGS 残余梯度 `1.59e-9`（`R12-F22`）。
3. **跨周期工程验证器加固清单與图表口径校准（`R12-F11..F20, R12-F23, R12-F24`）**：① 图形诊断 `R12-F23` 的全部 7 项统计标签校准（明确 `Median, Q1–Q3`、`18 fit-disjoint, 9 R2-unseen`、动态读取 $p$ 值、仅标双峰次高斯有效下界、将 `S12` 标为 `Offline Ctrl`、注明 `S8` `0 ACK = S10`、将 `S11` 标为 `Offline Ref.`）已在 `scripts/plot_r12_diagnostic.py` 与 `fig_r12_diagnostic_mechanism.{pdf,png}` 中全量落实并经视觉复核；② 确认模式完整模型序列化直读、`HAR` 6 人留出集功效门禁重设计、`D5` 补齐 `(3,3,1,1)` 整数分拆（阶段 5 补算确认最优分配不变）、分区 TV 参考分布区分、确认锁崩溃恢复与签发身份校验、嵌套树子种子账本、`NaN`/非负计数内存负测、私有随机化极点定理限定为全局联合优化及 `Fraction(float)` 边界（`R12-F11..F20, F24`）已全部列入第四周期阶段 4 预锁强制检查表。

### 重写目标（面向第四周期高维生成先验新主线）
- **第三周期成果定型**：将第三周期提炼为三篇边界清晰的方法论/理论短文素材——①《零共享随机性生成通信中离散事实遗忘的 $\tau_{\mathrm{switch}}=43/11400$ 容差相变与低代价树形嵌套量化修复》；②《物理信道噪声作为无种子生成采样核：等容量次高斯/高斯严格分离定理与各向异性流形反转》；③《多执行器广播中的空间擦除相关性价值：从免费先知、校准漂移安全半径到零反馈重传机会成本》。
- **第四周期主线重写**：告别低维表格/矢量小码本查表，在第四周期（第 13 轮）直击本课题组最具差异化优势的**高维预训练生成先验（`VAR` 多尺度视觉自回归、VQGAN、结构化票据文档与多跳知识推理）在信道退化下的先验—观测冲突、跨尺度幻觉放大与零反馈一致性校验**。

---

## 三、数据覆盖边界、资源消耗、可复现命令与第十三轮（第四周期首轮）启动队列

- **数据覆盖与物理独立性边界**：
  1. 本轮因 `Zenodo`（`FlockLab`）经容器代理返回 `HTTP 403`，且严格执行阶段 3 盲审对 `UJIIndoorLoc #310` 静态 RSSI 扫描不代表逐包擦除的否决意见，按总指令第 4.6 节主动检索并以 25 MB `HTTP Range` 分块续传下载、全量校验了 **UC Berkeley / Inria OpenWSN Mercator `lille` 50 节点 IEEE 802.15.4 真实多接收端百包广播逐包轨迹库**（7 个时间序列采集场次 `2017.06.17..26`，压缩包 `609 MB` / 解压 `20.26 GB`，CRC32 与 SHA-256 全部核验通过）；
  2. 同时引入并零交集锁定 **`UCI HAR #240`**（专门交叉核对第 2 轮同源 `UCI HAPT #341` 受试者编号，确保本轮封存留出受试者 `[20,21,25,28,29,30]` 与本轮 `fit/val` 及第 2 轮开发集受试者交集均为 **`0`**！）与 **`UCI Gas Sensor Array Drift #224`**（跨 36 个月 10 批次首次启用，留出批次 `9..10` 封存），另下载核验 **`UCI Occupancy Detection #357`** 作为 `100%` 未触碰备选集，并复用 `Tetouan #849` `168h` 保护带开发段（留出段仍 `100% SEALED_NOT_RUN`）。
  3. 跨十二轮累计在 [DATASETS.csv](../../../DATASETS.csv) 登记 **53 条数据源记录，其中外部公开数据集（`DS-EXT-*`）达 41 套，40 套确认留出集保持 `100% SEALED_NOT_RUN` / 未触碰封存**（仅第 3 轮 `Optdigits #80` 按预锁规程一次性开封确认并退役）。
- **实际资源消耗**：第 12 轮三项实验（`48.0s + 50.2s + 459.2s`）与阶段 5 独立只读法医复算均为纯 CPU 精确计算（合计 **`0.000` GPU 小时**；整个第三周期 R9–R12 累计消耗 **`0.000` GPU 小时**！）。当前 6.0 GPU 小时滚动窗口累计消耗保持 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**），根分区 `/` 新增写入 `0 MB`。
- **可复现命令（仓库根目录相对路径）**：
  ```bash
  python3 scripts/prepare_and_verify_r12_datasets.py
  python3 experiments/exp_r12_01_continuous_fact_forgetting/run_exp_r12_01.py --mode dev
  python3 experiments/exp_r12_02_hadamard_innovation_vq/run_exp_r12_02.py --mode dev
  python3 experiments/exp_r12_03_paid_causal_bcast_voi/run_exp_r12_03.py --mode dev
  python3 scripts/plot_r12_diagnostic.py
  ```
- **下轮（第十三轮 —— 第四周期第 1 轮：面向高维生成先验、多尺度自回归/多模态结构化事实与信道诱导幻觉的全面独立发散）已入队并立即并行启动的任务**：
  1. `R13-A..D-PROPOSE`：4 间全新物理隔离 `xhigh` 盲室并行启动，跳出前三周期已彻底摸清边界的低维小码本查表与标量广播门限，围绕第一层（预训练多尺度生成先验中的事实保真、跨尺度自回归误差传播、结构化文档/多跳推理语义约束与测试时自校验）与第二层（块衰落/突发擦除如何改变高维生成接收机的尺度信任权重、选择性弃权与零反馈恢复决策）开展第四周期首轮独立发散；
  2. `R13-S2-DEDUP-LIT-DATA`：与 R1–R12 全部 161 项历史提案及 31 项已执行实验严格查重，检索 2025–2026 最新多尺度生成通信/测试时校验文献并准备高维真实图像/文档/视频/多跳问答零泄漏数据链路；
  3. `R13-ENG-HARDEN`：在第四周期实验框架中前置落实 `R12-F01..F24` 工程与统计门禁加固清单。

---

## 四、本轮文献检索与公开数据源完整 URL 清单（`literature-search-arxiv` 合规披露）

- **本轮全文精读的 8 篇论文（逐页核对定理、证明与补充材料）**：
  1. Tian, *Nested Lattice Coding for Gaussian Rate–Distortion–Perception with Limited Common Randomness* (2026-12, 22p PDF): https://arxiv.org/abs/2612.11440
  2. Tian, *Square-Wrapped Lattice Quantization for Rate-Distortion-Perception under Limited Common Randomness* (2026-11, 24p PDF): https://arxiv.org/abs/2611.38320
  3. Jeon, Hwang & Lim, *Semantic Transferability of Generative Rate–Distortion–Perception Systems* (2026-10, 38p PDF): https://arxiv.org/abs/2610.34697
  4. Nardone, *Matched Calendar Controls for State-Conditional Conformal Prediction in Periodic Time Series* (2026-12, 58p PDF): https://arxiv.org/abs/2612.38862
  5. Zhao, Jiang & Qi, *Reflected Fenchel–Young Conformal Calibration for Decision-Aware Contextual Robust Optimization* (2026-12, 31p PDF): https://arxiv.org/abs/2612.30058
  6. Subramanian et al., *When Is It Worth Asking the Large Model? Value-of-Information Routing for LLM Cascades* (2026-12, 8p PDF): https://arxiv.org/abs/2612.21516
  7. Müller & Reiffers-Masson, *Stochastic Threshold Clocks: Quorum Quantiles and Critical Retry Timeouts* (2026-12, 39p PDF): https://arxiv.org/abs/2612.21773
  8. Yan, Wen, Ying, Ma & Liu, *On Perceptual Lossy Compression: The Cost of Perceptual Reconstruction and An Optimal Training Framework* (ICML 2021, 16p PDF with full proofs): https://arxiv.org/abs/2106.02782
- **检索核对的近两年相关工作与经典理论先例**：
  - https://arxiv.org/abs/2612.34367 ; https://arxiv.org/abs/2612.30368 ; https://arxiv.org/abs/2612.26237 ; https://arxiv.org/abs/2612.25933 ; https://arxiv.org/abs/2612.25824 ; https://arxiv.org/abs/2612.24280 ; https://arxiv.org/abs/2612.22454 ; https://arxiv.org/abs/2612.20853 ; https://arxiv.org/abs/2612.19912 ; https://arxiv.org/abs/2611.21260 ; https://arxiv.org/abs/2611.04693 ; https://arxiv.org/abs/2610.39024 ; https://arxiv.org/abs/2610.25041 ; https://arxiv.org/abs/2610.13732 ; https://arxiv.org/abs/2610.02161 ; https://arxiv.org/abs/2609.39477 ; https://arxiv.org/abs/2609.14404 ; https://arxiv.org/abs/2609.08611 ; https://arxiv.org/abs/2409.12717 ; https://arxiv.org/abs/2212.07372 ; https://arxiv.org/abs/2002.08111
  - Qu, Chen, Yu & Xu (IEEE TIT 2025): https://doi.org/10.1109/TIT.2025.3596116 ; Blau & Michaeli (ICML 2019): https://proceedings.mlr.press/v97/blau19a.html ; Howard (IEEE TSSC 1966): https://doi.org/10.1109/TSSC.1966.300074 ; Elmachtoub & Grigas (Management Science 2022): https://doi.org/10.1287/mnsc.2020.3922 ; Gersho (IEEE TIT 1982): https://doi.org/10.1109/TIT.1982.1056480
- **本轮实测、下载备选与直连核验公开数据源官方 URL**：
  - `UC Berkeley / Inria OpenWSN Mercator IEEE 802.15.4 Packet-Level Broadcast Traces` (BSD-3-Clause / OpenWSN Public Trace Archive): https://github.com/openwsn-berkeley/mercator_data
  - `UCI Human Activity Recognition Using Smartphones #240` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
  - `UCI Gas Sensor Array Drift Dataset #224` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset
  - `UCI Power Consumption of Tetouan City #849` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city
  - `UCI Occupancy Detection #357` (CC-BY-4.0, 本轮直连下载校验备选，100% 未触碰): https://archive.ics.uci.edu/dataset/357/occupancy+detection
  - 阶段 2 直连 `HTTP 200` 核验与适用性审计记录（含 `UJIIndoorLoc #310` 经盲审否决不用作逐包擦除源、`WISDM #507`、`Chapman–Shaoxing 12-Lead ECG v1.0.0`、`Wireless Indoor Localization #422`、`AudioMNIST`）：https://archive.ics.uci.edu/dataset/310/ujiindoorloc , https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset , https://physionet.org/content/ecg-arrhythmia/1.0.0/ , https://doi.org/10.1038/s41597-020-0386-x , https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization , https://raw.githubusercontent.com/soerenab/AudioMNIST/master/data/audioMNIST_meta.txt
