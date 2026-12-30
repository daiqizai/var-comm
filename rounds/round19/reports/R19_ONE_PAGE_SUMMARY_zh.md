# 第 19 轮（开放科研探索第 4 轮 · 第五周期第 3 轮）一页中文组会总结报告（`R19_ONE_PAGE_SUMMARY_zh.md`）

- **实例与分支**：实例 A ｜ `var-comm-sci-explore` ｜ 分支 `explore/semcom-scientific-loop-20261227`
- **关键提交锚点**：第 18 轮发布基线 `48521c08eb703f60f4a20456d6724682766b1fdc` $\to$ 查重前阶段 A+B 五份原稿逐字节恒等盲选锚定 `3c146b8eb817f79b768dcf7ad19b8c27eef1232e`（`131,457` 字节、`320/320` 位 SHA-256 零附加字节恒等）$\to$ 阶段 4 事前单次纯净锁仓 `4d16552a7da272b43db53e02e39e58a68b23b305`（运行全过程全部受控源码与协议 `0` 字节改动）
- **独立审计与确认集裁决**：阶段 5 只读 `xhigh` 法医终审（[R19_S5_independent_audit_dev.md](../confirmation/R19_S5_independent_audit_dev.md)，`2,632` 行，`26,584 / 26,584` 个 CSV 数据单元格、`2,960 / 2,960` 个冻结模型参数叶节点与 `168 / 168` 个 `R19_CHILD_RNG_V1` 派生种子按归档实现 `0 ULP` 复现，同时独立查出 `2` 项 `S0` 条件解码器纯负类桶回退伪影、`9` 项 `S1` 方法/表格缺陷及 `27` 项 `S2–S3` 边界）签发 **`0 / 2` 解封授权（`DENY_BOTH_KEEP_SEALED`）**——本轮四套全新外部公开确认留出集（`drug373`、`steel198`、`harth779`、`har70plus780`）全部维持 **`100% SEALED_NOT_RUN`**。
- **本轮与累计资源消耗**：本轮 GPU 耗时 **`0.000` GPU 小时**（纯 CPU 精确有理数枚举、`2,450` 种前缀全局对称穷举与双传感器穿戴队列跨受试者验证）；6.0 GPU 小时滚动窗口累计消耗维持 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**）。

---

## 一、科学故事诊断（中文规范结构）

### 最强故事
在受限语义通信中，**固定完整信源码本下的首包粗前缀最优性**与**接收端单侧异步升级下的历史接口统计兼容性**，都存在严格且违反直觉的信息论断裂，但当进入自然多任务特征与真实多传感器人类穿戴队列时，这两种精巧机制分别遭遇了**补传收益尾部饱和**与**旧版容忍不可行及条件解码纯桶伪影**的正面阻击：**第一**，在发送端发出首包时尚未知晓接收端具体查询的选择性补传（`EXP-R19-01`）中，我们通过五状态 `32` 映射精确有理数枚举证明，即使两个 `1-bit` 首包具有完全相同的首包后验 $P(Y=1\mid M_1)=(1/3,4/5)$ 与相同条件熵，区分“补传可纠正截断误差”与“完整信息仍无法消除的固有歧义”仍在补传预算 $b=3/8$ 下产生 **`+5.00 pp`（`87.50% vs 82.50%`）** 的准确率分离，并在连续区间 **$\frac{7}{16}<q<\frac{1}{2}$** 内严格迫使最优前缀牺牲首包独立准确率（如 $q=0.46$ 时首包让出 `2.00 pp`，换取超越全部首包最优前缀 `+1.125 pp = 9/800`）；然而在 `1,877` 名去重受访者 `12` 问题集 `UCI Drug #373`（`val=600` 人）与 `1,941` 块工业钢板 `8` 缺陷集 `UCI Steel #198`（`val=620` 块）上对冻结 $K=8$ 完整码本的全部 **`2,450` 种**等长 `2-bit` 前缀做 `100%` 全局对称穷举后，自然特征的正补传增益质量（归档 `7.87% / 25.87%`，对称折外修正后仅 `4.81% / 15.52%`）远低于 $b=3/8=37.5\%$，令补传直接饱和至完整 $K=8$ 天花板，使 `P1`、`B0` 与 `KB1` 选出**完全相同的全局最优前缀**（`Drug` `0/600` 差异触发 `G3` 短路）。**第二**，在接收端单侧异步升级至逐原始状态统计更强的新观测（`EXP-R19-02`）中，四状态 `16` 编码精确枚举不仅验证了具有完全相同历史任务联合分布 $P(Y,M,U)$ 与无标签双跑日志 $P(M,U,V)$ 的两个旧最优 `1-bit` 码可在升级后分化为 **`55.00%`（劣化 `-3.00 pp`）对 `70.00%`（提升 `+12.00 pp`）**，更严格证明了盲评提出的**第三升级世界不可保护定理**——在 $s^{(3)}=(0.50,-0.30,-0.30,0.50)$ 下，**所有严格保持旧联合分布 $P(Y,M,U)$ 的随机编码在一切改码率 $p\in[0,1]$ 上恒被困死于 `55.00% < 58.00%`**，而放弃消息边际分布兼容性的简单旧后验量化 `KB1` 却在全部三个升级世界达到 **`63.00% / 63.00% / 58.25%`**；在 `31` 名健康成人双加速度计穿戴集 `HARTH #779`（`val=14` 名未见成人）与 `18` 名高龄长者穿戴集 `HAR70+ #780`（`val=8` 名未见长者）上，`P3` 全部 `10` 档校准候选均违反 `0.50 pp` 旧版下降约束（`HARTH val` 旧版实降 `4.19 pp`，最坏升级压缩损失 `1.51 pp` 输给 `B0` `1.00 pp` 与 `KB1` `1.01 pp`），且阶段 5 法医终审一举揪出 `HAR70+` 条件融合器将非空纯负类桶误回退为全局正类 `1` 的 `S0` 实现缺陷（`R19-F01/F02`）：单因素修正该回退后，`B0`、`KB1` 与双版本融合在 `HAR70+` 六种升级上的准确率变化全部从 `-29.35 / -30.76 pp` 恢复为精确 **`0.0000 pp`（最坏压缩损失仅 `1.61 pp`，反向击败 `P3` 的 `3.30 pp`）**。

### 这个故事为什么成立
- **关键矛盾**：在渐进与长期演进的语义通信系统中，“先保证首包自身最准再按需请求残差”以及“保持历史消息与旧接收端联合统计不变即可平滑兼容更强的新接收端”是两条极具诱惑力的工程公理；本轮既用零近似离散定理揭示了两条公理在数学上何时必然崩溃，又用穷举实证与法医反事实干预回答了它们为何在自然多任务 `VQ` 与低码率穿戴传感器上没有转化为复杂新编码的胜利。
- **改变判断的证据**：① 五状态连续严格冲突区间 $\frac{7}{16}<q<\frac{1}{2}$ 与四状态三世界不可保护定理（$A_{V_3}(p)\equiv 55\% < 58\%$ vs `KB1` `58.25%`）给出了干净闭式充要边界；② `2,450` 种前缀零遗漏穷举证明自然 $K=8$ 码本在 $b=3/8$ 处早已耗尽全部正补传增益桶；③ 阶段 5 对 `HAR70+` 纯负类码字桶（`737` 负 / `0` 正）的单行内存反事实修正将近 `31 pp` 的“惊人升级坍缩”精确还原为 `0.0000 pp`，成为防止把软件边界伪影包装成信息论异象的教科书级判例。
- **受众价值**：为理论读者提供两项不依赖模型黑箱、可一句话复述的信息论不可能/冲突定理；为实证与系统审稿人展示“预注册门禁短路 + 独立只读法医反事实排雷 + 留出集零触碰封存”如何守住科学结论的真实性底线。

### 故事主线
1. **研究缺口**：多任务按需补传（如 *CLIC* `arXiv:2612.13387`、*GO-OAE* `arXiv:2610.13426`）与接收端特征单侧升级日益普遍，但固定完整码本下首包最优性与选择性补传尾部集中度的冲突边界，以及严格统计兼容编码对未来更强接收端的可保护性极限尚无精确刻画。
2. **精确理论突破一（首包独立最优性冲突）**：证明等后验首包在 $q=1/2, b=3/8$ 下分离 `+5.00 pp`，并在连续区间 $q\in(7/16, 1/2)$ 内严格存在“牺牲首包准确率以换取更高选择性补传总准确率”的全局最优前缀，同时分离了总体冲突（`1.125 pp`）与单问题有限样本并列择码不稳定性（`~0.875 pp`）。
3. **精确理论突破二（三世界不可保护前沿）**：在逐状态 Blackwell 更强的接收端升级族中，证明两个历史统计与双跑无标签联合分布恒等的旧最优码可分岔达 `15.00 pp`（`55% vs 70%`），且一旦纳入第三升级世界 $s^{(3)}$，任何严格保持 $P(Y,M,U)$ 的随机化重分组均无法突破 `55%`，唯有放宽消息分布兼容的旧后验量化 `KB1` 实现三世界一致改善（`63%/63%/58.25%`）。
4. **零暴露四数据集正面对决**：在 `Drug #373`（`val=600` 人）与 `Steel #198`（`val=620` 块）上穷举全部 `2,450` 种前缀，发现正补传增益质量低于预算 $b=3/8$，三方案收敛至同一前缀（`0/600` 差异）；在 `HARTH #779`（`val=14` 人）上 `P3` 旧版准确率跌 `4.19 pp` 且最坏压缩损失（`1.51 pp`）劣于 `B0`（`1.00 pp`）与 `KB1`（`1.01 pp`）。
5. **独立法医复算与 `S0` 伪影反事实拆解**：阶段 5 在 `0 ULP` 复现全部 `26,584` 个归档单元格后，定位 `HAR70+` 纯负类桶回退缺陷（`R19-F01/F02`）、`0/10` 可行校准候选默认坠落（`R19-F03/F04`）、`CLIC` 折外不对称（`R19-F09`）与辅助负对照 6 格全局最大值误填（`R19-F08`），以单因素干预证明 `HAR70+` 修正后 `B0/KB1` 升级变化恒为 `0.0000 pp`。
6. **严守确认集封存与工程防呆沉淀**：两项实验均因 `G3` 有效差异单位不足（`0<25` 与 `9<10`）在 `0` 次确认性回调处自动短路，四套确认留出集 `100%` 封存，并将“纯正/纯负/空桶四态单元测试 + 校准零可行硬阻断 + 对称折外估计”固化为第 20 轮前置准入红线。

### 证据地图
| 核心主张 | 支撑证据与原始产物路径 | 限制与证据边界 |
| :--- | :--- | :--- |
| **主张 1**：固定完整码本下，首包独立准确率最大化与固定预算选择性补传总准确率在连续区间 $\frac{7}{16}<q<\frac{1}{2}$ 内严格冲突（$q=0.46$ 净胜 `+1.125 pp`，$q=0.50$ 等后验并列分离 `+5.00 pp`） | `EXP-R19-01` Track A 精确有理数 32 映射枚举与 8,000 次有限样本模拟（[track_a_exact_prefix_paradox_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/track_a_exact_prefix_paradox_dev.csv)、[track_a_finite_sample_decomposition_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/track_a_finite_sample_decomposition_dev.csv)、[summary_dev.json](../experiments/exp_r19_01_selective_refinement_prefix_paradox/summary_dev.json)，阶段 5 独立 `Fraction` 复算证据等级 A） | 辅助负对照 `t_negative_control` 后三行 $t\in\{0.6,0.8,1.0\}$ 两列全局最优值归档误填 `0.875`，精确值应为 `0.8875, 0.9125, 0.9375`（`Code C`，`R19-F08 [S1]`）；有限样本模拟在选码后采用总体最优接收端评估（`R19-F18`） |
| **主张 2**：在冻结 $K=8$ 多问题码本的自然表格/工业特征任务上，主预算 $b=3/8$ 发生补传收益饱和，`P1`、`B0` 与 `KB1` 选出完全相同前缀（主集 `0/600` 差异受访者） | [summary_dev.json](../experiments/exp_r19_01_selective_refinement_prefix_paradox/summary_dev.json)、[drug373_cal_prefix_leaderboard_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/drug373_cal_prefix_leaderboard_dev.csv)、[steel198_cal_prefix_leaderboard_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/steel198_cal_prefix_leaderboard_dev.csv)、[per_respondent_drug373_metrics_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/per_respondent_drug373_metrics_dev.csv)、[per_plate_steel198_metrics_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/per_plate_steel198_metrics_dev.csv)（真值翻转零泄漏独立验证通过） | 原 `CLIC` 完整包与首包折外口径不对称（对称双折外修正后正增益质量降至 `4.81%` 与 `15.52%`，`Steel` 上 `P1` 改选 `1202` 略输 `B0` `-0.4435 pp`，`R19-F09 [S1]`）；未扫描更大 $K>8$ 容量（`R19-F17`）；`Steel` 物理实体标识源自公开表行序号（`R19-F19`） |
| **主张 3**：接收端逐状态 Blackwell 更强升级下，严格保持历史任务联合分布 $P(Y,M,U)$ 与无标签日志 $P(M,U,V)$ 的编码在单世界可分岔 `55% vs 70%`（$D_{\min}=20\%$），而在三世界族下恒被困于 `55% < 58%`（放宽兼容的 `KB1` 达 `63%/63%/58.25%`） | `EXP-R19-02` Track A 16 编码精确枚举与参数化路径 $z(p)$（[track_a_three_world_unprotectable_frontier_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/track_a_three_world_unprotectable_frontier_dev.csv)、[summary_dev.json](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/summary_dev.json)，阶段 5 独立精确有理数核验等级 A） | 第三世界正类条件概率最小值为 `0.09`、双类别联合最小值为 `0.01`（修正文字表述 `R19-F35 [S3]`） |
| **主张 4**：双传感器人类穿戴升级队列不支持 `P3` 无差异样本前瞻重分组优于 `B0/KB1/C1`；`HAR70+` 归档近 `30 pp` 暴跌完全由条件融合器纯负类桶误回退至全局正类 `1` 所致（单因素修正后 `B0/KB1` 升级变化恒为 `0.0000 pp`） | [summary_dev.json](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/summary_dev.json)、[per_subject_harth779_upgrade_metrics_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/per_subject_harth779_upgrade_metrics_dev.csv)、[per_subject_har70plus780_upgrade_metrics_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/per_subject_har70plus780_upgrade_metrics_dev.csv) 及阶段 5 第十章独立内存反事实复算（[R19_S5_independent_audit_dev.md](../confirmation/R19_S5_independent_audit_dev.md)） | 两队列 `0/10` 校准候选满足 `0.50 pp` 旧版下降约束却静默回退默认参数（`R19-F03/F04 [S1]`）；部署投影未残差化（`corr=0.595`，`R19-F05`）且 `val` 改码率漂移（`5.58% vs 2.00%`，`R19-F06`）；`HARTH` `V1,V6` 未见人群完整观测略降（`R19-F11`）；窗口经纯标签筛选（`R19-F23`） |

### 薄弱点
1. **条件切片解码器的极化单类桶边界脆弱性（`R19-F01/F02 [S0]`）**：在小码率、高可分生理任务中，码字桶出现 `100%` 纯负类或纯正类并非罕见异常而是常态；将“非空但均值为 0”与“空桶”混写进同一 `else` 全局多数类回退分支，会瞬间摧毁强基线并制造巨幅虚假效应。
2. **带约束校准择优缺乏硬不可行熔断（`R19-F03/F04 [S1]`）**：当全部候选超参数均违反旧版兼容性容忍阈值时，回退至初始化默认参数继续验证会使下游评估背离“受旧版损失约束保护升级”的核心科学定义。
3. **固定小完整码本 $K=8$ 与宽松补传预算 $b=3/8$ 的匹配过早饱和（`R19-F09, F14, F17`）**：当 `2-bit` 首包在 `8` 个完整状态上仅留下少数非零增益胞腔时，任何高于正增益总质量的补传预算都会把不同前缀推向同一完整码本终点。

### 重写目标
- **沉淀两项 A 级精确信息论定理**：将 `EXP-R19-01` 的“等后验/牺牲首包准确率连续严格冲突区间定理（$7/16<q<1/2$，含 6 格辅助负对照修正）”与 `EXP-R19-02` 的“接收端异步升级三世界严格兼容不可保护定理（$A_{V_3}(p)\equiv 55\% < 58\%$ vs `KB1` 放宽兼容恢复）”作为干净自足的理论命题保留；
- **如实归档两项实证负结果并携带四项硬工程防呆进入第 20 轮（第五周期收官导师报告轮）**：确认集保持 `100%` 封存，不再在当前饱和 $K=8$ 配置或有缺陷的 `P3` 重分组上追投预算，立即转入已完成零背景盲选与盲评锁盘的第 20 轮新课题，并在第 20 轮收尾时一并交付 `R17–R20` 累计导师比较总报告。

---

## 二、原有判断、意外现象、竞争解释、判别证据与适用边界（组会五要素速览）

1. **原有判断**：① `P-1` 预测在未知接收端具体查询的多任务选择性补传中，专门按补传期望增益集中度择优的 `2-bit` 前缀 `P1` 将显著击败最大化首包独立准确率的 `B0` 与近优首包择码 `KB1`；② `P-3` 预测在双传感器穿戴队列接收端单侧升级时，仅在旧版低决策差异样本池内沿正交方向重分组能以 `<0.50 pp` 旧版代价显著降低最坏升级压缩损失，超越等改码率随机化 `C1` 与旧后验量化 `KB1`。
2. **意外现象**：① 在 `Drug #373` 与 `Steel #198` 上穷举全部 `2,450` 种前缀后，主预算 $b=3/8$ 下 `P1`、`B0` 与 `KB1` 选出**完全相同的同一个前缀**（`1771` 与 `1450`，`Drug val` `600` 名受访者逐人差异全部为 `0`）；② 在 `HARTH #779` 上 `P3` 使未见受试者旧版准确率实降 `4.19 pp`，最坏压缩损失 `1.51 pp` 反输给不做任何前瞻重分组的 `B0`（`1.00 pp`）与 `KB1`（`1.01 pp`）；而 `HAR70+ #780` 归档结果表面出现 `B0/KB1` `-29.35 / -30.76 pp` 升级暴跌，经阶段 5 法医审查揭露系纯负类桶误回退至全局正类 `1` 的代码缺陷。
3. **竞争解释与判别证据**：
   - 对 `EXP-R19-01`：校准集正补传增益质量测算（归档 `7.87% / 25.87%`，对称双折外修正后 `4.81% / 15.52%`）直接判别出“补传容量大于非零收益质量导致提前触及 $K=8$ 完整码本上限（`75.49%` 与 `85.06%`）”，而非标签泄漏（翻转 `Y_val -> 1 - Y_val` 预测与请求变化精确为 `0`）或局部搜索遗漏（`2,450` 种前缀 `100%` 全局穷举）；在 `Steel` 更紧预算 $b=1/8, 2/8$ 或对称折外口径下虽有候选分离，但 `cal` 择码在 `val` 上未稳定胜过 `B0`（`-0.44 pp`）。
   - 对 `EXP-R19-02`：盲评构造的第三升级世界 $A_{V_3}(p)\equiv 55\%$ 从理论上判别出“当未来升级方向未知时，严格兼容重分组本身无法提供跨世界一致保护”；而在 `HAR70+` 上，仅修改非空桶多数类判定符号的单因素内存干预使 `B0`、`KB1`、`UB_DualVersion` 六种升级变化由 `-29.35 / -30.76 pp` 瞬间归零为 **`0.0000 pp`**（最坏压缩损失 `1.61 pp < P3 3.30 pp`），`100%` 剥离了实现伪影与真实物理失配。
4. **适用边界**：两项精确有理数定理严格成立于各自离散信息结构；实证结论严格限定为开发集负结果与法医诊断记录（穿戴结论限于带时间护城河的纯活动同步双传感片段），四套确认留出集 `100% SEALED_NOT_RUN`。
5. **最有解释力的一张图**：[fig_r19_diagnostic_mechanism.pdf](fig_r19_diagnostic_mechanism.pdf) / [fig_r19_diagnostic_mechanism.png](fig_r19_diagnostic_mechanism.png)（面板 A 展示五状态连续严格冲突区间 $\frac{7}{16}<q<\frac{1}{2}$；面板 B 展示 `2,450` 前缀穷举在 $b=3/8$ 处的自然饱和重合；面板 C 展示三世界严格兼容不可保护水平线 `55%` vs `KB1` 放宽兼容恢复；面板 D 同时展示双穿戴队列原始结果与阶段 5 `R19-F01 [S0]` 纯负类桶修正后 `31.0/32.4 pp -> 1.61 pp` 的戏剧性反转）。

---

## 三、本轮候选全表（按实测、仅有构造、文献已覆盖、待测四类状态划分）

| 候选标识与题目 | 盲评初排（`0%` 资产权重） | 查重后状态分类 | 科学裁决与下一步处置 |
| :--- | :---: | :---: | :--- |
| **`R19_BLIND_P1`（`EXP-R19-01`）**：未知下游查询下首包独立准确率最优性与固定预算选择性补传价值编码冲突 | 第 1 名（`88.50`） | **已实测（开发集零效应饱和 + 连续冲突定理确认）** | **保留五状态连续严格冲突区间（$7/16<q<1/2$）与有限样本选码分解定理（附 6 格辅助负对照勘误），归档 $K=8$ 表格实证线**（`0/600` 差异触发 `G3` 短路，确认集封存） |
| **`R19_BLIND_P3`（`EXP-R19-02`）**：接收端单侧异步升级下的无差异样本重新分组与三世界不可保护边界 | 第 2 名（`86.90`） | **已实测（开发集负结果/法医排雷 + 三世界定理确认）** | **保留三世界严格兼容不可保护定理（$A_{V_3}(p)\equiv 55\%$ vs `KB1` `63%/63%/58.25%`），归档 `P3` 穿戴重分组线**（`0/10` 校准可行、`9<10` 触发 `G3` 短路、`R19-F01/F02 [S0]` 纯负类桶伪影已透明修正，确认集封存） |
| **`R19_BLIND_P2`**：受限广播等单接收者边际质量下的跨接收者联合分配互补性符号反转 | 第 4 名（`79.70`） | **仅有构造 + 待测跨轮储备（查重后第 3 名）** | 静态曲率效应已被极值依赖/无外部性信息设计覆盖，待具备多智能体闭环动力学控制仿真环境时单独检验 $\Gamma_{\mathrm{feedback}}$ |
| **`R19_BLIND_P4`**：候选搜索池范围大小条件解释偏移与选择准则反转 | 第 3 名（`80.70`） | **本分支历史已实证覆盖（查重后归档）** | 与本分支 R16 `EXP-R16-02` / R17 `EXP-R17-03` 直接重合（已实测 `1-bit M` 仅 `1.95e-5 nats` 且被端侧极值统计量击败），不重复实验 |

---

## 四、数据覆盖范围、复算入口与第 20 轮正在执行的任务

- **数据覆盖与封存审计**（详见 [R19_split_verification_report.json](../audits/R19_split_verification_report.json)［SHA-256 `bf44fbe79dcd...`］与 [DATASETS.csv](../../../DATASETS.csv)）：
  - **`DS-EXT-UCI-DRUG-373`**：剔除 `8` 名虚构药物 `Semer!=CL0` 失真受访者后 `1,877` 名唯一 12 维受访者 $\times 12$ 问题（`fit=557 / cal=360 / val=600` 已评；`confirm_holdout=360` 人［SHA-256 `76688cfdb531...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-UCI-STEEL-FAULTS-198`**：`1,941` 块唯一 27 维工业钢板 $\times 8$ 质检问题（`fit=601 / cal=360 / val=620` 已评；`confirm_holdout=360` 块［SHA-256 `0aa315f439c2...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-UCI-HARTH-779-EXT31`**：`31` 名健康成人右大腿+下背部 50 Hz 双加速度计（`8.0s` 护城河，`fit=7` 人 `3,814` 窗 / `cal=4` 人 `2,249` 窗 / `val=14` 人 `6,984` 窗已评；`confirm_holdout=6` 名未见成人［`0` 行浮点采样解析，SHA-256 `48664ad8ec66...`］保持 `100% SEALED_NOT_RUN`）；
  - **`DS-EXT-UCI-HAR70PLUS-780`**：`18` 名 70–95 岁高龄长者右大腿+下背部 50 Hz 双加速度计（`4.0s` 护城河，与 `HARTH` 零受试者交集，`fit=4` 人 `1,629` 窗 / `cal=2` 人 `784` 窗 / `val=8` 人 `3,173` 窗已评；`confirm_holdout=4` 名未见长者［`0` 行浮点采样解析，SHA-256 `e59d842927b0...`］保持 `100% SEALED_NOT_RUN`）。
- **可独立重现与复算命令**（在仓库根目录执行，全程零确认集访问）：
  ```bash
  python experiments/r19_exact_stats.py
  python scripts/prepare_and_verify_r19_datasets.py --verify-only
  CUDA_VISIBLE_DEVICES="" python experiments/exp_r19_01_selective_refinement_prefix_paradox/run_exp_r19_01.py --mode dev
  CUDA_VISIBLE_DEVICES="" python experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/run_exp_r19_02.py --mode dev
  python scripts/plot_r19_diagnostic.py
  ```
- **原始结果与配置路径**：
  - 预注册协议、查重矩阵与公开选题记录：[R19_S4_PREREGISTERED_PROTOCOL.md](../protocols/R19_S4_PREREGISTERED_PROTOCOL.md) · [R19_dedup_and_literature_matrix.md](../literature/R19_dedup_and_literature_matrix.md) · [R19_OPEN_TOPIC_SELECTION_RECORD_zh.md](R19_OPEN_TOPIC_SELECTION_RECORD_zh.md) · [R19_S5_independent_audit_dev.md](../confirmation/R19_S5_independent_audit_dev.md)
  - `EXP-R19-01`：[summary_dev.json](../experiments/exp_r19_01_selective_refinement_prefix_paradox/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r19_01_selective_refinement_prefix_paradox/frozen_params_dev.json) · [track_a_exact_prefix_paradox_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/track_a_exact_prefix_paradox_dev.csv) · [track_a_finite_sample_decomposition_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/track_a_finite_sample_decomposition_dev.csv) · [drug373_cal_prefix_leaderboard_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/drug373_cal_prefix_leaderboard_dev.csv) · [steel198_cal_prefix_leaderboard_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/steel198_cal_prefix_leaderboard_dev.csv) · [per_respondent_drug373_metrics_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/per_respondent_drug373_metrics_dev.csv) · [per_plate_steel198_metrics_dev.csv](../experiments/exp_r19_01_selective_refinement_prefix_paradox/per_plate_steel198_metrics_dev.csv)
  - `EXP-R19-02`：[summary_dev.json](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/frozen_params_dev.json) · [track_a_three_world_unprotectable_frontier_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/track_a_three_world_unprotectable_frontier_dev.csv) · [harth779_per_upgrade_metrics_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/harth779_per_upgrade_metrics_dev.csv) · [per_subject_harth779_upgrade_metrics_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/per_subject_harth779_upgrade_metrics_dev.csv) · [har70plus780_per_upgrade_metrics_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/har70plus780_per_upgrade_metrics_dev.csv) · [per_subject_har70plus780_upgrade_metrics_dev.csv](../experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/per_subject_har70plus780_upgrade_metrics_dev.csv)
- **下轮（第 20 轮 · 开放科研探索第 5 轮 & 第五周期 `R17–R20` 导师比较总报告轮）已就绪并立即接续的任务**：
  - 在本轮阶段 5 与阶段 6 收尾期间，已在中性空临时目录并行完成第 20 轮阶段 A 四间零背景 `xhigh` 盲选题室（`4/4` 室 `0` 次本地 Shell 调用，共 `1,839` 行）与阶段 B 无项目背景 `0%` 本地资产权重独立盲评锁盘（`2,592` 行，`81,245` 字节，`packet_sha256 = 426b00420071d689c0b548aeb9c4ec612b466860f835556321784176897f3598`，`review_sha256 = f91a383a9669c31ea7dc43d5f358732561ba3705c23687231cda4556386ed045`，此时尚未与任何历史记录查重比对）；
  - 本轮推送核验完成后，第一时间在最新远端发布 SHA 之上执行第 20 轮阶段 A+B 五份原稿逐字节恒等 Git 锚定，随后执行历史/跨实例查重、高判别实测（强制内置纯正/纯负/空桶四态单元测试、校准零可行硬阻断与对称折外估计，可按需动用剩余 `0.939 GPU 小时` 额度验证真实神经/表征模型异常）及 **`R17_TO_R20_SUPERVISOR_REPORT_zh.md` 四轮导师比较总报告**交付。
