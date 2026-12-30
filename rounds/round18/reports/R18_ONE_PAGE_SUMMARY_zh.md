# 第 18 轮（开放科研探索第 3 轮 · 第五周期第 2 轮）一页中文组会总结报告（`R18_ONE_PAGE_SUMMARY_zh.md`）

- **实例与分支**：实例 A ｜ `var-comm-sci-explore` ｜ 分支 `explore/semcom-scientific-loop-20261227`
- **关键提交锚点**：第 17 轮发布基线 `9bdb1ccf8b485f56ef03af1cc89d46c5c7534b65` $\to$ 查重前阶段 A+B 逐字节恒等盲选锚定 `d292f1a55fcb29bc828413ba98484321dc425b64`（`5` 份原稿 `64/64` 位 SHA-256 零附加字节恒等，闭合 `R17-F01`）$\to$ 阶段 4 事前单次纯净锁仓 `c6540e05f3bc519af7b6c5195bed9ea7ca357cbe`（运行全过程 `6/6` 受控文件 `0` 字节差异）
- **独立审计与确认集裁决**：阶段 5 只读 `xhigh` 法医终审（[R18_S5_independent_audit_dev.md](../confirmation/R18_S5_independent_audit_dev.md)，`2,533` 行，`39,772 / 39,772` 个 CSV 单元格与 `1,178 / 1,178` 个核心摘要叶字段 `0 ULP` 复现，`47/47` 派生种子零碰撞）签发 **`0 / 2` 解封授权**——本轮四套确认留出集（`letter59`、`shuttle148`、`occupancy357`、`personloc196`）全部维持 **`100% SEALED_NOT_RUN`**。
- **本轮与累计资源消耗**：本轮 GPU 耗时 **`0.000` GPU 小时**（纯 CPU 精确组合穷举与浮点门控接收机解析梯度训练，约 `44.7` 分钟）；6.0 GPU 小时滚动窗口累计消耗维持 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**）。

---

## 一、科学故事诊断（中文规范结构）

### 最强故事
在受限语义通信中，看似漂亮的有限状态机制反例一旦进入连续学习与真实物理观测，往往会被两类更深层的结构改写：**第一**，在双向澄清与回答共享同一比特预算（`EXP-R18-01`）的严格通信树中，我们穷举全部 `115,929` 种划分证明了仅升级无关任务组 B 的接收端上下文即可诱发最优协议从直发切换为追问，使未触碰任务组 A 的高代价罕见例外恢复率从 `100%` 跌至 `0%`（甚至在准确率、逐行最大后验置信度与逐行条件熵匹配至 $2.22\times 10^{-16}\text{ nats}$ 的两张信号表间发生完全相反的协议分岔）；但在真实扫描字形 `UCI Letter #59` 上，由于粗框先验高度弥散（B 组初始准确率仅 `20.13%`），系统在低升级率下早已处于追问协议，升级 B 组至 `87.97%` 反而令系统**放弃追问、切回直发，使 A 组罕见字符 `'Q'` 恢复率反向跃升 `+47.35 pp`（`44.49% -> 91.84%`）**，且独立法医审计进一步揭露二选一场景掩码赋予真值 `0.90` 权重导致零比特纯掩码诊断器即可达 `0.0434` 风险（`R18-F15 [S0]`），而在天然 `0.43%` 罕见阀门故障的 `UCI Shuttle #148` 上协议切换亦未引起任何故障漏检（`46/64 -> 46/64`）。**第二**，在接收端将自身预测无标记写回记忆的流式状态跟踪（`EXP-R18-02`，对应 *MirrorComm* `arXiv:2611.02405` 式 8）中，有限状态 `256` 规则穷举证明成组刷新训练会将外部刷新的贝叶斯替代性（$C^\star=-0.5129\text{ bits}$）翻转为强互补性（$C=+1.7095\text{ bits}$），而**盲评提出的 `4,096` 规则零额外比特来源可辨门控（区分外部到达与缺失保持）在保号与任意概率读出下均彻底消除该翻转（$C=-0.7282\text{ bits}$）**；在真实环境流 `UCI Occupancy #357` 与人体定位流 `UCI PersonLoc #196` 的四维门控循环接收机中，零带宽来源指示 `KB1` 同样在两套数据域上击溃了预注册的正向成组排列效应（成组减分散分别为 `-0.4541` 与 `-0.1071 nats`，主域成组 $C=-0.1931\text{ nats}$），同时暴露出分钟级环境传感 `320/320` 段前两步刷新全同的物理持续性边界（`R18-F33`）。

### 这个故事为什么成立
- **关键矛盾**：当通信预算受限时，“接收端侧信息越强越能腾出码率保护罕见异常”与“同平均码率下训练刷新的时间排列不影响单步证据替代关系”这两条直觉在精确离散模型中均被严格推翻，但它们究竟是普适的系统灾难，还是依赖于先验锐度、无来源标记写回与独立刷新假设的脆弱边界？
- **改变判断的证据**：① 盲评构造并经高精度复算的等熵信号表（$d^\star=1.758859007132424\ldots$）与 `4,096` 条来源可辨规则穷举给出了无可辩驳的精确数学边界；② 真实数据与阶段 5 法医反例（`Letter` 粗先验弥散导致 `Ask->Direct` 反向恢复、`0-bit` 掩码 `0.0434` 诊断反例、`Occupancy` `KB1` 成组 $C<0$ 及 `320/320` 刷新位持续重复）把理论成立的充要前提与真实系统的失效原因拆解得一清二楚。
- **受众价值**：对理论审稿人交付了零近似的组合与信息论反例；对系统研究者指明了两条零额外带宽即可消除病态的工程准则（双向协议显式罕见保护约束 / 流式接收端向记忆门控显式输入本地到达指示位 $m_t$）。

### 故事主线
1. **研究缺口**：双向交互语义通信与世界模型自写回接收机日益普及，但跨情境协议耦合外部性与训练期缺失写回动力学缺乏可证伪边界。
2. **精确离散分离**：在 `3-bit` 双向通信树（`115,929` 划分）中证明跨组升级触发罕见例外归零（阈值 $q^\star=(c-2)/2$，等熵表分岔）；在四状态自写回机（`256` 规则）中证明成组刷新训练将信息替代翻转为互补（$C=+1.7095\text{ bits}$）。
3. **理论级杀手基线**：穷举证明两阶段混合树在无免费时序边信道下无法突破直发与先问下界，随机化分时前沿为 $L^\star(r)=5+r$；而在 `4,096` 条来源可辨规则或任意概率读出下，自写回互补性翻转被 `100%` 消除（$C=-0.7282\text{ bits}$）。
4. **真实数据正面对决与意外反转**：`Letter #59` 出现反方向 `Ask->Direct` 跃迁（`'Q'` 恢复率 `+47.35 pp`），`Shuttle #148` 切换后 `64` 帧罕见故障零损失（`71.88%`）；`Occupancy #357` 与 `PersonLoc #196` 上四维门控接收机 `KB1` 成组减分散均为负（`-0.4541` / `-0.1071 nats`），主机制存活门禁全部被证伪。
5. **独立法医复算深挖根因**：`39,772` 格 `0 ULP` 复算同时揪出 `Letter` 二选一掩码 `0.90` 真值权重泄漏（`R18-F15 [S0]`）、`Shuttle` 基率致 `G2` 不可达（`R18-F12/F13`）及 `Occupancy` 分钟级量化刷新 `320/320` 重复与正类召回跨场次漂移（`R18-F33/F34`）。
6. **领域推论与留出集保护**：严守 `0/2` 解封，将两项精确理论成果沉淀为可发表定理，同时把实证负结果转化为后续实验设计的硬性排雷规范。

### 证据地图
| 核心主张 | 支撑证据与原始产物路径 | 限制与证据边界 |
| :--- | :--- | :--- |
| **主张 1**：`3-bit` 双向预算下跨情境接收端升级可致未升级罕见例外归零，且总体准确率、逐行 MAP 与条件熵均不足以决定最优协议 | `EXP-R18-01` Track A：`115,929` 划分穷举 `Direct_3Bit` 最小损失 `6/1550`（`200` 个最优码表 `100%` 恢复例外）、$q^\star=1/2$、无牺牲界 $c>4$、等熵表 $d^\star\approx 1.7589$ 逐行熵差 $2.22\times 10^{-16}\text{ nats}$（[track_a_exact_protocol_phase_curve_dev.csv](../experiments/exp_r18_01_bidirectional_rare_loss/track_a_exact_protocol_phase_curve_dev.csv)） | 泊松有限样本模拟直发代理未强制双冲突不相交（修正后 $N=15,500$ 尾部率 `14.8%->22.1%`，`R18-F10`）；分时前沿 $L^\star(r)=5+r$ 需共享随机性（`R18-F08`） |
| **主张 2**：真实 OCR 与航天器遥测未出现跨情境罕见例外坍缩（`Letter` 反升 `+47.35 pp`，`Shuttle` `46/64` 持平） | [summary_dev.json](../experiments/exp_r18_01_bidirectional_rare_loss/summary_dev.json)、[per_cohort_letter59_metrics_dev.csv](../experiments/exp_r18_01_bidirectional_rare_loss/per_cohort_letter59_metrics_dev.csv)、[per_block_shuttle148_metrics_dev.csv](../experiments/exp_r18_01_bidirectional_rare_loss/per_block_shuttle148_metrics_dev.csv)（全部 `0 ULP` 复核） | `Letter` 二选一掩码含 `0.90` 真值权重致 `0-bit` 掩码诊断器达 `0.0434`（`R18-F15 [S0]`），`Shuttle` `G2` 严格口径失败降为探索统计且 `ctx=0` 依赖真故障触发（`R18-F12/F26`） |
| **主张 3**：有限状态共享自写回与保号读出诱发刷新互补性翻转（`+1.7095 bits`），零比特来源可辨规则（`4,096` 穷举）或任意读出将其消除（`-0.7282 bits`），且单步切断可单独消除早到惩罚（`+1.4406 -> -0.2005 bits`） | `EXP-R18-02` Track A 精确穷举表（[track_a_exhaustive_256_vs_4096_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/track_a_exhaustive_256_vs_4096_dev.csv)，`60/60` 格 `0 ULP` 复核，阶段 5 扩展证明 `4,096` 规则在任意概率读出下亦保持缺失不变） | 唯一最优规则结论依赖保号读出（任意读出下有两条并列缺失保持最优规则） |
| **主张 4**：四维门控循环接收机在零带宽来源指示 `KB1` 下未保留成组正向排列效应（两域成组减分散均为负，`Occupancy` `KB1` 成组 $C=-0.1931\text{ nats}$） | [summary_dev.json](../experiments/exp_r18_02_writeback_refresh_complementarity/summary_dev.json)、[per_macro_block_occupancy357_metrics_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/per_macro_block_occupancy357_metrics_dev.csv)、[per_session_personloc196_metrics_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/per_session_personloc196_metrics_dev.csv)（`34,303` 格 `0 ULP`） | `Occupancy val` `320/320` 段 $a_1=a_2$ 高度持续且正类刷新召回漂移至 `12.96%`（`R18-F33/F34`）；连续模型在 `KB1` 分散或 `KB2` 下仍可因非线性/校准出现 $C>0$，单初始化收敛未穷尽（`R18-F38`） |

### 薄弱点
1. **实证通信信息结构污染（`R18-F15 [S0]`, `R18-F26`）**：在将离散上下文集映射为连续特征实验时，人为赋予真实候选更高先验权重或按真实故障构造监视窗口，会向接收端注入超越发送端消息的隐含真值线索。后续任何接收端侧信息实验必须保证候选集完全由接收端自身有噪观测生成（绝不引用真标签 $Y$）。
2. **物理采样率与条件独立证据不匹配（`R18-F33/F34`）**：`Occupancy #357` 总体单步准确率 `84.49%` 表面非退化，但分钟级慢变特性令相邻时隙刷新位 `99.87%` 重复，且多数类占比 `83.13%` 掩盖了正类召回崩塌。后续流式证据实验必须在实验前检查**相邻时隙条件变异率 $\Pr(a_t \ne a_{t-1} \mid Y)$** 与**少数类召回稳定性**。
3. **预注册常量跨数据集可达性预检不足（`R18-F12/F13`）**：统一预设 `+25 pp` 超基率门槛在基率 `78.41%` 的 `Shuttle` 上数学不可达，须在协议锁仓前按各数据集 `fit` 基率核验可行上界。

### 重写目标
- **保留并精炼理论定理**：将 `EXP-R18-01` 的“共享预算双向协议等熵分岔定理（$d^\star$）”与 `EXP-R18-02` 的“`256` 共享写回 vs `4,096` 来源可辨记忆互补性翻转与早到惩罚分离定理”整理为独立自洽的离散信息论命题；
- **归档当前两套实证跑线，转向第 19 轮零背景高分新课题**：不再对 `EXP-R18-01/02` 消耗确认集或追加修补轮次，直接进入已在隔离环境完成盲选与盲评冻结的第 19 轮新方向。

---

## 二、原有判断、意外现象、竞争解释、判别证据与适用边界（组会五要素速览）

1. **原有判断**：① `P-1` 预测在 `3-bit` 双向预算下升级 B 组接收端上下文将诱导协议从直发切换为先问，压垮未触碰 A 组罕见例外恢复率；② `P-3` 预测相同 `50%` 逐槽刷新率下成组训练会诱导连续神经接收机将外部刷新学成互补品，且简单缺失标记难以完全消除。
2. **意外现象**：① `Letter #59` 发生反号协议切换（`Ask1_Ans2 -> Direct_3Bit`，`'Q'` 恢复率从 `109/245 = 44.49%` 升至 `225/245 = 91.84%`），`Shuttle #148` 虽切换至 `Ask1_Ans1` 但 `64` 帧罕见阀门故障恢复数恒为 `46/64 = 71.88%`；② `Occupancy #357` 上连续 `Shared` 模型在成组与分散训练下均给出正 $C$（`+0.1923` vs `+0.2118 nats`，排列差 `-0.0195 nats`），而零比特来源指示 `KB1` 在成组训练下将 $C$ 压至 `-0.1931 nats`（`27/32` 宏块为负），且两套数据域 `KB1` 的成组减分散差值均为负（`-0.4541` 与 `-0.1071 nats`）。
3. **竞争解释与判别证据**：
   - 对 `EXP-R18-01`：精确枚举验证了粗先验弥散度决定初始协议位置，同时阶段 5 零消息掩码诊断（风险 `0.0434 < 0.04797`）判别出二选一场景 `0.90` 真值先验主导了 `99.48%` 的全局风险下降，且 $q=1$ 最优直发码表 `[0,0,0,0,1,0,0,0,0,0]` 仅用 `1 bit` 即单独隔离 `'Q'`（否定了“反向位挤占最后一位前向容量是唯一原因”）。
   - 对 `EXP-R18-02`：全程切断写回使 `Occupancy Shared` 的 $C$ 从 `+0.1923 / +0.2118` 骤降至 `-1.4313 / -0.9529 nats`（贴近 `C0 = -1.3500 nats`），证实在共享通道下自写回确实抬高了 $C$；但 `KB1` 负排列差、`ExplicitHold KB2` 仍出现小幅正 $C$（`+0.1180 / +0.2544 nats`）及 `Occupancy` `320/320` $a_1=a_2$ 判别出有限状态写回翻转并不会在来源可辨连续接收机中稳定存活。
4. **适用边界**：两项理论反例严格成立于各自离散信息结构；两项真实数据结论严格限定为开发集负向/探索性诊断，不作跨场景普遍性外推，四套确认留出集 `100%` 封存。
5. **最有解释力的一张图**：[fig_r18_diagnostic_mechanism.pdf](fig_r18_diagnostic_mechanism.pdf) / [fig_r18_diagnostic_mechanism.png](fig_r18_diagnostic_mechanism.png)（面板 A/B 展示 `EXP-R18-01` 理论坍缩 vs 真实字形反方向跃迁与风险交叉；面板 C/D 展示 `EXP-R18-02` `256 vs 4,096` 规则精确塌缩与双真实流四维门控接收机 `Shared vs FullCut vs KB1` 对比）。

---

## 三、本轮候选全表（按实测、仅有构造、文献已覆盖、待测四类状态划分）

| 候选标识与题目 | 盲评初排（`0%` 资产权重） | 查重后状态分类 | 科学裁决与下一步处置 |
| :--- | :---: | :---: | :--- |
| **`R18_BLIND_P1`（`EXP-R18-01`）**：共享双向预算下跨情境接收端升级与未触碰罕见例外恢复 | 第 1 名（`84.25`） | **已实测（开发集探索 + 理论穷举确认）** | **保留离散定理（`115,929` 划分 + $d^\star$ 等熵分岔 + $L^\star(r)=5+r$），归档实证线**（`G2/G4/G6/G7` 未过，`R18-F15 [S0]` 已披露，确认集封存） |
| **`R18_BLIND_P3`（`EXP-R18-02`）**：等码率刷新排列、接收端自我写回互补性与来源可辨门控对决 | 第 2 名（`82.50`） | **已实测（开发集负结果 + 有限状态定理确认）** | **保留 `256 vs 4,096` 规则穷举与早到惩罚分离定理，归档神经排列主线**（`G4–G7` 全败，`KB1` 否定正向排列存活，确认集封存） |
| **`R18_BLIND_P4`**：未知下游复核专家接手时的复核收益预见编码 | 第 3 名（`80.50`） | **部分文献覆盖 + 待测跨轮储备** | 三专家骨架与偏置随机访问编码（`arXiv:2302.08494`, `2604.21274`）相邻且盲评找出 `12.15%` 码本；暂存跨轮候选池 |
| **`R18_BLIND_P2`**：无排名 Top-$K$ 传输中竞争路配对诱导的预算反号 | 第 4 名（`75.50`） | **仅有构造 + 文献部分覆盖** | 与本分支选择偏倚家族相邻且 Oosterhuis 等（ICML 2024）已覆盖联合选择泄漏定义，`4-bit` 联合码本达 `85.25%`；备选存档 |

---

## 四、数据覆盖范围、复算入口与第 19 轮正在执行的任务

- **数据覆盖与封存审计**（详见 [R18_split_verification_report.json](../audits/R18_split_verification_report.json) 与 [DATASETS.csv](../../../DATASETS.csv)）：
  - **实验前零运行排雷否决**：`DS-EXT-UCI-ANURAN-406`（`OsteocephalusOophagus` 仅跨 `3 < 4` 个 `RecordID`）；
  - **本轮开发集已评、确认集 `100% SEALED_NOT_RUN`**：`DS-EXT-UCI-LETTER-59`（十字母实测 `fit=2,249 / cal=1,193 / val=2,385`［`40` 簇，`245` 个 `'Q'`］；全 26 字母留出 `4,000` 封存）、`DS-EXT-UCI-SHUTTLE-148`（`fit=18,000 / cal=10,500 / val=15,000`［`30` 块，`64` 帧故障］；留出 `14,500` 封存）、`DS-EXT-UCI-OCCUPANCY-357`（`fit=473 / cal=153 / val=320`［`32` 宏块］；留出 `241` 封存）、`DS-EXT-UCI-PERSONLOC-196`（`fit=[A,B] 2,328 / cal=[C] 1,279 / val=[D] 1,354`［单受试者 5 场伴随诊断］；留出受试者 `[E]` `43,692` 条原始记录封存）。
- **可独立重现与复算命令**（在仓库根目录执行，全程零确认集访问）：
  ```bash
  python experiments/r18_exact_stats.py
  python scripts/prepare_and_verify_r18_datasets.py --verify-only
  CUDA_VISIBLE_DEVICES="" python experiments/exp_r18_01_bidirectional_rare_loss/run_exp_r18_01.py --mode dev
  CUDA_VISIBLE_DEVICES="" python experiments/exp_r18_02_writeback_refresh_complementarity/run_exp_r18_02.py --mode dev
  python scripts/plot_r18_diagnostic.py
  ```
- **原始结果与配置路径**：
  - 预注册协议与查重矩阵：[R18_S4_PREREGISTERED_PROTOCOL.md](../protocols/R18_S4_PREREGISTERED_PROTOCOL.md) · [R18_dedup_and_literature_matrix.md](../literature/R18_dedup_and_literature_matrix.md) · [R18_OPEN_TOPIC_SELECTION_RECORD_zh.md](R18_OPEN_TOPIC_SELECTION_RECORD_zh.md)
  - `EXP-R18-01`：[summary_dev.json](../experiments/exp_r18_01_bidirectional_rare_loss/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r18_01_bidirectional_rare_loss/frozen_params_dev.json) · [track_a_exact_protocol_phase_curve_dev.csv](../experiments/exp_r18_01_bidirectional_rare_loss/track_a_exact_protocol_phase_curve_dev.csv) · [letter59_cal_protocol_selection_dev.csv](../experiments/exp_r18_01_bidirectional_rare_loss/letter59_cal_protocol_selection_dev.csv) · [per_cohort_letter59_metrics_dev.csv](../experiments/exp_r18_01_bidirectional_rare_loss/per_cohort_letter59_metrics_dev.csv) · [per_block_shuttle148_metrics_dev.csv](../experiments/exp_r18_01_bidirectional_rare_loss/per_block_shuttle148_metrics_dev.csv)
  - `EXP-R18-02`：[summary_dev.json](../experiments/exp_r18_02_writeback_refresh_complementarity/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r18_02_writeback_refresh_complementarity/frozen_params_dev.json) · [track_a_exhaustive_256_vs_4096_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/track_a_exhaustive_256_vs_4096_dev.csv) · [cal_schedule_selection_summary_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/cal_schedule_selection_summary_dev.csv) · [per_macro_block_occupancy357_metrics_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/per_macro_block_occupancy357_metrics_dev.csv) · [per_episode_occupancy357_metrics_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/per_episode_occupancy357_metrics_dev.csv) · [per_session_personloc196_metrics_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/per_session_personloc196_metrics_dev.csv) · [per_episode_personloc196_metrics_dev.csv](../experiments/exp_r18_02_writeback_refresh_complementarity/per_episode_personloc196_metrics_dev.csv)
- **下轮（第 19 轮 · 开放科研探索第 4 轮 / 第五周期第 3 轮）已就绪并立即接续的任务**：
  - 在本轮阶段 4 运行期间，已在中性空临时目录并行完成第 19 轮阶段 A 四间零背景 `xhigh` 盲选题室（`4/4` 室 `0` 次本地 Shell 调用，`1,465` 行）与阶段 B 无项目背景 `0%` 本地资产权重独立盲评冻结（`1,510` 行，`packet_sha256 = 4131ea5af63dd2a1da12d461e97dd9829d4ccc483756dafd5a5fbe92b80e26d0`，`review_sha256 = 0cdcaa42e3fca2e1e76558a518c7ab2a84fb4b6e2ab31560c2d6258ca88b2c3f`，初排 `P-1 [88.5] > P-3 [86.9] > P-4 [80.7] > P-2 [79.7]`）；
  - 本轮发布核验完成后，第一时间在最新远端发布提交之上执行第 19 轮阶段 A+B 五份原稿逐字节恒等 Git 锚定，随后启动历史/跨实例查重与高判别实证设计（全面落实本轮 `R18-F12/F15/F33/F38` 四项方法学硬约束：接收端侧信息零真值引用、基率可达性预检、相邻步信号变异率与少数类召回预检、多随机初始化收敛记录）。
