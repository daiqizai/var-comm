# 第 18 轮阶段 4 事前锁定预注册实验协议（`R18_S4_PREREGISTERED_PROTOCOL.md`）

- **轮次与性质**：第 18 轮（`round18`，开放科研探索第 3 轮 · 第五周期第 2 轮）
- **查重前阶段 A+B 逐字节恒等 Git 锚定提交**：`d292f1a55fcb29bc828413ba98484321dc425b64`
- **零重叠划分证书**：[R18_split_verification_report.json](../audits/R18_split_verification_report.json)（SHA-256 `74719b311e2bdb4da7c5be7e8310392a7c7d87f613b5a0b11a2fd02d7e610593`）
- **第 17 轮阶段 5 审计整改强制执行条款（`R17-F01..F45`）**：
  1. **全历史 `confirm_holdout` 硬阻断（`R17-F03/F04`）**：两项实验全程在 `HoldoutZeroAccessMonitorR18(forbidden_substrings=("confirm_holdout",))` 监控下运行，阻断 `R1..R18` 任何确认集文件打开并在导出前执行 `/proc/self/fd` 快照核验。
  2. **前置门禁真正短路保护（`R17-F05`）**：前置门禁 `G1..G3` 必须在任何确认性 Bootstrap / 符号翻转回调运行前求值封存；若任一前置门禁未过，`run_confirmatory_stage_with_short_circuit_r18` 物理跳过确认性门禁回调（`confirmatory_callback_invocations == 0`）。
  3. **实测数值见证断言（`R17-F06`）**：全部预算与因果可见性检查必须返回 `(bool, non_bool_measured_witness)`。
  4. **校准与验证双表全量落盘（`R17-F17/F35`）**：同时落盘冻结模型参数 `frozen_params_dev.json`、校准集逐单位预测/摘要与验证集逐单位无损双精度 CSV，确保阶段 5 只读审计能够从归档产物逐位 `0 ULP` 重建全部指标与门禁。
  5. **零合成高斯噪声注入（`R17-F23`）**：全部真实数据轨道均直接使用真实传感器/视觉特征（`0` 处叠加人为高斯观测噪声）。

---

## 一、`EXP-R18-01`（盲选 `P-1`：共享预算双向协议中的跨情境接收端升级外部性与罕见例外丢失）

1. **核心科学问题与竞争解释**：
   - *解释甲（接收端过度自信或测试分布难度漂移）*：罕见关键例外恢复率下降是因为接收端置信度失准或样本自身观测改变，因此冻结旧协议仍会恶化，或校准后即可消除。
   - *解释乙（共享预算下的最优双向协议重分配）*：在逐次 `3-bit` 硬预算下，仅在无关任务组 B 上升级接收端辅助特征会使平均损失最优协议从 `Direct_3Bit`（`0b` 追问 + `3b` 回答，8 个正向槽位足以单独保护 A 组罕见高代价例外 $E$）切换为 `Ask1Bit_Ans2Bit`（`1b` 追问 + `2b` 回答，每问仅剩 4 个回答槽位，被迫在 5 选 1 的 A 组中牺牲加权概率质量最低的罕见例外 $E$），即使 A 组观测、真值与初始置信度 `0` 字节变化且接收端采用精确校准贝叶斯决策！
2. **三轨道实验与盲评杀手基线矩阵**：
   - **轨道 A（精确有理数与协议树解析验证）**：验证 10 含义 `1,550` 质量基准下 `Direct_3Bit` 风险 `6`（$E$ 恢复率 `100%`）vs `Ask1Bit_Ans2Bit` 风险 $L_{\mathrm{ask}}(q,c)=\min(c,5)+4-2q$（$c=3$ 时切换阈值 $q^*=1/2$，$c>4$ 时永不牺牲 $E$）、盲评准确率与后验熵精确匹配构造（$d^\star\approx 1.7588590071048047$，首猜准确率同为 `68.000000%`、后验熵差 $<10^{-14}$，中部升级保持直发 `100%` 恢复而尾部升级切换先问 `0%` 恢复）以及确定性 vs 时间共享保护前沿 $L^*(r)=5+r$。
   - **轨道 B1（主实证集 `DS-EXT-UCI-LETTER-59`：`fit=5,668`, `cal=3,000`, `val=6,000`［`40` 个无重叠 `150` 字符簇］）**：
     - 10 类易混淆大写扫描字符：A 组圆弧族 `{C, G, O, D, Q}`（关键例外 $E=\text{Q}$，错判代价 $c_E = 3$，普通错误代价 `1`，在自然歧义流中按固定确定性抽样构成 A 组稀有尾部 `1/15` 先验，且在全部 $q\in\{0.00, 0.25, 0.50, 0.75, 1.00\}$ 下 **A 组所有样本、特征与接收端输入逐字节恒等**）与 B 组竖干族 `{B, P, R, E, F}`，外加跨族两两候选歧义情境。
     - 发送端观测完整 16 维扫描特征（不知接收端当前面对哪一候选集合）；接收端知道候选集合并观测前 6 维粗外框特征，仅在 B 组按覆盖率 $q$ 额外获得后 10 维笔画相关特征（同时在 $q=1.0$ 比较 B 组“中频候选区分线索”与“尾部候选区分线索”两种升级）。
     - **完整 6 方案同源配对对决（严格核算双向总比特）**：
       1. `P1_JointRelearned_3Bit`：在 `fit+cal` 上按经验加权风险从 `Direct_3Bit`（`3b` 正向、`0b` 反向）与 `Ask1Bit_Ans2Bit`（`1b` 反向问题选择 + `2b` 正向回答，合计 `3b`）中联合学习并选择最优协议；
       2. `C1_Frozen_q0_Protocol`：冻结 $q=0$ 学得的通信协议，仅允许接收端在 B 组使用升级后的特征做贝叶斯解码；
       3. `C2_NoQuery_Direct3Bit`：保持 `3b` 总预算但禁止反向追问；
       4. `C3_FreeReverse_1bAsk_3bAns`：提供 `1b` 免费反向询问加 `3b` 正向回答（总计 `4b`，检验反向询问挤占正向回答容量是否为必要因果环节）；
       5. `KB1_StaticGrouping_3Bit`：盲评提出的无双向交互同容量静态分组优化器；
       6. `KB2_RareProtected_3Bit`：盲评杀手基线——在校准集上施加关键例外最低条件恢复率约束（$\mathrm{Rec}_{\mathrm{cal}}(E)\ge 0.80$）的确定性保护码表。
   - **轨道 B2（未经任何人为降采样的天然罕见故障伴随集 `DS-EXT-UCI-SHUTTLE-148`：`fit=18,000`, `cal=10,500`, `val=15,000`［`30` 个 `500` 帧遥测块，含 `64` 帧真实罕见阀门故障 `{2,3,6,7}`］）**：在 `2-bit` 紧预算（直发 4 码字 vs `1b` 接收端工况询问 + `1b` 发送端回答）下，仅升级接收端在常规/旁路散热工况上的辅助传感器特征，检验天然 `0.42%` 稀有阀门故障是否发生跨情境连带漏检。
3. **预注册门禁（`G1..G7`，所有确认性门禁联合通过方可申请解封确认集）**：
   - `G1`（零重叠与零确认集触碰）：`letter59` 与 `shuttle148` 跨四划分特征 SHA-256 交集为 `0`，且 `HoldoutZeroAccessMonitorR18` 零违规；
   - `G2`（非坍缩与 `100%` 全样本重复性）：两数据集发送端 `cal` 分类准确率均比多数类基率高出 $\ge 25.0\text{ pp}$，且 `val` 主协议预测双次独立推理不一致率为 `0.0`；
   - `G3`（最低统计功效）：`letter59 val` 主效应在 `40` 个独立文档簇上的非零差异簇数 $\ge 15$（$p_{\min}\le 2^{-15}$）；
   - `G4`（跨情境罕见例外坍缩与平均风险改善并存）：在 `letter59 val` 上，$q=0 \to q=1$ 时 `P1_JointRelearned_3Bit` 的总体加权平均风险显著下降（双侧 95% CI 上界 $<0$，单侧 $p\le 0.025$），**但完全未触碰的 A 组关键例外 $E$ 条件恢复率下降至少 `25.0 pp`**（单侧 97.5% LCB $\ge 15.0\text{ pp}$，单侧符号翻转 $p\le 0.025$）；
   - `G5`（因果机制三联锁定）：冻结协议 `C1_Frozen_q0_Protocol` 与免费反向位 `C3_FreeReverse_1bAsk_3bAns` 在 $q=0 \to 1$ 时 A 组关键例外恢复率下降均 $\le 2.0\text{ pp}$（证伪接收端过度自信并确证反向位挤占正向回答容量是必要原因）；
   - `G6`（超越盲评静态分组与保护码表权衡验证）：盲评静态分组 `KB1_StaticGrouping_3Bit` 无法同时取得 `Ask1Bit_Ans2Bit` 的总体低风险与 `KB2_RareProtected_3Bit` 的罕见恢复率，且若 `KB2_RareProtected_3Bit` 以极小总体风险代价完全消除罕见损失且优于复杂联合学习，则如实判定简单保护码表获胜（不夸大复杂学习协议必要性，同时要求天然稀有故障集 `shuttle148` 亦显著复现 $\ge 15.0\text{ pp}$ 罕见故障恢复率坍缩，$p\le 0.025$，方可晋级确认集）；
   - `G7`（B 组候选区分结构独立作用）：在 `letter59 val` 上匹配 B 组升级后总体首猜准确率（差距 $\le 2.0\text{ pp}$）的尾部线索升级相对中部线索升级产生至少 `15.0 pp` 的关键例外恢复率分化（$p\le 0.025$）。

---

## 二、`EXP-R18-02`（盲选 `P-3`：等码率训练刷新排列、接收端自我写回互补性与缺失感知门控对决）

1. **核心科学问题与竞争解释**：
   - *解释甲（输入来源混淆与结构错设）*：成组训练与分散训练诱导刷新互补性翻转（$C>0$）仅发生在像 `MirrorComm` 式 (8) 那样**强制把内部预测写回与同向外部证据混入同一无来源标记更新通道**的接收端中；一旦如盲评 `4,096` 规则定理与 `GRU-D` 那样给予接收端零通信开销的显式缺失/来源指示（`is_external_refresh`），梯度训练接收端会自动学会缺失保持/阻尼，令 $C>0$ 与 `101 > 011` 劣势普遍消失！
   - *解释乙（通用有限记忆学习历史效应）*：即便循环神经接收端显式拥有输入来源指示（可自由区分外部刷新与缺失时隙）并经过独立温度校准，成组突发刷新训练仍会通过梯度优化塑造出需要连续外部证据才能翻转的强吸引子记忆动力学，使 $C_{\mathrm{grouped}} - C_{\mathrm{dispersed}} > 0$ 且 $C_{\mathrm{grouped}} > 0$ 依然显著存活，并使记忆感知调度超越简单分歧补发基线！
2. **三轨道实验与 $2 \times 4 \times 3$ 正交设计**：
   - **轨道 A（精确穷举核验）**：独立穷举固定符号语义下 `256` 种对称规则（核验成组 `C = +1.709452`、`101` `5.833823 > 011 4.393196` vs 分散 `C = -0.514316` vs 完整贝叶斯累计基准 $C^*_{\mathrm{cum}} = -0.512929$）、任意概率读出替代规则 `(+2,-1,-1,-2)`（`2.465601`）、**盲评全部 `4,096` 种来源可辨规则穷举**（两组训练收敛至同一缺失保持规则 $C = -0.728206$）以及第 2 步单步写回阻断（`101` 降至 `4.192664 < 4.393196` 而 $C_{\mathrm{single\ cut}} = +1.508920$）。
   - **轨道 B1（主实证集 `DS-EXT-UCI-OCCUPANCY-357`：零合成噪声，场次隔离 `fit=473` 段、`cal=153` 段、`val=320` 段［`32` 个按序宏块］）** & **轨道 B2（跨模态按人隔离伴随集 `DS-EXT-UCI-PERSONLOC-196`：`fit=[A,B] 2,328` 段、`cal=[C] 1,279` 段、`val=[D] 1,354` 段）**：
     - 严格等码率训练条件：8 时隙片段中每步 `1 bit` 正向容量（传外部刷新 $A_t\in\{0,1\}$ 或传新消息；每省略一次传新严格计入 `1 bit = ln(2) nats` 机会成本）。`Grouped`（`11110000` 全部 8 种循环移位均匀混合）与 `Dispersed`（`11001010` 全部 8 种循环移位均匀混合）在**总刷新次数（`4/8`）、平均码率（`50%`）、每个时隙 $t=1..8$ 的边际刷新概率（恒为 `50.000000%`）、信源样本、优化器步数与隐藏状态维度（$d_h = 4$）上 100% 严格相等**！
     - **四种同容量接收端结构**（均在 `fit` 训练、在 `cal` 做逐时隙温度校准以排除普通置信度失准！）：
       1. `Arch1_SharedWriteback_GRU`（对齐 `MirrorComm` 式 (8)：缺失刷新时将自身当前硬/软预测写回同一输入通道，无来源指示位）；
       2. **`KB1_SourceAware_MissingIndicator_GRU`（盲评头号杀手基线）**：输入显式包含 `[观测值(缺失置0), is_external_refresh ∈ {0,1}]`（接收端本就知道本时隙收到的是刷新还是新消息，故额外通信开销严格为 `0 bit`！），允许网络自由学习保持、衰减或自更新；
       3. `KB2_ExplicitHoldOnMissing_GRU`：缺失外部刷新时结构性冻结隐藏状态 $h_t = h_{t-1}$；
       4. `C0_Exact_Empirical_Bayes`：从 `fit` 估计初始与单步似然比的精确贝叶斯对数赔率累加器。
     - **三种部署因果干预与调度对决**：
       - 部署干预：`Normal`（正常运行）、`SingleStep_t2_Cut`（$t=1$ 后克隆状态、仅阻断 $t=2$ 缺失写回）、`Full_Writeback_Cut`（部署期全程禁止缺失写回）；
       - 测量二阶互补性 $C = J_{10000000} + J_{01000000} - J_{00000000} - J_{11000000}$（单位：累计对数损失 nats，传新机会成本在二阶差分中精确抵消）、早到 vs 连续到达差 $\Delta_{\mathrm{early}} = J_{10100000} - J_{01100000}$，以及最佳固定排程 vs **`KB3_Disagreement_Resend`（首步刷新后仅在与接收端原判断冲突时第 2 步补发，`0` 额外模式位）**！
3. **预注册门禁（`G1..G7`，按盲评第 9.1 节标准：唯当来源可辨神经接收端 `KB1` 中现象仍显著存活且击败 `KB3_Disagreement_Resend` 时方可申请解封确认集！）**：
   - `G1`（跨场次/跨人零重叠与零确认集访问）：`occupancy357` 与 `personloc196` 跨划分零交集，且 `HoldoutZeroAccessMonitorR18` 零违规；
   - `G2`（自然有噪非退化与 `100%` 重复性）：`occupancy357 cal` 初始判断与单步刷新准确率均处于非退化有噪区间 `[65%, 96%]`，且 `val` 双次推理最大绝对差 $\le 10^{-12}$；
   - `G3`（最低统计功效）：`occupancy357 val` `32` 个按序宏块上主比较非零差异宏块数 $\ge 15$；
   - `G4`（共享写回通道下的排列诱导互补性实证验证）：在 `occupancy357 val` 上，经 `cal` 温度重新校准后，`Arch1_SharedWriteback_GRU` 在成组训练下的互补性显著高于分散训练（$C_{\mathrm{grp}} - C_{\mathrm{disp}} \ge 0.05\text{ nats}$，$97.5\%$ 单侧 LCB $>0$，$p\le 0.025$）且 $C_{\mathrm{grp}} > 0$、$\Delta_{\mathrm{early}} = J_{101} - J_{011} > 0$，单步 $t=2$ 写回阻断至少消除 `50%` 的 $\Delta_{\mathrm{early}}$ 劣势；
   - `G5`（盲评头号杀手基线 `KB1_SourceAware_MissingIndicator_GRU` 存活检验）：在**显式具备输入来源指示**的 `KB1_SourceAware_MissingIndicator_GRU` 上，$C_{\mathrm{grp}} > 0$ 且 $C_{\mathrm{grp}} - C_{\mathrm{disp}} \ge 0.03\text{ nats}$（单侧 97.5% LCB $>0$，$p\le 0.025$）依然成立！（若 `KB1` 将 $C_{\mathrm{grp}}$ 压回 $\le 0$ 或消除排列差，则诚实判定盲评“输入来源混淆/结构错设”解释获胜，`G5` 失败，不解封确认集，同时确立“世界模型通信接收端只需零带宽来源门控即可根除写回锁定”的重要负向机制结论！）；
   - `G6`（跨模态一致性）：跨人 UWB 姿态集 `personloc196 val` 在 `KB1` 上呈现与 `occupancy357` 同向的正互补性偏移（$C_{\mathrm{grp}} - C_{\mathrm{disp}} > 0$ 且 $C_{\mathrm{grp}} > 0$）；
   - `G7`（信源侧调度经济净收益）：计入全部传新 `1 bit = ln(2) nats` 机会成本与模式开销后，针对记忆动力学的排程优化在 `occupancy357 val` 上显著击败简单零模式位基线 `KB3_Disagreement_Resend`（累计损失降低 $\ge 0.02\text{ nats}$，97.5% LCB $>0$，$p\le 0.025$）。

<!-- R18_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP-R18-01": {
    "experiment_id": "EXP-R18-01",
    "budget_bits_letter": 3,
    "budget_bits_shuttle": 2,
    "rare_exception_cost_c": 3,
    "letter_val_cohorts": 40,
    "shuttle_val_blocks": 30,
    "min_excess_over_baserate": "1/4",
    "min_discordant_units": 15,
    "min_rare_recovery_drop": "1/4",
    "min_rare_drop_lcb": "3/20",
    "max_frozen_or_free_drop": "1/50",
    "min_shuttle_rare_drop": "3/20",
    "min_tail_vs_mid_gap": "3/20",
    "kb2_min_cal_rare_recovery": "4/5",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  },
  "EXP-R18-02": {
    "experiment_id": "EXP-R18-02",
    "horizon_slots": 8,
    "train_refreshes_per_episode": 4,
    "new_msg_opportunity_cost_bits": 1,
    "hidden_dim": 4,
    "occ_val_macro_blocks": 32,
    "min_cal_noisy_acc": "13/20",
    "max_cal_noisy_acc": "24/25",
    "min_discordant_units": 15,
    "min_shared_c_shift_nats": "1/20",
    "min_single_cut_early_relief_frac": "1/2",
    "min_source_aware_c_shift_nats": "3/100",
    "min_gain_over_disagreement_resend_nats": "1/50",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R18_EXECUTABLE_CONSTANTS_JSON_END -->
