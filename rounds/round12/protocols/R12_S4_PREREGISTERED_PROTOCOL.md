# 第十二轮（第三周期第 4 轮：幸存者集中挑战、外部几何有效性与信息机会成本终审）阶段 4：零自由度预注册实验与单次留出确认协议

- **制定时间（严格早于首次 `--mode dev` 运行）**：`2026-12-29 09:33 (+08:00)`
- **适用范围**：经阶段 3 独立 `xhigh` 反方盲审（[R12_adversarial_review.md](../reviews/R12_adversarial_review.md)，`2,982` 行，`cmd_exec = 0`）对第三周期四条幸存机制（`S1, S2, S3, S4`）的 6 项压力测试提案完成数学核验后：
  - **数学结案 2 项（零实测算力浪费）**：① `#2`（`S1/S3` 有限状态感知容差 $\tau$ 相变：经 `1,760` 项非负整数 Bernstein 多项式系数证明，在 $\tau_{\mathrm{switch}} = \frac{43}{11400} \approx 0.00377193$ 处 `K=2` 与 `K=4` 发生共同事实遗忘，`K=2 \to K=4` 增比特恶化归零但两码率稀有事实漏报率双双升至 `88.5%–93.0%`；同容差 `0-bit` 基线下反射对称三态 `S1` 逐簇严格帕累托支配归零）；② `#6`（`S2` 专用误码率导频路由：证明 $I(\tilde p; Y^{1:W}\mid C)=0$ 与三阶奇偶混合漂移精确系数 `6`，指出 `0.25` 交点依赖免费无误索引且 FEC 上下文前缀重编码构成零增量导频基线）。
  - **晋级阶段 4 零自由度实测终审 3 项（固定家族规模 $m = 3$，单侧家族显著性 $\alpha = \frac{1}{20} = 0.05$，首步 Bonferroni 门槛 $\frac{1}{60} \approx 0.0166667$）**：
    1. **`EXP-R12-01`（`E1`，挑战 `S3` 并检验 `S1` 发送端替代解释）**：连续高维语义空间中的事实遗忘（`K=2 \to K=4 \to K=8`）与树形嵌套矢量量化修复的失真代价；
    2. **`EXP-R12-02`（`E2`，挑战 `S2`）**：真实高维连续数据几何下的 Hadamard 等能量白化物理噪声生成创新核（`P2`）对决原空间 16 中心量化（`D3`）、同信道非均匀奇重复（`D4, D5`）、一阶 `[8,4,4]` Reed–Muller 软后验解码（`D6`）及最优传输 `0-TV` 解码（`D7`）；
    3. **`EXP-R12-03`（`E3`，合并 `#1 + #4` 挑战 `S4`）**：付费因果空间相关性探测、双槽资源替代有限期限动态规划重传（`S10`）与分歧区方向校准安全半径（$\delta_{\mathrm{safe}}$）终审。

---

## 一、实验前字节级 Git 锁仓清单与上一轮法医审计（`R11-F01..F18`）工程闭环

1. **受字节级实验前 Git 锁仓约束的核心协议、划分证书与求解器清单（严禁在首次 `--mode dev` 运行后修改任何一字节）**：
   - `rounds/round12/protocols/R12_S4_PREREGISTERED_PROTOCOL.md`
   - `rounds/round12/audits/R12_split_verification_report.json`
   - `scripts/prepare_and_verify_r12_datasets.py`
   - `experiments/r12_exact_stats.py`
   - `experiments/exp_r12_01_continuous_fact_forgetting/cont_vq_core.py`
   - `experiments/exp_r12_01_continuous_fact_forgetting/run_exp_r12_01.py`
   - `experiments/exp_r12_02_hadamard_innovation_vq/hadamard_phy_core.py`
   - `experiments/exp_r12_02_hadamard_innovation_vq/run_exp_r12_02.py`
   - `experiments/exp_r12_03_paid_causal_bcast_voi/paid_voi_bcast_core.py`
   - `experiments/exp_r12_03_paid_causal_bcast_voi/run_exp_r12_03.py`
   - **纯展示绘图脚本显式分离声明**：`scripts/plot_r12_diagnostic.py` 仅读取已锁定的 JSON/CSV 结果渲染四联诊断图（且误差棒严格绑定对应检验端点，闭环 `R11-F16`），不列入求解器字节冻结清单。
2. **`R11-F01..F18` 全部 18 项法医审计发现的工程闭环**：
   - **`R11-F01`（协议有理数常数与可执行代码双向机读校验）**：本协议第六节嵌入 `R12_EXECUTABLE_CONSTANTS_JSON` 机读块；三项求解器在启动首行强制调用 `verify_protocol_rational_constants_r12` 逐键比对精确 `Fraction`/`int`/`str`，任何分母或阈值笔误直接拒绝运行。
   - **`R11-F02`（透视凸性与私有随机化极点证书）**、**`R11-F03`（调用级 `CallLevelSeedLedgerR12` 杜绝同一独立种子跨调用重实例化）**、**`R11-F04/F05`（整数充分统计量概率守恒与分区语义硬校验）**、**`R11-F06/F18`（多数据集原子预检锁、兄弟实验内部 `experiment_id` 防伪核验与独立阶段 5 签发 `R12_S5_holdout_clearance_*.json` 硬门禁）**、**`R11-F07`（共享随机性最优面次级目标全局对偶定价）**、**`R11-F08`（精确 `Fraction` 簇差值与精确整数上取整加权符号翻转检验）** 及 **`R11-F11/F12/F17`（块内自相关、方向校准安全半径与保护带三元组核验）** 均已在 `experiments/r12_exact_stats.py` 单元测试通过。

---

## 二、4 套公开权威数据源、跨数据集同源谱系排雷与预锚定留出集封存规则

所有 `*_confirm_holdout.json` 在 `--mode dev` 及阶段 5 `dev` 法医审计期间保持 **100% 零打开、零读取、零哈希触碰**；对应 SHA-256 摘要由 [R12_split_verification_report.json](../audits/R12_split_verification_report.json)（SHA-256: `83436466a1b4145d19e6243be4775def3e504da9fa790d8a8f55131e889cc878`）事前加密锚定：

| 实验归属 | 数据集键名与标识 | 独立统计单位与精确条数（`dev` / `confirm_holdout`） | `dev` 清单 SHA-256 / 预锚定 `confirm_holdout` SHA-256 |
| :--- | :--- | :--- | :--- |
| `EXP-R12-01` & `EXP-R12-02` 主集 | `har240_cont` (`DS-EXT-UCI-HAR-240`) | 受试者零交集：`fit = 6` 人 (`1,860` 窗)，`val = 18` 人 (`6,159` 窗)，`confirm_holdout = 6` 名跨轮完全未见人 (`2,280` 窗) | `dev`: `7a601e1f65e0845a655f914439e27c0dec27403ed563283509c55ab1ff374d4b`<br>`holdout`: `1798791954bb30e79dd839b6c2518eff66bdb48b8105a31d7e497c57f3a40d76` |
| `EXP-R12-01` & `EXP-R12-02` 伴随集 | `gasdrift224_cont` (`DS-EXT-UCI-GAS-DRIFT-224`) | 36 个月时序批次零交集：`fit = 2` 批 (`1,689` 条)，`val = 6` 批 (`8,151` 条)，`confirm_holdout = 2` 批 (`4,070` 条) | `dev`: `eb68891ef0aefa749640d572e9944bf6b4e75045f12443d88d9037b7ea73e138`<br>`holdout`: `d7287cc273481510047e2381abf6c8bb4243cdbc9ede726f373e481056117b8f` |
| `EXP-R12-03` 无线广播主集 | `mercator802154_bcast` (`DS-EXT-OPENWSN-MERCATOR-802154`) | `509` 组 `fit` 资格固定信道广播三元组：`fit = 7,126` 串，`cal = 3,563` 串，`val = 10,689` 串 (`1,068,900` 包)，`confirm_holdout = 3,563` 串 | `dev`: `03f7b0d389dcd5ba37f97ee123f4de704b7125d0020b7a11825e9989c86f868a`<br>`holdout`: `05397e49113e231a28d6d2cd91fc8c48798b955e8fc2994e3a2c844c84013bd9` |
| `EXP-R12-03` 电网任务流 | `tetouan849_voibcast` (`DS-EXT-UCI-TETOUAN-POWER-849`) | `>=168` 空闲小时保护带隔离：`fit = 11,084`，`cal = 8,060`，`val = 12,092` (`84` 日)，`confirm_holdout = 4,028` (`28` 日) | `dev`: `574414b4dfeed8592914e4475a5515809ed2cbed6ff363256ccc85e466723792`<br>`holdout`: `ef854a4fc0b695f7ec517400819560027cec3b067d25537b62d74fa2988df8bd` |

1. **`har240_cont`（`DS-EXT-UCI-HAR-240`，[UCI Human Activity Recognition Using Smartphones #240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)，CC-BY-4.0，`30` 名受试者、`10,299` 条 `561` 维连续惯性特征窗）**：
   - **跨数据集同源受试者谱系排雷（严格执行总指令第 4.2 节）**：经核查，`UCI HAR #240`（v1.0）与第二轮曾用于原始 50Hz 姿态转换静默控制淘汰实验的 `DS-EXT-UCI-HAPT-341`（v2.1）共享同一批 `30` 名意大利热那亚大学 Smartlab 志愿者（`subject 1..30`）。第二轮 `HAPT #341` 开发集仅读取过 `15` 名志愿者 `{3,7,8,10,11,12,13,14,15,16,22,23,24,26,27}`（且该实验在第二轮已被淘汰、从未影响第三周期 `S2/S3` 方法设计），其余 `15` 名志愿者 `{1,2,4,5,6,9,17,18,19,20,21,25,28,29,30}` 在全部 11 轮历史中 **100% 从未触碰**。
   - **兼顾 `G1`（`>= 18` 名评估受试者）与零暴露独立确认集的三段受试者零交集划分**：
     - `fit`（`6` 人）：`[3, 7, 8, 10, 11, 12]`；
     - `val`（`18` 人，满足 `E1.5/E2.6` 门禁 `G1 >= 18`）：`[1, 2, 4, 5, 6, 9, 13, 14, 15, 16, 17, 18, 19, 22, 23, 24, 26, 27]`（其中 `9` 人在全部历史轮次中完全未见，逐受试者 CSV 显式标注 `in_r2_hapt_uninfluenced_dev` 供阶段 5 独立分层复核）；
     - `confirm_holdout`（`6` 人，`100% SEALED_NOT_RUN`）：`[20, 21, 25, 28, 29, 30]`（**同时与 `HAR #240` `fit/val` 及第二轮 `HAPT #341` `dev` 保持 100% 零受试者交集**）。
   - 事实定义固定为 $F = \mathbf{1}\{\text{activity} == \text{WALKING\_DOWNSTAIRS (3)}\}$，不作任何人工重采样，逐受试者独立聚合统计。
2. **`gasdrift224_cont`（`DS-EXT-UCI-GAS-DRIFT-224`，[UCI Gas Sensor Array Drift Dataset #224](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)，CC-BY-4.0，`10` 个跨越 36 个月的按时间顺序采集批次、`13,910` 条 `128` 维 16 路化学传感器连续响应向量，全部历史轮次 **100% 从未使用**）**：
   - 作为 `EXP-R12-01`（稀有目标气体 `Ammonia = class 3`）与 `EXP-R12-02`（真实 36 个月传感器漂移下的 128 维连续物理几何）的零重合跨域物理传感伴随验证集：
     - `fit`：`batch 1..2`（`1,689` 条）；`val`：`batch 3..8`（`6` 个漂移批次共 `8,151` 条）；`confirm_holdout`：`batch 9..10`（`4,070` 条，`100% SEALED_NOT_RUN`）。
3. **`mercator802154_bcast`（`DS-EXT-OPENWSN-MERCATOR-802154`，[UC Berkeley / Inria OpenWSN Mercator IEEE 802.15.4 50-Node Multi-Receiver 100-Packet Broadcast Traces](https://github.com/openwsn-berkeley/mercator_data)，`lille` 测试床 `7` 场按时间顺序采集实验）**：
   - **代理受限合规替代与数据资格透明声明（执行总指令第 4.6 节与阶段 3 盲审 `E3.1 / 4.1`）**：盲审点名的 Zenodo `FlockLab v1.3.1`（`zenodo.org`）受容器网络代理 `HTTP 403` 拦截，且我们严格执行盲审否决令，**绝不使用**无逐包广播序号的 `UJIIndoorLoc #310` 冒充广播丢包。改用加州大学伯克利分校与 Inria 联合发布的 **OpenWSN Mercator 真实 50 节点 IEEE 802.15.4 逐包对齐 100 包广播轨迹集**（每次事务由单一物理发送器 `srcmac` 在固定频段连续广播 `nbpackets = 100` 个带序号 `pkctr = 0..99` 及硬件 `CRC` 校验的数据包，其余 49 个物理接收节点同步记录逐包到达位串）。
   - 时间顺序隔离（相邻划分间留出未用采集场次作时间保护间隔）：`fit` 为 `2017-06-17` 与 `06-18` 两场；`cal` 为 `2017-06-19_17:26`；`val` 为 `2017-06-21`、`06-22`、`06-23` 三场；`confirm_holdout` 为 `2017-06-26`（`100% SEALED_NOT_RUN`）。
   - 仅依据 `fit` 期边缘送达率以精确有理数筛选固定射频信道 `(srcmac, frequency)` 下满足 $\frac{3}{4} \le \hat q_1, \hat q_2 \le \frac{17}{20}$ 且 $|\hat q_1 - \hat q_2| \le \frac{1}{20}$ 的全部 `(srcmac, frequency, rx1_mac, rx2_mac)` 广播三元组；同时在 `G1` 中如实检验原始无线采集独立自然日是否达到 28 天（Mercator `lille` 公开总场次跨越 10 天、`val` 含 3 个独立采集日，故按盲审第 4.1 节严格区分 `G1_detail_min10_triples_and_28_task_days` 与 `G1_detail_28_distinct_wireless_campaign_days`，不临时放宽 `G1` 门槛）。
4. **`tetouan849_voibcast`（`DS-EXT-UCI-TETOUAN-POWER-849`，[UCI Power Consumption of Tetouan City #849](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city)，CC-BY-4.0，`52,416` 条 10 分钟级三座城市配电变电站负荷流）**：
   - 严格沿用双向 `>= 168` 完整空闲小时（`7` 整天 = `1,008` 步）清空保护带划分，确保 `confirm_holdout` 保持 `100% SEALED_NOT_RUN`，且滞后特征 `{t-1008, t-144, t-1, t, t+1}` 跨划分索引交集恒为 `0`。构造 `E3.2` 总负荷上升事实 $F_{t+1} = \mathbf{1}\{L_{t+1} > L_t\}$，并按 `E3.1` 额外对第十一轮原始 0 索引第 8 校准箱（`cal = 106/151 -> val = 0.53125`）做完整方向校准复核。

---

## 三、`EXP-R12-01`（`E1`）零自由度技术规格

1. **两种连续表示体制（仅在 `fit` 上拟合标准化与逻辑回归评分器，测试编码器严禁读取真实标签 $F$）**：
   - **体制 I（纯无监督连续空间）**：删除 `fit` 上方差 $\le 10^{-12}$ 的退化维并标准化后，$\phi_I(X) = (X - \bar X_{\mathrm{fit}})/\sqrt{2 V_X}$。
   - **体制 II（带冻结语义评分的连续空间）**：在 `fit` 上精确最小化 $\frac{1}{N_{\mathrm{fit}}}\sum_n [\log(1 + e^{b + w^\top X_n}) - F_n(b + w^\top X_n)] + \frac{1}{200}\|w\|^2$（阻尼牛顿精化至 $\|\nabla\|_\infty \le 10^{-13}$），令 $s(X) = \sigma(b + w^\top X)$，定义 $\phi_{II}(X) = (\sqrt{\frac{3}{8 V_X}}(X - \bar X_{\mathrm{fit}}),\ \sqrt{\frac{6}{5}}\, s(X))$。
2. **同预算方法 `A..G` 与参数固定值**：
   - 码本规模 $K \in \{2, 4, 8\}$，感知插值参数 $\alpha \in \{0, \frac{1}{2}, 1\}$，`PCG64` 初始化种子 `0..31`（共 `32` 次，单次最大迭代 `300` 步），已发现近优解集合 $\mathcal A_K = \{e : \widehat D(e) \le (1 + \frac{1}{100})\min_{e'} \widehat D(e')\}$。
   - 对比 `A`（独立训练普通欧氏 VQ）、`B`（固定最优 `K=2` 父桶后逐层二分树形嵌套 VQ）、`C`（保留 `K=2` 消息位并递归量化残差）、`D`（按 $s(X) \ge 1/2$ 分区后各区 `K/2` 级 VQ）、`E`（仅对 $s(X)$ 做精确一维 `K` 级量化）、`F`（`fit` 受试者内部事实标签置换负对照）、`G`（弃用新增消息位保持 `K=2` 方案）。
3. **主终点与五重硬门禁（`G1..G5`）**：
   - 对每名评估受试者以精确 `Fraction` 计算 $J_{K,i} = \operatorname{Var}_i(P_i(F=1\mid M_K)) / [\pi_i(1-\pi_i)]$ 与体制 II 主终点 $\Delta_i = J_{2,i} - J_{4,i}$（$\mathrm{SESOI}_{E1} = \frac{1}{10} = 0.10$），以及 $\Gamma_i = J_{4,i}^{\mathrm{nested}} - J_{4,i}^{\mathrm{free}}$、$C_i = (D_{4,i}^{\mathrm{nested}} - D_{4,i}^{\mathrm{free}})/D_{4,i}^{\mathrm{free}}$。
   - `G1`：至少 `18` 名评估受试者具有两类事实样本且体制 II 中位 $J_{2,i} \ge \frac{1}{4}$；`G2`：树形嵌套所有受试者满足 $J_{2K}^{\mathrm{nested}} \ge J_K^{\mathrm{nested}} - 10^{-8}$ 且测试编码器不读标签；`G3`：$\Delta_i - \frac{1}{10}$ 单侧精确符号检验 $p \le \frac{1}{60}$ 且中位 $\Delta_i \ge \frac{1}{10}$；`G4`：$\mathcal A_2 \times \mathcal A_4$ 最不利组合中位遗忘 $\ge \frac{1}{20}$ 且置换对照 `F` 中位 $|\Delta^{\mathrm{perm}}| < \frac{1}{20}$；`G5`：$\alpha=1$ 下冻结评分器读取重构特征的阳性保持率中位下降 $\ge \frac{1}{20}$，且最佳无遗忘同预算修复方案的中位相对失真代价 $> \frac{1}{20}$（`5%`）。

---

## 四、`EXP-R12-02`（`E2`）零自由度技术规格

1. **固定信道与白化模型**：$m = 8$ 次 $\mathrm{BSC}(p_0)$ 使用（$h_2(p_0) = \frac{1}{2},\ p_0 \approx 0.110027864438$），数字等效预算 $k = 4$ 比特（$K = 16$），$R_c = 0$，物理单元数 $2^8 = 256$。仅在 `fit` 上做一次 PCA 取前 8 主成分并执行归一化 Sylvester–Hadamard 旋转白化 $Z = H_8 \Lambda_8^{-1/2} U_8^\top (X - \mu)$ 及八层等质量中位数切分；**原始全空间剩余方差 100% 计入总方差 $V_i$ 与全部方法失真**。
2. **双层次评价与全套强基线（`P1..P4`, `D1..D7` + 协方差秩全局下界 $2\sum_{r \ge 16}\lambda_{r,i}$）**：
   - **层次 A（已知经验信源）**：精确有理数分裂边界原子使 `256` 单元各具精确质量 $\frac{1}{256}$（输出边缘 $\mathrm{TV} = 0$），同时用 Walsh 谱公式与 $256 \times 256$ 转移矩阵交叉核对归一化失真。
   - **层次 B（冻结跨人部署）**：完全冻结 `fit` 分区阈值与条件生成核，在未见测试受试者上同时审计归一化部署失真与 256 标签分区感知误差 $\mathrm{TV}_{\mathrm{part},i} \le \frac{1}{200} = 0.005$。
   - 正式主终点 $\Delta_i^{\mathrm{phy}} = (D_{b^\star_{\mathrm{fit}},i} - D_{P2,i})/V_i$（其中 $b^\star_{\mathrm{fit}} \in \{D1,\dots,D7\}$ 仅按 `fit` 失真事前冻结选定；同时单列逐受试者全知最小上界 $\min_{b\in\{D1..D7\}} D_{b,i}$、理想无误 4 比特组 `D1..D3` 与实际 8 次 BSC 组 `D4..D7`）。
3. **五重硬门禁（`G1..G5`）**：`G1`：至少 `18` 名受试者具非退化 8 维投影与精确均匀 256 标签；`G2`：Walsh 与直接矩阵归一化失真最大绝对差 $\le 10^{-8}$ 且层次 A $\mathrm{TV} \le 10^{-8}$；`G3`：$\Delta_i^{\mathrm{phy}} - \frac{1}{50}$ 单侧精确符号检验 $p \le \frac{1}{60}$ 且中位优势 $\ge \frac{1}{50} = 0.02$；`G4`：分别击败原空间 16 中心 `k-means++`（`D3`）、同信道非均匀保护与软/OT 解码组（`D4..D7`），且显著优于七阶奇偶重编号负对照（`P3`）；`G5`：层次 B 冻结跨人部署仍保持正中位归一化失真优势，且分区 $\mathrm{TV}$ 中位数 $\le \frac{1}{200} = 0.005$。

---

## 五、`EXP-R12-03`（`E3`）零自由度技术规格

1. **离散协同收益、三种识别环境与完整策略集 `S0..S12`**：
   - 保守动作收益 $U_0 = \frac{7}{10} = 0.7$，协同动作收益 $U_1 = 2 F_{t+1} R_1 R_2$（分歧区间 $\tau_H = \frac{35}{76} \approx 0.460526,\ \tau_L = \frac{35}{64} = 0.546875$），伴随连续二次损失与 `{0, 1/3, 2/3, 1}` 四级离散动作负对照（核验动态相关性价值解析上界 $\frac{3}{40}(\frac{2}{\sqrt{3}}-1)^2 \approx 0.001795 \ll 0.015$）。
   - 同时评估 **环境 A**（固定边缘 $q = \frac{4}{5},\ \rho_L = 0,\ \rho_H = \frac{3}{4}$，隐藏测试驻留长度 $T \in \{2,4,8,16,21,32,64,128\}$ 的 16 状态均匀先验混合因果滤波）、**环境 B**（Mercator 真实 IEEE 802.15.4 逐包对齐 100 包多接收广播回放，采用初始伪计数 $16 \hat p_{\mathrm{fit}}$、付费回执遗忘因子 $\frac{15}{16}$ 的无模型联合频率估计器）与 **环境 C**（每串内部第二链路循环错位 `37` 槽的空间去相关反事实负对照）。
   - 分列 **表 A（严格单槽，$\lambda_{\mathrm{resource}} \in \{0, \frac{146}{625}\}$）** 与 **表 B（双槽可替代预算，每 100 包串构造 `50` 个双槽任务，额外预算 $B_{\mathrm{extra}} = 2 = \frac{32}{16}$，低价回执 $c_L = \frac{1}{16}$、高价回执 $c_H = \frac{1}{4}$，零反馈重传基线 `S10` 由 `fit` 经验增益分布精确执行有限期限动态规划，所有未购买回执或未使用重传槽对策略严格不可见）**。
2. **主终点、校准安全半径与五重硬门禁（`G1..G5`）**：
   - 在 `cal` 上冻结最优可行自适应策略 $\gamma^\star$ 与最强非相关性对照 $\gamma_0^\star$，在环境 B 表 B 低价回执下评估 $\Delta_{\mathrm{net}} = \mathbb{E}[U(\gamma^\star) - U(\gamma_0^\star)]$（$\mathrm{SESOI}_{E3} = \frac{3}{200} = 0.015$），以完整测试日聚合执行连续 `7` 日移动块自助法（`10,000` 次，`PCG64` 种子 `0`，报告 $\frac{1}{60}$ 单侧分位数下置信限），并审计 10 等宽校准箱与逐任务分歧校准误差 $E_{\mathrm{dis}}, E_{\mathrm{signed}}$ 及安全半径 $\delta_{\mathrm{safe}}$。
   - `G1`：逐包对齐、`fit` 期边缘资格 $\ge 10$ 个有效三元组且无线与任务测试均满足 `>= 28` 独立自然日；`G2`：严格因果执行且逐串预算违规数 `== 0`；`G3`：真实双槽回放低价回执净收益 $\frac{1}{60}$ 单侧移动块下置信限 $> \frac{3}{200} = 0.015$；`G4`：相对 `S2`、`S3`、`S10` 均有正收益且 `37` 槽空间错位（环境 C）至少削减原优势的 $\frac{1}{2}$；`G5`：$\delta_{\mathrm{safe}} \ge \frac{1}{100} = 0.01$、前后两半评估区间收益均为正且高价回执 $c_H = \frac{1}{4}$ 下净收益 $\ge 0$。

---

## 六、协议有理数常数与可执行代码双向核验机读块（闭环 `R11-F01`）

<!-- R12_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R12_01": {
    "fact_weight_lambda": "6/5",
    "logistic_l2_reg": "1/200",
    "near_optimal_rel_tol": "1/100",
    "sesoi_delta_J": "1/10",
    "worst_near_opt_min_median_drop": "1/20",
    "min_median_J2_gate": "1/4",
    "min_pos_retention_drop_gate": "1/20",
    "min_nested_distortion_cost_gate": "1/20",
    "alpha_bonferroni_one_sided": "1/60",
    "vq_num_restarts": 32,
    "vq_max_iter": 300,
    "min_qualifying_subjects_g1": 18
  },
  "EXP_R12_02": {
    "m_channel_uses": 8,
    "k_digital_bits": 4,
    "K_digital_levels": 16,
    "num_phy_cells": 256,
    "bsc_capacity_half_bit": "1/2",
    "sesoi_delta_phy": "1/50",
    "partition_tv_tol_level_b": "1/200",
    "walsh_matrix_max_tol_g2": "1e-8",
    "alpha_bonferroni_one_sided": "1/60",
    "vq_num_restarts": 32,
    "vq_max_iter": 300,
    "min_qualifying_subjects_g1": 18
  },
  "EXP_R12_03": {
    "q_marginal_env_a": "4/5",
    "rho_L_env_a": "0/1",
    "rho_H_env_a": "3/4",
    "qual_q_min": "3/4",
    "qual_q_max": "17/20",
    "qual_abs_dq_max": "1/20",
    "logistic_l2_reg": "1/200",
    "U0_conservative": "7/10",
    "tau_H_threshold": "35/76",
    "tau_L_threshold": "35/64",
    "lambda_resource_table_a": "146/625",
    "B_extra_bcast_units": 2,
    "c_L_ack_cost": "1/16",
    "c_H_ack_cost": "1/4",
    "ewma_forget_factor": "15/16",
    "ewma_prior_pseudocount": 16,
    "voi_lookahead_horizon": 8,
    "spatial_shift_slots_env_c": 37,
    "sesoi_delta_net": "3/200",
    "min_delta_safe_gate": "1/100",
    "alpha_bonferroni_one_sided": "1/60",
    "moving_block_len_days": 7,
    "moving_block_boot_iters": 10000,
    "min_qualifying_triples_g1": 10
  }
}
```
<!-- R12_EXECUTABLE_CONSTANTS_JSON_END -->
