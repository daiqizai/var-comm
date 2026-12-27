# R005 第四阶段实验预注册方案（PREREGISTRATION_zh.md）

- **轮次与定位**：`R005`（第二组四轮探索循环首轮——脱离静态单标签微载荷玩具场景，主攻**不完整程序/地形结构的零错误认证推断［第一层］**与**等平均擦除率下突发长度/子信道相关性驱动的因果决策反转［第二层］**）
- **预注册锁定时间**：`2026-12-28 04:05 (UTC+8)`（在任何 `R005` 实验代码运行与留出集切分评估之前锁定）
- **盲审与文献核查溯源**：
  - 阶段 1：`R005-A..D` 四路洁净室独立盲态生成 `12` 项提案（运行日志核验 `exec_command = 0`）；
  - 阶段 2：与 `R001–R004` 全部历史台账查重后入围 `Item-1..7`，并下载核对 8 篇 2024–2026 arXiv HTML 全文（遵守 https://info.arxiv.org/help/api/index.html ）：
    1. Eisenberg, Lindenbaum & Goldberger (2026-12), *Conformal Prediction Sets for Permutations as Bipartite Matching Graphs* (https://arxiv.org/abs/2612.34712v1 ，**预印本 HTML 全文已核对**);
    2. Fu, Xiao & Skoglund (2026-05), *SkillCom: Decomposing LLM-based Semantic Communication into Task and Channel Aware Skills* (https://arxiv.org/abs/2605.02333v1 ，**预印本 HTML 全文已核对**);
    3. Baazizi et al. (2026-08), *JSON Schema Inclusion through Refutational Normalization* (https://arxiv.org/abs/2603.25306v4 ，**预印本 HTML 全文已核对**);
    4. Onderka & Ratschan (2025-11), *Input-based Three-Valued Abstraction Refinement* (https://arxiv.org/abs/2408.12668v5 ，**预印本 HTML 全文已核对**);
    5. Willoughby & Voiculescu (2026-10), *FPG-Seg: Annotation-free Retinal Vessel Topology Segmentation* (https://arxiv.org/abs/2610.22259v1 ，**预印本 HTML 全文已核对**);
    6. Park et al. (2026-09), *Stabilizing Autoregressive PDE Foundation Model Rollouts with Event-Triggered Context Healing* (https://arxiv.org/abs/2609.32321v1 ，**预印本 HTML 全文已核对**);
    7. *SEER: State-Estimated Event-Triggered Replanning for Frozen Robot Foundation Models* (2026-12, https://arxiv.org/abs/2612.09158v1 ，**预印本 HTML 全文已核对**);
    8. Du et al. (2026-10), *RoSC: Robust Semantic Communication for Cross-Modal Retrieval* (https://arxiv.org/abs/2612.22995v1 ，**预印本 HTML 全文已核对**)。
  - 阶段 3：独立盲态反方审查官（`exec_command = 0`）**当场解析击杀 3 项（`Item-1`、`Item-2`、`Item-4`）**，批准 **4 项纯多核 CPU 真实外部数据实验（`0.00 GPUh`，零抢占共享节点同组在跑 GPU）**。

---

## 一、阶段 3 盲审解析击杀备案（3 项零算力淘汰）

1. **`Item-1`（双人视网膜血管亚像素窄缝方向似然标度律与三值弃权）——解析直接淘汰**：
   - **缺乏生成先验专属性**：临界间隙宽度对有效观测长度的 $-1/2$ 幂律 $\frac{\partial \log w_{\mathrm{crit}}}{\partial \log N_{\mathrm{eff}}} = -\frac{1}{2}$ 直接由经典高斯线性匹配滤波信噪比 $d'^2 = (\mu_1-\mu_0)^\top \Sigma^{-1}(\mu_1-\mu_0) \propto N_{\mathrm{eff}}(\Delta I\, w / \sigma s)^2$ 导出，无需扩散模型参与；
   - **双标注者潜在解剖真值不可识别性**：未知真实连接先验（1 参数）与两名标注者各自灵敏度/特异度（4 参数）共 **5 个未知自由度**，大于二元联合分布 $P(A_1, A_2)$ 的 **3 个自由度**（$5 > 3$），无法从双人二维投影标注唯一识别真实解剖窄缝断开。
2. **`Item-2`（多行商业单据二分图偶环分解与世界列表译码）——解析直接淘汰**：
   - 互不相交简单偶环完美匹配计数 $M = 2^c$ 与列表覆盖率 $P_{\mathrm{cover}}(K) = \min(1, K/2^c)$ 在实验前即可闭式算清，且已被 `arXiv:2612.34712v1` 覆盖；
   - **阶乘数制字节击杀**：对 $n \le 8$ 行单据，当商品与金额均已恢复时，发送端以 Lehmer 阶乘数制编码完整排列序号仅需 $\lceil \log_2(8!) \rceil = 16\text{ bits} = \mathbf{2\text{ Bytes}}$（$n=4$ 仅需 `5 bits = 1 B`），彻底消灭人工位擦除构造。
3. **`Item-4`（多轮检索代理在及时反馈率 $r$ 下的继续/切换内部临界点）——贝叶斯信息价值线性定理击杀**：
   - 设无反馈最优价值为 $V_0 = \max\{pv + (1-p)u,\, w\}$，完美及时反馈价值为 $V_1 = p\max(v,w) + (1-p)\max(u,w)$。当反馈及时到达与首包成败独立且无反馈可退回原动作时，期望效用严格关于 $r$ 线性：
     $$V(r) = V_0 + r(V_1 - V_0),\qquad V_1 \ge V_0.$$
   - 故要么 $V_1 = V_0$（如 `SkillCom` `arXiv:2605.02333v1` 所示 `HotpotQA` 短答案+证据索引可塞入次包 `64 B` 使 $u \ge w$，反馈价值恒为零），要么对任意 $r > 0$ 恒有正收益，**原提案声称的无固定反馈付费下的内部反转阈值 $0 < r^\star < 1$ 在数学上不存在**。

---

## 二、第四阶段四项获批实验统一纪律

1. **严格线字节守恒**：所有方案与刺客基线统一按完整序列化线字节计费：
   $$B_{\mathrm{wire}} = B_{\mathrm{payload}} + B_{\mathrm{header}} + B_{\mathrm{index}} + B_{\mathrm{manifest}} + B_{\mathrm{FEC}} + B_{\mathrm{feedback}} + B_{\mathrm{padding}}.$$
   任何依赖当次测试实例的控制头、模式位、变更位图清单、块序号、坐标、CRC、`GF(256)` 校验与反馈请求均逐字节计入，严禁免费侧信道。
2. **家族多重检验控制与停止规则**：4 项实验各设唯一确认性主终点，采用单侧 **Bonferroni 家族显著性校正（单检验置信水平 `98.75%`，对应 $\alpha_{\mathrm{FWER}} = 0.05$）**，按物理独立统计单位做 `10,000` 次聚类配对 Bootstrap；成功必须满足 **`98.75%` 单侧置信下界（LCB98.75）严格超过预注册最小有意义工程改善幅度**。
3. **先做低成本容量/微载荷解析上界筛查**：每项实验先运行开发集压缩长度与完整恢复上界普查；若传统完整恢复基线已使预注册最小工程改善在数学上不可达（如 $1 - P_{\mathrm{full}} < 5\text{ pp}$），如实报告上界击杀结果，不篡改门槛、不开启留出集。

---

## 三、四项获批实验预注册规格

### `R005-EXP1`（源自 `Item-6`，第一层）：不完整 JSON Schema 无线更新下的零错误部分求值 vs `VCDIFF/JSON-Patch + Zstd + RS`
- **数据源与物理独立隔离**：官方 `SchemaStore` 真实 Git 版本演化历史（https://github.com/SchemaStore/schemastore ，Apache-2.0）+ 官方 `JSON-Schema-Test-Suite`（https://github.com/json-schema-org/JSON-Schema-Test-Suite ，MIT，用于三值/区间求值器零错误语义校验）。**严格按上游 Schema 家族（文件根名/工具项目）物理隔离开发集与封存留出集（跨集家族交集 = `0`）**；同时报告（a）全部真实行为变化相邻提交总体队列与（b）跨预注册字节门槛（`D > 540 B`）的真实版本演进队列（严禁人工塞入假字段造大补丁）。
- **协议、信道与可见性**：主预算 `16 × 64 B = 1,024 B`（每包 `4 B` 头/CRC，`60 B` 净载荷；另测 `8 × 64 B = 512 B` 敏感性），信道为 `20%` 独立擦除与等均值 `GE(L=4)` 突发擦除。发送端仅见 $(S_0, S_1)$ 与信道参数；接收端仅见 $S_0$ 与存活线包；**待验证配置查询 $x$ 在传输截止后才揭晓**。
- **单变量机制干预与 9 组强制刺客基线**：
  - 单变量干预：**逐字节完全相同的已接收 AST 补丁 + 已恢复计费变更清单**下，对比 `Kleene 三值短路求值 (0∧⊥=0, 1∨⊥=1)`、`经典单调区间布尔求值 ([⊥=0, ⊥=1])` 与 `父节点含未知子规则即弃权 (Conservative-Parent-Abstain)`；
  - 传统传输刺客：`Full-Snapshot + Zstd + RS`、`RFC 3284 VCDIFF /字节差分 + Zstd + RS`、`JSON-Patch (RFC 6902) + Zstd + RS`、`独立稳定子树分块 + 分层 UEP RS`（清单单独/联合 RS 保护开销全部计入 `1,024 B` 内，并为传统基线在开发集搜索最优 `RS(16, k)` 码率）。
- **确认性主指标与放弃条件**：
  - 硬安全约束：**已认证输出零错误率必须严格为 `0`**（任意一次 $\hat{Y} \ne \bot \land \hat{Y} \ne S_1(x)$ 直接判协议失败）；
  - 主指标：新旧版本行为真实变化查询集上的零错误认证覆盖率增益 $\Delta C_{\mathrm{changed}} = C_{\mathrm{partial}} - \max_{b \in \mathcal{B}_{\mathrm{trad}}} C_b$；
  - **晋级门槛**：`LCB98.75(\Delta C_{\mathrm{changed}}) > +5.0\text{ pp}` 且同字节 AST 开关增益显著为正；否则判定被完整差分恢复或清单保护税击穿归档。

### `R005-EXP2`（源自 `Item-7`，第一层）：真实地形高程场（`USGS 3DEP DEM`）的平面图对偶极小连通/阻断见证 vs `Min-Max Mipmap Quadtree`
- **数据源与物理独立隔离**：美国地质调查局 `USGS 3DEP 1/3 arc-second DEM` 公共领域真实裸地高程 GeoTIFF（https://data.usgs.gov/datacatalog/data/USGS%3A3a81321b-c153-416f-98b7-cc8e5f0e17c3 ），抽取互不相邻、带空间缓冲隔离的独立地理测绘区块（`128×128` 主瓦片，物理独立统计单位为**独立地理测绘区/流域瓦片族**，开发集与留出集空间零重叠，严禁含 `NoData` 伪通行）。
- **协议、信道与未知查询**：主预算 `32 × 64 B = 2,048 B`（另测 `1,024 B`），`20%` 独立擦除与等均值 `GE(L=4)` 突发擦除。发送端仅知高程场 $z_v$ 与查询尺度先验；**查询矩形窗口 $Q$（边长 $\in \{16, 32, 64, 96\}$ 及不同长宽比）与高程阈值 $h$ 在传输结束后揭晓**（协议 A：单已知阈值高压筛查；**协议 B［确认性主协议］**：多候选物理高程阈值传输后揭晓其一，若依赖瓦片极值/分位数须在线计费传输标定参数）。
- **单变量干预与最强刺客**：所有区间输出方法统一接入**信息完备瓶颈高程区间解码器** $\lambda_L(Q) \le \lambda(Q) \le \lambda_U(Q)$；同场对决 `0-1 BFS 对偶路径/阻断链码见证 + 粗区间场` vs **`Min-Max Mipmap Quadtree + Zstd + RS`**、`查询先验感知四叉树细化`、`渐进位平面区间编码 + RS`、`预测残差 + 严格量化误差界 + RS`、`二值 PNG/四叉树掩膜 + RS` 及 `局部不确定性匹配散点补传`。
- **确认性主指标与放弃条件**：
  - 硬安全约束：**零错误认证**（任意一次 $\hat{Y}(Q,h) \ne \bot \land \hat{Y}(Q,h) \ne Y_{\mathrm{true}}(Q,h)$ 直接判负）；
  - 主指标：协议 B、`2,048 B` 预算下零错误认证查询覆盖率增益 $G_2 = C_{\mathrm{witness+field}} - \max_{b \in \mathcal{B}_{\mathrm{trad}}} C_b$；
  - **晋级门槛**：`LCB98.75(G_2) > +5.0\text{ pp}` 且在未参与见证挑选的测试窗口上存在正跨查询复用；若 `Min-Max 四叉树` 或渐进位平面将优势压至 `<= +5.0 pp`，判二维区间证明结构胜出并归档。

### `R005-EXP3`（源自 `Item-3`，第二层）：连续三维/二维真实运动轨迹突发擦除下的因果刷新优先级反转 vs 速度伴随包与卡尔曼调度器
- **数据源与物理独立隔离**：
  1. `PhysioNet Complex Upper-Limb Movements (CULM 1.0.0)` VICON 三维连续动捕（https://physionet.org/content/culm/1.0.0/ ，`10` 名受试者：严格按**受试者 ID** 划分 `6` 人开发 / `4` 人封存留出）；
  2. `UCI UJI Pen Characters Version 2` 连续二维书写轨迹（https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2 ，`60` 名书写者：严格按**书写者 ID** 划分 `30` 人开发 / `30` 人封存留出，作为主统计功效队列）。
- **协议、信道与因果可见性**：正向帧严格固定为 **`12 B`**（`4 B` 序号/模式/CRC 控制头 + `8 B` 高精度位置，或 `7 B 位置 + 1 B 粗量化速度`，或 `6 B 位置 + 2 B 量化速度`）；固定长期平均擦除率 $\bar{\epsilon} = 0.20$，扫描纯擦除 Gilbert-Elliott 平均突发长度 $L \in \{1.25\text{ (IID)}, 2, 4, 8, 16\}$。每次刷新机会在同受试者配对双轨迹（A：因果观测估计当前位置误差较大但近似匀速；B：当前位置误差较小但近期因果观测呈显著转向加速度；**严禁使用未来真实曲率筛选！**）间因果二选一。另设 `4 B 请求 + 12 B 回复 = 16 B` 突发恢复历史滞后 $s^\star$ 校准子实验（无反馈对照同等享有该 `12 B` 回复时隙发速度或滤波状态！）。
- **9 组强制刺客基线**：开发集最优固定刷新策略（不随 $L$ 切换）、`1 B` 与 `2 B` 量化速度伴随包、常速度/常加速度/IMM 卡尔曼滤波、无反馈状态重置、变步长两点差分、RTS 固定滞后平滑协方差迹选点、以及**获知相同 GE 转移参数 $(L, \bar\epsilon)$ 的经典有限时域卡尔曼协方差风险调度器**。
- **确认性主指标与放弃条件**：
  - 主指标：`L = 16` 突发擦除下相对最强固定刷新策略（允许挑最优位置/速度包格式）的累计预测位置均方误差相对降幅 $G_3 = 1 - R_{\mathrm{adaptive}} / R_{\mathrm{best\_fixed}}$；
  - **晋级门槛**：必须同时出现两端因果偏好方向反转（$\Delta(1.25) < 0$ 且 $\Delta(16) > 0$）且主队列 `LCB98.75(G_3) > +5.0%`；同时单独剥离报告相对“已知 GE 参数经典卡尔曼协方差调度器”的剩余增益（若剩余增益 `< 2%`，明确归功于经典随机控制状态调度而非神经先验）。

### `R005-EXP4`（源自 `Item-5`，第二层）：等边际丢包空间相关子信道下的多表关联记录未知查询传输反转
- **数据源与物理独立隔离**：官方公开多字段关联航空准点记录表（`US DOT BTS On-Time Flight Records` 公开基准集，具备真实飞机尾号 `tailnum`、航班号、起降机场、计划时刻与出发/到达延误分钟数，天然构成同尾号连续航段关联图；**严格按互不重叠的日历月份区块 × 零交集物理飞机尾号 `tailnum` 双重隔离开发集与留出集**）+ `CORD-v2` 真实多行商业单据（https://huggingface.co/datasets/naver-clova-ix/cord-v2 ，作为低熵压缩压力对照）。先核算查询答案向量条件碰撞熵下界 $H(F(D)\mid S)$。
- **协议、信道与精确四掩码期望**：双子信道预算 `2 × 64 B = 128 B`（自适应策略在线计费编码模式与校验头，净载荷 `<= 63 B/包`；固定策略享满 `64 B/包`）。子信道相关性状态 $Z \in \{+1, -1\}$ 等概率，$P_z(11)=P_z(00)=\frac{1+z\rho}{4},\ P_z(10)=P_z(01)=\frac{1-z\rho}{4}$——每条子信道边际送达率恒为 `0.5`，无条件联合掩码分布恒为 `(0.25, 0.25, 0.25, 0.25)`。查询（`50%` 单航段短事实、`50%` 同尾号下一航段及延误差跨记录查询）在**传输结束后揭晓**。全部效用通过 4 种掩码精确加权求和 $V_a(z,\rho) = c_a + z\rho d_a$ 计算（零信道采样方差），确认性主检验点固定为 $\rho = 0.8$。
- **8 组强制刺客基线**：双包重复短事实、双包独立互补事实、首包核心实体+次包桥接增量渐进编码、任意字节切分的 `(2,1)+(2,2)` 分层 UEP、共同字段字典/差分统一压缩、直接编码未来查询答案函数向量、有限候选动作库精确动态规划/穷举固定上包络 $\max_{a\in\mathcal{A}_{\mathrm{fixed}}}\mathbb{E}_Z[V_a]$、以及**同样观察 $Z$ 的传统状态感知两描述编码器**。
- **确认性主指标与放弃条件**：
  - 主指标：$\rho = 0.8$ 下扣减真实控制头后的未知查询加权精确答案率净增益 $G_4 = \mathbb{E}_Z[V_{\mathrm{aware}}(Z)] - \max_{a \in \mathcal{A}_{\mathrm{fixed}}} \mathbb{E}_Z[V_a]$；
  - **晋级门槛**：$\rho = 0$ 时扣头后无虚假正增益，$\rho = 0.8$ 时优选动作联合交互项 $d_a$ 正负显著分化且 `LCB98.75(G_4) > +3.0\text{ pp}`；若固定渐进/分层 UEP 或直接答案向量压缩将净增益压至 `<= +3.0 pp`，直接判负归档；若传统状态感知两描述编码完全复现收益，诚实归功于信道相关性交互信息论。
