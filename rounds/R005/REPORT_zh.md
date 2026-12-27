# R005 研究轮次报告：结构证明与因果信道四战——清单保护税、二维区间树支配、2 字节速度伴随包与查询答案向量天花板

- **轮次编号**：`R005`（第二组四轮探索循环首轮：脱离静态单标签微载荷玩具场景，全面检验不完整程序/地形结构的零错误认证推断与连续轨迹/多表关联记录的信道结构决策反转）
- **完成时间**：`2026-12-28 04:45 (UTC+8)`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`
- **算力消耗账单**：本轮全部四项阶段 4 真实数据实验与四路阶段 5 独立只读法医审计**全程运行于空闲多核 CPU，实耗 `0.000 GPUh`**（零抢占同组在跑 GPU 任务）；`6.0 GPUh` 滚动窗口五轮累计消耗仍保持 **`0.728 / 6.000 GPUh`（`12.13%`）**。
- **本轮最终裁决**：**`12` 项盲态提案 → 去重并完成 8 篇 2025–2026 arXiv 原文 HTML 全文核查入围 `7` 项 → 阶段 3 盲审凭精确数学定理当场解析斩落 `3` 项 → 阶段 4 四项全新外部公开数据纯 CPU 配对实验（超 `3,712 万` 次零错误认证评估 `0` 伪认证、超 `126 万` 个真实二进制线包校验）全部被预注册传统结构/控制刺客基线正面击败（`0 / 4` 解锁留出集，新建 `6` 套外部数据物理隔离留出集 100% 保持封存；严格按总指令“一轮无人晋级就切换任务、数据类型或研究假设，不降低标准”自动切换至 `R006` 高熵感知/多模态跨界机制专场）**。
- **关联公开产物**：
  - 预注册方案：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md)
  - 脱敏数据与物理分组零交集说明：[DATA_SPLITS_zh.md](DATA_SPLITS_zh.md)（证书：[splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp2_cert.json](splits_exp2_cert.json) · [splits_exp3_cert.json](splits_exp3_cert.json) · [splits_exp4_cert.json](splits_exp4_cert.json)；切分脚本：[prepare_r005_splits.py](scripts/prepare_r005_splits.py)）
  - 四联出版级诊断总图：[fig_r005_diagnostic.png](figures/fig_r005_diagnostic.png) / [fig_r005_diagnostic.pdf](figures/fig_r005_diagnostic.pdf)（生成脚本：[plot_r005_summary.py](scripts/plot_r005_summary.py)）
  - 四个实验目录与机器可读摘要：
    1. [exp1_schema_kleene_partial_eval/](exp1_schema_kleene_partial_eval/)（[dev_summary.json](exp1_schema_kleene_partial_eval/dev_summary.json) · [README.md](exp1_schema_kleene_partial_eval/README.md)）
    2. [exp2_usgs_primal_dual_witness/](exp2_usgs_primal_dual_witness/)（[dev_summary.json](exp2_usgs_primal_dual_witness/dev_summary.json) · [dev_verification.json](exp2_usgs_primal_dual_witness/dev_verification.json) · [README.md](exp2_usgs_primal_dual_witness/README.md)）
    3. [exp3_motion_burst_causal_refresh/](exp3_motion_burst_causal_refresh/)（[dev_summary.json](exp3_motion_burst_causal_refresh/dev_summary.json) · [verification.json](exp3_motion_burst_causal_refresh/verification.json) · [README_zh.md](exp3_motion_burst_causal_refresh/README_zh.md)）
    4. [exp4_correlated_subchannel_table_queries/](exp4_correlated_subchannel_table_queries/)（[dev_summary.json](exp4_correlated_subchannel_table_queries/dev_summary.json) · [verification.json](exp4_correlated_subchannel_table_queries/verification.json) · [tests.json](exp4_correlated_subchannel_table_queries/tests.json) · [README_zh.md](exp4_correlated_subchannel_table_queries/README_zh.md)）

![R005 四项结构证明与因果信道实验诊断总图](figures/fig_r005_diagnostic.png)

---

## 一、中文组会核心摘要（原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界）

1. **原有判断**：
   - 在 `R004` 确立单数字稀疏载荷可被数字旁路救回、稠密文档微预算 UEP 撞上容量墙、静态单帧自适应屡败于固定分层 UEP 后，我们进入第二组循环首轮 `R005`，试图在四个更贴近复杂系统的新研究对象上突围：（a）不完整 JSON Schema 补丁擦除下的 Kleene 三值逻辑短路求值；（b）二维真实地形高程场未知窗口连通查询的平面图对偶 `0-1 BFS` 极小路径/阻断链见证；（c）三维/二维连续物理轨迹在等平均擦除率（`20%`）、不同突发长度（$L=1.25 \to 16$）下的因果刷新优先级反转与历史滞后重传；（d）空间相关子信道下多飞机航段关联表在未知查询下的短事实 vs 跨记录提取反转。
2. **意外现象**：
   - **现象 A（同字节 AST 短路确有 `+1.66 pp` 零错误增益，但被经典区间布尔 100% 复现，且端到端惨败给“变更清单保护税” `-19.82 pp`）**：在 `SchemaStore` 真实历史演化对（`64` 对行为变化更新、`31` 个上游家族、`5,790,196` 次已认证输出 **`0` 伪认证**）中，固定**逐字节相同的接收 AST** 时，Kleene 三值短路（`21.94%`）确实显著优于父节点含未知即弃权（`20.28%`，增益 `+1.66 pp`，95% CI `[+0.22, +4.29]`）；但第一，经典 `[⊥=0, ⊥=1]` 区间布尔求值与精确枚举在全部 `32,928` 条变化查询轨迹上给出了**逐条 100% 完全相同（`21.9418%`）**的认证集合；第二，为了在开放修改下保证零错误而不把已删改规则误当旧规则，AST 方法平均每对需付出 **`218.98 B` 变更清单 + `151.88~289.69 B` 清单专属 RS 冗余**（清单中位数 `188.5 B`），而整份压缩二进制字节差分 `ByteDiff + Zstd` 中位数总共才 `461.0 B`，导致 `ByteDiff + Zstd + RS` 以 **`41.76%` vs `21.94%`（主效应 `-19.82 pp`，`LCB98.75 = -38.27 pp`；`D > 540 B` 大更新子集仍输 `-2.07 pp`）** 正面获胜！
   - **现象 B（1D 对偶渗流见证链确有 `28.75%` 跨未见窗口复用并击败匹配散点 `+1.86 pp`，却在 `12/12` 测绘区全败于二维 `Min-Max Mipmap 四叉树` `-4.49 pp`）**：在跨美 12 个空间隔离 `USGS 3DEP` 10 米原生高程测绘区（`31,334,400` 次渗流评估、**`0` 伪认证**）中，`0-1 BFS` 低地四邻接贯通链与高地八邻接阻断链平均仅占 `8.09 B/条`，在未参与挑选的未知窗口上实现 `28.75%` 正复用，将协议 B（未知多阈值+未知窗口、`2,048 B`、`20%` IID 擦除）零错误覆盖率从局部不确定性匹配散点的 `92.42%` 提升到 `94.27%`；然而**二维 `Min-Max Mipmap Quadtree + Zstd + RS` 高达 `98.76%`（$G_2 = -4.49\text{ pp}$，`LCB98.75 = -5.97 pp`，突发 `GE4` 更拉大到 `-10.68 pp`）**，在 `12/12` 个测绘区全胜。
   - **现象 C（`12 B` 帧内腾出 `2 B` 传量化因果速度 + 无反馈同槽状态重置，彻底消灭突发擦除刷新反转与历史滞后重传价值）**：在 `UJI Pen v2`（`30` 名书写者，`1,440` 个严格因果竞争决策点）与 `PhysioNet CULM`（`6` 名受试者 `120 Hz` 三维动捕，`73` 个因果决策点）上，一旦允许固定策略在 `12 B` 正向帧内采用 `6 B 位置 + 2 B 量化因果速度`（`Fmt_Pos6B_Vel2B`）或 `IMM-KF` 多模型滤波，随突发长度 $L: 1.25 \to 16$ 的自适应累计 MSE 改善坍缩至 **`+0.0030%`（`UJI`，`LCB98.75 = -0.0322%`）与 `+0.2823%`（`CULM`，`LCB98.75 = -0.1419%`）**；且在 `16 B` 突发恢复子实验中，省下 `4 B` 反向请求、在同等 `12 B` 回复时隙做**无反馈状态重置**在双队列上一致击败变滞后两点历史重传。
   - **现象 D（源表虽超千字节，但未来查询答案函数向量仅 `24–51 B <= 64 B`，单包答案向量重复直达 `75.95%` 理论上界击穿子信道相关反转）**：在 `US DOT BTS` 同日多飞机多航段表（`K=4` / `K=8`）与 `CORD-v2` 多行商业单据上，受限语义提取动作库在 $\rho \ge 0.30$ 时确实发生了漂亮的正负交互项反转（$d_+ = +0.2405$ vs $d_- = -0.1156$，准确率从 `38.50%` 爬升至 `47.42%`）；但把整个未来查询集合（含全部单航段延误、目的机场与跨航段延误差）的**答案函数向量 $F(D)$** 直接紧凑位打包后，最大长度仅为 **`24 B`（`BTS K=4`）、`46 B`（`BTS K=8`）与 `51 B`（`CORD-v2`）——全部装进单个 `64 B` 包内**，双包重复即达理论最高效用 `75.950%`（$G_4 = -28.53\text{ pp}$，`LCB98.75 = -28.56 pp`）！
3. **竞争解释**：
   - 四项实验揭示了超越前四轮的更深一层信息论边界：**决定通信结构设计能否胜出的不是“原始信源文件的字节大小（JSON Schema 数千字节、多表航班记录上千字节、高程场 `65 KB`）”，而是“接收端零错误认证所需的元数据结构税（Manifest Tax）与目标查询族答案向量的泛函压缩熵 $H(F(D)\mid S)$”**：
     - 当接收端已有旧版本 $S_0$ 时，全局二进制差分消除的是整棵语法树的冗余，而局部 AST 部分求值必须先花数百字节可靠传输“哪些节点没变”的元清单；
     - 当未知空间查询跨越二维多尺度窗口与多阈值时，二维层次区间树（`Min-Max Quadtree`）天然同时蕴含无限条一维贯通路径与阻断割；
     - 当动态系统的隐藏阶数仅为一阶速度/二阶加速度时，每帧 `2 Bytes` 伴随状态比事后花反馈字节求历史位置或切换刷新对象高效一个数量级；
     - 当未知查询集基数有限（数十个结构化问答槽位）时，直接传输查询答案函数向量彻底绕开了源表文本冗余。
4. **判别证据**：
   - 阶段 3 盲审导出 **贝叶斯信息价值关于及时反馈率 $r$ 的线性定理**（斩 `Item-4`）、**双标注潜在解剖真值 $5>3$ 自由度不可识别证明**（斩 `Item-1`）与 **Lehmer 阶乘数制 `2 B` 排列编码界**（斩 `Item-2`）。
   - 阶段 5 四路独立只读法医审计在不调用任何作者汇总代码的前提下，逐字节重编码/重放核验了 `EXP1` `42,240` 包（点估计与 Bootstrap 区间 $E_{\max}=0$）、`EXP2` `228,480` 包与 `3,360` 万渗流对偶检验（$E_{\max}=2.66\times 10^{-15}$）、`EXP3` `514,164` 帧与 `147,456` 因果候选窗（$E_{\max}=5.42\times 10^{-13}$）、`EXP4` `476,928` 包与 `953,856` 次掩码回放及 $6^6=46,656$ 穷举重采样（$E_{\max}=1.09\times 10^{-14}$）。
5. **适用边界与审计透明披露**：
   - `EXP1` 的零错误保证严格限定于已声明的静态本地非循环 Draft-07 核心子集；因下载的新版 `JSON-Schema-Test-Suite` 目录结构变更为 `validation/tests/` 且包含跨版本 `compatibility` 字段，开发脚本未自动挂载该目录（已在审计报告列为验证缺口，且公开 `README.md` 存在 3 处 `0.01%` 末位打印舍入差异，均以 `dev_summary.json` 精确双精度值为准）。
   - `EXP2` 跨集最小距离 `582.17 km` 为 1°×1° 测绘区中心大圆距离（按区块最近边界计为 `453.09 km`）；地形渗流仅代表离散高程数学连通性。
   - `EXP3` 成立于 12 帧可靠同步初始化与离线完整评估窗口条件下；在此初始化下经典 CA 协方差调度器与 `Fixed_MaxAoI` 选择重合。
   - `EXP4` 中 `BTS` 公开表同尾号同日记录为下一条可观测记录（非首尾机场物理紧邻航段），且预置尾号词表仅在开发集封闭定义。全部四项均严禁外推、严禁开启留出集。

---

## 二、基于证据边界的科学故事梳理（应用 `good-story` 校准）

### 最强故事
当语义通信试图跳出静态单标签玩具问题、走向程序配置同步、连续地形空间查询、动态轨迹跟踪与多表关联问答时，最容易高估“面向任务局部结构的精巧传输”，而低估**传统信息完备结构表示的泛函覆盖力**：在四项累计超过 `3,700 万` 次零错误/因果评估的真实外部数据配对实验中，尽管同字节 AST 短路求值（`+1.66 pp`）、一维对偶渗流见证复用（`+1.86 pp`）与相关子信道语义提取切换（`+8.92 pp`）在受限局部对照下全部真实存在，但一旦计入开放修改的**变更清单保护税（中位数 `188.5 B`）**，并放开**二进制全局差分（`+19.82 pp` 反超）、二维 `Min-Max` 层次区间树（`98.76%` vs `94.27%`）、帧内 `2 B` 量化速度伴随字段（残余增益 `< 0.3%`）以及单包紧凑查询答案函数向量（`24–51 B`，`+28.53 pp` 反超）**同场对决，四项新机制的净工程优势便全线告负——用最硬的定量证据证明：**真正需要生成式与学习型语义通信出场的必要条件，是接收端既无共享旧底本 $S_0$、目标查询泛函熵又远超单包容量（$\gg 1\text{ KB}$）且输出空间不具备二维单调区间可分解性的高熵原始感知/多模态流**。

### 这个故事为什么成立
- **关键矛盾**：许多任务型通信设计只证明“我的结构化机制优于朴素局部基线（如父节点弃权、随机散点、仅传位置、只传原始文本片段）”，却回避了同问题空间里信息论上更完备的经典结构编码。
- **改变判断的证据**：`R005` 没有停留在口头质疑，而是把单变量局部正效应（`+1.66 pp`、`+1.86 pp`、$\rho_*=0.30$ 翻转）和全局传统结构刺客的碾压（`-19.82 pp`、`-4.49 pp`、`-0.03%`、`-28.53 pp`）同屏呈现在四联诊断图上，并保住了全部 6 套新建外部留出集零污染。
- **对领域的实质贡献**：将前四轮的“三条刺客铁律”升级为完整的**任务泛函熵与元数据税判据**，为第六轮（`R006`）彻底转向高查询熵开放词汇视觉文本、跨模态一致性弃权与无低维状态摘要的感知流扫清了最后一片伪结构化雷区。

### 故事主线
1. **第二循环开局发散**：四路空白沙盒针对高密度结构与因果流提出 12 项新候选，全文核查 8 篇 2025–2026 预印本后锁定 7 项匿名方案。
2. **定理先斩三项**：盲审导出信息价值关于反馈及时率 $r$ 的严格线性性（斩多跳检索反转）、双标注 $5>3$ 自由度不可识别性（斩血管标度律）与 `2 B` 阶乘数制排列编码（斩单据绑定列表）。
3. **四场硬仗同测局部机制与全局刺客**：零 GPU 消耗下建成 6 个全新官方外部数据源物理隔离划分，证实局部机制有效但全部被更完备的传统结构表示吸收。
4. **零留出消耗换挡 `R006`**：按预注册纪律 `0/4` 解锁留出集，主动切换研究对象至高泛函熵感知与跨模态流。

### 证据地图

| 核心主张 | 支撑原始证据位置 | 独立核验与限制（证据边界） |
| :--- | :--- | :--- |
| 无预付固定反馈成本且及时率 $r$ 独立于首包成败时，双时隙工具切换期望价值 $V(r)=V_0+r(V_1-V_0)$ 关于 $r$ 严格线性，不存在内部反转点 $0<r^\star<1$ | [PREREGISTRATION_zh.md](PREREGISTRATION_zh.md) 第一节第 3 条解析证明 | **精确决策论定理**；若引入预付固定反馈开销 $c>0$ 或有偏缺失反馈，则转化为常规信息购买阈值 $r^\star=c/(V_1-V_0)$。 |
| `SchemaStore` 真实演化对上，同字节 AST 三值短路较父节点弃权提升 `+1.66 pp`（被经典区间布尔 100% 复现），但计入清单保护税后输给 `ByteDiff+Zstd+RS` `-19.82 pp`（`0 / 5,790,196` 伪认证） | [exp1/dev_summary.json](exp1_schema_kleene_partial_eval/dev_summary.json)（`ByteDiff` `41.76%` vs `Kleene` `21.94%`，`LCB98.75 = -38.27 pp`；审计复算 $E_{\max}=0$） | **开发集证伪归档**（`50` 个留出家族未触碰）；限定于静态非循环核心子集，官方 Draft-07 外部目录因新版结构差异未自动挂载。 |
| `USGS 3DEP` 10 米地形场上，1D 对偶渗流见证胜匹配散点 `+1.86 pp`（`28.75%` 未见窗口复用，`0 / 25,529,730` 伪认证），但在 `12/12` 测绘区全败于二维 `Min-Max 四叉树`（`98.76%` vs `94.27%`, `-4.49 pp`） | [exp2/dev_summary.json](exp2_usgs_primal_dual_witness/dev_summary.json) · [exp2/dev_verification.json](exp2_usgs_primal_dual_witness/dev_verification.json)（`6,648` 项复算 $E_{\max}=2.66\times 10^{-15}$） | **开发集证伪归档**（`12` 个留出测绘区封存）；`582.17 km` 为区块中心间距（边界最小间距 `453.09 km`）。 |
| `UJI Pen v2` 与 `PhysioNet CULM` 连续运动轨迹上，`12 B` 帧内含 `2 B` 量化速度与 `IMM-KF` 后，$L=16$ 自适应刷新增益 `< +0.30%`（`LCB98.75 < 0`），且 `16 B` 恢复槽内无反馈重置胜变滞后历史重传 | [exp3/dev_summary.json](exp3_motion_burst_causal_refresh/dev_summary.json) · [exp3/verification.json](exp3_motion_burst_causal_refresh/verification.json)（审计重放 `147,456` 窗 $E_{\max}=5.42\times 10^{-13}$） | **开发集证伪归档**（`30` 名留出书写者与 `4` 名留出受试者封存）；基于 12 帧可靠同步预热与离线完整评估窗口。 |
| `BTS` 多航段表与 `CORD-v2` 单据在空间相关子信道下，完整未来查询答案函数向量仅需 `24–51 B <= 64 B`，双包重复直达 `75.95%` 理论上界，击败状态感知语义提取（`47.42%`, `-28.53 pp`） | [exp4/dev_summary.json](exp4_correlated_subchannel_table_queries/dev_summary.json) · [exp4/verification.json](exp4_correlated_subchannel_table_queries/verification.json)（`476,928` 包逐字节一致，$E_{\max}=1.09\times 10^{-14}$） | **开发集证伪归档**（`480` 份留出文档/`717` 架飞机与 `100` 张单据封存）；`BTS` 跨记录查询对应同尾号下一可观测记录而非物理紧邻接续航段。 |

### 薄弱点（本轮审计主动暴露并记入交接的局限）
1. `EXP1` 开发代码按旧版路径约定寻找 `tests/draft7/`，遇到新版 `JSON-Schema-Test-Suite` 仓库顶层 `validation/tests/` 字典包装结构后保守停跑外部套件（仅运行了内置 `6,000` 次随机擦除零错误自检与 `579 万` 次真实 Schema 轨迹零伪认证校验）；同时 `EXP1` 家族前缀规则将 `sil-kit-*` 拆成了两个开发集子键（审计合并重算 `LCB98.75 = -37.79 pp`，不影响结论）。
2. `EXP4` 的尾号词表基于开发集构建，若晋级留出集需回退原始 ASCII 尾号编码；因开发集已被 `24 B` 无尾号依赖的直接答案向量刺客彻底击穿，未开启留出集。

---

## 三、阶段 4–5 四项实验 Bonferroni 家族多重校正与法医审计总表（单侧置信水平 `98.75%`）

| 实验编号 | 层级 | 独立物理单位与开发集样本规模 | 确认性主指标点估计（95% CI） | Bonferroni `LCB98.75` vs 门槛 | 最强获胜传统刺客基线 | 独立法医审计 $E_{\max}$ | 阶段 6 决策 |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| `R005-EXP1` | L1 | `SchemaStore` `31` 个行为变化家族（`64` 对更新，`1,029` 变化查询，`42,240` 包） | $\Delta C_{\mathrm{changed}} = -19.82\text{ pp}$ (`[-36.25, -5.32]`)；同字节开关 `+1.66 pp` | **`-38.27 pp` <= `+5.0 pp`（失败）** | `ByteDiff + Zstd + RS`（`41.76%` vs `21.94%`；免付 `219 B` 清单税） | **$0.0$**（点估计与区间完全一致） | **归档淘汰**（`50` 留出家族封存） |
| `R005-EXP2` | L1 | `USGS 3DEP` `12` 个跨州测绘区（`48` 瓦片，`3,133 万` 次评估，`228,480` 包） | $G_2 = -4.49\text{ pp}$ (`[-5.77, -3.30]`)；胜散点 `+1.86 pp` | **`-5.97 pp` <= `+5.0 pp`（失败）** | `2D Min-Max Mipmap Quadtree + Zstd + RS`（`98.76%`，`12/12` 区全胜） | **$2.66\times 10^{-15}$**（`6,648` 项） | **归档淘汰**（`12` 留出测绘区封存） |
| `R005-EXP3` | L2 | `UJI Pen v2` `30` 名书写者（`1,440` 对）+ `CULM` `6` 名受试者（`73` 对） | `UJI` $G_3 = +0.0030\%$ (`[-0.028%, +0.032%]`)；`CULM` $+0.282\%$ (`[-0.104%, +1.063%]`) | **`-0.032% / -0.142%` <= `+5.0%`（失败）** | `12 B` 帧内 `6B 位置 + 2B 速度` + `AR/IMM-KF` & 无反馈同槽状态重置 | **$5.42\times 10^{-13}$**（`1,818 万` 项） | **归档淘汰**（`30` 书写者 + `4` 受试者封存） |
| `R005-EXP4` | L2 | `US DOT BTS` `6` 个月份簇 / `667` 架飞机（`411–480` 文档）+ `CORD-v2` `100` 单据 | $G_4 = -28.53\text{ pp}$ (`[-28.56, -28.49]`)；`CORD` `-21.28 pp` | **`-28.56 pp` <= `+3.0 pp`（失败）** | `Fixed_DirectAnswerVector_Packed`（`24–51 B <= 64 B` 单包重复达 `75.95%` 理论上界） | **$1.09\times 10^{-14}$**（`476,928` 包重编码 `0` 差） | **归档淘汰**（`717` 架飞机 + `100` 单据封存） |

---

## 四、可复现配置与脱敏执行命令（仓库根目录相对路径）

```bash
# 1. 重建并核验 R005 四套外部公开数据零交集划分与证书（原始数据置于本地非版本控制目录 $LOCAL_DATA_DIR）
python -B rounds/R005/scripts/prepare_r005_splits.py --local-dir "$LOCAL_DATA_DIR" --worktree .

# 2. 运行 R005 四项纯 CPU 开发集实验与独立复算校验
python -B rounds/R005/exp1_schema_kleene_partial_eval/run_exp1.py \
  --dev-pairs "$LOCAL_DATA_DIR/splits/R005/dev_only/exp1_schemastore_dev_pairs.jsonl" \
  --local-out "$LOCAL_OUT_DIR/R005_exp1" \
  --public-summary rounds/R005/exp1_schema_kleene_partial_eval/dev_summary.json
python -B rounds/R005/exp1_schema_kleene_partial_eval/verify_exp1.py \
  --local-out "$LOCAL_OUT_DIR/R005_exp1" \
  --public-summary rounds/R005/exp1_schema_kleene_partial_eval/dev_summary.json

python -B rounds/R005/exp2_usgs_primal_dual_witness/experiment.py \
  --manifest "$LOCAL_DATA_DIR/splits/R005/dev_only/exp2_usgs_dem_dev_manifest.json" \
  --dem-dir "$LOCAL_DATA_DIR/datasets/r005/exp2_usgs_dem" \
  --out-dir "$LOCAL_OUT_DIR/R005_exp2" \
  --public-dir rounds/R005/exp2_usgs_primal_dual_witness
python -B rounds/R005/exp2_usgs_primal_dual_witness/verify_exp2.py \
  --out-dir "$LOCAL_OUT_DIR/R005_exp2" \
  --public-dir rounds/R005/exp2_usgs_primal_dual_witness

python -B rounds/R005/exp3_motion_burst_causal_refresh/run_exp3.py \
  --manifest "$LOCAL_DATA_DIR/splits/R005/dev_only/exp3_motion_dev_manifest.json" \
  --culm-root "$LOCAL_DATA_DIR/datasets/r005/exp3_motion/culm_extracted/complex-upper-limb-movements-1.0.0" \
  --local-out "$LOCAL_OUT_DIR/R005_exp3" \
  --public-dir rounds/R005/exp3_motion_burst_causal_refresh
python -B rounds/R005/exp3_motion_burst_causal_refresh/verify_exp3.py \
  --manifest "$LOCAL_DATA_DIR/splits/R005/dev_only/exp3_motion_dev_manifest.json" \
  --culm-root "$LOCAL_DATA_DIR/datasets/r005/exp3_motion/culm_extracted/complex-upper-limb-movements-1.0.0" \
  --local-out "$LOCAL_OUT_DIR/R005_exp3" \
  --public-dir rounds/R005/exp3_motion_burst_causal_refresh

python -B rounds/R005/exp4_correlated_subchannel_table_queries/run_exp4.py \
  --manifest "$LOCAL_DATA_DIR/splits/R005/dev_only/exp4_tables_dev_manifest.json" \
  --local-out "$LOCAL_OUT_DIR/R005_exp4" \
  --public-dir rounds/R005/exp4_correlated_subchannel_table_queries
python -B rounds/R005/exp4_correlated_subchannel_table_queries/verify_exp4.py \
  --local-out "$LOCAL_OUT_DIR/R005_exp4" \
  --public-dir rounds/R005/exp4_correlated_subchannel_table_queries

# 3. 从公开机器可读 JSON 一键重绘 R005 出版级四联诊断图
python -B rounds/R005/scripts/plot_r005_summary.py
```
