# R008 研究轮次报告：集中挑战幸存假设与全字节成本终审——跨地点草图失准、群体内生旋度平台与 24 字节三值表刺客、非嵌套 EPI 存活证书与多相插值/误判悬崖、超容量时序可达分片

- **轮次编号**：`R008`（第二组四轮主题循环第 4 轮：**集中挑战前序幸存者与未决临界异常，审计数据划分、隐藏控制/元数据开销与最强传统编码刺客，并同步交付第二份四轮导师级比较总报告 [ADVISOR_COMPARISON_R005_R008_zh.md](ADVISOR_COMPARISON_R005_R008_zh.md)**）
- **完成时间**：`2026-12-28`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`
- **算力消耗账单**：本轮全部 4 项阶段四真实外部数据实验与 4 路阶段五独立只读法医审计**全程运行于空闲多核 CPU，实耗 `0.000 GPUh`**（零抢占同组 GPU 任务）；`6.0 GPUh` 滚动窗口八轮累计消耗保持 **`0.728 / 6.000 GPUh`（`12.13%`）**。
- **本轮最终裁决**：**`12` 项四路洁净室挑战提案 → 历史与 9 篇 arXiv 全文（8 篇 HTML + 1 篇完整 PDF）查重去重后入围 `7` 项 → 阶段三独立 `--read-only` 盲审凭四原子高维反例、`788 B / 210 B` 综合征旁路及经典实线性满火花标架等价性当场淘汰 `3` 项 → 阶段四新建 5 套全新官方外部公开数据源（`DS-030` 至 `DS-034`，物理交集全为 `0`）并完成 4 项全字节计费（统一 `16 B` `<4sBBHII` 包头 + `CRC32` + 系统式 `GF(256)` RS）配对实验 → 阶段五 4 路独立只读法医审查员从原始 JPEG、评分矩阵、六轴惯性波形与接触事件流逐项重放复算（主统计复算残差 $E_{\max} \le 7.11\times 10^{-15}$，其中 `EXP1` 主表与 Bootstrap $E_{\max}=0$、`EXP2` 整数正交恒等式 $E_{\max}=0$ 且原评分 $\Delta_4$ 重建 $E_{\max}=1.39\times 10^{-17}$、`EXP4` 整数计数账本 $E_{\max}=0$ 且 Bootstrap $E_{\max}=2.78\times 10^{-16}$），一致裁决 `0 / 4` 解锁留出集（4 套封存留出集共 `29` 个野外相机地点、`1,998` 名欧洲用户、`12` 名惯性受试者与 `High School 2013` 部署 `100%` 保持零触碰原封不动），自动开启第三组四轮循环首轮 `R009`**。
- **关联公开产物导航**：
  - **四轮导师级比较总报告（必读）**：[ADVISOR_COMPARISON_R005_R008_zh.md](ADVISOR_COMPARISON_R005_R008_zh.md)
  - 预注册与数据划分：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](DATA_SPLITS_zh.md) · [prepare_r008_splits.py](scripts/prepare_r008_splits.py)
  - 脱敏零重叠数字证书：[splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp2_cert.json](splits_exp2_cert.json) · [splits_exp3_cert.json](splits_exp3_cert.json) · [splits_exp4_cert.json](splits_exp4_cert.json)
  - 四联出版级诊断总图：[fig_r008_diagnostic.png](figures/fig_r008_diagnostic.png) · [fig_r008_diagnostic.pdf](figures/fig_r008_diagnostic.pdf) · [plot_r008_summary.py](scripts/plot_r008_summary.py)
  - 四项终审实验代码与机器可读结果：
    1. `R008-EXP1`（跨物理相机地点语义草图 vs `5-bit` 候选编号与微 ROI）：[README_zh.md](exp1_cct_ood_sketch_vs_roi/README_zh.md) · [run_exp1.py](exp1_cct_ood_sketch_vs_roi/scripts/run_exp1.py) · [dev_summary.json](exp1_cct_ood_sketch_vs_roi/results/dev_summary.json) · [per_location_metrics.csv](exp1_cct_ood_sketch_vs_roi/results/per_location_metrics.csv) · [sketch_vs_killers_curve.csv](exp1_cct_ood_sketch_vs_roi/results/sketch_vs_killers_curve.csv) · [bg_and_erasure_ablations.csv](exp1_cct_ood_sketch_vs_roi/results/bg_and_erasure_ablations.csv)
    2. `R008-EXP2`（群体偏好 Hodge 旋度尺度律 vs `24 B` 压缩三值表刺客）：[README_zh.md](exp2_hodge_curl_scaling_vs_55b/README_zh.md) · [run_exp2.py](exp2_hodge_curl_scaling_vs_55b/scripts/run_exp2.py) · [dev_summary.json](exp2_hodge_curl_scaling_vs_55b/results/dev_summary.json) · [curl_scaling_law.csv](exp2_hodge_curl_scaling_vs_55b/results/curl_scaling_law.csv) · [per_committee_metrics.csv](exp2_hodge_curl_scaling_vs_55b/results/per_committee_metrics.csv) · [wire_shootout_europe_and_asia.csv](exp2_hodge_curl_scaling_vs_55b/results/wire_shootout_europe_and_asia.csv)
    3. `R008-EXP3`（非嵌套双链路 Ozarow EPI 存活证书 vs `UCI HAPT` 六轴惯性）：[README_zh.md](exp3_dual_link_epi_hapt/README_zh.md) · [run_exp3.py](exp3_dual_link_epi_hapt/scripts/run_exp3.py) · [dev_summary.json](exp3_dual_link_epi_hapt/results/dev_summary.json) · [track_a_epi_certificate.csv](exp3_dual_link_epi_hapt/results/track_a_epi_certificate.csv) · [per_participant_metrics.csv](exp3_dual_link_epi_hapt/results/per_participant_metrics.csv) · [budget_and_noise_ablations.csv](exp3_dual_link_epi_hapt/results/budget_and_noise_ablations.csv)
    4. `R008-EXP4`（物理接触网络时序可达商空间与分层例外保护）：[README_zh.md](exp4_temporal_reachability_quotient/README_zh.md) · [run_exp4.py](exp4_temporal_reachability_quotient/scripts/run_exp4.py) · [dev_summary.json](exp4_temporal_reachability_quotient/results/dev_summary.json) · [fano_and_window_census.csv](exp4_temporal_reachability_quotient/results/fano_and_window_census.csv) · [per_window_metrics.csv](exp4_temporal_reachability_quotient/results/per_window_metrics.csv) · [time_order_and_budget_sweep.csv](exp4_temporal_reachability_quotient/results/time_order_and_budget_sweep.csv)

![R008 四项幸存假设挑战与全字节成本终审诊断总图](figures/fig_r008_diagnostic.png)

---

## 一、中文组会核心摘要（原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界）

1. **原有判断**：
   - 作为第二组四轮循环的集中挑战终审轮，我们直面 `R001–R007` 悬而未决的四项最强幸存直觉：（a）小比特随机特征草图能否在跨物理相机地点偏移下可靠纠正候选接收机的语义幻觉（检验 `R001/R004-EXP1` 侧信道路线的跨域泛化）；（b）将投票委员会规模从 $U=3$（`R007-EXP2`）扩大到 $U=64\text{–}1024$ 后，人类群体非传递孔多塞循环究竟是按 $O(1/U)$ 消失还是固化为非零结构平台，以及聚合节点回传时 `Hodge 梯度+稀疏旋度` 能否击败直接充分统计量；（c）在经历了连续多轮“率失真凸性令信道自适应落败”之后，非嵌套双链路多描述信道 $S\in\{1,2,12\}$ 是否在理论上拥有扣齐全部控制与包头字节仍严格击败一切固定编码器的正例，且该正例能否迁移至真实多轴人体惯性传感；（d）有向时序可达商空间 $R(X)=\bigodot_{t=1}^T(I\lor A_t)$ 与非传递时间例外 $F=C\land\neg R$ 的分层保护能否在真实面对面接触网络中击败直接可达位图与原始事件差分流。
2. **意外现象**：
   - **现象 A（未见相机地点事实覆盖率高达 `78.77%` 未塌缩，但随机超平面草图因覆盖内 `80.85%` 误选率全线败给仅占 `5 bit` 的共享候选编号与降噪 `13.9×` 的微 ROI）**：在 `Caltech Camera Traps` `24` 个未见野外物理相机地点（`179` 幅唯一触发序列物种图，$K=16, B_{\mathrm{wire}}=256\text{ B}$）上，冻结候选集事实覆盖率 $c_F = 78.77\%$（`141/179`）甚至略高于已见地点对照（`77.59%`），故未触发候选缺失反向下界（$\Delta_{\mathrm{miss}} = -61.45\text{ pp} < +2\text{ pp}$）；**真正击穿随机特征草图的是选择器判别错位与协调冗余**——`64-bit` 主草图在接受率 `91.62%` 下条件错误率高达 **`85.98%`**（`141` 幅已覆盖真类样本中误选 `114` 幅！），正确接受率 $Q = 12.85\%$（`23/179`）在全部 7 个位长 $b\in\{4..256\}$ 上无一胜出，直接输给仅传 **`5 bit`** 的可部署共享候选编号（$Q = 17.32\%$, `31/179`）、直接冻结事实旁路（`17.32%`）与传统微 ROI DCT 切片（`16.20%`，且局部像素 MSE `0.00257` 较草图 `0.03562` 降低 **`13.9×`**；$\Delta_{\mathrm{sketch}} = -4.47\text{ pp}$，`LCB99.375 = -14.36 pp`）。
   - **现象 B（跨欧洲与东亚双队列确证群体内生结构旋度非零平台 $\widehat{A} \in [3.23, 3.83] > 0$，但聚合回传主任务被仅占 `24.07 B` 的压缩三值表以 `77×` 更低错误率一击必杀）**：在 `UCI Travel #485`（`1,920` 名欧洲评估用户 / `30` 个互斥 64 人委员会，$M=24$）与 `#484`（`980` 名东亚用户 / `15` 个互斥 64 人委员会，$M=10$）上，当 $U: 8\to 1024$ 时，均匀随机严格排序的旋度能量按 $84.33/U \to 0.082$ 单调归零，而真实人类群体的旋度能量严格收敛至非零结构平台——互斥用户池无偏交叉内积在欧洲达 **$\widehat{A} = 3.5061$（`LCB99.375 = 3.2623 > 0`，拐点规模 $U^\star \approx 20.8$ 人）**、东亚达 **$\widehat{A} = 3.8288$（`LCB99.375 = 3.5958 > 0`，$U^\star \approx 2.1$ 人）**！然而在 `U=64, 128 B, p=0.20` 聚合回传通信主检验中，$276$ 条三值胜平负边的基-3 组合原码仅占 **`55 B`**，经模-3 先验差分 + `zlib` 择短后平均仅占 **`24.07 B`**（`30/30` 个委员会 `100%` 装入单包净体并获得 `RS(3,1)` / `RS(2,1)` 强纠删保护！），使直接三值表取得 **`L_tri = 0.0437%`**（禁用前缀完整双包表 `0.2184%`、`Borda + 约 13.2 条翻转例外` `0.2763%`），正面击溃 `Hodge 梯度+稀疏旋度`（`3.3816%`，$\Delta_4 = -3.338\text{ pp}$，`LCB99.375 = -3.787 pp`，两域共 `48` 个网格工况 `Hodge` 三值胜场为 **`0 / 48`**，仅在连续边际强度与三元环强度 MAE 次任务上占优）。
   - **现象 C（非嵌套双链路 Ozarow EPI 全成本存活证书以 `+9.50%` 严格证立，但在真实 `50 Hz` 人体惯性源上撞上“块内 `60 ms` 多相 Wiener 插值”与“`10%` 状态误判 `-107% ~ -383%` 悬崖”两道物理墙）**：在轨道 A（$n=8,192$ 维独立均匀连续源，非嵌套 $(0.09,0.11,0.80)$，每链路毛预算 `2,080 B`）上，扣除每链路 `16 B` 控制费 + `16 B` 包头后，计费自适应标量量化实测 $D_A = 0.01562501$，严格低于免除一切包头的全体固定编码器 Ozarow/EPI 理论下界 **$D_F^* = 0.01726578$（保证优势 `+9.503%`）**，且在嵌套对照 $(0.20,0,0.80)$ 下如理论预测坍缩至 `-1.43%`。然而在轨道 B（`UCI HAPT` `12` 名未见受试者 `50 Hz` 六轴惯性流）上，阶段五法医复算揭示了极其深刻的因果—鲁棒双分岔：（1）若允许 `27.3 s` 数据块内 **`60 ms`（`t±1, t±3`）对称四抽头奇偶子采样 Wiener 插值**，无探测固定方案达 `NMSE = 0.005327`，在 `12/12` 名受试者上全面击败计费自适应（`0.007795`, $G_3 = -46.34\%$）乃至免费 `Oracle_FreeCSI`（`0.007465`）；（2）若独立强制严格零前视因果滤波（过去四抽头 `t-1..t-7`，最佳因果固定方案变为共享粗层 `0.012427`），**精确 CSI 计费自适应在 `12/12` 人上反超因果固定包络 `+37.27%`（`LCB99.375 = +32.14%`），但一旦引入 `10%` 状态误判，因预测双收态发送的非优雅降级联合流在单收时跌至 `0.361 / 0.759`，净收益立即坠入 `-107.09%`（对双向固定包络更达 `-383.14%`）**！
   - **现象 D（`92` 节点小办公网 `53.5 B` 单层饱和 vs `403` 节点大会议网超容量商空间分片 `-24.85%` 风险下降，及等保护 `B6` 对分层收益的吸收）**：在 `SocioPatterns` 两座真实接触网络（主窗口 `1 hour`、`512 B`、`p=0.20`）上，`Workplace InVS`（`92` 节点，平均每窗约 `27` 活跃节点）中单层 `B5`（静态分量 + 精确少数类例外）仅用 `53.47 B` 源载荷即 `105/105` 窗 100% 装入并留出 `321 B` 单码校验，活跃合并风险低至 `0.00292`，令承担双层分裂依赖的 `UEP`（`0.01812`）反高出 `6.2×`；而在 `SFHH Conference`（`403` 节点，单窗 `51 B` 活跃名单即占单包净载荷 `45.5%`，完整装入率跌至 `4/22 ~ 6/22`）的超容量区，`Proposed UEP`（活跃合并风险 `0.6990`）与同摘要等保护 `B6`（`0.7492`）大幅击败 `B5`（`0.9302`，下降 **`24.85%`**）和直接矩阵 `B2`（`0.9562`）。但法医审计证明，面对携带相同商空间分量密度摘要的 `B6`，`UEP` 的单侧 `LCB99.375 = -0.00674 < 0`（精确 16 擦除模式且强制相同细化内容后差值缩至 `+0.01179`, `LCB99.375 = -0.00302`），且遵守阶段三 `n_deployments = 3` 统计防火墙绝不解锁第三场所。
3. **竞争解释**：
   - 四项终审共同给出了第二组循环最核心的判别法则：
     1. **共享随机状态下的选择熵上限（`EXP1`）**：只要收发双方共享基础流与确定性候选集，从 $K$ 个候选中选优的真实协调熵至多是 $\lceil\log_2(K+1)\rceil$ 比特；发送更长的随机投影草图既浪费带宽，又把有监督类别间隔劣变为无监督特征夹角。
     2. **群体统计结构存在性 $\neq$ 集中式聚合回传编码必要性（`EXP2`）**：人类偏好异质性确实产生随 $U\to\infty$ 不消失的宏观旋度平台 $A>0$，但在**聚合节点向接收端回传**这一集中式链路上，目标三值查询表的组合基数 $\binom{M}{2}\log_2 3$ 与无关 $U$ 的先验差分熵才是真实通信瓶颈（仅在**未聚合分布式边缘节点无协调上传**时 $O(U)$ 瓶颈才真正成立）。
     3. **非嵌套信道自适应的双重物理门槛（`EXP3`）**：要让 Ozarow EPI 理论自适应收益在真实物理波形上存活，必须同时满足（i）**严格低延迟零块内前视或高创新熵功率**（封死奇偶多相平滑插值），以及（ii）**抗状态误判的优雅降级双描述码本**（使预测双收却单路擦除时的单路失真有界，消除 $e=10\%$ 悬崖）。
     4. **商空间摘要收益与不等保护收益的剥离（`EXP4`）**：在超容量时序网络中，近八成风险下降来自“静态连通分量骨架 + 分量内例外密度摘要 + 按代价排序的渐进切片表示”（等保护 `B6` 已拿到），而非双层 RS 码率拆分本身。
4. **判别证据**：
   - 阶段三盲审给出高维四原子最优传输推翻残差符号翻转普适性的解析反例（淘汰 `Item-2`）、`788 B` 二值流与 `210 B` Hamming/Körner–Marton 综合征（淘汰 `Item-6`）、以及 $Y=UA$ 经典实线性满火花标架对复 Grassmann `44.09%` 无量化曲线的精确复制与 $2^6=64$ 擦除态病态条件数分析（淘汰 `Item-7`）。
   - 阶段五四路独立 `--read-only` 法医审计在不调用任何原实验输出入口的前提下，独立核验了 `EXP1` `428/428` 幅原图与 `199 万` 个测试分组、`EXP2` `46,800` 个分组与整数精确正交恒等式、`EXP3` `74/74` 个原始传感文件与因果/非因果双 Wiener 滤波复算、`EXP4` `514,266` 个分组与 `910 万` 条窗口×方法×信道组合及 16 种擦除模式精确枚举。
5. **适用边界与预注册偏差透明披露**：
   - **`EXP1` 基础层规格与定位边界**：阶段四任务书与代码将基础层实现为 `32×32` YCbCr 定长压扩量化 DCT（对比 `PREREGISTRATION_zh.md` 原文 `64×64` RGB DCT+Zstd），且 `6 B` 计费框轨道仅计入了框坐标传输字节而未包含发送端自动目标检测误差；结论严格限定于所测冻结特征检索候选族。
   - **`EXP2` 双包净体容量更正与跨域边界**：`PREREGISTRATION_zh.md` 文字曾误写 `55 B` 原码可在 2 个 `64 B` 包（每包扣 `16 B` 头后净体 `48 B`）中直接镜像；实际代码严格按 `48 B` 净体扣费（`56 B` 原码双包只能走 `RS(2,2)`，而模-3 差分压缩完整表因仅占 `19–31 B <= 48 B` 真实获得 `RS(2,1)` 镜像，禁用前缀后负结果完全不变）；东亚 `#484` `10` 类与欧洲 `#485` `24` 类无一一语义映射，仅作冻结编码器跨队列迁移检验，不作文化差异因果推断。
   - **`EXP3` 块内 `60 ms` 对称 Wiener 前视偏离及法医因果补测**：`PREREGISTRATION_zh.md` 写明 `CausalInterp`，而阶段四任务书与 `run_exp3.py` 采用了块内 `t±1, t±3`（`60 ms` 前视）对称四抽头 Wiener 插值；阶段五审计专门补做了严格过去四抽头 `(t-1,t-3,t-5,t-7)` 因果敏感性重算，证实精确 CSI 从 `-46.34%` 反转为 `+37.27%`，但 `10%` 误判仍以 `-107.09%`（`LCB95 = -121.03%`）否决解锁。
   - **`EXP4` 全场/活跃口径、`<5` 事件过滤与 `B6` 内容匹配审计**：`run_exp4.py` 将全场查询列为主表口径并剔除了 `<5` 条接触的 3 个 `Workplace` 非空小时窗（阶段五补回全部 108 窗并以活跃合并口径复算，排名完全不变）；同时原 `B6` 允许用省下的校验包多发细化片，审计补充强制相同细化内容与 16 模式精确枚举后确认 `UEP` 对 `B6` 的 `LCB99.375 = -0.00302` 仍未跨零。

---

## 二、证据校准科学叙事梳理（遵循 `good-story` 规范）

### 最强故事
当一项语义通信或信道自适应主张在消除了弱基线和漏计费红利后走上终审台，真正决定其科学去留的，是把**“统计现象/理论外界真实成立”**与**“所提专用编码在全字节账本下不可替代”**彻底拆开检验：本轮在五套从未触碰的官方外部公开数据上零 GPU 消耗完成了四场终审对决，一方面严格证实了**人类大规模群体偏好存在不随 $U\to\infty$ 消失的内生结构旋度平台（$\widehat{A}=3.51\text{–}3.83 > 0$）**以及**非嵌套双链路连续源上计费 CSI 自适应对全体无 CSI 固定编码器的有限字节 Ozarow EPI 严格分离（$0.015625 < 0.017266$，`+9.50%`）**；另一方面用全字节计费的传统刺客精准锁定了四条工程转化边界——跨地点共享候选下的随机草图（`Q=12.85%`）被仅占 `5 bit` 的直接候选编号（`17.32%`）和降失真 `13.9×` 的微 ROI 全面压制；聚合回传的三值多数查询被压缩后仅 `24.07 B` 的三值组合表（`0.044%` 错误率）以 `77×` 优势支配；真实 `50 Hz` 人体惯性信号在允许 `60 ms` 块内插值时被奇偶多相 Wiener（`0.00533`）反超、在严格零前视因果下虽赢 `+37.27%` 却被 `10%` 状态误判打入 `-107%` 悬崖；而时序可达商空间仅在单窗名单占半包、完整关系溢出的 `403` 节点大型接触网中才相对单层精确表示降险 `24.85%`（其中近八成收益已被等保护商摘要吸收）——从而在不消耗任何一个留出样本的前提下，为第三组循环锁定了**多事实集合值见证解码、抗状态误判的优雅降级非嵌套多描述自适应、以及未聚合分布式边缘上行商压缩**三大真正站得住脚的深水区问题。

### 这个故事为什么成立
- **关键矛盾**：语义通信研究最常见的两类误判，一是把“数据中存在某种高阶非传递/分布偏移结构”直接等同于“必须发明专用神经/代数回传编码”，二是把“独立同分布理想源上的信息论自适应增益”直接外推到带强时间相关与状态预测噪声的真实传感器流。
- **改变判断的证据**：`R008` 的每一项实验都采用了**双轨正反同测设计**——`EXP2` 同一批用户同时证明 $\widehat{A} > 0$（`LCB99.375 = 3.26`）与 `24.07 B` 三值表 `0.044% vs 3.382%` 的统治力；`EXP3` 同一套双链路账本同时证明均匀源 `+9.50%` EPI 严格分离、严格因果 HAPT `+37.27%` 精确 CSI 正收益、块内 `60 ms` 对称 Wiener `-46.34%` 反转与 `10%` 误判 `-107% ~ -383%` 悬崖；`EXP4` 同一冻结协议同时展现 `92` 节点小网单层 `53.5 B` 饱和与 `403` 节点大网 `-24.85%` 超容量分片突围。
- **对审稿人与领域的意义**：不仅诚实守住了全部 4 套新建留出集的纯洁性，而且把导师最关心的“信道自适应何时真有用、信源侧表示何时不可替代”收敛到了可定量计算的充要边界上（完整三分钟汇报体系见同轮交付的 [ADVISOR_COMPARISON_R005_R008_zh.md](ADVISOR_COMPARISON_R005_R008_zh.md)）。

### 故事主线
1. **阶段一至二（洁净室挑战发散与 9 篇全文核查）**：四路无偏见沙盒针对前七轮幸存直觉提出 12 项挑战提案，查重并核验 9 篇 arXiv 全文（8 篇 HTML + 1 篇完整 PDF）后浓缩为 7 项匿名候选。
2. **阶段三（盲审先斩三项伪独创与微旁路靶子）**：独立反方证明四原子多轴分布下残差符号翻转不再最优、双气体传感器 `15 min` 流仅占 `788 B`（单错 Hamming 综合征仅 `210 B` 且仅 3 个测试日）、复 Grassmann 满火花标架的无量化渐进曲线被普通实线性标架 $Y=UA$ 100% 复制。
3. **阶段四（五套新外部公开数据零交集全成本决战）**：在 `Caltech Camera Traps`（`85` 相机地点）、`UCI Travel #485/#484`（`5,454 + 980` 用户，切分前拦截剔除 2 行原始损坏 CSV）、`UCI HAPT`（`30` 名受试者）与 `SocioPatterns`（`3` 部署）上统一封装 `16 B` `<4sBBHII` 包头与 `GF(256)` 系统式 RS 完成四场硬仗。
4. **阶段五（四路独立只读法医从原始字节重放与因果剥离）**：复算残差低至 $0 \sim 7.11\times 10^{-15}$，额外完成 `EXP1` 五类未见地点失败图像法医解剖、`EXP2` 禁用前缀与逐边有效分母重算、`EXP3` 严格过去四抽头因果 Wiener 剥离以及 `EXP4` 16 种擦除模式精确枚举与同内容 `B6` 对照，确认 `0/4` 解锁留出集。

### 证据地图

| 核心主张 | 支撑原始证据与仓库相对定位 | 独立法医核验与适用限制（证据边界） |
| :--- | :--- | :--- |
| **主张 1**：在 `Caltech Camera Traps` `24` 个未见野外相机地点（`K=16, 256 B`）上，冻结检索候选事实覆盖率达 `78.77%`，但随机超平面草图因覆盖内 `80.85%` 误选率（总条件错误率 `85.98%`）在 `4..256 bit` 全败给 `5-bit` 可部署候选编号（`17.32%` vs `12.85%`）与微 ROI（像素 MSE 低 `13.9×`） | [exp1/results/dev_summary.json](exp1_cct_ood_sketch_vs_roi/results/dev_summary.json) · [sketch_vs_killers_curve.csv](exp1_cct_ood_sketch_vs_roi/results/sketch_vs_killers_curve.csv)（主表与 Bootstrap 复算 $E_{\max}=0$，`7,932` 项下界检查 `0` 违规） | **按 `NEG-08` 封存归档**（`29` 个确认地点未触碰）；基础层按任务书采用 `32×32` YCbCr 定长 DCT，因 $c_F \gg Q_{\mathrm{ROI}}$ 未触发 $\Delta_{\mathrm{miss}} > +2\text{ pp}$ 反向定理否决，不外推至强多模态大模型候选器。 |
| **主张 2**：人类群体序数偏好在欧洲（`#485`）与东亚（`#484`）均存在随 $U\to 1024$ 不消失的内生结构旋度平台（$\widehat{A}=3.51 / 3.83, \mathrm{LCB}_{99.375} \ge 2.92 > 0$）；但聚合回传 `128 B, p=0.20` 三值查询被模-3 差分压缩 `24.07 B` 三值表（`0.044%`）与 `Borda+例外`（`0.276%`）全面支配（`Hodge` `3.382%`，`0/48` 胜） | [exp2/results/dev_summary.json](exp2_hodge_curl_scaling_vs_55b/results/dev_summary.json) · [curl_scaling_law.csv](exp2_hodge_curl_scaling_vs_55b/results/curl_scaling_law.csv)（整数正交误差 `0`，原评分 $\Delta_4$ 重建 $E_{\max}=1.39\times 10^{-17}$） | **按 `NEG-01/NEG-03` 封存归档**（`1,998` 名留出用户未触碰）；`Hodge` 在连续边际与三元环强度 MAE 次任务上占优（欧洲 `16/24`、东亚 `21/24`），两队列类别无一一映射故不作文化成因解释。 |
| **主张 3**：非嵌套双链路 $(0.09,0.11,0.80)$ 独立均匀源上，全计费自适应量化（$D_A=0.015625$）严格低于全体固定编码器 Ozarow/EPI 下界（$D_F^*=0.017266$, `+9.50%`）；真实 `UCI HAPT` 上允许块内 `60 ms` 对称 Wiener 时输固定奇偶方案 `-46.34%`，严格过去四抽头因果下精确 CSI 赢 `+37.27%` 但 `10%` 误判坠至 `-107.09%` | [exp3/results/dev_summary.json](exp3_dual_link_epi_hapt/results/dev_summary.json) · [track_a_epi_certificate.csv](exp3_dual_link_epi_hapt/results/track_a_epi_certificate.csv)（`960` 项统计复算 $E_{\max}=7.11\times 10^{-15}$，EPI 外界 $E_{\max}=1.04\times 10^{-17}$） | **按 `NEG-05/NEG-06` 封存归档**（`12` 名留出受试者未触碰）；正式提交代码中的奇偶基线含 `60 ms` 块内前视，因果正收益来自阶段五独立审计敏感性复算，需在具备抗误判优雅降级设计后再行独立预注册验证。 |
| **主张 4**：时序可达完整倒放精确满足 $R_{\mathrm{rev}}=R^\top, |F_{\mathrm{rev}}|=|F|$；`512 B, p=0.20` 下 `92` 节点 `Workplace` 被 `53.5 B` 单层 `B5`（活跃风险 `0.00292`）完全覆盖，而 `403` 节点 `SFHH` 超容量区 `UEP`（`0.6990`）较 `B5`（`0.9302`）降险 `24.85%`，但相对同摘要等保护 `B6` 的 `LCB99.375 = -0.00674 < 0` | [exp4/results/dev_summary.json](exp4_temporal_reachability_quotient/results/dev_summary.json) · [time_order_and_budget_sweep.csv](exp4_temporal_reachability_quotient/results/time_order_and_budget_sweep.csv)（`514,266` 包零超支，Bootstrap $E_{\max}=2.78\times 10^{-16}$） | **遵守阶段三 `n=3` 防火墙封存归档**（`High School 2013` 未触碰）；`SFHH` 仅覆盖 2 个采集日 `22` 个小时窗，仅代表场所内条件机制证据，分层保护相对同内容等保护 `B6` 的独立增益未达确认门槛。 |

### 薄弱点
1. **冻结传统分类器在野外多物种分布偏移下的基础识别率偏低（`EXP1`）**：`Caltech Camera Traps` 保留全部真实野生动物物种（含训练集未出现的 `insect=97`）且仅用纯 CPU 多尺度 `HOG+颜色+DCT` 逻辑回归时，即便是直接传原图特征的 `Direct_FrozenFact` 与 `MicroROI`，未见地点正确接受率也仅约 `16.2%–17.3%`（远低于候选覆盖上限 `78.77%`），导致本实验主要证伪了随机超平面草图相对 `5-bit` 编号的效率，尚未测出强预训练视觉编码器下 $Q_{\mathrm{ROI}} > c_F$ 的另一侧相变区。
2. **预注册文本与阶段四实现细节的四处工程落差（已被阶段五法医全部捕获并量化敏感性）**：`EXP1` 基础层分辨率/色彩空间调整、`EXP2` 预注册文字对 `55 B` 双包净体 `48 B` 的口算笔误、`EXP3` 块内 `60 ms` 对称 Wiener 与 `CausalInterp` 命名冲突、以及 `EXP4` 主表全场分母与 `<5` 事件窗口过滤。虽然阶段五法医逐一通过独立补测证明**四处落差均不改变任何一项实验的 `UNLOCK_HOLDOUT: NO` 终审裁决**，但第三组循环起必须在脚本启动前用自动化断言核对预注册文本与代码超参数表的一致性。

---

## 三、阶段一至阶段三：洁净室发散、9 篇全文文献查重与盲态反方淘汰

### 3.1 阶段二全文文献核查清单（遵守 arXiv API 条款声明）
> **文献检索合规说明**：本轮阶段二通过 `literature-search-arxiv` 工具执行速率受限检索（`9` 组查询）并下载核验了 **8 篇 arXiv HTML 全文与 1 篇完整 PDF 全文**（严格遵守 https://info.arxiv.org/help/api/index.html 使用条款，单篇版权与许可证以各论文官方页面为准）。

12 项洁净室提案经与 `R001–R007` 全部 27 项历史实验及 34 条数据集台账比对后合并同构项为 `7` 项匿名候选，逐项核验的最接近原文如下：

| 候选编号与主题 | 已核验全文文献（原始链接与发表/预印本状态） | 重合点、实质差异与最强可比基线 | 阶段三盲审裁决 |
| :--- | :--- | :--- | :--- |
| **`Item-1` → `R008-EXP1`**<br>跨物理地点语义草图候选缺失下界 vs 微 ROI | 1. Haim & Shocher (2026-11 预印本 *Your Codec, Your Generator: Idempotent Generative Compression without Retraining*, https://arxiv.org/html/2611.31520v1 )<br>2. Di Poce, D'Acunto & Strinati (2026-12 预印本 *Causal Semantic Communications via Constructive Abstractions*, https://arxiv.org/html/2612.05427v2 )<br>3. Gao, Liu & Yang (2026-04 预印本 *Generative SemCom via Schrödinger Bridge*, https://arxiv.org/html/2604.17802v1 ) | 既有生成式语义通信默认接收端候选生成分布覆盖测试域，未建立**跨物理地点背景跳变下冻结候选覆盖率 $c_F$ 的不可逆错判下界 $T\ge[1-c_F/A]_+$**，更未与共享种子 **`5-bit` 直接候选编号**和同字节传统微 ROI 切片同台对决 | **晋级阶段四**<br>（终审第一循环侧信道幸存路线） |
| **`Item-2`（淘汰）**<br>极低码率保分布耦合与残差符号翻转 | 1. Liao, Li & Liu (2026-12 预印本 *FlowVQ: Flow-based Speech Quantification and Reconstruction*, https://arxiv.org/html/2612.34177v1 )<br>2. Bergström & Günlü (2026-03 预印本 *DeepRDFC: Neural Distributed Channel Simulation*, https://arxiv.org/html/2603.10750v1 ) | 盲审给出**高维四原子反例**（当支撑集跨正交双轴 $\{(\pm 1,0),(0,\pm 1)\}$ 时，确定性反号翻转并不是保边际最小平方距离耦合！），且在二元对称特例下传统解析翻转本身已是闭式最优解、真实高维连续源的条件总变差距离不可有限样本经验验证 | **阶段三解析淘汰** |
| **`Item-3` → `R008-EXP3`**<br>非嵌套双链路多描述 Ozarow EPI 全成本存活证书 | 1. Gao, Wang & Qin (2026-07 预印本 *Low-Latency Generative SemCom via Channel-Realization Flow Matching*, https://arxiv.org/html/2607.24876v1 )<br>2. 经典 Ozarow (1980 IEEE TIT) / El Gamal–Cover 多描述率失真外界体系 | 现有信道感知生成通信未扣除探测/反馈控制头并对抗完整固定多描述分时凸包；`Item-3` 利用熵功率不等式（EPI）构造出**实扣每链路 `16 B` 控制费 + `16 B` 包头仍严格低于一切无 CSI 固定编码器下界（$0.015625 < 0.017266$）**的有限字节证书 | **晋级阶段四（头号席位）**<br>（双轨检验均匀源证书与真实 `UCI HAPT`） |
| **`Item-4` → `R008-EXP2`**<br>大规模群体 Hodge 旋度尺度律 vs `55 B` 三值表 | 1. 承接 `R007` 已核全文 Okahara et al. (2026 预印本 *CA-BIBT via Combinatorial Hodge Theory*, https://arxiv.org/html/2601.07158v3 ) 与经典 Jiang, Lim, Yao & Ye (2011 Math. Program. *Statistical Ranking and Combinatorial Hodge Theory*) | 既有 Hodge 排名文献未给出有限用户池无放回抽样修正 $\mathbb{E}\|R_U\|_E^2 = \|\bar{Z}\|_E^2 + \frac{N-U}{U(N-1)}B_N$ 与跨池内积结构旋度估计，且反方当场祭出 **`55 B` 基-3 组合三值表（差分压缩后 `24 B`）**与 `Borda+翻转例外` 两大传统刺客 | **晋级阶段四**<br>（终审 `R007-EXP2` 群体规模遗留悬念） |
| **`Item-5` → `R008-EXP4`**<br>物理接触网时序可达商空间与非传递例外保护 | 1. Bellitto, Cauvi & Escoffier (2026-12 预印本 *Satisfying Reachability Requests via Undirected Temporal Graphs*, https://arxiv.org/html/2612.32666v1 ) | `2612.32666v1` 研究离线构造满足给定可达集合的最简无向时序图，未涉及擦除信道下非对称决策风险 $L_5 = 10P_{\mathrm{FP}}+2P_{\mathrm{FN}}+P_\bot$ 的商空间渐进编码；反方修正了原提案错误的 Fano 下界并设定 `n=3` 部署不解锁防火墙 | **晋级阶段四**<br>（限定为双场所机制终审） |
| **`Item-6`（淘汰）**<br>无互联双气体传感器分歧综合征编码 | 1. 经典 Körner–Marton (1979 IEEE TIT *How to encode the modulo-two sum of binary sources*) 模二和线性校验体系 | 理论正例即经典 Hamming/Körner–Marton 线性校验；`15 min, 3.5 Hz` 双端原始二值流总共仅 **`788 B`**（15-bit 分块单错 Hamming 综合征仅 **`210 B`**），且目标公开数据集仅含 3 个独立测试日，统计功效不足 | **阶段三淘汰** |
| **`Item-7`（淘汰）**<br>复 Grassmann 满火花标架与收缩复增益 | 1. Garza-Soto, Hagen & Lopez-Mago (2023 *Deciphering Pancharatnam's discovery of geometric phase*, https://arxiv.org/html/2301.04359v1 )<br>2. **Jacoby & Zamir (2024 完整 PDF 全文 *Frame Codes for the Block-Erasure Channel -- Extended Version*, https://arxiv.org/pdf/2405.01172v4 )** | **全文查重与反方推导双重命中**：Jacoby & Zamir (`2405.01172v4`) 已系统分析块擦除信道下的实/复满火花标架码与子矩阵奇异值噪声放大；普通实线性标架 $Y=UA$ 完全复制 `44.09%` 无量化曲线，`8-bit` 直接打包仅 `512 B`，且避免重复消耗 `EEGMMIDB` | **阶段三淘汰** |

---

## 四、阶段四与阶段五：四项终审实测与独立只读法医复算总表（单侧 Bonferroni `99.375%`）

| 实验编号与新数据源 | 一级物理聚类单位（开发评估规模 / 封存留出规模） | 机制 / 理论轨道核验结果 | 通信主工况实测与 `20,000` 次聚类 Bootstrap（对比最强传统刺客） | 阶段五独立只读法医复算最大残差 $E_{\max}$ | 阶段六终审裁决与归档代码 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`R008-EXP1`**<br>`DS-030` `Caltech Camera Traps`<br>（`85` 野外相机地点，`652` 图） | 物理野外相机地点 `location`<br>`24 dev_eval`（`179` 有效物种图；`32 train`）<br>`29 holdout_locked`（`224` 图） | 未见地点 $c_F = 78.77\%$（已见 `77.59%`），`7,932` 项候选下界检查 **`0` 违规**；$\Delta_{\mathrm{miss}} = -61.45\text{ pp}$ 未触发反向定理否决 | `256 B, K=16, p=0`：`64b` 草图 $Q=12.85\%$（$T=85.98\%$）输 **`5-bit` 候选编号 `17.32%`**、直接事实 `17.32%` 与微 ROI `16.20%`（像素 MSE 低 **`13.9×`**）；$\Delta_{\mathrm{sketch}} = -4.47\text{ pp}$，**`LCB99.375 = -14.36 pp` <= `+2.0 pp`** | **主表、Bootstrap 与原图重建 $E_{\max}=0$**<br>（`.9g` CSV 重聚 $1.70\times 10^{-11}$） | 🔒 **封存不解锁**<br>归档 **`NEG-08`**（辅 `NEG-06`） |
| **`R008-EXP2`**<br>`DS-031` `UCI Travel #485` 欧洲<br>+ `DS-032` `#484` 东亚跨域 | 互斥 `64` 人独立用户委员会<br>`30 dev_eval`（`1,920` 人；`24 train`）<br>`31 holdout_locked`（`1,998` 人）+ 东亚 `15` 组 | **成立**：整数正交残差 `0`；无放回恒等式 $1.78\times 10^{-15}$；无偏结构旋度欧洲 **$\widehat{A}=3.506$（`LCB99.375 = 3.262 > 0`）**、东亚 **`3.829`（`LCB99.375 = 3.596 > 0`）** | `U=64, 128 B, p=0.20`：模-3 差分压缩 **`24.07 B` 三值表 `L_tri = 0.0437%`**（完整双包 `0.218%`、`Borda+例外` `0.276%`）击败 `Hodge` `3.382%`；$\Delta_4 = -3.338\text{ pp}$，**`LCB99.375 = -3.787 pp` <= `+1.0 pp`**（两域 `0/48` 胜） | **整数正交 $0$；原评分 $\Delta_4$ $E_{\max}=1.39\times 10^{-17}$**<br>（CSV 复算 $1.63\times 10^{-12}$） | 🔒 **封存不解锁**<br>归档 **`NEG-01 / NEG-03`**<br>（保留 $A>0$ 尺度律） |
| **`R008-EXP3`**<br>`DS-033` `UCI HAPT #341`<br>六轴 `50 Hz` 连续人体惯性 | 独立人类受试者 `participant`<br>`12 dev_eval`（`317` 块；`6 train` `167` 块）<br>`12 holdout_locked`（`24` 记录） | **成立**：均匀源 `2,080 B` 计费自适应 **$D_A=0.015625 < 0.017266 = D_F^*$（`+9.503%` 严格存活）**；嵌套 $(0.2,0,0.8)$ 坍缩为 `-1.43%` | `2,080 B` 真实 HAPT：对含 `60 ms` 块内前视的奇偶 Wiener（`0.00533`）计费自适应（`0.00780`）$G_3 = -46.34\%$（**`LCB99.375 = -63.19%`**，`0/12` 胜）；审计严格过去四抽头因果下精确 CSI 赢 **`+37.27%`**，但 **`10%` 误判仍坠至 `-107.09%`（`LCB95 = -121.03% < 0`）** | **EPI 外界 $1.04\times 10^{-17}$；九态矩阵 $2.17\times 10^{-19}$；全表 $7.11\times 10^{-15}$** | 🔒 **封存不解锁**<br>归档 **`NEG-05 / NEG-06`**<br>（锁定误判悬崖问题） |
| **`R008-EXP4`**<br>`DS-034` `SocioPatterns`<br>`Workplace` + `SFHH` + 封存 `HighSchool` | 物理场所部署（站内小时窗条件聚类；`n=3` 禁跨站解锁）<br>`Workplace 105` 窗 → `SFHH 22` 窗 | **成立**：`593` 窗 $R\subseteq C, R_{\mathrm{rev}}=R^\top, |F_{\mathrm{rev}}|=|F|$ **`0` 违规**；14 组修正 Fano 枚举与 $H(R)=0$ 反例全部吻合 | `1h, 512 B, p=0.20` 活跃合并 $L_5$：`Workplace` 单层 `B5`（`53.5 B`）`0.00292` 胜 `UEP` `0.01812`（`0/180` 胜 `B2`）；`SFHH` 超容量区 `UEP` `0.6990` 胜 `B5` `0.9302`（`-24.85%`），但对同摘要等保护 `B6`（`0.7492`）**`LCB99.375 = -0.00674 < 0`** | **整数计数与账本 $E_{\max}=0$；Bootstrap $E_{\max}=2.78\times 10^{-16}$** | 🔒 **封存不解锁**<br>（`n=3` 防火墙 + `NEG-07/08`） |

---

## 五、四项实验的法医级深度机制解剖

### 5.1 `R008-EXP1`：五个真实未见相机地点案例揭示“为什么 64-bit 随机草图打不过 5-bit 候选编号？”
阶段五法医审查员在内存中独立重建了全部 `428` 幅开发原图的 `1,296` 维特征与 `16` 个候选列表，将未见地点 `179` 幅物种图的草图失败精确拆解为两层：
1. **候选覆盖层（占 `38 / 179 = 21.23%`）**：例如地点 `50` 图像 `59eab970` 为训练集零样本的新物种 `insect=97`（任何冻结候选与冻结分类器均无法恢复）；地点 `18` 图像 `59c80416` 真值为 `dog=8`，训练库虽有 7 张 `dog`，但因夜间红外背景差异被排至第 `26` 位（$K=16$ 截断漏失，$K=32$ 才找回）。
2. **候选已覆盖却在草图选择与阈值阶段崩溃（占 `118 / 141 = 83.69%` 的已覆盖样本！）**：
   - 在 `141` 幅候选集已包含正确物种的未见地点图像中，`64-bit` 随机超平面草图仅选对并接受 `23` 幅，**选错却自信接受高达 `106` 幅**（弃权前覆盖内误选率高达 **`80.85%`**！）。
   - 例如地点 `11` 图像 `59c804d2`（真值 `deer=34` 位于候选第 2 位）：随机超平面汉明距离把第 3 位错误候选 `raccoon=3` 判为距离 `13`、真类 `deer` 判为 `16` 而误选；反观**仅需 `5 bit` 的 `Deployable_CandIndex_5bit`** 由发送端直接结合原图特征余弦、像素 MSE 与冻结分类器一致性打分，稳稳选中第 2 位 `deer`！又如地点 `115` 图像 `58678ca6`（真值 `rabbit=10`），草图误选 `rodent`、直接分类器误判 `coyote`，唯独 **`Classical_MicroROI_DCT_RS`** 传回 `24×24` 局部像素切片后正确识别 `rabbit` 并把全样本局部 MSE 从 `0.0356` 压至 `0.00257`。

### 5.2 `R008-EXP2`：人类群体偏好旋度平台的严格证明，以及为什么连续旋度排序输给三值零边界
- **有限总体无放回尺度律与跨大陆内生循环确证**：对个体无散度旋度残差 $Z_u = X^{(u)} - \Pi_G X^{(u)}$，法医审计在整数格与双精度下双重验证了无放回期望恒等式 $\mathbb{E}_{\mathrm{wor}}\|R_U\|_E^2 = \|\bar{Z}\|_E^2 + \frac{N-U}{U(N-1)}B_N$（误差 $1.78\times 10^{-15}$）。当把用户按完全互斥的子池配对求交叉内积（乃至审计新增的逐边有效共同评分人数重归一化检验 `A1`：欧洲 $\widehat{A}=3.248, \mathrm{LCB}_{99.375}=2.953$；东亚 $\widehat{A}=3.835, \mathrm{LCB}_{99.375}=3.599$），证明**真实人类因多维潜在审美/功能偏好异质性（文化景点 vs 海滩度假 vs 餐饮购物权重分化），在聚合至千人规模时依然维持恒定的非传递循环能量，绝不会像独立同分布噪声扰动那样按 $1/U$ 消散**。
- **为什么 `Hodge` 在三值查询上以 `0.044% vs 3.382%` 惨败，却在连续边际 MAE 上夺冠？**
  - 三值多数查询只关心每条边 $Y_{ij}$ 的**符号（正/零/负）**。在欧洲 $M=24$（`276` 条边）上：`Borda` 线性势排序只与真实群体多数发生平均 **`13.17` 条边的符号翻转**！`Borda_Plus_SignFlipExceptions_RS` 只花 `41.0 B` 传势函数加这 13 条翻转边，就能留出整包做 `RS(2,1)` 保护（无擦除条件错误率 `0.060%`，`20%` 擦除下 `0.276%`）；而 `Direct_TernaryCombinadic_RS` 对训练先验做模-3 差分加 `zlib` 后完整 `276` 条边仅需 **`24.07 B`**，启用 `RS(3,1)` 三重保护把失误率压到 `0.2^3 × 5.46% = 0.0437%`！
  - 反观 `Hodge` 按连续残差幅值 $|R_e|$ 降序传 `100` 条实数残差，占满单包 `112 B`（`RS(1,1)` 零校验冗余，`20%` 丢包直接回退先验），且大 $|R_e|$ 经常发生在强梯度边（加减残差根本不改变符号），反而漏修了跨零点的小边际翻转边！这一定量剖析彻底终结了“集中式聚合回传需要 Hodge 编码回答多数胜负查询”的幻想。

### 5.3 `R008-EXP3`：信息论存活证书如何撞上“块内多相插值”与“状态误判悬崖”
- **信息论里程碑（轨道 A）**：本实验首次在本仓库用真实 `<4sBBHII` 二进制包与逐字节扣费验证了第二层信道自适应的**不可推翻数学存在性**——在无记忆高熵功率源（$N_X = \frac{6}{\pi e}$）与非嵌套双链路上，任何无 CSI 固定编码器无论怎样设计多描述格点或分时随机化，其平均失真被 Ozarow/EPI 锁死在 $0.0172658$ 以上，而实扣 `16 B` 控制费 + `16 B` 包头的简单 2-bit/4-bit 自适应量化已达 $0.0156250$（`+9.503%`）。
- **物理传感器双墙（轨道 B + 阶段五法医因果剥离）**：
  - `50 Hz` 人体日常动作与姿态转换惯性信号能量高度集中于低频步态周期。若系统以 `27.3 s` 为块缓冲传输，固定奇偶抽样让每条链路只需编码一半时间步（`25 Hz` 步距 2 闭环 AR+KLT+Zstd），单收时用前后相邻帧 `±20 ms, ±60 ms` 对称四抽头 Wiener 插值即可将单收失真压至 `0.01898`（自适应单收需在同码率下硬编全部 `50 Hz` 步，失真 `0.03651` 反而高一倍！）。
  - 阶段五法医将奇偶插值改为**严格零前视因果滤波 `(t-1,t-3,t-5,t-7)`** 后，单收插值失真升至 `0.01342`（最佳因果固定包络 `0.01243`），**精确 CSI 自适应立即在 `12/12` 名受试者上兑现 `+37.27%` 正收益（`LCB99.375 = +32.14%`）**；但因双收模式的第二路依赖第一路闭环预测状态，一旦发生 `10%` 状态误判（预测双收但第一路丢包时第二路 `NMSE = 0.7588`），总体失真飙升至 `0.02574`（`-107.09%`）。这直接指明了下一阶段第二层唯一正确的破局点：**构造单路自包含、双路互补细化的抗误判优雅降级自适应码**。

### 5.4 `R008-EXP4`：为什么小场所 `53.5 B` 单层无敌，大场所商空间摘要立功但双层 UEP 未独立过关？
- 在 `Workplace`（`92` 节点，`12 B` 名单）中，单窗有向可达图的静态连通分量加少数类时间例外总共仅 **`53.47 B`**，`512 B`（`4 × 112 B` 净体）下 `B5` 用 `RS(4,1)` 四重复制把名单恢复率推至 `99.52%`、活跃风险压至 `0.00292`；强行拆成基层+细化层两个 RS 码只会降低基层保护度。
- 在 `SFHH Conference`（`403` 节点，`51 B` 名单即吃掉单包近半净体，每小时平均约 `40,697` 个活跃有序对）中，完整关系根本装不进 `512 B`（`B5` 仅 `6/22` 窗装完，名单恢复率跌至 `51.42%`）。此时发送**“静态分量标签 + 各分量精确例外计数摘要 + 按代价排序的 768 对渐进切片”**使接收端即便只收到摘要也能对高风险混合分量精确执行代价敏感判决（把活跃合并风险从 `0.9302` 砍到 `0.7492`［等保护 `B6`］和 `0.6990`［分层 `UEP`］）。但法医审计强制 `B6` 与 `UEP` 发送完全相同的细化片并精确枚举全部 $2^4=16$ 种擦除模式后，两者差距收敛至 `+0.01179`（`LCB99.375 = -0.00302`），证明核心功臣是**商空间密度摘要与渐进切片表示**，而非不等保护码率分配。

---

## 六、可复现配置与脱敏执行命令（仓库根目录相对路径）

```bash
# 0. 指定冻结 Python 3.10 环境与本地非版本控制原始数据根目录（仓库内零私有路径）
export PY310="/path/to/frozen_visual_py310/bin/python"
export LOCAL_DATA_DIR="/path/to/local_non_versioned_state"
export PYTHONDONTWRITEBYTECODE=1

# 1. 重建并核验 R008 五套全新外部公开数据源（DS-030..DS-034）的物理零交集划分与证书
"$PY310" -B rounds/R008/scripts/prepare_r008_splits.py \
  --local-dir "$LOCAL_DATA_DIR" \
  --round-dir rounds/R008

# 2. 运行 R008 四项纯多核 CPU 终审实验（0.000 GPUh，全程不触碰 holdout_locked）
(cd rounds/R008/exp1_cct_ood_sketch_vs_roi && \
  "$PY310" -B -W error scripts/run_exp1.py --local-dir "$LOCAL_DATA_DIR" --workers 5)

(cd rounds/R008/exp2_hodge_curl_scaling_vs_55b && \
  "$PY310" -B scripts/run_exp2.py --local-dir "$LOCAL_DATA_DIR" --workers 20)

(cd rounds/R008/exp3_dual_link_epi_hapt && \
  "$PY310" -B scripts/run_exp3.py --local-dir "$LOCAL_DATA_DIR" --jobs 32)

(cd rounds/R008/exp4_temporal_reachability_quotient && \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY310" -B scripts/run_exp4.py --local-dir "$LOCAL_DATA_DIR" --jobs 6)

# 3. 从四个实验的 CSV/JSON 结果重绘出版级四联诊断总图（PNG 300 DPI + 矢量 PDF）
"$PY310" -B rounds/R008/scripts/plot_r008_summary.py --round-dir rounds/R008
```
