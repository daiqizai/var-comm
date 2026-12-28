# 第七轮（第二周期第三轮：推翻常见直觉与严格反例专场）一页中文组会摘要：不变可靠子信道的双重语义反转与部分查询地址税的截止期边界

- **轮次与主题**：第 7 轮（第二周期第 3 轮 —— 专门推翻常见直觉，寻找严格有限反例、异常相变与真实分布边界）
- **预注册锁定与收官代码锚点**：分支 `explore/semcom-scientific-loop-20261227`（阶段 4 运行前硬锁定提交 `7ec763e8a4447985114f870ff1a6aaebb44fafa9`；`EXP-R7-02` 在零结果产出前提下修复 $M=4096$ 独立乘积控制集显存分块补丁 `157919198ed4cc7fbca6ea255c9cf33915b70f1e`；阶段 5 独立核验 `20/20` 项 SHA-256 指纹匹配、现存三份 CSV 共 `222,387` 个数据单元格重建零字节差异、零留出集访问）
- **核心产物路径**：
  - 盲态提案（4 间物理隔离盲室，12 项精确有限枚举反例共 `4,675` 行，`cmd_exec=0`）：`rounds/round7/proposals/R7_{A_sender_counterexamples,B_receiver_counterexamples,C_channel_counterexamples,D_nonimage_counterexamples}.md`
  - 跨七轮 89 项提案去重与 11 篇全文 PDF 文献矩阵：`rounds/round7/literature/R7_dedup_and_literature_matrix.md`
  - 阶段 3 匿名盲审（`1,910` 行，解析证明淘汰 `#1/#2/#3/#4`）：`rounds/round7/reviews/R7_adversarial_review.md`
  - 阶段 4 事前锁定协议与四数据集零交集证书：`rounds/round7/protocols/R7_S4_PREREGISTERED_PROTOCOL.md`、`rounds/round7/audits/R7_split_verification_report.json`
  - 阶段 4 实测产物：`rounds/round7/experiments/EXP-R7-01/{summary_dev.json,per_source_metrics_dev.csv,frozen_dev_params.json}`、`rounds/round7/experiments/EXP-R7-02/{summary_dev.json,per_source_metrics_dev.csv,per_source_metrics_zinc25k_dev.csv,frozen_dev_params.json}`
  - 阶段 5 独立只读法医审计（`829` 行，复算 `262,144` 联合码本、`700,075` 查询四划分、`8,386,560` 粗中心对与 `222,387` 个 CSV 单元）：`rounds/round7/confirmation/R7_S5_independent_audit_dev.md`
  - 最有解释力的机制诊断图：`rounds/round7/reports/fig_r7_diagnostic_mechanism.pdf`（及 `300 DPI` 位图 `rounds/round7/reports/fig_r7_diagnostic_mechanism.png`）

---

## 一、组会核心五问与科学故事诊断（遵循科学故事证据边界准则）

### 最强故事
第七轮聚焦推翻语义通信中两条广泛流行的工程直觉：① 2025–2026 年多篇语义不等差错保护（`SemCom-UEP`）论文默认“应按特征独立语义重要性贪心匹配最可靠子信道，且未变化的子信道无需更改承载语义”；② 第五轮经验直觉默认“极低预算下花大半比特传任务查询地址必败于无反馈向量量化”。在有限码本全枚举与真实非图像数据上，**两项严格反例均被正面证实存在，但同时被预注册机制对照锁定了严苛的现实存活边界**：在 `EXP-R7-01`（`UCI Adult #2`，`8,493` 个去重人口档案，穷举全部 `262,144` 个三比特联合码本）中，尽管可靠第 1 比特误码率 $q_1=0.025$ 恒定不变、仅弱子信道 $q_2=q_3=p\in\{0.10,0.25,0.40\}$ 退化，**全部并列最优码本（`16/16/128` 个，三态交集为空）均强制第 1 比特经历“纯稀有高代价事件 $B$（`010101`）$\to$ 跨属性联合划分（`001010`）$\to$ 纯常见主属性二分（`001111`）”两次语义质变**，取得 $V_{\mathrm{adapt}} = +1.79\text{ pp}$ 与冻结第 1 比特净损失 $V_{\mathrm{freeze1}} = +1.07\text{ pp}$（Bootstrap `10,000/10,000` 次为正）；然而该均值收益依赖“让 `85.26%` 常见样本轻微受损（`-1.84 ~ -6.54 pp`）换取 `14.74%` 稀有样本大幅获益（`+23.8 ~ +39.9 pp`）”的极端偏态再分配（触发预注册 `cap=100` 截断符号翻转熔断 $p=1.00$），且发送端仅出现 `5%` 稀有属性观测翻转即令第 1 比特自适应收益坍缩 **`93.4%`**（`+1.10 -> +0.072 pp`）。在 `EXP-R7-02`（分子图 12 项子结构问答）中，付出 `66.7%` 预算传不完整查询地址的 `2+1` 方案在模块化强相关的 `MoleculeNet ESOL`（总相关 $TC=5.13\text{ bits}$，`85` 个不相交骨架）上大胜渐进无反馈 `0+3` 与 `1+2` 达 **`+4.95 pp`**（$p=7.79\times 10^{-12}$，`0+3` 拉格朗日对偶认证间隙精确为 `0`），但在化学多样性更高的 `ZINC-25k`（$TC=1.64\text{ bits}$，`5,000` 个不相交骨架）上跌至 **`+1.06 pp < +2.00 pp`** 预注册门槛，且一旦取消对 `0+3` 单方面施加的首时隙渐进截断税（$q_{\mathrm{cut}}=0$，对齐第 3 时隙解码截止期），无约束 `0+3` 在 `ZINC-25k` 上立刻以 **`18.22% < 19.88%`（`-1.66 pp`）** 反超 `2+1`。阶段 5 独立审计正式签发 **`0/2` 解封授权**，本轮四份预锚定留出集全部维持 **`100% PERMANENTLY_SEALED`**。

### 这个故事为什么成立
- **关键矛盾**：可加性语义重要性排序（如 `arXiv:2604.00595` 式 20–22、`TONIC` 式 13）忽略了稀有高代价事实在弱信道误码率跨过其先验率 $\pi$ 时的后验坍缩悬崖 $\min\{\pi, e\}$；而主动查询与单向编码的优劣在等联合熵下仍无法仅凭 $H(X)$ 判定。
- **改变判断的证据**：
  1. **阶段 3 盲审四项解析封顶证明**：严格证明 `#1` 可恢复错误质量反转贡献上界 $\le 1.25\rho\text{ pp}$、`#2` 完美感知离散原子代价随状态数按 $\le \frac{1}{2M}$ 衰减、`#3` 过信道互信息逆序模型在 `2-bit`（`64` 码）与 `3-bit`（`512` 码）下信道自适应收益恒为 **$V_{\mathrm{adapt}} = 0$**（剥离出训练代理损失失配与信道自适应的本质区别）、`#4` 真实接收端侧信息诱发发送端自适应的全局紧上界恰为 **$\frac{1}{60} \approx 1.67\text{ pp}$**；同时独立构造出**等联合熵（$H=3\text{ bits}$）双向反例定理**（模块化 `Source Alpha` 上 `2+1` 胜 `+10.00 pp`，全局主干+单点异常 `Source Beta` 上 `0+3` 反胜 `-1.35 pp`）。
  2. **阶段 4 与阶段 5 双重精确认证**：独立审计用有理数与整数多项式递推验证理想反例 $V_{\mathrm{adapt}}=119/6000$、$V_{\mathrm{freeze1}}=2509/144000$，将 `ESOL` 无反馈 `0+3` 拉格朗日对偶下界收紧至精确零间隙 $R_0^\star = \frac{2873}{24\times 669} = 0.178936223$，并用 $3^{12}=531,441$ 三进制符号向量联合分支定界独立确认 `e=0.10` 下四组 `2+1` 划分确为全部 `700,075` 种划分的全局最优解。
- **对领域的意义**：推翻“子信道不变则其最优语义不变”与“联合熵决定主动查询价值”两项直觉，同时确立**多数子群帕累托退化审计**、**前端观测误差悬崖审计**与**等截止期解码对齐（$q_{\mathrm{cut}}=0$）**三项硬核方法学标尺。

### 故事主线
1. **原有判断**：固定最可靠子信道 $q_1=0.025$ 的比特应恒定保护独立价值最高的属性；而支付 `66.7%` 反向地址税在真实强相关结构数据上要么恒败于无反馈向量量化（如第五轮 `SVHN`），要么普适占优。
2. **意外现象**：`UCI Adult #2` 自然分布下 $q_1$ 的全部最优布尔谓词随弱信道退化连续翻转两次（`59.9%` 的总自适应收益来自改变从未变化的第 1 比特！），但截断符号翻转 $p=1.00$；分子图 `2+1` 在 `ESOL` 大胜 `+4.95 pp`，换到 `ZINC-25k` 却缩水近五倍至 `+1.06 pp`。
3. **竞争解释**：`EXP-R7-01` 中是“全群体普适改善”还是“多数群体补贴少数高权重群体且高度畏惧前端观测噪声”？`EXP-R7-02` 中是“分子图普遍适合高地址税查询”还是“模块化块相关 + 单向方案被迫承担首时隙早截止税的联合产物”？
4. **判别证据**：见 `fig_r7_diagnostic_mechanism.pdf` 四联实测诊断图（子群分项损失、$\epsilon\in[0,10\%]$ 观测翻转悬崖、$TC:5.13\to 1.64\text{ bits}$ 骨架多样性对比与 $q_{\mathrm{cut}}=0$ 等截止期反转曲线直接给出定论）。
5. **适用边界与下一步决策**：遵守预注册铁律，`0/2` 解封留出集；第八轮（第二周期第四轮）围绕这批幸存机制的真实软后验期望编码、等截止期公平对决、最强静态比特重分配+擦除码基线及全新非图像临床/科学波形模态展开终极挑战，并汇总产出第二周期（第 5–8 轮）导师比较总报告。

---

## 二、证据地图、主表复算与阶段 5 法医审计发现

| 候选 / 实验 ID | 物理独立源规模（开发集 / 封存留出集） | 核心对决指标（`1行 CSV = 1个唯一档案或分子骨架簇`） | 独立复算均值与 `B=10,000` 95% CI | 100 位精度加权符号翻转精确单侧 $p$ | 判废原因与最终处置 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `#1 / #2 / #3 / #4` | 阶段 3 匿名盲审纯解析上界证明 | 可恢复质量反转 `<=1.25rho pp` / 离散感知代价 `<=1/(2M)` / 多比特 `V_adapt=0` / 侧信息紧上界 `1/60` | 全部给出闭合反证或紧上界 | 不适用（阶段 3 拦截） | **阶段 3 解析淘汰**（效应上界微弱或将代理损失失配误认为信道自适应） |
| **`EXP-R7-01`**（`UCI Adult #2` + `Dry Bean #602` 不变可靠位双重语义反转） | `Adult`：`train=25,481`、`val=8,493`（留出 `8,494` 封存）；`Dry Bean`：`train=8,126`、`val=2,708`（留出 `2,709` 封存） | 全 `262,144` 码本 $V_{\mathrm{adapt}}$ 与冻结第 1 比特 $V_{\mathrm{freeze1}}$（`q1=0.025` 固定，`p={0.10,0.25,0.40}`） | `Adult`：**`+1.79 pp`**（`[+1.48, +2.12]`）、$V_{\mathrm{freeze1}}=$ **`+1.07 pp`**（`[+0.77, +1.39]`）；`Dry Bean`：`+0.72 pp` / `+0.78 pp` | `Adult` 封顶符号翻转 **`1.00`**（等权训练码本 $2.86\times 10^{-924}$）；`Dry Bean` $5.04\times 10^{-57}$ | **阶段 4 第一阶段熔断归档**：`85.26%` `B=0` 轻微受损 vs `14.74%` `B=1` 大幅获益令 `cap=100` 方向检验失败，且 `5%` 观测噪声下 $V_{\mathrm{freeze1}}$ 暴跌 `93.4%` |
| **`EXP-R7-02`**（`MoleculeNet ESOL` + `ZINC-25k` 骨架隔离 `66.7%` 部分地址税） | `ESOL`：`78` 训练骨架、`85` 验证骨架（留出 `86` 骨架封存）；`ZINC-25k`：`7,170` 训练、`5,000` 验证骨架（留出 `5,000` 骨架封存） | `2+1` 最优四划分摘要对决 $\min(R_{0+3}, R_{1+2})$ 骨架等权风险差 $\Delta_{\mathrm{addr}}$（附打乱地址恶化） | `ESOL Nat12`：**`+4.95 pp`**（`[+3.74, +6.18]`，打乱恶化 `+21.07 pp`）；`ZINC25k Nat12`：**`+1.06 pp`**（`[+0.88, +1.24]`，打乱恶化 `+21.25 pp`） | `ESOL`：$7.79\times 10^{-12}$；`ZINC25k`：$5.74\times 10^{-12}$ | **阶段 4 否证归档**：`ZINC-25k` 效应 `+1.06 pp`（95% CI 上界 `1.24 pp`）未达 `+2.00 pp` 预注册门槛，且 $q_{\mathrm{cut}}=0$ 等截止期下 `0+3` 反超 `-1.66 pp` |

### 薄弱点与阶段 5 独立审计新捕获的严格方法学发现（`R7-F01..F05`，将在第八轮彻底闭环）
1. **三项可独立归档的组合优化数学反例（`R7-F01..F03`）**：阶段 5 独立审计在复算中给出了三项漂亮反例：① **组内到达最优码字排列不等于共同擦除回退最优（`R7-F01`）**：仅交换 `1+2` 中 `v1` 的第 0、1 行（到达风险完全不变），即可将 `ESOL` 与 `ZINC` 的 `1+2` 训练风险进一步压低 `0.045 pp` 与 `0.031 pp`；② **高擦除率下组内独立二中位数不等于联合到达—擦除最优中心（`R7-F02`）**：主擦除率 $e=0.10$ 的四组 `2+1` 解经独立 $3^{12}$ 分支定界确认为精确全局最优，但在扫描点 $e=0.90$ 上牺牲少量到达性能可换取更低总风险（`0.239263 < 0.239973`）；③ **仿射线性 XOR 回答极性优化（`R7-F03`）**可再降 `0.06–0.12 pp`。
2. **确认入口与序列化一致性改进（`R7-F04..F05`）**：① `run_exp_r7_02.py` 确认分支写成了逐骨架取 $\min(R_{0,i}, R_{1,i})$ 而非开发集整体最优协议比较 $\min(\bar R_0, \bar R_1)-\bar R_2$（在 `ZINC` 上会造成 `+1.06 pp -> -0.56 pp` 估计量漂移，`R7-F05`）；② `EXP-R7-01` 漏落盘辅助 `Dry Bean` CSV、12 位小数 CSV 截断在整数乘 `1000` 上取整边界产生 `2/4726` 权重微差（`R7-F04`），且原子消费锁应在首次哈希留出清单前创建并检查全工作树 `git status`。第八轮将在 `r8_exact_stats.py` 中对开发与确认调用**同一估计量函数**、保存精确有理数/双精度十六进制字段并将原子锁置于留出集任何读取之前。

---

## 三、数据覆盖范围、6 GPU 小时滚动复盘、复现命令与第八轮在跑任务

- **数据覆盖与封存台账**：本轮新增覆盖美国人口普查去重档案（`UCI Adult #2`，披露无户号 `SERIALNO` 限制）、农业干豆 16 维物理形态（`UCI Dry Bean #602`）及两套化学分子图（`MoleculeNet ESOL` 与 `ZINC-25k`，内部 Bemis–Murcko 骨架零交集、跨集 WL 分子图零重合，如实披露跨集共享 72 个通用化学环骨架标识）。截至第七轮收官，跨七轮共 19 份外部 `*_confirm_holdout.json` 中除第三轮唯一一次消费的 `uci_optdigits80_confirm_holdout.json` 外，**其余 18 份留出集全部保持 `100% SEALED_NOT_RUN`**。
- **6.0 GPU 小时滚动算力复盘（严格计入调试耗时）**：本轮 `EXP-R7-01` 纯 CPU 运行 `59m22s`（`0.00` GPU 内核小时），`EXP-R7-02` 首次 $M=4096$ OOM 调试运行 `1h20m06s`（计 `1.335` GPU 小时）+ 修复分块后完整运行 `30m54s`（`0.515` GPU 小时），本轮合计计入 **`1.850` GPU 小时**。第一窗口累计消耗 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**，完全足以支撑第八轮轻量化精确实验并在累计满 6.0 GPU 小时处无缝衔接下一窗口复盘），根分区 `/` 新增占用 `0 MB`。
- **精确复现命令（工作树根目录相对路径）**：
  ```bash
  $PY scripts/prepare_and_verify_r7_datasets.py
  $PY experiments/exp_r7_01_reliable_bit_semantic_reversal/run_exp_r7_01.py --mode dev
  CUDA_VISIBLE_DEVICES=1 $PY -u experiments/exp_r7_02_molecular_partial_address_tax/run_exp_r7_02.py --mode dev --device cuda:0
  $PY scripts/plot_r7_diagnostic_figure.py
  ```
- **下轮（第八轮 —— 第二周期第四轮：集中挑战幸存机制、审计强基线与生成第 5–8 轮累计导师总报告）已入队并并行执行的任务**：
  1. `R8-A..D-PROPOSE`：4 间全新物理隔离盲室（`R8_A` 软后验期望量化对决观测误差悬崖与多数子群帕累托退化、`R8_B` 等截止期公平对齐下主动查询对决无反馈全局矢量量化与选择性弃权、`R8_C` 信道自适应对决“自由静态比特重分配+静态不等保护/擦除码”终极基线、`R8_D` 全新非图像模态临床生理波形/结构化守恒表格/几何拓扑硬核压力测试）；
  2. `R8-S2..S6` & `R8-SUPERVISOR-REPORT`：完成第八轮查重检索、匿名盲审、事前 Git 锁定实测、独立法医审计，以及总指令第七节规定的**第二周期累计四轮导师比较报告 `rounds/round8/reports/R5_TO_R8_SUPERVISOR_REPORT_zh.md`**（提炼三分钟可讲透的科学问题、最强质疑与决定去留的判别实验）。

---

## 四、本轮文献检索与公开数据源完整 URL 清单（`literature-search-arxiv` / `openalex` 合规披露）

- **全文 PDF 精读与经典先例核查论文 URL**：
  1. Zhan et al. (2026-04): https://arxiv.org/abs/2604.00595
  2. Liu & Wang, *TONIC* (2026-05): https://arxiv.org/abs/2605.21553
  3. Zhang et al., *TokCom-UEP* (2025-11): https://arxiv.org/abs/2511.22859
  4. Roque et al., *RSGP* (2026-11): https://arxiv.org/abs/2611.21238
  5. McDowell, Panebianco, Chakraborty & Sun, *Significance-Driven SemCom* (2026-08): https://arxiv.org/abs/2608.28441
  6. Zheng, Deng, Lin & Fang, *VDIB-JSCC* (2026-10): https://arxiv.org/abs/2610.16328
  7. Khosravirad, Alkhateeb & van de Voorde, *Generative Decompression* (2026-02): https://arxiv.org/abs/2602.03505
  8. Wei, Mary & Dupraz, *Indirect Wyner-Ziv* (2025-07): https://arxiv.org/abs/2507.17432
  9. Nguyen, Nguyen & Bose, *Universal RDC* (2025-04): https://arxiv.org/abs/2504.09932
  10. Fang, Mota, Lu, Zhang & Hong, *RDPC Tradeoff* (IEEE TSP 2024): https://arxiv.org/abs/2312.14792
  11. Mussmann et al., *Active Learning with EER*: https://arxiv.org/abs/2211.09283
  12. Farvardin & Vaishampayan, *COSQ* (IEEE TIT 1987 / 1990): https://doi.org/10.1109/tit.1987.1057373 ; https://doi.org/10.1109/18.340455
  13. Irving & Tsitsiklis, *Decentralized Detection Thresholds* (IEEE TAC 1994): https://doi.org/10.1109/9.286264
  14. Feder & Merhav (IEEE TIT 1994/1999): https://doi.org/10.1109/18.746849 ; https://doi.org/10.1109/18.959272
  15. Saldi, Linder & Yüksel (IEEE TIT 2015): https://doi.org/10.1109/tit.2015.2455495
  16. 其他阶段 2 核对预印本：https://arxiv.org/abs/2612.20446 、https://arxiv.org/abs/2611.36793 、https://arxiv.org/abs/2611.20399 、https://arxiv.org/abs/2610.29299 、https://arxiv.org/abs/2607.15111 、https://arxiv.org/abs/2606.26844 、https://arxiv.org/abs/2512.12758 、https://arxiv.org/abs/2511.07826 、https://arxiv.org/abs/2505.00567 、https://arxiv.org/abs/2504.13191 、https://arxiv.org/abs/2504.09025
- **本轮实测与核查公开数据源官方 URL**：
  - `UCI Adult #2` (CC-BY-4.0, U.S. Census CPS extract): https://archive.ics.uci.edu/dataset/2/adult
  - `UCI Dry Bean #602` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
  - `MoleculeNet ESOL` (Delaney 2004): https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv
  - `ZINC250k Clean Drug-Like Molecules`: https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv
  - 阶段 2 备选公开源：`Palmer Penguins` ( https://allisonhorst.github.io/palmerpenguins/reference/penguins_raw.html )、`UCI Wine Quality #186` ( https://archive.ics.uci.edu/dataset/186/wine+quality )、`UCI Letter Recognition #59` ( https://archive.ics.uci.edu/dataset/59/letter+recognition )。
