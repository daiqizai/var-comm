# 第六轮（第二周期第二轮：跨学科机制迁移）一页中文组会摘要：当理论相变遭遇跨传感器比特重分配与因果前缀前置

- **轮次与主题**：第 6 轮（第二周期第 2 轮 —— 从经济学团队理论、频率覆盖统计、组合环空间与序贯决策理论向非图像语义通信迁移机制）
- **预注册锁定与收官代码锚点**：分支 `explore/semcom-scientific-loop-20261227`（阶段 4 运行前硬锁定提交 `96624c28e0473d41e598037ef6fba7b823d25003`，独立核验 `6/6` 份预注册文件 `0` 字节偏差、`14/14` 项 SHA-256 指纹全匹配）
- **核心产物路径**：
  - 盲态提案（4 间物理隔离盲室，`3,861` 行，`shell_exec=0`）：`rounds/round6/proposals/R6_{A_cross_domain_sender,B_cross_domain_receiver,C_cross_domain_channel,D_cross_domain_modality}_proposals.md`
  - 跨六轮去重与 8 篇全文 PDF 文献矩阵：`rounds/round6/literature/R6_dedup_and_literature_matrix.md`
  - 阶段 3 匿名盲审（`2,379` 行，解析淘汰 `#2/#3/#4/#6`）：`rounds/round6/reviews/R6_adversarial_review.md`
  - 阶段 4 事前锁定协议与数据证书：`rounds/round6/protocols/R6_S4_PREREGISTERED_PROTOCOL.md`、`rounds/round6/audits/R6_split_verification_report.json`
  - 阶段 4 实测产物：`rounds/round6/experiments/EXP-R6-01/{summary_dev.json,per_source_metrics_dev.csv,frozen_dev_params.json}`、`rounds/round6/experiments/EXP-R6-02/{summary_dev.json,per_source_metrics_dev.csv,frozen_dev_params.json}`
  - 阶段 5 独立只读法医审计（`757` 行，复算 `13,616` 个 CSV 数据单元格与 `4,247,991` 组编码三元组）：`rounds/round6/confirmation/R6_S5_independent_audit_dev.md`
  - 最有解释力的机制诊断图：`rounds/round6/reports/fig_r6_diagnostic_mechanism.pdf`（及 `300 DPI` 位图 `rounds/round6/reports/fig_r6_diagnostic_mechanism.png`）

---

## 一、组会核心五问与科学故事诊断（遵循科学故事证据边界准则）

### 最强故事
第六轮从通信之外的四个数学分支迁移了 13 项机制，试图在非图像物理生物测量与因果流式语音上找到“一阶与全部两两二阶信道统计量相同、但三阶联合到达结构或未知信道记忆持续性迫使 AI 改变决策”的新现象。两个数学机制在局部受限条件下均真实重现：在三传感器团队测量（`EXP-R6-01`，`UCI Abalone #1`）中，冻结 `(1,2,2)` 比特划分时，三阶奇偶到达相关性 $s$ 确实迫使主传感器 1-bit 码本从折叠划分 `[0,1,1,0,0,1]` 重组为连续划分 `[0,0,0,1,1,1]`（验证集均方误差改善 `+0.0162`）；在因果流式语音停时（`EXP-R6-02`，`Speech Commands Full v0.02`）中，马氏记忆信道确实诱发了 `11.79%` 的严格置信度反单调反转。然而，**一旦放开等总比特下的全局结构自由度，两项跨学科精巧机制双双被更基本的信源侧资源分配规律消解**：在鲍鱼三传感器上，辅助物理传感器并非理想错位无噪划分而是带噪代理，将 `1 bit` 从高噪全重移至直接壳长测量的固定 `(2,2,1)` 方案（`MSE = 0.6228`）反超 `(1,2,2)` 三阶自适应达 **`-0.0355`**，全分配自适应残差仅剩 **`+0.0053 < 0.010`**；在流式语音上，因果前置分配 `(2,3,1)` 已将 `5/6` 比特压入前 `0.67 s` 词干，使“末段完全复制中段、零新增音频”的纯重传对照拿走了总收益（`+0.484 pp`）的 **`97.2%`（`+0.471 pp`）**，真实末段语音创新净贡献仅剩 **`+0.014 pp < +0.100 pp`**。两项实验均在开发集触发预注册生死红线，`0/2` 晋级，两份外部留出集（`836` 只鲍鱼个体与 `106` 名零历史暴露说话人）保持 **`100% SEALED_NOT_RUN`**。

### 这个故事为什么成立
- **关键矛盾**：小模型定理常固定各节点或各时隙的比特分配来证明高阶信道统计量（三阶到达相关性 $s$、马氏擦除持续性 $\rho_Z$）能改变编码划分或停时阈值；但真实信源同时拥有**跨传感器/跨时隙重新分配同一总比特预算**的自由度。
- **改变判断的证据**：
  1. **阶段 3 盲审四项解析击穿**：证明 `#2`（`FAB` 逐真值覆盖）在纯擦除信道上精确退化为 Bunte–Lapidoth 2014 列表大小控制与 Sadinle–Lei–Wasserman 2016 分类集值规则；证明 `#3`（整数表二部图破环）不存在能同时打断全部八元环的单字节模 `256` 线性校验，而无地址随机 $\mathbb F_{251}$ 校验在 `8 bit` 即达 `99.602%` 满秩恢复；证明 `#4`（最大瓶颈拓扑环）被无地址 3 包重复发送预共享树关系 $F(s)=3.4[1-(1-s)^3]$ 在全体 $s\in(0,1]$ 上一致严格支配（判别式 `-10.08 < 0`）；证明 `#6`（汉明球交集上包络）违反 `7,261 > 2^{12}=4,096` 容量上界且被缩短扩展汉明码压至超额风险 `<= 0.002784`。
  2. **阶段 4 全空间穷举与因果前缀剥离**：`EXP-R6-01` 穷举全部 `21` 种 5-bit 分配下逾四百万组受限增长串编码三元组并立即触发第一阶段熔断；`EXP-R6-02` 通过 `wav[:10666]` 末段零新音频对照直接剥离出“擦除备份重传（`97.2%`）”与“等待末段新语音证据（`2.8%`）”。
- **对领域的意义**：在宣称高阶多链路相关性或信道记忆改变语义决策前，必须先扣除**等总比特跨节点/跨时刻静态重分配**与**零新语义纯重传备份**两道基准。

### 故事主线
1. **原有判断**：一阶与二阶边缘完全相同的三链路三阶到达结构 $s$（理论增益 $1/24\approx 0.0417$）及未知马氏持续性 $\rho\in\{0.1,0.9\}$ 应在真实多传感器测量与流式语音停时中产生显著自适应净收益。
2. **意外现象**：`EXP-R6-01` 冻结 `(1,2,2)` 时主码确实发生折叠→连续重组，但对决全局固定 `(2,2,1)` 时净收益跌至 `-0.0355`；`EXP-R6-02` 虽出现 `11.79%` 置信度反转且连续 4 个时间代价点超过 `+0.50 pp`，但十点均值仅 `+0.484 pp`（`p = 0.663`）且无末段新音频时仍有 `+0.471 pp`。
3. **竞争解释**：**解释甲**为三阶到达与信道记忆主导语义表征与语义信息采集；**解释乙**为物理传感器信噪比异质性使静态比特向主传感器集中占优，且因果编码前置后等待下一时隙实质退化为对早期已提取语义的擦除重传。
4. **判别证据**：见下图 `fig_r6_diagnostic_mechanism.pdf` 四联实测对比与阶段 5 独立复算表（解释乙获决定性支持）。
5. **适用边界与下一步决策**：两项候选全部归档淘汰；第七轮切换至**推翻常见直觉的严格有限反例专场**，并在单源集中观测、并行异质子信道及有限后验可恢复错误质量上先行排除比特重分配退化。

---

## 二、证据地图、主表复算与阶段 5 法医审计发现

| 候选 / 实验 ID | 物理独立源规模（开发集 / 封存留出集） | 核心对决指标（`1行 CSV = 1个物理独立源`） | 独立复算均值与 `B=10,000` 95% CI | 100 位精度加权符号翻转精确单侧 $p$ | 判废原因与最终处置 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `#2 / #3 / #4 / #6` | 阶段 3 纯解析证明（零算力消耗） | 列表覆盖等价 / $\mathbb F_{251}$ 随机校验 / 无地址三次重复 / 汉明码风险上界 | 解析严格占优或违反 $2^{12}$ 容量界 | 不适用（阶段 3 拦截） | **阶段 3 解析淘汰**（更简经典机制或无地址编码在全区间占优） |
| **`EXP-R6-01`**（`UCI Abalone #1` 三传感器三阶依赖） | 开发集 `train=2,506` + `val=835` 只个体；留出集 `836` 只（`9c99d59d...`，未触碰） | `MainAdapt(1,2,2)` 对决全局最优固定 `BestFixed(2,2,1)` 均方误差差（附 `FullAdapt` 残差） | 主对决 **`-0.0355`**（`[-0.0533, -0.0188]`）；全适应残差 **`+0.0053`**（`[+0.0009, +0.0094]`） | `0.999999909`（`log10 p = -3.97e-8`） | **阶段 4 第一阶段熔断归档**：跨传感器重分配 `(2,2,1)` 压倒 `(1,2,2)` 码本重组，全适应残差 `< 0.010` 红线 |
| **`EXP-R6-02`**（`Speech Commands` 因果前缀马氏停时） | 开发集 `train=1,663` + `val=211` 名说话人（`765` 条录音）；留出集 `106` 人（`f20fd73d...`，未触碰） | 因果历史停时对决最强记忆盲方案（`1,792` 项）十代价点说话人等权风险改善及末段净贡献 $G_{\mathrm{tail}}$ | 总改善 **`+0.484 pp`**（`[-0.81, +1.79] pp`）；纯前缀重传 **`+0.471 pp`**；$G_{\mathrm{tail}}=$ **`+0.014 pp`** | `0.662817217`（`log10 p = -0.1786`） | **阶段 4 否证归档**：总改善 `< +0.50 pp`、置信区间跨零，且 `97.2%` 收益来自前 `0.67 s` 擦除备份（$G_{\mathrm{tail}} < +0.10 pp$，早可分负对照 `right/left` 亦有 `+0.529 pp`） |

### 薄弱点与适用边界（含阶段 5 独立审计披露的工程改进项）
1. **第六轮已闭环项**：阶段 5 独立审计确认第六轮**事前 Git 提交锚定（`96624c28e`）零字节差异**、**`14/14` 项 SHA-256 全匹配**、**`EXP-R6-01` 的 `9,185` 个 CSV 单元格字节级一致**、**`EXP-R6-02` 的 `4,431` 个 CSV 单元格误差 `<= 1e-12`**，且零留出清单访问。
2. **审计新捕获的工程改进项（`F6-01..08`，将在第七轮前置根治）**：① 确认入口须在校验 `holdout_eligible`、40 位完整 Git 提交哈希及跟踪态冻结包**之前**禁止对留出清单做任何文件哈希读取（`F6-01/04`）；② 冻结包须完整序列化分类器参数/查表实现 100% 纯前向冻结推理，禁止在确认入口重拟合开发训练集（`F6-02/03`）；③ 协议文本中的组合计数（如 `b_0>=0, b_1,b_2>=1` 的 `960` 项 vs `b_0>=1` 的 `640` 项，`F6-05`）、有理数/容差平局决胜（`F6-06`）与逐样本 CSV 对照列完整性将在第七轮达到字面零偏差；④ `UCI Abalone` 无原始采集批次编号的外部局限已在 `DATASETS.csv` 如实登记。

---

## 三、数据覆盖范围、资源消耗、复现命令与第七轮已启动任务

- **数据覆盖与未覆盖范围**：已覆盖非图像生物物理三路测量（`UCI Abalone #1`）与字节级去重、历史说话人净化的因果语音前缀（`Speech Commands Full v0.02`）；未覆盖无噪错位传感器阵列与长时程缓变语义流。截至第六轮收官，除第三轮唯一一次消费的 `uci_optdigits80_confirm_holdout.json` 外，**跨六轮其余 14 份外部 `*_confirm_holdout.json` 全部保持 `100% SEALED_NOT_RUN`**。
- **实际资源消耗**：`EXP-R6-01` 单卡穷举耗时 `1.99 s`（`0.0006` GPU 小时），`EXP-R6-02` 纯 CPU 运行 `3m34s`；本轮总计仅消耗 **`0.001` GPU 小时**。6.0 GPU 小时滚动窗口累计消耗 **`3.211 / 6.00` GPU 小时**（剩余 **`2.789` GPU 小时**），根分区 `/` 新增占用 `0 MB`。
- **精确复现命令（工作树根目录相对路径）**：
  ```bash
  $PY scripts/prepare_and_verify_r6_datasets.py
  CUDA_VISIBLE_DEVICES=1 $PY experiments/exp_r6_01_abalone_third_order_teams/run_exp_r6_01.py --mode dev
  $PY experiments/exp_r6_02_speech_markov_stopping/run_exp_r6_02.py --mode dev
  $PY scripts/plot_r6_diagnostic_figure.py
  ```
- **下轮（第七轮 —— 第二周期第三轮：推翻常见直觉、寻找严格反例与异常专场）正在执行的任务**：
  1. `R7-A..D-PROPOSE`：4 间物理隔离盲室（`R7_A` 发送端反例、`R7_B` 接收端反例、`R7_C` 信道相变反例、`R7_D` 非图像模态反例）**已全部交卷（共 12 项精确有限枚举反例、`4,675` 行，全部核验 `cmd_exec = 0`）**；
  2. `R7-S2-DEDUP-LIT-DATA`：**正在并行执行**跨七轮全历史查重（已拦截与 `EXP-R1-03`/`EXP-R6-02`/经典分散检测同构项）、`arXiv`/`OpenAlex` 近两年及经典文献核查，以及新外部公开非图像数据集（如 `UCI Dry Bean #602`、`MoleculeNet ESOL` 分子图等）获取与零交集划分。

---

## 四、本轮文献检索与公开数据源完整 URL 清单（`literature-search-arxiv` / `openalex` 合规披露）

- **全文精读与核查论文 URL**：
  1. Cortinovis & Caron (2026): https://arxiv.org/abs/2410.20169
  2. Zecchin, Ganesan, Durisi, Popovski & Simeone (2025/2026): https://arxiv.org/abs/2509.24373 ; https://doi.org/10.1109/jsait.2026.3668947
  3. Wang & Simeone (2026): https://arxiv.org/abs/2611.17059
  4. Zhu, Zecchin, Park, Guo, Feng, Popovski & Simeone (2025): https://arxiv.org/abs/2409.07902
  5. Wang et al. (2026): https://arxiv.org/abs/2610.14352
  6. Lahoud & Khawam (2026): https://arxiv.org/abs/2609.05791
  7. Touati & de Lamare (2026): https://arxiv.org/abs/2612.32688
  8. Pomponi, Merluzzi, Devoto et al. (2024): https://arxiv.org/abs/2412.19587
  9. Yu & Hoff / Bryan & Hoff (2023): https://arxiv.org/abs/2105.14045 ; https://doi.org/10.3150/22-bej1484
  10. Bunte & Lapidoth (2014): https://arxiv.org/abs/1401.6338
  11. Sadinle, Lei & Wasserman (2016): https://arxiv.org/abs/1609.00451
  12. Gopalan et al., Maximally Recoverable Grid Codes (2017): https://arxiv.org/abs/1702.05773
  13. 其他阶段 2 对照文献：https://arxiv.org/abs/2611.25342 、https://arxiv.org/abs/2607.06605 、https://arxiv.org/abs/2608.27124 、https://arxiv.org/abs/2606.29052 、https://arxiv.org/abs/1905.10566 、https://arxiv.org/abs/0802.1471 、https://arxiv.org/abs/2611.21260 、https://doi.org/10.1214/aos/1030563990 、https://doi.org/10.1109/tsp.2012.2200890 、https://doi.org/10.1109/tmc.2025.3567880 、https://doi.org/10.1109/18.340455
- **本轮实测与核查公开数据源官方 URL**：
  - `UCI Abalone #1` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/1/abalone
  - `Google Speech Commands Full v0.02` (CC-BY-4.0): https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz （官方划分算法：https://github.com/tensorflow/tensorflow/blob/master/tensorflow/examples/speech_commands/input_data.py#L60-L102 ）
  - 阶段 2 备选公开源：`US Census CC-EST` ( https://www.census.gov/data/tables/time-series/demo/popest/2020s-counties-detail.html )、`Moving AI Lab` ( https://www.movingai.com/benchmarks/grids.html )、`WikiText-103` ( https://huggingface.co/datasets/Salesforce/wikitext )、`NYU Depth v2` ( https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html )、`US DOT BTS` ( https://www.transtats.bts.gov/ )。
