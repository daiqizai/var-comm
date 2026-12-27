# 第一轮一页中文组会摘要：全面发散与四个常见语义通信直觉的系统性证伪

- **日期与分支**：2026-12-27 | 本地探索分支 `explore/semcom-scientific-loop-20261227`（阶段 5 复核报告：`rounds/round1/confirmation/R1_S5_independent_audit_dev.md`）
- **本轮总裁决**：**晋级留出集独立确认 = 0 项**（`*_confirm_holdout.json` 全部保持 `NOT_RUN` 完好封存，不降低标准、不硬凑赢家；已按研究总指令切换任务模态与研究假设，启动第二轮跨学科新机制迁移）。
- **最有解释力的一张图**：`rounds/round1/reports/fig_r1_diagnostic_mechanism.pdf`（及 `300 DPI` 位图 `rounds/round1/reports/fig_r1_diagnostic_mechanism.png`）。

---

## 一、科学叙事诊断（基于 Good-Story 证据校准规范）

- **最强故事**：第一轮把语义通信中四类最诱人的“AI 自适应调度直觉”——视频接收端按锚点等待分布切换记忆写入、发送端用黑盒阅读器自探测多跳知识互补符号、接收端按突发丢包信道做单次生成修复最优停止、接收端扩大 OCR 候选池触发校验负相变——全部拉到零历史污染的新公开真实数据与反方致命简单基线面前同场对决。独立复算的 802 个统计字段一致表明：**当底层恢复收益关于预算呈强凹性、基础特征具备强锚点稳定性、或接受规则未经后验风险校准时，复杂的信道自适应与神经自探测会被均摊半算力、简单置信度门控、零成本桥接实体规则或近似风险门限全面追平甚至严格击败**。这一轮的全员淘汰并非空白，而是给出了下一轮选题的精确物理边界：真正站得住脚的信道自适应 AI 问题，必须存在于**非凹阈值悬崖（如离散可执行语法、语音关键词可懂度突变）**或**显式风险/弃权控制（如共形风险边界与序贯停止检验）**之中。
- **这个故事为什么成立**：它解决了“语义通信新点子在弱基线（随机分组、无门控全写、未校准碰撞接受）上看似有效，却经不起最简单可比基线推敲”的核心矛盾；关键转折来自四组配对反例实验——尤其是 `Equal-Split Strict` 以 **64% 的名义生成 token（`400 vs 625`）在 `30/30` 段视频上击败包括非因果单次先知在内的所有单次停止策略**。
- **故事主线**：① 四路盲态独立提案产出 16 个原始问题并经全历史 SHA-256 查重与文献核查收敛为 6 项；② 盲态反方用闭合数学反例先淘汰 3 项（含公共 BSC 二元翻转不可能证明）；③ 剩余 3 项正式候选 + 1 项双子实验实证裁决在外部公开数据 `dev` 集迎战反方致命基线；④ 独立审查员用自写 PCG64 Bootstrap 逐源复算 802 个数值字段（最大误差 $\le 4.93\times 10^{-13}$），确认正式候选 0 项过线；⑤ 封存留出集不降标，提炼四条机制边界直接指导第二轮向语音流与跨学科风险控制机制迁移。
- **证据地图与薄弱点**：所有结论严格限定在各自实验已核实的条件内——`EXP-R1-01` 仅对应 32 帧截断窗口与周期可靠人工掩码锚点下的冻结 `DINOv2` 记忆；`EXP-R1-02` 的冗余模板含有重组词面线索且 `TinyRoBERTa` 证据增益仅 `8.50` pp EM；`EXP-R1-03` 证明了 `VAR-d16` 多尺度 token 补全的凹收益压制，但尚未测量严格等 FLOPs 下的连续扩散 DDIM；`EXP-R1-04A` 的候选池包含人工数字混淆扩展且默认发送端已知结构化真值金额。此外，阶段 5 审计捕获了 `common_stats.py` 在 `dev` 运行时曾读取留出清单做 ID 零交集断言的隔离瑕疵（`P0`，未进入任何训练或评估计算），现已完成代码级封闭修复。

---

## 二、组会五要素与分类处置表（每条硬结论指向原始证据）

| 方向 / 原始证据路径 | 处置分类 | 原有判断 | 意外现象与最强反例 | 竞争解释与判别证据 | 适用边界与淘汰原因 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`EXP-R1-01` 视频记忆写入解耦**<br>`rounds/round1/experiments/EXP-R1-01/per_source_metrics_dev.csv` (`da757f07`) | **归档（淘汰）** | 受损帧写入短期有益（$S>0$）、长期漂移有害（$T<0$），等均值锚点等待 $C_A(D\equiv4)$ 与 $C_B(D\in\{1,7\})$ 会反转最优写入动作 | 在 `ETHZ DAVIS-2017` 人工多实例真值掩码（30 段×32 帧）上，滞后 $g_1\dots g_6$ **全为负**（$g_1=-3.47$ pp，$S=-6.78$ pp·帧，95% CI `[-11.25, -3.32]`），`0/30` 视频发生符号翻转 | 冻结 `DINOv2` 在短锚点间隔（$\le 7$ 帧）内具备强姿态协变性，首帧锚点已足够稳定；写入 `-1 dB` 受损特征立刻污染多目标边界。待测策略逐源退化为 `Never-Write`（`32.49` IoU），输给反方致命基线 `Conf-Gated EMA`（`32.51` IoU，差值 `-0.014` pp） | 触发红线 `01-K1/K3/K6`；仅证伪“短锚点间隔+强冻结特征+周期可靠锚点”下的写入翻转，不代表无锚点超长序列无需记忆更新 |
| **`EXP-R1-02` 无答案多跳交互符号预测**<br>`rounds/round1/experiments/EXP-R1-02/per_source_metrics_dev.csv` (`8ef24ca8`) | **缩小主张（淘汰预测器）** | 发送端用本地阅读器生成伪答案 $\hat y_{\mathrm{TX}}$ 做子集反事实消融，可在无真值下预测互补/冗余交互符号并提升相关块擦除问答准确率 | 待测神经反事实探测的符号平衡准确率仅 **`45.43%`**（95% CI `[32.04%, 58.41%]`，71 题非零交互中有 36 题预测为 0）；而反方零训练致命基线 **`Shared-Bridge-Entity`** 达 **`89.62%`** | 当发送端本地单跳抽取模型对两跳上下文预测失准或失败（完整四包 EM 仅 `8.50` pp）时，相对错误伪答案的消融完全失真；相反，跨段共享非题干命名实体与词面重叠直接刻画了推理桥接结构（2-block F1：Bridge `11.35` vs Probe `11.29` pp，配对差 `-0.06` pp） | 触发红线 `02-K1/K3`；缩小为结构化基线结论（且需剔除重组模板词面线索后方能外推自然段落），淘汰黑盒伪答案探测器 |
| **`EXP-R1-03` 生成修复算力因果最优停止**<br>`rounds/round1/experiments/EXP-R1-03/per_source_metrics_dev.csv` (`7da72f1d`) | **归档（实证证伪）** | 4 帧窗口丢 2 帧且仅够 1 次满额生成修复时，突发信道 $C_1$ 与分散信道 $C_2$ 下因果最优停止可显著优于盲阈值策略 | 反方致命基线 **`Equal-Split Strict`**（两次丢包各生成 `200` 个中尺度 VAR token，总计 `400 < 625` token）在 **`30/30` 段视频**上击败信道感知停止（损失 `1.2628` vs `1.4137`）甚至击败**非因果单次先知**（`1.3987`，先知劣势 `+0.1359`，95% CI `[+0.1183, +0.1519]`） | 多尺度视觉自回归恢复收益关于生成尺度呈**强凹性**：补全尺度 `5..7`（200 token）已挽回绝大部分感知与语义结构，尺度 `8..9`（425 token）边际收益极小，故 $2g(B/2) \gg g(B)+g(0)$；且 $C_1/C_2$ 切换仅改善 `0.014%` | 触发红线 `03-K1/K2/K4`；证伪凹收益多尺度视觉生成上的离散单次停止优势（严格等 FLOPs 连续扩散模型属证据不足未测范围） |
| **`EXP-R1-04` 票据校验扩池与双事实 1-bit 编码**<br>`rounds/round1/experiments/EXP-R1-04/per_source_metrics_dev.csv` (`99f2dbcd`) | **归档 / 证据受限反例** | 盲审阶段已用解析反例淘汰 `#2`（候选扩池负相变）与 `#5`（受限单事实优先级翻转），本实验在真实 `CORD-v2`（100 张票据）检验反方反例在真实经验分布上是否成立 | ① `4-bit` 校验下朴素首次碰撞从 `K=1 -> 16` 效用跌去 `0.946`（`+0.140 -> -0.806`），而近似风险门限选择性接受将下跌 **100% 消除**（恒为 `+0.2425`，配对增益 `+1.049`，95% CI `[+0.526, +1.605]`）；② 票据双事实经验分布 `[0.66, 0.14, 0.07, 0.13]` 上单事实 `A` 始终优于 `B`（`0/9` 翻转），但 $\varepsilon \ge 0.20$ 时 `1-bit OR` 联合编码显著降险 **33.33%**（`0.420 -> 0.280`） | ① 扩池灾难的真正原因是正确值不在候选池（29% 未命中）时未控制碰撞误接受率（`14.75% -> 0.375%`）；② 紧感知边缘约束 $\varepsilon \le 0.10$ 限制了 `P(A∨B=1)=0.34` 向 `P(A=1)=0.20` 的随机化映射，使最优编码在 $\varepsilon \in [0.10, 0.15]$ 发生从单事实 `A` 到联合 `OR` 的结构转换 | 实证支持淘汰 `#2` 与 `#5` 原主张；因 `04A` 含人工数字混淆扩展且假设发送端已知真值金额，归入受限范围反例，不夸大为端到端 OCR 已解 |
| **盲审直接解析淘汰项 `#6`（`CAND-P4`）**<br>`rounds/round1/reviews/R1_adversarial_review.md` | **归档（数学不可能）** | 公共对称 BSC 反馈错误率 $\epsilon$ 升高会使最优 1-bit 查询维度发生反转 | 闭合解证明对任意二元决策与公共 BSC，$G_j(\epsilon)=\frac12[(1-2\epsilon)|h_j|-|m|]_+$，斜率均按同一常数 $(1-2\epsilon)$ 缩放 | 若 $\epsilon=0$ 时查询 $X_1$ 严格更优，则对一切 $\epsilon<1/2$ 直到两者同时退化为零前，$X_1$ 不可能被 $X_2$ 反超 | 解析证伪归档，无需浪费算力 |

---

## 三、数据覆盖、未覆盖范围与历史污染隔离台账（详见 `DATASETS.csv`）

1. **已核查并隔离的历史污染源**：`ImageNet-Clean300` 的 300 张图经 `CHW_RGB8` SHA-256 比对证实 **100% 包含于 `Ext400`**；`resized640_part1/2`（211,876 张）为 COCO/OpenImages/CrowdHuman/WIDERFace 缩放混合衍生池；`LVIS v1` 与 `COCO-WholeBody` 原图与 `COCO2017` 100% 同源；`common500`、`cal1000`、`Kodak24` 历史调参耗尽。上述资产本轮**零张用于实验确认**。
2. **本轮实际覆盖的数据范围（仅触碰 `dev`，留出集 `confirm_holdout` 100% 封存未跑）**：
   - `ETHZ DAVIS-2017 480p` 官方全长人工多实例像素掩码：`dev` 使用 `train` 集 30 段序列前 32 帧（`EXP-R1-01` 与 `EXP-R1-03` 间有 18 段重叠，已如实披露）；官方 `val` 集 30 段完全未触碰。
   - `xanhho/2WikiMultihopQA`（Apache-2.0）：`dev` 200 道独立问题（391 篇不同维基支撑文章，经 193 个文章连通分量聚类 Bootstrap 复核结论不变）；与 `confirm_holdout`（250 题）支撑文章交集 = `0`。
   - `naver-clova-ix/cord-v2`（CC-BY-4.0）：`dev`（`validation`）100 张独立真实扫描票据（100 个唯一 RGB SHA-256）；与 `confirm_holdout`（`test` 100 张）RGB SHA-256 交集 = `0`。
3. **尚未覆盖的范围与第二轮新增公开数据源**：
   - 第一轮未覆盖真实连续音频/语音波形、可执行形式化语法、超长无锚点视频流以及端到端发送端未知真值的票据压缩。
   - **已为第二轮主动拉取并完成说话人零交集切分的全新外部公开源**：`Google Speech Commands v0.02`（官方源：`https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz`，CC-BY-4.0，真实 16 kHz 人类语音指令，严格按说话人 `speaker_id` 切分 `dev` 119 名说话人 / 2,007 条 `.wav` 与 `confirm_holdout` 120 名说话人 / 2,067 条 `.wav`，说话人与文件 SHA-256 交集均为 `0`）。

---

## 四、实际资源消耗、复现信息、原始路径与下轮在跑任务

- **实际资源消耗**：阶段 4 在空闲 `GPU 1`（单进程显存上限 `35%`）串行执行 `EXP-R1-01`（`624.3s`）、`EXP-R1-02`（`11.5s`）、`EXP-R1-03`（`68.3s`）及预检，累计消耗 **`0.22` GPU 小时**（占 6.0 GPU 小时滚动复盘窗口的 `3.7%`）；`EXP-R1-04` 纯 CPU 执行 `44.6s`；根分区 `/` 新增占用 `0 MB`。
- **关键配置与精确复现命令**（提交版本记录于本地分支 `explore/semcom-scientific-loop-20261227` 最新 `Round 1` 归档 commit）：
  ```bash
  # 数据与零交集清单校验（输出 datasets/manifests/R1_split_verification_report.json）
  python -u scripts/prepare_and_verify_r1_datasets.py
  # 阶段 4 四项预注册 dev 实验
  CUDA_VISIBLE_DEVICES=1 python -u experiments/EXP-R1-01-video-memory/run_exp_r1_01.py --split dev --max-videos 30 --max-frames 32 --out-dir rounds/round1/experiments/EXP-R1-01
  CUDA_VISIBLE_DEVICES=1 python -u experiments/EXP-R1-02-multihop-synergy/run_exp_r1_02.py --split dev --max-questions 200 --out-dir rounds/round1/experiments/EXP-R1-02
  CUDA_VISIBLE_DEVICES=1 python -u experiments/EXP-R1-03-causal-compute-stop/run_exp_r1_03.py --split dev --max-videos 30 --windows-per-video 4 --out-dir rounds/round1/experiments/EXP-R1-03
  CUDA_VISIBLE_DEVICES="" python -u experiments/EXP-R1-04-cord-falsify/run_exp_r1_04.py --split dev --out-dir rounds/round1/experiments/EXP-R1-04
  # 四联诊断图重绘
  python -u scripts/plot_r1_diagnostic_figure.py
  ```
- **本轮文献核查使用的论文原始链接**（通过 `literature-search-arxiv` 与 `literature-search-openalex` 检索核实）：
  - 全文精读：https://arxiv.org/abs/2610.34697 、https://arxiv.org/abs/2607.20950 、https://arxiv.org/abs/2312.14792 、https://arxiv.org/abs/2606.26844 、https://arxiv.org/abs/2612.26515 、https://arxiv.org/abs/2612.34111
  - 摘要与经典先例核对：https://arxiv.org/abs/2012.13214 (AoII)、https://arxiv.org/abs/2502.06217 、https://arxiv.org/abs/2608.18640 、https://arxiv.org/abs/2402.08485 、https://arxiv.org/abs/2512.08203 、https://arxiv.org/abs/2607.11972 、https://doi.org/10.1109/cvpr.2019.00982 (Blau & Michaeli RDP)
- **下轮（第二轮：通信之外新机制迁移）已入队并立即并发执行的任务**（详见 `QUEUE.json`）：
  1. `R2-A-PROPOSE`：从共形风险控制、投机草稿-验证、程序最小反例见证向发送端语义决策迁移；
  2. `R2-B-PROPOSE`：从选择性弃权分类、共形预测集收缩、检索证据冲突消解向接收端推断迁移；
  3. `R2-C-PROPOSE`：从序贯假设检验（Wald SPRT）、CVaR 风险分摊、乐观并发控制向等均值信道自适应翻转迁移；
  4. `R2-D-PROPOSE`：面向全新模态（`Speech Commands v0.02` 人类语音流、结构化表格/可执行语法、多轮有限比特协作诊断）的非凹阈值问题设计。
