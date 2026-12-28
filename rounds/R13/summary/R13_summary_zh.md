# Round 13（第四循环第 1 轮）组会一页摘要：真实系统双盲反方审查、经典编码压制律与廉价语义边信道陷阱

- **日期 / 分支 / 基线提交**：2026-12-28 | `explore/semcom-lead-20261227` | 基线提交 `b0874ae5b`（R13 产物将提交为下一本地快照，不推送远端）
- **本轮算力消耗**：`0.00` GPU 分钟（累计 `0.4693 / 6.00` GPU 小时，`92.2%` 预算未使用）；CPU 独立反例核验 `< 2` 秒；双盲审查 `4.52` 墙钟分钟
- **本轮晋级与留出集状态**：`R13-REV` 给出 **0 项晋级、4 项待修订（DEFER）、3 项淘汰（KILL）**；全部 **16 个锁定确认留出集 0/16 开启**（100% 封存）。

---

## 一、五段式核心判断

1. **原有判断**：前三循环在 4–16 状态受限策略玩具问题上反复被经典分组码、W2 最优传输与贪心确认动态规划吸收；若第四循环全面转向真实神经网络（`VAR-d16`、条件扩散、神经音频 RVQ）、在线可执行 SQL 与真实硬截止多模态/流式系统，应能直接筛出具备机制优势的真实实验方向。
2. **意外现象**：独立双盲反方审查（`R13-REV`）在未开启任何训练算力前即给出 **0/7 晋级**，并揭示三类跨越模态的硬性定量压制现象：
   - **同字节经典偏移量化码直接击穿在线 SQL 执行认证**：在 `Blind-3`（`R13-A1`）精确混合密度数据库（$q_8=0.60, q_{16}=0.80, p=0.30$）上，提案的 3×3 字节任意两包恢复码达到 `91.00%`，但**保持完全相同的 3×3 字节封包与相同单调认证器**，经典偏移标量量化器 `(A, J)` 达到 **`97.30%`（`+6.30 pp`）**；即便强制保留“任意两包无损恢复”，双射变量替换 `(A, W), (A, C), (A, W⊕C)`（经 65,536 全状态枚举核验双射）仍达到 **`92.2502%`（`+1.2502 pp`）**，两包 2×4 字节（仅 8 字节）亦平手 `91.00%`（[r13_counterexamples_summary.json](../../../experiments/R13-REV_counterexamples/r13_counterexamples_summary.json)）。
   - **廉价语义边信道秒杀低熵闭集评测**：`Blind-2`（`R13-B1` SVHN 扩散数字复制，3,328 比特）仅评 3 位数字符串，发送端直接附带 10 比特 OCR 文本或 RS(16,12) 即压倒视觉修复；`Blind-7`（`R13-B2` 音频 RVQ 帧对齐，1,408 比特）仅评 35 词闭集，6 比特发送端分类标签直接塞进剩余空间（`1,400+6=1,406 <= 1,408` 比特），且仅 `e=1.5%` 的独立单偏移随机错率即可在 8 偏移上把翻转率虚高至 **`11.3886%`（超过 10% 门限）**。
   - **数学细节与时序饱和漏洞**：`Blind-4`（`R13-D3` Procrustes 协方差投影）所用紧缩奇异值分解在降秩输入上违反约束（秩 1 输入 $\|YY^\top-\tilde G\|_F = 1.4142$，正交补全薄 SVD 为 `0.0000`），且 $XX^\top$ 对时间反转、循环移位和极性翻转完全不变（误差 `< 2e-14`）；`Blind-1`（`R13-C2` RGB-D 投机骨干）在中位耗时下**连续跑完两个完整骨干仅需 `56.54 ms < 82 ms`**，说明单骨干约束并非纯截止时间迫使；`Blind-6`（`R13-C3` 语音双历史）在 67.2 kbps 下每包可塞入 14 帧 4 kbps 历史冗余（`164 B <= 168 B`），且早/尾突发对照混淆了“有无晚到真实证据”与“已播放轨迹冲突”。
3. **竞争解释**：
   - 解释一（真实系统语义增益）：跨区域联合耦合（`VAR`）、循环内物理约束（Procrustes）、不可逆计算特化（硬截止多模态）或不可撤回已播历史冲突（流式语音）确实提供经典编码不可替代的增益。
   - 解释二（工程快捷路径与度量混淆）：发送端低比特标签边信道、同字节偏移量化/双射经典编码、单独训练的 Gram 条件化循环外解码器、通用模态丢弃蒸馏骨干、或前缀直接分类器已完全覆盖所谓增益。
4. **判别证据**：
   - 全文核验 9 篇 2022–2026 arXiv HTML 文献（通过 `literature-search-arxiv` 检索与下载，详列于 [R13_dedup_and_lit.md](../../../rounds/R13/literature/R13_dedup_and_lit.md)），明确确认 `Logit Refiner`（[2609.11804](https://arxiv.org/abs/2609.11804)）已提出 `VAR` 层内均值场边缘与联合脱节诊断、`SAVAR`（[2611.11200](https://arxiv.org/abs/2611.11200)）已做渐进 `VAR` 极端压缩、`DRED`（[2212.04453](https://arxiv.org/abs/2212.04453)）已建立低码率语音深度前向冗余。
   - 独立复算脚本 [verify_r13_counterexamples.py](../../../experiments/R13-REV_counterexamples/verify_r13_counterexamples.py) 以 6–10 位精度复现 `R13-REV` 全部 6 项定量反例与定理证明（见 [R13_adversarial_review.md](../../../rounds/R13/reviews/R13_adversarial_review.md)）。
   - 同时确认 `Blind-5`（`VAR` 精确保边缘跨样本置换：所有 50 位置×4,096 码字边缘频数差为 `0`，加性统计量差为 `0.0`，非线性关系一致率可由 `0.625 -> 1.000`）与 `Blind-4`（正交补全后的循环内/外 Procrustes 投影）保留干净的数学内核，具备在 R14 定向补漏后转入实测的条件。
5. **适用边界**：
   - 只要评测目标能被 $\le 10$ 比特的发送端闭集标签替代，高码率生成式通信（`> 1,000` 比特）就无法建立通信层优势，必须转向**开放式/多关系/高维连续重建**或**失真-感知-事实性联合前沿**。
   - 对 `Blind-6` 的因果边界证明了一个重要正面限定：即便 67.2 kbps 容纳 `DRED` 前向冗余，**任何因果编码器在持续丢包突发内都无法绕过 20 ms 零前瞻播放截止时间**，因此“已播轨迹 vs 晚到真实证据”的纯因果隔离问题并未被 `DRED` 消灭，只需剥离早/尾突发机会不均混淆。

---

## 二、最有解释力的一张图

![Round 13 Real-System Blind Audit](../../../rounds/R13/summary/fig_R13_most_explanatory.png)

- 矢量与位图文件：[fig_R13_most_explanatory.pdf](../../../rounds/R13/summary/fig_R13_most_explanatory.pdf)、[fig_R13_most_explanatory.png](../../../rounds/R13/summary/fig_R13_most_explanatory.png)（绘图脚本：[make_fig_R13.py](../../../rounds/R13/summary/make_fig_R13.py)）。
- **图意**：(a) 在精确混合密度 SQL 库上，同 3×3 字节经典偏移量化码（`97.30%`）与双射任意两包码（`92.25%`）直接超越原提案（`91.00%`）；(b) 独立单偏移 1.5% 噪声即可把 8 偏移翻转率推高至 `11.39%` 虚破门限，并附 `Blind-4` 紧缩 SVD 降秩误差（`1.414`）与正交补全薄 SVD（`0.000`）对照；(c) 7 项真实系统候选的 40 分盲审分解，明确显示 `Blind-5`（27/40）与 `Blind-4`（25/40）为核心待修目标，其余三项淘汰原因清晰。

---

## 三、数据覆盖、外部来源勘察与淘汰清单

- **外部官方公开数据源勘察（均已记入 [DATASETS.csv](../../../DATASETS.csv)，未下载拆封）**：
  - `SVHN Format 1`（`http://ufldl.stanford.edu/housenumbers/`，`404 MB` + `276 MB` 连通）— 因 `R13-B1` 被淘汰而放弃拉取；
  - `BIRD-Interact-Lite`（`https://huggingface.co/datasets/birdsql/bird-interact-lite`）与 `Nexmark`（`https://github.com/nexmark/nexmark`，Apache-2.0）— 因 `R13-A1` 被经典 9B 编码击败而放弃拉取；
  - `LibriSpeech dev-clean`（`https://www.openslr.org/resources/12/dev-clean.tar.gz`，338 MB，CC-BY-4.0）、`INGV INSTANCE`（`https://www.pi.ingv.it/banche-dati/instance/`，CC-BY-4.0）、`NYUv2`（`https://huggingface.co/datasets/sayakpaul/nyu_depth_v2`）— 连通性已确认，留待 R14 过审后按需拉取并建立严格零重叠开发/锁定确认划分。
- **本地已就绪核心资产核对**：确认本地已备齐官方预训练 `vae_ch160v4096z32.pth`（436 MB）、`var_d16.pth`（1.24 GB）、`COCO 2017 Keypoints`（17 关键点）、`UCIHAR-DEV21`（3 轴加速度+3 轴陀螺仪，9 人确认集封存）、`sd15_fp16`、`dinov2_wreg_base`，以及空闲 A800 GPU 1（`60.5 GiB` 可用显存）。
- **淘汰与暂缓汇总**：淘汰 3 项（`R13-A1` 22/40、`R13-B1` 19/40、`R13-B2` 18/40）；暂缓待修 4 项（`R13-B3` 27/40、`R13-D3` 25/40、`R13-C2` 23/40、`R13-C3` 22/40）。

---

## 四、检索文献全链接（`literature-search-arxiv` 全文核验）

- https://arxiv.org/abs/2204.11927 （Fractional Graph Coloring for Functional Compression）
- https://arxiv.org/abs/2212.04453 （DRED: Deep Redundancy Coding of Speech）
- https://arxiv.org/abs/2410.11025 （Code Drift: Towards Idempotent Neural Audio Codecs）
- https://arxiv.org/abs/2609.11804 （Logit Refiner: Intra-Scale Dependency Modeling for VAR）
- https://arxiv.org/abs/2610.25390 （ATLAS: Attention-Guided Test-Time Latent Selection for VAR）
- https://arxiv.org/abs/2611.11200 （SAVAR: Source-Anchored VAR for Extreme Image Compression）
- https://arxiv.org/abs/2611.34163 （Admoab-DETR: Missing-Modality Detection）
- https://arxiv.org/abs/2612.25817 （DMRD: Mixed-Resolution Diffusion for Scene Text Restoration）
- https://arxiv.org/abs/2612.26515 （Finite-Alphabet Action-Risk Design under Packet Erasures）
- 摘要核对辅助链接：https://arxiv.org/abs/2006.03045 、https://arxiv.org/abs/2111.05826 、https://arxiv.org/abs/2611.35564 、https://arxiv.org/abs/2612.32616

---

## 五、已入队并立即启动的下一轮任务（Round 14：跨领域机制迁移 + 真实系统防漏洞重构）

已在 [QUEUE.json](../../../QUEUE.json) 入队四路全新洁净室并行提案（全部限定在本地 PyTorch + A800 45 GPU 分钟内可真实运行，且强制免疫廉价语义边信道、未饱和截止时间与降秩投影漏洞）：
1. **`R14-A`**（[prompt_R14_A.md](../../../rounds/R14/prompts/prompt_R14_A.md)）：面向真实预训练 `VAR-d16` / `SD1.5` 的多关系开放查询精确保边缘耦合与两项新生成通信机制（L1）；
2. **`R14-B`**（[prompt_R14_B.md](../../../rounds/R14/prompts/prompt_R14_B.md)）：正交补全 Procrustes 投影（对比独立训练 Gram 条件化循环外解码器）与纯已播历史因果隔离语音修补（L1+L2）；
3. **`R14-C`**（[prompt_R14_C.md](../../../rounds/R14/prompts/prompt_R14_C.md)）：从通信以外 3 个不同学科迁移至真实系统 L1 的新机制；
4. **`R14-D`**（[prompt_R14_D.md](../../../rounds/R14/prompts/prompt_R14_D.md)）：真正算力饱和（$2C > t_2-t_1$）的多模态硬截止投机翻转（对比蒸馏通用骨干与输入条件化无历史路由器）及 2 项跨领域 L2 信道自适应机制。

- **原始产物与复算命令**：
  - 独立反例验证：`python experiments/R13-REV_counterexamples/verify_r13_counterexamples.py` -> `experiments/R13-REV_counterexamples/{r13_counterexamples_summary.json,blind3_sql_counterexamples.csv,blind4_ge_probs.csv,blind7_flip_inflation.csv}`
  - 四组原始提案：`rounds/R13/proposals/R13_{A,B,C,D}_*.md`；盲审卷宗与裁决：`rounds/R13/reviews/{R13_blind_review_dossier.md,R13_adversarial_review.md}`。
