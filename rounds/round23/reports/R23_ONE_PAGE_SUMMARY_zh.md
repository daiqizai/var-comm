# 第 23 轮（`round23` · 新持续执行授权切换首轮）一页中文组会总结报告（`R23_ONE_PAGE_SUMMARY_zh.md`）

- **实例与轮次节点**：实例 A ｜ `var-comm-sci-explore` ｜ 分支 `explore/semcom-scientific-loop-20261227` ｜ 第 23 轮（开放科研探索第 8 轮 · 第六周期 `R21–R24` 第 3 轮 · 三轨并行首轮）
- **锚定与锁仓链**：R22 发布基线 `6fa002345b1d77c19640e7c5a9002e242938e3a0` $\to$ 查重前阶段 A+B 盲选五原稿逐字节 Git 锚定 `7da4a7369fb384ef2f3eb8a2bb5364544e711e68`（`114,971` 字节，`1,280` 摘要比特零差异） $\to$ 阶段 4 单次预注册锁仓 `03e90d597a0262010a7fb47d7dea48dd60b6cc2b`（`9/9` 锁定文件 `334,681` 字节全程 `0` 改动）
- **审计与封存状态**：已完成阶段 5 独立只读 `xhigh` 法医终审（[R23_S5_independent_audit_dev.md](../confirmation/R23_S5_independent_audit_dev.md)，`1,095` 行，登记 `R23-F01 .. R23-F37`）；**`0/2` 确认留出集解封**，四套 R23 `*_confirm_holdout.json` 全部维持 **`100% SEALED_NOT_RUN`**。
- **实际算力与资源账本**：本轮 `EXP-R23-01`（CPU）`0.000h` + `EXP-R23-02`（单卡 `A800 GPU 1` 双冻结视觉主干推理）全进程墙钟 **`0.158` GPU 小时**（`567.71s`；其中 CUDA 核同步计时 `0.098059h`，峰值显存 `7,348.13 MiB`）；6.0h 滚动窗口累计 **`5.219 / 6.000` GPU 小时**，剩余可用额度 **`0.781` GPU 小时**。

---

## 一、科学故事诊断与主线（按 `good-story` 证据优先规范构建）

### 最强故事
本轮将**零背景开放盲选新发现（`Track N`：`EXP-R23-01`）**与**真实视觉主干历史线索跟进（`Track FU-1`：`EXP-R23-02`）**严格分轨检验，同时在信息论解析与真实系统中标定了两道清晰的通信决策边界。第一，在多终端每步 `1 bit` 受限监测中，`256` 对确定性无记忆规则普查证明达到变化前最优 `70%` 即时准确率的全部 `60` 对编码均对跨端关系变化**完全失明（`KL == 0`）**，无记忆离散时间混合必须牺牲 **`8.8396 pp`**（线性斜率下界 `5.8096 pp`）即时准确率才能追平 `1-bit` 历史记忆补发 `P4` 在 **`0.00 pp` 即时损失**下的变化检测散度率（`0.1979 bits/step`）；但两套零重叠真实工业多子系统流表明，该检测优势在现实中能否兑现严格取决于“被延迟的私有线索变化前是否真正冗余”与“零假设校准流是否纯净”——在燃烧端变化前非冗余且单端可检出的 `Gas Turbine #551` 上直接触发放弃边界（`-3.125 pp / -0.219 步`），在 `Steel #851` 上虽在锁定 `>=90%` 校准流下缩短重置检出时延 `4.16` 步（$p=1.07\times 10^{-6}$），但在 `100%` 纯轻载反事实下反转（`-0.78` 步）且因等待期丢失当前信息未能转化为自动切换在线净收益。第二，在全新零暴露 `COCO`（`val=160` 对）与 `OpenImages`（`val=120` 对）上对冻结 `CLIP ViT-L/14` 与 `SigLIP2-B/16` 做同读出屏蔽周边干预，证实筛选前 `4-bit` 摘要的域内增益主体确实来自**整图可见周边上下文**（同读出可见 vs 屏蔽周边改善 `+0.0405` 至 `+0.0542 nats`，换用异构 `SigLIP2` 独立选区仍保持 `+0.0400` 至 `+0.0763 nats`，`G4` 通过），且仅用不相交目标域校准池的 `16` 对样本同预算重校准即可消除相对纯视觉 `B1` 的跨库对数损失退化（净胜 `B1` 达 `+0.0501 / +0.0622 nats`），但 `CLIP` 对屏蔽周边的类别聚类下界（`-0.0025 nats`）略跨零使严格 `G6` 判负，且在已知查询同源 `CLIP` 接收端下仅 `4 bits` 的直接回答/纯摘要（`0.5852–0.5948 nats`）已追平或反超 `24.6 kb` 视觉融合（`0.6025 nats`，`G5` 判负），从而将“局部视觉 + 极低比特周边摘要”严格限定在**既需交付局部图像供人工/异构模型核验、又需保留整图语境**的场景。

### 这个故事为什么成立
- **关键矛盾**：① 分布式带宽受限终端既要服务当下预测，又要发现只有跨终端联合分布才暴露的工况切换；② 局部视觉裁剪传输丢弃整图周边后，附加 `4-bit` 摘要究竟是真实周边信息、池化/同源择优伪影，还是不如直接传 `4-bit` 答案？
- **改变判断的证据**：① `256` 规则零散度盲区证明 + `Steel #851` vs `Gas Turbine #551` 双工业流与纯轻载校准反事实；② 同窗口、同视觉 JPEG 包（`560/560` 原图重编码 SHA-256 核实）、同 `MaskCLIP 16x16` 层与池化下的**可见周边 vs 均值屏蔽周边**正交干预 + 异构 `SigLIP2` 独立选区 + `4-bit` 直接回答基线 + `64` 对独立目标域校准池 `{0, 4, 16}` 对重采样校准。
- **适用范围与反夸大边界**：绝不把 `Steel #851` 锁定时延显著性外推为真实流普适收益，也绝不把 `EXP-R23-02` 包装为确认门禁全过；如实披露阶段 5 严格重判 `G6 = False` 及 `FU-2` 资格池历史重合撤回（`R23-F01, R23-F02`）。

### 故事主线
1. **盲选新机制（`Track N`）**：证明所有变化前最优无记忆 `1-bit` 编码器的跨端变化盲区（`60/60 KL=0`）与 `8.84 pp` 无记忆离散等散度代价；
2. **真实物理流双侧检验**：在 `Gas Turbine #551` 证伪非冗余场景（`G4–G6` 败），在 `Steel #851` 检出同事件配对时延优势并通过阶段 5 纯轻载反事实揭示门限纯度与等待期动作损失瓶颈；
3. **视觉四因子正交剥离（`Track FU-1`）**：在零历史暴露双库双骨干上固定读出屏蔽周边与更换异构选区，确证整图周边上下文是域内增益主因（`G4` 过）；
4. **强基线支配边界**：用 `1-bit / 4-bit` 发送端直接回答与纯摘要证明“已知单一查询且同源接收时直接传 `4 bits` 足够”，仅异构强接收机（`SigLIP2`）或需保留视觉证据时融合方案占优（`G5` 败）；
5. **跨库失校准拆解**：用独立目标域 `16` 对校准证明 R17 跨库对数损失恶化源于校准偏移（校准后双骨干稳健胜 `B1`，但 `CLIP` 对屏蔽周边类别下界 `-0.0025` 未过严格 `G6`）；
6. **前置审计自纠（`Track FU-2`）**：阶段 5 抓出 `FU-2` 资格池与 R20 原封存范围的 `77/120` 集合差重合，当轮立即撤回资格并隔离，保护第 24 轮实验洁净度。

### 证据地图

| 核心主张 | 原始实证 / 复算证据（均在 `dev` 完成，`0` 确认集解封） | 阶段 5 核定的限制与适用边界 |
|---|---|---|
| **无记忆零损失编码存在精确跨端变化盲区，`1-bit` 记忆消除该折中** | `256` 规则普查 `60/60` 最优 `70%` 规则 `KL=0`；`P4` 零损失达 `0.1979 bits/step`，无记忆离散混合须牺牲 **`8.8396 pp`**（`19` 对检验误报 `4.56%`/功效 `100%`；`60/60` 模拟格 `0 ULP`） | `5.8096 pp` 仅为初始斜率下界（`R23-F06`）；`240` 步 `95%` 存活不等同无限时域 `ARL0>=500`（`R23-F08`）；仅跑 `4/12` 噪声点（`R23-F09`） |
| **真实工业流中 `1-bit` 记忆仅在私有线索变化前冗余且校准纯净时受益** | `1,472/1,472` 逐段 CSV 格 `0 ULP`：`Gas Turbine #551` 变化前 `-3.125 pp`、时延 `-0.219` 步（`G4–G6` 败）；`Steel #851` 锁定口径变化前 `0.00 pp`、重置时延胜 `B0 +4.156` 步（$p=1.07\times 10^{-6}$）、胜 `C1 +1.625` 步（$p=9.22\times 10^{-4}$） | `Steel` 仅用 `9/16` 条 `100%` 纯轻载流标定门限时反转为 **`-0.781` 步**（`R23-F03`）；等待报警期 `act0_x=[0,0]` 损失致未重置在线准确率 `57.03% < B0 58.25% / KB1 61.91%`；`Gas` `32` 段全来自 `2013` 年（`R23-F11`） |
| **筛选前 `4-bit` 摘要的域内收益主体源于整图周边上下文而非读出或同源择优伪影** | 零暴露 `COCO`（`160` 对）与 `OpenImages`（`120` 对）同读出 `FullSurround` vs `MaskedSurround`：四套件全部显著改善 **`+0.0405` 至 `+0.0542 nats`**（配对与类别 LCB 全 `>0`，$p\le 0.00825$）；异构 `SigLIP2` 独立选区下仍改善 `+0.0400` 至 `+0.0763 nats`（`G4` 过） | `44/96` 辅助行未完整导出逐查询原始列（`R23-F13`）；非 `B1` 选区比特列需按各自实际 JPEG 重算（异构选区 `25,334 / 24,132 bits`，`R23-F14`）；`MatchedExtra32` 实际均值仅 `+0.63/+0.43 bit`（`R23-F16`） |
| **已知查询下同源接收直接传 `4 bits` 支配视觉传输；异构强接收端融合占优** | `OpenImages CLIP` 上 `4-bit` `Pure_FullSurround`（`0.5852 nats`）与 `DA_4Bit`（`0.5948 nats`）优于 `24.6 kb` `Vis+Full4`（`0.6025 nats`，`G5` 败）；异构 `SigLIP2` 接收端上 `Vis+Full4`（`0.1933 / 0.5680 nats`）双库显著击败 `DA_4Bit`（`+0.0597 / +0.0268 nats`，$p\le 0.0135$） | 未知查询 `16-bit` 全局 PCA 在 `COCO` 显著改善 `+0.0762/+0.0752 nats`（$p=10^{-4}$），但在开放词表更宽的 `OpenImages` 无增益（`+0.0002/-0.0044 nats`，`G7` 败） |
| **独立目标域 `16` 对同预算校准消除相对纯视觉 `B1` 的跨库对数损失退化** | `2,100` 次校准拟合复算：跨库 `0-shot` 负差（`-0.0856 / -0.0427 nats`）经 `16` 对校准后反转为双骨干稳健胜 `B1` **`+0.0501 nats`**（`CLIP`，`cat_LCB +0.0068`，$p=0.00495$）与 **`+0.0622 nats`**（`SigLIP2`，`cat_LCB +0.0071`，$p=0.00325$） | `CLIP` `16` 对校准相对 `Masked4` 的类别聚类下界为 **`-0.002522 < 0`**（配对 LCB `+0.002522 > 0`），按协议严格重判 **`G6 = False`**（`R23-F02`）；双骨干共享底图不计两次独立外部确认（`R23-F37`） |

### 薄弱点
1. `Track N` 在真实物理流中缺乏“既满足变化前私有线索完全冗余、又拥有大规模 `100%` 纯净长零假设校准流、且切换后在线累计准确率净胜自动切换 `KB1`”的自然数据源，暂不适合继续投入重实验，应按“理论机制已建立 + 真实流适用边界已标定”归档收束。
2. `Track FU-2` 本轮资格脚本在 `ImageNet-16H` 上触及 R20 `animal4+vehicle4` 原封存补集 `77/120` 张底图（`R23-F01`）且 DNN 真值列名失配为空（`R23-F18`），必须在第 24 轮彻底改用零历史暴露洁净源并实现读取前白名单拦截。

### 重写目标
- **第 24 轮（第六周期收官轮 `R24`，同步交付 `R21_TO_R24_SUPERVISOR_REPORT_zh.md`）**：① 立即将后台已冻结的 R24 盲选四原稿与 `0%` 资产权重盲评（`review_sha256 = fde110b8...`）逐字节锚定上链，把最强盲选新问题推进为 `EXP-R24-01`；② 在 `EXP-R24-02`（`Track FU-2` 渐进传输对决）中严格执行阶段 5 第 `6.6` 节全部 10 条修复要求（永久隔离 R20 `animal4+vehicle4` 全部 `600` 张底图与 R23 `611` 张资格池，采用预过滤白名单与全新零暴露高歧义公开数据完成 `2-bit -> 4-bit` `UB_Sep` vs `KB2` vs `P2` vs `GO-OAE` 嵌套量化实测）；③ 对 `Track FU-1` 完成边界收束总结纳入四轮导师比较报告，不再重复消耗 GPU。

---

## 二、核心机制诊断图（修订后已纳入 `R23-F02 / F03 / F06 / F17 / F32`）

![第23轮四联机制诊断图](fig_r23_diagnostic_mechanism.png)

- 矢量原图：[fig_r23_diagnostic_mechanism.pdf](fig_r23_diagnostic_mechanism.pdf) ｜ 高清位图：[fig_r23_diagnostic_mechanism.png](fig_r23_diagnostic_mechanism.png)

---

## 三、公开学术文献检索来源清单（`literature-search-arxiv` & `literature-search-openalex` 规范披露）

本轮阶段 C 查重与先例核验使用了 `literature-search-arxiv`（含 6 篇全文 HTML 下载精读）与 `literature-search-openalex` 工具，涉及的全部公开论文原始链接如下（请查阅相关平台 API 条款及各论文原始许可）：
1. Shisher, M. K. C., Sun, Y., & Hou, I-H. (2024). *Timely Communications for Remote Inference* (*IEEE/ACM Trans. Networking*). https://arxiv.org/abs/2404.16281 / https://doi.org/10.1109/TNET.2024.3408673
2. Chaudhuri, A., Georgiou, T. T., & Tarighati, A. / et al. (2024). *Round Robin Active Sequential Change Detection* (*IEEE Trans. Inf. Theory*). https://arxiv.org/abs/2403.16297 / https://doi.org/10.1109/TIT.2024.3475394
3. Xie, L., & Cardone, M. (2026). *Quickest Change Detection in Parametric Models With 1-Bit Measurements*. https://arxiv.org/abs/2608.18391
4. Ma, Y., & Narayanan, K. (2026). *Paired Multimodal Scaling Laws*. https://arxiv.org/abs/2609.36263
5. Doss, A., & Zhu, Y. (2026). *Active Sampling for Change-Point Detection*. https://arxiv.org/abs/2612.02773
6. Liao, Q., & Bega, D. (2026). *Goal-Oriented Ordered Autoencoding for Successive Refinement in Progressive Communication (GO-OAE)*. https://arxiv.org/abs/2610.13426
7. Ji, Y., et al. (2026). *InfiniSense: Delivering the Visual Evidence a Question Names in Long-Term Multimodal Memory*. https://arxiv.org/abs/2612.44183
8. Equitz, W. H. R., & Cover, T. M. (1991). *Successive Refinement of Information* (*IEEE Trans. Inf. Theory*). https://doi.org/10.1109/18.75242
9. Rimoldi, B. (1994). *Successive Refinement of Information: Characterization of the Achievable Rates* (*IEEE Trans. Inf. Theory*). https://ieeexplore.ieee.org/document/312148
10. Zhou, C., Loy, C. C., & Dai, B. (2022). *Extract Free Dense Labels from CLIP (MaskCLIP)* (*ECCV*). https://arxiv.org/abs/2112.01071

---

## 四、可公开产物清单与一键独立复算命令

- **开放选题与阶段 5 勘误台账**：[R23_OPEN_TOPIC_SELECTION_RECORD_zh.md](R23_OPEN_TOPIC_SELECTION_RECORD_zh.md)
- **盲选冻结原稿与盲评**：[P1](../proposals/R23_BLIND_P1_frozen_blind_proposal.md) · [P2](../proposals/R23_BLIND_P2_frozen_blind_proposal.md) · [P3](../proposals/R23_BLIND_P3_frozen_blind_proposal.md) · [P4](../proposals/R23_BLIND_P4_frozen_blind_proposal.md) · [盲评初排](../reviews/R23_S2_blind_initial_review.md)
- **预注册协议与划分审计**：[R23_S4_PREREGISTERED_PROTOCOL.md](../protocols/R23_S4_PREREGISTERED_PROTOCOL.md) · [R23_split_verification_report.json](../audits/R23_split_verification_report.json) · [R23_FU2 资格 JSON（已撤回确认资格备查）](../audits/R23_FU2_progressive_ambiguity_qualification.json) / [MD](../audits/R23_FU2_progressive_ambiguity_qualification.md)
- **实验代码与结果表（全部 `dev`，`confirm_holdout` 维持 `SEALED_NOT_RUN`）**：
  - 公共模块与脚本：[r23_exact_stats.py](../../../experiments/r23_exact_stats.py) · [prepare_and_verify_r23_datasets.py](../../../scripts/prepare_and_verify_r23_datasets.py) · [plot_r23_diagnostic.py](../../../scripts/plot_r23_diagnostic.py)
  - `EXP-R23-01`（`Track N`）：[run_exp_r23_01.py](../../../experiments/exp_r23_01_encoder_memory_change_detectability/run_exp_r23_01.py) · [summary_dev.json](../experiments/exp_r23_01_encoder_memory_change_detectability/summary_dev.json) · [track_a CSV](../experiments/exp_r23_01_encoder_memory_change_detectability/track_a_memory_vs_loss_and_regret_dev.csv) · [Steel CSV](../experiments/exp_r23_01_encoder_memory_change_detectability/per_episode_steel851_metrics_dev.csv) · [GasTurbine CSV](../experiments/exp_r23_01_encoder_memory_change_detectability/per_episode_gasturbine551_metrics_dev.csv) · [frozen_params_dev.json](../experiments/exp_r23_01_encoder_memory_change_detectability/frozen_params_dev.json)
  - `EXP-R23-02`（`Track FU-1`）：[run_exp_r23_02.py](../../../experiments/exp_r23_02_precrop_disentangle_and_target_cal/run_exp_r23_02.py) · [summary_dev.json](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/summary_dev.json) · [R17 多比特 CSV](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/r17_recompute_multibit_table_dev.csv) · [域内解耦 CSV](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/indomain_disentangle_and_baselines_dev.csv) · [跨库校准 CSV](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/cross_domain_target_calibration_dev.csv) · [目标校准池 CSV](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/target_cal_pool_r23_openimages_dev.csv) · [COCO 逐查询 CSV](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/per_query_r23_coco_dev.csv) · [OID 逐查询 CSV](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/per_query_r23_openimages_dev.csv) · [frozen_params_dev.json](../experiments/exp_r23_02_precrop_disentangle_and_target_cal/frozen_params_dev.json)
- **阶段 5 独立法医终审**：[R23_S5_independent_audit_dev.md](../confirmation/R23_S5_independent_audit_dev.md)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 experiments/r23_exact_stats.py
python3 scripts/prepare_and_verify_r23_datasets.py --verify-only
python3 experiments/exp_r23_01_encoder_memory_change_detectability/run_exp_r23_01.py --mode dev
CUDA_VISIBLE_DEVICES=0 python3 experiments/exp_r23_02_precrop_disentangle_and_target_cal/run_exp_r23_02.py --mode dev
python3 scripts/plot_r23_diagnostic.py
```
