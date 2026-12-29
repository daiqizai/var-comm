# 第 16 轮（开放科研探索首轮）机制判别实验预注册协议（`R16_S4_PREREGISTERED_PROTOCOL.md`）

- **所属轮次**：`round16`（自定向探索切换至**零预设开放科研探索**的首轮，暨第四周期 `R13–R16` 收官轮）
- **盲选与初排溯源**：[R16_OPEN_TOPIC_SELECTION_RECORD_zh.md](../reports/R16_OPEN_TOPIC_SELECTION_RECORD_zh.md) · [R16_S2_blind_initial_review.md](../reviews/R16_S2_blind_initial_review.md) · [R16_dedup_and_literature_matrix.md](../literature/R16_dedup_and_literature_matrix.md)
- **前置数据零交集与留出集封存证书**：[R16_split_verification_report.json](../audits/R16_split_verification_report.json)（SHA-256 `6e6b0c43312af9d40cdcabd831ebab5537ab80f163fc05c1116a1488db5dc6d3`；四套确认集 `100% SEALED_NOT_RUN`）
- **预注册实验族**：
  1. **`EXP-R16-01`**（源自盲选提案 [P-1](../proposals/R16_BLIND_P1_prior_vs_decision_ambiguity.md)，盲评初排第 2、跨历史零重合第 1）：**无标签 1-Bit 消息序列先验学习中的环境估计精度 vs 未来决策边界歧义反转、误判代价翻转与自然样带可预测边界**；
  2. **`EXP-R16-02`**（源自盲选提案 [P-3](../proposals/R16_BLIND_P3_sender_search_pool_selection_bias.md)，盲评初排第 3、跨历史零重合第 2）：**发送端候选搜索池规模择优误报（赢家诅咒）与搜索过程元信息条件互信息价值 $I(Y;M\mid Z,Q)$ 对决端侧极值校准与既有消息推断**。
- **硬件与多用户隔离边界**：共享节点 4 张 A800 当前均存在其他在跑显存分配，本轮严格遵守不抢占原则，全程在 32 线程 CPU（`CUDA_VISIBLE_DEVICES=""`，实耗 `0.000` GPU 小时）离线确定性执行。

---

## 一、`EXP-R16-01`（`P-1`）：环境分布估计得更准，为什么反而让下一步判断更差？

### 1.1 会改变去留的核心问题与竞争解释

当分布式边缘节点对每个观测样本只能上传 **1 比特**任务摘要 $M_t \in \{0,1\}$，而中心接收端在无即时真值标签条件下必须同时完成 **(a) 当前样本实时分类判决 $\hat Y_t$** 与 **(b) 从历史消息序列 $M_{1:t-1}$ 在线推断环境类别比例 $\pi$** 时：
- **解释 A（环境参数估计精度主导）**：在线适应的核心是更准确地恢复当前环境分布 $\pi$；在单步通信预算与前端识别能力匹配时，历史排程的先验估计平方误差 $\mathbb{E}\|\hat\pi - \pi\|_2^2$ 越低，后续样本的分类准确率应越高，且历史最优编码方向不应随未来任务的误判代价矩阵改变而反转。
- **解释 B（未来决策边界歧义主导）**：参数平方误差对所有概率单纯形方向给予均等奖励，而分类风险仅在跨越下一步受限消息的决策边界时改变；因此最小化先验平方误差的历史编码可能把比特浪费在下一步消息无需区分或与竞争边界正交的方向上，导致**“先验平方误差严格更低、但下一步或累计分类准确率严格更差”的反转**，且仅改变未来一步的误判代价矩阵即可反转历史最优编码。
- **移除通信约束检验**：当每步允许完整上传三值本地分类结果（`2 bit/步`）时，量化观测似然比压倒先验波动，历史消息带来的额外分类收益显著坍缩乃至归零。

### 1.2 数据划分、独立源单位与可见信息隔离

1. **轨道 A（多光谱遥感主机制、误判代价翻转与持续期扫描）——`DS-EXT-UCI-LANDSAT-146`**：
   - 经 6 像素晶格零矛盾还原 $80\times 98$ 二维网格并施加 3 中心点清空护城河，锁定 **80 个物理零共享像素空间宏块**（`fit=20` 宏块/`806` 窗口、`cal=20` 宏块/`777` 窗口、`val=20` 宏块/`848` 窗口、`confirm_holdout=20` 宏块/`784` 窗口 `100% SEALED_NOT_RUN`）。聚焦三类土壤与湿度光谱边界 `{1: red soil -> 0, 3: grey soil -> 1, 4: damp grey soil -> 2}`。独立统计聚类单位为**零共享像素空间宏块 `macro_tile_id`**。
   - **严格可见信息边界**：标准化前端分类器（主模型 `LogReg_L2` + 伴随复核 `NCC`）仅在 `fit` 拟合；接收端贝叶斯更新与排程事前选择**仅允许使用 `cal` 估计的平滑混淆矩阵 $\widehat{P}_{\mathrm{cal}}(\hat X\mid Y)$（伪计数 `1/2`）**，严禁读取任何 `val` 混淆统计或真值标签！
2. **轨道 B（100% 自然连续生态样带先验漂移）——`DS-EXT-UCI-COVERTYPE-31`**：
   - 针对无全局 GPS 海拔/道路坐标的 7 维林下微环境传感器与三大高山树种 `{1: Spruce/Fir -> 0, 2: Lodgepole Pine -> 1, 7: Krummholz -> 2}`，跨独立自然保护区锁定 `fit`（`Rawah` 前段 `1,000` 条样带）、`cal`（`Rawah` 间隔 `5,000` 行后段 `800` 条样带）、`val`（独立 **`Comanche Peak` 保护区 `1,000` 条带 64 行清空保护带的 16 格自然连续样带**，未经任何人工先验重采样）与 `confirm_holdout`（独立 `Neota` 保护区 `200` 条样带，`100% SEALED_NOT_RUN`）。独立统计单位为**单条物理隔离样带 `transect_id`（`N_val = 1,000`）**。

### 1.3 完整通信计费账本与必须击败的杀手基线

| 方案代号 | 编码选择机制与接收端状态 | 前向有效载荷 | 头部 / 反向反馈开销 | 对决目的 |
| :--- | :--- | :---: | :---: | :--- |
| `C0_NoMemory_Fixed` | `cal` 最优固定 1-bit 规则，接收端丢弃历史消息（$b_{t-1}\equiv b_0$） | `1 bit/步` | `0 bit` | 切断跨样本学习路径的因果零基线 |
| `KB1_BestFixed_Bayes` | `cal` 最优固定 1-bit 规则 + 在线无标签贝叶斯先验跟踪 | `1 bit/步` | `0 bit` | 最强静态单规则自适应接收基线 |
| `KB2_RoundRobin_0Fb` | 预定循环轮换探测 `(0,1,2,...)` + 在线无标签贝叶斯先验跟踪 | `1 bit/步` | `0 bit` | 零反馈均匀覆盖环境先验的强基线 |
| `Sched_MinPriorMSE` / `Online_MinPriorMSE` | 最小化 `cal` 预测先验估计平方误差 $\mathbb{E}\|\hat\pi - \pi\|_2^2$ | `1 bit/步` | 预定排程 `0 bit`；在线闭环单播计 `2 bit/步`（共享总线 `0 bit`） | **解释 A 代表方案**（检验更准的先验 MSE 是否反而损害分类） |
| `KB3_BoundaryWeighted` | **盲评解析杀手基线**：按未来消息光纤上的决策边界竞争间隔加权最小化先验误差 $L_{\mathrm{weighted}}$ | `1 bit/步` | `0 bit`（纯 `cal` 事前解析选择） | 检验低维边界加权统计量能否事前预测最优排程 |
| `Sched_MaxDecision` / `Online_BoundaryVoI` | 最大化 `cal` 预测任务效用 / 一步前瞻边界信息价值（权重 `1/1`） | `1 bit/步` | 预定排程 `0 bit`；在线闭环单播计 `2 bit/步`（共享总线 `0 bit`） | **解释 B 代表方案** |
| `C1_FullUpload_2Bit` | 完整上传三值本地预测 $\hat X_t\in\{0,1,2\}$ | `2 bit/步` | `0 bit` | 移除 1-bit 瓶颈对照，同时检验 `1 bit 前向 + 2 bit 单播反馈` 是否被 `2 bit 纯前向` 支配 |

### 1.4 前置门禁、主指标与改判/放弃条件

- **前置门禁**（在确认性检验前执行）：`G1` 跨划分共享卫星像素数与跨保护区交集严格为 `0`；`G2` 两轨道前端分类器在 `cal` 上超零输入基线率分别 $\ge +15\text{ pp}$ 与 $\ge +5\text{ pp}$，且 `val` 100% 全样本二次重复推理误差为 `0`；`G3` 自然样带非零差异独立单元数 $m \ge 15$。
- **主指标与判别门槛**：
  - `G4_landsat_mse_vs_decision_reversal`：在匹配末步探测规则下，`cal` 事前选出的决策导向排程相对 `MinPriorMSE` 排程在 `val` 上具有**更高的第三步后先验平方误差（$\Delta\mathrm{MSE}_3 > 0$），同时第四步分类准确率反而提升 $\ge +0.50\text{ pp}$（`1/200`）**，且宏块聚类 `95%` 单侧下界 `> 0`、单侧符号翻转 $p \le 0.025$。
  - `G5_cost_matrix_reversal`：保持信源、分类器与环境统计 100% 不变，仅将第四步类别 2 误判代价改为 `5/2 = 2.5` 时，`cal` 事前预测的最优历史编码前缀发生改变，且在 `val` 上相对对代价失明的 `MinPriorMSE` 降低第四步期望误判风险。
  - `G6_natural_transect_voi_beats_min_prior_mse`：在 `1,000` 条未经人工重采样的 `Comanche Peak` 自然样带上，`Online_BoundaryVoI` 相对 `Online_MinPriorMSE` 尽管最终先验平方误差更高（$\Delta\mathrm{MSE}_{\mathrm{final}} > 0$），全样带累计分类准确率仍显著提升 $\ge +0.30\text{ pp}$（`3/1000`），样带聚类单侧下界 `> 0` 且 $p \le 0.025$。
  - `G7_survives_zero_feedback_and_unicast_billing`：检验 `Online_BoundaryVoI` 是否同时超越零反馈 `KB2_RoundRobin_0Fb` $\ge +0.30\text{ pp}$ 且在计入 `2 bit` 单播反馈后未被 `C1_FullUpload_2Bit` 支配；**若单播反馈成本使 `2 bit` 纯前向上传占优，或零反馈轮换/固定加权已吸收主要收益，则如实收窄主张至共享广播总线或无反馈预定排程边界**！

---

## 二、`EXP-R16-02`（`P-3`）：发送端找得越仔细，接收端反而越容易误报吗？搜索过程本身值不值得传？

### 2.1 会改变去留的核心问题与竞争解释

在带宽受限的视觉问答/目标存在性核查链路中，发送端对问题 $Q$（“画面中是否存在 `<类别>`？”）从内部候选池 $\mathcal{S}_M$（规模 $M \in \{4, 64\}$）中评分挑选最相关的 `1` 个局部区域，连同完全相同的低清全局预览一起压缩为固定格式字节消息 $Z = (\hat I_{\mathrm{glob}}, \hat I_{k^*}, k^*)$ 发送给接收端：
- **解释 A（上下文缺失与全局工作点偏移）**：误报主要由局部裁剪丢失周边否定性上下文或整体固定判决阈值失配造成；固定传输内容与全局预览后，随机改变发送端搜索规模 $M=4\to 64$ 不应产生强于复制填充对照的独立误报跳升，或混合规模统一校准阈值（`Hidden_M`）即可消解搜索规模信息（$G_{\log} = \mathcal{L}_{\log}(Z,Q) - \mathcal{L}_{\log}(Z,Q,M) \approx 0$）。
- **解释 B（择优极值偏差与共享表征偏差耦合）**：固定全局预览与局部字节格式后，扩大独立搜索池 $M=4\to 64$ 会在真实负例（$Y=0$）上显著抬升接收端误报倾向（而将 `4` 个区域微平移复制 `16` 倍凑成 `64` 候选的 `Duplicate_4x16` 对照不产生同等抬升），且同源共享偏差接收机（`CLIP -> CLIP`）比跨架构异构接收机（`CLIP -> SigLIP2`）遭受更强的择优膨胀；进一步检验在**逐字节完全相同的已编码视觉消息 $Z$** 上，`1 bit` 真实搜索规模标记 `True_M` 是否具有正的留出集对数损失改善 $G_{\log} > 0$ 与等召回率误报下降，以及该收益能否被**零额外比特从消息推断 $M$（`KB1_Inferred_M`）**、**额外增加视觉 JPEG 字节（`KB2_ExtraVisualBytes`）**或**发送端经验极值分布去偏（`KB3_Sender_EV_Calibrated`）**完全吸收！
- **移除通信约束检验**：若无带宽限制直接上传完整高清原图 $I_{\mathrm{full}}$，接收端直接看到全部 64 个区域及完整否定上下文，发送端私有搜索规模变量消失（$I(Y;M\mid I_{\mathrm{full}},Q)=0$）。

### 2.2 数据集、100% 整集评估与独立原图聚类

1. **轨道 A（主控机制与字节计费轨道）——`DS-COCO2017-UNEXPOSED-R16`**：
   - 剔除全部 `1,226` 张历史暴露图像后，**100% 全量评估**锁定的 `cal = 160` 张独立原图（`320` 条配对查询）与 `val = 320` 张独立原图（`640` 条配对查询：每图 `1` 条带边界框真值正例 $Y=1$ + `1` 条仅由 `cal` 共现矩阵选出的零实例困难负例 $Y=0$），零子抽样！`confirm_holdout = 320` 张原图保持 `100% SEALED_NOT_RUN`。
2. **轨道 B（跨数据集外部人工显式核验困难负例轨道）——`DS-OPENIMAGES-HUMAN-HARDNEG-R16`**：
   - 经 SHA-256 与 $8\times 8$ 灰度余弦 $< 0.990$ 排雷（剔除 `14` 张近重复），**100% 全量评估**锁定的 `cal = 120` 张独立原图与 `val = 240` 张独立原图（`480` 条人工显式核验配对查询：每图 `1` 条人工核验 `Confidence=1` 正例 + `1` 条人工显式核验 `Confidence=0` 困难负例）！`confirm_holdout = 240` 张原图保持 `100% SEALED_NOT_RUN`。同时报告本域 `ood_cal` 校准与从 `COCO cal` **零样本跨数据集迁移校准**两套结果。
- **统计独立单位**：所有配对差值、对数损失增益 $G_{\log}$、Bootstrap 置信区间与符号翻转检验**严格按独立原始照片（`N_coco_val = 320`，`N_oid_val = 240`）聚类汇总**，绝不把同一张图的多条查询拆充独立样本量。

### 2.3 发送端空间搜索协议、真实 JPEG 字节消息与杀手基线账本

- **发送端冻结评分器**：`CLIP ViT-L/14` 末层值投影空间特征图（`MaskCLIP` 方式：单次 $224\times 224$ 前向提取 $16\times 16$ 空间令牌经 `v_proj -> out_proj -> post_layernorm -> visual_projection` 投影至文本共享空间，在 `[0, 2, 4, 5, 7, 9, 10, 12]` 八个起点上池化 $8\times 8 = 64$ 个重叠 $4\times 4$ 令牌窗口［对应原图 `35%` 边长局部框，中心均匀覆盖 `[0.175, 0.825]^2`］与问题文本计算余弦相似度）。
- **四组候选池对照**：
  1. `Pool_M4`：每张图按确定性分层随机从四个象限各抽 `1` 个候选（共 `4` 个独立候选），发送得分最高者；同时单独记录正例真实框落入 `Pool_M4` 的覆盖子集以排除覆盖率混淆；
  2. `Pool_M64`：搜索全部 `64` 个候选区域，发送得分最高者；
  3. **`Pool_Dup4x16`（盲评决定性复制填充对照）**：取 `Pool_M4` 的同 `4` 个基础区域，在原图上做 `16` 组 `{-3,-1,+1,+3} px` 微像素抖动生成 `64` 个近重复候选并取最高分发送（索引数同为 `64`，有效独立搜索规模仍约为 `4`！）；
  4. `Pool_Rand1`：从 `64` 个候选中均匀随机抽 `1` 个区域发送（无择优负对照）。
- **真实图像字节编码与两套冻结接收机**：
  - 标准视觉消息 $Z$：原图缩放至 $32\times 32$ 的内存真实 JPEG 字节流（质量 `q_glob = 35`）+ 选中局部区域缩放至 $96\times 96$ 的内存真实 JPEG 字节流（质量 `q_crop = 55`）+ `6 bit` 位置索引（计 `1 byte` 协议头），逐样本精确记录真实编码字节数！
  - 接收端仅读取解码后的 $(\hat I_{\mathrm{glob}}, \hat I_{k^*})$，分别测试**同源共享偏差接收机 `CLIP ViT-L/14`** 与**跨族异构接收机 `SigLIP2-B/16`**（两者提取全局预览与局部裁剪特征对问题文本的原始匹配分 $(s_{\mathrm{glob}}, s_{\mathrm{crop}})$）。
- **随机混合流量（每条查询独立以 $1/2$ 概率取 $M=4$ 或 $M=64$，筛选前严格满足 $I(Y;M)=0$）下的七种接收/信源方案对决**（全部逻辑回归校准参数仅在各自 `cal` 集使用 L2 正则 `C=1.0` 拟合）：
  1. `B0_Fixed_M4_Calibrated`（`+0 bit`）：假设固定低搜索规模校准的静态阈值/概率接收机（测量忽略 $M$ 扩大时的原始误报跳升）；
  2. `B1_Hidden_M`（`+0 bit`）：在混合 $M\in\{4,64\}$ `cal` 集拟合 $g(s_{\mathrm{glob}}, s_{\mathrm{crop}})$（已包含最优全局重定阈值与权重校准！）；
  3. `B2_Shuffled_M`（`+1 bit`）：在与 `True_M` 同容量的 $g(s_{\mathrm{glob}}, s_{\mathrm{crop}}, \mathbb{I}[M_{\mathrm{perm}}=64], s_{\mathrm{crop}}\cdot\mathbb{I}[M_{\mathrm{perm}}=64])$ 中喂入随机打乱的规模标记；
  4. **`P3_True_M`（`+1 bit` 搜索过程元信息）**：对**逐字节完全相同的视觉消息 $Z$** 附带 `1 bit` 真实搜索规模标记 $\mathbb{I}[M=64]$；
  5. **`KB1_Inferred_M_From_Z`（`+0 bit` 盲评杀手基线）**：接收端不花 `1 bit`，先用 `cal` 训练的推断器从已收消息特征 $(s_{\mathrm{glob}}, s_{\mathrm{crop}}, s_{\mathrm{crop}}-s_{\mathrm{glob}}, \text{crop\_bytes}, \text{pos\_radius})$ 预测 $\hat p(M=64\mid Z,Q)$，再送入同容量二阶段校准器；
  6. **`KB2_ExtraVisualBytes`（视觉加码对照，`+80 ~ +160 bit` 真实图像字节）**：不传 `1 bit` $M$，把局部裁剪 JPEG 质量从 `55` 提升至 `75`（实测每包多花数十字节 `>> 1 bit`！），检验多传视觉细节能否替代 `1 bit` 搜索过程标记；
  7. **`KB3_Sender_EV_Calibrated`（端侧极值去偏杀手基线）**：发送端利用 `cal` 负例上的经验极值分布 $\widehat F_{0,M}(s_{\mathrm{send}})$ 计算源端极值校准分 $\hat u_M = 1 - \widehat F_{0,M}(s_{\mathrm{send}})$ 并量化为 `4 bit` 发送（对比：① 仅发 `4 bit` 端侧校准分 vs 发视觉消息；② 视觉消息 + `4 bit` 未按 $M$ 校准的原始端侧分 vs 视觉消息 + `4 bit` 端侧极值去偏分 vs 视觉消息 + `1 bit` `True_M`）。

### 2.4 前置门禁、主指标与改判条件

- **前置门禁**：`G1` 跨划分及跨 COCO/OpenImages 文件 SHA-256 交集为 `0` 且近重复已排清；`G2` 两套接收机在 `cal` 上的基础二元准确率均超 `50%` 基线 $\ge +10\text{ pp}$ 且 `COCO val` 全量 `320` 张图二次重复推理差异为 `0`；`G3` 负例误报变化与对数损失对比的非零差异独立原图数 $m \ge 15$。
- **主指标与判别门槛**：
  - `G4_independent_search_inflates_fpr_beyond_duplicates`：在固定接收字节格式与固定 `M=4` 校准阈值下，真实负例（$Y=0$）误报率从 `Pool_M4` 到 `Pool_M64` 的增幅 $\Delta\mathrm{FPR}_{64-4} \ge +5.0\text{ pp}$（`1/20`），且显著高于复制填充对照 `Pool_Dup4x16` 的增幅（$\Delta\mathrm{FPR}_{64-\mathrm{dup}} \ge +3.0\text{ pp}$，原图聚类单侧下界 `> 0`，$p \le 0.025$）；
  - `G5_shared_bias_amplification`：检验同源共享偏差接收机（`CLIP -> CLIP`）的独立搜索负例得分抬升或误报增幅是否显著高于跨族异构接收机（`CLIP -> SigLIP2`）；
  - `G6_process_metadata_positive_cmi_gain`：在相同视觉消息 $Z$ 上，`P3_True_M` 相对 `B1_Hidden_M`（及 `B2_Shuffled_M`）在独立 `val` 集上取得可利用条件互信息（对数损失下降）$\widehat G_{\log} \ge 0.005\text{ nat}$（且原图聚类单侧下界 `> 0`，$p \le 0.025$），并在匹配 `B1_Hidden_M` 召回率的工作点上降低负例误报率；
  - `G7_survives_inferred_visual_and_sender_ev_baselines`：检验 `P3_True_M` 是否同时优于零比特推断 `KB1_Inferred_M_From_Z` 与多花数十比特的视觉加码 `KB2_ExtraVisualBytes`，并量化**端侧极值校准 `KB3_Sender_EV_Calibrated` 能吸收多少比例的过程元信息收益**（若 `KB3` 在源端无需暴露搜索规模或仅传校准分即吸收 $\ge 80\%$ 收益，则诚实将结论收窄为“搜索过程去偏必须做，但可在端侧极值校准层完成而无需把协议元数据固化到云端”！）。

---

<!-- R16_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP-R16-01": {
    "experiment_id": "EXP-R16-01",
    "num_classes": 3,
    "forward_bits_per_step": 1,
    "full_upload_bits_per_step": 2,
    "unicast_feedback_bits_per_step": 2,
    "laplace_pseudocount": "1/2",
    "rare_env_prob": "1/10",
    "common_env_prob": "9/20",
    "episode_len_short": 4,
    "transect_len_natural": 16,
    "asymmetric_crit_cost": "5/2",
    "online_voi_lookahead_weight": "1/1",
    "min_excess_over_baserate": "3/20",
    "min_discordant_units": 15,
    "min_meaningful_step4_reversal_pp": "1/200",
    "min_meaningful_natural_cum_gain_pp": "3/1000",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_one_sided": "1/40"
  },
  "EXP-R16-02": {
    "experiment_id": "EXP-R16-02",
    "coco_cal_photos": 160,
    "coco_val_photos": 320,
    "oid_cal_photos": 120,
    "oid_val_photos": 240,
    "pool_small_m": 4,
    "pool_large_m": 64,
    "dup_jitter_copies_per_base": 16,
    "crop_side_fraction": "7/20",
    "global_preview_px": 32,
    "local_crop_px": 96,
    "jpeg_quality_global": 35,
    "jpeg_quality_crop": 55,
    "jpeg_quality_crop_extra_visual": 75,
    "spatial_index_bits": 6,
    "process_metadata_bits": 1,
    "sender_calibrated_score_bits": 4,
    "min_excess_over_baserate": "1/10",
    "min_discordant_units": 15,
    "min_fpr_inflation_64_over_4": "1/20",
    "min_fpr_excess_over_dup": "3/100",
    "min_cmi_logloss_gain_nats": "1/200",
    "sender_ev_absorption_cap": "4/5",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_one_sided": "1/40"
  }
}
```
<!-- R16_EXECUTABLE_CONSTANTS_JSON_END -->
