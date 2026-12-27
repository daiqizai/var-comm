# 第一轮阶段 4：预注册小规模真实实验协议（在查看任何实验结果与留出集前锁定）

- **锁定时间**：2026-12-27 22:25 (+08:00)
- **前置审查依据**：`rounds/round1/reviews/R1_adversarial_review.md`（盲态反方审查 `shell_exec_count = 0`）
- **实验席位分配**：共 4 个完全不同的科学问题（旧项目直接续作 = **0 项**）：
  - **正式席位 1（`EXP-R1-01`）**：状态化视频语义接收机“当前显示”与“长期记忆写入”解耦及等均值锚点等待分布翻转（反方顺位 #1）
  - **正式席位 2（`EXP-R1-02`）**：无答案条件下离散多跳/冗余知识的语义交互符号预测与相关擦除分组（反方顺位 #2）
  - **条件席位 3（`EXP-R1-03`）**：自然时间顺序下接收端受限生成修复算力的因果最优停止与均摊步数对决（反方顺位 #3）
  - **实证证伪席位 4（`EXP-R1-04`）**：真实扫描票据 `CORD-v2` 上反方致命基线对“有限校验候选搜索负收益（#2）”与“受限单事实编码反转（#5）”的实证裁决
- **数据铁律**：所有调参、阈值拟合与现象初筛**仅允许读取 `datasets/manifests/*_dev*.json`**；`*_confirm_holdout*.json` 在阶段 5 代码、权重、阈值与种子全部哈希锁定前**严禁读取**！
- **执行前冻结权重清单（零结果接触前登记）**：
  - `EXP-R1-01`：本地冻结 `VQ-VAE` (`vae_ch160v4096z32.pth`) + 冻结 `DINOv2 ViT-S/14` (`dino.pth`)；
  - `EXP-R1-02`：外部冻结抽取式阅读器 `deepset/tinyroberta-squad2`（`model.safetensors`，311 MB）；
  - `EXP-R1-03`：本地冻结 `VQ-VAE` + `VAR-d16` (`var_d16.pth`) 10 尺度自回归生成补全（粗尺度 `0..4` 共 55 token 可靠锚定，细尺度 `5..9` 共 625 token 丢包后由接收端自回归生成；同场对比单次满算力 `gen=10` [625 生成 token] vs 反方致命基线 `Equal-Split Strict` [`gen=8`, 两次各 200 生成 token] 与 `Equal-Split Generous` [`gen=9`, 两次各 369 生成 token]）；
  - `EXP-R1-04`：冻结 `PP-OCRv4` (`RapidOCR` ONNX 文本检测与识别引擎) + `SciPy HiGHS` 精确线性规划求解器。

---

## 实验一：`EXP-R1-01`（视频持久记忆写入解耦与锚点等待分布耦合）

1. **独立源单位与数据**：官方 ETHZ `DAVIS-2017 480p` 带人工逐像素多实例真值掩码（`Annotations/480p/*.png`）的完整长序列（50–100 帧/段）。以**完整视频序列**为唯一独立统计分母（同一视频内多目标取序列级宏平均多实例 $\mathcal{J}$ IoU，绝不拆成多样本）。`dev` 为官方 `train` 集含多目标/遮挡序列（30 段），`confirm_holdout` 为官方 `val` 集全部 30 段（序列交集 = 0；注：因本地历史曾使用过 DAVIS 14 帧无掩码 RGB 缩略图，任何在此幸存的主张将在报告中明确标注“同基准全长真实多实例掩码确认，跨数据集视频泛化待下一轮外部源补测”）。
2. **真实模型与通信链路**：首帧由无损锚点人工实例掩码初始化冻结 `DINOv2 ViT-S/14` 空间特征记忆库；后续帧经冻结 `VQ-VAE` (`vae_ch160v4096z32.pth`) 潜空间无线块衰落/加噪重建后提取特征。
3. **可见信息与严格对齐**：在固定时间步 $t_0 \in \{6, 14, 22\}$ 注入受损帧传输，两条反事实分支输出**完全相同的第 $t_0$ 帧分割掩码**，唯一差异为是否将第 $t_0$ 帧特征写入持久记忆库（`write` vs `freeze`）。锚点在 $t_0 + D$ 到达并重置记忆，故受影响帧严格为 $k = 1, \dots, D-1$：
   - 信道 $C_A$（确定性锚点间隔 $D \equiv 4$，$\mathbb{E}[D]=4$）：$V_A = \sum_{k=1}^3 g_k$
   - 信道 $C_B$（双峰突发间隔 $D \in \{1, 7\}$ 等概率，$\mathbb{E}[D]=4$）：$V_B = \frac{1}{2}\sum_{k=1}^6 g_k$
4. **主指标与反方致命基线**：
   - 主指标：多实例前景分割 IoU（百分制 pp）的跨帧因果差 $g_k$、短期项 $S=g_1+g_2$、长期项 $T=\sum_{k=3}^6 g_k$、以及完整序列在线回放平均 $\mathcal{J}$ IoU 与最差 10% 序列尾部 IoU。
   - 对照组：`Never-Write` ($a_t=0$)、`Always-Write` ($a_t=1$)、`Best-Global-Fixed-EMA`、**反方致命基线 `Channel-Conditioned Confidence-Gated EMA`**（在 `dev` 上穷举 $\alpha_c \in \{0, 0.1, 0.25, 0.5, 1.0\}$ 与相似度置信度门限 $\tau_c$）、`Shuffle-Channel Control`（打乱 $C_A/C_B$ 分布标签）、以及 `Horizon-Risk-Aware Consolidation`（结合当前帧自一致性漂移代理与 $P(D>k\mid C)$ 预测期望净收益）。
5. **最小有意义改善与硬性放弃红线（Kill Criteria）**：
   - 若 `dev` 上平均短期收益 $S < +1.0$ pp·帧，或长期污染 $T > -2.0$ pp·帧，或 $V_A, V_B$ 未出现异号（或较小侧 $|V| < 2.0$ pp·帧）→ **判定机制不成立，立即淘汰**；
   - 若在线策略相对 `Channel-Conditioned Confidence-Gated EMA` 的配对提升 $< +1.0$ pp·帧（或整序列 IoU 提升 $< +0.5$ pp 且 95% CI 跨零）→ **淘汰复杂策略，如实记录简单置信度 EMA 已足够**。

---

## 实验二：`EXP-R1-02`（无答案条件下离散多跳/冗余知识的交互符号预测与相关擦除分组）

1. **独立源单位与数据**：全新外部公开数据集 `xanhho/2WikiMultihopQA`（Apache-2.0），按独立问题且**支撑维基百科实体文章零交集**切分 `dev`（200 题）与 `confirm_holdout`（200 题）。为防止“全正交互”假象，每题构造 4 个定长语义包（统一截断/填充至相同字节预算）：涵盖**两跳互补情形**（跳 1 支撑段 + 跳 2 支撑段 + 2 干扰段）与**同跳冗余替代情形**（同一关键跳的两种分段/重述证据 + 2 干扰段），各占一半且发送端不获知该标签。
2. **真实接收机与参数记忆防泄漏审计**：冻结抽取式问答模型 `deepset/roberta-base-squad2`（`GPU 0`）。强制先跑：① 仅问题无上下文 $U(\varnothing)$；② 问题 + 2 干扰段；③ 答案实体反事实替换敏感度测试。
3. **信道与致命基线对齐**：4 个等长数据包放入 2 个独立衰落块（每块 2 包，块擦除率 $1-p=0.5$，所有分组方案的每包边际到达概率严格恒为 $0.5$，使用逐样本完全配对的块擦除抽样）：
   - `Random / Fixed-Interleave`
   - `Question-Relevance Top-Score Pairing`
   - `Cosine-Similarity Heuristic`（在 `dev` 选择高相似同包或异包的最优方向）
   - **反方致命基线 `Shared-Bridge-Entity Heuristic`**（无需训练：自动提取非题干命名实体/大写词组，共享桥接实体同包、高词面重叠分散）
   - **待测方案 `Sender Answer-Free Counterfactual Probing`**：发送端仅凭本地 4 段候选与问题，先用本地阅读器生成无真值伪答案 $\hat y_{\mathrm{TX}}$，在本地对 4 段做子集消融估计相对 $\hat y_{\mathrm{TX}}$ 的二阶交互 $\widehat{\Delta}_{ij}$，选择最大化 $\widehat{\Delta}_{i_1j_1}+\widehat{\Delta}_{i_2j_2}$ 的配对（零真实答案泄漏！）
   - `Shuffle-Pairing Control` & `Oracle-Sign Upper Bound`（诊断上界）。
4. **主指标与硬性放弃红线（Kill Criteria）**：
   - 主指标：问答 Token F1 与 Exact Match（EM）、无真值交互符号平衡预测准确率（Balanced Sign Accuracy）。
   - 放弃红线：① $U_{\mathrm{full}} - U(\varnothing) < 10.0$ pp EM → 接收机靠参数记忆，淘汰；② $|\Delta_i|>0$ 样本占比 $< 20\%$ 或 `Oracle-Sign` 较最佳固定规则增益 $< +3.0$ pp → 空间不足，淘汰；③ `Sender Counterfactual Probing` 平衡符号准确率 $< 60\%$，或相对最强结构化启发式（`Shared-Bridge-Entity` / `Cosine`）的配对 EM/F1 增益 $< +2.0$ pp → **淘汰复杂预测器，诚实归因于结构化启发式**。

---

## 实验三：`EXP-R1-03`（自然时序窗口下接收端受限生成修复算力的因果最优停止）

1. **独立源单位与数据**：严禁拼接重排单图！使用真实连续视频序列的自然时间顺序 4 帧滑窗（每段独立视频固定步长非重叠抽窗，按**独立视频序列**聚类 Bootstrap；`dev` 30 段视频 vs `confirm_holdout` 30 段视频，零交集）。
2. **真实廉价恢复 vs 重型生成修复**：发送端经低码率压缩传输每帧；当第 $t$ 帧丢包擦除时：
   - **廉价恢复（0 生成 NFE）**：利用前后/历史帧做时域线性潜空间插值解码；
   - **重型生成修复（固定预算 $B_{\mathrm{NFE}}$）**：调用冻结 `Stable Diffusion 1.5` 潜空间多步去噪精修（如单次 $N=4$ 步 DDIM 精修 vs 均摊两次各 $N=2$ 步 DDIM 精修！保留生成产生幻觉导致负收益 $r_{it}<0$ 的全部真实样本）。
3. **等丢包数非退化信道对与六臂对照**：
   - $C_1 = 0.8 P(\{1,2\},\{3,4\}) + 0.2 P(\{1,3\},\{2,4\})$ vs $C_2 = 0.2 P(\{1,2\},\{3,4\}) + 0.8 P(\{1,3\},\{2,4\})$（每时隙丢包率恒为 $0.5$，每窗口严格丢 $2$ 帧）。
   - 六臂对照（等总 NFE）：`First-Loss Greedy`、`Second-Loss Wait`、`Best-Fixed Causal`（`dev` 最优单信道盲策略）、`Channel-Conditioned Causal Stopping`（仅用当前因果可见帧间残差/运动代理 $\hat r_t$ 与信道类别 $C_k$，阈值在 `dev` 锁定）、`Shuffle-Channel Control`（打乱 $C_k$ 标签，保持底层丢包掩码不变）、**反方致命基线 `Equal-Split Half-NFE`**（两次丢包各分一半 DDIM 步数）。
4. **主指标与硬性放弃红线（Kill Criteria）**：
   - 主指标：窗口平均语义/感知失真（LPIPS 与 $1-\mathrm{DINOv2}$ 余弦）及最差 10% 窗口 CVaR。
   - 放弃红线：① 因果可见代理 $\hat r_t$ 与真实修复收益 $r_t$ 的 Spearman 秩相关 $< 0.20$；② 相对 `Best-Fixed Causal` 窗口失真改善 $< 2\%$ 且先知差距闭合 `< 10%`；③ `Shuffle-Channel` 保留原收益 $> 80\%$；④ **`Equal-Split Half-NFE` 持平或优于因果最优停止** → **立即淘汰离散单次停止主张**！

---

## 实验四：`EXP-R1-04`（真实扫描票据 `CORD-v2` 上对反方淘汰项 #2 与 #5 的实证裁决）

1. **目标**：不凭空采信或否定反方审查推导，直接在全新下载的外部真实扫描票据 `CORD-v2`（`dev` 100 张独立票据文档，CC-BY-4.0）上用冻结视觉-文本 OCR 模型 `microsoft/trocr-base-printed`（束搜索 $K=16$ 真实候选与对数似然）做两项快速裁决：
   - **子实验 4A（检验 #2 有限校验候选搜索）**：在低码率 JPEG/潜空间压缩票据金额裁剪图 + $b \in \{2,4,6,8\}$ 比特校验下，同场实测 `Naive First-Pass Hash`、`Bayes Risk-Calibrated Selective Acceptance`（反方致命基线 A）与 **`Direct Price Modulo-2^b Deterministic Residual`**（反方致命基线 B）。若基线 A 消除 $>80\%$ 的扩池负收益或基线 B 以同比特胜出，则以实证数据确认淘汰 #2。
   - **子实验 4B（检验 #5 感知边缘分布约束与 1-bit 编码反转）**：在 `CORD-v2` 票据真实双事实经验联合分布（如“高额账单告警”与“多件商品标志”）上穷举全部 $2^4=16$ 个确定性 1-bit 联合编码器 + 线性规划最优随机化解码器，扫描 $|q-p|\le\varepsilon$，实测“16 函数联合编码是否如反方反例所示严格支配单事实优先编码并抹平优先级翻转”。
