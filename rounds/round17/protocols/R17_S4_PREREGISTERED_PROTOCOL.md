# 第 17 轮（开放科研探索第 2 轮）机制判别实验预注册协议（`R17_S4_PREREGISTERED_PROTOCOL.md`）

- **所属轮次**：`round17`（零预设开放科研探索第 2 轮，暨第五周期 `R17–R20` 首轮）
- **盲选与初排 Git 锚点**：`5706adef23f0b1bfdedb12801439ae16e7c13769`（阶段 A/B 逐字节恒等冻结于查历史之前）· [R17_OPEN_TOPIC_SELECTION_RECORD_zh.md](../reports/R17_OPEN_TOPIC_SELECTION_RECORD_zh.md) · [R17_S2_blind_initial_review.md](../reviews/R17_S2_blind_initial_review.md) · [R17_dedup_and_literature_matrix.md](../literature/R17_dedup_and_literature_matrix.md)
- **前置数据零交集与留出集封存证书**：[R17_split_verification_report.json](../audits/R17_split_verification_report.json)（SHA-256 `b2bd0e6fb0957359bcf120df78b1f3f3dc7f8b51cfcf47111d061b865a092eab`；本轮四套确认集与历史全部确认集均 `100% SEALED_NOT_RUN`）
- **预注册实验族（2 项盲选零重合新题 + 1 项显式单列的 R16 跟进因果拆解）**：
  1. **`EXP-R17-01`**（源自盲选提案 [P-1](../proposals/R17_BLIND_P1_future_interpreter_alignment_anchor.md)，盲评初排第 1［`89/100`］、查重后第 1）：**未来接收端解释规则未知时，牺牲直接任务比特保留零直接任务价值对应参照特征的跨样本收益、随批量 $n$ 的「丢弃 $\to$ 保留 $\to$ 再丢弃」非单调反转及对决随机投影统计对齐杀手基线**；
  2. **`EXP-R17-02`**（源自盲选提案 [P-4](../proposals/R17_BLIND_P4_feedback_learning_contraction_failure.md)，盲评初排第 2［`88/100`］并列第一梯队、查重后第 2）：**标量行动奖励反馈下静态任务充分约简（Armstrong 2026-10 定理 1）的去混杂失效、动作探索不可辨识性、下步到达率 $s$ 反转及对决盲评 `1-bit / 2-bit` 发送端跨轮记忆因果编码杀手基线**；
  3. **`EXP-R17-03`**（**显式单列的第 16 轮 `EXP-R16-02` 跟进轨道，绝不冒充本轮盲选发现**）：**精确 `1:1` 问题类别平衡（纯文本先验恒为 `50.00%`）下，择优裁剪通信 `4-bit` 发送端统计量的 `2 × 2` 正交因果消融（整图全局上下文 vs 孤立裁剪 × JPEG 压缩前 vs 压缩后 + 多区域竞争间隔）**。
- **方法学硬性加固（闭合 `R16-F36, F37, F43, F44`）**：全部程序通过 `HoldoutZeroAccessMonitorR17` 在进程级拦截 `builtins.open / io.open / Path.open` 并扫描 `/proc/self/fd` 验证确认集零打开；通过 `time.perf_counter_ns()` 强制前置门禁 `G1..G3` 先于确认性门禁 `G4..G7` 执行并在前置失败时自动熔断晋级请求；统一报告 `lcb_97p5_one_sided` / `ci95_two_sided` 及精确 `1/2^m` 功效。全程在 32 线程 CPU（`CUDA_VISIBLE_DEVICES=""`，`0.000` GPU 小时）确定性离线运行。

---

## 一、`EXP-R17-01`（盲选 `P-1`）：应不应该为未来未知接收端保留今天无用的参照信息？

### 1.1 会改变去留的核心问题与竞争解释

当发送端必须在未来接收端的辅助观测解释规则 $T \in \{0,\dots,7\}$ 确定之前，将一批 $n$ 条观测不可逆地压缩进总计 `5n bits`（平均 `5 bits/条`）的固定预算时：
- **解释 A（直接任务证据主导 / 通用随机投影充分）**：已知 $T$ 时几乎不提供额外任务预测价值的段内时间相位参照特征（$|\Delta\mathrm{Acc}_{\mathrm{direct}}| \le 1.0\text{ pp}$）不应挤占有限的直接任务码本比特；或者即便需要跨端对齐，盲评提出的**固定预算随机投影参照 + 最优统计对齐 + 参照比例搜索（`KB1_RandomProj_StatAlign_CalSearch`）**已能完全吸收结构化对应参照的收益。
- **解释 B（跨样本解释规则辨认与有限块长非单调相图）**：当接收端拥有未知部位与极性的辅助传感器流 $V_{1:n}$ 时，在少量 $k < n$ 条记录上用 `5-bit` 跨传感器时间–运动学对应参照 $B_i$ 替换直接任务码字，虽牺牲了这 $k$ 条记录自身的躯干任务载荷，却帮接收端辨认出整批共用的解释规则 $\hat T$，从而在**其余 $n-k$ 条未被替换的任务记录上产生显著准确率跃升**（打乱跨端配对后该跨记录收益坍缩）；且随着批量 $n$ 从小到大，全批平均准确率增益呈现**「小批量不划算（$n=2$ 为负）$\to$ 中批量净胜（$n=16$ 为正）$\to$ 大批量弱线索自辨认后再次不划算（$n=128$ 为负）」**的非单调双反转！
- **移除通信约束检验**：当允许每批传输 `5n + 5k bits`（同时保留全部任务码字与参照码字）或预先告知真实规则 $T$（`KnownRule_Oracle`）时，上述比特争夺与双反转消失。

### 1.2 双轨道数据、独立源单位与事前预算锁定

1. **轨道 A（精确有限块长定理与 `65,536` 映射穷举核验）**：使用精确有理数 `Fraction` 复算 $n \in \{1,\dots,200\}$ 下 $R_A(n)=\frac{3}{8}e_n$、$R_B(n)=\frac{1}{2n}$ 与盲评全局最优下界 $R^\star_{\mathrm{LB}}(n)=\min(\frac{1}{2n},\frac{3}{8}e_n)$，核验优势区间 $4 \le n \le 132$ 及 $n=2$ 时全部 $4^8=65,536$ 种定长映射全局最小风险 `3/20 = 0.15`。
2. **轨道 B（真实 5-IMU 人体穿戴多传感器阵列验证 —— `DS-EXT-UCI-DAILY-SPORTS-256`）**：
   - 严格按独立人类个体切分：`fit = [p1, p2]`（`2,280` 段，拟合躯干 36 维统计特征 `19` 类分类器、32 中心 `5-bit` 任务码本、四肢分类器与跨端对齐似然模型）、`cal = [p3, p4]`（`2,280` 段，**事前锁定**各批量 $n \in \{2,4,8,16,32,64,128\}$ 下的预测最优参照条数 $k^\star_{\mathrm{cal}}(n) \in \{0,1,2,4\}$，严禁看 `val` 选 $k$！）、`val = [p5, p6]`（`2,280` 段，在每名受试者内部切分为**严格零重叠、零共享片段的独立多动作批次**：主评估点 $n=16$ 共 **`142` 个完全不相交批次**［`p5` 71 批 + `p6` 71 批］，同时单列 `p5` 与 `p6` 个体级结果）。`confirm_holdout = [p7, p8]` 保持 `100% SEALED_NOT_RUN`。

### 1.3 前置门禁、主指标与改判条件

- **前置门禁**：`G1` 跨划分受试者与文件摘要交集为 `0` 且运行时确认集零打开；`G2` `cal` 上纯 `5-bit` 躯干码字准确率超 `1/19` 随机基线 $\ge +20.0\text{ pp}$ 且 `val` 全量 `2,280` 段二次推理零差异；`G3` 主工作点 $n=16$ 非零差异独立批次数 $m \ge 15$。
- **确认性门禁**：
  - `G4`（跨记录扩散与对应性证伪）：在主工作点 $n=16$，已知真实规则 $T$ 时附加参照特征的直接准确率绝对变化 $\le 1.0\text{ pp}$（确认近零直接任务价值），而在未知 $T$ 时替换 `1` 条参照使**其余 `15` 条未替换记录**准确率相对 `B0_AllTask` 提升 $\ge +1.0\text{ pp}$（`97.5%` 单侧下界 `> 0`，$p \le 0.025$），且显著高于随机打乱批次内对应关系的 `C2_Shuffled_Correspondence` $\ge +1.0\text{ pp}$；
  - `G5`（随批量 $n$ 的非单调双反转）：固定 1 条参照（`k=1`）相对 `B0_AllTask` 的全批净增益在 $n=2$ 为负、在 $n=16$ $\ge +0.50\text{ pp}$、在 $n=128$ 重新转负；
  - `G6`（`cal` 事前预测预算净胜且跨两名未见受试者同向）：`cal` 事前选出的 $k^\star_{\mathrm{cal}}(16)$ 在 `val` 上全批准确率超越 `B0_AllTask` $\ge +0.50\text{ pp}$（单侧下界 `> 0`，$p \le 0.025$），且在 `p5` 与 `p6` 上均正向胜出；
  - `G7`（击败盲评随机投影统计对齐杀手基线）：`P1_CalSelected` 在 $n=16$ 全批准确率超越同等 `5n bits` 预算与同套 `cal` 预算搜索的 `KB1_RandomProj_StatAlign_CalSearch` $\ge +0.50\text{ pp}$（单侧下界 `> 0`，$p \le 0.025$）。**若 `KB1` 吸收大部分收益，则诚实将主张收窄为“有限样本跨端参数辨认开销摊销”，不宣称特定语义参照结构独有！**

---

## 二、`EXP-R17-02`（盲选 `P-4`）：静态任务充分约简在奖励反馈学习下的失效与发送端记忆对决

### 2.1 会改变去留的核心问题与竞争解释

当远端控制器仅观察所选动作/路径 $A_t$ 的标量奖励或总时延反馈 $Y_t$（Bandit 反馈）并在线跟踪持久路径拥塞状态时，一项对所有单步动作相对成本差严格抵消（$Y_t(a)-Y_t(a')$ 中恒等消去，按 Armstrong 2026-10 定理 1 属可安全删除的冗余维度）的共同基线冲击 $U_t$：
- **解释 A（静态相对遗憾充分 + 有限发送端记忆完全消解）**：如盲评第 3.3 节在二动作二元乘性模型中所证，只要允许发送端保留 **1 比特或 2 比特跨轮私有记忆**（因果编码器 $W_{t+1}=f(X_{t+1}, \mathrm{mem}_t)$），就能在不牺牲首轮任务精度的前提下于次轮顺带恢复反馈去混杂信息，从而消解“首轮牺牲任务特征传基线特征”的冲突！
- **解释 B（多动作信道饱和下的去混杂瓶颈与换码探索必要性）**：① 在固定静态约简编码下，单纯增加**动作探索**产生的压缩反馈日志分布在 $q=0$ 与 $q=0.5$ 间全变差距离严格为 `0`（必须靠**信源换码探索**解锁可辨识性）；② 当动作数扩展至 $K=4$ 条路径且前向控制信道饱和于 `2 bits/步`（`4` 个码字恰被单步四选一局部最优路径占满）时，跨轮记忆因果编码器若要在第 $t+1$ 步捎带上一轮基线冲击 $\mathrm{mem}_t$，仍被迫在每步挤占第 $t+1$ 步的局部路径分辨率（且在擦除信道 $s<1$ 下承担延迟跨轮丢包风险），检验无记忆去混杂编码 `P4_Deconfounded_NoMem` 与因果记忆编码 `KB1_Causal_1Bit_SenderMemory` / `KB2_Causal_2Bit_AdaptiveMemory` 在受控 $K=4$ Bandit 及真实 `ScionPathML` 四路径遥测流上的真实胜负！

### 2.2 双轨道数据、时间护城河与计费对齐

1. **轨道 A1 & A2（精确二动作闭式/KL 可辨识性证明 + 受控 $K=4$ 多臂 `2-bit/步` 信道饱和实验）**：精确验证 $s^\star = 5/9$、盲评 1-bit 记忆 `1.060 > 1.045`、纯动作探索全变差距离 `TV == 0/1`（精确有理数零！），并在 $K=4$、`2 bits/步`、`20,000` 条配对轨迹上横跨 $s \in \{0.25, 0.50, 0.75, 1.00\}$ 对比 `B0_StaticContraction`、`P4_Memoryless_Deconfounder`、`KB1_Causal_1Bit_Memory`、`C1_Delayed_Feedback` 与 `C2_Unconstrained_3Bit`。
2. **轨道 B（真实 SCIONLab 多路径网络遥测 —— `DS-EXT-SCIONPATHML-MULTIPATH`）**：
   - 严格隔离剔除 `2025-07-16` 前全部 `9,973` 条预运行记录；在北美走廊 `18-ffaa:1:11e5` 与瑞士走廊 `17-ffaa:1:11e4` 四路径顺序探测流上，各以 `12` 轮（$\ge 6$ 小时）时间清空护城河隔离 `fit`（`240` 轮，仅用于估计 10% 分位静态传播地板、基线冲击分位数与局部探测噪声尺度）、`cal`（`240` 轮，选择 EWMA 步长 $\alpha$）与 `val`（`280` 轮 = **`28` 个互不重叠的 10 轮时间块**，每块配对 `16` 组探测噪声与擦除掩码）。`confirm_holdout`（`240` 轮）保持 `100% SEALED_NOT_RUN`。
   - **严格 `2 bits/步` 预算对齐**：`B0_StaticContraction_NoMem`、`P4_Deconfounded_NoMem`、`KB1_Causal_1Bit_SenderMemory`、`KB2_Causal_2Bit_AdaptiveMemory` 与 `C1_Delayed_Feedback` 每轮前向控制载荷严格同为 `2 bits`（`4` 码字），远端仅观察所选单路径实测总超额拥塞成本 $Y_t = c_{t,A_t}$（ms）；`C2_Unconstrained_4Bit` 单列计 `4 bits/步`。

### 2.3 前置门禁、主指标与改判条件

- **前置门禁**：`G1` 7 月 16 日前 `9,973` 条记录 100% 排除、跨划分零重叠且运行时确认集零打开；`G2` `cal` 多路径选择非坍缩且 `val` 全量 `28` 时间块二次回放差异为 `0`；`G3` $s=1.00$ 下非零差异独立时间块数 $m \ge 12$。
- **确认性门禁**：
  - `G4`（受控 $K=4$ 静态约简失效与到达率 $s$ 符号反转）：受控 $K=4$ `2-bit/步` 下，`P4 - B0` 在 $s=0.25$ 为负、在 $s=1.00$ $> +0.02$，且延迟反馈对照下退回负值；
  - `G5`（纯动作探索精确零可辨识 vs 信源换码探索正 KL）：精确概率分布核验纯动作探索下 $q=0$ 与 $q=0.5$ 压缩日志全变差距离严格等于 `0/1`，而换码探索下 $\mathrm{KL} > 10^{-4}\text{ nat}$；
  - `G6`（真实 `ScionPathML` 遥测流反馈去混杂有效）：在 $s=1.00$ 的 `28` 个真实 `ScionPathML` 验证时间块上，`P4_Deconfounded_NoMem` 相对静态约简 `B0_StaticContraction_NoMem` 降低平均超额拥塞成本 $\ge 0.10\text{ ms}$（时间块聚类单侧下界 `> 0`，$p \le 0.025$）；
  - `G7`（正面裁决盲评因果记忆编码杀手基线）：检验无记忆 `P4_Deconfounded_NoMem` 是否同时显著优于 `KB1_Causal_1Bit_SenderMemory`（节省 $\ge 0.10\text{ ms}$，单侧下界 `> 0`，$p \le 0.025$）及 `KB2_Causal_2Bit_AdaptiveMemory`！**若 `KB1` 或 `KB2` 优于或追平 `P4`，则如实判定盲评反方预测成立——即“静态约简确实遗漏反馈去混杂基线，但 1–2 bit 发送端因果记忆足以在不牺牲首步分辨率的前提下吸收该冲突”，将科学结论精确锚定于记忆–反馈–码率替代律！**

---

## 三、`EXP-R17-03`（显式 R16 跟进轨道）：`50.00%` 精确类别平衡下的 `4-bit` 端侧统计量 `2 × 2` 正交消融

### 3.1 会改变去留的核心问题与 `2 × 2` 正交设计

在双图同问题对称配对将纯问题名称先验准确率数学锁死在 `50.000000%`（消除 `R16-F32`）之后，固定同一选中局部区域 $k^\star$（`M=64`）与**逐字节完全相同的视觉 JPEG 数据包 $Z=(\hat I_{\mathrm{glob},32\text{px},q35}, \hat I_{k^\star,96\text{px},q55}, k^\star)$**，对附加的 `4-bit`（16 档，`cal` 上按配对 `GroupKFold(5)` 折外分位量化，闭合 `R16-F29/F30`）发送端分数做严格 `2 × 2` 正交因子分解：

| 因子 1：空间上下文范围 \ 因子 2：图像有损压缩状态 | **压缩后（`Post-JPEG q=55`）** | **压缩前（`Pre-JPEG` 原始高分辨像素）** |
| :--- | :--- | :--- |
| **孤立局部裁剪（`Isolated Crop`，零周边上下文，送入 CLIP 整塔 CLS）** | **`Cell_00`（`IsoCrop_PostJPEG_4b`）**<br>解码后 $96\times 96\ q=55$ 孤立裁剪分位化（同源 CLIP 接收端零新视觉信息，仅测 16 档非线性变换；异构 SigLIP2 接收端测同裁剪跨骨干集成） | **`Cell_01`（`IsoCrop_PreJPEG_4b` · 杀手基线 1）**<br>未压缩原始高分辨孤立局部框直通 $224\times 224$ 评分（零整图上下文，纯测 `96×96 q=55` 丢失的局部高频细节） |
| **整图全局自注意力（`Full-Image MaskCLIP` $16\times 16$ 特征图池化同一窗口 $k^\star$）** | **`Cell_10`（`FullImg_PostJPEG_4b`）**<br>整图经 $224\times 224\ q=55$ JPEG 压缩解码后提取整图稠密特征池化窗口 $k^\star$ | **`Cell_11`（`FullImg_PreJPEG_4b` · R16 端侧统计量）**<br>原始未压缩整图提取稠密特征池化窗口 $k^\star$（同时保有整图全局上下文与压缩前像素） |

另测两项竞争假说与成本基线：
- **`FullImg_Margin_4b`（`+4 bits` 多区域竞争对比间隔）**：$s_{11}(k^\star) - \mathrm{median}_{\|c_j - c_{k^\star}\|_\infty > 0.35} s_{\mathrm{full,pre}}(j)$（检验“相对同图背景非重叠区域的显著度间隔”是否进一步优于原始绝对峰值 `Cell_11`）；
- **`KB_ExtraJPEG_Visual`（`q_crop: 55 -> 75`，`+0` 元数据比特，如实计量实测新增数千视觉 JPEG 比特，闭合 `R16-F20`）** 及 **纯 `4-bit` 零图像端点（`Pure4b_*`）**。

### 3.2 六套评估组合、逐查询全量落盘与确认性门禁

- **六套完整评估组合**（全部逐查询原始分数、`4-bit` 档位 `0..15`、所有模型预测概率、实际 JPEG 字节数与全部校准器权重/分位边界 100% 落盘 CSV 与 `frozen_params_dev.json`，闭合 `R16-F24, F25, F26, F31, F35`）：`COCO CLIP`、`COCO SigLIP2`、`OpenImages CLIP`、`OpenImages SigLIP2` 以及 **`COCO cal -> OpenImages val` 零样本跨集迁移（`CLIP` 与 `SigLIP2`）**。所有配对 Bootstrap 与符号翻转严格按**独立双图配对 `pair_id`（`COCO val = 160` 对 / `320` 张独立原图；`OpenImages val = 120` 对 / `240` 张独立原图）**聚类。
- **前置门禁**：`G1` 与 `R1–R16` 零重合、库内及跨库 $8\times 8$ 灰度余弦全对 `< 0.990` 且运行时确认集零打开；`G2` 四组域内套件 `cal` 视觉基线 `B1` 准确率全部超 `50%` 基线 $\ge +12.0\text{ pp}$（`>= 62.0%`，闭合 `R16-F04`）且 `COCO val` 全量 `1,600` 项端到端分数二次重复推理零误差（闭合 `R16-F35`）；`G3` 两库非零差异独立配对数 $m \ge 15$。
- **确认性门禁**：
  - `G4`（零文本先验混杂下端侧 `4-bit` 收益跨双库成立）：不看图像的 `B0_TextQueryPrior` 在两库 `val` 准确率均 $\le 50.00\%$，同时 `Vis + Cell_11 (4b)` 相对纯视觉 `B1` 在 `COCO CLIP` 与 `OpenImages CLIP` 上对数损失均下降 $\ge 0.010\text{ nat}$ 且 `97.5%` 单侧下界 `> 0`；
  - `G5`（全局上下文因子严格超越孤立裁剪 JPEG 前局部细节）：`Cell_11 - Cell_01`（固定压缩前原始像素不变，纯测整图全局上下文与稠密特征贡献）在 `COCO CLIP` 与 `OpenImages CLIP` 上均 $\ge +0.005\text{ nat}$ 且单侧下界 `> 0`（`COCO` $p \le 0.025$）；**若 `Cell_01`（孤立高分辨裁剪）已解释绝大部分增益而 `Cell_11 - Cell_01` 不显著，则直接推翻“整图全局自注意力上下文”解释，收窄为“局部 JPEG 压缩前高频保真摘要”！**
  - `G6`（跨骨干架构 `SigLIP2` 与跨数据集零样本迁移存活）：`Vis + Cell_11 (4b)` 在异构接收机 `COCO SigLIP2`、`OpenImages SigLIP2` 及 `COCO -> OpenImages` 零样本跨集套件上单侧下界全部 `> 0`；
  - `G7`（击败多花数千比特的 `q=75` 视觉加码基线）：在全部四组域内套件上，仅加 `4 bits` 的 `Vis + Cell_11` 对数损失严格优于多花数千比特的 `KB_ExtraJPEG_Visual`（单侧下界全部 `> 0`）。

---

<!-- R17_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP-R17-01": {
    "experiment_id": "EXP-R17-01",
    "num_classes_uci256": 19,
    "bits_per_segment": 5,
    "task_codebook_size": 32,
    "num_candidate_receiver_rules": 8,
    "primary_medium_batch_n": 16,
    "small_batch_n": 2,
    "large_batch_n": 128,
    "laplace_pseudocount": "1/2",
    "min_excess_over_baserate": "1/5",
    "min_discordant_units": 15,
    "min_unreplaced_gain_pp": "1/100",
    "min_whole_batch_gain_pp": "1/200",
    "max_known_rule_direct_anchor_gain_pp": "1/100",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  },
  "EXP-R17-02": {
    "experiment_id": "EXP-R17-02",
    "num_paths_k": 4,
    "forward_bits_per_step_k4": 2,
    "unconstrained_bits_per_step_k4": 4,
    "exact_p4_crossover_s": "5/9",
    "k4_persistence_q": "4/5",
    "block_len_scion": 10,
    "local_probe_noise_scale_frac": "3/4",
    "min_excess_over_baserate": "1/20",
    "min_discordant_units": 12,
    "min_cost_saving_ms": "1/10",
    "n_k4_mc_episodes": 20000,
    "n_scion_paired_draws_per_block": 16,
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  },
  "EXP-R17-03": {
    "experiment_id": "EXP-R17-03",
    "coco_cal_pairs": 80,
    "coco_val_pairs": 160,
    "oid_cal_pairs": 60,
    "oid_val_pairs": 120,
    "pool_m64": 64,
    "crop_side_fraction": "7/20",
    "global_preview_px": 32,
    "local_crop_px": 96,
    "full_postjpeg_px": 224,
    "jpeg_quality_global": 35,
    "jpeg_quality_crop": 55,
    "jpeg_quality_crop_extra_visual": 75,
    "spatial_index_bits": 6,
    "sender_score_bits": 4,
    "oof_folds_cal": 5,
    "min_excess_over_baserate": "3/25",
    "min_discordant_units": 15,
    "min_logloss_gain_nats": "1/100",
    "min_global_context_share_over_prejpeg_iso": "1/200",
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": "1/40"
  }
}
```
<!-- R17_EXECUTABLE_CONSTANTS_JSON_END -->
