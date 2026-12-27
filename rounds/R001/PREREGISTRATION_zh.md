# R001 第四阶段：小规模真实配对实验预注册方案（PREREGISTRATION_zh.md）

> **预注册锁定时间**：`2026-12-27 22:46 (UTC+8)`（在任何 `dev_explore` 全量评测及任何 `holdout_confirm` 解锁之前写入）
> **反方审查淘汰记录**：第 3 阶段匿名反方审查从 7 项去重入围候选中直接淘汰 3 项（`Item-2` 被四状态联合 MAP 软译码吞噬；`Item-3` 被整数重算+短 CRC 检错回退吞噬；`Item-5` 在无噪/高信噪比下被近共线满秩编码 $a_{1,2}=(\cos\theta,\pm\sin\theta)$ 解析反例击穿全局秩一最优性），保留 **3 项核心晋级实验（`EXP-1`、`EXP-2`、`EXP-3`）** + **1 项真实对话数据库快速普查与刺客基线对决（`EXP-4`）**，共占用 4 个独立实验位（0 项旧项目续作，0 项沿用历史污染自然图像加载器）。

---

## 全局统计与防泄漏准则

1. **严格留出集物理隔离**：每项实验的数据源均按真实独立信源单位分组切分为 `dev_explore`（用于第四阶段机制验证、基线校准与门限拟合）与 `holdout_confirm`（物理隔离保存，第四阶段代码不读取该路径，仅对通过全部预注册门槛的 $\le 2$ 个幸存方向在第五阶段冻结代码/权重/阈值/种子后一次性评估）。切分脚本自动断言跨组源 ID 交集与内容摘要交集严格为 `0`。
2. **开跑前小批量自检（Preflight Check）**：每项实验先在 `n=4` 个开发样本上核验：（a）策略输入不含任何未来/真值标签泄漏；（b）高信噪比/完整证据极限下基线退化符合理论预期；（c）逐样本 `.jsonl` 日志聚合复算与主表误差 $<10^{-12}$。
3. **三方自适应对照与刺客基线**：所有含信道条件策略统一对比 `开发集最佳固定策略 (Best-Fixed)` vs `真实可见条件策略 (True-Visible)` vs `仅打乱适配条件的同一策略 (Shuffled-Condition)`，并强制同场迎战第三阶段反方审稿人指定的**零复杂 AI 刺客基线（Killer Baseline）**。
4. **独立信源单位统计**：所有均值、尾部指标与 2,000 次配对 Bootstrap 95% 置信区间均以**独立原始信源单位**为聚类重采样单元，严禁将同一信源的多次信道抽样或反事实配对膨胀为独立样本量。

---

## 实验一（`EXP-1`，对应匿名 `Item-6` / 第一层主 × 第二层局部可靠性）
### 等真实贝叶斯后验下的生成接收机罕见事实超额抹除检验

- **科学问题**：当生成式接收机结合上下文先验 $P(X\mid C)$ 与带噪潜空间无线观测 $Y$ 恢复真实门牌数字时，在**严格固定真实贝叶斯后验对数优势 $L^* = \Lambda(Y,\sigma_r^2) - S$** 的条件下，迭代先验引导去噪是否仍对高惊奇度罕见事实 $S = \log\frac{P(X=-1\mid C)}{P(X=+1\mid C)}$ 施加额外负偏置（$\beta_S = \left.\frac{\partial \operatorname{logit} q_G}{\partial S}\right|_{L^*, r} < 0$）？反方提出的**全局双权重重标定** $\sigma(a g + b S + d)$ 能否完全消除该效应，还是存在随局部信道可靠性 $r$ 系统变化的残余交互？
- **数据源与独立单位**：官方外部 `SVHN` 真实街景门牌数字图像（`26,032` 张，此前本地从未使用），按不重叠样本块与像素 SHA256 排重切分为潜编码器/先验训练区、`dev_explore` 与锁定的 `holdout_confirm`；每个测试簇执行**数字类别对称交换**（消除特定数字字形易读性混杂）。
- **可见信息对齐**：接收机仅观察带噪潜向量 $Y$、已知前缀上下文先验 $S$ 及可见分块噪声标准差 $\sigma_r \in \{0.6, 1.0, 1.6\}$（高/中/低可靠性），严禁接触真实类别 $X$ 或目标 $L^*$。
- **对照方案**：
  1. `Fidelity-ML`：无上下文先验的纯信道最大似然端点 $\sigma(\Lambda)$；
  2. `Exact-Bayes-MAP`：精确解析后验 $\sigma(\Lambda - S)$（理论参照）；
  3. `Uncalibrated-GenRx`：多步先验引导潜去噪接收机原始输出 logit $g$；
  4. `Killer-Global-Temp`：全局温度缩放 $\sigma(g/T + d)$；
  5. `Killer-Global-2Weight`（**反方头号刺客基线**）：全局双权重校准 $\sigma(a g + b S + d)$；
  6. `Adaptive-True-CSI`：利用真实可见局部可靠性 $r$ 的条件先验退火与可靠性分组校准；
  7. `Adaptive-Shuffled-CSI`：保持 $Y, S$ 不变，仅随机置换输入策略的可靠性标签 $\tilde r$。
- **主指标、预期方向、最小有意义改善（MMI）与放弃条件**：
  - **主指标**：（1）等后验惊奇度斜率 $\beta_S$；（2）相对精确后验的均方概率校准误差 $\text{Posterior-MSE} = \mathbb{E}[(q - \sigma(L^*))^2]$ 与固定 5% 普通误报率下的罕见事实召回率 `TailRecall@5%FPR`。
  - **预期方向**：未校准生成接收机 $\beta_S < 0$ 且随噪声强度变化；`Adaptive-True-CSI` 显著优于 `Killer-Global-2Weight` 与 `Adaptive-Shuffled-CSI`。
  - **MMI**：原始 $\beta_S \le -0.10$（95% CI 排除 0），且 `Adaptive-True-CSI` 相对 `Killer-Global-2Weight` 将 `Posterior-MSE` 相对降低 $\ge 10\%$（或 `TailRecall@5%FPR` 提升 $\ge 3.0\text{ pp}$），同时显著优于 `Adaptive-Shuffled-CSI`。
  - **放弃条件**：若类别对称交换后 $\beta_S \approx 0$，或 `Killer-Global-2Weight` 已消除 $>90\%$ 后验误差使局部 CSI 自适应残余收益低于 MMI，则判定反方双权重平凡解释成立，收缩或淘汰该主张。

---

## 实验二（`EXP-2`，对应匿名 `Item-1` / 第二层到达时序 × 第一层扩散动力学）
### 真实冻结 `Stable Diffusion 1.5` 渐进接收中的路径锁定迟滞与迟到证据失效

- **科学问题**：在真实冻结 `Stable Diffusion 1.5`（`VAE + UNet + DDIM`）接收机上，保持**最终收到的基础包 $Y_0$、异质分块衰落增强包 $Y_1$、总无线符号数以及 $Y_1$ 到达后的剩余去噪步数（`NFE_post = 10`）完全一致**，等待期提前执行更深的 DDIM 采样（`t_deep` vs `t_shallow`）是否会导致接收机对相反的迟到可靠颜色绑定证据失去响应（反事实失效率 $D(t) = P(\hat B_{\text{final}}^{(+)} = \hat B_{\text{final}}^{(-)})$ 上升）？仅靠可见分块 SNR $r_b$ 触发的局部重加噪能否击败反方的**直接潜覆盖（Direct Overwrite）**与**固定强度统一重加噪（Fixed Reset）**？
- **数据源与独立单位**：高对比双几何对象反事实配对图像场景（同组 `(Scene+, Scene-)` 形状、空间位置、纹理背景与全局颜色集合完全相同，仅左右对象颜色对调；独立统计单位为 `scene_group_id`），严格切分 `dev_explore`（80 组 = 160 图）与锁定 `holdout_confirm`（80 组 = 160 图，零参数/种子交集）。
- **可见信息对齐**：$4\times 32\times 32$ 潜空间按四个空间象限经历异质分块 SNR（两对象象限随机一强 `+10 dB`、一深衰落 `-4 dB`，背景象限随机分配）；接收机**无任何真值对象掩码**，仅可见各象限分块 SNR $r_b$。
- **对照方案**（到达后统一固定 `NFE_post = 10` 步 UNet 计算）：
  1. `Fidelity-Wiener`：分块 LMMSE 潜融合直接 `SD1.5 VAE` 解码（0 步 UNet）；
  2. `Wait-Then-Diff`：等待 $Y_1$ 到达后再开始 10 步 DDIM 生成（零提前生成迟滞基线）；
  3. `Naive-Inherit-Shallow`（提前 3 步）与 `Naive-Inherit-Deep`（提前 10 步）：直接继承缓存潜状态继续条件引导去噪；
  4. `Killer-Direct-Overwrite`（**反方刺客基线 A**）：不重加噪，按分块精度直接替换高可靠潜坐标后继续剩余去噪；
  5. `Killer-Fixed-Reset`（**反方刺客基线 B**）：到达时对全图施加开发集最优固定强度重加噪；
  6. `Placebo-LowSNR-Reset`：对等面积低 SNR/非主导象限施加同等重加噪（安慰剂对照）；
  7. `Adaptive-True-CSI-Reset`：按可见象限分块 SNR $r_b$ 自适应触发局部重加噪与一致性注入；
  8. `Adaptive-Shuffled-CSI-Reset`：保持 $(Y_0, Y_1)$ 不变，随机打乱四象限 $r_b$ 标签。
- **主指标、预期方向、MMI 与放弃条件**：
  - **主指标**：（1）反事实迟滞失效率 $D(t)$；（2）属性绑定错误率 $R_{\text{bind}}$ 及感知质量 `LPIPS`。
  - **MMI**：（a）机制存在性：`D(t_deep) - D(t_shallow) >= +0.10`；（b）策略必要性：`Adaptive-True-CSI-Reset` 相对 `Killer-Direct-Overwrite`、`Killer-Fixed-Reset`、`Placebo` 与 `Adaptive-Shuffled-CSI-Reset` 的绑定错误率绝对下降均 $\ge 5.0\text{ pp}$，且 `LPIPS` 退化 $\le 0.03$。
  - **放弃条件**：若 `D(t_deep) <= D(t_shallow)`（无迟滞），或 `Killer-Direct-Overwrite` / `Killer-Fixed-Reset` 已达到与 `Adaptive-True-CSI-Reset` 差距 $<2.0\text{ pp}$ 的纠错效果，则如实报告反方简单基线胜出并收缩/淘汰自适应重置主张。

---

## 实验三（`EXP-3`，对应匿名 `Item-4` / 跨领域信息价值停止 × 外部真实 `ChartQA`）
### 结构化图表数据渐进传输中的特定增强包信息价值停止 vs 字段依赖区间算术刺客基线

- **科学问题**：在真实外部官方 `ChartQA` 底层表格与人工数值问题（`val_human` + `test_human`）渐进传输中，基础包 $Z$ 提供粗量化数值与表头，两个等比特增强包 $(A, B)$ 分别精化互补单元格并经历非对称链路送达率 $(p_A, p_B) \in \{(0.9, 0.2), (0.2, 0.9)\}$。仅凭当前可见粗表 $Z$ 估计特定增强包纠错价值能否击败反方的**词面字段依赖 + 确定性区间算术（Interval Arithmetic）**刺客基线？
- **数据源与独立单位**：官方外部 `ChartQA`（从未在本地使用），按底层数据表 ID 及表格字节 SHA256 严格聚类分组为 `dev_explore` 与锁定 `holdout_confirm`（表级交集 = `0`）。
- **对照方案**（统一计入数据包比特预算与复合决策风险 $R = P(\text{回答且错}) + c_w P(\text{等待}) + c_r P(\text{拒答})$，$c_w = 0.08, c_r = 0.25$）：
  1. `Best-Fixed`：开发集最优固定动作（一律立即回答 / 一律等待 / 一律拒答）；
  2. `Scalar-Conf-Link`：仅按当前预测不确定性乘平均送达率 $\bar p \cdot \hat e_0(Z,q)$ 决定是否等待；
  3. `Killer-Interval-Dependency`（**反方头号刺客基线**）：利用词面匹配定位问题涉及的行/列单元格，传播粗量化精确上下界 $[v_{\min}, v_{\max}]$ 进行确定性区间判定（已唯一确定则立即回答，未消解则读取对应单元格所在增强包的真实送达率 $p_k$ 计算等待净收益）；
  4. `Adaptive-True-VoI`：基于可见粗表数值间距、算子类型与分包掩码预测各包条件风险下降 $\widehat{\Delta R}_k(Z,q)$ 并结合真实 $(p_A, p_B)$ 决策；
  5. `Adaptive-Shuffled-Link`：保持同一问题与基础包，交换输入策略的链路可达率 $(p_A, p_B) \leftrightarrow (p_B, p_A)$。
- **主指标、MMI 与放弃条件**：
  - **主指标**：复合选择性决策风险 $R$、链路交换下的正确决策反转率及相对事后最优的遗憾值。
  - **MMI**：`Adaptive-True-VoI` 相对 `Killer-Interval-Dependency`、`Scalar-Conf-Link` 与 `Adaptive-Shuffled-Link` 将复合决策风险 $R$ 相对降低 $\ge 5.0\%$（95% 按表分组 Bootstrap CI 排除 0）。
  - **放弃条件**：若零训练的 `Killer-Interval-Dependency` 已捕获 $\ge 95\%$ 收益（相对风险差距 $<5.0\%$），则裁定反方区间算术与字段依赖规则完全够用，直接归档淘汰复杂学习型停止器主张。

---

## 实验四（`EXP-4`，对应匿名 `Item-7` / 跨领域数据库原子性 × 外部真实 `MultiWOZ 2.2`）
### 多轮任务对话状态更新与真实数据库查询下的反事实交互 $\Delta_{ij}$ 普查及紧凑原子事务刺客对决

- **科学问题**：在官方外部 `MultiWOZ 2.2` 多轮对话与 7 个官方实体数据库的真实查询执行下：（1）多槽位同时更新时，$\Delta_{ij} = U_{11}-U_{10}-U_{01}+U_{00}$ 的真实正负分布如何？（2）计入紧凑二进制字典编码、字段位图与 CRC 校验开销后，基于可见上下文预测交互符号的分块映射能否击败反方的**紧凑事务序列化 + 全有或全无原子回滚（保留旧状态）+ 同预算重复/纠删保护**？
- **数据源与独立单位**：官方外部 `MultiWOZ 2.2`（`dev` 为 `dev_explore`，`test` 为锁定 `holdout_confirm`，按 `dialogue_id` 严格隔离，交集 = `0`）。
- **主指标、MMI 与放弃条件**：
  - **主指标**：（1）真实多槽位更新对的 $P(\Delta_{ij}>0), P(\Delta_{ij}<0), P(\Delta_{ij}=0)$ 实测比例及紧凑编码真实比特长分布；（2）相同物理信道预算下的数据库查询结果集合 `Query-F1` 与混合脏状态率。
  - **MMI**：非零交互对中正负双向均 $\ge 10\%$，且仅用发送前可见特征的 `Adaptive-True-BlockMap` 在等信道预算下 `Query-F1` 超越 `Killer-Atomic-Commit`、`Fixed-BlockMap`、`Independent-Interleave` 与 `Shuffled-BlockMap` 均 $\ge 2.0\text{ pp}$。
  - **放弃条件**：若实际紧凑二进制增量包绝大部分 $<128\text{ bits}$ 可直接装入单物理块，或 $\Delta_{ij}$ 高度单向，或 `Killer-Atomic-Commit` / 同预算保护追平至 $<2.0\text{ pp}$，则诚实归档淘汰。
