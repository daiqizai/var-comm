# 第十三轮（第四周期第 1 轮：跨步流雅可比符号受挫与系统式模式感知布尔修复）阶段 4：零自由度预注册实验与单次留出确认协议

- **制定时间（严格早于首次 `--mode dev` 运行）**：`2026-12-29 (+08:00)`
- **适用范围与阶段 3 盲审裁决依据**：经阶段 3 独立 `xhigh` 反方盲审（[R13_adversarial_review.md](../reviews/R13_adversarial_review.md)，`2,907` 行，`cmd_exec = 0`）对阶段 2 入选的 7 项乱序匿名候选（`#1`–`#7`）完成代数打假与杀手基线压测后：
  - **当场淘汰归档 6 项（零算力浪费）**：
    1. `#1`（随时有效序贯 Ville e-过程极性反转）：在正常态占空比上限 $\tau = 0.40$ 与允许 `1-bit` 载荷的正确优化模型下，纯发 $B$ 超预算 `9.875` 倍不可行，精确极点最优解从低送达率 $AB_\tau$（`0.3138` nats/槽）切换至高送达率 $AC$（`1.5357` nats/槽），在 $\tau < 0.7282$ 全区间均满足 $P_T(\mathrm{Tx}) > P_N(\mathrm{Tx})$，“静默即危险”的负向心跳极性彻底消失；
    2. `#2`（扩散/流匹配迟到证据叉式分岔死锁与自适应加噪回退）：固定 $\beta$ 鞍结分岔阈值 $h_c(\beta) = \beta u - \operatorname{atanh}(u)$ 与临界逃逸系数 $\pi/\sqrt{u\delta}$ 代数成立，但在一维单调累积分布后验传输 $z_{\mathrm{new}} = F_{\mathrm{new}}^{-1}(F_{\mathrm{old}}(z_{\mathrm{old}}))$、直接事实 MAP $\operatorname{sign}(h)$ 与同剩余 NFE 全冷启动/局部更新基线下未建立稳定帕累托支配；
    3. `#3`（发送后未知组合查询下全局摘要 vs $k$-局部非线性编码的秩 1 界）：原一般上界在 $c = \frac{d^2 - s}{n(n-1)} < 0$ 时被显式有限反例 $n=25, s=2, d=0, k=8, M=X_1$（$G = 0.08 > 0.0566667$）直接推翻，且相同二阶空间相关系数 $\rho = 0.10$ 的两个对称源模型给出相反排序，扣除含噪基础全局总量（$\eta^2 \le 14.0625$）后 $d=5$ 优势亦消失；
    4. `#4`（多跳知识溯源超图星形 $F_S$ vs 三角形 $F_T$ 双重信道反转）：一阶逻辑三角形自然构造与激活比区间 $\frac{\sqrt{3}}{2} < \frac{q_T}{q_S} < 1$ 成立，但等长关系 ID（$q_S = q_T$）使双重反转精确消失，且四块等存储单块复制（$+2p^2(1-p)^2 = +7.03\text{ pp}$）完全覆盖原反转净差（`1.90 pp`）；
    5. `#5`（自回归多跳生成共享随机前缀多数表决反集中悖论）：推导出一般 $M$ 类别三票表决精确相图 $R_{\mathrm{share}} - R_{\mathrm{single}} = -\mathbb{E}_Z[A(p, r_Z)]$，但确定性边缘 MAP（`25.00%` 错误率 vs `32.81%–39.06%`）与 Top-$K$ 前缀概率质量聚合直接消解随机重采样的决策必要性；
    6. `#7`（擦除诱导对齐歧义下的序列 MAP 路径碎片化）：补齐三元定位弃权缺失代价 $\kappa$ 后，`O(T)` 全空白路径补集、固定关键词有限状态前向动态规划与同特征轻量二分类头直接解决任务。
  - **唯一有条件晋级阶段 4 零自由度实测项目 `#6`（固定系统式多步神经流跨步雅可比符号受挫与模式感知修复）**：
    - 盲审用奇偶双分量高能四环加叶图组合证明，将全体 $2^{16} = 65,536$ 个静态布尔修复函数的最优收益严格收紧为精确值 $G_{\mathrm{static}}^\star = 1 < \frac{2+\sqrt{2}}{3} = G_{\mathrm{aware}}^\star$（同时证明非系统式联合重编码 $(B_1,B_2,B_1,B_2;B_3)$ 下 $D_{\mathrm{static}}^\star = D_{\mathrm{aware}}^\star = D_8^\star \le 2-\sqrt{2} \approx 0.5858$）。
    - 为同时满足**盲审第 3.3–3.12 节主语音数字基准要求**与**总指令第 4.2–4.4 节零历史暴露独立确认集及跨域外部有效性铁律**，本阶段将 `#6` 预注册为两项严格零交集纯 CPU 家族实验（家族规模 $m = 2$，家族单侧 $\alpha_{\mathrm{Holm}} = \frac{1}{40} = 0.025$，首步门槛 $\frac{1}{80} = 0.0125$ 与盲审四项确认性假设 `H1..H4` 的 Bonferroni 单侧显著性水平 $\frac{0.05}{4} = \frac{1}{80} = 0.0125$ 完全一致）：
      1. **`EXP-R13-01`（主语音实验：`Google Speech Commands Full v0.02` 四个完整归档口语词 `left, right, seven, six`，按独立说话人 `speaker_id` 零交集划分，依总指令第 4.6 节如实声明代理限速适配并将无擦除语义准确率门禁等比提高至 2 倍随机猜测基线 `> 50%`）**；
      2. **`EXP-R13-02`（100% 零历史暴露跨域视觉实验：`German Traffic Sign Recognition Benchmark (GTSRB)` 43 类真实道路标志物理轨迹库，`1,307` 个独立物理路牌 `TrackID`，无擦除准确率门禁 `> 20% = 8.6x` 随机基线）**。

---

## 一、先行系统式接口审查与实验前字节级 Git 锁仓清单

1. **先行系统式接口需求（满足盲审第 3.1–3.2 节与第 3.11 节第 1 条）**：
   - 在异构多接收端 / 渐进多步生成控制流广播中，四个普通时隙承载的原始步进控制位 $(Z_1, Z_2, Z_3, Z_4) \in \{\pm 1\}^4$ 需由低延迟步进执行器或兼容旧版渐进接收机在对应步 $i$ 到包时逐位直接消费（无全帧缓冲或全局八类 VQ 码本重映射），而高能力终端语义接收机同时读取公共基础条件 $C \in \{\pm 1\}^3$、未擦除原始步进位 $Z_{\bar{e}}$、擦除位置以及每组 1 bit 可靠修复位 $R \in \{\pm 1\}$ 重建完整终点语义分布 $Y(C, Z)$。
   - **不可豁免的接口边界对照**：本协议在两项实验中均强制同步求解并单列非系统式联合重编码基线 $(B_1, B_2, B_1, B_2;\, B_3)$（基于 `design` 集拟合的八类加权终点向量量化器），精确量化“保持系统式原始步进位”的接口代价，绝不隐瞒联合重编码可彻底消除自适应差距的理论边界。
2. **受字节级实验前 Git 锁仓约束的核心协议、划分证书与求解器清单（严禁在首次 `--mode dev` 运行后修改任何一字节）**：
   - `rounds/round13/protocols/R13_S4_PREREGISTERED_PROTOCOL.md`
   - `rounds/round13/audits/R13_split_verification_report.json`
   - `scripts/prepare_and_verify_r13_datasets.py`
   - `experiments/r13_exact_stats.py`
   - `experiments/exp_r13_01_flow_jacobian_frustration/flow_frustration_core.py`
   - `experiments/exp_r13_01_flow_jacobian_frustration/run_exp_r13_01.py`
   - `experiments/exp_r13_02_gtsrb_flow_frustration/run_exp_r13_02.py`
   - **纯展示绘图脚本显式分离声明**：`scripts/plot_r13_diagnostic.py` 仅读取已锁定的 JSON/CSV 渲染诊断图，不列入求解器字节冻结清单。
3. **上一轮全部法医审计发现（`R12-F01..F24`）工程闭环**：
   - 零 SciPy 硬依赖与纯内存自检、`R12-F04` 预算守恒与因果信息可见性断言分离、`R12-F11` `frozen_params_dev.json` 全张量无占位符序列化与 `confirm_holdout` 零重拟合、`R12-F12` 锁仓前确认集独立簇样本量与门禁兼容核验（`207 >= 200` 与 `260 >= 200`，且 $2^{-200} \ll \frac{1}{80}$）、`R12-F15` 先校验留出集 SHA-256 后激活消费锁的双态原子门禁、`R12-F16` 父子派生 RNG 台账、`R12-F17` 非负严格整数计数与 `NaN/Inf` 拒绝、`R12-F18` `R13_EXECUTABLE_CONSTANTS_JSON` 双向有理数核验及 `R12-F24` `dyadic_float64` 显式精度标签均已由 [r13_exact_stats.py](../../../experiments/r13_exact_stats.py) 自检通过。

---

## 二、双模态公开数据源、跨轮血缘透明披露与预锚定留出集封存规则

所有 `*_confirm_holdout.json` 在 `--mode dev` 及阶段 5 `dev` 法医审计期间保持 **100% 零打开、零读取、零哈希触碰**；对应 SHA-256 摘要由 [R13_split_verification_report.json](../audits/R13_split_verification_report.json) 事前加密锚定：

| 实验归属 | 数据集键名与标识 | 独立源统计单位与四段零交集划分（`fit / design / val / confirm_holdout`） | `dev` 清单 SHA-256 / 预锚定 `confirm_holdout` SHA-256 |
| :--- | :--- | :--- | :--- |
| `EXP-R13-01`（主语音流） | `sc10_flow` (`DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002`) | 独立说话人 `speaker_id`（共 `2,365` 人、`6,456` 条首录音）：`fit = 1,185` 人 (`3,238` 条，`mod 10 in 0..4`)，`design = 472` 人 (`1,324` 条，`5..6`)，`val = 472` 人 (`1,268` 条，`7..8`, `>=200`)，`confirm_holdout = 236` 人 (`626` 条，`9`, `>=200`) | `dev`: `1ccf73214ba0c04584ca82f83c2c816ea40d431e6d59f176bd81163d9a5c64e9`<br>`holdout`: `8b9aa12bcf80e9ccc79b1614aa98e06bacdc0cd29142aa884b67be2e1ac38ec0` |
| `EXP-R13-02`（零历史暴露跨域视觉流） | `gtsrb_flow` (`DS-EXT-GTSRB-TRACKS`) | 独立物理道路标志 `track_uid = cXX_tYYYYY`（共 `1,307` 个物理标志，每标志唯一中心帧 ROI）：`fit = 524` (`mod 10 in 0..3`)，`design = 262` (`4..5`)，`val = 261` (`6..7`, `>=200`)，`confirm_holdout = 260` (`8..9`, `>=200`) | `dev`: `daae64498086ccd1f62e939a7b7ec78b779fe5349753d9e1a9f6b0b73ae2dc21`<br>`holdout`: `d9a0101625d8ca59ae4284c08f0a2883210be1f323cdda132bcf470f7e226373` |

- **双阶段零交集切分说明与历史血缘透明披露**：
  1. 盲审第 3.3 节在单阶段框架下建议按字典序说话人编号 `mod 10` 切分为 `0..5 / 6..7 / 8..9`。为在本项目的阶段 4（`dev`）与阶段 5（`confirm_holdout`）双阶段隔离架构下确保 **`val` 与 `confirm_holdout` 零说话人交集且各自均满足 `>= 200` 独立源单位硬门禁**，在运行任何模型前事前固定 `sc10_flow` 为 `0..4 (fit, 1,185 人) / 5..6 (design, 472 人) / 7..8 (val, 472 人) / 9 (confirm_holdout, 236 人)`，固定 `gtsrb_flow` 为 `0..3 (fit, 524 路牌) / 4..5 (design, 262 路牌) / 6..7 (val, 261 路牌) / 8..9 (confirm_holdout, 260 路牌)`。
  2. **代理限速合规适配与历史血缘透明披露（执行总指令第 4.6 节）**：容器网络代理对 `storage.googleapis.com` 单连接限速 `< 500 kB/s`（并发 Range 请求超时、`datasets-server.huggingface.co` 连接超时），本地完整版 `speech_commands_full_v002` 已完整解压官方 `left, right, seven, six` 四类全说话人录音（`> 2,200` 名独立说话人，满足 `val >= 200` 与 `confirm_holdout >= 200`）；为严守第三节“不降低标准”，四分类下的无擦除模型准确率门禁按与十分类 `20% / 10% = 2.0x` 完全相等的随机猜测倍数收紧至 **`> 1/2 = 50%`**（随机猜测 `25%` 的 `2.0x`）。同时经只读扫描前十二轮全部 `*_dev.json` 清单（零触碰任何历史留出集），我们在逐说话人 CSV 中显式记录 `historical_dev_exposed_flag` 并输出未暴露子群分层指标，并引入在前十二轮 **100% 从未读取过任何一帧** 的全新公开物理路牌轨迹集 `DS-EXT-GTSRB-TRACKS`（43 类，`EXP-R13-02`）共同构成晋级家庭。

---

## 三、冻结的确定性特征、四步神经 ODE、精确布尔搜索与环受挫下界技术规格

1. **400 维确定性特征与仅基于 `fit` 的 7-bit 主成分中位数二值化（盲审第 3.4 节）**：
   - `EXP-R13-01`（`16 kHz` 单声道 16-bit PCM）：短于 `16,000` 点右侧补零、长于 `16,000` 点取中心 `16,000` 点，切为 `20` 个互不重叠 `800` 点窗；每窗实数 FFT 取第 `1..400` 个正频率功率和按连续 `20` 频点分为 `20` 组，计算 $\log(1 + \text{band\_power})$ 得 `400` 维双精度向量。
   - `EXP-R13-02`（`P6` RGB 物理标志中心帧）：按官方标注裁剪 `[Roi.Y1:Roi.Y2, Roi.X1:Roi.X2]`，按 `L = (0.299 R + 0.587 G + 0.114 B)/255` 转为亮度后通过精确二维区间面积重叠矩阵池化为 `20 x 20 = 400` 维双精度向量（零外部图像插值库依赖）。
   - 仅用 `fit` 集估计特征均值、标准差及确定性符号规范化 SVD 前 7 主成分与各主成分中位数，将样本映射为公共基础条件 $C \in \{\pm 1\}^3$（`3 bit`，对所有方案统一计费）与系统式步进控制位 $Z \in \{\pm 1\}^4$（`4 bit`）。
2. **四步神经 ODE 固定训练与跨步解析雅可比（盲审第 3.4–3.5 节）**：
   - 隐维度 $H = 16$，$h_0 = A C$，$h_i = h_{i-1} + \frac{1}{4}[V \tanh(U h_{i-1} + P C + e_i) + b_i Z_i]$（$i=1..4$），$Y(C, Z) = \operatorname{softmax}(W h_4 + d)$。
   - `PCG64(1306)` 初始化权重 $(A, U, V, P, B, W) \sim \mathcal{N}(0, 0.1^2)$，偏置 $(E, d) = 0$；按 `fit` 集 128 种离散状态的精确类别计数表执行 `600` 次双精度全批量 Adam 更新（`lr = 0.01, beta1 = 0.9, beta2 = 0.999, eps = 1e-8`），仅取第 600 步终态模型（`0 GPU 小时`），并用中心有限差分双重校验反向传播梯度与连续跨步雅可比 $v_i(C, Z) = \frac{\partial Y(C, Z)}{\partial Z_i}$。
   - 若冻结模型在评估集上的独立源单位平衡无擦除分类准确率未达 2 倍以上随机基线门禁（`EXP-R13-01` 四分类 $\le \frac{1}{2} = 50\%$，`EXP-R13-02` 四十三分类 $\le \frac{1}{5} = 20\%$），直接判定模型未形成有效语义表示并终止确认推断（`G2`）。
3. **全部 `65,536` 静态布尔函数、24 种固定交织、模式感知、反馈资源补偿、联合重编码与环受挫下界 $L_{\mathrm{cert}}$（盲审第 3.6–3.9 节）**：
   - 仅使用 `design` 集带 $+\frac{1}{2}$ 伪计数的精确有理条件分布 $P_{\mathrm{design}}(Z = z \mid C = c) = \frac{2 N_{c,z} + 1}{2 N_c + 16}$ 构造公共条件均值解码器与查找表，并列最优统一取 16 位整数真值表最小值。
   - 完整精确求解 31 项冻结静态竞争方案（无修复、4 个单坐标函数、最佳单坐标、15 个非空线性奇偶最佳函数、固定顺序 `65,536` 最优布尔函数以及全部 `24` 种固定控制位排列 $\pi \in S_4$ 各自对应的 `65,536` 最优布尔函数），令测试集及每次自助重采样内的静态基准风险 $D_S = \min_{m \in \mathcal{S}_{\mathrm{static}}} D_m$，并施加保守的 `63/64` 反馈资源补偿 $D_{\mathrm{static}}^+ = \frac{63}{64} D_S$。
   - 同步评估冻结模式感知修复风险 $D_A$（分别为 $W_0 = \{\{1,2\},\{3,4\}\}$ 与 $W_1 = \{\{2,3\},\{4,1\}\}$ 在 `design` 集上精确搜索 `65,536` 布尔函数）、向接收端公开编码模式选择的独立 `50/50` 模式打乱负对照 $D_{\mathrm{shuffled}}$、基于 `design` 集 `PCG64(130602)` 64 次重启加权 `k-means++` 与单点交换精化的非系统式联合重编码八类 VQ 基线 $(B_1,B_2,B_1,B_2;B_3)$、解析正负对照（$v_4 = 135^\circ \implies G_{\mathrm{static}}^\star = 1, G_{\mathrm{aware}}^\star = \frac{2+\sqrt{2}}{3}$；$v_4 = 45^\circ \implies |G_{\mathrm{aware}}^\star - G_{\mathrm{static}}^\star| < 10^{-10}$），以及沿 `16` 个闭合环按切片中心雅可比符号精确计算的环受挫最低损失 $L_{\mathrm{ring}}$ 与 $L_{\mathrm{cert}} = \max(0, L_{\mathrm{ring}} - (D_A - D_{\mathrm{free}}))$（运行时逐条件强制核验 $D_{\mathrm{static,oracle}} - D_{\mathrm{free}} \ge L_{\mathrm{ring}}$）。

---

## 四、四项共主确认性检验（`H1..H4`）、`19,999` 次独立簇自助法与八重硬门禁（`G1..G8`）

采用 `B = 19,999` 次按独立源单位（说话人 `speaker_id` 或物理路牌 `track_uid`，每位单位权重严格相等）的聚类自助法（`PCG64(1306001)`），在每次重采样内部从头重算全部 31 项冻结静态基线的最小值 $D_S^{(b)}$ 与环受挫证书 $L_{\mathrm{cert}}^{(b)}$。四项共主检验均执行 Bonferroni 单侧显著性门槛 $\alpha_{\mathrm{step}} = \frac{0.05}{4} = \frac{1}{80} = 0.0125$（第 250 阶次序统计量与 `1.25% / 98.75%` 分位数取保守端，且全部四项与 `G1..G8` 必须同时通过方可申请阶段 5 留出集解封）：

1. **`H1`（扣除 `1/64` 反馈补偿且对抗全部 24 种固定交织后的净归一化改善）**：$((63/64) D_S - D_A) / D_0$ 的单侧 `98.75%` 保守置信下限 $> \frac{1}{100} = 0.01$ 且 $p_{\mathrm{boot}} < \frac{1}{80}$（`G5`）；
2. **`H2`（模式打乱负对照相对真实模式感知的归一化风险差）**：$(D_{\mathrm{shuffled}} - D_A) / D_0$ 的单侧 `98.75%` 保守置信下限 $> \frac{1}{100} = 0.01$ 且 $p_{\mathrm{boot}} < \frac{1}{80}$（`G6`）；
3. **`H3`（可证明环受挫损失占无修复风险比例）**：$L_{\mathrm{cert}} / D_0$ 的单侧 `98.75%` 保守置信下限 $> \frac{1}{200} = 0.005$ 且 $p_{\mathrm{boot}} < \frac{1}{80}$（`G7`；若总体模式收益显著但 $L_{\mathrm{cert}} / D_0$ 未过门槛，核心受挫机制主张直接否决）；
4. **`H4`（真实类别标签 Brier 风险非劣检验）**：$\mathrm{Brier}(\hat{Y}_A, Y_{\mathrm{true}}) - \mathrm{Brier}(\hat{Y}_{S^\star}, Y_{\mathrm{true}})$ 的单侧 `98.75%` 保守置信上限 $< \frac{1}{200} = 0.005$ 且 $p_{\mathrm{boot}} < \frac{1}{80}$（`G8`）；
5. **前置有效性与数学门禁 `G1..G4`**：`G1` 评估集独立源单位数 $\ge 200$；`G2` 无擦除模型平衡准确率超过预注册门槛（`EXP-R13-01` $> \frac{1}{2} = 50\%$，`EXP-R13-02` $> \frac{1}{5} = 20\%$）；`G3` 解析受挫与非受挫对照精确复现 $1$ 与 $\frac{2+\sqrt{2}}{3}$；`G4` 严格因果信息可见性与比特预算守恒（零未来擦除对泄漏、测试集零参与码本设计）。

---

## 五、协议有理数常数与可执行代码双向核验机读块（闭环 `R12-F18`）

<!-- R13_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R13_01": {
    "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002",
    "num_classes": 4,
    "feature_dim": 400,
    "pca_total_bits": 7,
    "public_base_bits_C": 3,
    "systematic_control_bits_Z": 4,
    "reliable_repair_bits_R": 1,
    "mode_persistence_groups": 64,
    "static_compensation_factor": "63/64",
    "design_pseudocount": "1/2",
    "ode_hidden_dim": 16,
    "ode_steps": 4,
    "ode_adam_lr": "1/100",
    "ode_adam_updates": 600,
    "ode_init_std": "1/10",
    "ode_init_seed": 1306,
    "vq8_design_seed": 130602,
    "cluster_bootstrap_seed": 1306001,
    "cluster_bootstrap_iters": 19999,
    "min_independent_units_gate": 200,
    "min_clean_acc_gate": "1/2",
    "sesoi_H1_net_gain": "1/100",
    "sesoi_H2_shuffled_diff": "1/100",
    "sesoi_H3_cert_ring_loss": "1/200",
    "ni_H4_brier_increment": "1/200",
    "alpha_bonferroni_step": "1/80",
    "alpha_family_holm_one_sided": "1/40"
  },
  "EXP_R13_02": {
    "dataset_id": "DS-EXT-GTSRB-TRACKS",
    "num_classes": 43,
    "feature_dim": 400,
    "pca_total_bits": 7,
    "public_base_bits_C": 3,
    "systematic_control_bits_Z": 4,
    "reliable_repair_bits_R": 1,
    "mode_persistence_groups": 64,
    "static_compensation_factor": "63/64",
    "design_pseudocount": "1/2",
    "ode_hidden_dim": 16,
    "ode_steps": 4,
    "ode_adam_lr": "1/100",
    "ode_adam_updates": 600,
    "ode_init_std": "1/10",
    "ode_init_seed": 1306,
    "vq8_design_seed": 130602,
    "cluster_bootstrap_seed": 1306001,
    "cluster_bootstrap_iters": 19999,
    "min_independent_units_gate": 200,
    "min_clean_acc_gate": "1/5",
    "sesoi_H1_net_gain": "1/100",
    "sesoi_H2_shuffled_diff": "1/100",
    "sesoi_H3_cert_ring_loss": "1/200",
    "ni_H4_brier_increment": "1/200",
    "alpha_bonferroni_step": "1/80",
    "alpha_family_holm_one_sided": "1/40"
  }
}
```
<!-- R13_EXECUTABLE_CONSTANTS_JSON_END -->
