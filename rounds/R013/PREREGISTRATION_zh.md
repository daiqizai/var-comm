# R013 预注册实验与解析定理归档协议（第四循环第一轮）

- **轮次与状态**：`R013`（在触碰任何 `dev_eval` / `holdout_locked` 光子列联表之前完全冻结锁定）
- **基线提交起点**：`3a96c51c52290d0c9ba290089f6812c75dc45a6b`（分支 `feat/autonomous-semcom-labnew`）
- **阶段三盲态反方审查最终裁决**：
  - **淘汰 4 项**：`Item-2`（发送端预计算 $A_i\oplus X_i$ 绕过历史依赖且 `MOT17/20` $G \le 22 \ll 150$）、`Item-3`（单坐标 `2-bit` 统一见证 $f(X)=X(1)$ 同时分离四循环与三种双交换，且最小合法 `9 B` 帧内 `[8,2,5]` 码将错率压至 $<10^{-5}$）、`Item-4`（严格前缀嵌套下匹配逐层边际后零联合自由度，且 `1 B` 完整编号严格 Blackwell 统御）、`Item-6`（跨变量相关性 $\rho\ne 0$ 推翻对角观测矩阵最优性，且第一时隙已采 $A$ 缓存重传使曝光后反馈仍有正价值）。
  - **精确有限码长解析定理归档 3 项（零近似整数/有理数穷举验证，不占实证数据集配额）**：
    1. **`R013-Theorem-I`（`Item-1`，第一层+第二层）**：无协调双端双时相变化检测在同边际到达率 `1/2` 下的局部零误报认证 vs 互补 Hamming 综合症有限码长权衡（`144 B` 闭合账本；任意跨块联合编码逆界 $H(D^N\mid F,Y^N)\ge [1-h_2(1/16)]K_{\mathrm{tot}}$ 及 $q\ge 0.300714$ 充分域；单块任意非线性 `4-bit` 编码紧组合纤维覆盖逆界 $t\ge 3ks+4(s-2048)\implies a\ge \frac{3}{16}\max(K_X,K_Y)$，严格闭合精确相变点 $q^* = 2/7$ 与包络 $U^*(q)=\max\{4-2q,12q\}$；完整乘积支撑下零误报单点纤维不可能定理）。验证脚本与证书：`rounds/R013/scripts/verify_r013_theorems.py`、`rounds/R013/results/r013_theorems_certificate.json`。
    2. **`R013-Theorem-II`（`Item-5`，第二层）**：逐链路边际到达率 100% 恒等于 `1/3` 下的三接收端排列拓扑广播与实例 CSI 有限码长 Index Coding 分离定理（`49 B` 闭合账本；交换族 $\mathcal{T}$ 与循环族 $\mathcal{C}$ 在一切固定非线性广播编码下严格等价 $P_{\mathrm{fix}}(\mathcal{T})=P_{\mathrm{fix}}(\mathcal{C})\le \min\{1, \frac{5}{9}+\frac{2}{3}2^{L-2n}\}$；`10%` 误判 `9 B` 计费排列实例 CSI 在 $n=256$ 下实现 $P_{\mathrm{ad}}(\mathcal{T})=\frac{14}{15}+\frac{1}{15}2^{-256}$，较获赠全部 `41 B` 载荷的任意非线性固定广播净胜 $\ge +37.777778\text{ pp}$）。
    3. **`R013-Theorem-III`（`Item-8`，第二层）**：双向边际到达率恒为 `1/2` 下反向擦除相关性 $\theta = P(E_A=1,E_B=1)\in [0,1/2]$ 驱动的分布式双智能体协调相图与有限码率共同重构分离定理（`400 B` 闭合账本；`4,096` 种确定性团队策略精确有理数枚举证实在 $\mathrm{DSBS}(\rho)$ 下无限带宽最优效用呈三段非单调结构，兼容性临界点为 $\theta_c(\rho)=\frac{5}{4}-\frac{1}{2\rho}$ 且单向领导者 `FixedLeader_Self` 恒达平台 $1+2\rho$；在 $\theta=0,\rho=1/2$ 下 `0.375 bit/分区` 多数表决共同重构达 $145/64 = 2.265625 > 9/4 = 2.25 = U_\infty^*(1/2,1/2)$，超越正相关无限带宽端点的精确自然一致率窗口为 $\frac{1}{2}\le \rho < \frac{32}{47}\approx 0.68085$）。
  - **唯一获批进入阶段四实证+理论决战（`R013-EXP1`，`Item-7`，第一层核心语义表示与条件交互自由度 + 闭合多档位率失真/单包擦除期望风险审计）**：
    - **《固定边际与全局谱倾斜条件下，跨探测通道高能天体光子流时间–能量交互证据的有限字节保真边界》**（独占启用全新官方天体物理公开数据源 `DS-045`：NASA HEASARC Fermi GBM 爆发归档，与 `DS-001..DS-044` 零重合）。

---

## 一、`R013-EXP1` 竞争科学假设矩阵

本实验在严格闭合线字节预算 $B_{\mathrm{tot}}\in\{48, 96, 192\}\text{ B}$（主确认预算锁定 **`96 B`**）下，正面区分四个竞争机制假设：

| 假设代号 | 科学机制主张 | 可证伪定量预测 |
|---|---|---|
| **$H_M$（边际充分论）** | 光变曲线 $r$ 与积分能谱 $c$ 已耗尽跨探测通道可重复预测的时间–能量科学证据；局部计数波动主要是泊松散粒噪声 | 在 `96 B` 下，传输任何固定边际之外的条件交互信息相比最强纯边际预测器 `B01/B03` 改善 $< \delta_{\mathrm{MES}}=0.002$ |
| **$H_T$（全局/分段低阶谱倾斜充分论）** | 真实 GRB 存在跨通道可重复的时间–能量耦合（如硬到软单调谱演化），但 1–4 字节的全局双线性充分统计量 $U(X)$ 或双段硬度转折已吸干全部收益 | `GlobalTilt_Q16/Q32`（`B04/B05`）或分段硬度（`B06/B07`）显著击败纯边际基线，但多尺度局部交互编码较最强倾斜基线改善 $< \delta_{\mathrm{MES}}=0.002$ |
| **$H_L$（多尺度局部条件交互不可替代论）** | 多脉冲爆发、先兆–主暴硬度跳变与正负谱延迟跃迁携带正交于 $(r,c,U)$ 的局部条件交互证据 | 局部正交条件交互编码在 `96 B` 下显著击败最强边际与最强全局/分段倾斜基线（超 $\delta_{\mathrm{MES}}$ 且相对风险下降 $\ge 5\%$），且同时保持 $(r,c,U)$ 完全不变的受限轨道扰动 `I2` 显著削弱其跨通道预测增益（$>\delta_{\mathrm{int}}=0.001$） |
| **$H_C$（通用经典变换充分论）** | 局部交互虽有物理价值，但标准 `2D_Haar`、直接量化表、稀疏残差 `Combinadic+Rice`、`LowRank_IPF` 或 `KLT/PCA` 在同字节预算下已达到同等风险 | 即使 $H_L$ 击败 $H_M, H_T$，专用条件交互编码相对最强通用经典编码 `B08..B12` 未能跨越 $\delta_{\mathrm{MES}}=0.002$ |

---

## 二、数据源 `DS-045`、一级物理爆发实体聚类与物理时间戳铁律

1. **唯一官方公开数据源**：NASA High-Energy Astrophysics Science Archive Research Center (HEASARC) AWS Open Data 官方 Fermi GBM 爆发归档 `https://nasa-heasarc.s3.amazonaws.com/fermi/data/gbm/bursts/`（`2020–2024` 年度确认爆发目录，US Public Domain，与 `DS-001..DS-044` 零文件、零物理实体、零模态重合）。
2. **严格准入与同源排重（在切分前全局确定性执行）**：
   - 读取每目录官方 `glg_tcat_all_bn*_v*.fit` 主表头，严格要求 `CLASS == 'GRB'` 且 `OBJECT` 以 `'GRB'` 开头（100% 剔除 SGR、磁星重复暴、地球伽马闪 TGF、太阳耀斑、粒子沉降及类别不明触发，落实 `K03`）；
   - 严格要求星载触发掩码 `DET_MASK[:12]` 中至少包含 **`2` 个独立触发的 NaI 闪烁探测器**（`0..11` 号对应 `n0..nb`）；
   - **独立于待测交互结构的零偏见探测器锁定规则**：在星载触发掩码 `DET_MASK[:12]` 标记为 `'1'` 的 NaI 探测器集合中，确定性固定最小编号触发探头为发送端 $D_{\mathrm{tx}} = d_{(1)}$、次小编号触发探头为独立物理验证端 $D_{\mathrm{val}} = d_{(2)}$（完全不读取任何光子计数、能谱或谱延迟，彻底杜绝事后挑探头偏差；另设 `N3` 收发探头互换对称性审计）；
   - **全局传递时空聚类（防多集重触发与重复源跨划分泄漏）**：对全部候选触发计算传递闭包并查集（Union-Find），凡满足 $|\Delta\mathrm{TRIGTIME}| \le 86{,}400\text{ s}$（24 小时内多脉冲重触发）**或**（天空角距 $\Delta\theta_{\mathrm{sky}} < 3.0^\circ$ 且 $|\Delta\mathrm{TRIGTIME}| \le 7\times 86{,}400\text{ s}$）者强制合并为同一物理爆发实体簇 `burst_cluster_id`，每簇至多保留最早触发的 `1` 条标准记录。
3. **原生硬件物理微秒边界零跨箱构表准则（落实 `R012 F-03` 与 `K04`）**：
   - 从官方 `glg_ctime_n{k}_bn*_v*.pha` 二进制表逐行读取无符号整数光子计数 $\mathrm{COUNTS}_{r,j} = \mathrm{int64}(\mathrm{raw\_i2}_{r,j}) + \mathrm{int64}(\mathrm{TZERO1})$（$j\in\{0,\dots,7\}$ 对应 8 个原生能道，同时在元数据中完整记录两探头各自 `EBOUNDS` 物理 keV 边界以审计通道标定差异）及双精度物理时间边界 $t_r = (\mathrm{TIME}_r + \mathrm{TZERO4}) - \mathrm{TRIGTIME}$、$e_r = (\mathrm{ENDTIME}_r + \mathrm{TZERO5}) - \mathrm{TRIGTIME}$；
   - **严禁假设等步长网格，严禁按行号乘步长，严禁将跨越宏箱边界的原生箱按比例拆分或四舍五入归入整数网格！**
   - 锚定距离 $-2.048\text{ s}$ 最近的合法原生硬件行起点 $r_0$（在 $|t_r - (-2.048)| \le 0.30\text{ s}$ 的相邻奇偶起点中选择使触发切换块对齐 `0.512 s` 整数倍的唯一行；遵循 NASA Fermi GBM OGIP 规范，仅允许 $|t_r| < 0.30\text{ s}$ 处宽度 $<16\text{ ms}$ 且 `EXPOSURE > 0` 的星载模式切换冲刷子帧带 `QUALITY == 1` 标记，其余一切时刻严格要求 `QUALITY == 0` 且全窗口 `EXPOSURE > 0`），自 $r_0$ 起按连续相邻无间隙（$|t_{r+1}-e_r|\le 10^{-4}\text{ s}$）的整数个原生硬件行累加精确凑满 $M=32$ 个宽度满足 $|W_m - 0.512\text{ s}| \le 0.0025\text{ s}$ 的主爆发时间宏箱（覆盖约 $[-2.05\text{ s}, +14.34\text{ s})$ 共 $16.384\text{ s}$），得到整数列联表 $X^{\mathrm{tx}}, X^{\mathrm{val}} \in \mathbb{Z}_{\ge 0}^{32\times 8}$；
   - 同步在触发前安静段锚定 $t_{\mathrm{bg},0} \approx -22.528\text{ s}$，以完全相同的 `0.512 s` 整数原生硬件行规则提取 $32\times 8$ 预触发背景表 $X^{\mathrm{bg,tx}}, X^{\mathrm{bg,val}}$（供负对照 `N2` 使用）；
   - 强制要求：$D_{\mathrm{tx}}$ 与 $D_{\mathrm{val}}$ 的 32 个宏箱起止物理时刻逐箱一致（$\max_m |T^{\mathrm{tx}}_m - T^{\mathrm{val}}_m| \le 10^{-5}\text{ s}$ 且 $\max_m |E^{\mathrm{tx}}_m - E^{\mathrm{val}}_m| \le 10^{-5}\text{ s}$），两表总光子数均满足 $N^{\mathrm{tx}} \ge 256, N^{\mathrm{val}} \ge 256$，且所有原生行计数非负、总和精确守恒。任何不满足上述任一硬件边界条件的爆发在切分前直接剔除并登记原因。
4. **四池零重叠分层划分硬门槛**：
   - 清洗后独立物理爆发实体簇总数须满足 $G_{\mathrm{total}} \ge 550$，按（年份 $\times$ 总光子数四分位层）比例分层（`32% / 12% / 28% / 28%`）确定性切分为：
     - `dev_train`（模型/基线字典与回归权重拟合，$\ge 175$ 簇）、
     - `dev_cal`（编码模式与 $(B_{\mathrm{marg}}, B_{\mathrm{int}})$ 字节分配选择及阈值校准，$\ge 65$ 簇）、
     - `dev_eval`（阶段四开发集主评估，**硬下限 $G_{\mathrm{dev\_eval}} \ge 150$**，目标 $\ge 160$ 簇）、
     - `holdout_locked`（`0400` 只读密封独立确认集，**硬下限 $G_{\mathrm{holdout}} \ge 150$**，目标 $\ge 160$ 簇）；
   - 验证 `burst_cluster_id`、`bn_id`、`pha_sha256` 在四池之间两两交集严格为 `0`。

---

## 三、闭合线字节帧协议（`48 B / 96 B / 192 B`）

每个方法对每次爆发事件**仅发送唯一 1 个严格定长字节包**（长度恒等于 $B_{\mathrm{tot}}\in\{48, 96, 192\}\text{ B}$，主确认档 **`96 B`**），由独立纯字节解码器 `decode_packet(raw_bytes)` 在零侧信道条件下恢复预测所需表征：

| 字节区间 | 字段名 | 类型与字节数 | 说明 |
|---|---|---:|---|
| `0..7` | `wire_header` | `<HBBHH>` = **8 B** | `seq_id(2B)`, `pkt_type(1B)`, `aux_flags(1B)`, `payload_len(2B = B_tot - 8)`, `crc16_ccitt_false(2B)` |
| `8..15` | `anchor_met` | `>d` = **8 B** | 爆发窗口首宏箱物理起始时刻 `float64`（MET 秒） |
| `16` | `det_geom_tag` | `B` = **1 B** | `(tx_det_idx << 4) | geom_id`（`geom_id=0` 表示主表 $32\times 8$） |
| `17` | `mode_alloc_id` | `B` = **1 B** | 预先在 `dev_train/dev_cal` 冻结的有限配置表索引（唯一确定 $B_{\mathrm{marg}}, B_{\mathrm{int}}$ 与子编码格式） |
| `18 .. 18+B_marg-1` | `marginal_bytes` | **$B_{\mathrm{marg}}$ B** | 边际描述及全部边际尺度/总数参数（无任何免费浮点或免费总光子数 $N$！） |
| `18+B_marg .. 18+B_marg+B_int-1` | `interaction_bytes` | **$B_{\mathrm{int}}$ B** | 条件交互描述及全部残差尺度/索引参数 |
| 其余至 `B_tot-1` | `zero_pad` | **$B_{\mathrm{pad}}$ B** | 全零填充字节，严格满足 $18 + B_{\mathrm{marg}} + B_{\mathrm{int}} + B_{\mathrm{pad}} \equiv B_{\mathrm{tot}}$ |

- **有效载荷净空间**：`48 B` 档净剩 **`30 B`**（`240 bit`）；**`96 B` 主确认档净剩 `78 B`（`624 bit`）**；`192 B` 宽预算诊断档净剩 **`174 B`**（`1,392 bit`）。
- 另单列一项不计入闭合主竞赛的**纯机制诊断对照** `Diag_FreeExactMarginals`（仅用于隔离固定精确 $(r,c)$ 后的纯交互率失真曲线，严禁据其宣称闭合通信收益，落实 `K05, K16`）。

---

## 四、事后私有科学查询字典 $\mathcal{Q}$、精确超几何中秩标签与主次指标

1. **冻结 64 项多尺度矩形时间–能量查询字典 $\mathcal{Q} = \{(S_q, E_q)\}_{q=0}^{63}$**（发送端编码时完全不知地面事后查询哪个 $q$）：
   - **Q00–Q31（32 项局部脉冲–能段窗，$4\times 2$ 宏格）**：8 个不重叠 `2.048 s` 时间段 $S_t = \{4t, 4t+1, 4t+2, 4t+3\}$（$t=0..7$）$\times$ 4 个物理能段 $E_b \in \{\{0,1\}\text{ 软X}, \{2,3\}\text{ 中软}, \{4,5\}\text{ 中硬}, \{6,7\}\text{ 高能硬伽马}\}$；
   - **Q32–Q47（16 项中尺度演化窗，$8\times \cdot$ 宏格）**：4 个 `4.096 s` 四分位时间段 $\{0..7\},\{8..15\},\{16..23\},\{24..31\}$ $\times$ 4 个宽谱带 $\{\{0,1\}, \{2,3,4\}, \{4,5,6,7\}, \{5,6,7\}\}$；
   - **Q48–Q63（16 项瞬态主暴核心窗，$2\times \cdot$ 宏格）**：主触发核心区 `[-1.024 s, +7.168 s)` 内 8 个连续 `1.024 s` 双行时间窗 $\{2+2k, 3+2k\}$（$k=0..7$）$\times$ 2 个硬度二分带 $\{\{0,1,2\}\text{ 软带}, \{3,4,5,6,7\}\text{ 硬带}\}$。
2. **精确无近似超几何中秩验证分数（零正态近似）**：
   - 对验证探头 $X^{\mathrm{val}}$ 及其边际 $(r^{\mathrm{val}}, c^{\mathrm{val}}, N^{\mathrm{val}})$，对每个非退化查询 $q=(S,E)$（要求 $0 < r^{\mathrm{val}}_S < N^{\mathrm{val}}$ 且 $0 < c^{\mathrm{val}}_E < N^{\mathrm{val}}$），由精确有理递推 $\frac{P_0(T=t+1)}{P_0(T=t)}=\frac{(c_E-t)(r_S-t)}{(t+1)(N-c_E-r_S+t+1)}$ 计算精确条件超几何中秩分数：
     $$Y^{\mathrm{val}}_q = 2 P_0\!\left(T < T^{\mathrm{val}}_q \mid r^{\mathrm{val}}, c^{\mathrm{val}}\right) + P_0\!\left(T = T^{\mathrm{val}}_q \mid r^{\mathrm{val}}, c^{\mathrm{val}}\right) - 1 \in [-1, 1].$$
   - 解码器仅凭反序列化后的单个 `B_tot` 数据包输出 $\widehat{Y}_q \in [-1, 1]$（注意：解码器**不得**读取 $r^{\mathrm{val}}, c^{\mathrm{val}}$！）。
3. **主损失与主比较统计量**：
   - 单次物理爆发簇等权归一化平方损失：
     $$L_g = \frac{1}{|\mathcal{Q}_g|} \sum_{q\in\mathcal{Q}_g} \frac{(\widehat{Y}_q - Y^{\mathrm{val}}_q)^2}{4} \in [0, 1],$$
     配对改善 $D_g = L_g^{\mathrm{base}} - L_g^{\mathrm{cand}}$（正值表示候选降低风险）。
   - 次指标：（a）验证端精确单侧超几何异常事件 $A^{\mathrm{val}}_q = \mathbf{1}\{p_{\mathrm{hyper,upper},q} \le 0.05\}$ 的 Brier 分数与非对称触发 Bayes 决策风险（误触发成本 `1`，漏触发成本 `9`，阈值 $\tau = 0.10$，以及选择性延期复核风险–覆盖率曲线）；（b）单包擦除率 $p_{\mathrm{erase}}\in [0, 0.5]$ 下的期望风险曲线（丢包时统一回退 `B00 ZeroByte_Prior`）；（c）每事件编解码 CPU 耗时与回退触发率。

---

## 五、完整竞争方法与 13 项经典刺客阵容

所有方法均在 `dev_train` 拟合冻结参数/码本/岭回归预测头，在 `dev_cal` 锁定最优 $(B_{\mathrm{marg}}^*, B_{\mathrm{int}}^*)$ 配置索引，绝不触碰 `dev_eval` 与 `holdout_locked` 调参：

1. **`B00_ZeroByte_Prior`**：`0 B` 爆发外恒定先验预测器 $\widehat{Y}_q = \bar{Y}_{q,\mathrm{train}}$；
2. **`B01_Marginal_DirectBayes`**：仅将全部载荷分配给量化/差分编码边际 $(\widetilde{r}, \widetilde{c}, \widetilde{N})$，接收端直接用 $(\widetilde{r}, \widetilde{c}, \widetilde{N})$ 的非线性特征（归一化时间轮廓、能谱比例、边际熵、峰值位置与集中度）经 `dev_train` 岭回归/MLP 直接预测 $Y^{\mathrm{val}}_q$（正面遵循 Blackwell 单调性，绝不强迫先重建零交互独立积表！）；
3. **`B02_Marginal_IndepProduct`**：同边际字节下按独立积 $\widehat{X}_{ij} = \widetilde{r}_i \widetilde{c}_j / \widetilde{N}$ 重建零交互表并计算中秩（度量纯边际生成先验抹除条件交互的精确代价）；
4. **`B03_AdaptiveMarginal_Combinadic_Rice`**：星棒/单纯形定和量化 + 时间差分 Golomb–Rice 自适应边际编码 + 直接边际预测器；
5. **`B04_GlobalTilt_Q8 / Q16 / Q32`（核心一阶死亡刺客）**：固定中心化整数评分 $u_i = 2i - 31$（$i=0..31$）、$v_j = 2j - 7$（$j=0..7$），在边际载荷之外仅用 **`1 B` / `2 B` / `4 B`** 传输归一化全局双线性充分统计量 $U_c(X) = \frac{N\sum_{ij} u_i v_j X_{ij} - (\sum_i u_i r_i)(\sum_j v_j c_j)}{N\sqrt{\dots}}$，接收端由 $(\widetilde{r}, \widetilde{c}, \widetilde{N}, \widetilde{U}_c)$ 联合预测；
6. **`B05_Exact_U_Integer`**：无损变长有符号整数编码精确充分统计量 $U(X)$（排除倾斜量化的精度瓶颈）；
7. **`B06_TwoSegment_ChangePoint_Hardness`**：计费传输最优时间断点 $m^*\in\{2..30\}$（`5 bit`）及前后两段局部谱硬度斜率/比值（`4–8 B`）；
8. **`B07_MultiBasis_Legendre_LogLinear`**：前 $R\in\{2,3\}$ 阶正交时间–能量多项式交互充分统计量（`4–12 B`，覆盖全局弯曲与二次硬度回弹）；
9. **`B08_2D_Haar_RateDistortion`**：对标准化计数/对数强度表做二维正交 Haar 小波变换，按 `dev_train` 任务方差排序传输系数；
10. **`B09_Direct_Quantized_Table`**：不单独拆边际，直接多分辨率标量/分块量化压缩 $32\times 8$ 表；
11. **`B10_SparseResidual_Combinadic_Rice`**：在边际独立积之上，用 `Combinadic` 稀疏位置 + `Golomb–Rice` 幅度编码最大偏差单元；
12. **`B11_LowRank_IPF_LogLinear`**：传输边际 + 秩-1/秩-2 奇异向量量化载荷，接收端经冻结迭代步数与精度的确定性 IPF（Iterative Proportional Fitting）恢复满足边际的非负表并预测；
13. **`B12_KLT_PCA_TaskPredictor`**：在 `dev_train` 的 64 维中心化超几何分数/标准化交互残差空间直接学习经验 `KLT/PCA` 正交基，按预算传输前 $K$ 个主成分量化坐标；
14. **`Proposed_OrthoMultiscale_Interaction`（候选新机制最小可追溯整数实现）**：
    - 边际层采用 `dev_cal` 优选的紧凑单纯形/差分边际码；
    - 交互层显式剥离 `2 B` 全局充分统计量 $\widetilde{U}_c$ 后，在**与 $(r, c, U)$ 正交的多尺度局部矩形对比字典**（共 $\le 256$ 个冻结二阶时间脉冲×能量对比基，如先兆–主峰硬度跳变、相邻脉冲谱延迟偶极子、中能段相对两侧凹陷/凸起）上，按 `dev_train` 跨通道任务增益权重贪心选取正交局部交互原子，每个原子固定 **`2 B`（`8-bit` 字典索引 + `8-bit` 有符号归一化条件 Z 值，另含 `2 B` 全局残差尺度）**，接收端用精确边际+全局倾斜+局部正交交互原子联合重建条件中秩预测 $\widehat{Y}_q$。

---

## 六、双重单变量干预与五项负对照（`I0..I4`, `N1..N5`）

- **`I0`（原始观测）**：$D_{\mathrm{tx}}$ 真实光子表输入；
- **`I1`（保持 $(r,c,N)$ 100% 不变的爆发内光子能量无偏条件置换）**：将 $D_{\mathrm{tx}}$ 展开为 $N$ 个带时间宏箱索引的光子，对能量通道标签做无偏 Fisher–Yates 均匀随机置换后重装为 $32\times 8$ 表（精确验证 $r'=r, c'=c, N'=N$），重新走完全相同字节编码与解码流程；
- **`I2`（同时精确保持 $(r,c,N,U)$ 100% 不变的局部零倾斜轨道重抽样，阶段三核心新增判别干预！）**：由于 $v_j = 2j-7$ 等距，对任意两时间行 $(i_1, i_2)$ 与连续三能道 $(j, j+1, j+2)$，局部核矩阵 $D = \begin{pmatrix}1 & -2 & 1 \\ -1 & 2 & -1\end{pmatrix}$ 严格满足 $D\mathbf{1}=0, D^\top\mathbf{1}=0$ 且 $\sum u_i v_j D_{ij} \equiv 0$！按预先冻结的不重叠/有序 $2\times 3$ 局部块序列，在每块有限合法非负整数轨道 $\mathcal{K}(X,D) = \{k\in\mathbb{Z} : X_{\mathrm{block}} + k D \ge 0\}$ 上按精确有理条件多项权重 $w(k) \propto \prod_{a,b} 1/(X_{a,b}+k D_{a,b})!$ 执行精确条件重抽样（及轨道条件期望核验），**逐事件严格断言 $(r',c',N',U') \equiv (r,c,N,U)$**，同时记录可移动轨道比例（检验 `K14`）及 `GlobalTilt` 预测在 `I2` 下的严格零变化（负对照 `N5`）！
- **`N1`（跨爆发强度匹配错配验证探头）**：将爆发 $g$ 的发送包配对到同一强度四分位层内另一独立爆发 $\pi(g)\ne g$ 的验证探头 $Y^{\mathrm{val}}_{\pi(g)}$（检验改善是否仅来自全局气候先验）；
- **`N2`（预触发安静背景窗口 `[-22.5 s, -6.1 s)`）**：在同一批爆发的触发前背景 $32\times 8$ 表上运行完全相同流水线（排除共同时变仪器背景驱动假阳性 `K15`）；
- **`N3`（收发探头角色互换 $D_{\mathrm{tx}} \leftrightarrow D_{\mathrm{val}}$）**：检验物理对称性与探头排序无偏性；
- **`N4`（定长帧头与填充侧信道零泄漏核验）**：断言全部方法在同档预算下输出字节数恒等于 $B_{\mathrm{tot}}$ 且翻转任意单比特 100% 触发 `CRC-16` 拒收；
- **`N5`（`I2` 轨道下全局倾斜不变性断言）**：断言仅依赖 $(r,c,N,U)$ 的 `Exact_U / GlobalTilt` 在 `I2` 前后输出绝对差 `== 0.0`！

---

## 七、锁定最小有意义效应量（MES）、统计功效门与无情放弃条件（`K01..K18`）

1. **四项预注册方向性确认检验（主预算 `96 B`，Bonferroni 家族错误率控制 $\alpha = 0.05 / 4 = 0.0125$ 单侧，辅以 10,000 次事件簇配对 Bootstrap `98.75%` 置信区间）**：
   - **C1（交互存在性 vs 纯边际）**：最优交互方法 vs `dev_cal` 选出的最强纯边际基线 $\max(\mathrm{B01},\mathrm{B02},\mathrm{B03})$；
   - **C2（局部交互 vs 全局/分段倾斜）**：最优局部方法 vs `dev_cal` 选出的最强倾斜/分段低阶基线 $\max(\mathrm{B04},\mathrm{B05},\mathrm{B06},\mathrm{B07})$；
   - **C3（专用正交条件交互 vs 通用经典变换）**：`Proposed_OrthoMultiscale_Interaction` vs `dev_cal` 选出的最强通用经典编码 $\max(\mathrm{B08},\mathrm{B09},\mathrm{B10},\mathrm{B11},\mathrm{B12})$；
   - **C4（受限轨道机制因果性）**：`Proposed_OrthoMultiscale_Interaction` 在原始观测 `I0` vs 精确保持 $(r,c,N,U)$ 干预 `I2` 下的配对风险恶化量。
2. **锁定 MES 与 `holdout_locked` 解封硬门槛（缺一不可，否则 `UNLOCK_HOLDOUT: NO`，保持 `holdout_locked` 100% 密封！）**：
   - C1–C3 均须在 `dev_eval` 上满足：事件簇等权平均配对改善 $\overline{D} \ge \delta_{\mathrm{MES}} = 0.002$、相对最强基线平均风险下降 $\ge 5.0\%$、配对 `98.75%` Bootstrap CI 下界 $> 0$，且精确配对符号检验 $W_g = \mathbf{1}\{D_g > \delta_{\mathrm{MES}}\}$ 在 $\alpha=0.0125$ 下通过且对 `holdout_locked` 样本量的精确二项功效 $\ge 80\%$；
   - C4 须满足 $\overline{D}_{\mathrm{I2 - I0}} \ge \delta_{\mathrm{int}} = 0.001$ 且 `98.75%` CI 下界 $> 0$，同时负对照 `N1, N2, N4, N5` 全部通过；
   - **若 C1 或 C2 被 `Marginal` 或 `GlobalTilt / TwoSegment / KLT / 2D_Haar` 任一经典刺客拦下（触发 `K09–K18` 任一条），严禁打开 `holdout_locked` 碰运气，如实将经典刺客胜出或低维充分统计量结论作为本轮核心科学发现归档！**
