# R006 第四阶段实验预注册方案（PREREGISTRATION_zh.md）

- **轮次与定位**：`R006`（第二组四轮探索循环第二轮——针对 `R005` `0/4` 晋级暴露的“微载荷函数熵天花板、变更清单保护税与二维分层区间支配”三大瓶颈，全面执行**跨学科机制向高泛函熵连续/结构媒体［第一层］与空间异质/相关擦除下风险受控决策［第二层］的迁移**）
- **预注册锁定时间**：`2026-12-28 05:08 (UTC+8)`（在任何 `R006` 实验代码运行、开发集模型训练与留出集切分评估之前锁定）
- **盲审与文献全文核查溯源**：
  - 阶段 1：`R006-A..D` 四路洁净室独立盲态生成 `12` 项跨界提案（日志核验 `exec_command = 0`）；
  - 阶段 2：与 `R001–R005` 全部历史台账比对去重后筛除 `5` 项（含需人类受试者心理物理实验、受限许可或与前五轮重复机制项），入围 `7` 项匿名候选 `Item-1..7`，并下载核对 **11 篇 2021–2026 arXiv HTML 全文**（严格遵守 arXiv API 使用条款 https://info.arxiv.org/help/api/index.html 并核查各论文许可）：
    1. Zhang & Su (2026-12), *Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures* (https://arxiv.org/abs/2612.26515v1 ，**预印本 HTML 全文已核对**);
    2. Zhang & Huang (2026-12), *Common-Refinement Theory for Quotient Compressions of Binary Ideal Sequences* (https://arxiv.org/abs/2612.03150v1 ，**预印本 HTML 全文已核对**);
    3. *Fixed modal compression makes delay-augmented covariance estimable for motor-imagery EEG decoding: a cross-disciplinary benchmark* (2026-09, https://arxiv.org/abs/2611.34959v1 ，**预印本 HTML 全文已核对**);
    4. *Chance-Constrained Inference for Hallucination Risk Control in Large Language Models* (*TMLR* 2026 已发表, https://arxiv.org/abs/2602.01637v1 ，**HTML 全文已核对**);
    5. *CoPHo: Classifier-guided Conditional Topology Generation with Persistent Homology* (2025-12, DOI `10.1145/3770854.3780317` 已发表, https://arxiv.org/abs/2512.19736v1 ，**HTML 全文已核对**);
    6. Lahoud & Khawam (2025-08), *Semantic Communication with Distribution Learning through Sequential Observations* (https://arxiv.org/abs/2508.10350v1 ，**预印本 HTML 全文已核对**);
    7. *Conformal Object Detection by Sequential Risk Control (SeqCRC)* (2025-05, https://arxiv.org/abs/2505.24038v2 ，**预印本 HTML 全文已核对**);
    8. Khamlich et al. (2024-11), *Optimal Transport-Based Displacement Interpolation with Data Augmentation for Reduced Order Modeling of Nonlinear Dynamical Systems* (https://arxiv.org/abs/2411.08750v1 ，**预印本 HTML 全文已核对**);
    9. Pang, Bui & Tian (2024-02), *PIVOT-Net: Heterogeneous Point-Voxel-Tree-based Framework for Point Cloud Compression* (https://arxiv.org/abs/2402.07243v1 ，**预印本 HTML 全文已核对**);
    10. Angelopoulos et al. (2021-10 / v5), *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control* (https://arxiv.org/abs/2110.01052v5 ，**HTML 全文已核对**);
    11. Bernard et al. (2021-11), *Noisy Adaptive Group Testing via Noisy Binary Search* (https://arxiv.org/abs/2106.12193v2 ，**HTML 全文已核对**)。
  - 阶段 3：独立盲态反方审查官（`exec_command = 0`，`43 KB` 严密推导）**当场解析与红线淘汰 3 项（`Item-4`、`Item-6`、`Item-7`）**，对 `Item-2` 实施强制高熵后选证据复核升级，最终批准 **4 项 `0.00 GPUh` 纯多核 CPU 真实外部数据实验（第一层 2 项 + 第二层 2 项，零抢占共享节点 GPU）**。

---

## 一、阶段 3 盲审解析与红线击杀备案（3 项零算力淘汰）

1. **`Item-4`（去噪生成轨迹后期拓扑突变 $S_{\mathrm{late}}$ 审计字符粘连/闭环）——匹配先验 Rao-Blackwell 贝叶斯上界与低熵红线击杀**：
   - 令受损观测为 $O = (Y, M)$，去噪轨迹 $Z_{1:K} = g(O, U)$ 仅注入独立于真实图像 $X$ 的采样随机数 $U$，故构成条件独立马氏链 $X \perp Z_{1:K} \mid O$。对终点图像声明的拓扑事实 $\hat{h} = h(\hat{X})$，其真实正确性后验 $q(O, \hat{h}) = \Pr(h(X)=\hat{h}\mid O, Z_{1:K}) = \sum_{i: h(x_i)=\hat{h}} p(x_i \mid O)$ 已是二元选择性确认决策的精确最优排序统计量——在匹配可枚举经验先验下，**任何轨迹时间统计量 $S_{\mathrm{late}}$ 在数学上不可能严格突破 $q(O, \hat{h})$ 的风险-覆盖率前沿**；同时单字符类别与孔洞数事实可塞入极短消息，触碰泛函熵地板。
2. **`Item-6`（渐进异质衰落下的星系棒状结构序贯似然比停止）——单比特泛函熵地板与题材去重淘汰**：
   - 待确认形态事实 $F \in \{0, 1\}$ 仅为 `1 bit` 二元标签（远低于 `8,192 bits` 泛函熵准入门槛），且与 `Item-2` 同属接收端 LTT 选择性事实确认框架，同时单包 `3.35 GB` 图像归档性价比显著劣于其余候选（审查同时澄清：二元同协方差高斯下累积 Fisher 信息 $I_t = \sum_{j\le t} \delta_j^\top \Sigma_j^{-1} \delta_j$ 不含观测符号方向，与累积对数似然比 $\Lambda_t$ 并非严格等价，淘汰主因是泛函熵地板与传统白化序贯判别支配）。
3. **`Item-7`（发送端非自适应群测试定位多人会议录音漏词关键时频单元）——多项式矩不可辨识性与计算不对称淘汰**：
   - 以混合密度 $\rho$ 独立抽样候选单元集合时，恢复成功率曲线 $g(\rho) = \sum_{s=0}^N a_s \rho^s (1-\rho)^{N-s}$ 仅能辨识各集合基数下的成功子集计数 $a_s = \sum_{|S|=s} f(S)$，**无法定位具体关键时频位置**；在 $k=6$ 元协同（$\Pr(y=1)=\rho^k$）与 $\rho=0.5, m=32$ 次测试下，逾 `60.4%` 测试批次全零响应，且 $32\times$ 前向 ASR 推理成本相对 `1` 次可微显著性或付费短文本补丁严重失衡。

---

## 二、第四阶段四项获批实验统一契约

1. **泛函熵双重准入门槛（数学下界 + `< 1 KiB` 真实短码攻击）**：
   - 每项实验的后选查询族在 Fano 型率失真下界下须满足 $B_{\min} > 8,192\text{ bits}$（`1 KiB`），并在开发集实测总线字节 `< 1,024 B` 的最强任务专用短码攻击；若 `< 1 KiB` 短码已达预注册目标精度，立即判 `No-Go` 终止。
2. **统一 `522 B` 数字分组线字节账本**：
   - 每包固定 `522 B`：`8 B` 包头（`2 B` 对象 ID + `2 B` RS 编码块 ID + `1 B` 块内分片号 + `1 B` $n$ + `1 B` $k$ + `1 B` 编码配置标志）+ **`512 B` 数据或系统式 `GF(256)` RS 校验负载** + `2 B` `CRC-16`。总账单严格为 $B_{\mathrm{wire}} = 522 \sum_b n_b$。
   - 一切模式位、量化尺度/偏置、锚帧/父节点/参考索引、掩码、分块方差位置图、分片重启目录及填充均计入 `512 B` 系统负载；跨包压缩帧若因单包擦除导致整帧解码失败，必须按真实比特流解码失败范围计分。
3. **全局家族错误率控制（FWER $\le 0.05$）**：
   - 四项实验主工程结论共享单侧家族显著性预算 `0.025`（每项单侧 $\alpha_{\mathrm{item}} = 0.00625$，即 **`99.375%` 单侧实体聚类配对 Bootstrap 置信下界 `LCB99.375`**，`50,000` 次重采样，严格以物理树、受试者或物理路牌轨迹为独立重采样单位）；
   - `R006-EXP4` 另分配 `0.015` 用于校准集 LTT 策略族 FWER 二项认证、`0.010` 用于锁定留出集单侧 `99%` 精确二项风险上界复核（总计 `0.025 + 0.015 + 0.010 = 0.050`）。
   - 工程晋级要求对**全部**预注册强刺客基线的交并检验（Intersection-Union Test）下 `LCB99.375` 严格超过预注册最小有意义工程改善幅度。

---

## 三、四项获批实验预注册规格

### `R006-EXP1`（源自 `Item-3`，第二层，最高优先级）：外存树布局与系统式 `RS(n,k)` 离散凸部分幸存下的三维树木拓扑路径聚簇传输
- **数据源与物理独立隔离**：`Zenodo 6981485` 真实森林激光雷达三维树木定量结构模型 `QSMs.zip`（https://zenodo.org/records/6981485 ，CC BY 4.0）。先核查全部 `.mat` 模型的物理树标识与三维位置，合并任何重复扫描后按**独立物理实体树 ID** 哈希切分为开发集、校准集与锁定留出集（近似 `45% / 20% / 35%`，跨集物理树交集 = `0`）。
- **核心机制与两个分离实验轨道**：
  - 单编码块 `RS(n,k)`（$r=n-k$）下依赖 $d$ 个系统包的根到叶路径精确完整存活率：
    $$S_{n,k}(d) = (1-p)^d + \sum_{\ell=0}^r \left[\binom{n}{\ell} - \binom{n-d}{\ell}\right] p^\ell (1-p)^{n-\ell},$$
    满足一阶差分 $S(d)-S(d+1) = p(1-p)^d \Pr\{\mathrm{Bin}(n-d-1,p)\ge r\}$ 随 $d$ 严格递减（**离散递减凸函数**），故最大化路径完整率不等价于经典 Demaine 平均跨包数最小化。
  - **轨道 A（固定 `24 B/记录` 单变量机制干预）**：每包最多 `20` 条独立可解量化圆柱枝段记录（`480 B` + `32 B` 包内独立尺度与目录），固定记录、RS 参数（主工作点 `RS(12,10)`，`p = 0.20`，预算 $N = 12\lceil m/200\rceil$ 包）与共同擦除随机数，仅扫描跨路径记录包归属交换率 $\eta \in \{0, 0.1, 0.25, 0.5, 0.75, 1.0\}$，同时检验负对照**单枝段边际恢复率** $|\Delta R_{\mathrm{segment}}| \le 0.2\text{ pp}$ 及闭式公式与实际解码器一致性。
  - **轨道 B（完整工程对决）**：相同总包数 `522N` 与相同几何量化精度下，开放父子坐标差分、局部半径/方向预测、独立分片 Zstd 压缩与主干不等保护，正面对决 **13 组刺客基线**：原始顺序、均匀随机、DFS 先序、BFS 分层、Heavy-Light 重链分解（HLD）、经典 Demaine 平均跨包数最小化布局、最坏跨包数优化布局、高叶计数主干独立保护（`10% / 15% / 20% / 25%` UEP 扫描）、`主干 RS(12,6) + 细枝轻保护`、主干付费复制、以及 `DFS/HLD/Demaine + 父子差分 Zstd + 主干分层 UEP RS` 最强联合刺客。另测试 `p \in \{0.05, 0.10, 0.20, 0.30\}` 与等均值 `GE(L=4)` 突发擦除。
- **主指标与晋级门槛**：
  - 主指标：`p = 0.20` 下后选叶节点与分叉节点的树内平均**完整且零拼接错误根-节点三维路径交付率** $C_{\mathrm{path}}$；
  - **Go 条件**：轨道 A 闭式与实测一致、单枝段负对照波动 $\le 0.2\text{ pp}$、错误完整声明率严格为 `0`，且**轨道 B 相对最强传统联合刺客（含主干分层 UEP + HLD/DFS 差分 Zstd + RS）的 `LCB99.375(\Delta C_{\mathrm{path}}) > +5.0\text{ pp}`**；否则归档轨道 A 的联合/边际可靠性分离定律并判工程 `No-Go`。

### `R006-EXP2`（源自 `Item-1`，第一层）：偏振光学 Pancharatnam 几何相位商编码（$\mathbb{C}^{64}/U(1)$）与 Bargmann 闭环阻碍下的多通道脑电互谱传输
- **数据源与物理独立隔离**：`PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0`（https://physionet.org/content/eegmmidb/1.0.0/ ，ODC-By 1.0，`109` 名受试者 `64` 通道 `160 Hz` 运动想象记录 `R04, R08, R12`）。**严格按受试者 ID** 哈希隔离为 `54` 人开发与公共空间基底训练、`22` 人编码参数校准、`33` 人锁定留出（跨集受试者交集 = `0`）。每段 `4 s` 非重叠窗口采用 `1 s` 窗、`0.25 s` 步长、`8–30 Hz` 共 `13 × 23 = 299` 个复向量 $x_{t,f} \in \mathbb{C}^{64}$。
- **单变量相位干预、Bargmann 检验与 10 组强制刺客基线**：
  - 无反馈独立解码协议（禁止假设发送端免费获知接收端丢包，预测参考 $y$ 严格来自发送端模拟的周期帧内重置/保护闭环状态）：固定参考、空间基底、量化器、Zstd 与系统式 RS（主工作点 `32` 包 = `16,704 B` = 两个 `RS(16,13)` 块，`p = 0.10`；辅测 `16 / 64` 包与 `p \in \{0, 0.05, 0.10, 0.20\}`），仅切换零比特相位规范：$\theta_0 = 0$、**零比特因果最大幅值电极相位匹配** $\theta_{\mathrm{elec}} = \arg y_{c^*} - \arg x_{c^*}\ (c^* = \arg\max_c |y_c|)$、固定公共参考电极规范化、能量匹配相位随机置换，以及 **Pancharatnam 全向量对齐** $\theta_{\mathrm{Pan}} = -\arg(y^H x)$；
  - 同场对决**原始时域 EEG 差分 + Bitshuffle/Zstd + RS（接收端重算 STFT）**、原始复数 STFT DPCM + Zstd + RS、计费 `2 B / 4 B` 复标量最小二乘增益预测、实非负增益+相位商编码、以及 `有无 64 维酉空间变换（图拉普拉斯 / DCT / 开发集 PCA-KLT，以及 arXiv:2611.34959v1 低阶固定模态+残差） × 有无相位对齐` 完整析因矩阵；
  - 独立检验对齐双参考 $u^H v \ge 0$ 下三角闭环 Bargmann 相位 $\Phi = \arg[(u^H x)(x^H v)(v^H u)]$ 在控制 $(|u^H x|, |v^H x|, u^H v)$ 后对二维平均预测残差 $D_{\mathrm{joint}}^* = 1 + \frac{1+c}{2} - \sqrt{a^2+b^2+2ab\cos\Phi}$ 与压缩字节的影响。
- **主指标与晋级门槛**：
  - 主指标（覆盖最坏单位空间滤波查询 $\sup_{\|w\|=1}|w^H(C-\hat{C})w| = \|C-\hat{C}\|_{\mathrm{op}}$）：归一化算子范数平方误差
    $$E_P = \frac{\sum_{t,f} \|C_{t,f} - \hat{C}_{t,f}\|_{\mathrm{op}}^2}{\sum_{t,f} \|C_{t,f}\|_{\mathrm{op}}^2},$$
    辅报随机空间滤波、双极高空间频率导联及**跨多时频单元聚合后的非退化复相干误差**；
  - **Go 条件**：主工作点相对全部 10 组传统刺客（含时域编码、零比特最大电极相位匹配及完整空间酉变换组合）的相对误差降幅 $G = 1 - E_{P,\mathrm{Pan}}/E_{P,\mathrm{base}}$ 满足 `LCB99.375(G) > +10.0%`（且加入完整空间变换后相位对齐净增益 $\ge 3.0\%$）；否则判 `No-Go`。

### `R006-EXP3`（源自 `Item-5`，第一层）：动态足底压力场的最优传输 McCann 位移插值 vs 欧拉原地生灭传输
- **数据源与物理独立隔离**：`Zenodo 1265420` `CAD WALK Healthy Controls Dataset v1.0`（https://zenodo.org/records/1265420 ，CC BY 4.0，`55` 名真实参与者动态足底压力阵列视频）。**严格按参与者 ID**（左右脚及全部重复测量同簇）哈希切分为 `22` 人开发与公共空间基底训练、`11` 人编码参数校准、`22` 人锁定留出（跨集参与者交集 = `0`）。
- **单变量帧间预测干预与 13 组强制刺客基线**：
  - 基于接收端**实际有损解码锚帧** $\hat{\mu}_0, \hat{\mu}_1$（严禁使用未传输无损真锚帧作弊），比较固定欧拉生灭 $\mu_s^L = (1-s)\hat{\mu}_0 + s\hat{\mu}_1$、固定平方欧氏最优传输位移插值 $\mu_s^W$、计费 `1 bit/段` 二选一自适应、计费 `2 bit/段` 四级混合 $\mu_s^\lambda$，以及**匹配段间模式标签随机置换对照**与非最优边际保持耦合对照，实测矩恒等式 $V(\mu_s^L) - V(\mu_s^W) = s(1-s)C_{\pi^*}$ 与中立支撑期双峰承重反例；
  - 主工作点 `16` 包 = `8,352 B`（`RS(16,13)`，`p = 0.10`；辅测 `8` 包 `RS(8,6)` 与 `32` 包 `RS(32,26)`），同场正面对决 **13 组传统刺客**：零接触掩膜 RLE + 非零量化 + Zstd、时间 DPCM + Bitshuffle/Zstd、空间 DCT + 时间 DPCM、三维可分离 DCT、三维可分离小波、**开发集空间 PCA/KLT + 时间系数 DPCM**、计费实例低秩 SVD、**计费运动向量的双向块运动补偿 + 残差 Zstd + RS**、质心平移/仿射预测、以及**三解剖分区（后足/中足/前足）独立总质量生灭 + 区内形状编码刺客**。
- **主指标与晋级门槛**：
  - 主指标：传输后揭晓的分层区域幂积分查询（局部不规则区、单传感器/小邻域、后/中/前足三区、短窗与全支撑期、$\gamma \in \{1, 2, 3\}$ 及随机采样等权归一化）相对绝对误差 $E_Q = \mathbb{E}_q[|\hat{Q}_q - Q_q| / (Q_q + \epsilon_q)]$，以及真实零接触区虚假压力质量比 $F_{\mathrm{ghost}}$；
  - **Go 条件**：相对全部 13 组传统刺客的 `LCB99.375(1 - E_{Q,\mathrm{prop}}/E_{Q,\mathrm{base}}) > +10.0%`、相对固定欧拉 `LCB99.375 > +5.0%`、显著优于模式置换对照，且虚假接触恶化单侧上界 $\le +0.5\text{ pp}$；否则如实报告步态阶段搬运/生灭分解结论并判工程 `No-Go`。

### `R006-EXP4`（源自 `Item-2` 强制高熵复核升级版，第二层）：空间异质分块噪声下含后选局部证据复核的分裂观测竞争 GLRT 与 LTT 事实确认
- **数据源与物理独立隔离**：官方 `GTSRB` 德国交通标志存档（https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html ）。**严格按物理路牌轨迹标识（Class-Track ID）分组**，每条物理路牌轨迹仅按预固定规则抽取 **1 帧** 作为独立物理实体样本（确保跨集物理路牌零重叠；官方无轨迹号的独立测试图仅在核实无跨集物理路牌泄漏前提下或仅在训练/开发侧按官方物理分组规则隔离——本轮统一使用**拥有显式物理轨迹号 `TrackID` 的全部物理路牌实体**按 `35% 训练 / 15% 开发 / 25% LTT 校准 / 25% 锁定留出` 严格切分，100% 杜绝同一物理路牌跨集出现！）。
- **强制高熵后选证据协议、异质分块信道与单变量方差位置打乱干预**：
  - 每幅 $48\times 48\times 3$ ROI 划分为 `36` 个 $8\times 8$ 空间块，传感层施加 `2` 块局部擦除 + `17` 块低噪声（$\sigma = 4$）+ `17` 块高噪声（$\sigma = 16$），经 `16` 包 = `8,352 B`（`RS(16,14)`，数字包擦除率 $p = 0.02$，含计费掩码与分块方差图）传输；
  - 接收端必须**同时**交付：（1）全部后选空间区域与竞争模板的局部光度证据泛函复核 $T_{R,u,v}(X) = \sum_{i\in R}[(X_i - u_i)^2 - (X_i - v_i)^2]$（通过 `> 8,192 bits` 泛函熵与 `< 1 KiB` 短码攻击准入检查），以及（2）在 LTT 精确二项检验 $p_j = \Pr\{\mathrm{Bin}(n_j, 0.05) \le k_j\}$（校准族 FWER $\le 0.015$ Bonferroni 认证）控制已确认事实条件错误率 $R_{\mathrm{sel}} = \Pr(\hat{F}\ne F \mid D=1) \le 0.05$ 下的确认覆盖率 $C = \Pr(D=1)$；
  - **主单变量干预**：固定 $(X, Y_A, Y_B, M, \hat{X}, \hat{f})$ 与方差直方图完全不变，仅在未擦除分块间随机置换审计器可见的分块噪声方差位置标签 $\Sigma_B \to P_\pi \Sigma_B P_\pi^\top$（另设统一方差对照、随机竞争类对照）；
  - **11 组强制刺客基线（正面对决观测分裂税 $A_{\mathrm{full}} - A_{\mathrm{split}}$）**：完整观测 $Y$ 上的白化最近模板边距 $S_{\mathrm{NN}} = Q_{(2)}(Y) - Q_{(1)}(Y)$、完整 $Y$ 低秩高斯判别器（含观测噪声协方差 $V_{f,B} = A_B C_f A_B^\top + \Sigma_B$ 与类别先验 $-2\log\pi_f$）、完整 $Y$ 正则化收缩协方差判别器、完整 $Y$ 含局部块 SNR 的轻量判别器与逻辑校准器、生成器温度置信度、全局白化重投影残差、重复使用完整 $Y$ 审计、真正留出 $Y_B$ 竞争审计、以及**两折交叉拟合（2-Fold Cross-Fitting）竞争审计**。
- **主指标与晋级门槛**：
  - 先核查 LTT 样本功效（在 Bonferroni $\alpha_{\mathrm{cal}} = 0.015 / M_{\mathrm{cand}}$ 下确认实体数必须跨过精确二项零错误最小样本门槛）；
  - **Go 条件**：通过校准集精确二项风险认证、后选证据复核误差优于 `< 1 KiB` 短码基线、正确分块方差位置相对空间打乱方差的覆盖率增益 `LCB99.375 > +3.0 pp`，**且真正留出/交叉拟合竞争审计相对最强完整观测判别刺客的同风险确认覆盖率增益 `LCB99.375(C_{\mathrm{prop}} - C_{\mathrm{full\_assassin}}) > +5.0\text{ pp}`**；若完整观测白化判别刺客追平或反超分裂审计（即观测分裂税压倒留出审计收益），诚实确认该负结果并判 `No-Go`。
