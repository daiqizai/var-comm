# R019 轮次研究报告：第五循环第三轮（反直觉与反例专场）——非对称粗层保底算术压缩与时间共享凸包对计费因果 ACK 时效性翻转的夹击、真实组合求解器家族硬度集中对非 Helly 图乐观偏差的证伪，及六项精确有限码长反例定理

- **轮次与主题定位**：`R019`（第五组四轮主题循环 `R017–R020` 的**第 3 轮：专门推翻常见直觉，寻找反例与异常**——按切换前原锁定协议完整收尾并发布；在严格最优贝叶斯/Blackwell 接收、固定 `8 B` 前向帧头 `seq = 0` + `CRC-16`、计费 `9 B` 反向帧、全额字节返还、单巨帧头折叠、期望成本时间共享上凸包与训练集条件算术/前缀压缩刺客同台对抗下，将均匀定长假设下的数学脆性反例与真实生物力学轨迹及组合推理基准上的生存边界彻底剥离）
- **关联预注册与数据切分档案**：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](DATA_SPLITS_zh.md) · [splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp2_cert.json](splits_exp2_cert.json)
- **可复现脚本、全精度逐样本日志与法医证书**：
  - 六项精确有理数定理核验与阶段五法医补遗：[verify_r019_theorems.py](scripts/verify_r019_theorems.py) · [build_r019_forensic_addendum.py](scripts/build_r019_forensic_addendum.py) · [r019_theorems_certificate.json](results/r019_theorems_certificate.json) · [r019_stage5_forensic_addendum.json](results/r019_stage5_forensic_addendum.json)
  - 官方公开数据暂存与密码学/谱系去重认证：[stage_ds055_physionet_gaitpdb.py](scripts/stage_ds055_physionet_gaitpdb.py) · [stage_ds056_coseal_aslib.py](scripts/stage_ds056_coseal_aslib.py)
  - `R019-EXP1`（`DS-055` PhysioNet `gaitpdb v1.0.0` 密码学去重 `164` 名唯一受试者 16 通道 `0.11 N` 足底 VGRF 步态归档）：[run_exp1.py](exp1_causal_ack_timeliness/run_exp1.py) · [dev_summary.json](exp1_causal_ack_timeliness/results/dev_summary.json) · [dev_eval_episodes.csv](exp1_causal_ack_timeliness/results/dev_eval_episodes.csv) · [dev_cal_episodes.csv](exp1_causal_ack_timeliness/results/dev_cal_episodes.csv)
  - `R019-EXP2`（`DS-056` COSEAL `ASlib` `SAT12-INDU + ASP-POTASSCO + QBF-2016` 三领域 `3,286` 实例）：[run_exp2.py](exp2_aslib_helly_hypergraph_covering/run_exp2.py) · [dev_summary.json](exp2_aslib_helly_hypergraph_covering/results/dev_summary.json) · [dev_eval_families.csv](exp2_aslib_helly_hypergraph_covering/results/dev_eval_families.csv) · [dev_cal_families.csv](exp2_aslib_helly_hypergraph_covering/results/dev_cal_families.csv)
  - 出版级四联诊断图：[plot_r019_diagnostic.py](scripts/plot_r019_diagnostic.py) · [fig_r019_diagnostic.png](figures/fig_r019_diagnostic.png) · [fig_r019_diagnostic.pdf](figures/fig_r019_diagnostic.pdf)
- **本轮算力消耗与留出集封存裁决**：本轮 GPU 消耗 **`0.000 GPUh`**（`6.000 GPUh` 滚动窗口十九轮累计 **`0.728 GPUh`［`12.13%`］**，`R005–R019` 连续十五轮纯多核 CPU 零 GPU 消耗）；本轮四项预注册科学假设 `H1`（触发 `K07`）、`H2`（触发 `K08`）、`H3`（触发 `K10`）与科学非 Helly 端点 `H4`（`44/44` 家族 $\beta_f = \alpha_f$，4 常值码字精确容斥证出无限制 `9 B` 图乐观上限仅 `0.881 pp << 5.00 pp`，诚实触发 `K11`）均判负；两路 `--read-only --effort xhigh` 阶段五独立法医审计（共 `1,998` 行）逐字节核验 `DS-055`（`38` 名密封受试者、`304` 步态段）与 `DS-056`（`45` 个密封家族、`529` 实例）留出集权限均为 `0400` 且零读取，一致裁决 **`UNLOCK_HOLDOUT: NO`**，两套全新外部公开留出集 100% 完好保存。

---

## 一、阶段一至阶段三：洁净室发散、`16` 篇原文全文核查与 `--effort xhigh` 双盲审数学裁决

### 1.1 阶段一四路零工具洁净室发散与阶段二历史去重
1. 四路全新上下文 `--read-only --ephemeral --effort xhigh` 洁净室代理在不接触历史结论与本地数据清单的前提下独立提交 `12` 项反直觉反例提案（共 `51.9 KB`，运行日志核验 `exec_calls = 0, 0, 0, 0`、`web_calls = 0, 0, 0, 0`）。
2. 与 `R001–R018` 全部历史记录比对去重后：剔除与 `R007-EXP1` 截断高斯/重尾后验非单调重合的噪声抖动项、与 `R011` 三阶擦除矩多描述反转同构的相关擦除项、与 `R015-EXP2` Fréchet 硬投票全票反转重合的多视角项，以及在平方误差下被 Blackwell 确定性支配的伪悖论，筛选 `6` 项结构互异候选（`Alpha` 至 `Zeta`）隐去身份并打乱次序送交双盲反方审查。

### 1.2 阶段二 `16` 篇 arXiv 原文全文核查清单（严格遵循 arXiv API 使用规范 https://info.arxiv.org/help/api/index.html，请同时核查各篇论文具体许可条款）

本轮下载 `13` 篇 HTML 全文与 `3` 篇 PDF 全文（共 `8.5 MB`）逐一核对公式、假设与实验基线的 `16` 篇近两年（`2025–2026`）与经典基准文献如下：

| 机制方向与文献状态 | 原文链接（Abstract / HTML 或 PDF 全文） | 核心重合点 | 本轮实质差异与吸纳的最强竞争基线 |
| --- | --- | --- | --- |
| 有限码本非均等保护、词元重要性重排与索引指派（`2026` 预印本） | 1. *Recursive Spectral Graph Partitioning Coding for Index Assignment in Semantic Communications* (2026): https://arxiv.org/abs/2611.21238 · https://arxiv.org/html/2611.21238<br>2. *TONIC: Token-Centric Semantic Communication for Task-Oriented Wireless Systems* (2026): https://arxiv.org/abs/2605.21553 · https://arxiv.org/html/2605.21553<br>3. *Toward Robust Semantic Communications: Proactive Importance-Ordered Restructuring for Enhanced Unequal Error Protection* (2026): https://arxiv.org/abs/2604.00595 · https://arxiv.org/html/2604.00595 | 离散词元/状态索引在有限码本下的重要性分配与非均等保护 | 现有工作默认扩大码本单调改善高优先级事件；`Candidate-Alpha` 证出均匀独立状态下 `9 B (0%) -> 10 B (100%) -> 11 B (0%)` 最优定长漏警跳变（$M^\star=49153.5$），同时盲审证出最小状态概率偏斜 $w_{\min} < \frac{1}{2(K-3)}$ 或 `< 10.000062 B` 自定界前缀逃逸码即可零漏警击穿该跳变。 |
| 分布式协同互信息分配与非对称多模态冗余界（`2026` 预印本） | 4. *Synergy-Aware Symbol Allocation for Distributed Semantic Communication* (2026): https://arxiv.org/abs/2611.00648 · https://arxiv.org/html/2611.00648<br>5. *SynIB: Informational Bottleneck for Maximizing Synergy in Multimodal Learning* (2026): https://arxiv.org/abs/2606.09853 · https://arxiv.org/html/2606.09853<br>6. *Asymmetric Multimodal Learning: The Alignment Redundancy Bound and Decomposed JEPAs* (2026): https://arxiv.org/abs/2611.16639 · https://arxiv.org/html/2611.16639 | 零边际互信息协同特征在多端分布式链路中的符号分配与局部充分性失效 | `arXiv:2611.00648` 命题 1 研究逐标量分配；`R019-Theorem-III` 不仅补齐全部 `16` 个二元布尔函数精确有理数风险表（纠正 $A\oplus U$ 非均匀非零信息），更构造出 `9 B` 8 试次合并分裂联合码在 $\rho_c=2/3$ 处达成 `249799/1250000 = 0.1998392 < 0.20`，推翻打包帧逐位最优性声称。 |
| 队列时延信道、迟到信息融合与网络感知最优停时（`2026` 预印本） | 7. *Bits Through Queues With a Hard Packet Budget* (2026): https://arxiv.org/abs/2612.40354 · https://arxiv.org/html/2612.40354<br>8. *Flow-Matching-Based Wireless Video Transmission With Late-Information Integration* (2026): https://arxiv.org/abs/2612.05718 · https://arxiv.org/html/2612.05718<br>9. *NETSTOP: Network-Aware Test-Time Scaling for LLM Reasoning at the Edge* (2026): https://arxiv.org/abs/2612.14117 · https://arxiv.org/html/2612.14117<br>10. *Congestion-Aware Adaptive Routing for LLM Classification* (2026): https://arxiv.org/abs/2611.31001 · https://arxiv.org/html/2611.31001 | 队列状态相关传输延迟、硬包预算与网络状态感知停时规则 | 盲审严格将 `Candidate-Delta`（逐样本更快送达反而令最优停时价值从 `0.21` 恶化至 `0.25`）归约为慢队列到快队列的显式 Blackwell 随机退化矩阵，并证明现有 `9 B` 帧内 `0 B` 显式披露 `1 b` 网关优先级即可恒定恢复 `0.12` 风险。 |
| 语义 CSI 调度时效价值与结构化运动学动作差分（`2026` 预印本） | 11. *On the Scheduling Value of Semantic CSI* (2026): https://arxiv.org/abs/2612.12711 · https://arxiv.org/html/2612.12711<br>12. *Structured Kinematic Routing for Unified Action Difference Reasoning* (2026): https://arxiv.org/abs/2612.38162 · https://arxiv.org/html/2612.38162 | 反馈/CSI 过时退化与运动学层次状态动作推理 | 现有反馈增益常忽略 `9 B` 反向包头税返还、单巨帧头折叠与期望预算时间共享；`R019-EXP1` 在 `DS-055` 人类足底动力学轨迹上同时测试原始分层与同源渐进 KLT 码流，直面 `40+49 B` 非对称条件算术编码与 `72<->112 B` 时间共享凸包双刺客。 |
| 边信息函数压缩、特征超图零误差编码与分数图着色（经典发表 + `2026` 预印本） | 13. *Fractional Graph Coloring for Functional Compression with Side Information* (*IEEE TIT* / arXiv 2022): https://arxiv.org/abs/2204.11927 · https://arxiv.org/pdf/2204.11927<br>14. *Optimal Zero-Error Coding for Computing under Pairwise Shared Side Information* (2022): https://arxiv.org/abs/2211.03649 · https://arxiv.org/pdf/2211.03649<br>15. *Complementary Graph Entropy, AND Product, and Disjoint Union of Graphs* (*ISIT* / arXiv 2023): https://arxiv.org/abs/2305.01459 · https://arxiv.org/pdf/2305.01459<br>16. *HyperCactus: Finding All Minimum Cuts in Hypergraphs* (2026): https://arxiv.org/abs/2612.28393 · https://arxiv.org/html/2612.28393 | 成对混淆/兼容图着色、AND 乘积图熵与高阶超图结构 | 支撑 `Candidate-Beta` 同列表目标冲突图着色击穿定理，以及 `Candidate-Zeta` 在等成对兼容图 $K_3$ 下利用三元正交阵列 $OA(27,7,3,3)$ 证出的 $1092 \le C(16) \le 2592$ 超图覆盖分离与 `DS-056` 真实组合求解器实证检验。 |

### 1.3 阶段三 `--effort xhigh` 双盲审数学裁决（`3,307` 行 / `108 KB`，`exec_calls = 0, 0`）
两路互不通信的 `--effort xhigh` 盲审分委会（`Panel 1` `1,831` 行、`Panel 2` `1,476` 行）将 `Alpha, Beta, Gamma, Delta` 四项收紧为精确有限码长反例定理（免除已被 `0 B` 显式位或极小概率偏斜击穿的低信息实证），仅放行 `Epsilon`（`R019-EXP1`）与 `Zeta`（`R019-EXP2`）进入阶段四真实数据闭合帧实证，并植入 `36 B / 41 B` 粗层保底条件算术编码、`72 <-> 112 B` 期望成本时间共享凸包、`9 B` 稀疏异常掩码与静态特征跨家族泛化四大致命刺客。

---

## 二、六项精确有限码长反例与逆定理套件（[verify_r019_theorems.py](scripts/verify_r019_theorems.py) + 阶段五法医精化）

经 [verify_r019_theorems.py](scripts/verify_r019_theorems.py)（`2.88 s` 零近似有理数核验）与阶段五独立法医审计 `Audit 1` 严格精化（证书见 [r019_theorems_certificate.json](results/r019_theorems_certificate.json) 与 [r019_stage5_forensic_addendum.json](results/r019_stage5_forensic_addendum.json)）：

1. **`R019-Theorem-I`（`Epsilon` 硬/期望 `89 B` 因果 ACK 时效性翻转逆定理与分裂 Kraft 熵界 + `Delta` 信息性迟到 Blackwell 退化支配）**：
   - 在独立均匀三层信源 $C[32\text{ B}], D[32\text{ B}], E[16\text{ B}]$（$q=2^{256}, s=2^{128}$）与两独立 $p_e=1/2$ 前向时隙下，单巨帧（`88 B <= 89 B`）精确效用为 $\frac{4}{5}+\frac{1}{2}g_0$；穷举小字母表 `600,523` 组弱合成验证有限字母表 Cauchy–Schwarz 交集界 $\le \sqrt{M_1 M_2/q_0^3}$，确立硬 `89 B` 双描述精确上界 $V_{\mathrm{two}} \le \frac{3}{4}+\frac{1}{4}g_0+\frac{9}{8}2^{-92}+\frac{3}{40}2^{-56} < V_{\mathrm{giant}}$（并以 `(72 B CD, 17 B E_prefix)` 线上帧见证 `$2^{-56}$` 终端项尺度紧性）；计费 `9 B` 因果 ACK（`40+9+40=89 B`）硬预算翻转点为 $r_c = \frac{2}{5}$（$r=0.90$ 净胜 `+0.0625`，$r=0.10$ 净输 `-0.0375`）；
   - **阶段五 `Audit 1` 分裂 Kraft 熵上界精化**：在期望 `89 B` 预算下，`72 B` 与 `112 B` 混合（$\lambda = \frac{17}{40}$）达到名义值 $\frac{137}{160}=0.85625$（$r_{c,\mathrm{exp}}=\frac{17}{20}=0.85$）；枚举全部 `73` 个离散重构深度状态（`4` 个零松弛态 + `69` 个松弛 $\ge 8\text{ B}$ 态），若对 `4` 个零松弛态统一套用双包除数 `H/4` 给出的松上界为 `0.8593750000090538`（超出 `0.859375` 达 $9.05\times 10^{-12}$），而在 [build_r019_forensic_addendum.py](scripts/build_r019_forensic_addendum.py) 中按 **`1` 包状态省 `H/8` 字节、`2` 包状态省 `H/4` 字节** 求解精确凹变分驻点（$P_1^\star \approx 0.434555, P_2^\star \approx 0.565445$，最大熵节省 `0.377269 B`），严格证出 **$\mathbb{E}[U] \le 0.858607932 < 0.859375 < 0.8625 = V_{\mathrm{ACK}}(0.90)$**！同时证出 `36 B` 粗层保底压缩复制击穿快反馈的精确临界率为 $m > \frac{3}{10} = 30\%$；
   - 对 `Candidate-Delta`，有理数精确验证三类截止期观测后验在全部 $h\in[0,1]$ 上保持不变 MAP 动作 `(0, 0, 1)`，$R_{\mathrm{wait}}(h)=\frac{3}{25}+\frac{2}{25}h$ 在 $h_c=\frac{1}{2}$ 处发生停时反转，给出 $h=0 \to h$ 的显式 Blackwell 随机退化矩阵，并在线上核验同一 `9 B` 帧内 `0 B` 显式写入优先级位恢复恒定 `3/25 = 0.12` 风险。
2. **`R019-Theorem-II`（`Zeta` 等两两兼容图非 Helly 超图覆盖正交阵列下界 + `Beta` 有序无重缓存列表相变与冲突图着色击穿）**：
   - 系统 $\mathcal{H}$ 与 $\mathcal{N}$ 具有完全相同的单集基数、成对交集矩阵、Jaccard 矩阵与完全兼容图 $K_3$，但 $B=16$ 时 $\mathcal{H}$ 以 `8 B` 空载荷帧达 `100%` 零误差，而 $\mathcal{N}$ 在任意 `9 B` 帧下至多覆盖 $\frac{16,777,216}{43,046,721}\approx 38.9744\%$（因任意两覆盖立方体汉明交集 $2^{16-d_H}\ge 1$，对一切 $M\ge 2$ 严格小于并集上界）；穷举 $3^n$ 输入核验精确小规模覆盖数 $C(1..6)=(2,3,5,8,12,18)$，并利用三元强度 3 正交阵列 $OA(27,7,3,3)$ 对比子空间维数不可能证明（$\mathbb{R}^9$ 中 `dim 12 > 8`）严格证出 $C(7)\ge 28 \implies \mathbf{1092 \le C(16) \le 2592}$（排除 `10-bit` 码本，确立闭合帧精确 `8 B` vs `10 B` 分离，渐近分数覆盖率 $\log_2(3/2)\approx 0.58496\text{ b/task}$）；
   - **阶段五 `Audit 1` 对 `Beta` 假设精确表述限定**：在接收端缓存 $H=1$ 为从 $[K]$ 中**均匀抽取 $m$ 个互异目标组成的有序候选列表**（不仅要求 $(T,Z)$ 边际均匀，从而排除拉丁方/模和构造）、且等边际 `50%` 包送达满足 $P(S=1\mid H=1)=r, P(S=1\mid H=0)=1-r$ 时，锚点排斥逆定理 $1-A_1\ge\frac{K-m}{K-1}(A_0-\frac{1}{K})$、相变阈值 $r_c=\frac{511}{767}$ 与置换唯一性 $A_1=1\implies f(T,Z)=\pi(Z)$ 严格成立（小规模穷举 `320` 个编码器零违例）；而一旦真实同列表目标冲突图满足 $\chi(G)\le m$，纯目标着色即在同 `9 B` 帧内同时达成 $A_1=1, A_0=\frac{m}{K}=\frac{1}{2}$。
3. **`R019-Theorem-III`（`Alpha` 定长罕见报警跳变与充分偏斜击穿条件 + `Gamma` `9 B` 8 试次合并分裂联合码反例）**：
   - 精确验证 $D^\star(M)$ 与阈值 $M^\star = \frac{98307}{2}=49153.5$，确立均匀独立状态下 `9 B (0%) -> 10 B (100%) -> 11 B (0%)` 最优漏警跳变；**按阶段五 `Audit 1` 精确区分充分与充要条件**：一般非均匀分布下最优漏警条件由同时依赖最小权 $w_{\min}$ 与最大权 $w_{\max}$（共享报警态 $(\hat{X}=x_{\max},\hat{R}=1)$）的精确不等式决定，而 $w_{\min} < \frac{1}{2(K-3)}$ 是零额外字节击穿 `10 B` 跳变的**充分条件**（例如存在 `1` 个零概率状态即可恢复 `0%` 漏警），且线上验证的无损自定界前缀逃逸码以平均闭合帧长 `10.00006103 B`（Kraft 和 $\frac{8388481}{8388608}<1$）同时实现状态与报警双零误差；
   - 穷举 `Candidate-Gamma` 全部 `16` 个二元布尔函数有理数风险表（标量交叉点 $\rho_c=\frac{2}{3}$ 处最小风险 `1/5 = 0.20`），并在线上字节级验证 `2 × 9 B = 18 B` 的 8 试次合并分裂联合码（将 $U^8=1^8$ 合并入 `11111110`，腾出 1 个码字按 $A_1$ 分裂 $U^8=0^8$）在 $\rho=2/3$ 处精确实现逐坐标最优 MAP 风险 **$\frac{249799}{1250000} = 0.1998392 < 0.20$**。

---

## 三、`R019-EXP1` 实证与法医复核（`DS-055`：PhysioNet `gaitpdb v1.0.0` 去重 `164` 名唯一受试者足底 VGRF 轨迹）

### 3.1 密码学跨标签重复录制拦截与阶段五 `Audit 1` 法医核验不变量
- **官方 `SHA256SUMS.txt` 全量核验与重复录制法医剔除**：校验 `311/311` 个官方 SHA-256 清单条目零偏差；在官方标称 `165` 个受试者编号中，切分前 SHA-256 去重断言当场捕获 **`JuCo26_01.txt` 与 `JuPt01_01.txt` 字节级完全一致**（共享摘要 `888d6082218d1e6283e2dcf4e19075306b121aaa0be4959e57e281479f974ebd`），当即剔除重复标签保留 **`164` 名密码学唯一受试者**，分层切分为 `64 dev_train / 24 dev_cal / 38 dev_eval / 38 holdout_locked[0400]`（每名受试者 `8` 段不重叠 `2.56 s` 步态段）。
- **阶段五 `Audit 1` 独立核验不变量**：从原始 `.txt` 重构全部 `126` 名开发池受试者共 **`4,128,768` 个 `0.11 N` 硬件 ADC 整数不匹配数为 `0`**；从 `%.16e` CSV 独立复算全部 `163` 项均值、分位数与 `10,000` 次受试者整群 Bootstrap 置信区间 **`E_max = 0.0`**；独立编写纯字节解码器重放最大浮点差 **`E_max = 2.22×10^-16`**；全部 `8,432` 个实验闭合帧（加补遗反向损坏帧）共 **`3,027,656 / 3,027,656`（`100.000000%`）** 单比特翻转悉数被 CRC-16 拒收。
- **阶段五 `Audit 1` 预注册字面差异透明披露**：① [PREREGISTRATION_zh.md](PREREGISTRATION_zh.md) 第 2.2 节文字误写为“`16` 帧 × `16` 传感器 = `256` 维”，而主代码 [run_exp1.py](exp1_causal_ack_timeliness/run_exp1.py) 实际运行 `32` 帧（`80 ms` 步长）× `16` 传感器 = `512` 维 KLT，我们在法医补遗 [r019_stage5_forensic_addendum.json](results/r019_stage5_forensic_addendum.json) 中完整补跑了字面 `256-D`（`160 ms` 步长）KLT 对照，确认两种维度下 `H2 = False` 与 `UNLOCK_HOLDOUT = NO` 完全一致；② `SENSOR_XY_MM` 采用 Hausdorff 文档归一化足底平面坐标计算相对 2D 压力中心（`COP`）误差，因 `tau_cop` 系 `dev_train` 同坐标系经验 `P92` 分位数，仿射单位缩放对效用判定严格不变。

### 3.2 `dev_eval`（`38` 名未见人类受试者整群、`304` 段步态轨迹，闭合预算 `89 B`）主结果对账表

| 协议方案（前向 `8 B` 头 `seq=0`+CRC16；反向计费 `9 B` 帧） | 闭合字节账本 (`B`) | 分支 A：`Raw80B` 均值效用 (`dev_eval`) | 分支 A 独立耗时 (`ms`/段) | 分支 B：`EqualCompressed` (`512-D` KLT) 均值 | 分支 B (`256-D` KLT 补遗核对) | 分支 B (`512-D`) 独立耗时 (`ms`/段) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `S1_giant88`（单巨帧一次发完整 `80 B`） | `88` (硬) | `0.8000` | `0.003` | `0.6331` | `0.6512` | `0.517` |
| `S2_dupC80`（双包无损复制 `32 B` 粗层） | `40+40=80` (硬) | `0.7500` | `0.121` | `0.5418` | `0.4998` | `0.124` |
| `S3_asym72_17`（`72 B CD` + `17 B E_prefix`） | `72+17=89` (硬) | `0.7500` | `0.006` | `0.5841` | `0.5979` | `0.504` |
| `S4_cpDup88`（对称 `2×44 B` 粗层保底条件算术压缩） | `44+44=88` (硬) | `0.8092` ($m_{36}=15.79\%$) | `0.282` | `0.5758` ($m_{36}=0\%$) | `0.5418` | `0.178` |
| **`S5_asym40_49`（校准最强硬 `89 B`：`40 B C` + `49 B` 粗层保底压缩 `CD`）** | **`40+49=89` (硬)** | **`0.9285`** ($m_{41}=71.38\%$) | `1.534` | **`0.6049`** ($m_{41}=0\%$) | `0.5760` | `0.209` |
| `ExpectedHull_89B`（评估集可变长期望预算时间共享上凸包） | `89.0` (期望) | `0.9285` (`S5` 单顶点) | — | **`0.6463`** (`0.575×72B + 0.425×112B`) | **`0.6553`** (`88<->128B`) | — |
| **`F1_fastACK_r90`（`90%` 最终有效 ACK，且 $r=0.90$ 按时到达）** | **`40+9+40=89` (硬)** | **`0.8625`** | `0.010` | **`0.6356`** | `0.6071` | `0.224` |
| **`F2_lateACK_r10`（同为 `90%` 最终有效 ACK，仅 $r=0.10$ 按时到达）** | **`40+9+40=89` (硬)** | **`0.7625`** | `0.068` | **`0.5522`** | `0.5118` | `0.130` |
| `Fneg_crcCorrupt_safeFallback`（反向帧单比特损坏 -> `72/72` 拒收安全重传粗层） | `40+9+40=89` (硬) | `0.7500` | `0.070` | `0.5418` | `0.4998` | `0.130` |
| `Fneg_flippedACK`（合法 CRC 翻转 ACK/NACK 极性负对照） | `40+9+40=89` (硬) | `0.5250` | `0.071` | `0.3792` | `0.5654` | `0.413` |

### 3.3 机制拆解：为何 `H1` 与 `H2` 均被刺客拦截，同时精确划定因果反馈时效性的真实生存区
1. **原始物理分层流（`Regime-A`）：非对称 `+5 B` 载荷倾斜跨过压缩相变点直接击穿计费快反馈（`H1 = False`, `K07` 触发）**：
   - 双足步行中支撑相与摆动相交替出现大量零力传感器，令 `dev_train` 时空条件二进算术编码将 `64 B` 原始 `(C, D)` 无损压缩至**中位数 `40.0 B`**（均值 `40.35 B`，四分位距 `[37.0, 42.0] B`）；
   - 这恰好落在极具戏剧性的临界区间：对称双包 `S4_cpDup88` 每包仅有 `36 B` 载荷，仅能在 $m_{36} = 15.79\% < 30\%$ 的步态段装下完整 `CD`（效用 `0.8092 < 0.8625`）；但**非对称无状态协议 `raw_S5_asym40_49` 仅把第 2 包扩至 `41 B` 载荷（`40 B + 49 B = 89 B`），恰好越过 `40.0 B` 中位数峰值，令完整无损装入率飙升至 $m_{41} = 71.38\%$**，以 **`0.9285`** 反超计费快反馈 `0.8625` 达 **`-0.0660`（`38` 名受试者整群 `98.75% CI [-0.0906, -0.0380]`）**！
2. **同源渐进 KLT 压缩流（`Regime-B`）：硬单次 `89 B` 预算下的因果时效性正负翻转成立，但被可变长期望预算时间共享凸包追平（`H2 = False`, `K08` 触发）**：
   - 当无状态与反馈双方公平运行在已正交去相关的 `512-D` KLT 渐进码流上时，二次算术重压缩长度均值为 `61.00 B`（最小 `57 B`，$m_{36} = m_{41} = 0.00\%$），彻底封死了无损重压缩捷径；
   - **在硬单次 `89 B` 预算约束下**，计费快反馈 `klt_F1_fastACK_r90`（`0.6356`）显著击败校准选出的最强硬 `89 B` 无状态基线 `klt_S5_asym40_49`（`0.6049`），净增益 **`+0.0306`（`98.75% CI [+0.0103, +0.0490]`，`31/38 = 81.6%` 受试者胜出；亦高于 `88 B` 单巨帧 `0.6331`）**，而最终反馈准确率完全相同（`90%`）却迟到的 `klt_F2_lateACK_r10`（`0.5522`）净亏 **`-0.0527`（`98.75% CI [-0.0790, -0.0306]`）**——**纯因果时效性摆幅达 `+0.0834`**；
   - **为何 `H2` 仍严守预注册门限判负**：一旦允许跨周期可变长公开时间共享，`dev_eval` 上的 `72 B (单包 CD*)` 与 `112 B (C*, CD*)` 以权重 `0.425` 混合（平均成本严格 `89.0 B`）达到 **`0.6463`**，反超快反馈 **`-0.0108`（`98.75% CI [-0.0570, +0.0331]`）**（且在字面 `256-D` 高相对码率下 `88 B` 单巨帧已直接领先 `-0.0441`）。这以零自由度证出：**计费因果 ACK 时效性优势真实存在，但严格限定于“信源已充分去相关压缩、单周期字节上限硬锁死（禁止 `112 B` 突发超支时间共享）、且单巨帧尚未饱和总维度”的三重交集窗口**。

---

## 四、`R019-EXP2` 实证与法医复核（`DS-056`：COSEAL `ASlib` 三大组合求解基准 `3,286` 实例）

### 4.1 阶段五 `Audit 2` 法医审计发现与洁净去别名纯静态特征重放
- **原始校验与 CRC 不变量**：`ASP-POTASSCO`、`QBF-2016`、`SAT12-INDU` 全部 `9/9` 个官方原始文件 SHA-256 核验通过；`%.16e` CSV 至 JSON 汇总复算 **`E_max = 0.0`**；主实验 `25,872` 个闭合帧 + 补遗去别名重放 `5,280` 个闭合帧共 **`2,399,232 / 2,399,232`（`100.000000%`）** 单比特翻转被 CRC-16 悉数拒收；4 求解器非空子集极大两两兼容团精确枚举为 **`12` 个**（`4` 个大小为 7 的星团 + `8` 个大小为 4 的三元相交上闭集）。
- **阶段五 `Audit 2` 揭示并闭环修复的四项法医事项**：
  1. **预注册公式笔误澄清**：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md) 第 3.2 节误写 `$4^{16}=65,536$`（实际 $4^{16}=2^{32}$，16 比特 = `65,536` 码字），而 [run_exp2.py](exp2_aslib_helly_hypergraph_covering/run_exp2.py) 实际实现的是完全合法的 **`(5, 5, 6)` 分块乘积超图覆盖码 `Z4b_10B_ProdHyper`**（码本大小 $24 \times 24 \times 113 = 65,088 \le 65,536$，严格装入 `2 B` 载荷 / `10 B` 闭合帧）及双求解器位图 `Z4a_10B_TwoSolver`（$2^{16}=65,536$）；
  2. **跨竞赛目录同源实例别名与动态探测特征剥离（`K02` & 第 3.4 节）**：官方 `ASlib` 不同竞赛目录中存在共享 `.cnf` 基名或相同静态特征的同源实例，且默认 `feature_values.arff` 含 `ASP Dynamic-1..4` 与 `SAT ls_gsat/ls_saps` 局部搜索探测列；我们在 [build_r019_forensic_addendum.py](scripts/build_r019_forensic_addendum.py) 中解析官方 `description.txt` `feature_steps:` 仅保留纯静态特征（`ASP: 38` 维、`QBF: 46` 维、`SAT: 91` 维），剔除全部 `49` 个跨池基名/静态特征签名重合评估实例，并将 `Z3` 与批次采样替换为 `SHA-256` 跨进程确定性种子（重复重放 **`E_max = 0.0`**），完全确认 `H3 = False` 与 `H4 = False`；
  3. **打乱负对照跨零登记（`K12`）**：因跨家族特征模型本身泛化至未见家族时接近基线，`Z4b_10B_Op - Zneg_10B_Shuffled` 为 `+3.98 pp` 但 `98.75% CI [-11.36, +19.60] pp` 跨零，诚实标记 `K12 = True`。

### 4.2 `dev_eval`（`44` 个未见基准家族、`716` 实例，自然 SLA $\tau = 0.25\,\tau_{\mathrm{cutoff}}$，保留 `19.99%` 不可解空集）主结果

| 闭合帧协议 / 理论界 | 闭合帧长 (`B`) | 全体评估集（`44` 家族均值） | `ASP-POTASSCO` (`15` 家族) | `QBF-2016` (`22` 家族) | `SAT12-INDU` (`7` 家族) | 去别名+纯静态特征洁净重放（`44` 家族） | 独立耗时范围 (`ms`/16批) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Z0_8B_SBS`（校准最强 `<=9 B` 可部署：零载荷单最佳求解器）** | **`8`** | **`45.83%`** | `62.78%` | **`44.32%`** | `14.29%` | **`51.04%`** | `0.002–0.003` |
| `Z1_9B_SparseExc_Op` / `Oracle`（`1 B` 稀疏异常掩码） | `9` | `42.71%` / `49.15%` | `63.89%` / `68.33%` | `37.31%` / `47.16%` | `14.29%` / `14.29%` | `47.16%` (Op) | `0.48–1.00` / `0.07–0.09` |
| `Z2_9B_PrefixTrunc_Op` / `Oracle`（`1 B` 动作前缀截断） | `9` | `41.48%` / `47.25%` | `63.61%` / `65.28%` | `35.04%` / `45.45%` | `14.29%` / `14.29%` | — | `0.40–0.92` / `0.005–0.006` |
| `Z3_9B_MaxCov256_Op` / `Oracle`（`1 B` 训练集最大覆盖 256 码本） | `9` | `41.86%` / **`54.83%`** | `73.61%` / `80.56%` | `28.98%` / `50.19%` | `14.29%` / `14.29%` | `40.63%` (Op) | `0.37–0.94` / `0.06–0.08` |
| `Z4a_10B_TwoSolver_Op` / `Oracle`（`2 B` 双求解器逐实例位图） | `10` | `47.16%` / `54.45%` | `68.61%` / `69.44%` | `42.99%` / `57.01%` | `14.29%` / `14.29%` | — | `5.79–14.11` / `0.007–0.034` |
| **`Z4b_10B_ProdHyper_Op` / `Oracle`（主测 `2 B` `(5,5,6)` 乘积超图覆盖）** | **`10`** | **`45.45%`** / **`59.75%`** | `73.61%` / **`86.11%`** | `36.17%` / `56.25%` | `14.29%` / `14.29%` | **`44.13%`** / **`62.59%`** | `0.47–1.15` / `0.07–0.09` |
| `Z5_12B_Full4Solver_Op` / `Oracle`（`4 B` 无损 4 求解器全指派上界） | `12` | `48.67%` / **`64.87%`** | `73.61%` / **`86.67%`** | `42.61%` / **`66.10%`** | `14.29%` / `14.29%` | — | `0.39–1.05` / `0.005` |
| `Analytical_8B`：真实最优 $\alpha_f^{16}$ vs 成对团预测 $\beta_f^{16}$ | `8` (解析) | **`63.149%` vs `63.149%` (`0.00 pp`)** | `80.05%` vs `80.05%` | `67.17%` vs `67.17%` | `14.31%` vs `14.31%` | `0/44` 家族 $\beta_f > \alpha_f$ | — |
| `Analytical_9B`：4 常值码字容斥下界 $L_f$ vs 图并集预测 $G_{9,f}$ | `9` (解析) | **`63.153%` vs `64.034%` (`<= +0.881 pp`)** | — | — | — | 对偶打包上界均值 `63.959%` | — |

### 4.3 双重科学证伪：跨家族静态特征漂移与真实求解器硬度有序集中（`H3 = False / K10`，科学端点 `H4 = False / K11`）
1. **先知结构增益真实存在，但跨未见家族静态特征漂移吞噬了可部署 `10 B` 超图码收益（`H3 = False`, `K10` 触发）**：
   - 在先知运行时间集 $S_x$ 下，`10 B` `(5,5,6)` 乘积超图覆盖码 `Z4b_10B_Oracle` 达到 **`59.75%`**（洁净集 **`62.59%`**，达 `12 B` 全指派可行天花板 `64.87%` 的 **`92.1%`**），比 `8 B` 全局 `SBS`（`45.83%`）高 **`+13.92 pp`**，比同为 `10 B` 的双求解器位图 `Z4a_Oracle`（`54.45%`）高 `+5.30 pp`；
   - 然而当发送端仅能观测静态实例特征且面对**未见生成器家族**（尤以 `QBF-2016` 为甚）时，特征预测器的跨家族校准偏移令多求解器切换频繁误选超时求解器，`Z4b_10B_Op` 跌至 **`45.45%`**，反输零载荷 `8 B` `SBS` **`-0.38 pp`（`98.75% CI [-16.76, +15.44] pp`）**，在去别名纯静态特征重放上更以 **`44.13% vs 51.04%` 净输 `-6.91 pp`**！
2. **真实 NP/PSPACE 基准家族不存在对称非 Helly 循环——`44/44` 家族 $\beta_f = \alpha_f$ 且无限制 `9 B` 图乐观上限 `<= +0.881 pp`（科学端点 `H4 = False`, `K11` 触发）**：
   - `Candidate-Zeta` 的 `+2 B` 理论分离建立在三类等概率循环子集 $\{a,b\},\{a,c\},\{b,c\}$（无全局交点但两两相交）之上；然而在真实 `SAT/ASP/QBF` 家族内部，实例可行性高度遵循**内在实例硬度嵌套**（简单实例多求解器共解，中等实例由该家族主导求解器覆盖，极难实例 $S_x=\varnothing$ 全灭）；
   - 因此在全部 **`44 / 44`（`100%`）** 个主自然 SLA 评估家族上，极大两两兼容团覆盖率与单最佳求解器覆盖率完全相等（**$\beta_f - \alpha_f = 0$**，`8 B` 单消息图乐观偏差精确为 **`0.0000 pp`**，即使放宽至 $\tau = 1.00\,\tau_{\mathrm{cutoff}}$ 合并池偏差亦仅 `0.016 pp`）！同时，阶段五 `Audit 2` 给出了一锤定音的精确容斥证明：仅包含 4 个常值码字 `{(0)^16, (1)^16, (2)^16, (3)^16}` 的平凡 `9 B` 码本在家族 IID 抽样下的精确成功率均值已达 **`63.153%`**（而 `9 B` 两两团并集上界均值为 **`64.034%`**，家族匹配对偶打包 LP 上界为 `63.959%`），严格证出**任意无限制 `9 B` 码本的两两兼容图乐观高估在数学上至多不超过 `+0.881 pp`（`98.75% CI [-0.00, +3.52] pp << 5.00 pp`）**（此前 `dev_summary.json` 中 `9.20 pp` 差值源于被减数为冻结在跨家族训练集上的单一固定码本 `Z3_Oracle = 54.83%`，而非家族最优无限制 `9 B` 码本）。

![R019 四联诊断图](figures/fig_r019_diagnostic.png)

---

## 五、科学故事精炼（遵循 `good-story` 证据边界规范）

### 最强故事
均匀定长假设下的有限码长信息论可以构造出极具诱惑力的反直觉分离——从相等 `90%` 反馈可靠性下的计费因果 ACK 时效性正负反转（`+0.0625 vs -0.0375`），到具有完全相同两两兼容图 $K_3$ 却相差 `+16 bits`（`8 B vs 10 B`）的非 Helly 超图覆盖鸿沟；然而当这些理论反例在严格闭合帧计费下接受真实人类足底生物力学轨迹（PhysioNet `gaitpdb` 去重 `164` 名受试者）与三大组合求解基准（COSEAL `ASlib` `SAT/ASP/QBF` `3,286` 实例）的正面检验时，真实数据的物理与组合结构精准改写了每一条边界：在原始分层轨迹上，仅向第 2 包倾斜 `+5 B` 的非对称粗层保底条件算术编码（`40+49 B`）跨越 `40.0 B` 压缩长度中位数（$m_{41}=71.38\%$），以 `0.9285` 直接反超计费快反馈（`0.8625`）；仅在已扣除相关性与熵冗余的同源渐进 KLT 流且硬锁死单次 `89 B` 上限时，因果反馈时效性才展现出 `+0.0306` 净胜与 `+0.0834` 时效摆幅，一旦放开可变长期望成本混合即被 `72<->112 B` 时间共享凸包（`0.6463`）追平；而在组合求解器指派中，`44/44` 个真实问题家族遵循实例硬度嵌套导致两两团覆盖率恒等于单最佳求解器覆盖率（$\beta_f = \alpha_f$，`9 B` 图乐观偏差上限 `<= 0.881 pp`），且跨未见家族的静态特征漂移令可部署 `10 B` 超图覆盖码反输零载荷 `8 B` 单最佳求解器。

### 这个故事为什么成立
- **关键矛盾**：信息论反例常将“均匀独立无结构信源 + 硬定长帧 + 先知状态可见”捆绑在一起，掩盖了真实物理/算法数据中**非对称算术压缩相变、跨周期时间共享凸包、实例硬度嵌套集中与跨分布特征预测失配**四大主导力量。
- **关键转折**：① `DS-055` 上对称 `36 B` 复制因 $m_{36}=15.79\% < 30\%$ 失败，而非对称 `41 B` 第 2 包因跨过 `40.0 B` 压缩中位数跃升至 $m_{41}=71.38\%$ 一举翻盘；② 同源 `512-D` KLT 流将二次压缩锁死在 `61.0 B`（$m=0\%$），干净分离出“硬单次 `89 B` 预算快 ACK 胜 `+0.0306`”与“期望 `89 B` 预算 `72<->112 B` 混合反超 `-0.0108`”；③ `DS-056` 上 4 常值码字精确容斥下界（`63.153%`）与 `9 B` 图预测（`64.034%`）将非 Helly 乐观偏差压缩在 `0.881 pp` 以内。
- **对领域的意义**：提供了一套经 `5,473,216` 次单比特翻转 CRC-16 核验的六项精确有限码长反例/逆定理机器证书，同时为反馈控制与任务动作编码确立了可复用的工程判据——**计费因果反馈仅在已熵去相关信源的硬单次延迟/帧长预算下不可替代；多动作超图覆盖码仅在跨分布校准可靠的接收/发送特征下才优于零载荷常值动作**。

### 故事主线
1. **研究缺口**：在全额返还反向帧字节、允许单巨帧折叠与训练集统计编码后，哪些通信反例仍具真实物理生命力？
2. **六项精确数学基准**：机器核验 `Epsilon`（分裂 Kraft 熵界 `0.858608 < 0.859375`）、`Delta`（Blackwell 迟到模拟与 `0 B` 优先级位）、`Zeta`（$OA(27,7,3,3)$ 证出 $1092 \le C(16) \le 2592$）、`Beta`（$r_c=511/767$ 与冲突图着色）、`Alpha`（`0%->100%->0%` 漏警跳变与前缀逃逸码）及 `Gamma`（`9 B` 8 试次合并分裂码 `0.1998392 < 0.20`）。
3. **物理步态第一转折（`DS-055` 原始分层）**：切分前拦截官方重复录制 `JuCo26 == JuPt01`；非对称 `40+49 B` 粗层保底条件算术编码跨过 `40.0 B` 中位数（$m_{41}=71.38\%$），击败计费快反馈 `-0.0660`。
4. **物理步态第二转折（`DS-055` 同源渐进 KLT）**：封死二次压缩（`61.0 B`）后，硬 `89 B` 下快反馈净胜 `+0.0306`、慢反馈净输 `-0.0527`（时效摆幅 `+0.0834`），但可变长期望预算 `72<->112 B` 混合（`0.6463`）追平并微超快反馈。
5. **组合求解双重证伪（`DS-056` `SAT/ASP/QBF`）**：`44/44` 家族 $\beta_f = \alpha_f$ 且 4 常值码字容斥证出 `9 B` 图乐观上限 `<= 0.881 pp`；跨家族静态特征漂移令可部署 `10 B` 超图码（洁净集 `44.13%`）输给 `8 B` `SBS`（`51.04%`）。
6. **封存与切换裁决**：四项预注册主假设诚实判负，双留出集 `0400` 完好封存，`R019` 按原协议收尾发布后立即切入**实例 B｜生成先验与关键事实保护**专项路线。

### 证据地图

| 核心主张 | 原始证据位置 | 限制与适用边界 |
| --- | --- | --- |
| 非对称 `40+49 B` 粗层保底条件算术编码在未见受试者原始 `80 B` 步态状态上达 $m_{41}=71.38\%$（效用 `0.9285 > 0.8625`），而在同源 `512-D` KLT 流上硬 `89 B` 快 ACK 胜 `+0.0306`、慢 ACK 输 `-0.0527`、期望 `72<->112 B` 混合达 `0.6463` | [dev_summary.json](exp1_causal_ack_timeliness/results/dev_summary.json) · [dev_eval_episodes.csv](exp1_causal_ack_timeliness/results/dev_eval_episodes.csv) · [r019_stage5_forensic_addendum.json](results/r019_stage5_forensic_addendum.json) | 期望预算混合优势依赖链路层允许 `42.5%` 周期突发传输 `112 B`（双帧）；若物理时隙硬性截断单周期 $\le 89\text{ B}$ 且相对码率处于欠饱和区（如 `512-D` 取 `80` 模态），快因果 ACK 仍具显著净正收益。 |
| `ASlib` 三领域 `44/44` 评估家族满足 $\beta_f=\alpha_f$，无限制 `9 B` 图乐观高估上限 `<= +0.881 pp`，且静态特征跨未见家族预测令 `Z4b_10B_Op` 输给 `8 B` `SBS` | [dev_summary.json](exp2_aslib_helly_hypergraph_covering/results/dev_summary.json) · [r019_stage5_forensic_addendum.json](results/r019_stage5_forensic_addendum.json) | 若应用场景为同分布已知家族内调度或拥有低成本在线探测特征使特征校准可靠（逼近 `Z4b_Oracle = 59.75% / 62.59%`），`10 B` 乘积超图覆盖码仍显著优于 `8 B/9 B` 基线。 |
| 六项精确有限码长反例与逆定理（含分裂 Kraft 熵界 `0.858608 < 0.859375` 与 $OA(27,7,3,3)$ 覆盖下界 $C(16)\ge 1092$） | [verify_r019_theorems.py](scripts/verify_r019_theorems.py) · [r019_theorems_certificate.json](results/r019_theorems_certificate.json) · [r019_stage5_forensic_addendum.json](results/r019_stage5_forensic_addendum.json) | 纯数学零近似有限码长定理；如定理限定条件所示，一旦信源偏离均匀分布或允许可变长自定界编码，`Alpha` 与 `Beta` 的相变可被经典前缀码或冲突图着色消解。 |

### 薄弱点
1. **可变长期望混合在评估集后验凸包 vs 校准集冻结顶点的差异（`DS-055`）**：在 `24` 人 `dev_cal` 上 `klt_S5_asym40_49` 恰处于局部凸点（令校准冻结混合选为单顶点 `S5`），而在 `38` 人 `dev_eval` 上 `72 B <-> 112 B` 弦线高出快反馈 `+0.0108`；按预注册最严口径（凡评估集实测时间共享凸包反超即触发 `K08`）我们诚实判 `H2 = False`。
2. **`ASlib` 官方跨年份竞赛目录同源衍生风险（`DS-056`）**：字面目录家族划分虽零交集，但跨年份基准集存在同源 `.cnf` 与重名逻辑程序实例；本轮已在法医补遗中通过基名规范化与静态特征签名黑名单剔除全部 `49` 个重合实例完成洁净重放验证，后续若复用 `ASlib` 须在切分前执行特征+基名传递闭包聚类。
3. **两套留出集均未启封（开发评估集证伪与边界结论）**：因 `K07, K08, K10, K11, K12` 触发，本轮全部实证数据均来自 `dev_eval`，严格标定为经两路 `--effort xhigh` 独立法医审计复算的开发评估集证伪与机制边界结论。

---

## 六、独立复算命令清单、轮次裁决与 `R020`（实例 B 专项路线首轮）切换部署

### 6.1 从 GitHub 独立复算命令（在仓库根目录下运行，公开证书核验无需私有路径）
```bash
# 1. 零近似复算 R019 全部六项精确有理数有限码长定理与 46,328 次单比特 CRC-16 翻转核验（约 3 秒）
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R019/scripts/verify_r019_theorems.py

# 2. 若已按脚本配置官方公开数据目录（SEMCOM_LOCAL_DIR），可从官方源暂存、校验 SHA-256 并完整复算 EXP1、EXP2、法医补遗与四联图：
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R019/scripts/stage_ds055_physionet_gaitpdb.py
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R019/scripts/stage_ds056_coseal_aslib.py
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R019/exp1_causal_ack_timeliness/run_exp1.py
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R019/exp2_aslib_helly_hypergraph_covering/run_exp2.py
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R019/scripts/build_r019_forensic_addendum.py
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R019/scripts/plot_r019_diagnostic.py
```

### 6.2 轮次分类裁决与 `R020` 专项切换任务
- **轮次分类裁决**：
  - **归档为精确有限码长反例与逆定理**：`R019-Theorem-I`（`Epsilon` 硬/期望 `89 B` 逆定理与分裂 Kraft 熵界 + `Delta` Blackwell 迟到退化与 `0 B` 优先级位）、`R019-Theorem-II`（`Zeta` $OA(27,7,3,3)$ 超图覆盖界 $1092 \le C(16) \le 2592$ + `Beta` $r_c=511/767$ 与冲突图着色）、`R019-Theorem-III`（`Alpha` $M^\star=49153.5$ 漏警跳变与无损前缀码 + `Gamma` `9 B` 8 试次合并分裂码 `249799/1250000`）；
  - **实证证伪并归档物理/组合边界**：`R019-EXP1`（`K07, K08` 触发，留出集 `0400` 封存）与 `R019-EXP2`（`K10, K11, K12` 触发，留出集 `0400` 封存）。
- **`R020`（切换后第 1 轮 · 实例 B｜生成先验与关键事实保护 + 第五份四轮导师比较报告）立即启动**：
  1. 只读复核已发布的 `rounds/R001/exp1_matched_posterior_surprisal/` 与 `rounds/R004/exp1_survivor1_cfg_hull_sidechannel/`（不重开退役/封存集），逐样本复算二选一与十分类排名反转根因及衰落+突发擦除下 `+67 / -342` 位置损益账；
  2. 启动按完整原图隔离的自然可见邻域多位门牌上下文小试，严格排查遮挡边缘/尺寸泄漏，实测原图读出 → 无噪编解码 → 带噪直接译码 → 生成译码，以及 `{自然, 中性, 随机打乱, 受控误导}` 配对上下文干预；
  3. 构建强接收端校准/后验融合对手与同预算事实歧义保护编码对照，将事实评测规则与脱敏统计公开至本分支，并同步完成 `rounds/R020/ADVISOR_COMPARISON_R017_R020_zh.md`。
