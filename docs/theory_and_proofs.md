# 三篇 IEEE TWC / JSAC 论文的系统模型、命题与证明

本文将层次一的冻结潜表示、生成先验和离散码本，与层次二的波形处理、分层广播和软解调相连。三篇独立成稿，编号首位表示论文，第二位表示该文中的命题或公式序号。每篇末尾给出六节安排和复杂度表。

| 论文 | 理论可检验量 | 需要单独实验验证的量 |
|---|---|---|
| 1 · TWC | 实投影超额峰度、复功率中位数、逐行载波间干扰能量 | 相关潜变量的尾概率、误警、最终图像质量 |
| 2 · JSAC / TWC | 数字层信息率、残差维数、检错后抵消误差 | 有限码长块错率、漏检率、广播感知质量 |
| 3 · TWC | 后验风险分解、中心化范数比、离散路径可达性 | 后验校准、历史决策误差、生成质量 |

**排版与计量约定。** 公式采用 LaTeX 的 amsmath、amssymb 记法。移入 IEEEtran 时可用下列导言和环境，中文工作稿另用 XeLaTeX 与 ctex。保留手动标号时使用原展示环境。若采用自动编号，将展示环境换为 equation，并将手动标号换成对应的引用标签。每篇分别使用两次 proposition 环境，证明使用 IEEEproof。复共轭、共轭转置和普通转置分别记作 \(^{*},\,^{\mathrm H},\,^{\mathrm T}\)。\(\mathcal{CN}(0,V)\) 表示实部与虚部独立、各方差为 \(V/2\) 的零均值复高斯分布。除注明 dB 外均用线性功率比。CBR 的分母为原图实标量个数 \(D_{\rm src}=H_{\rm im}W_{\rm im}C_{\rm im}\)，分子为复信道使用次数。

~~~latex
\documentclass[journal]{IEEEtran}
\usepackage{amsmath,amssymb}
\newtheorem{proposition}{Proposition}
% \begin{proposition} ... \end{proposition}
% \begin{IEEEproof} ... \end{IEEEproof}
~~~

复杂度均计**新增在线通信处理**。表中 \(N\) 表示该行输入长度，\(K\) 在第二篇指接收机数，在第三篇指码本大小。冻结网络的一次推理单列为公共成本，固定码表、置换、温度和广播工作点均可预存。表中的线性译码成本要求稀疏图的边数与块长同阶且标准信道译码轮数有固定上限。没有额外的接收机外循环。

---

# 论文 1 · IEEE TWC

**Blind Burst-Interference Suppression for OFDM-DeepJSCC via Latent Gaussianization and Complex MAD-Bayes Shrinkage**

## 1.1 系统模型与空口预算

冻结的联合信源信道编码器将图像映为 \(D=2MN\) 个实潜变量。中心化和功率标定后记为 \(\mathbf u\)，满足 \(\mathbb E\|\mathbf u\|_2^2=MN\)。对 \(L\mid D\)，采用双方已知、独立于数据的跨图块置换 \(\mathbf P\) 和实正交等模矩阵 \(\mathbf H_L\)，例如归一化 Walsh–Hadamard 矩阵。令

\[
\begin{aligned}
\mathbf v&=(\mathbf I_{D/L}\otimes\mathbf H_L)\mathbf P\mathbf u,\\
s_i&=v_{2i}+\mathrm jv_{2i+1},\qquad 0\le i<MN,\\
\mathbf H_L\mathbf H_L^{\mathrm T}&=\mathbf I_L,\qquad
 |H_{ij}|=L^{-1/2}.
\end{aligned}\tag{1.1}
\]

将 \(\mathbf s\) 经可选的固定子载波交织，排成 \(M\) 个频域向量 \(\mathbf X_m\in\mathbb C^N\)。正交变换和复配对保持总能量。接收端按相反次序解交织、拆分实虚部、乘 \(\mathbf H_L^{\mathrm T}\) 并执行 \(\mathbf P^{\mathrm T}\)。令 \(N=N_{\rm fft}=256,\ C=N_{\rm cp}=16\)，所有子载波均承载数据。以零为起点定义

\[
\begin{aligned}
F_{kt}&=N^{-1/2}\exp(-\mathrm j2\pi kt/N),\\
\mathbf x_m&=\mathbf F^{\mathrm H}\mathbf X_m,\\
x_{\rm cp}[m(N+C)+t+C]&=x_m[t\bmod N],\;-C\le t<N .
\end{aligned}\tag{1.2}
\]

因此在未另计导频、保护带和侧信息时，

\[
\begin{aligned}
{\rm CBR}_{\rm latent}&=\frac{MN}{D_{\rm src}},\\
{\rm CBR}_{\rm air}
 &=\frac{M(N+C)}{D_{\rm src}}
 =\frac{N_{\rm fft}+N_{\rm cp}}{N_{\rm fft}}
 {\rm CBR}_{\rm latent}.
\end{aligned}\tag{1.3}
\]

取 \(M=64,\ D_{\rm src}=512^2\cdot3\)，对应 \(16384\) 个潜复符号和 \(17408\) 个含前缀样本，两种 CBR 分别为 \(1/48\) 和 \(17/768\)。前缀复制末尾样本，逐帧能量应直接计入复制部分。时域各位置等平均功率时，期望能量开销为 \(17/16\)。

**信道与干扰。** 设一帧内抽头不变，收端已同步并知道期望信道，\(L_{\rm tap}-1\le C\)。单位平均能量瑞利模型取独立 \(h_\ell\sim\mathcal{CN}(0,p_\ell)\)，\(\sum_\ell p_\ell=1\)。可复现配置为 \(L_{\rm tap}=8,\ p_\ell\propto\exp(-\ell/2.5)\)。若要求逐实现单位能量，则将抽头向量除以其二范数，此时抽头不再独立。定义

\[
\begin{aligned}
y_{\rm raw}[n]&=\sum_{\ell=0}^{L_{\rm tap}-1}h_\ell x_{\rm cp}[n-\ell]
                 +n_0[n]+b[n]j[n],\\
n_0[n]&\sim\mathcal{CN}(0,N_0),\quad
j[n]\sim\mathcal{CN}(0,J),\\
H_k&=\sum_{\ell=0}^{L_{\rm tap}-1}h_\ell e^{-\mathrm j2\pi k\ell/N},\\
S_h&=\frac1N\sum_k|H_k|^2=\sum_\ell|h_\ell|^2 .
\end{aligned}\tag{1.4}
\]

背景噪声和干扰创新为独立白序列，独立于信号及二值掩码 \(b[n]\)。掩码由随机起点的连续区间取并集，可跨越前缀和符号边界，注入位置在去前缀及 FFT 之前。占空比 \(p_b=\sum_n b[n]/[M(N+C)]\) 按实际并集计算。以单位平均接收信号功率为参照，活动期和帧平均信干比分别为 \(1/J\) 和 \(1/(p_bJ)\)。逐帧以 \(S_h\) 为参照时两式分子换成 \(S_h\)。盲处理指未知掩码、起点和干扰功率。

去前缀后，线性卷积在有用区间等效为循环卷积。令 \(\mathbf D_H=\operatorname{diag}(H_0,\ldots,H_{N-1})\)，\(\boldsymbol\nu_m\) 为有用区间的噪声与突发之和，则

\[
\begin{aligned}
\mathbf y_m&=\mathbf F^{\mathrm H}\mathbf D_H\mathbf X_m+\boldsymbol\nu_m,\\
\mathbf Y_m&=\mathbf F\mathbf W_m\mathbf y_m,\qquad
\mathbf W_m=\operatorname{diag}(w_{m,t}).
\end{aligned}
\tag{1.5}
\]

## 1.2 命题 1.1　正交等模扩散的四阶累积量缩放律

**命题。** 设 \(u_i\) 实值、零均值、四阶矩有限。先固定置换和输出行，写 \(Z=\sum_{a=1}^L c_a u_{i_a}\)，其中 \(c_a=\pm L^{-1/2}\)。若输入独立同分布、方差 \(\sigma^2>0\)，定义 \(\kappa_1=\mathbb E u_i^4/\sigma^4\) 和 \(\kappa_L=\mathbb E Z^4/(\mathbb E Z^2)^2\)，则每一行均满足

\[
\boxed{\displaystyle \kappa_L-3=\frac{\kappa_1-3}{L}.}
\tag{1.6}
\]

对于一般相关输入，令 \(R_{ij}=\mathbb E[u_i u_j]\)，并定义联合四阶累积量

\[
\begin{aligned}
C_{ijkl}&=\mathbb E[u_i u_j u_k u_l]-R_{ij}R_{kl}\\
&\quad -R_{ik}R_{jl}-R_{il}R_{jk},\\
v_P&=\mathbb E[Z^2\mid P]=\sum_{a,b}c_ac_b R_{i_ai_b}>0 .
\end{aligned}\tag{1.7}
\]

记 \(\kappa_L(P)\) 为条件于置换的峰度，\(\sum'\) 只排除四个下标全同的项，保留 \(3+1,2+2,2+1+1\) 等重复模式。则

\[
\begin{aligned}
\kappa_L(P)-3
 &=\frac{\sum_a C_{i_ai_ai_ai_a}}{L^2 v_P^2}
     +\frac{\Delta_P}{v_P^2},\\
\Delta_P&=\sum_{a,b,c,d}'c_ac_bc_cc_d C_{i_ai_bi_ci_d},\\
|\Delta_P|&\le L^{-2}\sum_{a,b,c,d}'|C_{i_ai_bi_ci_d}|.
\end{aligned}\tag{1.8}
\]

在 \(D\) 维上均匀无放回置换。记 \((n)_r=n(n-1)\cdots(n-r+1)\)，\(T_r\) 为全帧中所有**有序**且恰含 \(r\) 个不同坐标的四元组的绝对累积量之和。若 \(v_P\ge v_{\min}>0\)，则

\[
\boxed{\displaystyle
\mathbb E_P\frac{|\Delta_P|}{v_P^2}
\le \frac{1}{L^2v_{\min}^2}
 \sum_{r=2}^{\min(4,L)}\frac{(L)_r}{(D)_r}T_r .}
\tag{1.9}
\]

**证明。** 展开 \(Z^4\)，再扣除三种二阶配对，每种配对收缩都等于 \(v_P^2\)，得到 \(\mathbb E[Z^4\mid P]-3v_P^2=\sum_{a,b,c,d}c_ac_bc_cc_d C_{i_ai_bi_ci_d}\)。全同项的权重恰为 \(L^{-2}\)，其余项取绝对值得式 (1.8)。独立时，凡可拆为两个独立非空组的联合累积量均为零，这也可直接由式 (1.7) 的配对相消得到。于是 \(v_P=\sigma^2\)，仅余 \(L\) 个值为 \((\kappa_1-3)\sigma^4\) 的全同项，证得式 (1.6)。

对式 (1.8) 的绝对值上界逐项取置换期望。一个给定四元组若涉及 \(r\) 个不同坐标，其全部落入指定块的概率为
\(\binom{D-r}{L-r}/\binom DL=(L)_r/(D)_r\)，当 \(r>L\) 时为零。再用 \(v_P^{-2}\le v_{\min}^{-2}\) 即得式 (1.9)。例如协方差矩阵的最小特征值为正时可取该值作 \(v_{\min}\)。证毕。

**跨图块置换何时有效。** 若每个图块含 \(b\) 个坐标，各图块独立，且 \(|C_{ijkl}|\le C_*\)，则混合累积量只能来自同一图块。令 \(S(4,r)\) 为将四个位置分成 \(r\) 个非空组的方法数，依次有 \(S(4,2)=7,S(4,3)=6,S(4,4)=1\)。数出同块四元组得 \(T_r\le C_* D S(4,r)(b-1)_{r-1}\)。于是

\[
\mathbb E_P|\Delta_P|
 \le \frac{C_*}{L^2}\sum_{r=2}^{\min(4,L,b)}
 S(4,r)(L)_r\frac{(b-1)_{r-1}}{(D-1)_{r-1}} .
\tag{1.10}
\]

与整块取自同一图块时的最坏绝对和界相比，每种模式多出一个同块碰撞概率。特别地，固定 \(L,b\) 时该界随 \(D\) 至少按 \(O(D^{-1})\) 衰减。弱跨块相关可将跨块的 \(T_r\) 余量另代回式 (1.9)。若所有边缘方差和峰度相同，则还须控制

\[
\begin{aligned}
\left|\kappa_L(P)-3-\frac{\kappa_1-3}{L}\right|
&\le \frac{|\Delta_P|}{v_P^2}\\
&\quad+\frac{|\kappa_1-3|}{L}
\left|\frac{\sigma^4}{v_P^2}-1\right|,\\
|v_P-\sigma^2|&\le L^{-1}\sum_{a\ne b}|R_{i_ai_b}|.
\end{aligned}\tag{1.11}
\]

全局共享随机尺度是一个反例。取 \(u_i=A g_i\)，其中 \(g_i\) 独立标准实高斯，正随机量 \(A\) 与之独立且 \(\operatorname{Var}(A^2)>0\)、四阶矩有限。任意行投影仍分布为 \(A g_1\)，其峰度不随 \(L\) 改变。因此置换的结论是局部依赖下的期望界。式 (1.6) 针对实坐标，圆对称复变量的归一化四阶矩高斯基准为 2。单一四阶矩接近高斯值也不足以保证时域独立或尾概率精确。

## 1.3 命题 1.2　复功率中位数、统一增益与精确 ICI 恒等式

**命题。** 若 \(y\sim\mathcal{CN}(0,V)\)，\(V>0\)，则

\[
\boxed{\displaystyle \frac{\operatorname{med}(|y|^2)}{\ln 2}=V.}
\tag{1.12}
\]

对任意一次实现的对角权重，令 \(\mathbf A_m=\mathbf F\mathbf W_m\mathbf F^{\mathrm H}\)，\(\bar w_m=N^{-1}\operatorname{tr}(\mathbf W_m)\)。每个子载波 \(k\) 都有

\[
\begin{aligned}
[A_m]_{kk}&=\bar w_m,\\
\sum_{q\ne k}|[A_m]_{kq}|^2
&=\frac1N\sum_t |w_{m,t}|^2-|\bar w_m|^2\\
&=\frac1N\sum_t|w_{m,t}-\bar w_m|^2\\
&\equiv\operatorname{Var}_t(w_{m,t}).
\end{aligned}\tag{1.13}
\]

右端为总体时间方差，分母为 \(N\)。它为零当且仅当该符号内权重恒定，符号之间可不同。

**证明。** 写 \(y=\sqrt{V/2}(g_1+\mathrm jg_2)\)，其中 \(g_1,g_2\) 为独立标准实高斯。由二维高斯密度的极坐标积分，\(\Pr\{|y|^2>z\}=\exp(-z/V)\) 对 \(z\ge0\) 成立。令右端为 \(1/2\) 得式 (1.12)。又有

\[
[A_m]_{kq}=\frac1N\sum_{t=0}^{N-1}w_{m,t}
 e^{-\mathrm j2\pi(k-q)t/N}.
\tag{1.14}
\]

取 \(q=k\) 得统一对角元。固定 \(k\)，频差遍历全部频点，由 Parseval 等式，整行模平方和为 \(N^{-1}\sum_t|w_{m,t}|^2\)。扣除对角元模平方并展开中心化平方即得式 (1.13)。证毕。

**有限窗校准与收缩。** 这里的复 MAD 以已知零中心的径向偏差为基础。窗口 \(\mathcal W\) 内令
\(\widehat V_{\mathcal W}=\operatorname{med}_{t\in\mathcal W}|y_t|^2/\ln2\)。总体中位数恒等式不蕴含有限样本无偏性。若 \(n\) 个功率样本独立同分布且取第 \(k\) 小值 \(U_{(k)}\)，指数分布的无记忆性使第 \(i\) 个次序间隔的均值为 \(V/(n-i+1)\)。故

\[
\mathbb E U_{(k)}=V\sum_{j=n-k+1}^n j^{-1},
\qquad
\widehat V_{\rm unb}=\frac{U_{(k)}}{\sum_{j=n-k+1}^n j^{-1}} .
\tag{1.15}
\]

例如长度 32 的下中位数取 \(k=16\)。若取两个中央次序统计量的均值，分母同样取两个校准因子的均值。跨状态窗口、相关样本及后续分位数筛选不享有该无偏保证。

可按 32 点窗口求 \(\widehat V_{\mathcal W}\)，以全帧窗口估计的下四分位数和 \(S_h+N_0/2\) 的较大者作背景参考 \(V_b\)。一个具体规则为

\[
\begin{aligned}
\widehat v_t&=
\begin{cases}
\max\{|y_t|^2,2\},& |y_t|^2>6.5V_b,\\
\max\{\widehat V_{\mathcal W}-S_h,0.5\},&
 \widehat V_{\mathcal W}>2.4V_b,\\
\max\{V_b-S_h,10^{-4}\},&\text{otherwise},
\end{cases}\\
w_t&=\frac{S_h}{S_h+\widehat v_t}.
\end{aligned}\tag{1.16}
\]

规则按从上到下的优先级执行，功率以单位发射功率标定。若期望时样本与扰动分别为独立复高斯且方差为 \(S_h,v_t\)，由条件高斯均值或配方得到 \(\mathbb E[x_{\rm rx,t}\mid y_t]=S_h y_t/(S_h+v_t)\)。式 (1.16) 用估计量代入。已知真实背景方差时单点越阈概率为 \(e^{-6.5}\)，实际自估计阈值的误警率应另测。

**ICI 方差与无偏性的适用范围。** 省略 \(m\)。固定信道和权重，若条件下各 \(X_q\) 零均值、互不相关、单位方差，且噪声与信号不相关、时域噪声协方差为 \(\operatorname{diag}(v_t)\)，则

\[
\begin{aligned}
Y_k&=g_kX_k+I_k+[\mathbf F\mathbf W\boldsymbol\nu]_k,\\
g_k&=\bar w H_k,\quad I_k=\sum_{q\ne k} A_{kq}H_qX_q,\\
V_{I,k}&=\mathbb E|I_k|^2=\sum_{q\ne k}|A_{kq}|^2|H_q|^2,\\
\frac1N\sum_k V_{I,k}&=S_h\operatorname{Var}_t(w_t),\\
V_\nu&=\frac1N\sum_t|w_t|^2v_t .
\end{aligned}\tag{1.17}
\]

第三行来自交叉项为零，第四行由列方向同一 Parseval 等式得到。单位平坦信道下每一行的 ICI 方差恰为式 (1.13)，频率选择性信道下应区分逐载波加权方差与全带平均值。已知方差的实 Wiener 权重满足 \(w_t^2v_t=S_hw_t(1-w_t)\)。若对每一载波都需要精确加权和，可将式 (1.14) 的频差模平方核在零频差置零，与 \(|H_q|^2\) 做循环卷积。

若进一步有 \(\mathbb E[I_k+[\mathbf F\mathbf W\boldsymbol\nu]_k\mid X_k,H,W]=0\)，则 \(g_k\ne0\) 时 \(Y_k/g_k\) 条件无偏。单位先验功率的单抽头线性最小均方误差估计为

\[
\widehat X_k=\frac{g_k^*Y_k}{|g_k|^2+V_{I,k}+V_\nu},
\qquad
a_k=\frac{|g_k|^2}{|g_k|^2+V_{I,k}+V_\nu}.
\tag{1.18}
\]

条件均值增益为 \(a_k\)。除以全帧平均增益仅恢复平均幅度，增益裁剪还会改变该校准。当 \(\mathbf W\) 由同一接收向量生成时，式 (1.13) 逐实现精确，式 (1.17) 的统计假设则需要另证。实际接收机可将全带平均 ICI 和代入噪声方差用于式 (1.18)，并以独立测试帧检验偏差。

## 1.4 六节成稿结构与复杂度

| IEEEtran 节 | 主要内容 |
|---|---|
| I. Introduction | 说明潜表示重尾与异步突发的可辨识性问题，界定盲处理信息集。 |
| II. System Model | 给出式 (1.1)–(1.5)、信道能量、前缀和占空比口径。 |
| III. Latent Dispersion | 证明命题 1.1，比较局部依赖和共享尺度两种情况。 |
| IV. Blind Receiver | 证明命题 1.2，说明中位数校准、ICI 修正与逆扩散。 |
| V. Evaluation | 扫描 \(L\)、占空比和活动期信干比，比较无置换、仅扩散、仅收缩及完整链路，补充零干扰误警、过采样峰均比和功放测试。 |
| VI. Conclusion | 汇总相关性、信道选择性和自适应权重对理论适用范围的影响。 |

| 每帧模块 | 时间 | 额外存储 | 对照意义 |
|---|---:|---:|---|
| 常规 OFDM 与单抽头均衡 | \(O(MN\log N)\) | \(O(N)\) | 按符号流式计算 |
| 置换与快速 Hadamard 正逆变换 | \(O(D\log(2L))\) | \(O(D)\) | 预存置换，\(L=1\) 时仅搬移 |
| 窗口中位数、分位数与收缩 | \(O(MN)\) | \(O(MN)\) | 固定窗及线性时间次序选择 |
| 平均 ICI 修正 / 逐载波卷积 | \(O(MN)\) / \(O(MN\log N)\) | \(O(N)\) | 均无需显式构造稠密 \(\mathbf A_m\) |
| 完整通信链 | \(O(D\log D)\) | \(O(D)\) | 另计一次冻结编解码 |

---
