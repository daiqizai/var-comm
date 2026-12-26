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

---

# 论文 2 · IEEE JSAC / TWC

**3GPP 5G NR Superposition Hybrid Digital-Analog Generative Broadcasting (HDA-GenBC) with CRC-Gated Safe SIC**

## 2.1 一发多收模型、数字前缀与模拟残差

发送端没有瞬时信道状态信息（Zero-CSIT），每幅图像只发一条长 \(B=2048\) 的复波形。\(K\) 个接收机各自知道其信道与噪声水平。对 \(u=1,\ldots,K\)，

\[
\begin{aligned}
y_{u,i}&=h_{u,i}x_i+n_{u,i},\quad n_{u,i}\sim\mathcal{CN}(0,N_{0,u}),\\
\gamma_{u,i}&=|h_{u,i}|^2/N_{0,u},\qquad
 B^{-1}\mathbb E\|\mathbf x\|^2=1 .
\end{aligned}\tag{2.1}
\]

平坦信道记 \(\gamma_{u,i}=\gamma_u\)。四子带实例可令 \(h_{u,i}=g_{u,i\bmod4}\)，各 \(g_{u,j}\sim\mathcal{CN}(0,1)\) 独立，一帧内不变。子带内共享衰落，每个复符号的两实维共享同一增益。\(K=8\) 时可取平均信噪比 \((-1,0.5,2,4,8,12,16,20)\) dB。对 \(256^2\cdot3\) 个源标量，\({\rm CBR}=1/96\)。

**数字层。** 令 \(z_{0:4}\) 表示含首尾的五尺度离散前缀，\(\sum_{j=1}^5j^2=55\) 个令牌，每个 12 bit。将 \(660\) 个有效源比特补 12 个已知零至 \(A=672\) bit，再附 \(L_{\rm crc}=16\) bit，得到 \(A'=688\) bit。按 [3GPP TS 38.212，第 5.1、5.2.2、5.3.2、5.4.2、7.2 节](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/18.04.00_60/ts_138212v180400p.pdf) 的单码块处理，低目标码率使用 BG2，速率匹配到 \(E_d=2B_d\) 个编码比特。按 [TS 38.211，第 5.1.3 节](https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/18.04.00_60/ts_138211v180400p.pdf#page=19) 将两比特映射为

\[
d(b_I,b_Q)=\frac{(1-2b_I)+\mathrm j(1-2b_Q)}{\sqrt2}.
\tag{2.2}
\]

这里使用 NR 的编码与调制部件，附加模拟层、生成补全和分带策略均为研究设计。以目标码率选择基图，\(A/E_d\) 为实验有效载荷码率。实际调度还须另核对 MCS 和传输块大小。

**模拟层。** 令连续潜变量为 \(\mathbf f\)，前缀确定的粗重建为 \(\mathbf f_c(z_{0:4})\)，残差为 \(\mathbf r=\mathbf f-\mathbf f_c\)。将各通道正交二维 DCT 系数按频率半径由低到高、同频跨通道排列为 \(\mathbf c=\mathbf T\mathbf r\in\mathbb R^{D_r}\)。取 \(D_r=32\cdot16^2=8192\)，\(d=2B=4096\)。保留前 \(m\) 个实系数，按固定标定功率 \(s_m^2=m^{-1}\sum_{i=1}^m\mathbb E c_i^2>0\) 配对为

\[
a_j^{(m)}=(c_{2j-1}+\mathrm j c_{2j})/(\sqrt2 s_m),
\qquad 1\le j\le m/2.
\tag{2.3}
\]

这使保留部分的复符号平均功率为 1。逐图 RMS 归一化时，解码所需尺度必须由共享规则获得、显式传送并计费，或声明为理想接收端侧信息。随机尺度会改变后面的固定尺度统计模型。

**叠加与正交基线。** 对 \(0<\alpha<1\)，令 \(\mathbf d^{(n)}\) 为速率匹配至 \(n\) 个 QPSK 符号的数字波形。叠加发送

\[
\begin{aligned}
\mathbf x_{\rm sup}
&=\sqrt\alpha\,\mathbf x_{\rm NR\text{-}LDPC\text{-}QPSK}(z_{0:4})
 +\sqrt{1-\alpha}\,\mathbf x_{\rm DCT}(\mathbf r)\\
&=\sqrt\alpha\,\mathbf d^{(B)}+\sqrt{1-\alpha}\,\mathbf a^{(d)}.
\end{aligned}\tag{2.4}
\]

要求 \(\operatorname{Re}\mathbb E[(\mathbf d^{(B)})^{\mathrm H}\mathbf a^{(d)}]=0\)，可用双方共享的独立等概率随机符号翻转模拟层来保证集合平均交叉项为零。只分别标定两层功率时仍须测交叉项。正交方案选数字带宽份额 \(\tau\) 与数字总能量份额 \(\rho\)，其中 \(0<\tau,\rho<1\)，\(B_d=\tau B\) 为整数，\(m_o=2(B-B_d)\)。发送

\[
\mathbf x_{\rm orth}=
\begin{bmatrix}
 \sqrt{\rho/\tau}\,\mathbf d^{(B_d)}\\
 \sqrt{(1-\rho)/(1-\tau)}\,\mathbf a^{(m_o)}
\end{bmatrix}.
\tag{2.5}
\]

两段的平均能量为 \(\rho B\) 与 \((1-\rho)B\)。式 (2.1) 的单位功率等价于在均匀抽取的时隙上 \(\mathbb E|x|^2=1\)，正交两段允许不同瞬时平均功率。

## 2.2 命题 2.1　弱端数字门限与强端模拟自由度

**命题的数字部分。** 假设每次使用的模拟符号与数字符号零均值、不相关、单位功率，且噪声独立。平坦弱用户 \(w\) 把模拟层视为干扰时，精确二阶功率比和速率账本为

\[
\begin{array}{c|cc}
 &{\rm sup}&{\rm orth}\\ \hline
 B_d&B&\tau B\\
 R_{\rm pay}=A/(2B_d)&672/4096&672/(4096\tau)\\
 R_{\rm in}=A'/(2B_d)&688/4096&688/(4096\tau)\\
 \Gamma_{d,w}&
 \dfrac{\alpha\gamma_w}{1+(1-\alpha)\gamma_w}
 &\dfrac{\rho\gamma_w}{\tau}
\end{array}
\tag{2.6}
\]

\(R_{\rm pay}=0.1640625\) 为叠加有效载荷码率。每数字复符号的名义有效载荷谱效率为 \(2R_{\rm pay}\)。CRC 和固定补零没有新增独立消息熵。以 \(A_{\rm msg}\) 表示所比较的消息比特数，按名义载荷取 \(A_{\rm msg}=672\)，若利用已知补零并按全部可能前缀等概率计数则取 \(660\)。令 \(r_0=A_{\rm msg}/B\)。

再假设模拟干扰独立同分布且为圆复高斯，数字输入均匀，按匹配度量译码。定义 \(Z\sim\mathcal{CN}(0,1)\)，\(\mathcal Q\) 为式 (2.2) 的四点集，\(D_q\) 为独立均匀 QPSK 输入。每数字复符号的互信息为

\[
\begin{aligned}
C_Q(g)&=I(D_q;\sqrt g D_q+Z)\\
&=2-\mathbb E_{D_q,Z}\log_2
 \sum_{d'\in\mathcal Q}\exp\big(\Delta(d')\big),\\
\Delta(d')&=|Z|^2-|Z+\sqrt g(D_q-d')|^2.
\end{aligned}\tag{2.7}
\]

在理想长码极限，严格可达区内部的判据为

\[
r_0<C_Q(\Gamma_{d,w}^{\rm sup}),\qquad
r_0<\tau C_Q(\Gamma_{d,w}^{\rm orth}).
\tag{2.8}
\]

定义 \(\theta(t)=C_Q^{-1}(r_0/t)\)，需 \(r_0/t<2\)。则等价门限为

\[
\begin{aligned}
\alpha&>\frac{\theta(1)(1+\gamma_w)}
                   {\gamma_w[1+\theta(1)]},\\
\rho&>\frac{\tau\theta(\tau)}{\gamma_w}.
\end{aligned}\tag{2.9}
\]

门限右端达到 1 时相应内点不可行。对给定 \(\alpha\)，还可写成 \(\alpha>(1-\alpha)\theta(1)\) 且
\(\gamma_w>\theta(1)/[\alpha-(1-\alpha)\theta(1)]\)。强端也必须成功恢复同一数字层才能正确抵消。

**证明。** 叠加接收的数字功率为 \(\alpha|h_w|^2\)，扰动功率为 \(N_{0,w}+(1-\alpha)|h_w|^2\)。正交数字段使用 \(\rho/\tau\) 的功率且无模拟干扰。分别相除得式 (2.6)。高斯假设下白化后数字信道为 \(\sqrt g D_q+Z\)，将四个条件高斯密度代入互信息定义即得式 (2.7)。均匀输入由星座对称性达到该输入字母表的容量。按数字使用次数乘互信息，要求总量大于消息比特数，得式 (2.8)。利用 \(C_Q\) 的单调性并移项即得式 (2.9)。证毕。

若用高斯码本作参照，将 \(C_Q(g)\) 换成 \(\log_2(1+g)\)，有 \(\theta_{\rm G}(t)=2^{r_0/t}-1\)。这是高斯输入基准。四子带时用 \(B^{-1}\sum_{i\in\mathcal I_d} C_Q(\Gamma_{d,w,i})\) 与 \(r_0\) 比较，\(\mathcal I_d\) 为数字资源集合。若模拟系数功率不均，应将叠加分母中的 \(1-\alpha\) 乘以对应模拟符号功率。非高斯、相关干扰或失配译码时，单个 SINR 不能确定信息率。对给定有限长度 NR 码，可靠性条件直接定义为
\(\Pr\{\widehat{\mathbf b}_w\ne\mathbf b\}\le\epsilon_w\)，按真实载荷误块事件测量，不能从式 (2.8) 推出零误码。

**命题的模拟部分。** 先考察数字层由理想旁信息正确恢复的基准，或在正确恢复事件下仍满足以下矩条件的模型。设 \(c_i\) 零均值、互不相关，方差 \(v_i\)，已知前缀能预测的均值已扣除。各实噪声独立于残差。平坦强端相位校正、除以信道并将实部和虚部乘 \(\sqrt2\) 后，每个传输维度服从

\[
t_i=\sqrt p\,c_i/s_m+\xi_i,\qquad
 \xi_i\sim\mathcal N(0,\gamma_s^{-1}).
\tag{2.10}
\]

叠加正确抵消后 \((m,p)=(d,1-\alpha)\)，正交模拟段 \((m,p)=(m_o,(1-\rho)/(1-\tau))\)。定义每原始实维的均方失真，未传维度用零补齐。则逐维线性最小均方误差失真为

\[
\begin{aligned}
D_{\rm sup}(\alpha,\gamma_s)
&=\mathcal D(d,1-\alpha),\\
D_{\rm orth}(\tau,\rho,\gamma_s)
&=\mathcal D(m_o,p_o),\quad p_o=\frac{1-\rho}{1-\tau},\\
\mathcal D(m,p)&=\frac1{D_r}\left[
 \sum_{i=1}^{m}\frac{v_i}{1+p\gamma_s v_i/s_m^2}
 +\sum_{i=m+1}^{D_r}v_i\right].
\end{aligned}\tag{2.11}
\]

**证明。** 记 \(a=\sqrt p/s_m\)。逐维估计 \(\widehat c_i=\beta_i t_i\) 的风险为 \((1-a\beta_i)^2v_i+\beta_i^2/\gamma_s\)。配方得到

\[
\beta_i=\frac{a v_i}{a^2v_i+\gamma_s^{-1}},\qquad
\mathbb E(c_i-\widehat c_i)^2=\frac{v_i}{1+a^2\gamma_s v_i}.
\tag{2.12}
\]

每个丢弃维度贡献 \(v_i\)。由 DCT 正交性，潜域平方误差等于所有系数误差之和。代入两种功率和维数即得式 (2.11)。若系数独立高斯，则线性估计也是条件均值。对一般源，式 (2.11) 表示该线性接收机的风险。证毕。

**可比较的结论。** 只评价前 \(d\) 个目标实维，取 \(D_r=d,\ v_i=v\) 时，

\[
\begin{aligned}
D_{\rm sup}&=\frac{v}{1+(1-\alpha)\gamma_s},\\
D_{\rm orth}&=v\left[\tau+
 \frac{1-\tau}{1+\gamma_s(1-\rho)/(1-\tau)}\right].
\end{aligned}\tag{2.13}
\]

强端同一帧可观测的模拟实维数分别为 \(2B\) 和 \(2(1-\tau)B\)。在完整 \(D_r\) 维模型中，固定内点配置满足

\[
\lim_{\gamma_s\to\infty}(D_{\rm orth}-D_{\rm sup})
=\frac1{D_r}\sum_{i=m_o+1}^{d}v_i .
\tag{2.14}
\]

叠加的“全维”仅指 \(d\) 维模拟载荷。两者都保留 \(D_r^{-1}\sum_{i>d}v_i\) 的共同截断底限。若生成器能从已知信息预测丢弃维度，应改用相应条件残差风险。若只保留低频并使用一个统一的标量增益，式 (2.12) 中以 \(s_m^2\) 代替各 \(v_i\) 得到共享系数，此时平坦信道下保留部分总风险为 \(m s_m^2/(1+p\gamma_s)\)。

为公平比较，先在相同弱端可靠性目标下选定可行集合 \(\mathcal F_o\)，再报告

\[
D_{\rm orth}^{\star}(\gamma_s)=
 \min_{(\tau,\rho)\in\mathcal F_o}
 D_{\rm orth}(\tau,\rho,\gamma_s).
\tag{2.15}
\]

例如对 \(\tau\in\{0.25,0.375,0.5,0.625,0.75\}\) 与 \(\rho\in\{0.5,0.7,0.85\}\) 的全部 15 个组合做离线枚举，叠加取 \(\alpha\in\{0.50,0.62,0.72,0.82,0.90\}\)。用验证分布选定参数并固定广播，若按强端 SNR 各自作图，包络仅作参照。空集标为不可行。有限非空集合可将极限与最小值交换，若每个可行正交点都额外丢失正能量，则任一固定可行叠加内点在足够高的强端 SNR 下严格优于该正交包络。在有限 SNR 下正交能集中模拟功率，优劣由式 (2.11) 和实际误块率共同决定。

## 2.3 命题 2.2　CRC 拒绝帧的零硬抵消误差传播与连续融合

**命题。** 用 \(C=1\) 表示译出的载荷及 CRC 联合校验通过，\(\mathcal E\) 表示含 CRC 的译码块出错。定义硬抵消引入的错误分量为

\[
\delta_i=C\sqrt\alpha\,h_{u,i}(d_i-\widehat d_i).
\tag{2.16}
\]

其中 \(\widehat d_i\) 由接收端对译出载荷重新附 CRC、编码、速率匹配和调制得到。若 \(C=0\)，则 \(\delta_i=0\) 恒成立。若 \(C=1,\mathcal E^c\) 且收端精确复现发送链，也有 \(\delta_i=0\)。仅错误通过的帧可能发生错误硬抵消。

设错误向量在 \(\mathcal E\) 下的 CRC 伴随式在 \(2^{L_{\rm crc}}\) 个值上均匀，或其零值概率至多为 \(2^{-L_{\rm crc}}\)。则

\[
\begin{aligned}
\Pr(C=1\mid\mathcal E)&\le 2^{-16},\\
P_{\rm fp}=\Pr(C=1,\mathcal E)
 &\le 2^{-16}\Pr(\mathcal E)\le 2^{-16},\\
2^{-16}&=1/65536 .
\end{aligned}\tag{2.17}
\]

**证明。** 按 TS 38.212 第 5.1 节，CRC16 生成多项式为 \(g(D)=D^{16}+D^{12}+D^5+1\)。合法块多项式除以 \(g\) 余数为零。由模二线性，错误块通过当且仅当错误多项式的余数为零。在给定的伴随式假设下直接得到式 (2.17)，再由门控因子得到式 (2.16) 的逐事件性质。若所有非零 \(A'\) 位错误等概率，伴随式映射满秩，每个余数有 \(2^{A'-16}\) 个原像，排除全零错误后零余数概率为 \((2^{A'-16}-1)/(2^{A'}-1)<2^{-16}\)。若译码错误集中于非零的 \(g(D)\) 倍数，条件漏检率可达 1。故固定 CRC 的长度本身不能保证式 (2.17)。证毕。

通过后仍出错的后验概率为 \(P_{\rm fp}/\Pr(C=1)\)，应与式 (2.17) 的条件方向区分。实际测试须逐块比对真值与译出载荷，分别记录检出错误和漏检。通过帧的粗重建与生成结果均从译出前缀计算，真值只用于评分。

**错误幅度与功率。** 无门控硬抵消后的数字残留为 \(\sqrt\alpha\,h(d-\widehat d)\)。设重新编码后的 QPSK 两个符号位翻转指示为 \(F_I,F_Q\in\{0,1\}\)。由式 (2.2) 的两正交分量得到

\[
\begin{aligned}
\alpha |d-\widehat d|^2&=2\alpha(F_I+F_Q)\\
&=\begin{cases}
0,&F_I+F_Q=0,\\
2\alpha,&F_I+F_Q=1,\\
4\alpha,&F_I+F_Q=2.
\end{cases}
\end{aligned}\tag{2.18}
\]

式中已除信道功率。单位能量 BPSK 的单比特反号，或 QPSK 整符号反相 \(\widehat d=-d\)，使幅度变成未抵消时的两倍，功率达到 \(4\alpha\)。单位复能量 QPSK 单比特翻转的残留功率为 \(2\alpha\)，恰为未抵消整符号功率的两倍。载荷的一比特错误可经重编码改变多个调制位。对平坦已均衡信道，门控错误项满足 \(\mathbb E|\delta_i/h|^2\le4\alpha P_{\rm fp}\)（\(h\ne0\)）。

**拒绝回退。** 在 \(C=0\) 时直接处理原始 \(\mathbf y\)，保留数字层作为背景。单位功率且两层不相关时，按未筛选二阶矩设计的线性回退和通过分支分别为

\[
\begin{aligned}
\widehat a_{\rm safe}
 &=\frac{\sqrt{1-\alpha}\,h^*}{|h|^2+N_0}\,y,\\
\widehat a_{\rm sic}
 &=\frac{\sqrt{1-\alpha}\,h^*}{(1-\alpha)|h|^2+N_0}
 (y-\sqrt\alpha\,h\widehat d).
\end{aligned}\tag{2.19}
\]

第一行的未消数字分量在滤波前功率为 \(\alpha|h|^2\)。它不含错误重编码差分。CRC 选择会改变条件统计，式 (2.19) 并未声称拒绝帧的条件最优性。失败时可按译码置信度衰减粗前缀，或采用固定先验均值。此处的零传播保证只涉及拒绝帧的硬抵消项，语义误差和背景干扰仍可存在。

**连续生成与模拟融合。** 在通过分支，从译出前缀构造 \(\mathbf f_c,\mathbf f_g\)，令 \(\mathbf r_g=\mathbf f_g-\mathbf f_c\)，\(\mathbf r_a\) 为逆变换后的模拟残差。写

\[
\begin{aligned}
\widehat{\mathbf f}_u&=\mathbf f_c+
 (1-\lambda_u)\mathbf r_g+\lambda_u\mathbf r_a,\\
\lambda_u=\lambda(\gamma_u)&=
 \frac{\gamma_{a,u}}{\gamma_{a,u}+\beta},\qquad
\gamma_{a,u}=(1-\alpha)\gamma_u,\quad \beta>0 .
\end{aligned}\tag{2.20}
\]

对单维残差，若给定前缀的先验为 \(\mathcal N(r_g,\sigma_g^2)\)，未经先验收缩的模拟观测为 \(r_a=r+\varepsilon\)，独立噪声方差为 \(c_0/\gamma_{a,u}\)，相乘两个高斯密度并配方即得式 (2.20)，其中 \(\beta=c_0/\sigma_g^2\)。该权重连续，从零趋向 1。四子带可逐维使用瞬时 SNR，或以 \((1-\alpha)B^{-1}\sum_i\gamma_{u,i}\) 作帧级近似。正交保留维取 \(p_o\gamma_{u,i}\)，未传维取零。

若模拟输入已按式 (2.19) 收缩，令 \(\mathbf e_j=\mathbf r_j-\mathbf r\)，\(V_j=\mathbb E\|\mathbf e_j\|^2\)，\(C_{ga}=\mathbb E\langle\mathbf e_g,\mathbf e_a\rangle\)，期望条件为同一信噪比及门控状态。展开融合风险得到最优标量凸权重

\[
\lambda^*=\left[\frac{V_g-C_{ga}}{V_g+V_a-2C_{ga}}\right]_{[0,1]},
\tag{2.21}
\]

其中方括号表示裁剪，分母为零时两估计几乎处处相同。此时用 \(\beta=2.2\) 的式 (2.20) 是可复现实验插值规则，须独立验证。整体均方风险按正确通过、错误通过、拒绝三个互斥事件的概率加权，连续权重本身不能保证跨越译码门限的图像指标单调。

## 2.4 六节成稿结构与复杂度

| IEEEtran 节 | 主要内容 |
|---|---|
| I. Introduction | 一条广播波形同时服务弱端语义恢复与强端细节恢复。 |
| II. Broadcast Model | 统一信道、功率、前缀开销和两种模拟维数。 |
| III. Superposition and Orthogonal HDA | 命题 2.1、弱端门限、二维正交可行集合与截断风险。 |
| IV. Safe SIC and Fusion | 命题 2.2、漏检假设、拒绝回退及连续权重。 |
| V. Evaluation | 同一波形多用户曲线、二维正交包络、真值 BLER 与漏检、无门控和无生成消融、分事件风险。 |
| VI. Conclusion | 给出高信噪比优势的条件，讨论有限码长和尺度侧信息。 |

| 每帧模块 | 时间 | 额外存储 | 比较口径 |
|---|---:|---:|---|
| 纯数字与两种 HDA 的 NR 编码、速率匹配及 QPSK | \(O(B)\) | \(O(B)\) | 固定基图族和码率范围 |
| 正交或叠加的快速二维 DCT 与逆变换 | \(O(D_r\log D_r)\) | \(O(D_r)\) | 固定频率顺序，按 \(m\) 截取 |
| 分带拼接 / 叠加、解调、检错和有界轮数译码 | \(O(B)\) | \(O(B)\) | 单接收机，稀疏译码轮数上限可取 25 |
| 重编码与一次抵消 / 拒绝回退、潜域融合 | \(O(B+D_r)\) | \(O(B+D_r)\) | 无反复层间信息交换 |
| 固定 15 点正交对照与 5 点叠加对照 | \(O(N\log N)\) | \(O(N)\) | \(N=B+D_r\)，离线逐点比较，在线只发一个工作点 |

各终端独立计算。逐个仿真 \(K\) 个终端时总接收成本为单端的 \(K\) 倍，广播空口仍为 \(B\) 次使用。冻结前缀补全和图像解码成本按各分支的实际调用次数另报。

---
