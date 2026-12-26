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

# 论文 3 · IEEE TWC

**Geometry-Aware 64-QAM Index Modulation and Dual-Path Discrete-Context / Soft-Reconstruction Demodulation with 3GPP BG1 LDPC**

## 3.1 乘积星座、两种传输模式与后验

**几何映射。** 设冻结 VQ 码本 \(\mathcal E=\{\mathbf e_k\in\mathbb R^p:0\le k<K\}\)，\(K=4096=2^{12}\)，实例取 \(p=32\)。以下先假设码向量互异。令 \(\mathcal I=\{0,\ldots,63\}\)，\(q:\mathcal I\to\mathcal Q_{64}\) 为公开的星座标号，满足

\[
\begin{aligned}
\mathcal A&=\{-7,-5,-3,-1,1,3,5,7\},\\
\mathcal Q_{64}&=\{(a+\mathrm jb)/\sqrt{42}:a,b\in\mathcal A\},\\
\pi &: \{0,\ldots,K-1\}\longleftrightarrow\mathcal I^2,\\
\pi(k)&=(a_k,b_k),\qquad
\mathbf e_{ab}=\mathbf e_{\pi^{-1}(a,b)} .
\end{aligned}\tag{3.1}
\]

每个因子为二维 \(8\times8\) 方形 64-QAM。\(64\times64\) 表示两个星座的有序索引表，物理信号属于 \(\mathbb C^2\)，有四个实维。每轴均匀平均平方为 21，故复星座均匀平均能量为 1。若令牌显著非均匀，应按实际分布核算两次使用的平均能量，或使用双方已知的固定标定增益并在似然中计入。

几何设计先将 4096 个向量均衡分为 64 簇，每簇 64 个。可用六次按主方向投影的等数二分得到初始簇。以第一星座标号安排簇质心，再以第二星座标号安排各簇内减去质心的向量。离线固定正反查找表，验证 \(\pi^{-1}(\pi(k))=k\)。令 \(U=64a+b\)，高低各六位分别标记两个因子。任一星座的水平或垂直一步距离平方为 \(4/42\)。

**模式 U，直接索引调制。** 在尺度 \(s\) 的一个位置，令 \(\mathcal H=z_{<s}\) 表示可用的前尺度历史，\(p_k(\mathcal H)\) 为其条件先验。两次使用满足 \(y_j=h_jq(i_j)+n_j\)，其中 \((i_1,i_2)=(a_k,b_k)\)，给定信道时 \(n_j\sim\mathcal{CN}(0,N_j)\) 相互独立。将信道状态并入观测 \(\mathbf y\)。由 Bayes 公式，

\[
\begin{aligned}
\ell_j(i)&=-|y_j-h_jq(i)|^2/N_j,\\
l_k&=\log p_k(\mathcal H)+\ell_1(a_k)+\ell_2(b_k),\\
l_{\max}&=\max_v l_v,\qquad P_k=\Pr(Z=k\mid\mathbf y,\mathcal H),\\
P_k&=\frac{\exp(l_k-l_{\max})}{\sum_v\exp(l_v-l_{\max})}.
\end{aligned}\tag{3.2}
\]

采用零先验时设对应对数为 \(-\infty\)。均匀先验下两星座的后验可分离。非乘积语义先验通常使二者耦合。六尺度共 \(1^2+\cdots+6^2=91\) 个令牌，载荷为 1092 bit，直接发送 182 个复符号，\(256\times256\) RGB 图像的 CBR 为 \(1/1080\)。

**模式 C，BG1 级联传输。** 按 \(U\) 的 12 位从高到低串行化。采用 [3GPP TS 38.212，第 5.2.2、5.3.2、5.4.2 和 7.2 节](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/18.04.00_60/ts_138212v180400p.pdf) 的单码块部件，标称目标码率 \(3/4\) 对该载荷选择 BG1。实验账本为

\[
\begin{aligned}
A&=1092,\quad A'=A+16=1108,\quad Z_c=52,\\
K_{\rm LDPC}&=22Z_c=1144,\quad F_{\rm fill}=36,\\
N_{\rm LDPC}&=66Z_c=3432,\quad E=1464,\quad Q_m=6,\\
N_{\rm air}&=E/Q_m=244,\\
R_{\rm pay}&=A/E=91/122\simeq0.74590 .
\end{aligned}\tag{3.3}
\]

\(Z_c\) 是允许集合中满足 \(22Z_c\ge1108\) 的最小提升因子。BG1 的 68 列中最前 \(2Z_c\) 位穿孔后余 \(66Z_c\) 位。取冗余版本 0，按循环缓冲区顺序选择比特，跳过填充位置，速率匹配至 \(E\)。含 CRC 的输入比率为 \(1108/1464\)。若要求有效载荷码率恰为 \(3/4\)，所需 \(1456\) bit 无法装满整数个六比特符号，故应同时列出标称值与实际值。该实验以固定载荷检验编码部件，未声称 1092 bit 是调度表中的标准传输块大小。

令 \(e_j^{\rm rm}\) 为选位后的比特。按 TS 38.212 第 5.4.2.2 节的调制阶数交织，

\[
f_{6j+i}=e^{\rm rm}_{i(E/6)+j},\qquad
0\le i<6,\quad 0\le j<E/6 .
\tag{3.4}
\]

每一组 \(b_i=f_{6j+i}\) 按 [TS 38.211，第 5.1.5 节](https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/18.04.00_60/ts_138211v180400p.pdf#page=19) 映射。记 \(s_i=1-2b_i\)，则

\[
\begin{aligned}
q_{\rm NR}(\mathbf b)&=(u_0+\mathrm j u_1)/\sqrt{42},\\
u_j&=s_j[4-s_{j+2}(2-s_{j+4})],\quad j=0,1 .
\end{aligned}
\tag{3.5}
\]

前两位控制 I/Q 符号，随后两对控制不同幅度层级。交织将六段编码位放到不同可靠性的标签位置。实际可靠性随信道与解调器变化。普通 Gray 表可能相差位取反或轴重排，验证标准一致性应逐项核对式 (3.5) 的 64 个标签。经过信道编码和交织后，一个源令牌的两个索引一般不再直接对应相邻两个空口符号。

**软信息接口。** 以正值支持 0 的对数似然比（LLR）为约定。对一个接收符号，定义 \(L(\mathbf b)=-|y-hq_{\rm NR}(\mathbf b)|^2/N_0\)。均匀标签先验下

\[
L_i^{\rm ch}=\log
\frac{\sum_{\mathbf b:b_i=0}\exp L(\mathbf b)}
     {\sum_{\mathbf b:b_i=1}\exp L(\mathbf b)} .
\tag{3.6}
\]

逆交织和速率恢复时，将重复位 LLR 相加，穿孔位设为 0，已知零填充位设为正无穷或其饱和值。以标准软译码器输出的 12 个载荷位后验 LLR \(L_r^{\rm app}\) 构造令牌分数。令 \(b_r(k)\) 表示 \(64a_k+b_k\) 的第 \(r\) 位，温度 \(T_{\rm app}>0\) 在独立校准集固定，则

\[
\begin{aligned}
\widetilde l_k
 &=\frac{1}{2T_{\rm app}}\sum_{r=1}^{12}(1-2b_r(k))L_r^{\rm app}\\
 &\quad+\omega\log p_k(\mathcal H),\qquad
\widetilde P_k=\operatorname{softmax}(\widetilde{\mathbf l})_k .
\end{aligned}\tag{3.7}
\]

第一项来自二值边缘概率乘积的对数，忽略与 \(k\) 无关的常数。只有对应条件分布可分解且先验未重复计入时才可视为精确联合后验。若译码已注入相同先验应去除其重复贡献。校准、先验权重 \(\omega\) 和历史硬判决均可能引入近似，需单独报告。下文后验风险恒等式对任意指定概率表成立，关于真实条件风险的最优性则使用真实后验。

## 3.2 命题 3.1　乘积星座二次指派风险与中心化范数收缩

**命题的风险部分。** 固定 \((\mathbf y,\mathcal H)\)，简记 \(p_{ab}=P_{\pi^{-1}(a,b)}\)，\(p_a=\sum_b p_{ab}\)。仅在 \(p_a>0\) 的簇上定义

\[
p_{b|a}=p_{ab}/p_a,\qquad
\boldsymbol\mu_a=\sum_b p_{b|a}\mathbf e_{ab},\qquad
\boldsymbol\mu=\sum_a p_a\boldsymbol\mu_a .
\tag{3.8}
\]

后验均值对应的条件潜域平方风险有精确分解

\[
\begin{aligned}
R(\mathbf y,\mathcal H)
 &=\sum_{a,b}p_{ab}\|\mathbf e_{ab}-\boldsymbol\mu\|_2^2\\
 &=\underbrace{\sum_a p_a\|\boldsymbol\mu_a-\boldsymbol\mu\|_2^2}
 _{R_1\ \text{(inter-cluster)}}\\
 &\quad+\underbrace{\sum_a p_a\sum_b p_{b|a}
 \|\mathbf e_{ab}-\boldsymbol\mu_a\|_2^2}
 _{R_2\ \text{(intra-cluster)}} .
\end{aligned}\tag{3.9}
\]

\(R_1\) 是第一符号所标识簇的后验质心风险，\(R_2\) 是已知簇后第二符号的簇内残差风险。对观测和历史取期望即得总风险 \(\mathbb E R_1+\mathbb E R_2\)。

**证明。** 在每个簇中写
\(\mathbf e_{ab}-\boldsymbol\mu=(\mathbf e_{ab}-\boldsymbol\mu_a)+(\boldsymbol\mu_a-\boldsymbol\mu)\)。
交叉项以 \(p_{b|a}\) 加权求和为零，因为第一括号的条件均值为零。展开平方即得式 (3.9)。对任意概率 \(w_i\) 和向量 \(\mathbf x_i\)，展开两边可得

\[
\sum_iw_i\|\mathbf x_i-\bar{\mathbf x}\|^2
 =\tfrac12\sum_{i,j}w_iw_j\|\mathbf x_i-\mathbf x_j\|^2,
\quad \bar{\mathbf x}=\sum_iw_i\mathbf x_i .
\tag{3.10}
\]

依次用于簇间、簇内和全部码字得

\[
\begin{aligned}
R_1&=\tfrac12\sum_{a,a'}p_ap_{a'}
 \|\boldsymbol\mu_a-\boldsymbol\mu_{a'}\|^2,\\
R_2&=\tfrac12\sum_a p_a\sum_{b,b'}p_{b|a}p_{b'|a}
 \|\mathbf e_{ab}-\mathbf e_{ab'}\|^2,\\
\mathbb E R&=\tfrac12\sum_{i,j\in\mathcal I^2}
 W_{ij}\,D_{\pi^{-1}(i),\pi^{-1}(j)},\\
W_{ij}&=\mathbb E[p_i p_j],\qquad
D_{kl}=\|\mathbf e_k-\mathbf e_l\|^2 .
\end{aligned}\tag{3.11}
\]

最后两行的 \(i,j\) 是星座对，\(p_i\) 是对应后验质量。证毕。

**二次指派（QAP）的含义。** 当位置先验固定，例如均匀令牌和直接调制，\(W\) 由信道和星座决定，与指派无关。令 \(X_{ik}=\mathbf 1\{\pi(k)=i\}\)，每行每列恰有一个 1。则

\[
\mathbb E R=\tfrac12\sum_{i,j,k,l}
 W_{ij}D_{kl} X_{ik}X_{jl}.
\tag{3.12}
\]

独立噪声、独立均匀位置和固定信道下，\(W_{(a,b),(a',b')}=W^{(1)}_{aa'}W^{(2)}_{bb'}\)，其中各因子是对应单符号后验外积的期望。若衰落共享，先条件于衰落分解，再对乘积求平均。若先验与语义指派一起改变，式 (3.11) 仍为恒等式，固定权重的式 (3.12) 仅作设计代理。使用硬判决时相应风险是 \(\sum_{i,j}\Pr(I=i,\widehat I=j)D_{\pi^{-1}(i),\pi^{-1}(j)}\)，权重和系数均与后验均值风险有别。

式 (3.9) 中的质心依赖观测。若采用离线等权质心 \(\mathbf c_a=64^{-1}\sum_b\mathbf e_{ab}\)，则 \(\boldsymbol\mu_a=\mathbf c_a+\sum_b p_{b|a}(\mathbf e_{ab}-\mathbf c_a)\)。直接以 \(\mathbf c_a\) 替换 \(\boldsymbol\mu_a\) 会漏掉偏移及交叉项。可另记第一、第二星座单步邻接边集 \(\mathcal N_j\)，每条边只改变一个因子的一个实轴，报告

\[
D_{{\rm nn},j}=\frac1{|\mathcal N_j|}
 \sum_{(i,i')\in\mathcal N_j}
 D_{\pi^{-1}(i),\pi^{-1}(i')},\quad j=1,2 .
\tag{3.13}
\]

它度量近邻几何，不假设同一符号的每个错误都只有一步，也不将两个物理符号的错误事件视为互斥。

**命题的范数部分。** 用同一固定码本均值中心化，
\(\bar{\mathbf e}=K^{-1}\sum_k\mathbf e_k\)，
\(\widetilde{\mathbf e}_k=\mathbf e_k-\bar{\mathbf e}\)。
令 \(\widetilde{\mathbf e}=\widetilde{\mathbf e}_Z\)，将历史和信道状态吸收到 \(y\) 中。在给定 SNR \(\gamma\) 时定义

\[
\begin{aligned}
m(y)&=\mathbb E[\|\widetilde{\mathbf e}\|_2\mid y],\\
\eta_{\rm norm}(\gamma;y)
 &=\frac{\|\mathbb E[\widetilde{\mathbf e}\mid y]\|_2}
 {\mathbb E[\|\widetilde{\mathbf e}\|_2\mid y]}\in[0,1],
 \quad m(y)>0,\\
\eta_{\rm norm}(\gamma)
 &=\mathbb E_{Y\mid\gamma}
 [\eta_{\rm norm}(\gamma;Y)\mid m(Y)>0] .
\end{aligned}\tag{3.14}
\]

最后一行表示先逐令牌求比值再平均，并要求有效事件有正概率。\(m(y)=0\) 时所有有质量的中心化向量均为零，比值未定义，应单列其频数。

**证明。** 下界来自范数非负，上界由条件 Jensen 不等式得到。若等号在上界成立，则分子非零。取 \(\mathbf u=\mathbb E[\widetilde{\mathbf e}\mid y]/\|\mathbb E[\widetilde{\mathbf e}\mid y]\|\)。此时

\[
0=\sum_k P_k\left(\|\widetilde{\mathbf e}_k\|_2
 -\mathbf u^{\mathrm T}\widetilde{\mathbf e}_k\right).
\tag{3.15}
\]

每项非负，故所有正后验质量的向量必须满足 \(\widetilde{\mathbf e}_k=t_k\mathbf u,\ t_k\ge0\)。反之，同一闭射线上的向量的范数对非负组合可加，因而比值为 1。相反方向的非零向量即使共线也不取上界。下界等号当且仅当中心化后验均值恰为零。证毕。

一个有用的校验为 \(\mathbb E[\|\widetilde{\mathbf e}\|^2\mid y]-R(y)=\|\mathbb E[\widetilde{\mathbf e}\mid y]\|^2\)。均匀后验和非退化码本给出比值 0，集中于单个非中心码字时比值为 1。范数比衡量方向抵消，不能单独决定误码率或图像质量。

## 3.3 命题 3.2　离散上下文的可达性与软重构的条件最优性

**命题。** 令 \(\mathcal G_s=\sigma(\mathbf y,z_{<s})\)，\(\mathbf e=\mathbf e_{Z_s}\) 为当前令牌的真实嵌入。对平方可积的 \(\mathcal G_s\) 可测输出，唯一的条件潜域均方误差最小估计（相差零概率事件除外）为

\[
\widehat{\mathbf e}_{\rm MMSE}
 =\boldsymbol\mu_s=\mathbb E[\mathbf e\mid\mathbf y,z_{<s}]
 =\sum_k P_{s,k}\mathbf e_k .
\tag{3.16}
\]

若后验对至少两个不同码字赋予正质量，且码本每个点都是其凸包的极点，则

\[
\boldsymbol\mu_s\in
\operatorname{conv}(\mathcal E)\setminus\mathcal E .
\tag{3.17}
\]

同样的结论适用于后验支持集凸包的相对内部不含任何码字的情形。若 VAR 的上下文更新只接受离散索引，经确定性的原生更新规则递推，选择合法离散 MAP 索引能保持每一步缓存位于由合法离散历史产生的可达集合。

**证明一，风险与解码器。** 对任意 \(\mathcal G_s\) 可测的 \(\mathbf a\)，利用 \(\mathbb E[\mathbf e-\boldsymbol\mu_s\mid\mathcal G_s]=0\)，得到正交分解

\[
\begin{aligned}
\mathbb E[\|\mathbf e-\mathbf a\|^2\mid\mathcal G_s]
 &=\mathbb E[\|\mathbf e-\boldsymbol\mu_s\|^2\mid\mathcal G_s]\\
 &\quad+\|\mathbf a-\boldsymbol\mu_s\|^2 .
\end{aligned}\tag{3.18}
\]

末项仅在 \(\mathbf a=\boldsymbol\mu_s\) 时为零。离散 MAP 估计最小化索引的零一损失 \(1-P_{s,k}\)，与软均值的潜域风险差恰为 \(\|\mathbf e_{k_{\rm MAP}}-\boldsymbol\mu_s\|^2\)。若目标是码本约束下的潜域平方损失，最优离散决策则为离均值最近的码字。

对仿射阶段 \(G(\mathbf e)=\mathbf A\mathbf e+\mathbf b\)，令 \(R_G(\mathbf a)=\mathbb E[\|G(\mathbf e)-G(\mathbf a)\|^2\mid\mathcal G_s]\)。同样展开有

\[
R_G(\mathbf a)=R_G(\boldsymbol\mu_s)
  +\|\mathbf A(\mathbf a-\boldsymbol\mu_s)\|^2 .
\tag{3.19}
\]

均值在该阶段仍最优，输入解的唯一性还要求 \(\mathbf A\) 在允许差向量上单射。对 \(L_G\)-Lipschitz 的非线性阶段，

\[
R_G(\mathbf a)\le L_G^2
 \left(\mathbb E[\|\mathbf e-\boldsymbol\mu_s\|^2\mid\mathcal G_s]
 +\|\mathbf a-\boldsymbol\mu_s\|^2\right).
\tag{3.20}
\]

因此均值最小化此上界。反例为等概率 \(\mathbf e\in\{-1,1\}\) 和 \(G(x)=|x|\)。均值 0 的输出风险为 1，选 1 的输出风险为 0。一般非线性输出域的条件均值是 \(\mathbb E[G(\mathbf e)\mid\mathcal G_s]\)。VQVAE 利用式 (3.16) 得到潜域保证，像素域和感知域效果须实测。多令牌联合仿射阶段可将令牌堆叠，在同一信息集下应用式 (3.19)。证毕。

**证明二，凸包与训练输入。** 式 (3.16) 是非负权重和为 1 的凸组合。若它等于某极点，则极点定义要求正质量项全等于该点，与存在两个不同支持点矛盾。更一般地，严格正权组合位于其支持集凸包的相对内部。若它落在一个真支撑面上，该面对应的线性泛函在均值处达到最大值，迫使所有正权点也在该面上，矛盾。全支持时均值位于整个凸包的相对内部。码本若含内点，离码本性质可能失效。例如 \(\mathcal E=\{-1,0,1\}\) 的均匀后验均值就是码字 0。式 (3.17) 要求几何条件，实际可记录 \(\min_k\|\boldsymbol\mu_s-\mathbf e_k\|_2\) 及数值容差。证毕。

**证明三，缓存可达性。** 将前尺度的离散序列记为 \(z_{<s}\)，尺度内并行令牌合并为一个索引组。设 \(\mathcal L_s\) 是合法长度为 \(s\) 的前缀集合，\(\Phi_s(z_{<s})\) 是冻结模型在固定条件、位置编码和推理模式下，由该离散历史生成的全部缓存和递推状态。定义

\[
\begin{aligned}
\mathcal M_s&=\{\Phi_s(z_{<s}):z_{<s}\in\mathcal L_s\},\\
\mathcal A_s(z_{<s})&=\{z:(z_{<s},z)\in\mathcal L_{s+1}\},\\
\Phi_{s+1}(z_{<s},z)&=
 T_s(\Phi_s(z_{<s}),\mathbf e_z).
\end{aligned}\tag{3.21}
\]

这里 \(\mathbf e_z\) 可为一组查表嵌入，\(T_s\) 含原生多尺度累积、插值、投影和因果注意力更新。空历史初始化属于 \(\mathcal M_0\)。若当前状态由 \(\widehat z_{<s}\in\mathcal L_s\) 产生，选择 \(\widehat z_s\in\mathcal A_s(\widehat z_{<s})\)，式 (3.21) 立即给出下一状态属于 \(\mathcal M_{s+1}\)。数学归纳法完成证明。证毕。

这里的“不变性”指随尺度变化的离散历史可达集合之间的闭合性。若每个位置均允许全部码字，逐位置 MAP 即为合法选择。有联合限制时需确保整组合法，逐位置贪心一般不保证联合 MAP。选择全部离散历史作为合法集时，结论只保证采用训练时的输入形式。要保证属于真实训练分布的支持，还须每次选择有正条件概率的延拓。离码本输入经过非单射投影后也可能与某个离散输入产生相同缓存。因而不能从式 (3.17) 直接推断所有软缓存都不可达。

**双路径实现。** 已传尺度使用式 (3.2) 或 (3.7) 得到概率 \(Q_{s,k}\)，将每个位置的两条路径分开保存，

\[
\begin{aligned}
k_s^\star&=\arg\max_k Q_{s,k},&
 \mathbf h_s^{\rm KV}&=\mathbf e_{k_s^\star},\\
\mathbf h_s^{\rm rec}&=\sum_k Q_{s,k}\mathbf e_k,&
 S_{s+1}^{\rm KV}&=T_s(S_s^{\rm KV},\mathbf h_s^{\rm KV}),\\
\mathbf f^{\rm rec}_{s+1}
 &=\mathbf f^{\rm rec}_s+
 U_s(\mathbf h_s^{\rm rec}).
\end{aligned}\tag{3.22}
\]

并列最大时取最小合法索引，\(U_s\) 为 VQVAE 的该尺度上采样及残差映射。下一尺度先验只读离散路径。未传尺度可由冻结先验产生离散补全，同时供两路使用。最后将 \(\mathbf f^{\rm rec}\) 送入图像解码器。若 \(Q_s\) 由估计历史或近似位后验得到，在相同可用信息下，近似均值相对真实均值的额外条件风险为

\[
\left\|\sum_k(Q_{s,k}-P_{s,k})\mathbf e_k\right\|^2
\le \left(\max_k\|\mathbf e_k-\bar{\mathbf e}\|\right)^2
 \|Q_s-P_s\|_1^2 .
\tag{3.23}
\]

等式来自式 (3.18)，不等式由概率差和为零及三角不等式给出。真实历史未知时应将 \(P_s\) 定义为给定收端可用信息的真实后验，不能把发送端真值历史作为免费输入。

## 3.4 六节成稿结构与复杂度

| IEEEtran 节 | 主要内容 |
|---|---|
| I. Introduction | 区分邻接几何失配、后验方向抵消和因果上下文支持问题。 |
| II. System Model | 给出直接索引与 BG1 级联两种链路，核对交织、标签、实际码率和空口使用数。 |
| III. Geometry-Aware Index Mapping | 证明命题 3.1，报告两类近邻风险、后验风险和范数比。 |
| IV. Dual-Path Receiver | 证明命题 3.2，给出后验接口、离散缓存和软重构递推。 |
| V. Evaluation | 做离散或软缓存与离散或软重构的 \(2\times2\) 消融，比较原生与几何映射，分开报告等载荷、等空口和编码后 CRC 失败子集。 |
| VI. Conclusion | 说明几何条件、历史错误与非线性解码的边界。 |

| 在线或诊断模块 | 时间 | 额外存储 | 计量单位 |
|---|---:|---:|---|
| 双射与逆查表 | \(O(1)\) | \(O(K)\) | 每令牌，双向表共享 |
| 两个 64 点似然表与硬 MAP | \(O(K)\) | \(O(K)\) | 每令牌，先按因子算距离再组合 |
| 软重构、两项风险与范数比 | \(O(K)\) | \(O(K)\) | 每令牌，固定 \(p=32\)，用一阶和二阶矩 |
| 一步邻接诊断 | \(O(K)\) | \(O(K)\) | 每表，每个星座对至多有 8 个一步邻居 |
| BG1 编码、交织、软解调及有界轮数译码 | \(O(N)\) | \(O(N)\) | 每码块，\(N\) 为提升后图长与匹配长度之和，\(Q_m=6\) 固定 |
| 位 APP 合并与双路径分发 | \(O(K)\) | \(O(K)\) | 每令牌，12 位固定，复用同一概率表 |

若嵌入维数随问题改变，软均值的计算量为 \(O(Kp)\)。式 (3.11)–(3.12) 的全对表达用于分析，在线按式 (3.8)–(3.9) 累积簇内外矩即可，无需构造 \(K\times K\) 矩阵。表中不含离线指派搜寻成本。对 \(S\) 个令牌，通信端新增总成本为 \(O(N+SK)\)，可逐令牌复用工作区。冻结 VAR 的注意力、缓存和 VQVAE 图像解码应另行计时。

---

## 三篇论文的复核清单

| 稿件 | 可独立复算的退化情形 | 实验必须区分的统计量 |
|---|---|---|
| 1 | \(L=1\) 保持原峰度。恒权时 ICI 为零。二值保留比例 \(q\) 时每行泄漏能量为 \(q(1-q)\)。 | 总体与样本中位数、固定权重与同样本估权、全带平均与单载波方差。 |
| 2 | 正确抵消且 \(\gamma_s\to\infty\) 时两种失真只差额外丢弃的模式能量。QPSK 单比特翻转和双比特翻转分别产生 \(2\alpha\) 和 \(4\alpha\)。 | 标称与有效载荷码率、CRC 失败与真实误块、漏检与错误通过后验、共享尺度与侧信息。 |
| 3 | 单点非中心后验的风险为零且范数比为 1。两相反等长向量等概率时范数比为 0。 | 固定质心与后验质心、真实与近似后验、潜域与图像域风险、离散可达性与训练频率。 |

**规范引用。** 两篇采用 NR 部件的稿件可统一引用下列同一版本规范。式 (2.17) 的概率模型、式 (2.20) 的融合和式 (3.9) 的风险分解均为本文建模内容。

1. 3GPP, [NR; Multiplexing and channel coding, TS 38.212, V18.4.0, Release 18](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/18.04.00_60/ts_138212v180400p.pdf), Oct. 2024. 采用第 5.1、5.2.2、5.3.2、5.4.2、7.2.1–7.2.5 节及表 5.3.2-1。
2. 3GPP, [NR; Physical channels and modulation, TS 38.211, V18.4.0, Release 18](https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/18.04.00_60/ts_138211v180400p.pdf), Oct. 2024. 采用第 5.1.3 和 5.1.5 节。
