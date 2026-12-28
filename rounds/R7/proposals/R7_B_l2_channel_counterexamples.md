# Round 7 — Track B: Three reversals in channel-adaptive AI decisions

I would prioritize these three research directions. Each has a different mechanism, a quantitative prediction under continuous distortion, and a falsification experiment that can precede any large-model training.

| Priority | Proposed anomaly | Counterintuitive prediction | Communication budget |
|---|---|---|---:|
| **B1** | Correlated failures favor fragile representations | More bursty erasures make individually useless semantic features more valuable | 192 bits |
| **B2** | Receiver-side information reverses the value of freshness | A five-step-old observation deserves more representation capacity than a one-step-old observation | 32 adaptive + 192 side-information bits |
| **B3** | Better channels eliminate the value of feedback | A cleaner auxiliary channel makes transmitting a message statistically independent of the requested content preferable to requesting that content | 128 total bits |

The calculations below establish reversals for explicitly defined source models. They are analytical predictions, not experimental results. I used public publisher metadata for dataset and license information, without inspecting external files, code, papers, or repositories. Literature novelty remains unverified under the cleanroom constraint.

A common principle guides all three proposals. An optimal decision-maker can ignore additional free information. Consequently, a credible anomaly must identify a change in the **structure of the optimal decision**, a resource opportunity cost, or a change between observational experiments that have no universal ordering.

---

# B1. When burstier channels favor more fragile semantic representations

## 1. Title and three-minute scientific question

**Failure Correlation Reverses the Optimal Factorization of Distributed Neural Representations**

Suppose two cameras each transmit 96 bits. Each camera's packet succeeds exactly half the time.

On one channel, almost always exactly one camera succeeds. On another, the cameras tend to succeed or fail together.

Conventional intuition suggests that correlated failures should encourage robust representations containing independently useful information.

Consider the opposite possibility.

Each camera can encode either independently useful visual content or a feature whose semantic value emerges only through interaction with the other camera's feature. Stereo correspondence, cross-view consistency and multiplicative feature fusion naturally contain such interactions.

**Can positively correlated failures force an optimal encoder to devote most of its capacity to features that are completely useless when received individually?**

The scientific variable is packet-success correlation. Average reliability, individual channel capacities and transmitted bits remain identical.

### Information structure

| Requirement | Specification |
|---|---|
| **Who observes what** | Encoder \(i\) observes its own local features \((U_i,X_i)\). Neither encoder observes the other source. The receiver observes surviving messages and their erasure indicators. |
| **When** | Both encoders know the channel's historical joint-erasure law before encoding. Current erasures are realized after both messages are committed. No current-block inter-encoder communication is available. |
| **AI decision** | Allocate neural bottleneck capacity between individually interpretable features \(U_i\) and complementary interaction features \(X_i\). |
| **Wrong-decision cost** | Continuous weighted MSE on local reconstruction and cross-view interaction estimation. |

---

## 2. Sharp phenomenon and quantitative prediction

### Source model

Each encoder observes 32 independent pairs of standard Gaussian variables.

\[
U_{ij},X_{ij}\sim\mathcal N(0,1).
\]

The receiver estimates three continuous outputs per coordinate.

\[
T_j=(U_{1j},U_{2j},X_{1j}X_{2j}).
\]

Define distortion averaged over coordinates.

\[
D=
\mathbb E\left[
w(U_1-\hat U_1)^2+
w(U_2-\hat U_2)^2+
(X_1X_2-\widehat{X_1X_2})^2
\right],
\]

with \(w=0.02\).

Both packets carry 96 bits, giving three bits per coordinate per encoder.

Let \(S_i\) denote packet success, with

\[
P(S_1=1)=P(S_2=1)=0.5,
\qquad
q=P(S_1=S_2=1).
\]

Consider two channels.

| Reception event | Dispersed failures | Correlated failures |
|---|---:|---:|
| Both received | 0.001 | 0.480 |
| Only first received | 0.499 | 0.020 |
| Only second received | 0.499 | 0.020 |
| Neither received | 0.001 | 0.480 |
| Expected received bits | 96 | 96 |

The individual channel marginals are identical.

### Two realizable encoders

Use a three-bit Gaussian scalar quantizer with thresholds

\[
0,\ \pm0.5,\ \pm1,\ \pm1.5
\]

and conditional-mean reconstruction.

Its explained variance is

\[
g=2\sum_{k=0}^{3}
\frac{[\phi(b_k)-\phi(b_{k+1})]^2}
{\Phi(b_{k+1})-\Phi(b_k)}
=0.962239,
\]

where \(b=(0,0.5,1,1.5,\infty)\).

Without communication, \(D_0=1.04\).

**Unary encoder** sends only \(U_i\).

\[
D_U=1.04-wg=1.020755.
\]

**Interaction encoder** sends only \(X_i\).

Because the product estimate has zero conditional mean when either feature is unavailable,

\[
D_X(q)=1.04-qg^2.
\]

The predicted crossover occurs at

\[
\boxed{q^*=\frac{w}{g}=0.020785.}
\]

| Channel | Unary representation MSE ↓ | Interaction representation MSE ↓ | Winner |
|---|---:|---:|---|
| Dispersed | **1.020755** | 1.039074 | Unary |
| Correlated | 1.020755 | **0.595566** | Interaction |

The more correlated channel rewards a representation that delivers **zero interaction information in every single-packet reception event**.

### Stronger result against unrestricted encoders

This reversal survives more than a comparison between two hand-designed codecs.

Let \(r_X\) denote average information about \(X_i\) in the messages, measured in bits per coordinate. Independence and the three-bit budget imply

\[
r_U+r_X\leq3.
\]

Gaussian rate-distortion theory bounds explained variance at rate \(r\) by

\[
f(r)=1-2^{-2r}.
\]

For independent distributed encoders, the explained variance of the product equals the product of their individual explained variances. Averaging and applying the rate-distortion bound gives the conservative upper bound

\[
D_0-D\leq w f(3-r_X)+q f(r_X).
\]

Compare entire classes of codes against the realizable scalar encoders.

| Channel | Restricted class | Maximum possible distortion reduction in class | Realizable competing reduction |
|---|---|---:|---:|
| Dispersed | \(r_X\geq1.5\) | 0.018484 | **0.019245** |
| Correlated | \(r_X\leq1.5\) | 0.439688 | **0.444434** |

Therefore, under this source model,

\[
\boxed{
r_X^*(0.001)<1.5,\qquad
r_X^*(0.48)>1.5.
}
\]

**Even an optimal nonlinear distributed encoder must cross the halfway point of its information budget.**

The exact optimal crossover need not equal the two-code crossover \(q^*\).

---

## 3. Competing explanations

### H1 — Semantic interaction changes the optimal source factorization

The useful information of an interaction feature depends on the joint reception event. Consequently, packet correlation controls whether representation dimensions should be independently meaningful or complementary.

### H2 — Classical distributed rate-distortion allocation explains everything

A sufficiently strong classical optimizer could identify the interaction term, jointly optimize quantization and rate allocation, and reproduce the reversal without learned semantic representations.

This is the most serious alternative explanation. The analytical example establishes the structural reversal but leaves the neural contribution to experimental verification.

### Lethal-baseline immunity

| Baseline | Required confrontation |
|---|---|
| Zero-pilot causal Bayesian estimation | Give the receiver exact erasure indicators, the true joint law and Bayes-optimal conditional reconstruction. Receiver inference cannot manufacture an untransmitted independent feature. |
| All overhead allocated to forward FEC/MDS | The proposed scheme spends zero feedback and pilot bits. Compare independent packet coding, all feasible distributed redundancy schemes and error-resilient learned codes at 192 bits. Joint-source MDS requiring access to both cameras belongs in a separate oracle experiment. |
| Best fixed dev-selected policy | Optimize a single shared representation over both channel laws, including mixtures and randomized allocations. The information bounds exclude a common optimum under the stated model. |
| Optimal classical RD scheduling | Include continuous rate allocation, distributed VQ and interaction-aware source coding. If these explain the real-data gain completely, abandon the claim that learned feature adaptation is necessary. |

---

## 4. Decisive mechanistic intervention

**Intervene only on the representation gate.**

Train or construct two bottleneck branches with identical output length.

- Branch U prioritizes independently reconstructible features.
- Branch X prioritizes complementary features consumed by a frozen multiplicative fusion module.

For each source pair and each recorded erasure mask, replay the transmission twice, switching only the branch.

Hold fixed:

- 96 forward bits per camera.
- Zero reverse bits.
- Transmit energy and channel realizations.
- Decoder architecture and source examples.

The critical statistic is the difference-in-differences

\[
\mathcal I=
(D_X-D_U)_{\mathrm{correlated}}
-
(D_X-D_U)_{\mathrm{dispersed}}.
\]

The toy prediction is

\[
\boxed{\mathcal I=-0.443508.}
\]

An additional mechanistic control replaces the multiplicative target with additive fusion. For independent Gaussian variables, the special dependence on joint reception should disappear.

---

## 5. Cheapest falsification experiment

**CPU experiment**

1. Generate 100,000 independent Gaussian source blocks.
2. Implement the eight-level quantizer.
3. Sweep \(q\) from 0 to 0.5.
4. Compare unary, interaction, mixed-rate and optimized classical encoders.

**Single-A800 experiment**

Use frozen stereo feature extractors and small trainable bottlenecks. Reconstruct continuous feature descriptors and stereo correlation volumes from two 96-bit messages.

**Immediate kill conditions**

- The predicted crossover fails in the controlled Gaussian experiment.
- The best representation on real stereo data does not reverse with joint reception probability.
- The reversal survives unchanged after removing interaction-dependent targets.
- A classical interaction-aware allocator matches the learned method within statistical uncertainty, eliminating the proposed neural contribution.

---

## 6. Ideal public dataset

**[KITTI Raw Stereo](https://www.cvlibs.net/datasets/kitti/raw_data.php)**

The official benchmark provides synchronized sensor recordings and stereo imagery under [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/index.php).

| Item | Specification |
|---|---|
| Independent statistical unit | Driving sequence, with neighboring frames clustered together |
| Continuous ground truth | Frozen full-resolution stereo correlation volume computed before compression |
| Primary metric | Normalized MSE of the correlation volume plus weighted unary descriptor MSE |
| Secondary metric | Disparity endpoint error in pixels on valid ground-truth regions |
| Leakage control | Split by recording sequence before extracting patches |

**Research potential:** High. This is the strongest connection between channel statistics and learned feature factorization.

---

# B2. When a five-step-old observation is worth more than a fresh one

## 1. Title and three-minute scientific question

**The Conditional Value of Age: Receiver-Side Information Reverses Temporal Representation Allocation**

A transmitter stores a recent observation and an older observation of a dynamic process. The recent observation is much more predictive of the current state when evaluated independently.

Meanwhile, the receiver sometimes obtains a timely observation through a separate sensor channel.

Should the transmitter continue prioritizing its freshest data?

The older observation may reveal a dynamical component that the receiver's fresh sensor cannot observe. Its age makes it individually less predictive but conditionally more informative.

**Can improving the timeliness of one channel force the AI encoder on another channel to prioritize substantially older observations, even when arbitrary joint temporal compression is allowed?**

### Information structure

| Requirement | Specification |
|---|---|
| **Who observes what** | The remote encoder stores two historical observations \(F\) and \(O\). A separate local sensor observes one component of the current state. The receiver obtains the remote message and any local measurement arriving before the deadline. |
| **When** | The remote encoder knows the local channel's historical on-time probability \(p\), but its message is committed before the current local delivery outcome is known. |
| **AI decision** | Temporal token selection, memory attention and bit allocation between fresh and old latent features. |
| **Wrong-decision cost** | Continuous two-dimensional current-state estimation MSE, summed across state coordinates and averaged across independent modes. |

---

## 2. Sharp phenomenon and quantitative prediction

### A rotating latent process

Consider 32 independent dynamical modes, each with state

\[
Z_t=\sqrt{0.6}\,R_{\pi/8}Z_{t-1}
+\sqrt{0.4}\,\epsilon_t,
\qquad
\epsilon_t\sim\mathcal N(0,I_2).
\]

The stationary covariance is \(I_2\).

The remote sensor observes the first physical component at two ages.

\[
F=e_1^\top Z_{t-1},
\qquad
O=e_1^\top Z_{t-5}.
\]

Their four-step separation corresponds to a quarter rotation.

Consequently,

\[
\operatorname{Cov}(F,O)=0.
\]

In a suitable orthonormal coordinate system, the current state contains two independent predictive components.

- Fresh observation \(F\) explains variance \(a=0.6\).
- Old observation \(O\) explains variance \(b=0.6^5=0.07776\).

The fresh observation is therefore approximately **7.72 times more predictive in isolation**.

### Receiver-side channel

A separate local sensor transmits the current state's first predictive coordinate using six bits per mode, for 192 bits total.

Its packet arrives before the deadline with probability \(p\). Otherwise, its measurement is unavailable for the current decision.

A uniform nearest-neighbor quantizer with 64 levels over \([-4,4]\), clipping outside, has Gaussian MSE bounded by

\[
\epsilon<0.0041.
\]

The remote encoder always has 32 bits, equivalent to one bit per mode.

### Two explicit temporal encoders

For a standard Gaussian variable, sign quantization explains variance

\[
c=\frac{2}{\pi}=0.636620.
\]

A fresh-only sign encoder provides at least

\[
G_F(p)=(1-p)ac
\]

additional explained variance relative to using the local sensor alone. This conservative expression ignores any additional improvement when the local packet arrives.

The old-only encoder provides

\[
G_O=bc=0.049504.
\]

| Local channel | Fresh-only gain | Old-only gain | Preferred observation |
|---|---:|---:|---|
| \(p=0.01\) | At least **0.378152** | 0.049504 | Fresh |
| \(p=0.995\) | At most 0.007080 | **0.049504** | Old |

At high local reliability, even an uncompressed fresh observation cannot close the gap to the one-bit old observation.

### A stronger allocation converse

Allow the remote encoder to transmit any joint nonlinear function \(M(F^{32},O^{32})\).

Define

\[
r=\frac{I(O^{32};M\mid F^{32})}{32}.
\]

This measures how much message information is devoted to the older source after accounting for the fresh source.

Because the message contains 32 bits,

\[
\frac{I(F^{32};M)}{32}\leq1-r.
\]

Using \(f(r)=1-2^{-2r}\), additional explained variance is bounded by

\[
G(M)\leq
(1-p)a f(1-r)+b f(r)+p\epsilon.
\]

The bound grants the old-component estimator access to the fresh source as additional information, making the converse favorable to competing codes.

| Channel | Class of joint encoders | Maximum possible gain | Achievable competing gain |
|---|---|---:|---:|
| \(p=0.01\) | \(r\geq0.5\) | 0.355361 | **0.378152** |
| \(p=0.995\) | \(r\leq0.5\) | 0.045210 | **0.049504** |

Hence

\[
\boxed{
r^*(0.01)<0.5,\qquad
r^*(0.995)>0.5.
}
\]

The optimal encoder must cross from predominantly fresh information to predominantly old information.

This is an inversion of the **conditional value of observation age**. The underlying physical process still loses predictability with time.

---

## 3. Competing explanations

### H1 — Temporal representation value depends on dynamical complementarity

A latent observation's communication value is governed by the predictive uncertainty remaining at the receiver. Temporal separation can create complementary information through motion, oscillation or viewpoint change.

### H2 — Classical filtering and Gaussian remote rate-distortion already explain the inversion

A Kalman smoother with accurate dynamics, combined with an optimized remote source encoder, could produce precisely this result.

This alternative deserves particularly serious attention because it explains the linear-Gaussian construction directly. The AI research opportunity lies in whether nonlinear learned representations exhibit additional, content-dependent inversions that classical state models fail to predict.

### Lethal-baseline immunity

| Baseline | Required confrontation |
|---|---|
| Zero-pilot causal Bayesian estimation | Give the receiver the exact dynamics, delivery indicators and optimal filtering or smoothing within the permitted deadline. |
| All overhead allocated to forward FEC/MDS | No feedback or pilots are used. The fixed local sensor and remote memory encoder have separate physical observations and fixed budgets. Include an additional pooled-budget oracle to expose dependence on that architecture. |
| Best fixed dev-selected policy | Optimize fixed age, fixed temporal mixture and joint memory encoder across the deployment distribution of \(p\). |
| Optimal classical RD scheduling | Include Kalman remote RD, transform coding, conditional VQ and Wyner–Ziv-style baselines with the correct causal availability of side information. |

---

## 4. Decisive mechanistic intervention

**Rotate the orientation of the local sensor's observation while preserving its channel.**

Compare

\[
A_0=v_F^\top Z_t
\]

against

\[
A_{\pi/2}=v_O^\top Z_t,
\]

where the vectors correspond to the fresh and old predictive directions.

Hold fixed:

- Every state trajectory.
- Every packet delay and delivery outcome.
- 192 local forward bits.
- 32 remote forward bits.
- Zero reverse bits and identical energy.
- Quantizer precision and decoder capacity.

Under H1, changing which state component the local sensor covers should reverse which remote temporal feature is valuable.

For an ideal local measurement and pure sign encoders, the predicted gains when the anchor is available are

| Local sensor covers | Fresh remote feature | Old remote feature |
|---|---:|---:|
| Fresh predictive direction | 0 | **0.049504** |
| Old predictive direction | **0.381972** | 0 |

This intervention separates dynamical complementarity from a generic preference for old observations.

---

## 5. Cheapest falsification experiment

**CPU experiment**

Simulate 100,000 trajectories and sweep:

- Rotation angle.
- Dynamical decay.
- On-time probability.
- Age separation.
- Quantizer bitrate.

Compare scalar quantization, Kalman estimation, optimized temporal allocation and joint vector quantization.

**Frozen-model experiment**

Use causal speech filterbanks or a frozen temporal neural encoder. Construct a remote history buffer and an independently delayed, partial current observation.

Transmit 32–128 bits selected from historical temporal tokens. Evaluate reconstruction of the clean current subband state or waveform.

**Immediate kill conditions**

- The older-feature advantage disappears under optimal causal filtering.
- The effect remains equally strong after eliminating oscillatory or complementary dynamics.
- Learned temporal allocation fails to outperform classical conditional RD on real data.
- The apparent gain requires the encoder to know a delivery outcome that occurs after transmission.

---

## 6. Ideal public dataset

**[Mozilla Common Voice — English scripted speech](https://commonvoice.mozilla.org/datasets)**, released under CC0-1.0.

Speech contains oscillatory components, temporal redundancy and rapidly changing innovations, making it useful for testing the underlying mechanism.

| Item | Specification |
|---|---|
| Independent statistical unit | Speaker |
| Continuous ground truth | Original clean waveform and deterministic quadrature subband coefficients |
| Primary metric | Current-window waveform NMSE |
| Secondary metric | Complex subband coefficient MSE and SI-SDR |
| Leakage control | Speaker-disjoint splits, strictly causal filtering and fixed reconstruction deadlines |

A useful first experiment would isolate voiced segments and compare the predicted inversion boundary against empirically estimated pitch periods.

**Research potential:** High accessibility and strong theoretical clarity. The principal risk is that classical estimation may explain nearly the entire phenomenon.

---

# B3. When better auxiliary channels make feedback economically irrational

## 1. Title and three-minute scientific question

**From Explicit Semantic Requests to Implicit Complementary Delivery**

A transmitter stores two independent pieces of content. A receiver wants one and privately knows which one.

The receiver also possesses a noisy cache of the other item.

Conventional intuition suggests that the receiver should spend a small amount of feedback identifying its requested content. The transmitter can then devote its remaining capacity to directly encoding that item.

However, when the cache becomes sufficiently reliable, the sender could transmit a combination of both items. The receiver could recover its desired content using its cached information.

The combined message can contain **zero marginal information about either requested item individually**.

**Can improving an auxiliary channel make a single feedback bit strictly harmful at fixed total communication cost, while simultaneously changing the optimal source code from request-specific content to a shared complementary representation?**

### Information structure

| Requirement | Specification |
|---|---|
| **Who observes what** | The sender observes two continuous feature vectors \(A,B\). The receiver privately knows its requested index \(J\) and holds an erased sign-feature cache of the other vector. |
| **When** | The feedback-slot reservation is chosen from the historical cache-erasure law before the current request and cache outcome. If reserved, the receiver sends the request before forward encoding. The sender never observes current cache erasures. |
| **AI decision** | Reserve feedback and encode the requested latent directly, or omit feedback and encode a complementary joint latent. |
| **Wrong-decision cost** | Continuous per-coordinate MSE of the requested feature vector under an equal total channel-use budget. |

The slot reservation is important. If silence or late scheduling communicates information for free, the problem changes.

---

## 2. Sharp phenomenon and quantitative prediction

### Continuous source model

Let \(n=64\). Each source coordinate is continuous.

\[
A_i=S_i+N_i,\qquad B_i=T_i+W_i,
\]

where

\[
S_i,T_i\in\{-1,+1\}
\]

are independent equiprobable signs, and

\[
N_i,W_i\sim\mathrm{Uniform}[-0.1,0.1].
\]

The source has genuinely continuous values, with residual variance

\[
\sigma^2=\frac{0.1^2}{3}=0.003333.
\]

The receiver requests \(A\) or \(B\) with equal probability. It holds the opposite item's sign vector through an erasure channel with probability \(\delta\) per coordinate.

The cache is created through an exogenous 64-bit side channel. It is charged to both designs.

### Equal-total-bit communication

| Resource | Feedback design | No-feedback design |
|---|---:|---:|
| Cache transmission | 64 | 64 |
| Reverse request | 1 | 0 |
| Forward payload | 63 | 64 |
| **Total** | **128** | **128** |

Assume equal energy per channel use and an error-free main bit pipe, deliberately favoring conventional source coding.

### Design F — Request-specific representation

The receiver sends its requested index. The sender communicates 63 requested signs and estimates the missing coordinate by its mean.

\[
D_F=\sigma^2+\frac1{64}
=0.018958.
\]

### Design P — Complementary representation

The sender communicates 64 sign parities.

\[
M_i=S_iT_i.
\]

Whenever the relevant cached sign is available, the receiver reconstructs its desired sign exactly.

Otherwise, its conditional-mean estimate is zero.

\[
D_P=\sigma^2+\delta.
\]

Moreover,

\[
I(M;A)=I(M;B)=0.
\]

The message is individually uninformative about either source. Its value emerges through receiver-side information.

| Cache erasure probability | Request-specific MSE | Complementary MSE | Winner |
|---|---:|---:|---|
| 0.500 | **0.018958** | 0.503333 | Feedback |
| 0.005 | 0.018958 | **0.008333** | No feedback |

The two explicit designs cross at

\[
\boxed{\delta^*=\frac1{64}=0.015625.}
\]

### Stronger result against arbitrary classical codes

The central question is whether an optimized classical codec removes this reversal.

We can establish a separation in both directions.

#### Clean cache — Any reserved feedback bit has a cost

Once a reverse bit is reserved, at most \(2^{63}\) distinct forward messages remain for \(2^{64}\) requested sign patterns.

For a uniform sign hypercube, the minimum normalized MSE of any such representation is at least \(1/64\). One way to obtain this bound is to use the minimum squared distance of four between distinct sign patterns and sum within-cluster variances.

The continuous source amplitudes have minimum inter-sign separation \(1.8\), giving

\[
D_{\text{any feedback}}
\geq\frac{0.9^2}{64}
=0.012656.
\]

The independent opposite-item cache cannot reveal the requested item's signs when the requested index is already known.

At \(\delta=0.005\),

\[
\boxed{
D_P=0.008333
<
0.012656
\leq D_{\text{any feedback}}.
}
\]

The feedback bit is strictly detrimental even when the feedback-enabled encoder is otherwise unrestricted.

#### Poor cache — No-feedback coding cannot compete

Let \(d\) denote the average MMSE for the underlying requested signs.

A no-feedback code must serve either possible request. A genie-aided chain-rule argument gives the necessary condition

\[
2h_2(d/2)\geq\delta,
\]

where \(h_2\) is binary entropy.

The intuition is that a decoder supplied with one partially erased cache must recover one sign vector. If additionally given that recovered vector exactly, it can simulate the other decoder's cache and recover the second vector. The joint uncertainty exceeds the 64-bit message budget by \(64\delta\) bits.

Therefore,

\[
D_{\text{any no-feedback}}
\geq0.81\cdot2h_2^{-1}(\delta/2).
\]

For \(\delta=0.5\),

\[
D_{\text{any no-feedback}}\geq0.067542.
\]

Yet

\[
\boxed{
D_F=0.018958<0.067542.
}
\]

Thus the optimal feedback-reservation decision genuinely reverses.

| Cache condition | Achievable best-side example | Lower bound on all opposing designs |
|---|---:|---:|
| Poor cache | Feedback, **0.018958** | No feedback, ≥0.067542 |
| Clean cache | No feedback, **0.008333** | Feedback, ≥0.012656 |

This result does not require assuming that the constructed encoders individually attain the optimal rate-distortion function.

---

## 3. Competing explanations

### H1 — Better side information changes the useful geometry of semantic messages

As cache reliability increases, the sender should learn representations whose interpretation depends on the receiver's existing content. Marginal semantic interpretability can decrease while end-to-end reconstruction improves.

### H2 — Classical complementary delivery and index coding fully explain the gain

This is a particularly dangerous baseline because the constructive example itself uses classical parity coding.

The AI contribution must therefore come from learning complementary latent structures for continuous, correlated, nonbinary content under imperfect receiver-side information.

A neural implementation of XOR alone would offer little scientific novelty.

### Lethal-baseline immunity

| Baseline | Required confrontation |
|---|---|
| Zero-pilot causal Bayesian estimation | Grant the receiver exact cache masks and full channel statistics. Its missing information concerns source content, which channel estimation cannot restore. |
| All reverse bits allocated to forward payload or FEC | This is exactly the 64-bit no-feedback competitor. It is explicitly included in the quantitative separation. |
| Best fixed dev-selected policy | Compare always-request, never-request and randomized fixed reservation policies under identical expected deployment distributions. |
| Optimal classical RD scheduling | Include scalable VQ, parity, complementary delivery, distributed source coding, conditional entropy coding and optimized feedback reservation. |

---

## 4. Decisive mechanistic intervention

**Break the correspondence between the cached representation and its associated source while preserving the cache channel.**

In the no-feedback design, replace the receiver's cached signs with independently permuted signs having identical marginal statistics.

Maintain:

- Exactly the same erasure mask.
- The same 64 cache bits.
- The same 64 forward bits.
- Zero reverse bits.
- Identical source examples, channel outcomes and energy.

For the original parity code,

\[
D_{\mathrm{aligned}}=\sigma^2+\delta.
\]

When correspondence is destroyed,

\[
D_{\mathrm{permuted}}\approx1+\sigma^2
\]

for independent re-pairing.

At \(\delta=0.005\), the predicted degradation is approximately

\[
\boxed{\Delta D=0.995.}
\]

Repeat the cache intervention separately within the 63-forward-plus-one-reverse design. Its direct requested-content reconstruction should remain unchanged.

This isolates complementary information from generic regularization, stronger decoding or additional channel knowledge.

---

## 5. Cheapest falsification experiment

**CPU experiment**

Generate continuous two-cluster vectors and compare:

- Direct requested-sign transmission.
- Complementary parity transmission.
- Optimized scalar quantization.
- Small-block exhaustive vector quantization.
- Feedback reservation across a sweep of cache erasure probabilities.

**Single-A800 experiment**

Use a frozen image encoder and construct pairs of independently sampled images. Retain one latent as receiver-side information with controlled erasures.

Train lightweight shared encoders under 64, 128 and 256 total adaptive bit budgets. Compare learned complementary representations to direct requests and conventional distributed source coding.

**Immediate kill conditions**

- Classical transform coding and complementary delivery match the learned representation across real continuous tasks.
- The advantage disappears when latent residual amplitudes vary beyond the highly clustered synthetic distribution.
- Permuting cache correspondence has little effect.
- A properly charged, later-stage scheduling policy removes the proposed reversal under the intended application protocol.

The last condition determines whether fixed feedback reservation is scientifically relevant to the target application.

---

## 6. Ideal public dataset

**[Google Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)**

Google lists the images under CC BY 2.0 and annotations under CC BY 4.0. The publisher advises verifying each image's license individually.

| Item | Specification |
|---|---|
| Independent statistical unit | Disjoint image pair, grouping images by uploader where metadata permits |
| Continuous ground truth | Original image or its deterministic uncompressed frozen feature vector |
| Primary metric | Requested-latent NMSE |
| Secondary metric | Pixel MSE, PSNR and perceptual reconstruction distance |
| Leakage control | Use disjoint source images across splits and prohibit receiver access to the requested original |

**Research potential:** Strong information-theoretic structure. Highest risk of being absorbed by existing classical complementary-delivery explanations.

---

# Cross-proposal assessment

## Why these are three distinct scientific questions

| Dimension | B1 | B2 | B3 |
|---|---|---|---|
| Channel variation | Joint erasure dependence | Deadline availability of a second observation | Side-information erasure probability |
| Mathematical mechanism | Multiplicative interaction | Conditional predictive covariance | Complementary information and opportunity cost |
| Adapted AI decision | Feature factorization | Temporal memory selection | Source-code structure and feedback reservation |
| Counterintuitive outcome | Burstier failures favor fragile features | Older features receive more capacity | Better channel makes explicit requests harmful |
| Main classical threat | Distributed RD | Kalman remote RD | Index coding |
| Best initial architecture | Dual-view neural bottleneck | Temporal transformer or state-space model | Conditional latent codec |

## Recommended experimental order

### First — B1

This offers the best balance of mathematical separation, neural representation relevance and advisor alignment.

The strongest potential paper question is:

> Can the dependence structure of packet delivery determine whether neural representations should be individually interpretable or jointly meaningful, even under identical marginal channel capacities?

### Second — B2

This offers the cheapest falsification experiment and the clearest continuous estimation interpretation. Its viability depends on demonstrating a phenomenon beyond classical linear filtering and scheduling.

### Third — B3

This offers an unusually sharp equal-total-bit feedback comparison. Pursue it if preliminary tests show that real neural latent distributions support complementary representations beyond explicit parity constructions.

## Final scientific guardrail

All three analytical examples demonstrate that **channel conditions can force optimal representation decisions to reverse**. None establishes that a neural implementation beats an unrestricted optimal classical rate-distortion solution.

That distinction should govern the next round. The strongest research contribution would be identifying where the analytically predicted inversion persists in realistic learned representations, determining which source statistics control its boundary, and demonstrating that existing practical classical baselines fail to capture that boundary.