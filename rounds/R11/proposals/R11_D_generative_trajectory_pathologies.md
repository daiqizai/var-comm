# Round 11 — Panel D
## Generative decoding trajectory, guidance and sampling pathologies

I found three analytically tractable counterexamples with different underlying mechanisms. All three were checked in Python in memory, including classical controls and proper-scoring metrics.

| Proposal | Intuition overturned | Verified counterexample | Primary mechanism |
|---|---|---|---|
| **D11.1** | More accurate integration improves reconstruction | 3 steps outperform 16 steps and the exact ODE | Noncommuting solver errors compensate for corrupted conditioning |
| **D11.2** | Commit the most confident tokens first | Confidence-first becomes strictly inferior above an 18.502% crossover probability | Higher-order dependencies invisible to marginal confidence |
| **D11.3** | More posterior-corrector iterations improve factuality | Latent KL decreases monotonically while relational decisions become systematically wrong | Unequal relaxation of hidden correlations |

**Evidence status.** These are constructive mathematical counterexamples with numerical verification. The corresponding experiments on trained generative receivers are proposed Layer 2 validations. I have not run those dataset experiments or established literature-level novelty.

An important distinction throughout is that exact Bayesian decoding can outperform an imperfect generative receiver. The relevant anti-fragility test is whether static Bayesian fusion, smoothing or calibration reproduces the **specific trajectory-dependent anomaly**, including its discriminating intervention.

---

# D11.1 — When solver accuracy destroys geometry

### 1. Title & overturned generative intuition

**The Beneficial Lie-Bracket Error — Finite-Step Flow Decoding Under Erased Coordinate Headers**

> Intuition overturned: Reducing ODE integration error should improve factual reconstruction when the conditioning information is held fixed.

A generative flow can converge increasingly accurately to the wrong conditional transport. More surprisingly, the numerical error of a particular splitting order can partially compensate for that mistake, creating a predictable finite optimum.

This is my strongest recommendation for a solver-focused paper.

### 2. Quantitative phenomenon & Python-verified prediction

#### Layer 1 — Exact conditional flow

Let the source geometry be

\[
S\sim\mathcal N(0,I_3),\qquad F=\mathbf1[S_3>0].
\]

The factual target is which side of a specified geometric plane the object occupies.

An equiprobable coordinate header \(H\in\{A,B\}\) determines the transmitted coordinate system,

\[
R=U_H S+\sigma\epsilon,\qquad \epsilon\sim\mathcal N(0,I_3).
\]

The header is independently erased with probability \(e\). An erased header defaults to \(A\).

Define \(J_x,J_y\) as unit rotation generators and \(a=\pi/2\). Choose the two coordinate frames such that

\[
A=e^{a(J_x+J_y)}e_3,\qquad B=-e_2.
\]

The exact posterior for a known header has mean \(U_H^\top R/(1+\sigma^2)\) and isotropic covariance.

A conditional rotational flow implements this transport. For the default frame, use an \(N\)-step Lie–Trotter splitting. Its effective factual readout direction is

\[
v_N=
\left[
e^{aJ_y/N}e^{aJ_x/N}
\right]^Ne_3.
\]

The alternative header uses its exact single-axis rotation.

Crucially,

\[
\|v_N\|=1
\]

for every \(N\). The received channel Fisher information is \(\sigma^{-2}I\), and every projected channel noise variance is identical. There is no guidance-strength or evidence-amplitude tradeoff.

#### Exact error law

Set

\[
\rho=\frac{1}{1+\sigma^2},\qquad
L(c)=\frac{\arccos(\rho c)}{\pi}.
\]

The sign disagreement probability between a posterior sample and the ground truth follows directly from the Gaussian orthant formula:

\[
\boxed{
\mathcal R_N(e)=
\frac12\left[
L(v_N^\top A)
+eL(v_N^\top B)
+(1-e)L(1)
\right].
}
\]

The corresponding Brier risk of the receiver's predictive sign probability is

\[
\boxed{\mathcal B_N=\mathcal R_N-\frac12L(1).}
\]

Thus both metrics have exactly the same finite-step optimum.

#### Exact channel-dependent threshold

Write \(a_N=L(v_N^\top A)\) and \(b_N=L(v_N^\top B)\). The crossover between adjacent step counts is

\[
e_{N,N+1}=
\frac{a_N-a_{N+1}}{b_{N+1}-b_N}.
\]

At \(\sigma^2=0.25\), corresponding to a linear signal-to-noise ratio of four, Python gives

\[
\boxed{
0.5177058<e<0.7328586
\quad\Longrightarrow\quad N^\star=3.
}
\]

I checked all integer competitors through \(N=128\), then bounded the remaining tail using the orthogonal splitting-error bound

\[
\|v_N-A\|\leq\frac{a^2}{2N}.
\]

Because the risks are affine in \(e\), checking both interval endpoints establishes the result throughout the interval.

#### Python results at \(e=0.6\)

| Steps \(N\) | Sample factual error ↓ | Brier ↓ | Reverse-order factual error ↓ |
|---:|---:|---:|---:|
| 1 | 27.811% | 0.17569 | 36.666% |
| 2 | 24.167% | 0.13925 | 29.422% |
| **3** | **23.969%** | **0.13727** | 27.529% |
| 4 | 24.032% | 0.13790 | 26.714% |
| 8 | 24.331% | 0.14089 | 25.678% |
| 16 | 24.574% | 0.14332 | 25.248% |
| Exact | 24.880% | 0.14638 | 24.880% |

An independent paired simulation of 100,000 examples reproduced the effect, with 24.102% error at three steps and 24.995% for the exact transport.

**The particularly valuable signature is the solver-order interaction.** Increasing \(N\) from three to eight hurts in one splitting order and helps in the reverse order.

The mechanism follows from the Baker–Campbell–Hausdorff expansion,

\[
\log U_N
=
a(J_x+J_y)
+\frac{a^2}{2N}[J_y,J_x]
+O(N^{-2}).
\]

Reversing the splitting order reverses the leading commutator error.

### 3. Two competing explanations

**H1 — Numerical transport compensation.**

The signed commutator error rotates the inferred geometry toward the alternative coordinate frame. Its benefit depends on the erased-header probability.

**H2 — Ordinary regularization or confidence attenuation.**

Fewer steps merely reduce effective conditioning strength, suppressing overconfident hallucination.

H2 predicts that equivalent confidence adjustment should recover the phenomenon and gives no intrinsic reason for the splitting-order reversal.

### 4. Decisive discriminating intervention

#### Layer 2 — Learned conditional flow

Train a conditional 3D flow receiver with separately computable geometry and conditioning vector-field components.

Compare:

- Geometry-first versus conditioning-first splitting.
- Symmetric Strang splitting.
- A high-accuracy reference integration.
- A static, channel-calibrated posterior decoder.

For the causal comparison, hold the number of vector-field evaluations fixed between the two splitting orders. Use identical packets, initial noise, erasure masks and channel realizations.

Match the integrated conditional score norm and projected likelihood variance. Measure the signed local commutator using vector-Jacobian products.

**Prediction:** the sign of the factual advantage should follow the measured commutator's projection onto the alternative-frame displacement. Symmetric splitting should substantially suppress the leading effect.

### 5. Cheapest counterexample / killer classical baseline

The most important control is an information-matched geometric witness.

Construct two received vectors differing only along

\[
w\propto A\times B.
\]

Both candidate-header likelihoods remain identical because \(w\) is orthogonal to both header directions.

Python produced the following pair:

| Quantity | Receipt 1 | Receipt 2 |
|---|---:|---:|
| Candidate \(A\) sign probability | 0.53209 | 0.53209 |
| Candidate \(B\) sign probability | 0.52852 | 0.52852 |
| Three-step flow probability | **0.45358** | **0.60887** |

I evaluated 924 paired classical-control outputs, covering Gaussian smoothing, repeated MBO thresholding, temperature scaling and affine-logistic compatibility fusion. Their maximum paired difference was **zero**.

Exact Bayesian header marginalization likewise gives identical predictions for these receipts. Its overall Brier risk is 0.12440, better than the approximate flow, demonstrating the cost of header misspecification.

**Kill criterion:** reject the proposed mechanism if reversing the order fails to reverse the relevant numerical sensitivity, or if calibrated static fusion reproduces the orthogonal-direction witness and channel-dependent optimum without accessing the intermediate transport.

A freely fitted three-dimensional linear readout could reproduce an individual solver endpoint. It is therefore essential to test the predicted \(1/N\) behavior and order reversal jointly.

### 6. Ideal public dataset, independent unit & metric

**Dataset:** [KITTI Tracking Benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php). Its annotations originate from 3D bounding-box tracklets in point clouds.

- **Independent unit:** driving sequence, with object tracks nested inside the sequence.
- **Semantic payload:** object-center geometry and a separately protected coordinate-frame header.
- **Discrete metrics:** wrong side of road plane, incorrect depth ordering, incorrect occupancy of a specified spatial half-space.
- **Graded metrics:** signed-distance error, factual Brier score and predictive geometric negative log-likelihood.
- **Statistical test:** paired sequence-level bootstrap of the solver-order-by-erasure interaction.

---

# D11.2 — When the most confident tokens should be decoded last

### 1. Title & overturned generative intuition

**Confidence Inversion Through Higher-Order Posterior Dependencies in Masked Semantic Decoding**

> Intuition overturned: If token probabilities are perfectly calibrated, committing the highest-confidence tokens first should minimize downstream factual errors.

The counterexample uses exact token probabilities. It does not require a poorly trained confidence estimator.

### 2. Quantitative phenomenon & Python-verified prediction

#### Layer 1 — Four-token structured receiver

Let \(X=(A,B,C,D)\) represent four verifiable binary attributes or occupancy indicators.

Construct two conditional distributions \(P,Q\), with entries ordered lexicographically from \(0000\) to \(1111\):

\[
41P=
(0,0,4,0,0,4,0,5,0,0,0,9,6,6,6,1)
\]

\[
41Q=
(0,0,0,4,4,0,0,5,0,0,4,5,2,10,6,1).
\]

The construction has an important property:

\[
P(X_i)=Q(X_i),\qquad
P(X_i,X_j)=Q(X_i,X_j)
\]

for every token and token pair.

I verified these identities numerically.

All four token marginals are therefore fixed at

\[
\left(\frac{28}{41},\frac{28}{41},
\frac{25}{41},\frac{25}{41}\right).
\]

Tokens \(A,B\) are always more confident than \(C,D\).

The source transmits three independent, equiprobable context bits. Their parity selects distribution \(P\) or \(Q\). Each bit passes through an independent binary symmetric channel with crossover probability \(\epsilon\).

Given the received bits, the exact posterior is

\[
P_t=(1-t)P+tQ,
\]

where

\[
t=
\frac{1\pm(1-2\epsilon)^3}{2}.
\]

All schedules receive exactly the same three bits, with identical per-bit likelihood magnitude

\[
\left|\ell\right|=\log\frac{1-\epsilon}{\epsilon}.
\]

#### Two decoding passes

Both receivers make two model evaluations and commit two tokens per pass.

- **Confidence-first:** commit \(A,B\), then infer \(C,D\).
- **Anti-confidence:** commit \(C,D\), then infer \(A,B\).

The second-pass probabilities are exact conditionals of \(P_t\).

For confidence-first,

\[
P_t(C=1\mid AB=11)=\frac7{19},
\]

\[
P_t(D=1\mid AB=11)=\frac{7+4t}{19}.
\]

For anti-confidence,

\[
P_t(A=1\mid CD=11)=\frac{10-4t}{15},
\]

\[
P_t(B=1\mid CD=11)=\frac6{15}.
\]

Consequently:

| Posterior region | Confidence-first output | Anti-confidence output |
|---|---|---|
| \(t<5/8\) | 1100 | 1011 |
| \(t>5/8\) | 1101 | 0011 |

The channel crossover is therefore exactly

\[
\boxed{
\epsilon^\star=
\frac{1-4^{-1/3}}2
=0.1850197375.
}
\]

Above this threshold, both received-parity cases enter the same low-\(t\) decoding region.

#### Python verification by exhaustive enumeration

I enumerated all eight transmitted contexts, all eight received contexts and all sixteen possible ground-truth tuples.

| Bit crossover | Confidence-first tuple error ↓ | Anti-confidence tuple error ↓ | Preferred schedule |
|---:|---:|---:|---|
| 0.000 | **80.488%** | 84.146% | Confidence |
| 0.100 | **82.868%** | 86.527% | Confidence |
| 0.185 | **84.146%** | 87.805% | Confidence |
| 0.186 | 90.244% | **82.927%** | Anti-confidence |
| 0.200 | 90.244% | **82.927%** | Anti-confidence |
| 0.400 | 90.244% | **82.927%** | Anti-confidence |

At \(\epsilon=0.2\):

| Metric | Confidence-first | Anti-confidence |
|---|---:|---:|
| Exact tuple error ↓ | 0.90244 | **0.82927** |
| Per-token Hamming error ↓ | 0.46341 | **0.44512** |
| Squared object-count error ↓ | 0.82927 | **0.65854** |
| Marginal token Brier ↓ | **0.24656** | 0.25306 |

The count error falls by **20.6%**, despite perfectly unchanged first-pass confidence.

There is also a scientifically useful disagreement between proper marginal scoring and structured accuracy. Confidence-first retains a better marginal Brier score, calculated from each token's probability at its prediction pass. Its committed layout is nevertheless worse.

That disagreement prevents the proposal from being reduced to a simple claim about confidence calibration.

### 3. Two competing explanations

**H1 — Endogenous conditioning bias.**

The first committed tokens become artificial observations in the second pass. Higher-order dependencies determine whether these artificial observations steer generation into a likely or unlikely joint configuration.

**H2 — Confidence miscalibration or ordinary pairwise error correlation.**

The original confidence ranking is incorrect because the channel distorts token probabilities, or because pairwise redundancy has been overlooked.

H2 is directly challenged by the identical singleton and pairwise posterior distributions across the two regimes.

### 4. Decisive discriminating intervention

#### Layer 2 — MaskGIT or discrete-diffusion receiver

Construct structured semantic packets containing four related scene attributes and a noisy context code.

Compare:

1. Highest-confidence-first.
2. Lowest-confidence-first.
3. Random order.
4. A schedule selected using estimated higher-order conditional influence.

Use two passes throughout, with exactly two committed tokens per pass, the same masked-token backbone and identical packet realizations.

The decisive test is to intervene on the higher-order dependency while preserving all singleton and pairwise statistics. This can be implemented through controlled resampling of a scene-graph training distribution.

Also perform a teacher-forcing intervention that replaces the initial predicted commitments with their actual ground-truth values.

**Prediction:** the confidence inversion should weaken when false commitments are removed and should change sign across the higher-order dependency regimes, despite unchanged first-pass calibration.

### 5. Cheapest counterexample / killer classical baseline

The Python controls establish three separations.

**Gaussian smoothing and MBO.** All first-pass probabilities exceed 0.5. Nonnegative Gaussian smoothing and repeated majority thresholding return \(1111\), whose exact tuple error is \(40/41=97.56\%\).

**Temperature and logistic calibration.** Positive temperature scaling preserves the confidence ranking. A gate using singleton and pairwise posterior statistics receives identical features in both regimes.

I also checked the three-bit parity construction against the complete degree-two feature basis of the received context. The schedule preference below the crossover is orthogonal to every constant, singleton and pairwise Boolean feature. An affine-logistic classifier on those features cannot perfectly recover the required schedule.

**Exact Bayesian fusion.** Direct joint MAP depends on the largest of the sixteen posterior entries. Its interior configuration crossover occurs at \(t=3/8\), whereas the iterative commitment crossover occurs at \(t=5/8\).

At \(\epsilon=0.2\), exact joint MAP achieves 80.488% tuple error. It beats both iterative schedules, while exhibiting a different conditional decision boundary.

**Kill criterion:** reject the higher-order mechanism if a calibrated pairwise gate recovers the context-dependent schedule preference, or if the inversion survives unchanged after removing the influence of first-pass commitments.

A gate explicitly supplied with three-way parity information could learn the intervention. That is a legitimate higher-order competitor and should be included in the eventual paper.

### 6. Ideal public dataset, independent unit & metric

**Dataset:** [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/), including its scene graphs and executable functional programs. Its official release provides object locations, attributes and relationships.

- **Independent unit:** underlying scene, keeping all questions and corrupted realizations from one scene together.
- **Semantic payload:** four binary attributes, such as occupancy of four spatial regions, with a separately transmitted context code.
- **Discrete metrics:** exact graph-tuple correctness, executable query accuracy, count correctness and relation consistency.
- **Graded metrics:** squared count error, token Brier, joint predictive Brier and conditional log loss.
- **Critical diagnostic:** preserve one- and two-token calibration while changing third- and fourth-order dependencies.

The synthetic distributions above should first be embedded in a controlled scene generator. Natural CLEVR frequencies need not obey the constructed probability identities.

---

# D11.3 — When posterior correction makes relations less truthful

### 1. Title & overturned generative intuition

**A Relational Hallucination Window During Monotone Posterior Convergence**

> Intuition overturned: An exact-score diffusion corrector that monotonically reduces divergence to the true posterior should progressively improve factual reconstruction.

This counterexample is particularly clean because the posterior is known, the corrector is exact, and every visible one-coordinate marginal is correct throughout the trajectory.

### 2. Quantitative phenomenon & Python-verified prediction

#### Layer 1 — Exact-score Langevin correction

Consider two physical coordinates \(U,V\) with a channel-conditioned posterior

\[
U,V\overset{\text{ind}}{\sim}\mathcal N(m,1).
\]

Here \(m\) is the received evidence expressed in posterior standard-deviation units. The factual target is

\[
F=\mathbf1[UV>0],
\]

meaning that both landmarks lie on the same side of a specified axis.

Under independent Gaussian channel observations, this corresponds to an equal-standardized-evidence slice of the posterior. The anomaly persists in an open neighborhood of this slice.

The correct posterior probability is

\[
p(m)=\Phi(m)^2+\Phi(-m)^2.
\]

Construct a four-dimensional latent receiver with target residual distribution \(\mathcal N(0,I_4)\) and visible coordinates

\[
U=m+\frac{Z_1+Z_3}{\sqrt2},
\qquad
V=m+\frac{Z_2+Z_4}{\sqrt2}.
\]

The warm-start generator has unit latent variances and only two nonzero correlations,

\[
\operatorname{Cov}(Z_1,Z_2)=d,\qquad
\operatorname{Cov}(Z_3,Z_4)=-d.
\]

Initially, these correlations cancel in the visible geometry.

Apply the exact preconditioned Ornstein–Uhlenbeck corrector

\[
dZ_i=-\frac{\lambda_i}{2}Z_i\,dt+
\sqrt{\lambda_i}\,dW_i
\]

with relaxation rates

\[
(\lambda_1,\lambda_2,\lambda_3,\lambda_4)=(8,8,1,1).
\]

Every coordinate remains correctly standardized. The visible correlation, however, becomes

\[
\boxed{
r(t)=\frac d2(e^{-8t}-e^{-t}).
}
\]

The two hidden correlations temporarily stop cancelling.

#### Posterior divergence improves monotonically

The full latent KL divergence is

\[
D_{\mathrm{KL}}(t)=
-\frac12\log\left[
(1-d^2e^{-16t})(1-d^2e^{-2t})
\right].
\]

Its derivative is strictly negative.

Meanwhile the receiver's same-side probability is

\[
q(m,r)=p(m)+
\frac1\pi\int_0^{\arcsin r}
\exp\left[-\frac{m^2}{1+\sin u}\right]du.
\]

Since \(q\) increases strictly with \(r\), the worst relational probability occurs at

\[
\boxed{
t^\star=\frac{\log8}{7}=0.2970631.
}
\]

For \(d=0.9\),

\[
r(t^\star)=-0.2925551.
\]

Solving \(q(m,r(t^\star))=0.5\) gives the channel-evidence boundary

\[
\boxed{m_c=0.49144097.}
\]

For \(0<m<m_c\), exact posterior correction creates an interval in which the modal relational prediction is wrong relative to the Bayes decision.

#### Python results at \(m=0.3\)

The ground-truth conditional probability is \(p=0.5278062\).

| Correction time | Latent KL ↓ | Predicted same-side probability | Modal relation error ↓ | Brier ↓ |
|---:|---:|---:|---:|---:|
| 0 | 1.66073 | 0.52781 | **47.219%** | **0.24923** |
| 0.02 | 1.19666 | 0.51108 | 47.219% | 0.24951 |
| 0.04 | 0.96714 | 0.49719 | **52.781%** | 0.25016 |
| 0.10 | 0.63338 | 0.46839 | 52.781% | 0.25276 |
| **0.29706** | **0.29985** | **0.44285** | **52.781%** | **0.25644** |
| 1.50 | 0.02058 | 0.49869 | 52.781% | 0.25007 |
| 2.00 | 0.00747 | 0.51013 | 47.219% | 0.24954 |
| Converged | 0 | 0.52781 | 47.219% | 0.24923 |

The exact hallucination window is

\[
\boxed{0.0356392<t<1.5461641.}
\]

For an exact transition increment of \(0.02\), this corresponds to **corrector steps 2 through 77**.

The effect also survives direct sampling evaluation. The probability that a sampled relation disagrees with ground truth rises from 0.49845 to 0.50318 at \(t^\star\).

An independent simulation using 180,000 paired Gaussian draws verified the analytical relational probabilities.

### 3. Two competing explanations

**H1 — Hidden correlation cancellation failure.**

Different latent relaxation times temporarily expose a correlation that is invisible in the initial and converged output marginals. Relational errors arise from the evolving joint distribution.

**H2 — Ordinary oversmoothing or marginal overconfidence.**

The corrector weakens individual coordinate evidence or changes its calibration.

H2 cannot explain this construction because both visible distributions remain exactly \(\mathcal N(m,1)\) throughout.

### 4. Decisive discriminating intervention

Use the same preconditioner eigenvalues, correction duration, channel evidence, Gaussian draws and total compute. Change only which coordinates receive which relaxation rates.

| Rate assignment | Analytical \(q(t^\star)\) | Paired Python simulation |
|---|---:|---:|
| Fast positive-correlation pair, \((8,8,1,1)\) | 0.44285 | 0.44317 |
| Fast negative-correlation pair, \((1,1,8,8)\) | 0.61515 | 0.61402 |
| Balanced pairing, \((8,1,8,1)\) | 0.52781 | 0.52727 |

The first two assignments have identical full latent KL at every time because their covariance eigenvalues are the same.

Yet their predicted relation probabilities differ by **17.23 percentage points**.

The balanced pairing preserves cancellation exactly,

\[
r_{\mathrm{balanced}}(t)=0.
\]

#### Layer 2 — Learned diffusion receiver

Estimate latent relaxation modes from a trained receiver's local corrector dynamics. Identify groups whose residual correlations contribute with opposite signs to a geometric relationship.

Compare the original preconditioner with a permutation that balances the relaxation rates across those groups.

The practical intervention requires no extra channel bits, no additional score evaluations and no external factual verifier at decoding time.

### 5. Cheapest counterexample / killer classical baseline

**Gaussian smoothing.** For two independent standardized coordinates, a positive symmetric Gaussian mixing kernel with weights \(k,l\) induces correlation

\[
r_{\mathrm{smooth}}=\frac{2kl}{k^2+l^2}\geq0.
\]

After matching the marginal variances, it cannot generate the required negative-correlation excursion.

Python verified this over six smoothing widths.

**MBO thresholding.** I exhaustively enumerated all four input sign configurations and tested repeated two-cell threshold dynamics. The corresponding same-side probability remained 0.5278062 for the tested widths and iteration counts.

**Temperature scaling and logistic gates.** The marginal logits are constant throughout the three interventions. A fixed compatibility function of those logits therefore gives identical outputs. Positive temperature scaling of the pathological relational forecast also preserves its incorrect side of 0.5.

**Exact Bayesian fusion.** Explicit enumeration gives 0.5278062 at every correction duration. It has no transient hallucination window.

I additionally perturbed the initial opposing correlation magnitudes from \((0.9,0.9)\) to \((0.85,0.95)\) and \((0.95,0.85)\). Both still crossed the decision boundary during correction.

**Kill criterion:** reject the mechanism if rate reassignment leaves the relation error unchanged after matching marginal evidence, or if ordinary positive-kernel smoothing reproduces the negative-correlation excursion.

An explicitly covariance-aware classical dynamical model can reproduce this linear example. That is a valuable mechanistic baseline. The proposed research contribution would be demonstrating that analogous cancellation failures occur in learned nonlinear generative receivers.

### 6. Ideal public dataset, independent unit & metric

**Dataset:** [COCO Keypoints](https://cocodataset.org/#keypoints-2017).

- **Independent unit:** image, clustering people and repeated corruptions within the image.
- **Semantic payload:** quantized keypoint coordinates and noisy or erased joint-specific conditioning.
- **Discrete targets:** both wrists on the same side of the nose, crossed versus uncrossed arms, relative wrist ordering and limb-side consistency.
- **Continuous metrics:** signed landmark displacement, geometric relation margin and standardized coordinate likelihood.
- **Proper metrics:** relation Brier score, relation log loss and joint predictive energy score.
- **Key diagnostic:** track relational risk against marginal calibration and latent convergence separately.

---

# Cross-proposal anti-fragility audit

| Requirement | D11.1 | D11.2 | D11.3 |
|---|---|---|---|
| Exact verifiable fact | Plane-side sign | Four-token layout | Same-side relation |
| Evidence matched | Orthogonal transport, fixed Fisher information | Identical channel LLRs and token marginals | Identical standardized coordinate distributions |
| Analytical boundary | Erasure interval for optimal \(N\) | \(\epsilon^\star=0.18502\) | \(m_c=0.49144\) and finite time window |
| Equal-compute intervention | Reverse splitting order | Reverse commitment order | Permute relaxation rates |
| Gaussian/MBO controls checked | Yes | Yes | Yes |
| Logistic/temperature controls checked | Yes | Yes | Yes |
| Exact Bayesian control checked | Yes | Yes | Yes |
| Graded metric checked | Brier | Count MSE and Brier | Brier and latent KL |
| Numerical verification | Analytical and 100,000 paired draws | Exact enumeration | Quadrature and 180,000 paired draws |

## Recommended research priority

| Rank | Proposal | Why prioritize it |
|---:|---|---|
| **1** | **D11.3 — Relational hallucination window** | Exact-score dynamics, monotone latent KL improvement, correct visible marginals and an equal-compute repair create an unusually clean causal test. |
| **2** | **D11.1 — Beneficial splitting error** | Provides an explicit finite-NFE optimum and a signed solver-order prediction that generic regularization struggles to explain. |
| **3** | **D11.2 — Confidence inversion** | Offers a practical masked-decoding intervention and a sharp channel threshold. Its main challenge is establishing that higher-order dependencies of sufficient strength occur naturally. |

**My choice for the flagship Round 11 direction is D11.3.** Its central claim is especially difficult to dismiss as a unit artifact or calibration failure. A receiver can move monotonically closer to its correct latent posterior, preserve every individual visible marginal exactly, and still pass through a predictable interval of increased relational hallucination. The equal-compute rate-permutation experiment gives that claim a direct falsification test.