# R14-REV — Independent Adversarial Review

## Executive decision

**Advance Blind-1, Blind-2, and Blind-7 to Phase-4 DEV screening.** Each has a sufficiently clean intervention, a serious competing explanation, and an experiment capable of producing a scientifically informative negative result.

| Candidate | Clarity /10 | Novelty /10 | Identification /10 | Feasibility /10 | Total /40 | Verdict | Principal threat |
|---|---:|---:|---:|---:|---:|---|---|
| **Blind-1** | 9 | 8 | 7 | 8 | **32** | **ADVANCE** | Direct entropy-coded relay-equivalent history |
| **Blind-2** | 9 | 7 | 7 | 9 | **32** | **ADVANCE** | Calibrated history-blind-at-A optimal stopping |
| Blind-3 | 8 | 7 | 5 | 4 | **24** | **DEFER** | Neural VQ + RS(8,6) |
| Blind-4 | 9 | 5 | 4 | 10 | **28** | **KILL** | Transported second-order BCH |
| Blind-5 | 9 | 5 | 5 | 9 | **28** | **DEFER** | Calibrated neutral-zone controller |
| Blind-6 | 7 | 6 | 5 | 4 | **22** | **DEFER** | Preview-predictive residual VQ |
| **Blind-7** | 8 | 6 | 7 | 9 | **30** | **ADVANCE** | Descriptor-free unequal-protection waveform codec |

### Most consequential findings

- **Blind-2 contains a false general inequality.** I constructed a counterexample with genuinely more informative full observations and Bayes-optimal classifiers. The underlying experimental question survives.
- **Blind-4's proposed advantage is exceptionally vulnerable.** In an independent synthetic experiment, second-order BCH reproduced the exact quantized residual in 2,999 of 3,000 packets.
- **Blind-3 and Blind-6 have mathematically valid results whose relevance to end-to-end communication remains unestablished.**
- **Blind-5's worked reversal is correct**, but the empirical universal-model saving exceeds its proposed kill threshold by only 0.00009.
- **Blind-7's projection theorem is correct**, including deficient-rank cases. Its Bayes caveat substantially limits the permissible interpretation of a positive result.

**Review boundary.** I used only the supplied dossier and independent, read-only, in-memory Python calculations. I did not inspect datasets, checkpoints, other workspace materials, or external literature. Consequently, novelty scores are conditional on the supplied prior-art descriptions. Claims of exhaustive 2022–2026 novelty and all author pilot measurements remain independently unverified.

---

# 1. Blind-1 — Preisach-memory-aware compression

**Score: 32/40 · ADVANCE**

## Mathematical audit

### The suffix identity is exact

Fix the reconstructed suffix after sample \(b\). Let \(f_t\in\{0,1,\varnothing\}\) denote its forced relay state or hold instruction.

Two executions starting from terminal states 1 and 0 remain different until the first forcing instruction \(\tau_r\). Before that instruction, their per-sample loss difference is

\[
\mathbf 1\{1\ne y_{rt}\}-\mathbf 1\{0\ne y_{rt}\}
=1-2y_{rt}.
\]

From \(\tau_r\) onward, their states coincide. Therefore

\[
\boxed{C_r(1)-C_r(0)=
\sum_{t=b+1}^{\tau_r-1}(1-2y_{rt})}.
\]

I exhaustively verified **55,987** combinations of suffix instructions and binary reference outputs of lengths zero through six. All passed.

Necessary qualifications:

- If no reset occurs, set \(\tau_r=T+1\).
- An immediate reset gives zero suffix difference.
- The identity requires a fixed reconstructed suffix. Simultaneously changing later codewords invalidates cached suffix costs.
- Independent episodes require independent relay initialization.
- A forward sweep is exact for each coordinate with the remaining suffix frozen. It has no global-optimality guarantee.

The signed sum also exposes an important subtlety. Long survival alone does not imply high importance. Opposing reference states can cancel.

### Bit accounting

\[
\binom{32}{2}=496,\qquad
496(2048)=1,015,808.
\]

There are 256 eight-sample vectors. The proposed codebook sizes require exactly:

| Codewords | Bits/vector | Total bits | Bytes |
|---:|---:|---:|---:|
| 16 | 4 | 1,024 | 128 |
| 256 | 8 | 2,048 | 256 |
| 4,096 | 12 | 3,072 | 384 |

This assumes frozen shared codebooks and synchronization, with no additional per-episode signaling.

### Can direct threshold ranks destroy the method?

**Yes. This is an empirical question that must be settled first.**

The uncompressed alphabet bound is

\[
2048\log_2 33=10,330.919\text{ bits}.
\]

Naive six-bit symbols require 12,288 bits. Neither quantity establishes the achievable predictive code length.

Consider a simple rank-increment model with probabilities \(1-p,p/2,p/2\) for no change, upward change, and downward change. Its entropy rate is

\[
H_\Delta=h_2(p)+p.
\]

Allowing two six-bit initial ranks for two episodes gives:

| Rank-change probability | Entropy, bits/sample | Ideal total bits |
|---:|---:|---:|
| 0.200 | 0.9219 | 1,898.3 |
| 0.225 | 0.9942 | 2,046.1 |
| 0.230 | 1.0080 | 2,074.4 |
| 0.300 | 1.1813 | 2,428.9 |

At \(p=0.225\), almost no room remains for arithmetic termination or model signaling. Larger rank jumps increase entropy. Conversely, temporal context and periodic gait can reduce it.

Smooth accelerometry by itself establishes neither possibility. The threshold placement, sampling noise, signal choice, and motion regime determine the result.

There is an even stronger baseline. Given the current relay state vector, several distinct input ranks can induce identical next-state vectors. Coding those **equivalent transitions** can require fewer bits than coding exact ranks.

Threshold equality conventions must also be fixed. With inclusive upper and lower switching rules, exact threshold values may require special treatment beyond a naive 33-interval representation.

## Deadliest baseline

**Context-adaptive arithmetic coding of relay-equivalent rank transitions, with a hard-budget lossy fallback.**

Generic cached exact replay is another critical comparator. If it evaluates precisely the same objective, agreement with the proposed encoder is expected. That establishes an algorithmic implementation contribution, not a new distortion principle.

## Hidden flaws and discriminating test

- The scalar accelerometer observable and threshold construction are unspecified.
- The protocol presumes the encoder has already observed the entire future segment. This is archival or delayed telemetry.
- Matching relays simultaneously on width, state, and transition frequency may create singleton permutation strata.
- At 256 B, exhaustive scoring involves \(256^2(496)=32,505,856\) candidate-relay evaluations per source unit. The 384 B case reaches 520,093,696. Vectorization and cached transitions are essential.

**Judgment.** A credible transfer of finite-state memory into rate-distortion optimization, with a meaningful possibility of being completely defeated by direct coding. That possibility strengthens the case for a tightly controlled screen.

---

# 2. Blind-2 — Higher-order channel dependence and reservation

**Score: 32/40 · ADVANCE, with mandatory theorem correction**

## Mathematical audit

### All claimed pairwise invariants hold

The complete support, with probability \(1/4\) per row, is:

| \(H\) | \(S_B\) | \(S_C\), Law + | \(S_C\), Law − |
|---:|---:|---:|---:|
| 0 | 0 | 1 | 0 |
| 0 | 1 | 0 | 1 |
| 1 | 0 | 0 | 1 |
| 1 | 1 | 1 | 0 |

Independent enumeration confirms that every pair among \((H,S_B,S_C)\) has all four binary outcomes with probability \(1/4\).

Consequently,

\[
P(H=1)=P(S_B=1)=P(S_C=1)=\tfrac12,
\]

\[
P(S_B=S_C)=\tfrac12,\qquad
\operatorname{Corr}(H,S_B)
=\operatorname{Corr}(H,S_C)
=\operatorname{Corr}(S_B,S_C)=0.
\]

The conditional individual success probabilities given \(H\) are also \(1/2\).

The mutually exclusive triple relations are

\[
H\oplus S_B\oplus S_C=
\begin{cases}
1 & \text{Law +},\\
0 & \text{Law −}.
\end{cases}
\]

The dossier's phrase “every single marginal ... is identically zero” is incorrect. The Bernoulli means are \(1/2\). Their centered means and pairwise correlations vanish.

Expected successfully delivered future full-packet bytes equal \(160(0.5+0.5)=160\). Guaranteed partial prefixes require separate accounting if they consume additional wire resources.

### The Bellman equations are correct

At C, the expected value of preserving review capacity is

\[
m_j=\mathbb E[(D_C)_+\mid S_C=j].
\]

At B, a receiver knowing the applicable law, history, and B's success bit also knows C's future success bit. Its expected capacity value is

\[
M_{ij}=\mathbb E[\max(D_B^{(i)},m_j)].
\]

The same/opposite thresholds follow exactly as stated, assuming independent request content, constant review cost, and no competing downstream effects.

### The claimed general inequality is false

Let \(F_i\) be the CDF of \(D_B^{(i)}\). For \(m_0\ge m_1\),

\[
\boxed{
V_{\rm opposite}-V_{\rm same}
=\frac12\int_{m_1}^{m_0}[F_1(t)-F_0(t)]\,dt
}.
\]

First-order stochastic dominance of failure-state review value over success-state review value is sufficient. A smaller average full-text error alone is insufficient.

**Independent counterexample.** Take B and C identically distributed, with review cost 0.10.

| Observation | Bayes error distribution | Review-value distribution |
|---|---|---|
| Prefix | \(0.10\) with 0.6, \(0.50\) with 0.4 | \(0\) with 0.6, \(0.40\) with 0.4 |
| Full | \(0\) with 0.4, \(0.30\) with 0.6 | \(-0.10\) with 0.4, \(0.20\) with 0.6 |

This is a valid information refinement. A binary prefix posterior of 0.10 can split into posteriors 0 and 0.30 with probabilities \(2/3\) and \(1/3\). A posterior of 0.50 can split equally into 0.30 and 0.70.

Full information improves average Bayes error from 0.26 to 0.18. Nevertheless,

\[
m_0=0.16,\qquad m_1=0.12,
\]

\[
M=
\begin{pmatrix}
0.256&0.232\\
0.184&0.168
\end{pmatrix},
\]

giving

\[
V_{\rm same}=0.212,\qquad
V_{\rm opposite}=0.208.
\]

The proposed direction reverses by **−0.004**.

The correct scientific claim concerns dependence-sensitive reservation, allowing either direction. The direction must be predicted from the estimated distributions before evaluation.

### Is the −0.0011 universal-model result fatal?

No. It is a serious warning about realized value.

For a correctly specified Bayes controller, the value of revealing \(H\) before A instead of immediately afterward is

\[
\Delta(d)=
\tfrac12\max(d,V_0)+\tfrac12\max(d,V_1)
-\max\left(d,\frac{V_0+V_1}{2}\right)\ge0.
\]

This is Jensen's inequality. It also implies

\[
0\le\Delta(d)\le |V_1-V_0|/4.
\]

Large reversal percentages can coexist with negligible expected benefit when decisions lie near the thresholds.

The negative realized pilot result is compatible with calibration error, finite evaluation samples, misspecified conditional risk, or unfavorable request pairing. It directly challenges practical usefulness.

The prototype's reported savings are 0.0214 and 0.0341 against its two baselines. These cannot be transferred to the stronger universal classifier.

## Deadliest baseline

**The identical calibrated universal classifier with exact dynamic programming, withholding history only for A and revealing it immediately afterward.**

A permanently history-blind comparator confounds first-action reservation with later-stage channel prediction.

## Hidden flaws and discriminating test

- Reversing the XOR law simply swaps the roles of the two history values. Averaging indiscriminately over \(H\) can conceal the entire intervention.
- Uncalibrated top-class confidence is insufficient for the decision theorem.
- Rotated triples share utterances. Treating rotations as independent replicates produces invalid uncertainty estimates.
- The receiver must know the channel law. Learning the law is a separate problem.

**Judgment.** The universal ordering theorem fails, but the higher-order-dependence question is unusually clean and computationally inexpensive. Advance the corrected claim.

---

# 3. Blind-3 — Source-adaptive packet ordering

**Score: 24/40 · DEFER**

## Mathematical audit

The wire calculation is correct:

\[
8(128+1)=1,032\text{ B}=8,256\text{ bits},
\qquad \text{bpp}=0.1259765625.
\]

The 32×32 latent map provides 1,024 spatial indices, evenly partitioned into eight descriptions. The number of pair masks is 28 and the number of undirected Hamiltonian cycles is

\[
7!/2=2,520.
\]

For an additive loss,

\[
J_x(\pi)=\frac18\sum_k(a_{\pi_k}+a_{\pi_{k+1}}+c)
=\frac28\sum_i a_i+c.
\]

I enumerated **all 2,520 cycles** and verified the equality. I also verified the generalization to cyclic contiguous losses of every length \(L=0,\ldots,8\):

\[
C_S=c_L+\sum_{i\in S}a_i
\quad\Longrightarrow\quad
J_L(\pi)=c_L+\frac L8\sum_i a_i.
\]

The additive component is exactly order-invariant.

However, a nonadditive mask-loss residual can arise from spatial geometry, metric nonlinearities, quantization, decoder behavior, or source information exposed by the mask. The theorem does not uniquely identify neural concealment interactions.

### Does RS(8,6) destroy the proposal?

For the fixed two-erasure channel, RS(8,6) provides a formidable guarantee.

| Scheme | Information bytes | Protection bytes | Any two losses |
|---|---:|---:|---|
| Proposed descriptions | 1,024 | 0 | 768 description bytes survive |
| RS(8,6) | 768 | 256 | Entire 768-byte source message recovered |
| RS(8,5) | 640 | 384 | Entire message recovered |
| RS(8,4) | 512 | 512 | Entire message recovered |

All rows exclude the same eight header bytes.

I independently checked a GF(256) Vandermonde construction. All 28 six-of-eight subsets had full rank.

**RS guarantees lossless recovery of the compressed message, not the original image.** A six-packet source codec may introduce greater source distortion. Consequently, RS does not mathematically dominate the proposed method in image quality.

Nevertheless, fixed two-erasure experiments make it extremely difficult to justify a specialized neural ordering mechanism without first beating a well-designed 768-byte source code.

### Variable burst lengths change the question

For \(L\in\{0,1,2,3,4\}\), RS(8,6) guarantees full recovery only when \(L\le2\). Under a uniform length distribution that occurs with probability 0.6.

The adaptive proposal must then evaluate

\[
\sum_{\ell=0}^4P(L=\ell)\frac18
\sum_k C_{\{\pi_k,\ldots,\pi_{k+\ell-1}\}}.
\]

Its pairwise objective alone is insufficient. Exact enumeration requires

\[
1+8+28+56+70=163
\]

distinct masks per image, with 154 nontrivial masks of lengths two through four. This materially changes the claimed 42-minute feasibility.

RS failure also need not mean zero utility. Surviving systematic symbols and partial parity can feed a concealment decoder.

### Hidden information channel

A source-dependent cycle changes the distribution of the missing logical pair. Even without arrival-order information, the mask can convey source information.

For uniform cyclic starting position,

\[
I(X;\text{missing pair})
\le\log_2 28-\log_2 8
=\boxed{1.8074\text{ bits}}.
\]

A fully signaled cycle requires 12 fixed-length bits because \(\log_2 2520=11.2992\).

Mask-only prediction is useful, but an unsuccessful weak predictor does not establish zero leakage.

The claimed 32,640 patch relations are correct. They are heavily dependent and provide no additional independent experimental units.

## Deadliest baseline

**A separately optimized six-information-packet neural VQ codec with systematic RS(8,6), using the same frozen reconstruction backbone.**

JPEG+RS is also mandatory but can be disadvantaged by container overhead at 768 B.

## Required redesign

First establish the oracle upper bound on ordering gain against static ordering and RS on a small frozen-image subset. Separate oracle optimization from a deployable encoder that predicts interactions without running 28 full neural reconstructions.

For variable bursts, evaluate RS rates \(k=4,5,6\), partial decoding, and the appropriate higher-order objective.

**Judgment.** Excellent algebraic null. The operational contribution and compute budget remain inadequately established. Defer.

---

# 4. Blind-4 — Ordered rotation residuals

**Score: 28/40 · KILL current superiority claim**

## Mathematical audit

### Theorem 1 is correct with the stated clipping qualification

Under the standard angular geodesic metric on \(SO(3)\), the exponential's left Jacobian has singular values

\[
1,\quad
\left|\frac{2\sin(\theta/2)}{\theta}\right|,
\quad
\left|\frac{2\sin(\theta/2)}{\theta}\right|.
\]

Its operator norm is at most one. Integrating the image of the line segment joining \(r\) and \(q\) establishes

\[
d(\operatorname{Exp}(\hat r),\operatorname{Exp}(\hat q))
\le\|r-q\|_2.
\]

By right invariance,

\[
d(A_n,Y_n)\le\frac{\sqrt3}{2}(8\times10^{-5})
=69.282032\ \mu\mathrm{rad}.
\]

For an unsaturated base gyro quantizer,

\[
d(A_n,B_n)
\le\sum_{i=1}^8\|u_i-v_i\|
\le8\sqrt3(0.25)(0.02)/2
=0.034641016\text{ rad}.
\]

The signed ten-bit residual range is \([-0.04096,0.04088]\) rad per component, sufficient under that bound.

The backup bound is consistent with 14 bits per axis and step \(4\times10^{-4}\) rad:

\[
\sqrt3(4\times10^{-4})/2
=346.4102\ \mu\mathrm{rad}.
\]

Its precise quantizer and transmitted quantity need explicit specification.

All headline wire counts check:

\[
144+30+16+42=232,\qquad
16(232)+64=3776,
\]

\[
3776/(128/50)=1475\text{ bps}.
\]

The phrase “30-bit exact residual” is misleading. The ordered product is evaluated exactly up to numerical error. Its transmitted residual is quantized.

### Theorem 2 is correct within the injectivity radius

Let \(E_i=Y_iB_i^{-1}\). Bi-invariance gives

\[
d(Y_{i-1}^{-1}Y_i,B_{i-1}^{-1}B_i)
=d(E_{i-1},E_i).
\]

Therefore

\[
J(Y)\ge\frac1n
\left(\sum_i d(E_{i-1},E_i)\right)^2
\ge\frac{\|q\|^2}{n}.
\]

Equality requires an equally spaced minimizing geodesic. Since the proposed quantizer ensures \(\|q\|<\pi\), it is unique:

\[
E_i=\operatorname{Exp}(i\hat q/n).
\]

At the cut locus, uniqueness would fail. That edge case is excluded here.

The theorem minimizes changes to the base increments. It does not establish minimum distortion against the original trajectory or true physical orientation.

### Independent second-order stress test

The reported first-order gap is

\[
1-\frac{55.0}{61.5}=10.5691\%,
\]

an absolute difference of **6.5 μrad**.

I generated 3,000 synthetic eight-increment packets using independent Cartesian increments uniform on \([-0.08,0.08]\) rad, base step 0.005 rad, residual step \(8\times10^{-5}\) rad, and random seed 14.

Define transported local errors

\[
e_i=\operatorname{Ad}_{B_{i-1}}
\log(\operatorname{Exp}(\hat u_i)\operatorname{Exp}(-\hat v_i))^\vee.
\]

The second-order product approximation is

\[
r_2=\sum_i e_i+\tfrac12\sum_{i<j}e_i\times e_j.
\]

| Residual estimator | Synthetic p95 endpoint error | Quantized agreement with exact |
|---|---:|---:|
| Transported first-order sum | 61.246 μrad | 2,380/3,000 |
| Transported second-order BCH | 55.138 μrad | **2,999/3,000** |
| Exact ordered product | 55.138 μrad | 3,000/3,000 |

Replacing exact local logarithms with the linearized left-Jacobian correction still produced **2,996/3,000** agreements for second-order BCH.

All endpoint bounds passed. The largest numerical discrepancy from the bridge energy formula was approximately \(3.93\times10^{-19}\).

These are independent synthetic checks, not a reproduction of the UCI-HAR pilot.

### Direct endpoint coding

An absolute principal-log endpoint encoded with ten bits per axis over \([-\pi,\pi]\) has a worst-case Euclidean rounding bound around 5,314 μrad. It is unlikely to beat the proposed residual directly.

However, an endpoint codec conditioned on the shared base endpoint can encode the endpoint in a local coordinate chart. One such chart is exactly

\[
A_n\longmapsto \log(A_nB_n^{-1})^\vee.
\]

Thus a sufficiently general predictive endpoint baseline contains the proposed representation. A purported advantage over all differential endpoint coding is untenable.

## Deadliest baseline

**Second-order transported BCH with identical base quantization, side quantization, backup protection, and bridge.**

A further strong baseline reallocates enough bits from the 42-bit backup to improve normal-operation reconstruction while optimizing expected erasure risk.

## Additional fatal weaknesses

- Exact independence from base error applies only within the residual quantizer range.
- A next-packet backup does not fully recover a consecutive multi-packet burst.
- The terminal backup needs an explicit erasure and timing contract.
- The proposed \(\kappa\) measures noncommutativity of the original increments. It does not isolate the error caused by quantization.
- Integrated raw gyro is a reference reconstruction, not an independent ground-truth orientation sensor.

**Judgment.** The two theorems are sound and the implementation is feasible. The proposed distinction from a standard second-order correction is nearly erased by the quantizer itself. Kill the present superiority claim.

---

# 5. Blind-5 — Delay-aware reversible actuation

**Score: 28/40 · DEFER**

## Mathematical audit

Take \(p=P(Y=+1)=0.2\), \(q=P(\mathrm{early}\mid H)\), and neutral cost 0.35.

The immediate expected costs of choosing \(-1\) and 0 are respectively 0.04 and 0.07.

With early perfect information:

- Starting at \(-1\) incurs expected future loss \(0.2(0.35)=0.07\), since a wrong commitment requires passing through neutral.
- Starting at 0 incurs zero future loss.

With late information, both initial choices can choose \(-1\) at stage one, giving expected future loss

\[
0.2+0.2(0.35)=0.27.
\]

Hence

\[
Q(-1)=0.04+0.07q+0.27(1-q),
\]

\[
Q(0)=0.07+0.27(1-q),
\]

and therefore

\[
\boxed{Q(-1)-Q(0)=-0.03+0.07q}.
\]

The crossover is exactly \(3/7\).

Independent exhaustive action enumeration produced:

| \(q\) | \(Q(-1)\) | \(Q(0)\) | \(Q(+1)\) | Optimal |
|---:|---:|---:|---:|---|
| 0.1 | 0.290 | 0.313 | 0.503 | −1 |
| 3/7 | 0.224286 | 0.224286 | 0.480 | Tie |
| 0.9 | 0.130 | 0.097 | 0.447 | 0 |

### Exact null

Without the slew constraint, the feasible future action set is independent of \(a_0\). Consequently,

\[
Q(a_0)=0.2c_{a_0}(p)+K(p,q).
\]

The optimizing initial action is independent of \(q\), assuming fixed observations, action-independent sensing and dynamics, and deterministic tie-breaking.

I verified the null numerically at 101 posterior values. The proof also covers imperfect future information under those assumptions.

### Practical magnitude

The universal-model saving of 0.00209 is:

- Just **4.5% above** the proposed 0.002 threshold.
- Approximately **0.095% of the maximum episode cost**, 2.2.
- Equivalent in aggregate cost to one avoided unit-loss event per approximately 478 episodes.

Four positive subjects provide a one-sided exact sign-test probability \(1/16=0.0625\) under independent symmetric subject effects. Window counts cannot repair this subject-level evidence limitation.

The local and fused accuracy numbers do not establish calibrated conditional future risk.

### Dependence on synthetic cost weights

Let \(\alpha\) be the first-stage weight and \(\nu\) the neutral cost. In the same active-policy region as the worked example,

\[
Q(-1)-Q(0)=\alpha(p-\nu)+q\nu p,
\]

\[
q^*=\frac{\alpha(\nu-p)}{\nu p}.
\]

Therefore modest changes to the engineering utility can move or eliminate the reversal. With \(p=0.2,\nu=0.35\), raising \(\alpha\) from 0.2 to 0.5 gives \(q^*>1\).

The mechanism is real, but its practical importance is contingent on an unvalidated cost model.

## Deadliest baseline

**A validation-tuned, calibrated confidence-dependent neutral-zone controller using the same universal model and delay history.**

The unrestricted DP must also beat the best history-blind DP and demonstrate robustness to posterior recalibration.

## Hidden flaws and required experiment

- The 768 B figure is consistent with \(128\times3\times16\) bits, excluding framing. It presumes the complete 2.56-second accelerometer window already exists.
- If the classification window includes observations acquired after decision time zero, the experiment leaks future sensor data.
- The delay marginal remains identical under the proposed symmetric channel only with properly balanced history classes.
- Reported network inference time excludes potentially relevant acquisition, serialization, scheduling, and preprocessing.
- An indivisible 768 B packet is a substantial assumption. Early progressive information could remove the decision dilemma.

**Data-hygiene violation identified.** The proposal's suggestion to evaluate the nine UCI-HAR test subjects during screening is prohibited. Use DEV21 only. CONFIRM9 must remain completely sealed.

A redesigned screen should require robustness over a preregistered grid of \(\alpha,\nu\), causal trailing windows, and progressive transmission.

**Judgment.** Correct controlled example, weak practical effect, and insufficiently justified actuator economics. Defer.

---

# 6. Blind-6 — Semantic-confusion blossom binning

**Score: 22/40 · DEFER**

## Mathematical audit

The wire accounting is exact:

\[
32^2(4)=4096\text{ bits},
\qquad256(5)=1280\text{ bits},
\]

\[
5376\text{ bits}=672\text{ B}=0.08203125\text{ bpp}.
\]

Unpaired 64-centroid VQ consumes 1,536 enhancement bits. Pairing saves 256 bits, or 32 B. That is 16.67% of the original enhancement rate and only 4.55% of the original combined rate.

There are \(\binom{64}{2}=2016\) candidate edges.

### The Bayes edge weight is correct

For a fixed preview \(Y=y\), write \(p_i,p_j,m_i,m_j\) for the corresponding posterior quantities.

The merged-bin Bayes estimator under quadratic loss is

\[
\bar m=\frac{p_im_i+p_jm_j}{p_i+p_j}.
\]

The excess conditional distortion is

\[
\begin{aligned}
&p_i\|m_i-\bar m\|_W^2+
p_j\|m_j-\bar m\|_W^2\\
&=\frac{p_ip_j}{p_i+p_j}\|m_i-m_j\|_W^2.
\end{aligned}
\]

Taking expectation over \(Y\) yields exactly the proposed edge weight. Define zero weight when both posterior masses vanish.

I verified the scalar identity across 20,000 random numerical cases with maximum discrepancy \(4.44\times10^{-16}\). The weighted vector result follows by the quadratic inner product for fixed positive-semidefinite \(W\).

Minimum-weight perfect matching is globally optimal **for this additive local quadratic objective with a fixed posterior model**.

It does not establish optimality for:

- Jointly decoded block indices.
- A matching-dependent posterior using neighboring bins.
- Nonlinear DINO features or all spatial relations.
- A finite-step conditional generative decoder.
- Distribution-level MMD.

That distinction is central. The real reconstruction objective may change when the entire matching changes.

### Does a simpler codec dominate?

No universal dominance theorem exists. Arbitrary separated pairs of 64 Voronoi cells can exploit decoder-only information differently from an ordinary 32-centroid VQ.

But ordinary 32-centroid VQ may learn lower-distortion cells directly. A residual VQ against the encoder's best preview predictor could also remove much of the ambiguity.

Entropy coding is particularly dangerous. If the self-decodable entropy rate satisfies

\[
H(I_t\mid I_{<t})<5
\]

with sufficient room for finite-block overhead, the encoder may transmit all 64 fine-index identities within budget.

By contrast, \(H(I\mid Y)<5\) alone does not license conventional conditional arithmetic coding when \(Y\) is unavailable at the encoder. That requires an actual distributed coding construction.

## Deadliest baseline

**A separately trained 32-centroid residual VQ using the encoder-predictable component of the preview, with the same charged preview and decoder compute.**

Include direct 32-centroid VQ, actual entropy-coded 64-centroid VQ, and fixed-length syndrome coding as additional mandatory baselines.

## Hidden flaws and discriminating experiment

- A receiver-local preview is charged 4,096 communication bits despite apparently being locally acquired. Specify whether this is a sensor-resource charge or a transmitted message.
- The encoder must never receive the realized random offset or dither.
- The decoder needs an unambiguous shared matching table. Changing tables per image requires signaling.
- The decoder must receive the actual constituent identities or an equivalent matching representation. Otherwise table swapping changes token semantics.
- Preview shuffling induces severe distribution shift. Reduced advantage under shuffling can occur for reasons unrelated to semantic disambiguation.
- Training and validating a posterior CNN, semantic edge model, four-step conditional flow, and multiple independently competitive codecs in 43 GPU-minutes is precarious.

**Judgment.** Correct local variance decomposition, potentially interesting application, substantial surrogate-objective and comparative-feasibility problems. Defer pending a cheaper posterior-mean reconstruction experiment.

---

# 7. Blind-7 — Rank-completed covariance projection

**Score: 30/40 · ADVANCE**

## Mathematical audit

### Rank-completed Procrustes theorem

In centered non-DC coordinates, the feasible set is

\[
\mathcal F=\{Y:YY^\top=LL^\top\}.
\]

For full-column-rank \(L\), any feasible \(Y\) can be written

\[
Y=LQ,\qquad QQ^\top=I_r.
\]

Consequently,

\[
\|LQ-Z\|_F^2
=\|L\|_F^2+\|Z\|_F^2
-2\langle Q,L^\top Z\rangle.
\]

The orthogonal Procrustes maximum is

\[
\max_{QQ^\top=I_r}\langle Q,L^\top Z\rangle
=\|L^\top Z\|_*.
\]

Complete the positive-singular-vector bases to \(r\) orthonormal columns. Then

\[
Q^\star=\bar U\bar V^\top,\qquad
Y^\star=L\bar U\bar V^\top
\]

achieves both optimality and exact feasibility.

This remains valid when \(\operatorname{rank}(L^\top Z)=0\). In deficient-rank cases the optimizer is generally **nonunique**. Deterministic completion is required for reproducible trajectories.

A truncated positive-rank SVD produces

\[
YY^\top=LU_kU_k^\top L^\top,
\]

which generally violates the target Gram matrix.

I independently constructed six-channel, 128-sample centered DCT examples at ranks 0, 1, 3, and 6.

| Rank | Completed Gram error, absolute Frobenius | Truncated Gram error, relative |
|---:|---:|---:|
| 0 | \(1.65\times10^{-14}\) | 1.000 |
| 1 | \(1.65\times10^{-14}\) | 0.921 |
| 3 | \(1.65\times10^{-14}\) | 0.600 |
| 6 | \(1.65\times10^{-14}\) | Approximately zero |

All objective discrepancies were below \(1.5\times10^{-14}\). The author's specific FP64 numbers remain unverified, but the underlying claim is sound.

If \(LL^\top\) represents covariance rather than an unnormalized Gram matrix, the decoder must incorporate the appropriate \(\sqrt T\) or \(\sqrt{T-1}\) scaling.

### Bayes caveat is decisive

For evidence \(E\) and any feasible estimate \(Y(E)\),

\[
\mathbb E[\|X-Y\|_F^2\mid E]
=
\mathbb E[\|X-\mathbb E[X\mid E]\|_F^2\mid E]
+\|Y-\mathbb E[X\mid E]\|_F^2.
\]

Therefore,

\[
\boxed{
Y_{\rm Bayes}(E)\in
\arg\min_{Y\in\mathcal F(E)}
\|Y-\mathbb E[X\mid E]\|_F^2
}.
\]

One final projection suffices for the optimal constrained squared-error estimator.

An inside-loop gain can establish a useful finite-capacity inductive bias. It cannot establish an information-theoretic advantage of repeated feasibility enforcement.

Furthermore, a measured window's covariance is a statistical descriptor. Calling it a physical feasibility law overstates its status.

### Wire accounting and descriptor opportunity cost

The proposed protection consumes:

| Component | Information | Transmitted |
|---|---:|---:|
| Mean and Cholesky descriptor, RS(8,3) | 42 B | 112 B |
| Waveform, RS(8,6) | 288 B | 384 B |
| Remaining headers | — | 16 B |
| **Total** | | **512 B** |

This closes exactly at 64 B per packet, with two header bytes per packet.

A six-dimensional mean and lower-triangular Cholesky factor require 27 scalar fields. Packing them into 42 B is possible, but the quantization layout must be specified.

The descriptor-free competitor can devote all 62 payload bytes per packet to waveform coding:

\[
62(6)=372\text{ source bytes under RS(8,6)},
\]

or

\[
62(3)=186\text{ source bytes under RS(8,3)}.
\]

A particularly dangerous alternative is to replace the descriptor's 42 strongly protected information bytes with 42 bytes of low-frequency waveform coefficients, retaining the identical weaker-protection layer.

### Erasure-regime accounting

For independent packet loss:

| Loss probability | \(P(3\text{–}5\text{ losses})\) | \(P(6\text{–}8\text{ losses})\) |
|---:|---:|---:|
| 0.10 | 3.8068% | 0.0023% |
| 0.25 | 31.7230% | 0.4227% |
| 0.40 | 63.4798% | 4.9807% |

Under an equal-weight mixture, those probabilities are 33.0032% and 1.8019%.

The exact terminal covariance constraint is unavailable when more than five packets disappear unless another descriptor estimate is supplied. Those outcomes require a declared fallback.

At three to five losses, RS(8,6) cannot recover the complete waveform source. Systematic survivors, parity equations, and partial decoding must be made available identically to competing decoders.

## Deadliest baseline

**Descriptor-free unequal-protection coding with 42 strongly protected low-frequency waveform bytes and 288 conventional waveform bytes.**

For the narrower iteration-placement claim, the killer is a separately trained, time-matched OUT-efficient network.

## Hidden flaws

- SVD differentiation near repeated or zero singular values can destabilize training.
- Arbitrary rank completion can insert synthetic temporal structure.
- Projection may violate known surviving waveform constraints.
- The descriptor's quantization error can create a mismatch between exact transmitted-covariance feasibility and actual waveform accuracy.
- A 20 ms decoder deadline is meaningful only relative to a specified window-availability time.

**Judgment.** This is a clean finite-resource identification question with excellent negative-result potential. Advance under compulsory waveform-reallocation controls.

---

# 8. Non-negotiable Phase-4 preregistration

These are my proposed screening contracts. They deliberately make it possible for a simpler method to kill each advanced proposal.

## Common protocol

- **Compute ceiling per candidate:** 45 GPU-minutes and 25 CPU-minutes. Include training, calibration, competing methods, encoding, decoding, and evaluation. Record wall time and actual accelerator time.
- **Confirmation isolation:** No access whatsoever to UCIHAR-CONFIRM9 or CLINC150-CONFIRM-TEST-V2, including normalization, label frequencies, checkpoint selection, calibration, or diagnostic plots.
- **Frozen evaluation:** Select hyperparameters exclusively on training and calibration partitions. Freeze preprocessing, seeds, bitstreams, baselines, policy thresholds, and evaluation code before scoring prospective DEV units.
- **Uncertainty:** 10,000 paired cluster-bootstrap resamples, seed 14003. Report percentile 95% intervals. Use equal cluster weights unless specified otherwise.
- **Baseline selection:** Choose the strongest competing configuration by calibration performance. Additionally report every prespecified competitor. A post-evaluation baseline that demonstrably wins cannot be ignored.
- **Decision:** All mandatory PASS gates must hold. A failed scientific gate kills the proposal at this screening stage. A missing baseline, invalid execution, or exceeded compute budget constitutes an unsuccessful screen, with no scientific victory claimed.

## 8.1 Blind-1 — Preregistered screen

### Data and wire contract

- Official WISDM participants sorted by numeric subject ID.
- First 24 subjects train, next 9 calibrate, final 18 prospective DEV.
- Use phone accelerometer magnitude and the first contiguous 1,024 usable samples of walking and jogging independently.
- No interpolation across missing acquisition intervals. Require both activities and report exclusions before evaluation. Fewer than 15 eligible prospective subjects invalidates the screen.
- Set the 32 thresholds at pooled training quantiles \(j/33,\ j=1,\ldots,32\). Freeze them globally.
- Initialize every relay to zero at the start of each episode. Use one explicit threshold-equality convention throughout.
- Primary hard cap of **2,048 bits per two-episode subject unit**, including all adaptive metadata, coder termination, escape codes, and mode signaling.
- Secondary rates of 1,024 and 3,072 bits, with no substitution for the primary result.

### Mandatory baselines

1. Context-adaptive arithmetic coding of exact rank increments.
2. Context-adaptive coding of relay-equivalent rank transitions.
3. Hard-budget coarsened-rank or truncated-residual fallback for overflowing direct codes.
4. DPCM/Rice and piecewise-linear peak preservation.
5. Identical 256-word VQ with waveform, threshold-local, and peak-aware objectives.
6. Exact generic cached replay for a computational equivalence check.

All fitted entropy models and codebooks must use training data only. No evaluation-unit probability tables without wire charges.

### Discriminating intervention

Run the same VQ initialization and one complete forward coordinate sweep in both arms. Calculate both score tensors.

- Treatment uses the true signed suffix costs.
- Control permutes costs within identical threshold-width, entering-state, and local transition-count strata \(0,1,\ge2\), using 20 fixed random permutations.

Record singleton strata and the fraction of nonzero costs actually reassigned. Less than 50% reassignment makes the causal control inadequate.

Define long-memory relays using the upper training-set quartile of mean hold duration, frozen before evaluation.

### PASS / KILL gates

| Mandatory checkpoint | PASS requirement |
|---|---|
| Correctness | Exhaustive short-sequence identity tests and cached-versus-replay agreement |
| Direct coding | If either direct method achieves zero disagreement for every prospective unit within budget, **immediate KILL** |
| Primary effectiveness | At least **8% relative disagreement reduction** against the strongest competing deployable baseline, with bootstrap lower bound \(>0\) |
| Mechanism | At least **5% relative reduction** against matched permutation control, lower bound \(>0\) |
| Memory specificity | Greater absolute disagreement reduction in long-memory than short-memory relays, paired lower bound \(>0\) |
| Search equivalence | Equal candidate pools and optimization effort. Exact generic replay must agree on the objective within numerical tolerance |
| Budget | All prospective bitstreams satisfy the hard cap. Full experiment fits the compute ceiling |

Bootstrap unit is the participant, keeping both activities together.

**Interpretation if successful:** Memory-aware execution distortion improves compression of delayed relay-query telemetry at the specified rate.

## 8.2 Blind-2 — Preregistered screen

### Data and resource contract

- Use only CLINC150-TR-CLEAN-V2 and DEV-VAL, restricted to 150 in-scope intents.
- Within each training intent, sort examples by the SHA-256 digest of normalized UTF-8 text and stable example ID. First 80% train the classifier, remaining 20% calibrate risk and estimate Bellman thresholds.
- Use DEV-VAL exclusively for prospective screening. Disclose its previous exploratory exposure.
- A receives four words. B and C receive two guaranteed words, followed by the full padded 160-byte observation on success. Prefix access must be identical in every arm and explicitly accounted for.
- One frozen universal modality-dropout classifier, one set of calibrated risks, identical inference budgets.
- Review service costs 0.10 and occupies four seconds. Admit no second review in the three-request episode.

### Mandatory baselines

1. **Primary:** Exact history-blind-at-A DP with history revealed immediately after A.
2. Fully history-blind DP.
3. History-aware DP with identical calibrated model.
4. Validation-tuned selective review using the complete confidence vector.
5. TF-IDF prototype as a diagnostic comparator only.

Use calibration data to choose between temperature-scaled risk and a calibrated confidence-vector risk estimator. Record prefix/full observation reliability curves.

### Discriminating intervention

Evaluate both XOR laws on identical request content and all four equally weighted \((H,U)\) states. Use the empirical product distribution of independently sampled A, B, and C requests, evaluated by exact conditional averaging or equivalent weighted sums.

Compute the calibration-set integral

\[
\tfrac12\int_{m_1}^{m_0}(F_1-F_0)\,dt
\]

and freeze its predicted sign, both thresholds, and the history-specific action rule.

Repeat the experiment with specialist service time reduced to **0.5 seconds**, eliminating inter-request capacity conflict.

### PASS / KILL gates

| Mandatory checkpoint | PASS requirement |
|---|---|
| Channel invariants | All pairwise joint probabilities exactly \(1/4\) under enumeration |
| Threshold discrimination | Prospective estimated threshold separation at least **0.03**, with the preregistered sign |
| Action reversal | At least **10%** of A requests change initial action when the law is inverted at fixed \(H\) |
| Practical benefit | At least **0.005 absolute expected episode-cost saving** against the history-blind-at-A DP, bootstrap lower bound \(>0\) |
| Competing policy | Positive saving against the strongest other calibrated history-blind competitor |
| Capacity null | Exactly zero history-dependent A-action reversals with 0.5-second service and deterministic tie-breaking |
| Robustness | Nonnegative saving across review costs \(0.08,0.10,0.12\), without refitting the classifier |
| Budget | Full universal-model experiment and all policies complete within the stated ceiling |

Bootstrap **intent clusters**, retaining their constituent utterances and recomputing the empirical request product distribution. Treat repeated utterances, rotations, and channel outcomes as dependent observations. Report an additional stratified utterance bootstrap as sensitivity analysis.

**Immediate KILL:** A significant reversal fraction with practical saving below the threshold, or benefit confined to the weak prototype.

**Interpretation if successful:** Higher-order channel dependence has measurable decision value even with fixed one- and two-variable statistics. No universal direction-of-inequality claim is permitted.

## 8.3 Blind-7 — Preregistered screen

### Data and wire contract

- UCIHAR-DEV21 exclusively, using the supplied subject-disjoint folds.
- Folds 0–3 train, fold 4 calibrate, folds 5–6 prospective DEV.
- Six channels, 128 samples. Use nonoverlapping evaluation windows selected chronologically within continuous sessions.
- Maximum 64 evenly spaced eligible evaluation windows per subject. All methods receive identical windows.
- Freeze channel normalization from training subjects.
- Exactly eight 64-byte packets with two header bytes per packet.
- Descriptor allocation of 42 information bytes protected by RS(8,3), plus 288 waveform bytes protected by systematic RS(8,6).
- Freeze the complete 336-bit descriptor packing, covariance normalization, quantizer scales, and saturation behavior on calibration data.

### Mandatory baselines

1. IN, three residual updates and four exact projections.
2. Independently trained OUT, matched architecture and factorization schedule, with one terminal exact projection.
3. Independently trained OUT-efficient, spending saved factorization time on additional tied updates.
4. SOFT spectral constraint and classical alternating projection.
5. Gaussian conditional MMSE followed by exact projection.
6. KLT/DCT with the same protection.
7. **Descriptor-free unequal protection:** 42 strongly protected low-frequency waveform bytes plus 288 conventionally protected waveform bytes.
8. Descriptor-free 372-byte RS(8,6) waveform codec and 186-byte RS(8,3) waveform codec.

Optimize the waveform allocation and transform on calibration subjects. Make all surviving systematic coefficients and partial parity information equally accessible.

### Discriminating intervention

Hold the transmitted bits and quantized descriptor fixed while moving exact feasibility enforcement inside or outside the iterative network.

Train neural arms independently using the same data, three fixed seeds \(14,114,1014\), matched training examples, and matched optimization budgets. Average seed results before subject aggregation.

Evaluate all 256 erasure masks. Weight masks using the equal mixture of independent loss probabilities \(0.1,0.25,0.4\). The primary regime conditions this mixture on three through five losses.

Use a deterministic rank-completion rule. Provide identical best-available descriptor fallback in the six-through-eight-loss regime for descriptor-bearing arms.

### PASS / KILL gates

| Mandatory checkpoint | PASS requirement |
|---|---|
| Projection correctness | FP64 relative Gram error \(<10^{-10}\) on ranks 0–6, deployment relative error \(<10^{-4}\) when the descriptor is recoverable |
| Primary waveform gain | At least **3% lower normalized waveform MSE** than the strongest separately trained OUT arm in the primary regime, bootstrap lower bound \(>0\) |
| Temporal accuracy | At least **2% lower first-difference MSE** than that arm, lower bound \(>0\) |
| Descriptor opportunity cost | At least **2% lower primary-regime waveform MSE** than the strongest descriptor-free codec, lower bound \(>0\) |
| Unconditional performance | No more than **1% relative MSE degradation** against the strongest descriptor-free competitor over the full erasure mixture |
| Subject robustness | Positive primary waveform improvement for at least five of six prospective subjects, assuming six eligible subjects |
| Deadline | Batch-one, synchronized, warmed-up end-to-end decoding p99 \(\le20\) ms, including error correction and projection |
| Compute parity | OUT-efficient latency within 5% of IN or the strongest configuration below that budget. Total screening remains within the candidate ceiling |

Bootstrap unit is the participant. Preserve every window, mask, and seed within its participant cluster. Given the small prospective subject count, also report all individual subject effects and leave-one-subject-out estimates.

**Immediate KILL:** The inside-loop effect disappears against OUT-efficient, or the descriptor-free waveform allocation wins the primary regime.

**Interpretation if successful:** Repeated exact statistical constraints provide a useful finite-compute reconstruction bias under severe packet loss.

---

# Final assessment

| Priority | Candidate | Scientific question worth settling |
|---:|---|---|
| 1 | **Blind-1** | Does future state persistence improve finite-rate execution accuracy after direct semantic coding is given a fair opportunity? |
| 2 | **Blind-2** | Does purely higher-order channel dependence yield practically valuable reservation decisions under calibrated neural prediction? |
| 3 | **Blind-7** | Does repeated exact covariance enforcement justify its computational and communication opportunity costs? |

Each advanced proposal faces an explicit route to rejection. None has yet demonstrated sufficient evidence for confirmation-stage access.

**All locked confirmation data must remain sealed throughout Phase 4.**