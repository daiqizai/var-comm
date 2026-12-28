# Round 7 — Independent adversarial review

## Executive verdict

**Advance Blind-6 and Blind-1 to tightly gated development. Kill the other five as primary research directions.**

The strongest candidates establish something about the behavior of **optimal encoders**, including encoders considerably more general than the proposed architectures. The weakest candidates establish that particular encoders, reconstruction rules, or quantizer configurations are suboptimal.

I independently recomputed the numerical examples in Python, including Gaussian quantization integrals, matrix powers, nonlinear trajectory integration, binary partition enumeration, and exact rational integration of the modulo quantizer. I also checked the cited paper records and relevant classical literature.

Several findings materially change the dossier.

- **Blind-1 contains a consequential sensor-orientation ambiguity.** Under the literal first-coordinate interpretation, its strongest advertised inequality fails.
- **Blind-2 reproduces numerically almost perfectly.** Its central phenomenon is nevertheless a classical projection-memory error.
- **Blind-3 has an admissible fallback protocol that breaks its advertised low-reliability reversal.**
- **Blind-4 has a beautiful mathematical example, but its general theorem follows almost immediately from classical negative-type geometry.**
- **Blind-5 survives enumeration over every binary partition.** Classical trajectory quantization explains the optimum.
- **Blind-6 survives a stronger converse allowing unequal allocations across terminals and coordinates.** It also admits a substantially stronger classical benchmark than the dossier suggests.
- **Blind-7's 72% advantage shrinks to approximately 24% after optimizing the aligned quantizer width.**

The real-data experiments below are proposed falsification protocols. I have not executed them or measured hardware energy. No empirical result is implied by the numerical theorem checks.

---

## 1. Final scorecard

Scores assess research potential **after** granting the strongest reasonable classical competitor.

| Candidate | Clarity /10 | Baseline & novelty resistance /10 | Cheap falsifiability /10 | Depth & fit /10 | Total /40 | Decision |
|---|---:|---:|---:|---:|---:|---|
| **Blind-6** | 9 | 7 | 8 | 9 | **33** | **ADVANCE** |
| **Blind-1** | 9 | 7 | 8 | 8 | **32** | **ADVANCE** |
| Blind-4 | 8 | 5 | 9 | 7 | **29** | Kill as primary |
| Blind-5 | 9 | 4 | 7 | 7 | **27** | Kill |
| Blind-3 | 10 | 2 | 9 | 5 | **26** | Kill |
| Blind-2 | 9 | 2 | 9 | 5 | **25** | Kill |
| Blind-7 | 9 | 2 | 9 | 4 | **24** | Kill |

Blind-4 is the reserve mathematical idea. I would not spend the third development slot on it.

---

## 2. Mandatory experimental rules for all seven

These rules apply to every PASS/KILL decision below.

### Resource accounting

- Charge **every transmitted bit** in both directions, including packet headers, allocation indices, synchronization, query messages, acknowledgments, adaptive codebook identifiers and retransmissions.
- For candidates without specified headers, use a common 16-bit header per packet in the first experiment, preserving the stated payload sizes.
- Match attempted transmissions, channel uses, transmit energy, receiver listening costs and deadline. Measure computational energy separately and impose the same total energy ceiling.
- Give every competing decoder the same causal history, available side information, channel statistics, delay observations, memory allowance and offline training data.
- Permit classical competitors to optimize their allocations, transforms, quantization widths and decoder parameters independently inside the training split.
- A classical Gaussian RD bound is a converse or asymptotic benchmark. It is not an implemented finite-block codec.

### Statistical decision rule

Use paired held-out predictions. For lower-is-better distortion, define

\[
G(A,B)=1-\frac{D_A}{D_B}.
\]

A positive value favors \(A\).

All numerical gates below refer to the **lower endpoint of a simultaneous 95% confidence interval**, unless explicitly describing an equivalence or upper-bound test.

Use at least 10,000 paired cluster-bootstrap replicates, with simultaneous correction over prespecified primary contrasts. Use participant, speaker, independent physical trajectory, source image, stereo scene or calendar block as appropriate.

For equivalence gates, the entire confidence interval must lie inside the specified tolerance.

**Overlapping windows, pixels, patches, time samples and channel-mask repetitions are not independent statistical units.**

A development candidate that misses any mandatory gate loses advancement. An inconclusive estimate is insufficient for advancement, even though it does not establish mathematical falsity.

---

# 3. Individual hostile reviews

## Blind-1 — The Conditional Value of Age

**Score: 32/40 · ADVANCE, conditional on correcting the geometry**

### Mathematics

Assume independent stationary Gaussian modes and independent Gaussian innovations. Write \(Y=Z_t\).

The two normalized prediction directions satisfy

\[
v_F=R_{\pi/8}e_1,\qquad
v_O=R_{5\pi/8}e_1.
\]

They are orthogonal. Furthermore,

\[
\operatorname{Cov}(F,O)=0.6^2\cos(\pi/2)=0.
\]

Gaussianity makes \(F\) and \(O\) independent. Their predictive energies are

\[
a=0.6,\qquad b=0.07776,\qquad a/b=7.716049.
\]

All correct.

The expected squared-error reductions from optimal one-bit sign quantization are

\[
g_F=\frac{2a}{\pi}=0.38197186,
\]

\[
g_O=\frac{2b}{\pi}=0.04950355.
\]

#### The orientation bug

The claimed high-reliability bound requires

\[
A=v_F^\top Y.
\]

If the local sensor literally measures \(e_1^\top Y\) in the original coordinates, an exact local measurement leaves the fresh observation with additional predictive gain

\[
\frac{a\sin^2(\pi/8)}
{1-a\cos^2(\pi/8)}
=0.180106.
\]

That already exceeds the claimed old-only gain by a factor of 3.64.

**The paper must explicitly define the first coordinate in the prediction-aligned basis.** Otherwise its flagship example is wrong.

#### Does the arbitrary-encoder converse survive?

Yes, with a precise definition of allocation.

For \(n=32\), define

\[
r=\frac1n I(O^n;M\mid F^n).
\]

The payload constraint implies \(I(F^n;M)/n\leq1-r\). Let \(f(x)=1-2^{-2x}\).

When \(r\geq 1/2\), a generous low-\(p\) upper bound on total predictive gain is

\[
(1-p)\left[\frac a2+\frac{3b}{4}\right]+2p.
\]

At \(p=0.01\), this gives

\[
0.3747368<0.38197186.
\]

Thus every optimum must satisfy \(r<1/2\).

At \(p=0.995\), when \(r\leq1/2\), the additional gain over the local-only decoder is bounded by

\[
\frac b2+(1-p)a+p\epsilon
\leq0.0459595.
\]

Old-only sign coding gives \(0.04950355\), strictly more.

The inequalities also give conservative allocation bounds of approximately

\[
r^*(0.01)<0.4823,\qquad
r^*(0.995)>0.5689.
\]

Python integration of a saturating 64-level Gaussian scalar quantizer with range \([-4,4]\) and conditional-mean reconstruction gives distortion \(0.00130548\), comfortably satisfying the assumed \(0.0041\).

**Important qualification:** a crossing of conditional mutual information does not establish an equivalent crossing in physical bit positions, unconditional mutual information, neural attention mass or learned gating weights.

### Mundane explanation

Conditional Gaussian estimation removes the redundancy of the fresh observation. The old observation happens to describe the remaining orthogonal uncertainty.

The rotation is carefully chosen to manufacture this geometry.

Nonmonotonic age-dependent prediction error and selection from historical buffers already appear in [Shisher and Sun](https://arxiv.org/abs/2208.06948). The December 2026 [feature-refreshing paper](https://arxiv.org/abs/2612.18345) further narrows the novelty.

The defensible contribution is the finite-rate, arbitrary-encoder necessity result under changing receiver side information.

### Deadliest baseline

**Conditional Gaussian remote source coding with optimized temporal allocation.**

Estimate the joint covariance of the complete accessible lag buffer, local observations and target. Implement a memory-matched Kalman predictor, conditional canonical-coordinate transform, finite-block predictive VQ and decoder-side-information-aware binning. Optimize rate allocation for each arrival probability.

Allow mixed lags and arbitrary transform combinations.

Resource budget is 32 remote payload bits and 192 local payload bits, giving **256 total bits** with two 16-bit headers. No per-example arrival information may reach the remote encoder for free.

### Cheapest decisive experiment

Start with [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset), which has six speakers and 8 kHz recordings. Use it as a smoke test only. Six speakers cannot support a convincing population claim.

Then use the [58.2 MB UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) for a 30-participant development test.

- Fit strictly causal quadrature filterbanks on training participants.
- Freeze the target representation, sensor orientations and lag definitions.
- Compute all four combinations of fresh/old evidence and fresh/old-aligned local measurements.
- Evaluate the entire timeliness sweep by weighting the two delivery outcomes exactly.
- Include raw, uncompressed fresh evidence as the deliberately privileged comparator.

### Non-negotiable gates

Let \(L_0\) denote the target variance and define

\[
C(p)=\frac{D_F(p)-D_O(p)}{L_0},
\]

where \(F\) and \(O\) are equal-rate exclusive encoders.

| Gate | PASS requirement |
|---|---|
| Isolation advantage | Fresh predictive gain at least \(2\times\) old predictive gain |
| Low reliability | \(C(0.01)\leq-0.05\) |
| High reliability | \(C(0.995)\geq0.015\) |
| Privileged comparator | Old 32-bit encoder beats uncompressed fresh evidence by at least \(0.01L_0\) |
| Orientation intervention | High-\(p\) contrast changes by at least \(0.03L_0\), with reversed sign |
| Classical allocation | An independently optimized classical joint encoder also shifts toward older evidence |
| Research value | Adaptive coding reduces average distortion by at least 5% versus the best fixed allocation over the prespecified \(p\) sweep, and comes within 2% of or improves upon the strongest adaptive classical implementation |

**KILL** if the reversal requires post-hoc frequency selection, participant-specific tuning on evaluation data, artificially constructed quadratures with no counterpart in the application, or withholding history from the classical predictor.

**Verdict:** The effect is real under the corrected assumptions. The real-data transfer risk is substantial.

---

## Blind-2 — Intermediate-Rate Dynamical Collapse

**Score: 25/40 · KILL**

### Mathematics

The rotation example is correct under an isotropic stationary initial distribution with zero conditional means for unresolved coordinates. Stationarity alone does not guarantee these properties.

For the scalar \(x\)-prediction loss,

\[
D_H^{(1)}=(1-a^H)^2,
\]

\[
D_H^{(2)}=\left\|e_1^\top-e_1^\top B^H\right\|^2.
\]

Indeed,

\[
B=I+\frac{\pi}{H}
\begin{pmatrix}0&-1\\1&0\end{pmatrix}
+O(H^{-2}),
\]

so \(B^H\rightarrow-I\).

My Python results are as follows.

| \(H\) | One-coordinate cycle MSE | Two-coordinate cycle MSE |
|---:|---:|---:|
| 16 | 0.070043 | 2.638826 |
| 64 | 0.005505 | 3.574622 |
| 1,024 | 0.000023 | 3.971241 |
| 65,536 | \(5.67\times10^{-9}\) | 3.999548 |

Using 256-level Gaussian quantization over \([-4,4]\) with bin centroids reproduces the dossier.

| Payload | One-step MSE | 16-step MSE |
|---|---:|---:|
| 32 bits | 0.03777967 | 0.07012143 |
| 64 bits | 0.00117112 | 2.63868747 |
| 96 bits | 0.00008478 | 0.00008478 |

The ratios are **32.259×** and **37.630×**.

#### Hidden assumptions and errors

1. The displayed MSE evaluates the first coordinate. Total-state distortion gives a different surface.
2. The finite-bit 96-bit error is positive. Exact zero applies to the unquantized limit.
3. The implementation assumes four independent copies to obtain 32/64/96 bits.
4. Iterating a conditional predictor trained on true states does not imply population optimality on its own rollout distribution.
5. The \(H\rightarrow\infty\) limit changes the physical system with \(H\).

Most decisively,

\[
\mathbb E[x_H\mid Q(x_0),Q(y_0)]
=\mathbb E[x_0\mid Q(x_0)]
\]

because \(U^H=I\).

The Bayes-optimal 64-bit full-cycle distortion is therefore about \(0.00008478\), compared with the advertised \(2.63869\).

That is approximately a **31,000-fold removable penalty**.

### Mundane explanation

Classical projection-induced memory loss.

The particularly relevant 2026 reference is [Partial Observation of Linear Systems with the Mori–Zwanzig Formalism](https://arxiv.org/abs/2606.23341), alongside the dossier's [Mori–Zwanzig GNN paper](https://arxiv.org/abs/2606.14918).

More fundamentally, nested observations cannot increase minimum Bayes MSE. A better-informed decoder may always ignore refinement.

### Deadliest baseline

**A memory-matched linear state-space predictor with conditional initialization, optimized jointly against direct multi-horizon ridge regression and AR delay embeddings.**

Give every decoder three internal state coordinates or the equivalent memory, despite receiving two. Optimize the transmitted projection using predictive PCA/VQ.

Use 48/80/112 total bits including one fixed header.

### Cheapest decisive experiment

Use UCI HAR walking and stair signals. Evaluate causal predictions at prespecified horizons of 4, 8, 16, 32 and 48 samples. Split by participant before extracting windows.

The published data have 50% overlapping windows, so never treat those windows as independent units. [Dataset documentation](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones).

### PASS/KILL gates

- Intermediate-rate one-step MSE decreases by at least 20%.
- Intermediate-rate long-horizon MSE increases by at least 25% at three consecutive prespecified horizons.
- Retaining hidden memory removes at least 80% of the excess distortion.
- A proposed remedy improves long-horizon MSE by at least 5% over the **best memory-matched classical remedy**.

The synthetic example already fails the last criterion. Its classical remedy is exact.

**Verdict:** Excellent teaching example and useful diagnostic. Insufficient standalone compression research.

---

## Blind-3 — The Value of a Question

**Score: 26/40 · KILL**

### Mathematics

For uniform independent \(J\), the expected requested-block MSE equals normalized average reconstruction MSE over the 56 Gaussian coordinates when the sender does not know \(J\).

Thus,

\[
D_E\geq2^{-2(56/56)}=0.25.
\]

Granting all 72 bits as payload gives

\[
D_E\geq2^{-144/56}=0.1682375241.
\]

Both claims are correct.

For the query protocol,

\[
D_Q\leq1-q+0.016763q.
\]

At \(q=0.85\),

\[
D_Q\leq0.16424855.
\]

The guaranteed advantage over the actual 56-bit converse is **34.30058%**. The advantage over the hypothetical header-free converse is only **2.37%**.

Direct Gaussian integration gives a better achievable 5-bit scalar distortion of \(0.00328456\) using uniform thresholds over \([-3,3]\) and Bayesian centroids.

#### Fatal protocol counterexample

The low-reliability argument assumes that a missing query forces the evidence sender to remain silent.

Suppose the sender has a known forward transmission slot and can detect whether a query arrived.

Use the same 72 bits:

- Reverse packet uses 19 bits.
- Forward packet uses 53 bits.
- Within the 37-bit forward payload, reserve one mode flag.
- On success, send 35 requested-coordinate bits and one padding bit.
- On failure, send 36 predetermined Gaussian sign bits distributed across the evidence blocks.

The failure distortion is

\[
D_{\rm fail}=1-\frac{36}{56}\frac2\pi
=0.590744\ldots
\]

At \(q=0.60\), below the claimed reversal threshold,

\[
D_Q\leq0.4D_{\rm fail}+0.6(0.016763)
=0.24635557<0.25.
\]

**The interactive protocol still beats every 56-bit one-way encoder at a reliability where the claimed reversal says one-way must win.**

If the physical timing model makes fallback impossible, the original result survives within that restricted model. The dossier needs an explicit scheduling diagram establishing this restriction.

### Mundane explanation

Classical interactive function computation with a random access request.

[Ma and Ishwar](https://arxiv.org/abs/0801.0756) already establish potentially arbitrarily large interaction gains for computing functions of independent sources. The cited [2026 causal semantic communications paper](https://arxiv.org/abs/2612.05427) is considerably less relevant.

### Deadliest baseline

**Deadline-aware classical interactive RD with optimized fallback.**

Enumerate zero-, one-, two- and three-bit requests, partial block grouping, timeout-triggered unconditional packets, request-dependent scalar or vector quantizers, and precommitted evidence transmissions. Optimize the complete protocol against measured delay distributions.

Use exactly 72 transmitted bits, identical directional energy accounting and the same forward deadline.

### Cheapest decisive experiment

Use the [7.6 MB Beijing Multi-Site Air Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing%2Bmulti-site%2Bair%2Bquality%2Bdata).

Form eight station blocks with seven standardized continuous innovations each. Fit causal forecasting models on earlier calendar periods. Use nonoverlapping weekly blocks and hold out whole consecutive months.

### PASS/KILL gates

- At \(q=0.85\), optimized interaction beats optimized one-way by at least 10%.
- At \(q=0.05\), optimized one-way beats optimized interaction with mandatory request expenditure by at least 5%.
- The crossing survives permission to use timeout fallback.
- Query permutation removes at least 90% of the high-\(q\) advantage.
- Any new protocol beats the optimized classical protocol by at least 5% in integrated distortion over the reliability sweep.

**Verdict:** The high-reliability separation is valid. The interesting low-reliability claim is protocol-dependent, and the classical solution space is obvious.

---

## Blind-4 — The Posterior Refinement Paradox

**Score: 29/40 · KILL as primary, retain as reserve theory**

### Mathematics

Let \(w=\pi/(2m)\) and \(\operatorname{sinc}(x)=\sin(x)/x\).

For folded-angle quantization, the posterior-sampling reconstruction error is

\[
D_{\rm MSE}=6-4\operatorname{sinc}^2(2w).
\]

The structural distortion is

\[
D_{\rm axis}
=2-2\frac{1-\cos w+w-\sin w}{w^2}.
\]

Independent Python integration confirms both.

| Folded bins \(m\) | Reconstruction MSE | Axis distortion |
|---:|---:|---:|
| 1 | 6.000000 | 0.726760 |
| 2 | 4.378861 | 0.796516 |
| 4 | 2.757722 | 0.882891 |
| 8 | 2.201435 | 0.937885 |
| 16 | 2.051141 | 0.968094 |
| 64 | 2.003212 | 0.991869 |

The endpoint changes are **−66.61% MSE** and **+36.48% axis distortion**.

At four bins:

| Codec | MSE | Axis distortion |
|---|---:|---:|
| Direct angle | 2.757722 | 0.100718 |
| Folded angle | 2.757722 | 0.882891 |

The ratio is **8.766×**, confirming the claimed effect.

#### The CND theorem needs a quantifier correction

For \(P=pP_1+(1-p)P_2\), write

\[
F(P)=\iint d(x,y)\,dP(x)dP(y).
\]

Then

\[
pF(P_1)+(1-p)F(P_2)-F(P)
=p(1-p)\iint d\,d(P_1-P_2)d(P_1-P_2).
\]

Correct.

The proper theorem is

\[
d\text{ fails CND}
\iff
\text{there exists a prior and refinement with increasing risk}.
\]

Failure of CND does not guarantee increasing risk under every particular refinement.

Other issues:

- \(2-2|\cos\Delta|\) is the **squared** Wasserstein-2 distance between the corresponding antipodal distributions.
- Equal-width partitions with arbitrary consecutive \(m\) are generally nonnested. Use \(1,2,4,8,\ldots\).
- Sixteen patches at \(m=1\) carry zero information bits. The reported 32-bit starting budget requires explicitly declared overhead.
- At \(m=4\), the equal-MSE property depends on the carefully chosen harmonic weights.
- Exact posterior sampling provides exact marginal realism. It need not minimize structural reconstruction risk.

The interpolation control is weaker than advertised. The folded posterior retains antipodal ambiguity, making the expected \(1-\cos2\Delta\) term constant at one. Consequently **every \(\alpha>0\)** inherits the reversal. There is no interesting positive critical interpolation threshold here.

### Mundane explanation

The encoder resolves a nuisance symmetry before resolving the structural variable. A posterior sample reproduces that remaining ambiguity.

The mathematical characterization follows from established [negative-type and energy-distance geometry](https://stat.cmu.edu/~ryantibs/journalclub/sejdinovic_2013.pdf). [Yan et al.](https://proceedings.mlr.press/v162/yan22b.html) already provide important perceptual compression context.

### Deadliest baseline

**Structure-aware progressive quantization with a calibrated posterior decoder and a Bayes-optimal structural estimator.**

Optimize the ordering of direct-angle, folded-angle and PCA features under the same payload, reconstruction distortion and marginal-distribution constraint. Report separate frontiers for exact posterior sampling and deterministic Bayes estimates.

A deterministic estimator cannot be credited with satisfying a realism constraint unless it actually does.

### Cheapest decisive experiment

Use the [USC-SIPI texture database](https://sipi.usc.edu/database/database.php?volume=textures). Its 155 images include many rotated versions of the same textures. Group all such derivatives by underlying texture.

Use frozen steerable filters and structure tensors. Estimate orientation reliability before evaluating any codec. Start with empirical conditional resampling over discretized feature populations.

An empirical resampler is exact for its declared empirical population. It does not establish exactness for unseen natural images.

### PASS/KILL gates

- At least 20% reconstruction-MSE reduction under refinement.
- At least 10% structural-risk increase under an ordinary training-selected progressive ordering.
- The effect survives grouping by original source texture.
- The CND control exhibits no increase beyond 1%.
- A structure-aware ordering removes at least 80% of the excess structural risk while matching reconstruction MSE within 2%.
- A new ordering strategy beats the optimized classical ordering by at least 5% at matched realism and reconstruction distortion.

**KILL** if the effect appears only when folded-angle bits are deliberately prioritized.

**Verdict:** The most elegant mathematical curiosity in this round. Its practical research value depends entirely on showing that conventional learned compression naturally creates the problematic refinement.

---

## Blind-5 — Communicating Nonlinear Energy Transfer

**Score: 27/40 · KILL**

### Mathematics

The proposed solution satisfies all three differential equations and conserves

\[
x^2+y^2+z^2=1.
\]

For independent equiprobable signs,

\[
D_{\rm coord}(t)=1-\frac12\operatorname{sech}^2t,
\]

\[
D_{\rm inter}(t)=\operatorname{sech}^2t.
\]

The interaction wins when

\[
t>\operatorname{atanh}(1/\sqrt3)
=0.6584789485.
\]

For independent renewal intervals, with independent source resets and continuous trajectory loss per unit time,

\[
A=\frac{\mathbb E[\tanh L]}{\mathbb E[L]},
\]

\[
J_{\rm coord}=1-\frac A2,\qquad J_{\rm inter}=A.
\]

My results are as follows.

| Interval law | Coordinate | Interaction | Winner |
|---|---:|---:|---|
| \(L=1\) | 0.619203 | 0.761594 | Coordinate |
| Specified bursty mixture | 0.801262 | 0.397475 | Interaction |

Bursty improvement is **50.3939%**.

#### Global binary optimality verified

Four states admit seven nonconstant binary partitions up to label complement:

- Two coordinate partitions.
- One interaction partition.
- Four singleton-versus-three partitions.

Every singleton partition has distortion \(2/3\). Thus the claimed global optimum is correct, with a three-way partition-type tie at \(A=2/3\).

I also integrated the ODE using RK4, step \(0.02\), with 100 independent perturbations of the four initial prototypes, additive Gaussian standard deviation \(0.02\), renormalized to unit energy. I enumerated all seven binary partitions in every replicate.

- Regular intervals selected a coordinate partition in 100/100 replicates.
- Bursty intervals selected the interaction partition in 100/100 replicates.

This establishes local robustness for the four-prototype experiment. It does not establish global optimality over a continuously distributed perturbed source.

#### Hidden assumptions

The renewal argument requires a reset model or an equivalent justification for why every encoding event has the same initial distribution. The supplied trajectories approach fixed points. A continuously running system will not repeatedly present the advertised initial conditions without an additional mechanism.

The suggested sign-shuffling intervention is also defective. Independent signs remain independent after shuffling, and recomputing their product restores the interaction mechanism.

### Mundane explanation

The optimal encoder quantizes the future conditional-mean trajectory under a time-weighted norm.

This is an instance of classical indirect source coding. The underlying decomposition is discussed in the [quadratic Gaussian indirect distortion-rate literature](https://arxiv.org/pdf/1405.5329#page=12).

The burstiness dependence follows from the concavity of \(\tanh L\).

### Deadliest baseline

**Renewal-weighted trajectory-domain Lloyd quantization.**

Construct the future trajectory representation

\[
T(x)=\left\{\sqrt{\Pr(L>t)}\,\mathbb E[X_t\mid X_0=x]\right\}_{t\geq0}.
\]

Perform binary Lloyd quantization in this representation, using a causal polynomial or delay-state predictor. Include previously received messages and elapsed-time information.

On the four-point example this recovers the global optimum exactly.

Charge 17 bits per attempted update with a 16-bit header and one payload bit. Match both mean airtime and actual energy over physical time.

### Cheapest decisive experiment

Use the [experimental multi-arm pendulum benchmark](https://zenodo.org/records/6632782). The data archive is 98.6 MB. Skip its 5.2 GB video archive.

Compare regular and bursty schedules on genuine continuously evolving trajectories, with repeated injections of the same communication process. Keep independent experimental runs separate.

### PASS/KILL gates

- Instantaneous gain of the interaction bit is equivalent to zero within \(0.01L_0\).
- Coordinate coding improves regular-schedule trajectory MSE by at least 5%.
- Interaction coding improves bursty-schedule trajectory MSE by at least 10%.
- The reversal survives conditioning on previous messages and removing artificial resets.
- A proposed method improves over renewal-weighted classical trajectory VQ by at least 5%.
- Removing nonlinear predictive features reduces the interaction advantage by at least 75%.

**Verdict:** Correct and aesthetically satisfying. The strongest classical baseline essentially contains the proposed solution.

---

## Blind-6 — Failure Correlation Reverses Optimal Factorization

**Score: 33/40 · ADVANCE**

### Mathematics

Let

\[
f(r)=1-2^{-2r}.
\]

Assume the two source terminals are independent, coordinates are independent Gaussian pairs, messages are formed without inter-terminal communication, and erasures are independent of source values.

The loss with no informative messages is

\[
D_0=1+2w=1.04.
\]

For unary-only coding,

\[
D_U=1.04-0.02g.
\]

For interaction-only coding, independence gives

\[
\mathbb E[X_1X_2\mid M_1,M_2]
=\mathbb E[X_1\mid M_1]\mathbb E[X_2\mid M_2],
\]

hence

\[
D_X(q)=1.04-qg^2.
\]

I reproduced \(g=0.96223929\) using an eight-cell Gaussian quantizer with uniform thresholds and bin centroids.

| Quantity | Independent calculation |
|---|---:|
| \(D_U\) | 1.02075522 |
| \(q^*\) | 0.02078486 |
| \(D_X(0.48)\) | 0.59556613 |
| Multiplicative branch contrast | −0.44350796 |

The advertised numbers are correct.

#### Strong converse allowing asymmetric encoders

Define

\[
r_i=\frac1{32}I(X_i^{32};M_i).
\]

The unary information budget is at most \(3-r_i\).

The normalized interaction gain is bounded by the average product of the two terminals' posterior-mean explained variances. Since each explained variance lies between zero and one, this product is bounded by either factor.

This avoids assuming a uniform allocation across coordinates.

At \(q=0.001\), suppose terminal 1 allocates \(r_1\geq1.5\).

The total gain is bounded by

\[
0.00875+
\max_{0\leq r_2\leq3}
\left[0.01f(3-r_2)+0.001f(r_2)\right].
\]

Evaluating this expression gives

\[
G\leq0.01895943.
\]

The feasible unary-only code achieves

\[
G_U=0.01924478.
\]

Contradiction. Both terminals must allocate less than 1.5 bits per coordinate to \(X\).

At \(q=0.48\), suppose either terminal allocates \(r_i\leq1.5\). Then

\[
G\leq0.02+0.48f(1.5)=0.44.
\]

The feasible interaction-only code achieves

\[
G_X=0.44443387.
\]

Contradiction again.

**The majority crossing survives arbitrary nonlinear, asymmetric, finite-block encoders under the stated assumptions.**

This is the best mathematical finding in the dossier.

Two wording corrections matter.

- Crossing 1.5 bits does not prove the allocation itself moves by more than 1.5 bits between endpoints.
- The low-reliability case \(q=0.001\) has strongly **negative** failure correlation. With fixed marginal success \(0.5\), the correlation coefficient is \(4q-1\), ranging here from \(-0.996\) to \(0.92\).

### A substantially stronger classical result

The dossier's pure-branch crossing at \(q=0.020785\) is not the optimal allocation transition.

For Gaussian asymptotic coding, allow coordinated time sharing across source coordinates. A sharp classical benchmark is obtained by maximizing

\[
0.02f(3-r)+q\,\operatorname{cav}[f(r)^2],
\]

where \(\operatorname{cav}\) denotes the upper concave envelope.

This follows from the AM–GM bound on the two explained-variance factors, Gaussian RD, Jensen's inequality and aligned time sharing across terminals.

The envelope has a linear segment ending at approximately \(r=0.90633\), determined by

\[
e^y=1+2y,\qquad r=y/\ln4.
\]

My numerical optimization gives:

| \(q\) | Optimal asymptotic mean interaction allocation | Classical asymptotic distortion |
|---:|---:|---:|
| 0.001 | 0.19105 bits | 1.020299 |
| 0.480 | 2.88961 bits | 0.574483 |

The asymptotic majority crossing occurs at

\[
q_{\rm majority}=\frac{0.02}{2(1-2^{-3})}
=0.01142857.
\]

These are asymptotic results. A 32-coordinate finite-block implementation must be evaluated separately.

Even simple finite scalar quantization improves the supplied endpoints. An optimized three-bit Lloyd–Max Gaussian quantizer has \(g\approx0.96545224\), yielding \(D_X(0.48)\approx0.592593\).

At \(q=0.020785\), a two-bit interaction plus one-bit unary allocation gives distortion approximately \(1.011079\), substantially better than either supplied pure branch.

### Mundane explanation and prior-art threat

Expected value of complementary information scales with joint success probability. Expected value of independent unary information scales with marginal success probability.

The most dangerous prior art is indeed [SC-DJSCC, November 2026](https://arxiv.org/html/2611.00648v1). Its Section II already introduces joint-only parity evidence, independent channel corruption and an analytical complementary-coordinate selection threshold.

The novelty must therefore rest on:

1. Fixed marginal reliability with varying dependence.
2. Necessary changes in **all** optimal distributed encoders.
3. Finite-rate nonlinear functional reconstruction.
4. Behavior under correlated real source observations.

A neural gating demonstration alone will be redundant.

### Deadliest baseline

**Correlation-aware distributed predictive VQ with jointly optimized source partitioning and delivery-state-dependent conditional-mean reconstruction.**

Give the classical competitor:

- Separate local PCA, polynomial and canonical feature transforms.
- Coordinated allocation across terminals and feature coordinates.
- Mixed unary/interaction bit allocations.
- Offline alternating optimization of both codebooks and every delivery-state decoder.
- A shared fixed codebook and no inter-terminal signaling.
- Full knowledge of \(q\), with adaptive metadata charged when required.

Run the scalar allocation oracle and the asymptotic envelope as additional references.

The operational budget is two 96-bit payloads plus two 16-bit headers, **224 transmitted bits per attempt**. Each terminal has the same energy ceiling for every \(q\).

### Cheapest decisive experiment

Use [Middlebury Stereo Evaluation v3](https://vision.middlebury.edu/stereo/submit3/).

The quarter-resolution images require 30 MB, and the corresponding training ground truth requires another 13 MB.

First experiment:

1. Extract frozen, strictly local oriented-gradient or small convolutional descriptors.
2. Construct 32-coordinate packets containing local unary features and descriptors participating in stereo matching costs.
3. Choose a fixed disparity search range using training scenes only.
4. Evaluate the four delivery states exactly, weighted by

\[
P_{11}=P_{00}=q,\qquad
P_{10}=P_{01}=0.5-q.
\]

5. Sweep \(q\) across \(0.001,0.05,0.15,0.25,0.35,0.48\).
6. Evaluate both continuous cost-volume error and downstream disparity error.

Start with frozen descriptors. A small bottleneck should be trained only after the classical experiment establishes the effect.

**Critical transfer issue:** stereo views are correlated. One camera can contain considerable information about the other camera's features. The multiplicative target may become predictable from a single terminal.

This could erase the entire mechanism.

### Non-negotiable development gates

Define \(L_0\) as the no-message loss and let \(C_U,C_X\) denote independently optimized unary-biased and interaction-biased allocations.

| Gate | PASS requirement |
|---|---|
| Single-terminal leakage | Single-view conditional prediction explains less than 20% of the interaction target variance |
| Low joint success | \(D_{C_X}-D_{C_U}\geq0.005L_0\) at \(q=0.001\) |
| High joint success | \(D_{C_U}-D_{C_X}\geq0.05L_0\) at \(q=0.48\) |
| Allocation reversal | Optimized explicit interaction allocation below 45% at low \(q\), above 55% at high \(q\) |
| Mechanism | Multiplicative difference-in-differences magnitude at least \(0.05L_0\) |
| Additive control | Corresponding contrast inside \(\pm0.01L_0\), after controlling source correlation |
| Adaptive value | At least 5% integrated loss reduction against the best fixed allocation across the sweep |
| Classical resistance | Proposed adaptive implementation within 2% of or better than the optimized classical implementation |
| Downstream relevance | At least 3% improvement in continuous disparity error over the best fixed allocation |

For the learned encoder, allocation should be established through explicit rate-constrained branches or operational ablations. An uncalibrated neural mutual-information estimator is insufficient.

Group repeated captures and exposure variants of the same physical scene together. The 15 training pairs provide a development screen. A subsequent independent scene collection is required before making a broad empirical claim.

**KILL immediately** if the entire apparent effect is explained by single-view predictability, adaptation of the receiver alone, or unequal transmission energy.

**Verdict:** Strongest advancement. The Gaussian theory already has substance, although much of its asymptotic allocation problem is tractable classically. The genuine research opportunity lies in the correlated-source extension.

---

## Blind-7 — The Half-Cell Paradox

**Score: 24/40 · KILL**

### Mathematics

Set \(K=1/\Delta\). At the proposed width, \(K=3.5\).

Because \(64/\Delta=224\) is an integer multiple of eight, the source covers exactly 28 modulo periods. Both individual residues are uniform and independent of \(D\).

Let \(R=(M_B-M_A)\bmod8\). Its likelihood is formed from aliased triangular kernels,

\[
P(R=r\mid D=d)
=
\sum_{k\in\mathbb Z}
\left(1-\left|Kd+\alpha-r-8k\right|\right)_+.
\]

The Bayes risk is

\[
D_{\rm Bayes}
=\frac13-\sum_r
\frac{\mathbb E[D\,1_{\{R=r\}}]^2}{P(R=r)}.
\]

I integrated these pieces using exact Python rational arithmetic.

| Phase | Exact risk | Decimal |
|---|---:|---:|
| \(0\) | \(962/21609\) | 0.04451849 |
| \(1/2\) | \(38/3087\) | 0.01230969 |

Improvement is **72.3493%**. The fixed-width mathematics is correct.

### Retuning substantially weakens the result

I separately integrated the complete finite-\(W\) joint message distribution, accounting for truncated boundary cells, and numerically optimized the widths.

| Encoder | \(1/\Delta\) | Bayes MSE |
|---|---:|---:|
| Original aligned | 3.50000 | 0.04451849 |
| Original staggered | 3.50000 | 0.01230969 |
| Width-optimized aligned | ≈3.04166 | 0.01623809 |
| Width-optimized staggered | ≈3.50917 | 0.01227805 |

The original half-cell codec improves on the retuned aligned comparator by **24.19%**.

Optimizing both gives approximately **24.39%**.

The unrestricted width search need not preserve zero individual mutual information because the source interval can end partway through a modulo period. Even when restricting the aligned comparator to complete periods, \(\Delta=1/3\) achieves \(0.01646091\). The improvement then becomes 25.22%.

There is a genuine residual effect. The 72% headline is heavily dependent on the original alias-prone width.

### Mundane explanation

A periodic scalar quantizer has placed its wraparound ambiguity at the worst possible location relative to bounded difference support.

This lies directly within distributed functional quantization, coset coding and correlated-source quantizer design. Relevant references include [Misra, Goyal and Varshney](https://arxiv.org/abs/0811.3617) and [Hyper Binning](https://arxiv.org/abs/2009.12879).

### Deadliest baseline

**Jointly optimized distributed scalar functional quantization.**

Allow separate step widths, relative phase, nonuniform thresholds, periodic residue mappings, alternative bin assignments and a 64-entry Bayesian fusion table. Optimize both encoders by alternating finite-grid search with multiple initializations.

Use six payload bits and two 16-bit headers, for **38 total bits**. A fixed shared phase costs nothing. An adaptive phase index must be charged.

### Cheapest decisive experiment

Use [monthly CPI-U from FRED/BLS](https://fred.stlouisfed.org/series/CPIAUCNS).

Define the two measurements as adjacent log price-index levels and the target as their log difference. Preserve the original time ordering.

Train on earlier decades and evaluate on later contiguous periods. Use independent calendar blocks, with five-year moving-block sensitivity checks.

The economic data violate several toy assumptions, including uniform source phase, independent increments and strict bounded support. That is exactly why this is a useful falsifier.

### PASS/KILL gates

- At least 15% improvement over width-optimized aligned quantization.
- At least 5% improvement over the best classical distributed scalar competitor, or an independently proved finite-alphabet optimum.
- Individual-message explained variance below 1% for each encoder if the zero-individual-information narrative is retained.
- At least 10% improvement after training-only scale calibration across consecutive inflation regimes.
- No increase greater than 2% in upper-tail conditional MSE.

The optimized classical competitor contains the staggered configuration as a feasible point. The proposed construction cannot strictly beat a genuinely global optimum of that class.

**Verdict:** Useful quantizer-design exercise. The research claim requires a much more general structural theorem.

---

# 4. What I would actually fund

## Priority 1 — Blind-6

**Research question**

Can dependence between packet failures force optimal distributed encoders to reorganize the information they preserve, even when every individual link keeps exactly the same reliability?

This has a clean intervention, a verified finite-rate necessity result, a tractable classical benchmark and a plausible distributed-perception application.

The highest-value next theoretical problem is extending the Gaussian converse to correlated observations where interaction features are partially predictable from one terminal.

**First expenditure:** 43 MB of Middlebury data, CPU-based descriptors, exact four-state risk evaluation and classical allocation optimization.

Do not train a neural codec until the leakage, endpoint-reversal and additive-control gates pass.

## Priority 2 — Blind-1

**Research question**

Can changing the reliability of receiver side information reverse which historical observation every optimal remote encoder must preserve?

The conditional-information formulation is defensible. Its main vulnerability is geometry manufactured by an exactly orthogonal rotation.

**First expenditure:** FSDD and UCI HAR, causal feature extraction, conditional covariance estimation and classical joint lag allocation.

Do not proceed to learned temporal compression unless the old-versus-uncompressed-fresh comparison survives on held-out participants.

---

## 5. Final disposition

| Candidate | What survives the hostile review | What ultimately threatens it |
|---|---|---|
| **Blind-6** | Arbitrary distributed-encoder necessity theorem | Real-source leakage, SC-DJSCC and classical optimal allocation |
| **Blind-1** | Arbitrary remote-encoder conditional-information reversal | Sensor alignment and classical conditional prediction |
| Blind-4 | Exact structural posterior-sampling reversal | Classical CND characterization and deliberately folded features |
| Blind-5 | Global binary optimality and burstiness reversal | Trajectory-domain Lloyd quantization and artificial resets |
| Blind-3 | Strong high-reliability interactive separation | Timeout fallback and established interactive RD |
| Blind-2 | Large reproducible intermediate-rate collapse | Exact zero-extra-bit classical memory remedy |
| Blind-7 | Exact fixed-width staggered-grid advantage | Width optimization and distributed scalar quantizer design |

**Final selection: Blind-6 and Blind-1 only.**

Both remain provisional. If their respective classical real-data screens fail, I would advance **zero** candidates from this round rather than promote a weaker direction to fill the vacancy.