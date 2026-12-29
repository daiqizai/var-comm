# R37-REV — Independent Hostile Blind Adversarial Review

**Binding decision: `ZERO_ADVANCE_RECOMMENDED`**

All seven candidates contain mathematically interesting examples. None establishes a sufficiently defensible research advantage over the strongest admissible competing explanation.

I independently ran Python verification using exact rational arithmetic, exhaustive enumeration, and synthetic counterexamples. This included all **2,627,625 balanced partitions** in Blind-5, all relevant binary quantizers in Blind-4 and Blind-6, and independent checks of both channel families. I also checked the cited literature and searched for closer prior art.

No datasets were downloaded or accessed. Consequently, the real-data scores assess plausible headroom, without claiming empirical validation.

---

# 1. Executive decision table

The four scores are **Mathematical soundness / Non-triviality / Real-data headroom / Falsifiability**.

| Candidate | Math | NonTriv | Headroom | Falsif | Total | Verdict | Primary collapse mechanism | Compute |
|---|---:|---:|---:|---:|---:|---|---|---|
| Blind-1 | 7 | 4 | 4 | 7 | **22/40** | **DEFER** | Analytic expected-benefit index and ACK-based channel identification | CPU |
| Blind-2 | 7 | 4 | 4 | 6 | **21/40** | **DEFER** | Two-call dynamic programming, speculative retrieval, incomplete six-call channel law | CPU* |
| Blind-3 | 8 | 2 | 1 | 9 | **20/40** | **KILL** | Classical collider selection bias and lossless direct event coding | CPU |
| Blind-4 | 9 | 4 | 5 | 8 | **26/40** | **DEFER** | One residual-order bit reproduces the full witness; established residue processing | CPU |
| Blind-5 | 9 | 2 | 3 | 9 | **23/40** | **KILL** | Generalized-distortion VQ and an incompatible matched-confusion criterion | CPU |
| Blind-6 | 9 | 1 | 3 | 8 | **21/40** | **KILL** | Regret-vector quantization and directly overlapping 2026 prior art | CPU |
| Blind-7 | 8 | 2 | 3 | 7 | **20/40** | **KILL** | Finite-step Markov mixing and an affordable complete restart | Low GPU |

\* Blind-2 permits CPU replay with cached retrieval outputs and a fixed lightweight reader. Establishing competitive end-to-end answer quality may require additional inference resources.

**Admission count: 0/7.** Three candidates retain narrower research questions worth reconsidering after substantial reformulation. None receives an experiment slot under the specified threshold.

---

# 2. Per-candidate deep hostile audit

## Blind-1 — Predictive tracking under equal-delivery gap distributions

### Independent mathematical verification

**Frame accounting passes.**

\[
4096+8+40(128+1)=9264.
\]

The triangular probability grid contains exactly

\[
\sum_{i=0}^{15}(16-i)=136
\]

laws. Every realization contains eight gaps totaling 40 slots. Uniform circular rotation gives each slot delivery probability \(8/40\).

I independently recovered both truncated-gap moments:

\[
F_2=2-\frac p2,\qquad F_4=4-\frac{3p+q}{2}.
\]

The two dominant priorities reduce to

\[
V_T=0.5+1.6F_4,\qquad V_P=5.
\]

My recomputation gives:

| Channel | Variance | \(F_2\) | \(F_4\) | \(V_T\) | \(V_P\) | Winner |
|---|---:|---:|---:|---:|---:|---|
| Regular | 1 | 2.0 | 4.0 | 6.90 | 5.00 | T |
| Dispersed | 16 | 1.5 | 2.5 | 4.50 | 5.00 | P |
| \((3,7)\) | 4 | 2.0 | 3.5 | 6.10 | 5.00 | T |
| Equal-variance mixture | 4 | 1.9 | 3.7 | 6.42 | 5.00 | T |

The endpoint reversal is correct.

**The equal-variance intervention fails to demonstrate a decision reversal with the supplied profiles.** It changes the magnitude of the priority difference while retaining the same optimal action.

#### Buffer and delay attack

I evaluated several distinct timing conventions.

| Timing convention | Regular T/P | Dispersed T/P | Reversal survives? |
|---|---:|---:|---|
| Original \(k=0,\ldots,G-1\) | 6.9 / 5 | 4.5 / 5 | Yes |
| Truncated \(G-1\) playback | 6.0 / 4 | 3.6 / 4 | Yes |
| One-slot-aged update, \(k=1,\ldots,G\) | 5.3 / 5 | 3.7 / 5 | Yes |
| Two-slot-aged update, \(k=2,\ldots,G+1\) | 3.7 / 5 | 2.9 / 5 | **No** |

The advertised one-slot calculation passes. Its robustness is narrow. A two-slot shift eliminates the mechanism for these profiles.

#### Additive-impossibility certificate

The dossier omits the full three-state action table. I can nevertheless reconstruct a valid certificate by cyclically assigning the transient and persistent roles:

| Source state | Regular winner | Dispersed winner |
|---|---|---|
| \(X_1\) | A | B |
| \(X_2\) | B | C |
| \(X_3\) | C | A |

For additive scores, define

\[
\delta_a=h_a(H_R)-h_a(H_D).
\]

Strict preference reversals require

\[
\delta_A>\delta_B,\quad
\delta_B>\delta_C,\quad
\delta_C>\delta_A,
\]

which is impossible.

I checked all six strict orderings. None satisfies all three constraints.

**Qualification.** This proof requires fixed action identities and genuine strict winners. Allowing duplicated action aliases with channel-dependent availability, or arbitrary input-dependent tie-breaking, defeats the claimed generality.

More importantly, excluding additive scores leaves an elementary analytic solution:

\[
s_i(X,H)=\sum_k r_i(k;X)\Pr_H(G>k).
\]

This is a short inner product between the predicted benefit trajectory and a survival curve.

#### Newly identified failure — marginal gaps are insufficient

The channel draws gaps without replacement after forming the block. Past ACKs therefore change the conditional law of future gaps.

Consider the dispersed endpoint, starting at a successful slot. After observing three consecutive completed nine-slot gaps, four short gaps and one long gap remain.

The next-gap priorities become

\[
V_T=\frac{4(1.7)+7.3}{5}=2.82,\qquad
V_P=\frac{4+9}{5}=2.60.
\]

**Transient now wins under the very distribution ID for which the marginal witness selects persistent.**

The correct index requires the posterior remaining-gap law, finite-horizon position, and relevant ACK history. Even that index establishes a one-success-horizon decision unless the effect of the current update disappears at the next success.

The endpoint laws also have disjoint gap supports. A controller deprived of the ID can identify the endpoint from one complete observed inter-success gap.

#### Effect-size attack

Transient wins on **124 of 136** grid points.

Under uniform weighting of the laws, the expected improvement over always selecting transient is only

\[
0.0178431
\]

in the witness's benefit units, approximately **0.306% of the always-transient expected benefit**.

This does not directly bound tracking-error improvement. It does establish that the endpoint reversal exaggerates the typical decision opportunity on the supplied grid.

#### Linear-coding bound

The narrow theorem is correct.

For independent uniform binary coordinates \(X\) and a linear packet \(AX\), a coordinate is exactly determined iff its unit vector belongs to the row space of \(A\). Otherwise its conditional marginal remains uniform. At most \(\operatorname{rank}(A)\le b\) coordinates can be resolved.

I exhaustively checked every binary linear map on four coordinates with one, two, and three output bits. The maximum recovered counts were one, two, and three.

The extension to general compression is unsupported. I constructed a nonlinear counterexample using the 15-coordinate binary Hamming code with 2,048 reproduction points. Encoding the nearest codeword uses 11 bits. With conditional-mean reconstruction:

\[
\mathrm{MSE}_{\rm nonlinear}
=15\frac1{16}\frac{15}{16}
=\frac{225}{256}
<1
=\mathrm{MSE}_{\rm systematic}.
\]

I verified all 32,768 input vectors and all 2,048 equally sized quantization cells.

The linear theorem also requires fresh independent innovations conditional on decoder knowledge. Previous received equations, correlated track innovations, and predictive side information require separate analysis.

### Simpler explanation and prior art

This is value-of-information scheduling with a random holding time. The expected benefit is an analytically computable scheduling index.

Relevant prior art includes [Wiener remote estimation under random delay](https://arxiv.org/abs/1707.02531), [general age-cost Whittle scheduling](https://arxiv.org/abs/1908.10438), and the closer [multi-source signal-aware Gauss–Markov Whittle policy](https://arxiv.org/abs/2305.04809). [Sun and Cao's 2024 hidden-Markov channel scheduling work](https://doi.org/10.1109/LCSYS.2024.3501359) also combines channel estimation with an MDP.

These do not establish an identical theorem for the proposed finite block. They make comparison against posterior-aware scheduling mandatory.

The retrieved literature record for [2610.41145](https://arxiv.org/abs/2610.41145) concerns tracked-radar hardware sparsity. Its relevance to this scheduling novelty is weak. I could verify its subject through indexed excerpts, but direct full-text retrieval failed.

### Most lethal baseline and cheapest falsification

Use an ACK-conditioned benefit index with a Kalman error-covariance rollout, supplemented by a short finite-horizon dynamic program. Give it the identical packet budget and channel information.

Compare against both an ID-aware and an ACK-only implementation. The primary diagnostic is the frequency with which the learned controller improves upon the analytic conditional index.

If the gain disappears after that comparison, the original mechanism is explained.

The [AV2 motion-forecasting documentation](https://www.argoverse.org/av2.html) confirms 11-second scenarios at 10 Hz. The 40-slot experiment occupies only four seconds at that rate. Initialization, track appearance, velocity quantization, and the object identifier must all be explicitly accommodated.

### Score and verdict

**7/10 + 4/10 + 4/10 + 7/10 = 22/40 — DEFER**

Valid endpoint mathematics earns credit. Conditional channel dynamics undermine the stated priority rule, and the opportunity is sparse across the full grid. An inexpensive meaningful experiment remains possible after reformulation.

---

## Blind-2 — Serial delay correlation flipping multi-hop retrieval graphs

### Independent mathematical verification

**Frame accounting passes.**

\[
8+97(6)+6(256+8192)=51{,}278.
\]

Writing \(a=\gamma^4=1/2\) and \(b=\gamma^{16}=1/16\),

\[
m=\frac{a+b}{2}=\frac9{32},
\]

\[
J(q)=q(a^2+b^2)+(1-2q)ab
=\frac1{32}+\frac{49}{256}q.
\]

I checked all 33 grid laws.

#### Witness 1

| \(q\) | \(J(q)\) | A | B | Parallel | Duplicate A |
|---|---:|---:|---:|---:|---:|
| \(1/16\) | 0.043213 | 1.340332 | 1.231934 | 0.843750 | 0.945313 |
| \(1/4\) | 0.079102 | 1.986328 | 2.021484 | 0.843750 | 0.781250 |
| \(7/16\) | 0.114990 | 2.632324 | 2.811035 | 0.843750 | 0.617188 |

The root crossover is exactly

\[
q^\star=\frac{10}{49}.
\]

I also allowed the second request to redirect to the competing root at tick four upon observing a slow first response. For the given rewards, completing the original continuation remains optimal for A and B. The root reversal survives this specific attack.

The three-action cyclic certificate can be constructed by permuting the root roles across three source states, using the same strict-inequality argument as Blind-1.

The 33-action construction is valid **if**

\[
r_i=J(q_i)/m.
\]

Then

\[
U_i=\mathrm{constant}-m\left(r_i-\frac{J(q)}m\right)^2.
\]

All 33 actions win somewhere. My enumeration confirmed it.

However, the smallest neighboring-action advantage at a grid point is only

\[
\frac{2401}{134217728}
\approx 1.79\times10^{-5}
\]

in unnormalized utility.

A 33-entry table reproduces this entire construction.

#### Witness 2

For the contingent policy,

\[
U_{\mathrm{adapt}}
=m+\frac{11}{64}+\frac7{16}q.
\]

Independent case enumeration gives:

| \(q\) | Immediate parallel | Contingent | Pure chain |
|---|---:|---:|---:|
| \(1/16\) | 0.562500 | 0.480469 | 0.410889 |
| \(1/4\) | 0.562500 | 0.562500 | 0.518555 |
| \(7/16\) | 0.562500 | 0.644531 | 0.626221 |

The switch occurs exactly at independence, \(q=1/4\).

At the high-correlation endpoint, after removing the common response-delay factor, a one-tick hold gives

\[
m+\gamma\left(\frac{11}{64}+\frac7{16}q\right)
=0.586732.
\]

This passes.

A two-tick hold gives **0.538129**, below parallel's 0.5625. The topology reversal again has limited timing tolerance.

#### Hidden problem 1 — utility normalization

The stated anytime score is naturally bounded between zero and one. Several synthetic utilities exceed one.

A valid embedding requires a common scale or an explicit mapping from retrieved information to answer quality.

For example, dividing the second witness's rewards by its maximum cumulative reward of four makes the utilities compatible with a bounded score. Across uniformly weighted grid laws, the benefit of channel adaptation over the best fixed topology then becomes only **0.5282 percentage points**.

For the first root comparison, normalizing by 23 produces an average gain of approximately **0.0935 percentage points** over the better fixed root.

Neither value reaches the proposed one-percentage-point gate. These calculations concern the supplied witnesses, without imposing a bound on real HotpotQA gains.

#### Hidden problem 2 — six-call channel is underdetermined

This is the most important mathematical defect.

The specified adjacent-pair distribution does not determine the joint distribution of six delays.

I constructed two 256-episode replay ensembles, each matching **every adjacent pair's exact empirical counts** at all five transitions. They differ substantially in higher-order behavior.

| \(q\) | Ensemble A, six fast calls | Ensemble B, six fast calls |
|---|---:|---:|
| \(1/16\) | 0/256 | 16/256 |
| \(1/4\) | 0/256 | 64/256 |
| \(7/16\) | 48/256 | 112/256 |

The construction allocates the required number of same-delay transitions within each current-delay group, changing which histories receive those transitions.

All six request-index marginals remain balanced.

Consequently, setting \(q=1/4\) only guarantees adjacent independence. It does not establish mutual independence of six requests. A genuine IID knockout is available by including each of the 64 delay sequences four times.

There is a further operational ambiguity. Correlation indexed by launch order can behave very differently from correlation indexed by elapsed wall-clock time, especially for simultaneous requests.

### Simpler explanation and prior art

For two calls this is a small partially observed decision problem with a single informative observation at tick four. The graph switch follows from comparing a handful of affine functions of \(q\).

Classical [hedged requests](https://research.google/pubs/the-tail-at-scale/) already establish the value of delaying speculative work. More directly, [SpecHop, 2026](https://arxiv.org/abs/2605.21965) analyzes speculative multi-hop retrieval with asynchronous verification. [Hybrid Deep Searcher](https://arxiv.org/abs/2508.19113) addresses combinations of parallel and sequential search.

The cited [ActiveForager](https://arxiv.org/abs/2611.24267v2), [DynaFlow](https://arxiv.org/abs/2610.34467v2), and [deadline-constrained multi-evidence retrieval study](https://arxiv.org/abs/2612.36494) are relevant neighboring work. None of their verified descriptions establishes this exact matched-marginal reversal.

There is a legitimate systems question here. Its proposed expressiveness justification is weak.

### Most lethal baseline and cheapest falsification

Use a small exact planner that receives the same estimated direct and continuation utilities, delay posterior, and retrieval candidates as the proposed AI. Include speculative second-hop title prediction, optimized delayed hedging, and server-side bundling within the same response bytes.

The [HotpotQA documentation](https://hotpotqa.github.io/) distinguishes the FullWiki questions from the processed Wikipedia corpus. Replaying only the supplied question contexts would not faithfully establish full-corpus retrieval difficulty.

A cheap diagnostic is the fraction of questions where the first retrieved passage actually reveals a useful address that neither the title catalog nor a speculative predictor already exposed.

If that fraction is negligible, the proposed reasoning-graph mechanism has little remaining leverage.

### Score and verdict

**7/10 + 4/10 + 4/10 + 6/10 = 21/40 — DEFER**

Both two-request examples survive recomputation. The six-call experiment lacks a uniquely defined channel, the bounded-score interpretation reduces the apparent headroom, and straightforward dynamic programming handles the synthetic decisions.

---

## Blind-3 — Selection-induced dependence under perfect marginal calibration

### Independent mathematical verification

The packet budget is exact:

\[
32(2+6)=256.
\]

A notation qualification is necessary. The original quantizer satisfies \(w(0)=w(1)=1\) for literal symbols zero and one. The binary witness's value one must represent the high-priority bin, such as original symbol 56.

With that interpretation,

\[
P(M)=\frac17\left(\frac13+\frac4{24}+\frac2{45}\right)
=\frac7{90}.
\]

The posterior is exactly

\[
P(X,Y\mid M)=
\frac1{98}
\begin{pmatrix}
60&15\\
15&8
\end{pmatrix}.
\]

The odds ratio changes from \(1/2\) to \(32/15\).

The general identity is also correct:

\[
\mathrm{OR}_M
=\mathrm{OR}_0\frac{(c+d)^2}{c(c+2d)}.
\]

For this example, the multiplicative factor is \(64/15\), giving a log-odds shift of 1.450833.

#### Exact marginal recalibration

Let \(m=23/98\) and \(z=Q(1,1)\). Preserving the original odds ratio imposes

\[
\frac{z(1-2m+z)}{(m-z)^2}=\frac12.
\]

Solving gives

\[
z=\sqrt{(1-m)^2+m^2}-(1-m)
=0.0351779044.
\]

The true probability is \(8/98=0.0816326531\).

**The numerical witness passes.**

#### Newly identified metric problem

I independently calculated the expected logarithmic losses in nats.

| Evaluation target | Marginally calibrated | Full likelihood | Relative reduction |
|---|---:|---:|---:|
| Four-outcome joint distribution | 1.115372 | 1.079481 | **3.218%** |
| Binary event \(X=Y=1\) | 0.306140 | 0.282739 | **7.644%** |

The proposed 5% gate passes for the binary conjunction and fails for complete joint-distribution log-loss.

The evaluation target therefore materially changes the conclusion.

Also, the sign reversal requires sufficient selection interaction. For \(\mathrm{OR}_0=1/2\),

\[
\frac{d}{c}>1+\sqrt2.
\]

Aggregation over multiple priority levels and heterogeneous temporal contexts need not retain the binary witness's magnitude.

### Simpler explanation and prior art

For arbitrary selection probabilities \(s_{xy}\),

\[
\mathrm{OR}_{\mathrm{selected}}
=\mathrm{OR}_{\mathrm{prior}}
\frac{s_{11}s_{00}}{s_{10}s_{01}}.
\]

This is the classical selection-bias identity. Multiplicative row and column recalibration preserves odds ratios by elementary cancellation.

The more recent [relationship between collider bias and log-additive interactions](https://journals.sagepub.com/doi/10.1177/09622802241306860) addresses precisely the mechanism behind the proposed shift. Earlier work on [directions of selection bias](https://www.sciencedirect.com/science/article/pii/S0167715217300445) also derives selection-induced odds-ratio decompositions.

The cited [2026 mask-adaptive conformal paper](https://arxiv.org/abs/2611.01724v2) addresses a related missing-data problem. Its existence does not establish novelty for the binary selection identity.

### Most lethal baseline — direct categorical transmission

This candidate faces a structural impossibility under its stated event objective.

A complete sequence of 96 ternary categories requires

\[
\left\lceil96\log_2 3\right\rceil=153
\]

bits. It leaves 103 refinement bits.

The receiver can recover every categorical joint event exactly, including any designated conjunction of two categories. Its event log-loss is zero under deterministic ground truth.

Even six categories per reading fit:

\[
\left\lceil96\log_2 6\right\rceil=249.
\]

If the sampled indices must also be reconstructed, the ternary categories and 32 ternary indices jointly require only

\[
\lceil128\log_2 3\rceil=203
\]

bits.

A competing codec would need additional obligations, such as exact high-resolution sampled values, to change this conclusion. Such obligations are absent from the stated comparison.

The full likelihood correction itself is inexpensive. Conditional on a known prior, the omitted-symbol pair has just 4,096 configurations.

### Cheapest falsification

Evaluate event prediction and full-symbol reconstruction separately against the direct categorical codec and an exact joint-likelihood decoder. The categorical-event superiority claim already fails analytically.

For residual experiments, the [UCI documentation](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) identifies pre-activation zeros and daylight-saving artifacts. These can create spurious rare-event and dependence patterns.

### Score and verdict

**8/10 + 2/10 + 1/10 + 9/10 = 20/40 — KILL**

The probability calculation is sound. The central statistical mechanism is established prior art, and the equal-bit direct answer defeats the specified event objective.

---

## Blind-4 — Composable rainflow fatigue residue quantization

### Independent mathematical verification

I independently implemented four-point rainflow extraction with plateau removal, reversal extraction, closed-cycle deletion, and cubic half-cycle residual damage.

The exact results are:

| Left block | Local damage | Joined with \(-4\) | Joined with \(+4\) |
|---|---:|---:|---:|
| A0 | 198 | 356 | 275 |
| A1 | 199 | 357 | 276 |
| B0 | 198 | 320 | 311 |
| B1 | 199 | 321 | 312 |

All eight joined-damage values pass.

The ordered residual ranges are

\[
R_A=(1,3,5,6,3),\qquad
R_B=(3,6,5,3,1).
\]

Their sorted versions coincide.

I exhaustively evaluated all seven nontrivial binary partitions of the four left blocks, using conditional-mean reconstruction and an informative right-hand bit.

| Left partition | Source SSE | Joined-damage MSE |
|---|---:|---:|
| Encode \(u\) | **10** | 324 |
| Encode A/B | 11 | **0.25** |
| Any singleton against three | 14 | \(1297/6\) |
| Crossed diagonal | 21 | \(1297/4\) |

The proposed ratio is exact:

\[
324/0.25=1296.
\]

This is a valid finite-rate separation between waveform fidelity and joined-functional fidelity.

#### Lethal counterexample — one ordinary residual-order bit

Consider the following encoder:

\[
b_x=\mathbf 1\{\text{last residual range}>2\}.
\]

For A the last residual range equals three. For B it equals one.

This single bit reproduces the proposed optimal left partition exactly. The right encoder sends the sign of its constant block.

The resulting joined-damage MSE is **0.25**, with no learned continuation dictionary and no alternating training.

Indeed, writing \(s=+1\) for the negative right block and \(t=+1\) for A, the entire witness admits the representation

\[
F(x\Vert y)=315.5+u+(22.5+18t)s.
\]

The useful interaction is a single product \(ts\). The optimal one-bit left encoder simply preserves \(t\).

The sorted-histogram knockout correctly destroys this information. It cannot distinguish the proposed general method from a conventional ordered-residue summary.

There is another qualification to the headline comparison. The 324 MSE assumes the right-block sign remains available. A strictly local-damage-only encoder on the right sees zero damage for both constant blocks. With the left bit encoding \(u\), that more restrictive baseline has MSE **830.25**.

#### Boundary interaction is an inadequate standalone diagnostic

I computed the proposed interaction ratio for the witness:

\[
H_{\mathrm{boundary}}=38.1270\%.
\]

A large ratio can coexist with a trivial representation.

For example, take two contiguous monotone ramps,

\[
x=(0,1),\qquad y=(1,2).
\]

Then \(F(x)=F(y)=0.5\), \(F(x\Vert y)=4\), and \(I=3\). The boundary interaction ratio is 75%, although endpoints determine the entire calculation.

The relevant empirical opportunity is the remaining error conditional on cheap ordered boundary summaries.

### Simpler explanation and prior art

This is distributed functional quantization of two blocks whose relevant state is an ordered stack of unresolved reversals.

Classical [distributed functional quantization](https://arxiv.org/abs/0811.3617) establishes the broader distinction between source fidelity and function fidelity. [Marsh et al.'s rainflow residue study](https://strathprints.strath.ac.uk/54828/1/Marsh_etal_IJF2016_Rainflow_residue_processing_techniques_for_accurate_fatigue_damage.pdf) explicitly treats chronological residual concatenation.

I found especially relevant 2026 prior art omitted from the dossier. [Sub-minute fatigue monitoring for enhanced lifetime assessment of wind turbines](https://wes.copernicus.org/articles/11/3841/2026/wes-11-3841-2026.html) compares residual-preserving reconstruction and reduced-information extrema sequences using measured strain data. It directly increases the burden of establishing novelty for the proposed compression method.

I also verified the full HTML of [He and Yu, 2612.27765v1](https://arxiv.org/html/2612.27765v1). Its append-observational distortion framework substantially overlaps the general continuation-aware compression motivation. Rainflow's ordered residual state is mathematically different from softmax partition accumulation, leaving potential room for a domain-specific result.

### Most lethal baseline and cheapest falsification

The strongest comparison consists of:

- Quantized closed damage plus ordered residual turning points.
- Quantized endpoints, extrema and a small number of largest **ordered** residual ranges.
- A direct two-encoder quantizer trained on joined damage.
- A compact boundary-summary regression model with the same serialized bit budget.

The cheap diagnostic is the residual conditional variance of the joined functional after those summaries are supplied.

The [bridge data publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC10641142/) confirms 64 openings, 200 Hz sampling and measurements spanning a documented fracture. Each proposed block lasts 5.12 seconds. Generalization across openings and structural regimes is essential. Thousands of overlapping blocks from one opening cannot supply independent evidence.

The one-bit witness also sits outside the proposed real-data rate grid. At 8–64 bits per encoder, preserving several relevant boundary features becomes much easier. The shared header contributes another two bits per record on average.

### Score and verdict

**9/10 + 4/10 + 5/10 + 8/10 = 26/40 — DEFER**

The finite-rate mathematics is unusually clean. The proposed method has no demonstrated advantage over elementary ordered-residue coding, and the recent fatigue literature materially weakens the novelty argument.

The remaining research question concerns whether a small bit budget is insufficient for conventional ordered residues yet sufficient for a substantially better functional representation.

---

## Blind-5 — Concentrating identity errors to preserve complete bibliographies

### Independent mathematical verification

The matched-error witness passes.

The star and triangle contingency matrices are respectively

\[
M_S=
\begin{pmatrix}
1&1&1&1\\
1&3&0&0\\
1&0&3&0\\
1&0&0&3
\end{pmatrix},
\qquad
M_T=
\begin{pmatrix}
2&1&1&0\\
1&2&1&0\\
1&1&2&0\\
0&0&0&4
\end{pmatrix}.
\]

I verified both the original-label error count and the minimum error after optimally matching cluster labels.

| Statistic | Star | Triangle |
|---|---:|---:|
| Minimum misassigned records | 6 | 6 |
| TP pairs | 9 | 9 |
| FP pairs | 15 | 15 |
| FN pairs | 15 | 15 |
| Complete lookup | 0% | 25% |

#### Exhaustive 8-bit recomputation

I generated every balanced partition by recursively selecting the four-set containing the smallest remaining record, using lexicographically ordered companions. I used the stated modular ranks for the 256 codewords.

The count is exactly

\[
N=\frac{16!}{(4!)^4 4!}=2{,}627{,}625.
\]

My independent enumeration produced:

| Exact clusters obtained by task encoder | Exact clusters obtained by pairwise encoder | Number of source partitions |
|---:|---:|---:|
| 0 | 0 | 231,122 |
| 1 | 0 | **327,504** |
| 1 | 1 | 2,016,981 |
| 2 | 2 | 51,762 |
| 4 | 4 | 256 |

Therefore:

| Quantity | Recomputed result |
|---|---:|
| Pairwise encoder | 20.18485324% |
| Task encoder | 23.30082299% |
| Absolute advantage | **3.11596974 pp** |
| Strict winning partitions | **327,504** |

The reported enumeration is correct.

The union-bound ceiling also passes. A fixed balanced codeword shares at least two clusters with exactly

\[
6(35-1)+1=205
\]

balanced source partitions. Sharing three implies sharing four. Consequently,

\[
\mathbb E[U]\le
\frac14\left(1+\frac{256(205+2)}{N}\right)
=25.50418153\%.
\]

#### Independent stronger 8-bit codebook

I constructed an alternative codebook without learning.

Fix the first seven records as a reference subset. Traverse the same modular partition sequence. Retain a partition when:

1. Exactly three of its four clusters intersect that reference subset in an odd number of records.
2. None of its four clusters has appeared in an already accepted partition.

Stop at 256 accepted codewords. The procedure terminates at modular sequence index 17,128 and covers 1,024 distinct four-sets. The original codebook covers 826.

I then repeated the complete exhaustive evaluation.

| Codebook | Pairwise encoder | Complete-lookup encoder |
|---|---:|---:|
| Supplied | 20.18485% | 23.30082% |
| Simple parity construction | **21.56974%** | **24.74077%** |

The alternative task encoder gains **1.4400 pp** over the supplied task encoder and lies only 0.7634 pp below the stated ceiling.

The pairwise-versus-task gap persists. This confirms the metric mismatch while demonstrating substantial dependence on an arbitrary reproduction dictionary.

#### Internal inconsistency in the matched-confusion gate

The pairwise encoder uses task-favorable tie-breaking.

Let \(c_P\) maximize pairwise agreement and then maximize task utility among tied candidates. Let \(c_U\) maximize task utility.

If both codewords have identical pairwise confusion counts, then their pairwise scores coincide. Therefore \(c_U\) belongs to the pairwise-optimal tie set whenever \(c_P\) does.

The tie-breaking rule implies

\[
U(c_P)\ge U(c_U).
\]

Task optimality supplies the reverse inequality. Hence

\[
U(c_P)=U(c_U).
\]

**A strict gain between these two encoders at identical pairwise confusion counts is impossible.**

The star-versus-triangle intervention can demonstrate that two arbitrary reconstructions have different utility at matched confusion counts. It cannot establish that the specified task encoder strictly improves over the task-favorably tie-broken pairwise encoder within such ties.

### Simpler explanation and prior art

For a fixed reproduction dictionary, the proposed algorithm is nearest-neighbor vector quantization under distortion

\[
d(\pi,\hat\pi)=1-U(\pi,\hat\pi).
\]

General distortion measures have been part of [vector quantizer design since Linde, Buzo and Gray](https://people.videolan.org/~tmatth/papers/LBG.pdf).

The [S2AND benchmark](https://arxiv.org/abs/2103.07534) establishes a realistic disambiguation setting. A closer recent study, [A precision-driven evaluation protocol for author name disambiguation, 2026](https://arxiv.org/abs/2610.13415), explicitly studies structural errors obscured by aggregate pairwise metrics.

The finite combinatorial example is valuable as an evaluation diagnostic. The communication algorithm is standard risk minimization.

### Most lethal baseline and cheapest falsification

The direct answer baseline is stronger than initially apparent.

There are 120 arbitrary pairs and 120 contiguous intervals of length at least two. Fifteen two-element intervals overlap those sets. Including the all-singleton reconstruction gives

\[
120+120-15+1=226
\]

possible codewords, within eight bits.

That codec exploits naturally ordered blocks and the contribution of singleton authors. A 52-partition prefix dictionary with four suffix rules also fits.

The cheapest meaningful real-data diagnostic is to compare against those codecs and directly optimized codebooks across genuinely unequal author-size distributions, with ordering fixed independently of the ground truth.

### Score and verdict

**9/10 + 2/10 + 3/10 + 9/10 = 23/40 — KILL**

The enumeration is fully reproducible. The gain is a standard consequence of changing the distortion measure. A portion of the proposed admission criterion is mathematically incompatible with its tie-breaking rule.

---

## Blind-6 — Compressing counterfactual off-policy losses in optimal stopping

### Independent mathematical verification

For terminal rewards \(x,y\), the five effective policy values are

\[
V=\left(
14,\,
13,\,
\frac{x+13}{2},\,
\frac{13+y}{2},\,
\frac{x+y}{2}
\right).
\]

Subtracting each from the row maximum reproduces the complete regret matrix:

| Client | S | SS | WS | SW | WW |
|---|---:|---:|---:|---:|---:|
| A | 11 | 12 | 18 | 0 | 6 |
| B | 5 | 6 | 0 | 12 | 6 |
| C | 0 | 1 | 7 | 1.5 | 7.5 |
| D | 0 | 1 | 1.5 | 7 | 7.5 |

The claimed policy counts also pass:

\[
5^2=25,\qquad \binom{25}{4}=12650.
\]

#### Exhaustive dictionary verification

I evaluated every two-policy dictionary, both with unrestricted assignment and with C and D forced to share a message.

| Dictionary | Unrestricted regret | Restricted regret |
|---|---:|---:|
| S, SS | 4.000 | 4.000 |
| S, WS | 2.750 | 2.750 |
| S, SW | 1.250 | **1.250** |
| S, WW | 2.750 | 2.750 |
| SS, WS | 3.500 | 3.500 |
| SS, SW | 2.000 | 2.000 |
| SS, WW | 3.500 | 3.500 |
| WS, SW | **0.750** | 2.125 |
| WS, WW | 3.625 | 3.625 |
| SW, WW | 3.625 | 3.625 |

The 40% regret reduction is exact.

I also enumerated all seven source partitions. The unique minimum source SSE is \(1108/3\), obtained by isolating A, with resulting optimal policy regret 1.25.

The two-bit version of this four-client witness has zero regret because three distinct optimal policies suffice.

#### Lethal one-bit baseline

Send

\[
b_i=\mathbf 1\{y_i>x_i\}.
\]

Decode to SW if the bit equals one and WS otherwise.

This groups A with C and B with D, reproducing mean regret **0.75** exactly. Its implementation requires only one comparison between terminal conditional rewards.

The witness successfully excludes an encoder that deliberately discards all inferior-action information. It provides no advantage over a primitive counterfactual summary.

#### Knockout qualification

Suppose the inferior-action gaps of C and D are replaced by a common gap \(g\), so both terminal rewards become \(13-g\).

Then the optimum regret is

\[
R^*(g)=\min\left\{1.25,\;0.5+\frac g4\right\}.
\]

My enumeration confirms:

| Common gap \(g\) | Optimal mean regret |
|---:|---:|
| 1 | 0.75 |
| 2 | 1.00 |
| 3 | 1.25 |
| 6.5 | 1.25 |
| 12 | 1.25 |

The pooled original gap is 6.5, for which the stated result holds.

Replacing gaps by an unspecified common value does not universally restore the numerical regret of 1.25. It does eliminate the C/D information distinction.

### Simpler explanation and decisive prior art

With clients indexed by \(i\), candidate policies by \(j\), and regret matrix \(R\), the optimization is

\[
\min_{\substack{S\subseteq\{1,\ldots,M\}\\|S|\le K}}
\sum_iw_i\min_{j\in S}R_{ij}.
\]

This is discrete facility location with arbitrary service costs. It is a generalized \(k\)-median problem. Restricting facilities to observed representatives would give the familiar medoid formulation.

Earlier related work includes [decision-based scenario clustering using opportunity costs](https://ideas.repec.org/a/spr/annopr/v315y2022i2d10.1007_s10479-020-03843-x.html), [Smart Predict, then Optimize](https://arxiv.org/abs/1710.08005), and [Interpretable Optimal Stopping](https://arxiv.org/abs/1812.07211).

**A much closer prior-art collision emerged during this review.**

[Task-Sufficient Contraction: Source Selection for Machine Information Interfaces, arXiv:2610.08884](https://arxiv.org/pdf/2610.08884) develops a regret-complete representation that preserves decision-compression performance. Its discussion explicitly identifies the insufficiency of a shared optimal action when inferior actions incur different regrets.

I checked the relevant full-text passages. The overlap is direct.

A provisioned deterministic stopping policy is simply one available action at the provisioning stage. The candidate's regret vector is exactly the relevant decision-loss representation in that reduction.

The stopping example supplies an application of the broader principle.

### Additional real-data failure

The synthetic restricted encoder depends on C and D having exactly identical summaries.

With continuous empirical client rewards, an optimal-value scalar can be almost surely unique across clients. An unrestricted lookup on those scalar values can memorize arbitrary client assignments in sample.

Thus the proposed restricted-versus-unrestricted gap becomes ill-defined as a generalization experiment unless the restricted encoder class, summary precision, and unseen-client evaluation are specified.

The [electricity data documentation](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) also establishes that measured loads are powers in kW, requiring conversion for energy-based rewards. Credit construction and the causal timing of ramp observation remain unspecified.

### Most lethal baseline and cheapest falsification

Exhaustively optimize the full regret matrix and compare it against:

- The sign of the difference between conditional terminal rewards.
- A small vector of estimated action advantages.
- Optimal reassignment to frequently occurring policies.
- Direct optimized facility selection.

Use historical observations to determine assignments and later observations to measure regret.

The key test is whether any proposed new representation improves upon direct regret optimization or offers a demonstrable computational, statistical, or communication advantage. The stated optimization cannot outperform its own exact facility-location solution.

### Score and verdict

**9/10 + 1/10 + 3/10 + 8/10 = 21/40 — KILL**

The counterexample is correct and pedagogically effective. Both the representation principle and optimization problem have close established counterparts. The additional 2026 paper substantially removes the remaining novelty argument.

---

## Blind-7 — First-packet latent hypothesis persistence in progressive diffusion

### Independent mathematical verification

The frame is exactly

\[
60+2(1+160)+2=384\text{ bits}.
\]

The posterior odds are

\[
O_0=3,\quad O_A=9,\quad O_B=1/9,\quad O_{AB}=1/3.
\]

Consequently,

\[
q_A=0.9,\qquad q_B=0.1,\qquad q_{AB}=0.25.
\]

This requires conditional independence of packet observations given the latent hypothesis.

For a binary symmetric corruption channel followed by exact conditional posterior sampling, the update on the probability of state one is affine. The contraction coefficient is

\[
\rho=\frac{(1-2\epsilon)^2q(1-q)}{m(1-m)}.
\]

With \(\epsilon=0.05\),

\[
m=\frac{11}{40},\qquad
\rho=\frac{243}{319}.
\]

I directly implemented the two conditional posterior branches and iterated their transition kernel.

| Quantity | Recomputed value |
|---|---:|
| A then B | 0.6271764232 |
| B then A | 0.1629592870 |
| Correct posterior | 0.2500000000 |
| Order discrepancy | **46.42171362 pp** |

The central order-dependence witness passes.

#### Brier-loss correction

Let \(x_A,x_B\) denote the two resulting probability predictions. The reported quantity is

\[
\frac{(x_A-x_B)^2}{4}=0.0538743874.
\]

This measures the excess squared loss from randomizing arrival order relative to using the average of the two predictions.

The actual mean excess Brier loss relative to the correct posterior is

\[
\begin{aligned}
\frac{(x_A-q)^2+(x_B-q)^2}{2}
&=\frac{(x_A-x_B)^2}{4}\\
&\quad+\left(\frac{x_A+x_B}{2}-q\right)^2\\
&=0.0538743874+0.0210446826\\
&=\boxed{0.0749190700}.
\end{aligned}
\]

The complete expected binary Brier loss is approximately 0.262419, compared with Bayes risk 0.1875.

This distinction matters. An order-invariant but systematically biased reconstruction can eliminate the reported discrepancy while retaining calibration error.

These calculations also require probability predictions. Scoring individual sampled binary reconstructions gives a different expected loss.

#### Mixing and restart attack

The exact order gap is

\[
\Delta_K=0.8\left(\frac{243}{319}\right)^K.
\]

| Denoising transitions | Order gap |
|---:|---:|
| 1 | 60.94 pp |
| 2 | 46.42 pp |
| 4 | 26.94 pp |
| 6 | 15.63 pp |
| 8 | **9.07 pp** |
| 10 | 5.26 pp |

At \(\epsilon=0.5\), the transition coefficient becomes zero. A single exact posterior-sampling step eliminates order dependence and reaches the correct posterior in the binary construction.

The supplied positive-control intervention therefore contains its own complete solution.

### Simpler explanation and prior art

The witness is an exact two-state data-augmentation Markov chain initialized from different distributions. Its entire effect follows from the nonstationary component associated with its second eigenvalue.

Classical [Gibbs sampler covariance and convergence theory](https://www2.stat.duke.edu/~scs/Courses/Stat376/Papers/ConvergeRates/GibbsSampling/LiuWongKongBiometrika1994.pdf) provides the appropriate mathematical framework.

Warm-starting diffusion trajectories using partial forward noise and subsequent denoising already appears explicitly in [Planning with Diffusion for Flexible Behavior Synthesis, 2022](https://proceedings.mlr.press/v162/janner22a/janner22a.pdf). [SDEdit](https://arxiv.org/abs/2108.01073) is also relevant.

More recent [Sequential Bayesian Flow Matching, 2026](https://arxiv.org/abs/2602.05319) studies the broader problem of transporting earlier beliefs into updated posterior distributions under streaming observations.

The supplied [TRACER, 2612.35525v1](https://arxiv.org/abs/2612.35525v1) addresses temporal error propagation in quantized causal world models. Its verified scope differs from this packet-order mixing mechanism.

### Most lethal baseline — buffer and restart

The total packet pair occupies 48 bytes.

A receiver can retain all observations, order them canonically, and allocate the full final reconstruction budget to a cold-start conditional model.

There is no quantified memory or latency restriction in the dossier that prevents this.

A warm-start problem becomes scientifically consequential when the receiver has a binding incremental-computation or response-time requirement. The current protocol specifies equal bits and matched neural-function evaluations, while leaving the cost of availability at intermediate times undefined.

Additional weaknesses include:

- The binary theorem assumes the first-packet distribution already equals its exact posterior.
- The true joint posterior of trajectory packets need not factor into the stipulated likelihood ratios.
- Reversing packets containing observations from different timestamps requires an explicit causal transmission schedule.
- The proposed \(47\times8=376\)-bit relation codec fits numerically, but its target semantics must be defined before it can be considered an equivalent reconstruction task.

### Cheapest falsification

First evaluate canonical joint conditioning, cold restart, partial reset, and warm continuation using the same observations, total compute and random-number coupling. Include a deterministic smoother.

Measure final Brier risk and trajectory error alongside order sensitivity.

A successful reset knockout demonstrates finite-step initialization dependence. A useful research contribution requires an advantage over cold restart under a specified operational constraint.

### Score and verdict

**8/10 + 2/10 + 3/10 + 7/10 = 20/40 — KILL**

The binary witness is exact apart from the interpretation of excess Brier loss. Its behavior is classical finite-step mixing, and the protocol permits a cheap remedy. A small GPU experiment could demonstrate the effect without establishing a new semantic communication principle.

---

# 3. Binding admission decision

## `ZERO_ADVANCE_RECOMMENDED`

No candidate earns the required **28/40**. Accordingly, no binding experimental pre-registration checklist is issued.

The following are structural lessons for the next round.

### 1. Distinguish information necessity from algorithmic novelty

Blind-1 and Blind-2 establish that channel statistics can change optimal decisions. Their witnesses are solved by short analytic indices or tiny decision tables.

Blind-6 establishes that inferior-action losses can matter at finite rate. Its objective is solved directly from the regret matrix, and recent prior art already identifies the underlying sufficient representation.

A useful new proposal must identify the remaining difficulty after these solutions are allowed.

### 2. Require direct answer coding before admitting a source-compression problem

Blind-3 provides the clearest example. Its categorical objective can be transmitted exactly within the allocated bits.

Blind-5 and Blind-7 expose related vulnerabilities whenever the evaluation target is significantly cheaper to communicate than the original high-dimensional source.

### 3. Demand a finite-rate separation against the strongest domain summary

Blind-4's 1,296-fold improvement disappears against one ordinary residual-order bit.

A meaningful finite-rate theorem should compare against a precisely defined class of strong domain-specific summaries, with the complete information and serialization costs accounted for.

### 4. Specify the entire causal channel

Equal marginal reliability is necessary for Layer 2. It does not specify the joint stochastic process.

Blind-1 needs conditional remaining-gap distributions. Blind-2 needs a complete six-request delay process, including simultaneous launches and adaptive request timing.

Without these definitions, comparisons can change under equally admissible channel implementations.

### 5. Establish realistic headroom before expensive learning

The two channel candidates have visually compelling endpoint reversals but substantially smaller opportunities when averaged across their supplied law grids.

Future candidates should calculate the expected value of channel information, or the residual Bayes-risk opportunity after strong baselines, before proposing a learned architecture.

### 6. Demand an operational reason why the trivial remedy is unavailable

For Blind-7, the entire transmitted representation fits in 48 bytes. A progressive warm-start mechanism requires a documented reason that buffering and joint reconstruction cannot meet the application's requirements.

A constraint introduced solely to protect the proposed mechanism would need independent engineering justification.

---

**Final disposition: 0 ADVANCE / 3 DEFER / 4 KILL.**

The principal failure across this round is the distance between demonstrating a mathematical phenomenon and establishing an unresolved research problem with measurable real-data headroom. The admission threshold should remain unchanged.