# R8-REV — Concentrated Hostile Challenge Audit

**Disposition: Advance two tightly bounded DEV experiments. Kill the receiver-visibility proposal. Keep all 15 confirmation holdouts sealed.**

I independently inspected the R5–R7 proposals, experiment implementations, numerical results, audit reports and dataset manifests. I also executed Python checks of the mathematical constructions and an additional real-data visibility intervention on all 300 primary TUM DEV episodes.

The most consequential new evidence is that **even free access to exact receiver-map geometry, used to reject points without initial correspondences, fails to rescue low-rate registration under either the original random erasures or a contiguous partial-FOV stress test.**

| Candidate | Verdict | Scientific priority | Principal finding |
|---|---|---:|---|
| **R8-C1** | **`RUN_DEV_WITH_HARDENED_GATES`** | 1 | Identical endpoint weights eliminate the Gaussian switching advantage completely. Finite non-Gaussian sources can retain a genuine advantage. |
| **R8-C2** | **`KILL_NOW`** | — | Free visibility gating loses at both low rates, including under contiguous partial FOV. |
| **R8-C3** | **`RUN_DEV_WITH_HARDENED_GATES`** | 2 | The mathematical reversal is exact. Its occurrence under ordinary natural-image coding remains genuinely unresolved. |

Neither survivor currently establishes a publishable communication contribution.

---

# 1. Cross-candidate cost, hygiene and prior-art audit

## 1.1 Evidence and holdout integrity

I reconciled the active inventory against `STATUS.md`, `DATASETS.csv`, the R7 independent audit and the relevant DEV manifests.

| Resource | Independent finding |
|---|---|
| `STEREO-R7-DEV14` | Manifest hash `9f2c67626ce322e7` verified. Fourteen physical scenes, including reused R6 DEV scenes. |
| `UCIHAR-DEV21` | Manifest hash `840bbf28542e39ea` verified. All nine inertial-file hashes checked. 7,352 windows from 21 participants. |
| `OI-R6-FIT128` | Manifest hash `f72318830d556919` verified. |
| `OI-R6-DEV128` | Manifest hash `d619cad29e91cba8` verified. 128 unique image hashes and zero hash intersection with FIT128. |
| `TUM-RGBD-DEV5` | All 300 registered depth frames passed the existing hash and pose consistency checks during my replay. |

**Important correction:** `OI-R6-DEV128` is already exposed development data. R6-P1 evaluated all 128 images extensively. It remains usable for the new structural question, but describing it as previously unexposed would be inaccurate.

The same qualification applies to the stereo scenes, UCI participants and TUM trajectories. Their reuse is legitimate for exploration.

### Confirmation inventory

| Protected resources | Count | R8 audit opens |
|---|---:|---:|
| CORD, FUNSD, FSDD, CLINC150-V2 | 4 | 0 |
| R2-P3 confirmation seeds, both BBH sets | 3 | 0 |
| OSCD, LEVIR-CD | 2 | 0 |
| CelebA, ChartQA | 2 | 0 |
| Middlebury 2014, OpenImages | 2 | 0 |
| Middlebury 2006, UCIHAR | 2 | 0 |
| **Total** | **15** | **0** |

The registry retains the superseded CLINC150 confirmation entry. Count its active V2 replacement once and include the protected synthetic seed range separately.

**Holdout verdict: `PASS — 0/15 observed`.** I opened no confirmation samples or locked confirmation manifests. Historical access certification remains limited by the completeness of earlier instrumentation.

## 1.2 Mandatory accounting rules

| Resource | Required accounting |
|---|---|
| Forward payload | Actual integer bits, including headers, indices, masks, padding and packet termination. |
| Free ACK | Zero *incremental* bits only when both endpoints already possess the identical causal history before encoding. |
| Paid feedback | Index, framing, timing and any lost forward opportunity. |
| Variable allocations | Every sample-dependent allocation or codebook choice must be recoverable from received bits and shared information. |
| Frozen backbones | Identical weights, preprocessing and access for competing codecs. Record checkpoint hashes and unknown pretraining overlap. |
| Posterior sampling | Declare the prior, conditioning event, reference population, randomization and decoder-side information. |
| Numerical resources | Report training, inference, memory, latency and attempted channel uses separately. |

A frozen DINOv2 or SD1.5 encoder does not establish training-data independence. Pretraining overlap with public benchmarks may be unknowable. Any learned-backbone result therefore requires a classical, backbone-free control.

## 1.3 Statistical contract for both surviving experiments

I recommend freezing the following procedure before computing R8 method comparisons.

1. Use paired whole-cluster resampling with **50,000 bootstrap draws** and a recorded seed.
2. Assign equal weight to independent physical units. Never bootstrap overlapping windows, image crops, frames or generated samples independently.
3. Recompute nonlinear metrics, ratios and strongest-baseline selection inside every draw.
4. Include every primary budget, tested primary contrast and required control in a simultaneous family.
5. Use a two-sided 95% maximum-standardized-deviation interval. For contrast \(j\),

\[
q_{.95}=
Q_{.95}\left[
\max_j
\left|
\frac{\hat\theta_j^*-\hat\theta_j}{\widehat{\mathrm{SE}}_j}
\right|
\right],
\qquad
CI_j=\hat\theta_j\pm q_{.95}\widehat{\mathrm{SE}}_j .
\]

6. For the final advisor comparison across both survivors, use a joint maximum across their independently resampled cluster families.
7. Report separately the uncertainty conditional on fitted cross-validation models and sensitivity to retraining. A fixed-prediction bootstrap omits training variability.
8. A failed mandatory gate terminates advancement. A statistically unresolved result receives no confirmation access.

For all improvement metrics below, positive values favor the candidate.

---

# 2. R8-C1 — Free-ACK continuous multi-task non-refinability

## Verdict: `RUN_DEV_WITH_HARDENED_GATES`

**This is the strongest remaining scientific question, provided the experiment can distinguish the value of channel history from the value of a better source codec.**

The Gaussian motivation becomes substantially weaker under the requested utility restriction.

## 2.1 Independent reproduction of R5

I recomputed paired gains from the original per-unit CSVs at 2/4 bits, equal weights and history parameter .05.

| Dataset | Loss | Recomputed equal-rate gain | R5 audited 95% CI |
|---|---|---:|---:|
| ChartQA, 873 units | Hamming | +1.6438 pp | [1.3567, 1.9359] |
| ChartQA, 873 units | Kendall + spread | +1.0171 pp | [0.8190, 1.2209] |
| CelebA, 2,451 units | Hamming | +3.0312 pp | [2.8077, 3.2577] |

These gains are genuine within the earlier discrete experiment.

They provide no direct evidence that the effect survives high-rate continuous MSE, moderate predictability or a history-conditioned adaptive competitor.

## 2.2 Gaussian audit — the original mechanism disappears

Let \(t=R_s/128\), with \(x\) and \(y\) the cumulative bits per dimension allocated to task A at the short and long endpoints.

The previous construction used

\[
L_p(x,y)=
p\left(4^{-x}+\frac{4^{x-t}}{16}\right)
+(1-p)\left(4^{y-2t}+\frac{4^{-y}}{16}\right),
\]

where \(0\le x\le t\) and \(x\le y\le x+t\).

I independently minimized this constrained allocation problem in Python.

| Forecast and utility | 128/256 gain | 256/512 gain |
|---|---:|---:|
| Original .94/.02, reversed 16:1 preferences | **25.2712%** | **16.1899%** |
| .70/.20, reversed 4:1 preferences | 1.3498% | 0.0000% |
| .70/.20, identical 4:1 preferences | **0.0000%** | **0.0000%** |
| .70/.20, identical 1:1 preferences | **0.0000%** | **0.0000%** |

For the moderate forecast, I used stationary history probabilities .4/.6.

The original fixed and switched Gaussian envelopes reproduce as:

| Bits | Fixed | Switched |
|---|---:|---:|
| 128/256 | 0.24556615 | 0.18350861 |
| 256/512 | 0.06810780 | 0.05708124 |

These are ideal Gaussian allocation envelopes. Their difference does not establish an operational finite-block neural codec advantage.

### Why identical weighting matters

For fixed positive task weights \(w_A,w_B\), the Gaussian optimum at cumulative rate \(r\) is

\[
x^*(r)=
\mathrm{clip}_{[0,r]}
\left[
\frac r2+\frac14\log_2\frac{w_A}{w_B}
\right].
\]

Both task allocations increase monotonically with total rate. Their short- and long-rate optima therefore admit a common nested allocation.

Consequently, the optimal allocation is independent of the truncation forecast.

**A positive switched Gaussian gain under identical endpoint utilities should immediately trigger an implementation audit.**

## 2.3 The remaining question is mathematically legitimate

There is an important distinction between Gaussian successive refinability and finite-codebook refinement.

I constructed a counterexample with six equiprobable two-dimensional source points:

\[
(-1,1),\ (-3,0),\ (1,-2),\ (-3,3),\ (-2,0),\ (-1,2).
\]

I exhaustively enumerated all \(4^6=4096\) assignments to a two-level binary prefix tree, using centroid reconstruction and identical squared Euclidean loss at both endpoints.

| Conditional short probability | Optimal short distortion | Optimal long distortion | Expected loss |
|---|---:|---:|---:|
| .70 | 1.8000 | 0.8611 | 1.5183 |
| .20 | 2.6667 | 0.1667 | 0.6667 |
| .40, fixed optimum | 2.6667 | 0.1667 | 1.1667 |

With history probabilities .4/.6, the switched expected loss is 1.00733.

\[
\boxed{G_{\mathrm{switch}}=13.6571\%}
\]

This establishes that identical MSE preferences do not universally eliminate finite-rate history switching.

It also exposes a severe novelty problem. **An ordinary classical tree quantizer already realizes the entire effect.**

The witness is a low-rate finite-support example. It supplies no high-rate empirical guarantee.

## 2.4 Prior-art absorption

Three established lines of work absorb much of the proposed contribution:

- [Equitz and Cover, Successive Refinement of Information](https://isl.stanford.edu/~cover/papers/paper94.pdf) establish the classical refinement foundation.
- [Chou and Miao, Rate-Distortion Optimized Streaming of Packetized Media](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ChouM06.pdf) establish dependency-aware distortion scheduling.
- [Vahedifar et al., Matryoshka Semantic Learning](https://arxiv.org/abs/2612.29112v1) explicitly optimize nested representations across transmission and resource conditions.

I verified the cited Matryoshka paper against both the archived full text and the public record.

Beating a history-independent Matryoshka representation establishes the utility of predictive history within that comparison. A neural communication contribution requires additional evidence against a history-aware classical scheduler.

## 2.5 Single deadliest equal-resource baseline

### `ACK-Conditional Mixture Transform + Exact Progressive RD-DP`

Give the baseline the same inputs, task targets available at training, causal ACK history, parameter budget and transmission budgets as the challenger.

Its design should include:

- Joint and task-private transforms fitted on training clusters.
- Orthogonal PCA or supervised reduced-rank transforms.
- A small mixture of local transforms and nested residual product quantizers.
- Sample-dependent selection using encoder-observable quantities.
- Joint optimization of short and long packets.
- Explicit accounting of all allocation and mixture indices.

For separable transform-block distortion, solve

\[
\min_{\{a_i,b_i\}}
\sum_i
\left[
p_H d_i(a_i)+(1-p_H)d_i(b_i)
\right]
\]

subject to

\[
\sum_i c_i(a_i)\le R_s,\qquad
\sum_i c_i(b_i)\le R_l,\qquad
a_i\preceq b_i .
\]

Use a two-budget dynamic program with exact integer costs.

For nonlinear prediction heads, the additive distortion model becomes approximate. Re-score candidate schedules with the actual trained end-to-end loss predictor and include local exchange improvements.

The sender must never select schedules using unavailable test disparity, future labels or realized truncation.

**The baseline must receive the same history. Disabling its sample adaptivity invalidates the experiment.**

## 2.6 Cheapest decisive DEV design

I recommend **`UCIHAR-DEV21` first**, avoiding pretrained-image contamination and the limited number of stereo scenes.

| Property | Frozen specification |
|---|---|
| Source | Completed 128-sample, six-axis acceleration and gyroscope windows |
| Target A | Continuous multi-axis kinematic signal reconstruction |
| Target B | Per-axis spectral-energy representation using fixed frequency bands |
| Primary utility | Training-standardized MSE, 1:1 at both endpoints and in both histories |
| Robustness utility | Fixed 4:1 across both endpoints |
| Rates | 128/256 and 256/512 total forward bits |
| Histories | Previous packet short or complete |
| Channel | \(P(S\mid S)=.70,\ P(S\mid L)=.20\) |
| Stationary probabilities | .40 short, .60 complete |
| Splits | Existing seven participant-disjoint folds |
| Challenger | Small conditional nonlinear transform with quantized mixture or residual coding |
| Random seeds | Three predeclared training seeds |
| Aggregation | Equal participant mass |

Both targets are available from the source window. This permits exact sample-level distortion evaluation for the classical baseline.

The two targets are mathematically related. Include an independent diagnostic measuring whether any advantage survives removal of redundant spectral information. A benefit attributable solely to reporting a derived function of reconstruction should receive a narrow interpretation.

### Channel accounting

For the stationary channel,

\[
\mathbb E[R_{\mathrm{received}}]
=.4R_s+.6R_l.
\]

| Rate | Attempted | Expected received |
|---|---:|---:|
| 128/256 | 256 | 204.8 |
| 256/512 | 512 | 409.6 |

Compute the expectation exactly over both history classes and both endpoints for each source. This removes Monte Carlo channel noise.

The ACK predictor must be available before the first source bit. The current packet outcome and any acknowledgement arriving after encoding are forbidden inputs.

### Required controls

1. History-independent Matryoshka or progressive neural codec.
2. History-independent version of the exact same challenger.
3. ACK-conditioned classical DP baseline.
4. History-independent version of that DP baseline.
5. Shuffled, nonpredictive and deliberately miscalibrated histories.
6. Independently optimized short and long codecs as diagnostic endpoint references.

## 2.7 Non-negotiable gates

Define

\[
G(A,B)=1-\frac{L_A}{L_B}.
\]

The following are proposed R8 thresholds, deliberately stricter than significance alone.

| Gate | Required PASS |
|---|---|
| C1-G1 — Genuine history value | At both rates, switched challenger beats its history-independent counterpart by ≥5%, simultaneous LB ≥2%. |
| C1-G2 — Classical absorption | At both rates, beats ACK-conditioned DP by ≥3%, simultaneous LB ≥1%. |
| C1-G3 — Incremental adaptation | Neural history gain exceeds classical history gain by ≥2 pp at one rate, simultaneous LB >0, and is positive at the other. |
| C1-G4 — Endpoint protection | Neither task at either endpoint suffers >3% relative degradation against conditional DP, simultaneous UB ≤3%. |
| C1-G5 — Causal placebo | Under nonpredictive history, incremental history gain lies inside ±1% using simultaneous equivalence bounds. Shuffling removes ≥80% of the primary history gain. |
| C1-G6 — Robustness | Positive pooled advantage over conditional DP for all three seeds and at least 15/21 participants at each primary rate. Fixed 4:1 sensitivity retains positive gain. |
| C1-G7 — Integrity | Exact packet audit, zero hidden mode information, equal input availability, zero holdout access. |

**Immediate kill condition:** If the strongest classical conditional scheduler captures the effect, preserve the resulting source-coding characterization and terminate the neural novelty claim.

Do not move to DINOv2 merely because the CPU experiment fails.

---

# 3. R8-C2 — Spatial visibility feedback for RGB-D registration

## Verdict: `KILL_NOW`

**The new real-data intervention materially strengthens the case for ending this line.**

## 3.1 The suspicious restoration numbers are correct

The R6 independent audit's Section 5.4 holds selected packets fixed while restoring erased tiles in the four retained historical views.

I independently reconstructed the DEV maps and replayed the original SourceOpt selections.

| Bits | Original SourceOpt | Restored tiles | RMSE improvement |
|---|---:|---:|---:|
| 256 | 4.0338 cm | 3.9356 cm | **+2.43%** |
| 512 | 3.7318 cm | 3.7534 cm | **−0.58%** |
| 1,024 | 3.5478 cm | 3.3287 cm | **+6.18%** |

The first two reproduce the reported rounded values. The 1,024-bit restoration is an additional diagnostic.

Restoring geometry can change nearest-neighbor assignments adversely. ICP has no general monotonicity guarantee under point-cloud enlargement.

Also, the restoration intervention alone does not upper-bound adaptive point selection. A sender with visibility information could choose a different packet.

That distinction motivated the following additional experiment.

## 3.2 New independent Python intervention on real DEV data

### Execution

I ran the existing registered geometry loader, quantizer and five-step ICP implementation over:

- Five trajectories.
- 300 primary episodes.
- All three budgets.
- The original randomized historical views.
- The original 200 sender candidate points per episode.
- The original SourceOpt point count and precision layout.
- The original 18 cm correspondence radius.

I verified the reconstructed SourceOpt and original Oracle outcomes episode by episode against the stored CSV to within \(10^{-6}\) cm.

I evaluated two deliberately favorable, zero-cost diagnostic policies.

**Visibility-Source:** Give the sender exact receiver-map geometry and reject candidates whose initial-pose nearest receiver point is farther than 18 cm. Re-run the registered SourceOpt selection on the remaining candidates.

**Visibility-Covariance:** Apply the same visibility gate, with exact receiver covariance driving the greedy selection.

Neither policy uses current ground-truth alignment to select candidates. Both receive far more receiver information than a legal 6–12-bit implementation.

Where fewer eligible candidates exist, fill the packet from the original greedy order.

### Original random-erasure regime

| Budget | SourceOpt | Free Visibility-Source | Free Visibility-Covariance |
|---|---:|---:|---:|
| 256 | **4.0338** | 4.4411 | 5.2577 |
| 512 | **3.7318** | 3.7838 | 4.3118 |
| 1,024 | 3.5478 | 3.3446 | **3.3070** |

All entries are translation RMSE in cm.

| Budget | Visibility-Source gain | Visibility-Covariance gain |
|---|---:|---:|
| 256 | −10.10% | −30.34% |
| 512 | −1.39% | −15.54% |
| 1,024 | +5.73% | +6.79% |

**The visibility hypothesis fails at precisely the rates where the original proposal needed rescue.**

## 3.3 Contiguous partial-FOV stress test

I then replaced independent random tile deletion with coherent missing regions.

For each of the original four historical views, retain either the leftmost five or rightmost five of eight tile columns. This removes a contiguous 37.5% of the image, close to the registered 40% marginal tile-erasure rate.

Evaluate both sides for each episode, with equal mass.

This is a controlled synthetic partial-FOV intervention on real geometry. It does not establish the frequency of such missing regions in deployed systems.

| Budget | SourceOpt | Free Visibility-Source | Free Visibility-Covariance |
|---|---:|---:|---:|
| 256 | **4.6376** | 5.2878 | 5.9106 |
| 512 | **4.6776** | 4.8254 | 5.0286 |
| 1,024 | 4.5788 | 4.4427 | **4.3831** |

### Simultaneous trajectory-bootstrap results

I enumerated all \(5^5=3125\) ordered trajectory bootstrap draws, retaining paired episodes and both partial-FOV sides together.

The simultaneous family comprised both visibility policies, three budgets and two map regimes.

| Regime | Bits | Free Visibility-Source gain [95% simultaneous CI] | Free Visibility-Covariance gain [95% simultaneous CI] |
|---|---:|---:|---:|
| Random | 256 | −10.10% [−28.14, +7.94] | −30.34% [−72.13, +11.45] |
| Random | 512 | −1.39% [−19.68, +16.90] | −15.54% [−33.23, +2.15] |
| Random | 1,024 | +5.73% [−9.75, +21.21] | +6.79% [−7.18, +20.76] |
| Partial FOV | 256 | −14.02% [−30.47, +2.43] | −27.45% [−42.61, −12.29] |
| Partial FOV | 512 | −3.16% [−9.89, +3.57] | −7.50% [−23.02, +8.02] |
| Partial FOV | 1,024 | +2.97% [−2.66, +8.60] | +4.28% [−0.40, +8.96] |

The maximum-standardized-deviation critical value was 2.689.

Five trajectories provide limited statistical resolution. Two runs also originate from the same desk environment. These intervals describe the existing DEV experiment and warrant particularly cautious interpretation.

Nevertheless, all twelve simultaneous lower bounds fail to establish a positive gain.

## 3.4 The failure mechanism is more interesting than the proposal

At 256 bits under partial FOV:

| Method | Average failure rate | Translation RMSE |
|---|---:|---:|
| SourceOpt | 20.83% | 4.6376 cm |
| Free Visibility-Source | **7.17%** | 5.2878 cm |
| Free Visibility-Covariance | 9.83% | 5.9106 cm |

The visibility gate substantially reduces failures while worsening translation error.

This is important.

An ICP freeze can preserve an already reasonable initialization. Selecting sufficiently many visible points can permit an update that follows ambiguous correspondences and moves farther from the true pose.

Thus:

\[
\text{greater correspondence availability}
\centernot\implies
\text{lower final pose error}.
\]

The R6 interpretation placed substantial weight on missing geometry. The new intervention indicates that resolving missing geometry alone is insufficient, even under the contiguous stress condition.

## 3.5 Cost audit

I checked the packet identities across all 55,800 stored primary episode rows.

The registered forward cost is

\[
B_f=6+\sum_{i=1}^n(15+1+b_i),
\]

where the terms represent point-count header, raster index, validity flag and quantized depth.

With feedback index \(b\),

\[
B_r=b+2.
\]

| Total budget | No feedback | 6-bit index | 9-bit index | 12-bit index |
|---|---:|---:|---:|---:|
| 256 | 256 | 248 | 245 | 242 |
| 512 | 512 | 504 | 501 | 498 |
| 1,024 | 1,024 | 1,016 | 1,013 | 1,010 |

All entries give forward bits.

A 12-bit feedback message has a real opportunity cost of 14 bits under the original protocol. At 256 bits, that can eliminate a tenth point or materially reduce depth precision.

### Additional hidden costs

- An unconstrained binary occupancy mask over the existing \(6\times8\) grid requires 48 bits for one view.
- A 12-bit message can select only 4,096 registered mask patterns.
- Receiver coordinates must be projected into the sender's usable frame without revealing the true current pose.
- Reverse-channel latency must precede sender selection.
- Static left-versus-right crop patterns are particularly cheap to signal or predict from previous observations.
- The registered packet model is logical. It does not implement physical CRC or channel coding.

## 3.6 Single deadliest equal-resource baseline

### `ZeroFB-Predictive Visibility + Robust Correspondence Selection`

The transmitter should retain all eight attempted historical views and reconstruct an expected visible map from its available motion estimates, packet schedule and actual shared ACK history.

For every current candidate:

1. Estimate visibility across plausible receiver maps.
2. Estimate correspondence ambiguity under pose uncertainty.
3. Penalize depth discontinuities, repeated planes and weakly constrained correspondence neighborhoods.
4. Select complementary spatial regions and normals.
5. Optimize point count and precision against training-fold realized ICP risk.
6. Spend the entire forward budget.

With exact shared reception history, replay the retained maps directly whenever the sender has the necessary historical geometry.

In the original R6 construction, SharedHist and Oracle already coincide for the covariance because the same reception events and earlier transmitted geometry are available.

The same concern applies to visibility.

The prior-art challenge is substantial. [Geometrically Stable Sampling for ICP](https://graphics.stanford.edu/papers/stabicp/index.html~), [PREDATOR's overlap-aware registration](https://arxiv.org/abs/2011.13005) and [Where2comm's spatial communication policies](https://arxiv.org/abs/2209.12836) already cover important ingredients.

## 3.7 Final kill decision

A minimally convincing reopening would require, before any paid-feedback implementation:

- Free visibility selection improving RMSE by ≥15% at 256 and 512 bits.
- Simultaneous lower bounds ≥5%.
- Positive gains on four of five trajectories at both budgets.
- Improvement against a predictive zero-feedback visibility baseline.
- Rotation and failure noninferiority.

The evaluated visibility policies fail the first three conditions.

**`KILL_NOW`. Do not spend GPU time or train a mask encoder.**

The intervention evaluates concrete visibility-aware greedy policies. It does not solve the globally optimal nonlinear registration-aware selection problem, and it cannot establish a general impossibility theorem for receiver-private information.

That narrower theoretical possibility is insufficient grounds for further R8 expenditure.

---

# 4. R8-C3 — Non-CND posterior refinement on natural textures

## Verdict: `RUN_DEV_WITH_HARDENED_GATES`

**This is the cheapest remaining scientifically meaningful falsification. Its principal danger is confusing an empirical posterior artifact with a natural compression phenomenon.**

## 4.1 Independent verification of the synthetic construction

For

\[
X(\theta)=
(\cos2\theta,\sin2\theta,
\sqrt2\cos4\theta,\sqrt2\sin4\theta)
\]

with \(\theta\sim U[0,\pi)\), consider nested folded-angle bins of width \(w=\pi/(2m)\).

The reported closed forms are

\[
D_{\mathrm{MSE}}
=6-4\operatorname{sinc}^2(2w),
\]

\[
D_{\mathrm{axis}}
=2-2\frac{1-\cos w+w-\sin w}{w^2}.
\]

I verified both using independent numerical quadrature over two posterior draws, including the unresolved perpendicular-axis component.

| Folded bins | Bits per region | MSE | Axis distortion | CND control |
|---:|---:|---:|---:|---:|
| 1 | 0 | 6.000000 | 0.726760 | 1.000000 |
| 2 | 1 | 4.378861 | 0.796516 | 1.000000 |
| 4 | 2 | 2.757722 | 0.882891 | 1.000000 |
| 8 | 3 | 2.201435 | 0.937885 | 1.000000 |
| 16 | 4 | 2.051141 | 0.968094 | 1.000000 |
| 32 | 5 | 2.012835 | 0.983840 | 1.000000 |
| 64 | 6 | 2.003212 | 0.991869 | 1.000000 |

Endpoint change:

\[
\boxed{\Delta \mathrm{MSE}=-66.6131\%}
\]

\[
\boxed{\Delta D_{\mathrm{axis}}=+36.4781\%}
\]

At four bins:

| Codec | MSE | Axis distortion |
|---|---:|---:|
| Direct-angle | 2.757722 | 0.100718 |
| Folded-angle | 2.757722 | 0.882891 |

\[
\boxed{\frac{D_{\mathrm{folded}}}{D_{\mathrm{direct}}}
=8.7660067}
\]

The synthetic numerical claims survive.

## 4.2 Independent CND witness

For a symmetric distortion \(d\), define posterior-sampling risk

\[
F(P)=\iint d(x,y)\,dP(x)dP(y).
\]

With \(P=pP_1+(1-p)P_2\),

\[
pF(P_1)+(1-p)F(P_2)-F(P)
=
p(1-p)
\iint d\,d(P_1-P_2)d(P_1-P_2).
\]

Consequently,

\[
\boxed{
d\text{ fails CND}
\iff
\exists\text{ a prior and refinement increasing posterior risk}
}
\]

under the usual finite-support or integrability assumptions.

I checked the four-angle witness

\[
\theta=(0,\pi/4,\pi/2,3\pi/4),\qquad
z=(1,-1,1,-1).
\]

| Distortion | \(z^\top Dz\) |
|---|---:|
| \(2-2|\cos\Delta|\) | **+3.3137085** |
| \(1-\cos2\Delta\) | 0.0000000 |
| \(\sqrt{2-2|\cos\Delta|}\) | −0.4660807 |

The first value directly certifies failure of conditional negative definiteness.

The square-root result concerns this witness only. One negative quadratic form cannot establish CND globally.

## 4.3 Mathematical and interpretive corrections

### Correction 1 — The metric is squared Wasserstein distance

For antipodal unit-vector distributions,

\[
D_{\mathrm{axis}}=W_2^2.
\]

The distinction between \(W_2\) and \(W_2^2\) affects negative-type behavior.

### Correction 2 — The theorem is existential

Failure of CND establishes the existence of harmful refinement.

It supplies no frequency estimate for natural images, PCA, learned representations or ordinarily trained progressive quantizers.

### Correction 3 — The CND control stays flat in the construction

The synthetic folded code retains perpendicular ambiguity throughout refinement.

The control

\[
D_{\mathrm{CND}}=1-\cos2\Delta
\]

therefore remains exactly one.

A gate requiring strict improvement would reject the motivating example itself. The correct control is **non-increase**, with a declared numerical or statistical tolerance.

### Correction 4 — Equal MSE is specially engineered

The four-bin equality depends on the source's selected harmonic amplitudes. It cannot be assumed to persist under arbitrary texture spectra.

### Correction 5 — Posterior sampling differs from optimal structural decoding

A deterministic Bayes estimate can often improve structural reconstruction. Its output distribution can violate the imposed marginal-realism constraint.

Those objectives must be reported separately.

### Correction 6 — Failure on one natural corpus proves no universal negative

An ordinary PCA experiment can decisively reject the registered empirical hypothesis on that corpus. It cannot establish that natural images never exhibit non-CND reversals.

This limitation should appear explicitly in the advisor report.

## 4.4 Prior-art absorption

The broad mathematical theorem is close to established negative-type geometry and proper scoring-rule results.

Relevant foundations include:

- [Sejdinovic et al., Equivalence of Distance-Based and RKHS-Based Statistics](https://arxiv.org/abs/1207.6076).
- [Gneiting and Raftery, Strictly Proper Scoring Rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).
- [Blau and Michaeli, The Rate-Distortion-Perception Tradeoff](https://proceedings.mlr.press/v97/blau19a.html).
- [Universal Rate-Distortion-Perception Representations](https://proceedings.neurips.cc/paper/2021/file/5fde40544cff0001484ecae2466ce96e-Paper.pdf), which also addresses successive refinement.
- [Yan et al., Optimally Controllable Perceptual Lossy Compression](https://proceedings.mlr.press/v162/yan22b.html).

The defensible new contribution would be a naturally occurring, reproducible structural reversal under ordinary coding, together with a useful equal-resource remedy.

The general CND characterization alone is insufficient.

## 4.5 Single deadliest equal-resource baseline

### `Classical Structure-Risk-Optimized Progressive Ordering`

Construct a common bank of ordinary candidate coordinates and scalar refinements:

- PCA coefficients.
- Wavelet or steerable-pyramid coefficients.
- Conventional orientation-sensitive coefficients.
- Coarse-to-fine scalar quantizer refinements.

Using FIT data only, optimize the ordering against exact empirical posterior structural risk, under a reconstruction-MSE constraint.

For a small candidate bank, enumerate feasible subsets or perform exact subset dynamic programming. For larger banks, supplement beam search with exchange moves.

Give the classical method the same:

- Available features.
- Payload.
- Quantizer precision.
- Posterior reference population.
- Reconstruction-MSE tolerance.
- Realism constraint.
- Training and search budget.

A proposed structure-aware method that merely reorders the same finite candidate bank cannot outperform an exact optimum over that bank. Such a result would indicate an implementation or accounting error.

This is an intentionally severe absorption test.

## 4.6 Cheapest decisive DEV design

### Stage A — Ordinary progressive representation

Use `OI-R6-FIT128` to fit transforms and select ordinary coding parameters.

Use `OI-R6-DEV128` exclusively for scoring the frozen comparison.

Recommended primary protocol:

| Property | Specification |
|---|---|
| Independent cluster | Original image |
| Patch extraction | Fixed deterministic spatial grid |
| Orientation | Structure-tensor principal axis |
| Reliability | Training-fixed gradient-energy and anisotropy thresholds |
| Primary codec | Energy-ranked PCA progressive scalar coding |
| Secondary codec | Standard wavelet progressive bit-plane ordering |
| Rates | 2, 4, 6 and 8 actual bits per retained patch |
| Primary refinement | 2→6 bits |
| Secondary refinements | 2→4, 4→6, 6→8, all included in multiplicity correction |
| Primary metrics | Pixel MSE, axis distortion, CND control |
| Compute | CPU only |

The ordinary ordering must be selected exclusively through training reconstruction criteria. Do not evaluate axis reversal while deciding its order, thresholds, ranks or rate pair.

### Stage B — Exact empirical posterior diagnostic

This is where the experiment can easily become invalid.

For a declared empirical population and code cell \(c\), let \(P_c\) be the conditional source distribution.

Compute

\[
R_d(r)=
\sum_c P(c)
\sum_{i,j\in c}
P(i\mid c)P(j\mid c)d(x_i,x_j).
\]

This integrates over independent posterior draws exactly. Monte Carlo sampling is unnecessary.

For squared MSE, use the equivalent within-cell variance calculation.

For the CND control,

\[
R_{\mathrm{CND}}(r)
=
1-\sum_cP(c)
\left|
\mathbb E[e^{2i\theta}\mid c]
\right|^2.
\]

Under genuinely nested cells, the latter cannot increase beyond numerical tolerance.

This provides a powerful implementation invariant.

**Critical disclosure:** An exact posterior computed using the DEV population is an offline population-risk functional. It implicitly assumes access to that population and cannot be credited as a deployable decoder with free side information.

### Stage C — Independent resampling replication

Construct a separate resampler using only the FIT population.

Decode DEV codes from that frozen reference bank.

Report:

- Cell occupancy and unsupported-code frequency.
- Effective number of independent reference images.
- Conditional reconstruction calibration.
- Marginal-distribution discrepancy.
- Sensitivity to reference-bank size.
- Whether the reversal survives the independent decoder.

This replication is essential for distinguishing a genuine ordinary-codec phenomenon from empirical-cell contamination or reference-bank memorization.

A frozen diffusion model should receive no experimental allocation until these CPU stages pass.

## 4.7 Non-negotiable gates

Let

\[
G_M=1-\frac{M_l}{M_s},
\qquad
G_A=\frac{A_l}{A_s}-1.
\]

| Gate | Required PASS |
|---|---|
| C3-G1 — Ordinary trigger | Ordinary FIT-selected PCA ordering yields \(G_M\ge20\%\) and \(G_A\ge10\%\), with simultaneous lower bounds ≥20% and ≥10% at the registered primary refinement. |
| C3-G2 — CND diagnostic | Exact empirical CND risk is monotone to numerical tolerance. Independent-decoder simultaneous upper bound on relative CND increase ≤1%. |
| C3-G3 — Natural-image robustness | Axis reversal is positive on ≥80/128 original images and persists after removing the most extreme 5% of image effects. |
| C3-G4 — Posterior integrity | At least 95% of evaluated source mass is supported by cells containing ≥20 distinct reference images. Unsupported mass and any backoff are fully reported. |
| C3-G5 — Independent decoder | FIT-only resampling retains ≥5% structural increase with simultaneous LB >0 while reconstruction MSE improves. |
| C3-G6 — Remedy | Proposed ordering removes ≥80% of the ordinary ordering's excess axis risk, simultaneous LB ≥80%, with matched MSE within ±2% under simultaneous equivalence testing. |
| C3-G7 — Classical absorption | At matched rate, MSE and realism, proposed method beats the optimized classical ordering by ≥5% axis risk, simultaneous LB ≥5%. |
| C3-G8 — Integrity | Exact nested codes, actual payload ledger, known reference population, no deliberate folded-feature prioritization, zero holdout access. |

For G6, define excess-risk removal explicitly:

\[
\eta
=
\frac{A_l^{\mathrm{ordinary}}-
A_l^{\mathrm{remedy}}}
{A_l^{\mathrm{ordinary}}-
A_s^{\mathrm{ordinary}}}.
\]

The ordinary reversal must already pass G1 before evaluating this ratio.

Exact marginal realism may be claimed for the declared empirical posterior by construction. An independent resampler requires separately measured marginal equivalence and cannot inherit that exactness automatically.

### Sequential stop rule

- **G1 or G2 fails:** Stop immediately. Preserve the synthetic theorem and the registered negative empirical result.
- **G3–G5 fail:** Classify as an empirical-posterior or population-specific artifact.
- **G6 or G7 fails:** Preserve the phenomenon if established. Kill the proposed coding contribution.
- **All gates pass:** Eligible for separate advisor review.

---

# 5. Final Round-8 execution recommendation

## 5.1 Priority and resource allocation

| Order | Action | Recommended ceiling | Decision |
|---|---|---|---|
| 1 | C3 ordinary PCA and exact empirical posterior screen | CPU, no GPU | Run immediately |
| 2 | C1 UCIHAR classical DP and lightweight conditional codec | CPU first, ≤0.5 GPU-hour if required | Run |
| 3 | C3 independent-resampler and remedy challenges | CPU, conditional on trigger | Run only after G1–G2 |
| — | C2 mask learning, charged feedback tuning or further ICP policy search | **0 GPU-hours** | Kill |
| — | DINOv2 or diffusion escalation | No initial allocation | Require preceding evidence |
| — | Confirmation evaluation | **0 opens** | Prohibited in R8 DEV |

The recorded remaining rolling GPU allowance is approximately 5.53 GPU-hours. Budget availability supplies no scientific reason to consume it.

## 5.2 What the R5–R8 Advisor Comparative Report needs

The final report should distinguish four categories of evidence.

| Category | Required evidence |
|---|---|
| Established mechanism | Independently reproduced mathematical construction with assumptions and counterexamples |
| Real-data phenomenon | Frozen DEV protocol, cluster-level effects and simultaneous uncertainty |
| Communication contribution | Survival against the strongest equal-resource adaptive classical baseline |
| Confirmation readiness | Independent audit, complete bit ledger, causal information diagram and unchanged holdout inventory |

The six terminated R5–R7 experiments should retain their prior dispositions.

The report should additionally preserve these findings:

1. **R5:** Predictive ACK history has demonstrated equal-forward-rate value on discrete graded tasks. Purchased-history novelty failed.
2. **R6:** Better linearized observability can worsen nonlinear registration. Improved correspondence availability can reduce failure counts while worsening pose RMSE.
3. **R7:** Small departures from idealized source assumptions can destroy theoretically elegant communication reversals.
4. **R8-C1:** Identical-weight Gaussian switching has zero allocation-envelope gain. Finite non-Gaussian switching remains mathematically possible.
5. **R8-C3:** A non-CND reversal is mathematically valid, with natural occurrence and coding utility still awaiting evidence.

## 5.3 Final hostile disposition

| Candidate | Decision | Fatal challenge |
|---|---|---|
| **R8-C1** | **`RUN_DEV_WITH_HARDENED_GATES`** | Can it beat a sample-adaptive, history-conditioned classical progressive DP codec under identical endpoint preferences? |
| **R8-C2** | **`KILL_NOW`** | Even free exact-map visibility gating worsened low-rate translation RMSE across both tested map regimes. |
| **R8-C3** | **`RUN_DEV_WITH_HARDENED_GATES`** | Does the reversal arise naturally and survive independent posterior resampling and optimized classical ordering? |

**Final count: 2 DEV advances, 1 immediate kill, 0 confirmation authorizations, 0/15 locked holdouts opened.**

The C2 intervention was executed as an independent in-memory diagnostic. The proposed C1 and C3 development experiments have not been run. The workspace is read-only, so this dossier and its new intervention results are delivered here without modifying the repository or writing a persistent experiment artifact.