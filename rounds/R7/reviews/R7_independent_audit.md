# R7-AUDIT — Independent raw-log and code audit

**Final disposition: Both KILL decisions are upheld. Confirmation remains blocked for both experiments.**

The independent numerical reconstruction reproduced every registered primary gate decision. I found no implementation defect that explains either experiment's failure or warrants reopening advancement.

There are three important qualifications.

1. **P1's 2014-only sensitivity changes one gate.** G5 falls from PASS to FAIL when evaluating only the eight officially masked scenes.
2. **The correlated-Gaussian crossing requires a sign qualification.** Interaction remains preferable at high correlation, although the extrapolated crossing eventually becomes positive again.
3. **The holdout records show zero observed violations.** The available Python audit logs cannot provide an unconditional, system-wide certificate of historical non-access.

## 1. Executive disposition

| Audit field | R7-P1 | R7-P2 |
|---|---|---|
| `NUMERICAL_REPRODUCTION` | **PASS** | **PASS** |
| Maximum raw aggregate discrepancy | `1.7053025658242404e-13` | `1.0658141036401503e-14` |
| Maximum reconstructed CI discrepancy | `1.4988010832439613e-15` | `5.551115123125783e-14` |
| Gate decision mismatches | **0/9** | **0/7 primary, 0/28 across scopes** |
| `CODE_AND_CONFOUNDER_AUDIT` | **CAVEATED** | **CAVEATED** |
| `HOLDOUT_INTEGRITY` | **PASS — 0/15 observed** | **PASS — 0/15 observed** |
| Attempted bit ledger | **224 bits, PASS** | **256 bits, PASS** |
| Historical GPU use | 0 GPU-min supported | 0 GPU-min supported |
| Registered result | KILL, 3/9 | KILL, 2/7 |
| `CONFIRMATION_AUTHORIZATION` | **BLOCKED (KILL UPHELD)** | **BLOCKED (KILL UPHELD)** |

### Audit execution

- Used the specified frozen Python 3.10.12 interpreter, CPU only, with the requested `TMPDIR`, disabled CUDA visibility and disabled bytecode generation.
- Inspected all **19 Python source files**, comprising 2,332 lines, across both experiments.
- Independently reconstructed numerical results from raw CSVs using inline Python. Experiment analysis modules were not imported.
- Used published summaries, sweep CSVs, Markdown reports and verdict JSONs as comparison references after reconstruction.
- Recomputed both bootstrap procedures with 10,000 paired cluster draws.
- Independently integrated the analytical models, including direct bivariate Gaussian quadrature.
- Opened no confirmation dataset or locked confirmation manifest.
- Created or modified no repository files. No training, experiment launch, commit or push occurred.

---

# 2. R7-P1 — Failure Correlation Reverses Distributed Feature Factorization

**Independent verdict: KILL, 3/9 gates.**

## 2.1 Independent Stage-A Gaussian converse

I independently evaluated Gaussian bin probabilities and moments, solved the Lloyd centroid equations, and optimized the concavified rate objective through its first-order conditions.

| Quantity | Independent result | Assessment |
|---|---:|---|
| Uniform three-bit explained variance | 0.962239290091 | PASS |
| Lloyd–Max three-bit explained variance | 0.965452239 | PASS |
| Low-q converse upper bound | 0.018959430585 | PASS |
| Feasible unary gain | 0.019244785802 | PASS |
| High-q converse upper bound | 0.440000000000 | PASS |
| Feasible interaction gain | 0.444434136670 | PASS |
| Pure encoder crossing | 0.020784851 | PASS |
| Independent Gaussian DiD | −0.443508232 | PASS |
| Concavification tangent | 0.906323536951 | PASS |
| Majority crossing \(q_{\mathrm{maj}}\) | 0.011428571429 | PASS |

The finite-block inequalities are strict at both endpoints.

\[
0.018959430585 < 0.019244785802
\]

\[
0.440000000000 < 0.444434136670
\]

The asymmetric argument is valid under the independent Gaussian assumptions. It establishes a majority crossing at each terminal without requiring the terminals to use identical rate allocations.

### Sharp asymptotic envelope

Using \(f(r)=1-4^{-r}\), I reconstructed

\[
D^*(q)=1.04-
\max_{0\le r\le3}
\left[0.02f(3-r)+q\,\operatorname{cav}(f^2)(r)\right].
\]

| q | Independent optimal r | Independent D |
|---:|---:|---:|
| .001 | 0.191054721 | 1.020299397 |
| .050 | 2.059090911 | 0.981019459 |
| .150 | 2.464687526 | 0.889206060 |
| .250 | 2.651713194 | 0.794841746 |
| .350 | 2.774533967 | 0.699422462 |
| .480 | 2.889612684 | 0.574483331 |

The endpoint values independently round to **0.191055 and 2.889613**.

The largest optimal-rate difference from the stored numerical optimizer was approximately \(1.37\times10^{-7}\), consistent with optimizer precision. The published six-decimal rates reproduce.

**Stage-A independent Gaussian converse: PASS.**

## 2.2 Correlated-Gaussian phase boundary

I used independent tensor-product Gauss–Legendre quadrature, with 100 nodes per integration interval and Gaussian tails truncated at ±12 standard deviations.

For each quantizer rectangle, I directly integrated joint probability and the raw product moment against the bivariate Gaussian density.

This independently reconstructs

\[
R^2=\frac{2\rho^2}{1+\rho^2},
\qquad
q^*=\frac{wg-A}{B-2A},
\]

where \(A\) and \(B\) are the explained product variances given one and two received quantizer indices.

### Independent phase results

| ρ | Single-view R² | A | B | Raw q* |
|---:|---:|---:|---:|---:|
| 0 | 0.000000 | 0.000000 | 0.925904 | 0.020785 |
| .100000 | 0.019802 | 0.015612 | 0.933761 | 0.004026 |
| .110000 | 0.023911 | 0.018890 | 0.935411 | 0.000395 |
| .111030 | 0.024355 | 0.019245 | 0.935589 | −0.000000738 |
| .200000 | 0.076923 | 0.062446 | 0.957304 | −0.051899 |
| ⅓ | 0.200000 | 0.173462 | 1.012926 | −0.231557 |
| .600000 | 0.529412 | 0.562018 | 1.204836 | −6.717443 |
| .750000 | 0.720000 | 0.878152 | 1.355721 | 2.144142 |
| .900000 | 0.895028 | 1.264539 | 1.525241 | 1.240534 |

| Boundary | Independent value |
|---|---:|
| Raw low-q unary win disappears | 0.108405436454 |
| Raw q* reaches zero | **0.111028089772** |
| Unit-variance low-q unary win disappears | 0.109080868389 |
| Unit-variance q* reaches zero | 0.111718817216 |
| \(B-2A=0\) | 0.627828935595 |
| Single-view R² reaches 20% | 0.333333333333 |

The maximum discrepancy between my directly integrated R² and its analytical expression was `1.2212453270876722e-15`.

Across the 95 stored phase-diagram rows, the maximum raw q* discrepancy was `7.86997134127887e-11`. The crossing is numerically sensitive near the zero-slope boundary.

### Important correction to the requested interpretation

At \(\rho=0.11103\), the raw crossing is negative and the leakage is only **2.435508%**. This central observation is correct.

However, the statement that \(q^*<0\) for **all** \(\rho\ge0.11103\) is mathematically false. The denominator changes sign at approximately 0.627829. Beyond that boundary, the extrapolated crossing becomes positive and exceeds the feasible q domain in the checked cases.

The operational conclusion survives. Interaction wins throughout the feasible q range for those high-correlation cases.

I also reproduced the Lloyd–Max mixed-allocation winning intervals at zero correlation, with transitions at approximately .00409263, .01316536 and .08307724. The tested correlated cases from .2 through .9 select three interaction bits per terminal throughout.

**Correlated Gaussian calculation: PASS, with the sign qualification above.**

---

## 2.3 Stage-B raw CSV reconstruction

Audited raw records:

| Input | Rows |
|---|---:|
| `stage_b_per_scene.csv` | 924 |
| `stage_b_allocations.csv` | 924 |
| `stage_b_leakage.csv` | 392 |
| Independent physical scenes | 14 |
| Scored centers recorded across folds | 5,294 |
| Registered q values | 6 |
| Evaluated methods | 11 |

I checked uniqueness, finite numeric values, state ordering, allocation selections, no-message invariance, bit accounting and the correspondence between deployed single-packet decoder errors and leakage records.

Every state-integrated risk was independently reconstructed using

\[
D(q)=q(D_{11}+D_{00})+(0.5-q)(D_{10}+D_{01}).
\]

### Six-point equal-scene sweep

| q | CU | CX / Fixed | Adaptive | DPVQ | Charged | Adaptive X share |
|---:|---:|---:|---:|---:|---:|---:|
| .001 | .9544053 | .9456395 | .9472625 | .9248396 | .9468462 | 86.83% |
| .050 | .9438603 | .9280834 | .9300306 | .9249768 | .9310979 | 88.39% |
| .150 | .9223399 | .8922545 | .8923071 | .8863706 | .8947970 | 92.86% |
| .250 | .9008195 | .8564256 | .8564256 | .8503280 | .8580553 | 93.53% |
| .350 | .8792991 | .8205968 | .8203849 | .8143600 | .8220807 | 93.75% |
| .480 | .8513226 | .7740193 | .7737600 | .7659654 | .7753136 | 93.75% |

Fixed and CX coincide across the recorded folds. Receiver-only adjustment reproduces Fixed exactly.

### Integrated task and downstream distortion

| Method | Total loss | EPE | MSE |
|---|---:|---:|---:|
| CU | .9086745 | 13.6534853 | 368.6379116 |
| CX / Fixed | .8695032 | 13.5712585 | 370.5289883 |
| Receiver | .8695032 | 13.5712585 | 370.5289883 |
| Adaptive | .8700285 | 13.5867563 | 371.2556097 |
| DPVQ | .8611401 | 13.5916144 | 371.5144516 |
| Charged | .8713651 | 13.5779244 | 371.6408070 |

The independently reconstructed no-message scales were:

- Raw \(L_0=1.090165338110492\).
- Additive \(L_0=0.985246076230339\).
- Residual \(L_0=1.982812616808398\).

Adaptive increases integrated task loss by **0.06041%**, EPE by **0.11420%** and MSE by **0.19610%**.

The downstream failure is especially important because Fixed itself increases MSE relative to the no-message MSE of 369.195364.

## 2.4 Independent simultaneous bootstrap

I resampled complete physical-scene clusters 10,000 times with seed `71027`, preserving all methods, states and q values within a draw.

The expanded family contains 32 primary contrasts.

**Independent simultaneous critical value: 3.073728632885.**

All entries below are percentages.

| Gate | Independent estimate | Simultaneous 95% CI | Verdict |
|---|---:|---:|---|
| G1 — Worst leakage upper bound | 14.2929 | [1.1259, 27.4599] | FAIL |
| G2 — Low X−U | −0.8041 | [−1.4802, −0.1279] | FAIL |
| G3 — High U−X | 7.0910 | [6.0347, 8.1472] | **PASS** |
| G4 — Low X share | 86.8304 | [83.4409, 90.2198] | FAIL |
| G4 — High X share | 93.7500 | [93.7500, 93.7500] | — |
| G5 — Multiplicative DiD | −6.2869 | [−7.2867, −5.2871] | **PASS** |
| G6 — Additive DiD | 0.8032 | [0.2094, 1.3970] | FAIL |
| G7 — Adaptive savings | −0.0604 | [−0.1790, 0.0581] | FAIL |
| G8 — Excess over DPVQ | 1.0322 | [0.3076, 1.7567] | **PASS** |
| G9 — MSE savings | −0.1961 | [−0.6909, 0.2987] | FAIL |
| G9 — EPE savings | −0.1142 | [−0.3595, 0.1311] | — |

The G5 magnitude interpretation is supported by the adversarial review's explicit magnitude requirement.

**Reconstructed verdict: G3, G5 and G8 pass. Overall KILL.**

## 2.5 Leakage audit — Original six versus expanded 22

### Independently reconstructed R² point estimates

| Probe | Left | Right |
|---|---:|---:|
| Ridge | −1.1672% | −6.0933% |
| Polynomial | 5.6638% | 10.6354% |
| Forest | 10.1064% | 10.9627% |
| Quadratic | 10.0396% | 14.2929% |
| Fixed | 7.7764% | 13.8110% |
| DP0 | 9.2558% | **16.2938%** |
| DP1 | 8.4087% | 14.8371% |
| DP2 | 8.3230% | 14.4609% |
| DP3 | 8.4124% | 14.4609% |
| DP4 | 8.1817% | 14.4741% |
| DP5 | 8.1572% | 14.2623% |

The first three rows constitute the original six probes.

| Audit family | Primary contrasts | Critical value | Largest leakage UB | G1 | Overall |
|---|---:|---:|---:|---|---|
| Original | 16 | 3.056659315 | 19.184821% | PASS | KILL, 4/9 |
| Expanded | 32 | 3.073728633 | 27.459868% | FAIL | KILL, 3/9 |

The original largest upper endpoint comes from right-side polynomial regression. The expanded largest upper endpoint comes from right-side quadratic regression.

The largest point estimate belongs to right-side DP0.

### Transparency assessment

**PASS with post-hoc qualification.**

- `initial_summary.json` and `initial_verdict.json` preserve the initial result.
- The report explicitly discloses the expanded family and the motivation.
- The three historical hashes for the per-scene, allocation and q-sweep CSVs match the current files.
- The added deployed-decoder leakage observations agree exactly with their underlying single-receipt errors.
- Only G1 changes between the two complete 14-scene audits.

The expansion was selected after observing DEV results. Its nominal simultaneous coverage does not account for the full adaptive process of choosing additional probes.

This does not threaten the KILL decision. Both families independently reject advancement.

## 2.6 Why Interaction already wins at q = .001

The raw-state decomposition provides direct evidence.

| Contribution to CX−CU | At q=.001 |
|---|---:|
| Interaction cost, state 11 | −0.000162403 |
| Interaction cost, state 10 | −0.006711311 |
| Interaction cost, state 01 | −0.002745577 |
| Interaction cost, state 00 | 0 |
| Total interaction cost change | **−0.009619291** |
| Weighted unary penalty | +0.000853465 |
| Total loss difference | **−0.008765826** |

**Single-receipt states explain 98.31% of the interaction-cost advantage.**

Removing the observed single-receipt advantage algebraically, while retaining the other measured contributions, changes the total difference to approximately **+0.000691062**.

This establishes that the measured low-q advantage depends decisively on single-view prediction.

Eleven of the fourteen held-out scenes favor CX over CU at the low endpoint.

### Unary-weight sensitivity

I independently reselected allocations using the raw validation endpoint coefficients, then evaluated those choices against the four held-out state losses.

| w | Fixed | Adaptive | Gain | Low share | High share |
|---:|---:|---:|---:|---:|---:|
| .01 | .86042808 | .86108074 | −.07585% | 87.9464% | 94.8661% |
| .02 | .86950318 | .87002845 | −.06041% | 86.8304% | 93.7500% |
| .05 | .89685809 | .89700445 | −.01632% | 81.0268% | 93.7500% |
| .10 | .94313229 | .94206407 | .11326% | 78.7946% | 93.7500% |
| .50 | 1.29683683 | 1.29582673 | .07789% | 63.3929% | 87.7232% |
| 1.00 | 1.73275959 | 1.73142928 | .07677% | **58.7054%** | 80.5804% |

At \(w=1\), the independently recomputed low-q constrained CX−CU difference is −0.002780981. Single-receipt states account for **98.11%** of its interaction-cost advantage.

### Causal interpretation

The code supports a genuine source-model mismatch.

- Stereo views have substantial measured single-view cost predictability.
- Unary and interaction features originate from the same image patches.
- Explicit branch allocation does not identify independent latent information rates.
- The strongest measured single-view R² values are several times the approximately 2.44% Gaussian example threshold.

The 2.44% threshold applies to the specified Gaussian encoder model. It is not a universal stereo threshold.

The data establish the importance of single-receipt predictability. They do not uniquely identify the separate causal contributions of shared imagery, source dependence and finite decoder capacity.

No coding defect was found that accounts for the observed sign.

## 2.7 Additive and residualized controls

| Contrast | Independent estimate | 95% interval |
|---|---:|---:|
| Additive DiD | .8032% | [.2094%, 1.3970%] simultaneous |
| Residual low gap | .1303% | [−.2170%, .4554%] marginal |
| Residual high gap | 5.3429% | [4.6985%, 6.0483%] marginal |
| Residual DiD | −5.4732% | [−6.1633%, −4.8610%] marginal |
| Residual low share | 65.4018% | [57.3661%, 72.9911%] marginal |
| Residual high share | 92.8571% | [92.1875%, 93.5268%] marginal |
| Residual adaptive gain | .1275% | [.0113%, .2615%] marginal |

Residualization moves the low-q difference toward the hypothesized direction. The allocation still remains substantially above the registered 45% threshold.

The additive control fails equivalence because its simultaneous upper endpoint exceeds 1%.

Residualization also carries a material limitation. Subtracting two separately fitted conditional predictors can remove correlated signal twice. The residual no-message scale of approximately 1.983 demonstrates substantial out-of-fold distribution shift.

## 2.8 LOSO and visibility-proxy forensics

### LOSO hygiene

| Component | Source inspection | Assessment |
|---|---|---|
| Physical scene exclusion | `stereo.py:71–88` | PASS |
| Search step h | Training-scene disparity quantiles only | PASS |
| PCA and whitening | `codec.py:13–38`, fit prefix only | PASS |
| Codebook construction | `codec.py:78–96`, fit prefix only | PASS |
| Canonical directions | `codec.py:98–116`, training cross-moments | PASS |
| Allocation selection | Validation risks only | PASS |
| Final 11/10/01/00 decoders | Combined outer-training samples | PASS |
| Held-out evaluation | Held-out suffix after final fitting | PASS |
| Packet reconstruction | Recovered quantizer indices | PASS |

The code materializes held-out examples alongside training examples, but its fitted statistics use the appropriate prefix slices. I found no held-out data dependency in the inspected learning operations.

All **840 non-DPVQ method-scene-q records** agree with independent reconstruction of their allocation choices and held-out target-state errors.

The complete DPVQ candidate-search trajectory is not stored in the allocation CSV. Its search logic was inspected statically.

### Middlebury 2006 visibility proxy

The DEV manifest confirms six `disp1.png` records with divisor 3.0 and no official non-occlusion masks.

The code:

1. Divides disparity by the registered divisor.
2. Rejects nonpositive and out-of-frame projections.
3. Computes a maximum-disparity depth buffer at rounded right coordinates.
4. Retains projections within one-third pixel of that maximum.

This is a reasonable approximate visibility rule. Rounding, slanted surfaces and competing projections can still create visibility errors.

The eight 2014 records use `mask0nocc.png == 255` alongside finite positive disparity.

### Eight-scene 2014-only sensitivity

I repeated the 10,000-draw bootstrap using the eight 2014 held-out scene records.

| Gate | DEV14 | 2014-only estimate | 2014-only simultaneous CI | 2014 verdict |
|---|---|---:|---:|---|
| G1 | FAIL | 14.9852% | [−1.4903%, 31.4608%] | FAIL |
| G2 | FAIL | −1.0265% | [−2.0220%, −.0311%] | FAIL |
| G3 | PASS | 7.0976% | [5.9673%, 8.2279%] | PASS |
| G4 low | FAIL | 86.7188% | [81.1367%, 92.3008%] | FAIL |
| G5 | PASS | −6.0710% | [−7.4003%, −4.7418%] | **FAIL** |
| G6 | FAIL | .6993% | [.0378%, 1.3607%] | FAIL |
| G7 | FAIL | −.1033% | [−.2313%, .0246%] | FAIL |
| G8 | PASS | .9330% | [.2094%, 1.6565%] | PASS |
| G9 EPE | FAIL | −.0050% | [−.1580%, .1480%] | FAIL |
| G9 MSE | FAIL | −.0736% | [−.3110%, .1638%] | FAIL |

**One expanded-family gate changes. G5 loses simultaneous significance at the registered 5% magnitude threshold.**

The 2014-only expanded result is **KILL, 2/9**.

Under the original leakage family, the restricted G1 upper endpoint also increases to 21.9174%, causing the original G1 PASS to disappear.

This is an evaluation-only restriction. The archived fold models were trained with the remaining 13 DEV scenes, including 2006 examples. A completely 2014-only seven-training-scene LOSO refit cannot be reconstructed from the supplied CSVs.

## 2.9 P1 numerical discrepancy ledger

| Comparison | Exact `max_abs_diff` |
|---|---:|
| Reconstructed six-point sweep vs stored sweep | `1.7053025658242404e-13` |
| Integrated quantities vs summary JSON | `5.684341886080802e-14` |
| Expanded points and intervals vs summary | `1.4988010832439613e-15` |
| Original points and intervals vs summary | `1.0824674490095276e-15` |
| Expanded bootstrap critical value | `2.353672812205332e-14` |
| Markdown decision table, percentage points | `4.777712675602119e-05` |
| Markdown Stage-B percentage tables, percentage points | `4.99623729828258e-05` |
| Markdown Stage-B native-unit tables | `4.9617665309753534e-08` |
| Markdown Stage-A analytical tables | `4.7357109256296326e-07` |
| `gate_verdict.json`, categorical mismatch | **0** |
| `initial_verdict.json`, categorical mismatch | **0** |

The Markdown differences are consistent with displayed decimal rounding. Verdict JSON files contain categorical decisions, so their meaningful comparison is exact equality.

---

# 3. R7-P2 — The Conditional Value of Age

**Independent verdict: KILL, 2/7 primary gates.**

## 3.1 Corrected Gaussian geometry

I independently integrated the 64-cell saturating local Gaussian quantizer and calculated the conditional sign-code gains using direct quadrature over the local observation.

| Quantity | Independent value |
|---|---:|
| \(a\) | .600000000000 |
| \(b\) | .077760000000 |
| Fresh sign gain | .381971863421 |
| Old sign gain | .049503553499 |
| Local quantizer error \(\epsilon\) | **.001305475781** |
| Aligned fresh sign arrival increment | .000001102512 |
| Literal unaligned exact fresh increment | **.180106036534** |
| Literal gain / isolated old sign gain | **3.638244606753** |
| Low half-rate upper bound | .374736800000 |
| High half-rate upper bound | .045959500000 |
| Published low allocation upper bound | .482210049527 |
| Published high allocation lower bound | .568945832860 |

### Precision correction and strengthened converse

The published conservative low bound evaluates to **0.482210049527**. Consequently, its direct implication is \(r^*(.01)<.4823\), as correctly printed in `REPORT.md`.

The checklist's stricter \(r^*(.01)<.4822\) does not follow by simply rounding that expression.

It can independently be established through a stronger feasible competitor. On local arrival, the fresh-sign scheme can ignore its remote message and use the local reconstruction. Its feasible total gain is at least

\[
.99g_F+.01(1-\epsilon).
\]

Combining this with the existing converse upper bound gives

\[
r^*(.01)\le 0.466691476<0.4822.
\]

Using the independently integrated quantization error in the high-p inequality also strengthens the corresponding lower bound to approximately 0.628066.

The original published converse remains valid.

### Literal sensor orientation bug

The independently calculated residual predictive gain is

\[
\frac{0.6\sin^2(\pi/8)}
{1-0.6\cos^2(\pi/8)}
=0.180106036534.
\]

This reproduces the factor of 3.638245 relative to the old-only sign gain.

The original literal sensor geometry invalidates the intended arbitrary-encoder high-p argument. The implemented prediction-aligned Stage-A geometry corrects that issue.

## 3.2 Angle sweep

At \(p=.995\):

| Angle | Fresh incremental gain | Old incremental gain | Winner |
|---:|---:|---:|---|
| 0° | .001911 | .049504 | Old |
| 5° | .006808 | .049148 | Old |
| 10° | .021003 | .048090 | Old |
| 15° | .043139 | .046357 | Old |
| 20° | .071322 | .043995 | Fresh |
| 25° | .103499 | .041067 | Fresh |
| 45° | .238222 | .025501 | Fresh |
| 90° | .381972 | .000248 | Fresh |

The independently solved continuous crossover is approximately **15.575944°**.

I recomputed all 133 angle-probability combinations. The sign-code and mixture quantities match the stored sweep within `2.463307335887066e-16`.

I also independently optimized the Gaussian test-channel reference using higher-order quadrature and an alternative numerical optimizer. The maximum gain discrepancy was `1.9373391779708982e-14`.

**Stage-A analytical reproduction: PASS.**

The experiment demonstrates pronounced dependence on the selected sensor geometry.

---

## 3.3 Stage-C raw participant reconstruction

| Quantity | Verified count |
|---|---:|
| Participant CSV records | 5,292 |
| Participants | 21 |
| Participant folds | 7 |
| Evaluation participants per fold | 3 |
| Training participants per fold | 18 |
| Locomotion windows | 3,285 |
| All-activity windows | 7,352 |
| Representations and activity scopes | 4 |
| Weighting schemes | 2 |
| Reconstructed probability-sweep rows | 504 |
| Reconstructed bootstrap families | 8 |
| Classical bit allocations | 196 |

For every row I reconstructed

\[
D(p)=(1-p)D_{\mathrm{missed}}+pD_{\mathrm{arrived}}.
\]

The maximum discrepancy from the raw recorded D was `1.4210854715202004e-14`.

### Integrated equal-participant and window-weighted losses

All entries are normalized by the corresponding weighted no-message loss. The table averages the seven registered probabilities.

| Scope | Weighting | Fresh | Old | Privileged fresh | Fixed | Adaptive | Classical |
|---|---|---:|---:|---:|---:|---:|---:|
| Locomotion | Participant | .193426 | .356948 | .035466 | .193325 | .193219 | **.101529** |
| Locomotion | Window | .193531 | .356909 | .035264 | .193407 | .193308 | **.101576** |
| All six | Participant | .273109 | .386227 | .039860 | .270979 | .270908 | **.139202** |
| All six | Window | .273660 | .386668 | .039696 | .271506 | .271441 | **.139200** |
| Raw locomotion | Participant | .318050 | .531626 | .118277 | .318050 | .317894 | **.236886** |
| Raw locomotion | Window | .318483 | .533717 | .117528 | .318483 | .318322 | **.236678** |
| Raw all six | Participant | .364686 | .473128 | .084918 | .364686 | .364686 | **.242082** |
| Raw all six | Window | .363563 | .471853 | .084491 | .363563 | .363563 | **.241800** |

The classical method wins among budgeted implementations in all eight analyses.

### Primary locomotion probability sweep

| p | Fresh | Old | Privileged fresh | Adaptive | Classical | C(p) |
|---:|---:|---:|---:|---:|---:|---:|
| .010 | .360504 | .686445 | .058594 | .360234 | .178745 | −.325941 |
| .100 | .329861 | .626013 | .054353 | .329622 | .164235 | −.296152 |
| .300 | .261765 | .491720 | .044926 | .261595 | .134121 | −.229955 |
| .500 | .193669 | .357427 | .035500 | .193568 | .103942 | −.163758 |
| .700 | .125573 | .223134 | .026073 | .125541 | .073632 | −.097561 |
| .900 | .057477 | .088842 | .016647 | .057516 | .039840 | −.031364 |
| .995 | .025132 | .025052 | .012169 | .024459 | .016186 | **+.000079** |

The primary no-message scale is \(L_0=33.857775902743\).

## 3.4 Independent simultaneous participant bootstrap

I drew 21 participant IDs with replacement 10,000 times using seed `72026`. Window-weighted analyses retained participant-cluster resampling.

The primary simultaneous critical value is **2.634508404959**.

| Gate | Independent estimate | Simultaneous 95% CI | Verdict |
|---|---:|---:|---|
| G1 — Isolated gain ratio | 2.073035 | [1.838464, 2.307606] | FAIL |
| G2 — C(.01) | −.325941 | [−.369747, −.282135] | **PASS** |
| G3 — C(.995) | +.000079 | [−.000614, .000773] | FAIL |
| G4 — Privileged minus Old | −.012884 | [−.015646, −.010121] | FAIL |
| G5 — Orientation change | .020985 | [.014996, .026973] | FAIL |
| G5 — Rotated C(.995) | −.020905 | [−.027217, −.014594] | — |
| G6 — Older coefficient share change | .195436 | [.171130, .219742] | **PASS** |
| G7 — Savings vs Fixed | .000546 | [.000136, .000957] | FAIL |
| G7 — Savings vs Classical | −.903099 | [−1.130688, −.675510] | — |

G1 fails despite its favorable point estimate. Its simultaneous lower endpoint is below 2.

For G3, even the upper confidence endpoint is approximately nineteen times smaller than the required .015 improvement.

### Scope and weighting robustness

| Scope | Weighting | C(.01) | C(.995) | Privileged−Old | Adaptive savings vs Classical | Passing gates |
|---|---|---:|---:|---:|---:|---|
| Locomotion | Participant | −.325941 | +.000079 | −.012884 | −90.31% | G2, G6 |
| Locomotion | Window | −.325596 | +.000022 | −.012916 | −90.31% | G2, G6 |
| All six | Participant | −.225294 | −.000124 | −.017036 | −94.62% | G2, G6 |
| All six | Window | −.225047 | −.000153 | −.017007 | −95.00% | G2, G6 |
| Raw locomotion | Participant | −.330960 | −.095338 | −.204765 | −34.20% | G1, G2 |
| Raw locomotion | Window | −.333296 | −.096313 | −.207069 | −34.50% | G1, G2 |
| Raw all six | Participant | −.166909 | −.049549 | −.203989 | −50.65% | G2 |
| Raw all six | Window | −.166476 | −.049680 | −.203853 | −50.36% | G2 |

**All eight analyses independently return KILL.**

## 3.5 Why C(.995) is practically zero

The raw participant records permit an exact separation of the two availability states.

### Normalized residual losses

| Encoder | Local missed | Local arrived | Combined at p=.995 |
|---|---:|---:|---:|
| Fresh sign | .363908807 | .023429484 | .025131881 |
| Old sign | .693159492 | .021695158 | .025052479 |
| Privileged fresh | .059065788 | .011933300 | .012168963 |

Therefore,

\[
C_{\mathrm{missed}}=-0.329250684619
\]

and

\[
C_{\mathrm{arrived}}=+0.001734326354.
\]

At the high endpoint,

\[
\begin{aligned}
C(.995)
&=.005(-.329250684619)\\
&\quad+.995(.001734326354)\\
&=-.001646253423+.001725654722\\
&=\mathbf{+.000079401299}.
\end{aligned}
\]

This is a near cancellation between two measured effects.

The implied equal-participant crossover occurs at approximately **p=.9947601**, extremely close to the final registered endpoint.

### Participant heterogeneity

| Diagnostic | Independent result |
|---|---:|
| Participants favoring Fresh on misses | 21/21 |
| Participants favoring Old on arrivals | 20/21 |
| Participants favoring Old at p=.995 | **8/21** |
| Participants favoring privileged Fresh over Old at p=.995 | **21/21** |
| Median participant C(.995) | −.0001604 |
| Minimum participant C(.995) | −.0018704 |
| Maximum participant C(.995) | +.0023906 |
| Leave-one-participant-out aggregate range | [−.0000506, +.0001712] |

The sign is unstable to omitting an individual participant.

The privileged result is much stronger. Every participant favors the uncompressed fresh observation over the 32-bit Old encoder at p=.995.

### Local residual variance qualification

Conditional on having the local code, the Fresh and Old sign reconstructions leave approximately 2.34% and 2.17% of no-message loss, respectively. Uncompressed Fresh lowers that figure to approximately 1.19%.

The incremental difference between the sign encoders is tiny relative to the remaining information available in uncompressed Fresh.

The participant CSV does not contain a local-only decoder outcome. Consequently, the exact local-only residual variance cannot be identified independently from these records. The reported joint residual losses above are directly identifiable.

### Geometry confounder

The recorded fitted AF and AO orientations have mean absolute cosine approximately **0.5865** across locomotion folds and modes. They differ materially from the orthogonal analytical construction.

The raw all-six AF and AO axis sets agree in every fold, with one ordering permutation. That makes the orientation intervention effectively uninformative there.

The high-p sign change disappears under all-six pooling and both raw-axis controls.

These results strongly undermine transfer of the Gaussian necessity argument to the real representation.

---

## 3.6 FIR causality and participant disjointness

### FIR source inspection

In `representation.py:35–55`, the reversed time axis and 48-sample sliding-window construction imply

\[
H_{k,j}=x_{127-k-j},
\qquad
0\le k\le25,\quad0\le j\le47.
\]

I independently verified this indexing using synthetic time-index arrays.

| Component | Earliest source index | Latest source index |
|---|---:|---:|
| Current target | 80 | 127 |
| Fresh lag 1 | 79 | 126 |
| Old lag 10 | 70 | 117 |
| Old lag 12 | 68 | 115 |
| Maximum lag 25 | 55 | 102 |
| Entire remote buffer | 55 | **126** |

The deployed remote representation cannot access sample 127 or any later sample.

The FFT is used for training-only frequency selection. The evaluated representation uses the causal finite impulse response construction.

The physical control uses the corresponding historical indices relative to its four registered anchors.

**Future-sample leakage in the implemented remote features: zero.**

This certification begins at the supplied UCI HAR signals. Upstream preprocessing of the original dataset was outside the executable audit boundary.

### Participant separation

I verified all 28 recorded fold designs against the DEV manifest.

| Fold | Evaluation participants |
|---:|---|
| 0 | 1, 14, 23 |
| 1 | 3, 15, 25 |
| 2 | 5, 16, 26 |
| 3 | 6, 17, 27 |
| 4 | 7, 19, 28 |
| 5 | 8, 21, 29 |
| 6 | 11, 22, 30 |

Every design contains exactly 18 training participants and three evaluation participants. Evaluation IDs partition the 21 registered participants exactly once per scope.

All participant CSV rows agree with their recorded fold and selected old lag.

There is zero train/evaluation participant overlap within each fold. Accordingly, within-person overlapping windows cannot straddle that fold's training and evaluation partitions. Training partitions naturally overlap between cross-validation folds.

The preserved fold-zero perturbation records support unchanged training choices after replacing held-out signals, and unchanged remote history after editing the final sample.

**Causality and grouped-split implementation: PASS.**

---

## 3.7 Classical-CondGauss-RemoteRD forensic audit

### Encoder information flow

I inspected `coding.py:41–131` and the calling logic in `run_stage_c.py`.

The classical encoder uses:

- A causal \(25\times32=800\)-coordinate historical buffer.
- Training-weighted covariance and cross-covariance matrices.
- A p-dependent conditional canonical transform.
- Sixty-four candidate predictive coordinates.
- Integer allocation of zero through six bits per coordinate.
- Ordinary scalar quantization or modulo binning.
- Separate receiver fits for the two availability states.

Held-out targets and local measurements participate in evaluation, while the learned maps use zero-weighted held-out rows.

The encoder does not receive per-example local arrival information.

### Modulo-bit accounting

For a coordinate assigned \(b\) bits, the transmitted modulo index is

\[
I=\left\lfloor Z/\Delta\right\rfloor\bmod 2^b.
\]

There are exactly \(2^b\) possible indices.

The miss decoder unwraps around zero. The arrival decoder unwraps around a prediction derived from the received local code. Both use the same transmitted index.

The decoder's prediction is legitimate receiver-side information within the specified model. No additional wrap integer is transmitted.

### Independent checks of all 196 bit maps

| Scope | Allocations | Minimum modulo bits | Maximum modulo bits | Sum of modulo bits |
|---|---:|---:|---:|---:|
| Locomotion | 49 | 0 | 15 | 68 |
| All six | 49 | 0 | 9 | 40 |
| Raw locomotion | 49 | 0 | 8 | 56 |
| Raw all six | 49 | 0 | 4 | 48 |

Every recorded map:

- Contains 64 integer widths.
- Has widths in `[0,6]`.
- Sums to exactly **32 bits**.
- Has a valid recorded modulo subtotal.
- Has a 25-lag coefficient-mass vector summing to one within floating-point tolerance.
- Reproduces the participant CSV's older-share field.

Sixty-five of the 196 allocations use at least one modulo bit.

The mean locomotion modulo subtotal increases from zero at p=.01 to **9.285714 bits** at p=.995.

### Reconciliation of the −90.31% result

\[
1-\frac{0.193219190}{0.101528709}
=-0.903099059.
\]

Adaptive incurs 90.31% higher integrated distortion than Classical. Equivalently, Classical reduces distortion by approximately **47.45%** relative to Adaptive.

Classical beats Adaptive for all 21 locomotion participants when integrated over the probability grid.

I found no free-bit or hidden-target mechanism explaining this difference.

The classical method benefits from simultaneous changes in historical access, representation, bit allocation and decoder-side binning. Its superiority cannot isolate the causal value of buffer length alone.

### Accounting qualification

P2 implements finite index cardinalities and exact allocation arithmetic. It does not serialize each complete 256-bit packet and recover the index stream through an independent packet parser.

The recorded fits also preserve modulo subtotals without preserving an individual modulo-selection flag for every coordinate. I verified the totals and source logic, but cannot reconstruct every historical modulo index from the participant CSV.

**Classical budget and information-flow audit: PASS within the implemented finite-code model.**

## 3.8 P2 numerical discrepancy ledger

| Comparison | Exact `max_abs_diff` |
|---|---:|
| Raw state mixture vs recorded D | `1.4210854715202004e-14` |
| All 504 reconstructed aggregate rows | `1.0658141036401503e-14` |
| Eight bootstrap families, points and intervals | `5.551115123125783e-14` |
| Bootstrap critical values | `9.539036227579345e-13` |
| Lag-share accounting | `3.0531133177191805e-16` |
| Markdown normalized tables | `4.998892240981601e-07` |
| Markdown gate tables | `4.9682633975967e-07` |
| Markdown additional scope and L₀ quantities | `4.833978044967158e-07` |
| Stage-A sign and mixture sweep | `2.463307335887066e-16` |
| Stage-A independently optimized Gaussian gains | `1.9373391779708982e-14` |
| Stage-A Gaussian optimizer allocation | `6.526348617086342e-08` |
| `gate_verdict.json`, categorical mismatch | **0** |

All differences are compatible with numerical optimization precision, floating-point aggregation order or Markdown rounding.

The eight stored scientific-output replay hashes also match the current files.

---

# 4. Holdout integrity, accounting and resources

## 4.1 All 15 locked confirmation holdouts

I reconciled the protected inventory against `STATUS.md`, the experiment plan, the two DEV manifests, source-level guards and historical audit records.

| # | Locked confirmation resource | Observed unauthorized opens |
|---:|---|---:|
| 1 | CORD-V2-TEST100 | 0 |
| 2 | FUNSD-TE50 | 0 |
| 3 | FSDD-HOLD-2SPK | 0 |
| 4 | CLINC150-CONFIRM-TEST-V2 | 0 |
| 5 | R2-P3 confirmation seeds 10000–10047 | 0 observed uses |
| 6 | BBH-SHUFF7-CONFIRM100 | 0 |
| 7 | BBH-ARITH2-CONFIRM100 | 0 |
| 8 | OSCD-RGB-CONFIRM10 | 0 |
| 9 | LEVIRCD256-CONFIRM2048 | 0 |
| 10 | CELEBA20K-CONFIRM2440 | 0 |
| 11 | CHARTQA-TBL-CONFIRM1508 | 0 |
| 12 | MIDD2014-Q-CONFIRM4 | 0 |
| 13 | OI-R6-CONFIRM128 | 0 |
| 14 | MIDD2006-CONFIRM5 | 0 |
| 15 | UCIHAR-CONFIRM9 | 0 |

### R7-P1 evidence

- Registered DEV manifest SHA-256 matches `9f2c67626ce322e7d8673317f8b152db29994e6f96a319ee92455e6ddd1f42cf`.
- The manifest contains fourteen distinct registered scenes.
- The Stage-B audit log identifies exactly **50 allowed dataset files**.
- The observed file set equals the manifest-derived allowed set.
- All five recorded audit stages contain zero violations.
- No confirmation-resource access was identified in the source.

### R7-P2 evidence

- Registered DEV manifest SHA-256 matches `840bbf28542e39ea15f98b2a61c6355674e764b6f932345caf5df05a0e6876aa`.
- The manifest declares zero participant overlap with CONFIRM9.
- The data loader explicitly selects the official training split.
- The speech loader uses four allowed DEV speakers and validates filenames.
- The guard contains **22 run entries covering 12,574 audited events**, with zero recorded violations.
- One incomplete verification entry is preserved. The report discloses the verifier correction and subsequent successful replay.

### Certification boundary

P1 has stronger file-level access evidence. P2 records event counts and violations without a complete successful-open path ledger.

Python audit hooks cannot establish universal historical non-access across native libraries, unrelated processes or unrecorded executions. The synthetic confirmation-seed resource also requires source and execution review beyond filename filtering.

**Holdout disposition for both experiments: PASS — zero unauthorized accesses observed across the 15 protected resources.** An unconditional system-wide forensic certificate is unavailable from the supplied artifacts.

## 4.2 Exact bit ledgers

| Experiment | Payload | Headers | Attempted total | Result |
|---|---:|---:|---:|---|
| P1 standard | 2 × 96 | 2 × 16 | **224** | PASS |
| P1 charged | 2 × (93 + 3) | 2 × 16 | **224** | PASS |
| P2 finite encoders | 32 + 192 | 2 × 16 | **256** | PASS |
| P2 privileged Fresh | Exact uncompressed remote | Separately designated | Outside budget | Correctly labelled |

P1's tilted VQ uses eight seven-bit and eight five-bit subvectors per terminal. The regular paired VQ uses sixteen six-bit indices.

All 924 P1 records satisfy the ledger. The code packs each terminal packet into fourteen bytes.

All 4,116 budgeted P2 participant records satisfy the ledger. The remaining 1,176 privileged records are explicitly distinguished from budgeted competitors.

No uncharged per-example oracle, failure-state feedback or extra transmitted modulo integer was identified.

## 4.3 Resource audit

| Check | R7-P1 | R7-P2 |
|---|---|---|
| CUDA visibility disabled by launcher | Yes | Yes |
| CPU numerical implementation | Yes | Yes |
| GPU-dependent model execution identified | No | No |
| GPU-min supported by evidence | 0 | 0 |
| Independent historical device telemetry | Unavailable | Unavailable |
| Historical 25-minute wall-cap certification | Insufficient timing evidence | Insufficient timing evidence |

The source, launchers and available records consistently support CPU-only execution. Independent historical accelerator telemetry and complete wall-clock receipts were unavailable.

This audit itself used CPU only.

---

# 5. Remaining scientific caveats

| Issue | Severity | Effect on disposition |
|---|---|---|
| P1 single-view predictability | High | Directly undermines the proposed real-source mechanism |
| P1 2014-only G5 instability | High | Further weakens advancement |
| P1 post-hoc leakage expansion | Moderate | Limits interpretation of nominal coverage |
| P1 approximate 2006 visibility | Moderate | Limits cross-collection comparability |
| P1 shared unary and interaction imagery | High | Prevents literal transfer of independent-information allocation |
| P2 sensor geometry dependence | High | Weakens transfer of the Gaussian theorem |
| P2 near-cancellation and participant heterogeneity | High | Undermines a robust real-data reversal |
| P2 privileged Fresh wins for every primary participant | High | Directly contradicts the proposed necessity claim |
| P2 G6 coefficient-based attribution | Moderate | Insufficient evidence of information-theoretic age allocation |
| Both studies' overlapping CV training sets | Moderate | Bootstrap intervals condition on fitted folds |
| Historical guard completeness | Moderate | Limits unconditional forensic certification |

The confidence intervals reproduce the specified procedures. Both procedures condition on existing cross-validation fits and omit uncertainty from retraining on newly sampled clusters.

P2 G6 deserves particular caution because the same fold-level allocation is assigned to three evaluation participants. There are seven distinct, overlapping training designs.

These limitations do not rescue either candidate.

---

# 6. Final machine-readable disposition

```json
{
  "audit": "R7-AUDIT",
  "mode": "READ_ONLY",
  "repository_files_modified": 0,
  "confirmation_resources_opened_by_auditor": 0,
  "R7-P1": {
    "NUMERICAL_REPRODUCTION": "PASS",
    "max_abs_diff_raw_aggregates": 1.7053025658242404e-13,
    "max_abs_diff_bootstrap_contrasts": 1.4988010832439613e-15,
    "gate_verdict_mismatches": 0,
    "CODE_AND_CONFOUNDER_AUDIT": "CAVEATED",
    "HOLDOUT_INTEGRITY": "PASS (0/15 observed)",
    "BIT_LEDGER": "PASS (224 bits)",
    "GPU_MINUTES": 0,
    "registered_gates_passed": 3,
    "registered_gates_total": 9,
    "initial_gates_passed": 4,
    "MIDD2014_only_evaluation_gates_passed": 2,
    "passing_gates": ["G3", "G5", "G8"],
    "CONFIRMATION_AUTHORIZATION": "BLOCKED (KILL UPHELD)"
  },
  "R7-P2": {
    "NUMERICAL_REPRODUCTION": "PASS",
    "max_abs_diff_raw_aggregates": 1.0658141036401503e-14,
    "max_abs_diff_bootstrap_contrasts": 5.551115123125783e-14,
    "gate_verdict_mismatches": 0,
    "CODE_AND_CONFOUNDER_AUDIT": "CAVEATED",
    "HOLDOUT_INTEGRITY": "PASS (0/15 observed)",
    "BIT_LEDGER": "PASS (256 bits)",
    "GPU_MINUTES": 0,
    "registered_gates_passed": 2,
    "registered_gates_total": 7,
    "passing_gates": ["G2", "G6"],
    "sensitivity_analyses_killed": 8,
    "CONFIRMATION_AUTHORIZATION": "BLOCKED (KILL UPHELD)"
  },
  "historical_access_certification": "LIMITED_TO_AVAILABLE_SOURCE_AND_AUDIT_RECORDS",
  "advancement_authorized": false,
  "confirmation_holdouts_to_remain_locked": 15
}
```

**Final independent judgment:** Both analytical constructions survive within their restricted mathematical assumptions. Both real-data development experiments fail their registered advancement requirements. No result-changing implementation bug was identified. Neither candidate warrants confirmation access, neural escalation or a discretionary retest under the existing registration.

**Round 7 advances zero candidates. All 15 confirmation holdouts remain locked.**