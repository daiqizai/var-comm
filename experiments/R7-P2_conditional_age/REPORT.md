# R7-P2 · Does a reliable local sensor reverse freshness priority?

**KILL on UCIHAR-DEV21.** Only G2 and G6 pass for locomotion. Across 21 participants, fresh had 2.073 times the isolated predictive gain of old, but the simultaneous lower bound was 1.838. At high reliability the two sign encoders nearly tied. Old's advantage was 0.000079 of target variance, far below 0.015. Uncompressed fresh beat old by 0.012884 of target variance. The Gaussian necessity result survives only with its specified geometry and assumptions.

The adaptive code saved 0.055% against the best fixed split. Its integrated distortion was 90.31% higher than the full-history classical code's. The data give no basis for a claim about every optimal real encoder.

## Primary decision

Positive C favors old. All reductions and contrasts use fractions, so 0.01 means one percent. Both rows of a compound gate must pass. G5 also requires a positive fresh-aligned contrast.

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 2.073035 | [1.903084, 2.251771] | [1.838464, 2.307606] | LB ≥ 2 | FAIL |
| P2-G2 | C(.01) | -0.325941 | [-0.354192, -0.290852] | [-0.369747, -0.282135] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | 0.000079 | [-0.000426, 0.000603] | [-0.000614, 0.000773] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.012884 | [-0.014776, -0.010734] | [-0.015646, -0.010121] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | 0.020985 | [0.016849, 0.025733] | [0.014996, 0.026973] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.020905 | [-0.025898, -0.016524] | [-0.027217, -0.014594] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | 0.195436 | [0.177080, 0.213046] | [0.171130, 0.219742] | LB > 0 | PASS |
| P2-G7 | Savings vs fixed | 0.000546 | [0.000270, 0.000876] | [0.000136, 0.000957] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.903099 | [-1.097069, -0.782324] | [-1.130688, -0.675510] | LB ≥ −.02 | FAIL |

## Immediate kill checks

| Representation and sample | Windows | C(.01) | C(.995) | ∞ minus old | Adaptive vs classical | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Causal modes, locomotion | 3285 | -0.325941 | 0.000079 | -0.012884 | -0.903099 | KILL |
| Causal modes, all six | 7352 | -0.225294 | -0.000124 | -0.017036 | -0.946153 | KILL |
| Physical axes, locomotion | 3285 | -0.330960 | -0.095338 | -0.204765 | -0.341974 | KILL |
| Physical axes, all six | 7352 | -0.166909 | -0.049549 | -0.203989 | -0.506460 | KILL |

* **All six activities** — Adding sitting, standing and laying changes the small positive high-p point estimate to a small negative one. The pooled six-activity sensitivity gives no evidence of reversal. It does not establish a separate effect in each activity.
* **History** — The 25-lag classical encoder wins on integrated distortion in all four analyses. This comparison changes both history and coding strategy, so it cannot isolate the causal contribution of buffer length.
* **Physical axes** — Fresh still wins at high p on the raw control. The tiny locomotion sign change appears only with the constructed modes. The raw target and sensor construction also change, so this comparison cannot establish that quadrature alone caused it.

## Stage A · Exact Gaussian geometry

There are 32 independent stationary two-dimensional modes. Rotation by π/8 and contraction by √0.6 per step with innovation variance 0.4 preserve unit covariance. The prediction directions are separated by 4π/8. All gains below refer to one mode, with total target variance 2. A 64-cell scalar quantizer has internal edges −3.875 through 3.875 at spacing 1/8 and saturating end cells. Reconstruction uses the Gaussian mean in each cell.

| Quantity | Value |
| --- | --- |
| a | 0.6 |
| b | 0.07776 |
| cov_FO | 2.20436423847e-17 |
| epsilon | 0.00130547578092 |
| sign_F | 0.381971863421 |
| sign_O | 0.0495035534993 |
| aligned_sign_F_arrived | 1.10251210383e-06 |
| literal_exact_fresh_increment | 0.180106036534 |
| literal_ratio | 3.63824460675 |
| low_half_bound | 0.3747368 |
| high_half_bound | 0.0459595 |
| low_upper | 0.482210049527 |
| high_lower | 0.56894583286 |

With aligned A the local quantization error is below 0.0041. Literal e₁ instead leaves exact fresh evidence with gain a sin²(π/8) / (1 − a cos²(π/8)) given an exact local measurement. That is 3.638 times the old sign gain in isolation. This comparison uses uncompressed fresh and an exact literal sensor. The sign-coded aligned number uses quantized local data.

For r = I(O³², M given F³²) / 32 in bits and f(x) = 1 − 2^(−2x), independence and the message budget give I(F³², M) / 32 ≤ 1 − r. Gaussian squared-error rate bounds limit missed-state gain to a f(1 − r) + 3b/4. With delivery, total gain cannot exceed 2. At p = .01 the weighted upper bound must at least match the fresh sign code. At .995 the incremental gain over local alone is at most b f(r) + (1 − p)a + p·0.0041, which must match the old sign code. Solving yields **r★(.01) < .4823 and r★(.995) > .5689** for every optimum in this model. This r measures conditional information, distinct from literal bit positions.

### Aligned sweep

Incremental gains over local alone use exact two-state weighting. The half split uses 16 signs per lag. The best sign split searches all 33 counts. The Gaussian reference optimizes a blind two-coordinate Gaussian test channel with sum rate one bit per mode, including quantized local reconstruction by 24-node Gaussian quadrature. It is an ideal mutual-information rate calculation. Only the sign codes here are literal finite packets.

| p | Fresh | Old | Half | Best old bits | Gaussian | Gaussian r |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.378152 | 0.049504 | 0.213828 | 0 | 0.445500 | 0.000000 |
| 0.1 | 0.343775 | 0.049504 | 0.196639 | 0 | 0.405000 | 0.000000 |
| 0.3 | 0.267381 | 0.049504 | 0.158442 | 0 | 0.315000 | 0.000000 |
| 0.5 | 0.190986 | 0.049504 | 0.120245 | 0 | 0.225026 | 0.013032 |
| 0.7 | 0.114592 | 0.049504 | 0.082048 | 0 | 0.139453 | 0.197271 |
| 0.9 | 0.038198 | 0.049504 | 0.043851 | 32 | 0.069455 | 0.593505 |
| 0.995 | 0.001911 | 0.049504 | 0.025707 | 32 | 0.058320 | 1.000000 |

### Angle sweep at p = .995

Angles start from the prediction direction of fresh. At p = .995 old wins through 15 degrees on this grid and fresh wins from 20 degrees onward. The [complete sweep](results/stage_a_sweep.csv) covers 19 angles and seven probabilities.

| Degrees | Fresh | Old | Best old bits | Gaussian | Gaussian r |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.001911 | 0.049504 | 32 | 0.058320 | 1.000000 |
| 5 | 0.006808 | 0.049148 | 32 | 0.063658 | 0.907503 |
| 10 | 0.021003 | 0.048090 | 32 | 0.078822 | 0.720804 |
| 15 | 0.043139 | 0.046357 | 32 | 0.102166 | 0.540729 |
| 20 | 0.071322 | 0.043995 | 0 | 0.131788 | 0.397953 |
| 25 | 0.103499 | 0.041067 | 0 | 0.165603 | 0.291988 |
| 30 | 0.137743 | 0.037652 | 0 | 0.201566 | 0.214733 |
| 35 | 0.172420 | 0.033846 | 0 | 0.237875 | 0.158285 |
| 40 | 0.206235 | 0.029756 | 0 | 0.273086 | 0.116627 |
| 45 | 0.238222 | 0.025501 | 0 | 0.306133 | 0.085517 |
| 50 | 0.267691 | 0.021209 | 0 | 0.336298 | 0.062030 |
| 55 | 0.294173 | 0.017010 | 0 | 0.363135 | 0.044163 |
| 60 | 0.317366 | 0.013038 | 0 | 0.386410 | 0.030529 |
| 65 | 0.337094 | 0.009419 | 0 | 0.406026 | 0.020165 |
| 70 | 0.353263 | 0.006274 | 0 | 0.421975 | 0.012399 |
| 75 | 0.365835 | 0.003707 | 0 | 0.434294 | 0.006765 |
| 80 | 0.374806 | 0.001808 | 0 | 0.443040 | 0.002943 |
| 85 | 0.380181 | 0.000641 | 0 | 0.448263 | 0.000726 |
| 90 | 0.381972 | 0.000248 | 0 | 0.450000 | 0.000000 |

## Stage B · Four-speaker smoke test only

Three of four held-out speakers flipped. George strongly favored fresh at both endpoints. These four speakers provide no population estimate.

All 2,000 DEV WAVs passed manifest hashes. At 8 kHz, 400-sample trailing frames advance by 160 samples. A demeaned 320-sample tail must exceed 0.01 RMS and its strongest autocorrelation at lags 25–100 must exceed 40% of zero-lag energy. The three training speakers equally determine the strongest 80–320 Hz band on a 10 Hz grid. A trailing 240-tap complex exponential with 70-sample decay gives one complex target. Real observations use lag 1 and lag 1 plus a rounded quarter period. A training-fitted projection gives a six-bit local measurement and each remote code sends one sign in this single-mode smoke test. Separate least-squares conditional means score both delivery states.

| Held-out speaker | Frames | Hz | Old lag | C(.01) | C(.995) | Flip |
| --- | --- | --- | --- | --- | --- | --- |
| george | 7805 | 220 | 10 | -0.231808 | -0.862701 | False |
| jackson | 8515 | 320 | 7 | -0.031385 | 0.185850 | True |
| lucas | 4636 | 320 | 7 | -0.035598 | 0.135047 | True |
| nicolas | 5792 | 320 | 7 | -0.017068 | 0.093802 | True |

## Stage C · Design and scope

The official train split contains 7,352 overlapping 128-sample windows from 21 people at 50 Hz. The manifest fixes seven three-person evaluation groups. Each fold gives equal mass to its 18 training participants and equal mass to each window within a participant. All transformations, means, standard deviations, code choices and regressions use those training weights. No participant appears on both sides of a fold. The locomotion analysis uses walking, upstairs and downstairs. The pooled all-six analysis refits on all training activities. The choices below specify implementation details left open by the experiment description.

### Observations and local sensors

* Standardize the nine supplied signals and take eight training principal components. For each, choose the highest training spectral power in each of four bands with edges 0.7, 1.5, 2.5, 4.5 and 8 Hz. The training spectrum uses Hann windows and a 256-point FFT. The deployed FIR uses only current and earlier samples, with 48 taps and exponential decay time 10 samples. The supplied signals define the causality boundary. No claim is made about preprocessing upstream of UCI HAR.
* The last real output in each of the 32 planes gives a standardized target coordinate. Remote history uses real outputs at lags 1 through 25. F uses lag 1 (20 ms). O chooses one lag out of 10–15 by maximizing the mean added univariate R² conditional on F. The lag is frozen per fold. In each plane residualize the imaginary component against the real one and standardize. AF and AO measure projections on the respective fitted two-component lag prediction directions. Angles need not be orthogonal. The local sensor measures current state and the encoder never observes that measurement. Six-bit quantization uses 64 saturating cells over ±4 training standard deviations.
* The raw control uses four disjoint 32-sample blocks, with eight physical axes per block rotated in index order across the nine available channels. The four endpoints form a 32-value packet target. Histories reference the respective endpoints at the same lags. The local sensor takes the four axes per block with largest squared training correlations to the designated lag, each at the endpoint and one sample earlier. This is an axis-selection control, with no synthetic phase rotation. It can include direct measurements of F. The same axes may be selected for AF and AO, as happens in raw all-six. That intervention is then uninformative.
* L₀ is squared error to the training mean, averaged out of fold. Gaussian conditional means use participant-weighted ridge regression on received features, separately with and without the local code. These are calibrated linear estimates and may differ from exact nonlinear conditional expectations. Every window contributes both losses. D(p) = (1 − p)D(missed) + pD(arrived). No state sample or target error is passed to the remote encoder.

### Rate ledger

| Link | Payload | Header | Charged per update |
| --- | --- | --- | --- |
| Remote | 32 | 16 | 48 |
| Local | 32 × 6 = 192 | 16 | 208 |
| Total | 224 | 32 | 256 |

The ledger charges attempted delivery even on a miss. Index costs are fixed length. A pre-shared training fit and historical p determine the codebook. No per-window flag is sent to the encoder. Privileged-Uncompressed-Fresh receives all 32 exact fresh coordinates outside this budget. No free bits are deducted from a competing code.

### Encoder search

The exclusive encoders send one sign per mode. Mixed codes replace fresh signs in decreasing order of training marginal old-minus-fresh predictive energy. All 33 prefix counts get their own joint decoder fit. Best-Fixed-Allocation minimizes equal-grid training risk and Adaptive-Lag-Coder minimizes training risk separately at each p. This exhausts the 33 counts in that ordering. It gives no global guarantee over all mode subsets or arbitrary codes.

Classical-CondGauss-RemoteRD sees the full 800-coordinate buffer H. Its vector AR regression uses the training joint covariance with Y and the quantized local features A. Write S and B for covariance of H and cross-covariance with Y. Sc and Bc remove the linear projection on A. At each p the transform solves the generalized eigenproblem with numerator (1 − p)BBᵀ + p Bc Bcᵀ and denominator (1 − p)S + p Sc + .015 I. The decoder and local covariance solves use .001 diagonal loading.

The resulting 64 predictive coordinates compete for 0–6 bits each. For each width, ordinary scalar quantization competes with modulo indices unwrapped around zero on misses and around a local linear prediction on arrivals. Dynamic programming exactly maximizes the sum of per-coordinate training gains at 32 bits. The final joint linear decoder is refitted on the chosen product code. The separable objective approximates joint risk when coordinates remain dependent. This is a finite baseline with an explicit search space, without a claim of global RD optimality.

For G6 each transmitted coordinate distributes its bits over lags in proportion to squared coefficients on standardized inputs. Older means lags 2–25. The metric depends on the transform basis. It is neither a count of dedicated old packets nor the Stage A conditional information. The table also gives the share on lags 10–25 and a second diagnostic, the bit-weighted fraction of projected variance left after regressing on lag 1. The latter barely changes for locomotion. A coefficient shift alone is weak evidence of a substantive age preference.

| Analysis | p | Lags 2–25 | Lags 10–25 | Unexplained by F | Mean modulo bits |
| --- | --- | --- | --- | --- | --- |
| Causal modes, locomotion | 0.01 | 0.270753 | 0.023599 | 0.039028 | 0.000000 |
| Causal modes, locomotion | 0.995 | 0.466190 | 0.081098 | 0.041711 | 9.285714 |
| Causal modes, all six | 0.01 | 0.261292 | 0.027168 | 0.038877 | 0.285714 |
| Causal modes, all six | 0.995 | 0.480291 | 0.083345 | 0.029781 | 4.571429 |
| Physical axes, locomotion | 0.01 | 0.347293 | 0.097829 | 0.089586 | 0.000000 |
| Physical axes, locomotion | 0.995 | 0.203019 | 0.058223 | 0.025766 | 4.285714 |
| Physical axes, all six | 0.01 | 0.318039 | 0.101452 | 0.090221 | 2.000000 |
| Physical axes, all six | 0.995 | 0.240263 | 0.073662 | 0.047274 | 0.000000 |

### Uncertainty

Compute participant mean losses first. Take ratios of weighted means. The primary weighting is 1/21 each. Window sensitivity weights each participant by their window count while retaining participant resampling. Savings are 1 minus the ratio of equal-grid mean losses. The bootstrap draws 21 people with replacement 10,000 times using seed 72026, paired across codes, p and sensors. Marginal intervals are percentile intervals. Simultaneous intervals use the 95th percentile of the maximum absolute centered deviation divided by its bootstrap standard deviation over nine components of seven gates. Each scope and weighting has its own family. The primary decision uses locomotion and equal participant weights only.

These intervals condition on fitted cross-validation models. G6 in particular repeats a training-derived allocation for three held-out people. There are seven distinct, overlapping training designs. Its nominal interval does not capture variation from refitting on new participants. No inference treats overlapping windows as independent observations.

## Causal modes, locomotion

| Fold | Evaluation IDs | Old lag | Fixed old bits | Adaptive old bits in p order |
| --- | --- | --- | --- | --- |
| 0 | 1, 14, 23 | 10 | 3 | 3, 3, 3, 3, 3, 3, 25 |
| 1 | 3, 15, 25 | 10 | 3 | 3, 3, 3, 3, 3, 3, 22 |
| 2 | 5, 16, 26 | 10 | 3 | 3, 3, 3, 3, 3, 3, 19 |
| 3 | 6, 17, 27 | 10 | 3 | 3, 3, 3, 3, 3, 3, 23 |
| 4 | 7, 19, 28 | 10 | 3 | 3, 3, 3, 3, 3, 3, 24 |
| 5 | 8, 21, 29 | 12 | 0 | 0, 0, 0, 0, 0, 0, 26 |
| 6 | 11, 22, 30 | 10 | 3 | 3, 3, 3, 3, 3, 5, 21 |

### Equal participants · L₀ = 33.857776

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.360504 | 0.329861 | 0.261765 | 0.193669 | 0.125573 | 0.057477 | 0.025132 | 0.193426 |
| AF | Remote-Old-Only | 0.686445 | 0.626013 | 0.491720 | 0.357427 | 0.223134 | 0.088842 | 0.025052 | 0.356948 |
| AF | Privileged-Uncompressed-Fresh | 0.058594 | 0.054353 | 0.044926 | 0.035500 | 0.026073 | 0.016647 | 0.012169 | 0.035466 |
| AF | Best-Fixed-Allocation | 0.360234 | 0.329622 | 0.261595 | 0.193568 | 0.125541 | 0.057514 | 0.025201 | 0.193325 |
| AF | Adaptive-Lag-Coder | 0.360234 | 0.329622 | 0.261595 | 0.193568 | 0.125541 | 0.057516 | 0.024459 | 0.193219 |
| AF | Classical-CondGauss-RemoteRD | 0.178745 | 0.164235 | 0.134121 | 0.103942 | 0.073632 | 0.039840 | 0.016186 | 0.101529 |
| AO | Remote-Fresh-Only | 0.360926 | 0.334076 | 0.274412 | 0.214747 | 0.155082 | 0.095417 | 0.067077 | 0.214534 |
| AO | Remote-Old-Only | 0.687077 | 0.632338 | 0.510694 | 0.389050 | 0.267406 | 0.145762 | 0.087982 | 0.388616 |
| AO | Privileged-Uncompressed-Fresh | 0.058505 | 0.053461 | 0.042252 | 0.031042 | 0.019833 | 0.008623 | 0.003299 | 0.031002 |

The primary confidence intervals appear at the top of this report.

### Window weighting · L₀ = 33.398922

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.360813 | 0.330133 | 0.261954 | 0.193775 | 0.125596 | 0.057417 | 0.025032 | 0.193531 |
| AF | Remote-Old-Only | 0.686410 | 0.625977 | 0.491683 | 0.357388 | 0.223094 | 0.088800 | 0.025010 | 0.356909 |
| AF | Privileged-Uncompressed-Fresh | 0.058266 | 0.054048 | 0.044672 | 0.035297 | 0.025922 | 0.016547 | 0.012094 | 0.035264 |
| AF | Best-Fixed-Allocation | 0.360499 | 0.329853 | 0.261752 | 0.193651 | 0.125549 | 0.057448 | 0.025100 | 0.193407 |
| AF | Adaptive-Lag-Coder | 0.360499 | 0.329853 | 0.261752 | 0.193651 | 0.125549 | 0.057453 | 0.024399 | 0.193308 |
| AF | Classical-CondGauss-RemoteRD | 0.178934 | 0.164434 | 0.134266 | 0.103992 | 0.073582 | 0.039799 | 0.016024 | 0.101576 |
| AO | Remote-Fresh-Only | 0.361236 | 0.334358 | 0.274630 | 0.214901 | 0.155173 | 0.095445 | 0.067074 | 0.214688 |
| AO | Remote-Old-Only | 0.687048 | 0.632363 | 0.510840 | 0.389317 | 0.267794 | 0.146272 | 0.088548 | 0.388883 |
| AO | Privileged-Uncompressed-Fresh | 0.058177 | 0.053159 | 0.042006 | 0.030854 | 0.019702 | 0.008549 | 0.003252 | 0.030814 |

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 2.071776 | [1.905054, 2.250997] | [1.839737, 2.303816] | LB ≥ 2 | FAIL |
| P2-G2 | C(.01) | -0.325596 | [-0.353611, -0.291549] | [-0.368207, -0.282986] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | 0.000022 | [-0.000448, 0.000523] | [-0.000634, 0.000678] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.012916 | [-0.014769, -0.010814] | [-0.015605, -0.010227] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | 0.021496 | [0.017071, 0.026478] | [0.015167, 0.027826] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.021474 | [-0.026699, -0.016865] | [-0.028101, -0.014847] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | 0.195370 | [0.177184, 0.212777] | [0.171280, 0.219459] | LB > 0 | PASS |
| P2-G7 | Savings vs fixed | 0.000514 | [0.000256, 0.000825] | [0.000130, 0.000898] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.903091 | [-1.092006, -0.784327] | [-1.122895, -0.683287] | LB ≥ −.02 | FAIL |

## Causal modes, all six

| Fold | Evaluation IDs | Old lag | Fixed old bits | Adaptive old bits in p order |
| --- | --- | --- | --- | --- |
| 0 | 1, 14, 23 | 10 | 3 | 3, 3, 3, 3, 3, 3, 19 |
| 1 | 3, 15, 25 | 10 | 1 | 1, 1, 1, 1, 1, 5, 21 |
| 2 | 5, 16, 26 | 10 | 3 | 3, 3, 3, 3, 3, 3, 23 |
| 3 | 6, 17, 27 | 10 | 1 | 1, 1, 1, 1, 1, 5, 23 |
| 4 | 7, 19, 28 | 10 | 1 | 1, 1, 1, 1, 1, 1, 21 |
| 5 | 8, 21, 29 | 10 | 3 | 3, 3, 3, 3, 3, 3, 20 |
| 6 | 11, 22, 30 | 10 | 3 | 3, 3, 3, 3, 3, 4, 17 |

### Equal participants · L₀ = 32.851791

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.509855 | 0.466434 | 0.369944 | 0.273454 | 0.176963 | 0.080473 | 0.034640 | 0.273109 |
| AF | Remote-Old-Only | 0.735150 | 0.671155 | 0.528945 | 0.386734 | 0.244524 | 0.102314 | 0.034764 | 0.386227 |
| AF | Privileged-Uncompressed-Fresh | 0.061831 | 0.057802 | 0.048847 | 0.039892 | 0.030937 | 0.021982 | 0.017728 | 0.039860 |
| AF | Best-Fixed-Allocation | 0.505628 | 0.462592 | 0.366956 | 0.271320 | 0.175684 | 0.080048 | 0.034621 | 0.270979 |
| AF | Adaptive-Lag-Coder | 0.505628 | 0.462592 | 0.366956 | 0.271320 | 0.175684 | 0.080102 | 0.034071 | 0.270908 |
| AF | Classical-CondGauss-RemoteRD | 0.243986 | 0.226269 | 0.183364 | 0.141563 | 0.098656 | 0.055438 | 0.025134 | 0.139202 |
| AO | Remote-Fresh-Only | 0.510568 | 0.473567 | 0.391342 | 0.309116 | 0.226891 | 0.144666 | 0.105609 | 0.308823 |
| AO | Remote-Old-Only | 0.736030 | 0.679959 | 0.555358 | 0.430757 | 0.306155 | 0.181554 | 0.122369 | 0.430312 |
| AO | Privileged-Uncompressed-Fresh | 0.061716 | 0.056645 | 0.045376 | 0.034108 | 0.022839 | 0.011570 | 0.006218 | 0.034067 |

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 1.882984 | [1.775360, 1.998244] | [1.730598, 2.035371] | LB ≥ 2 | FAIL |
| P2-G2 | C(.01) | -0.225294 | [-0.237785, -0.211520] | [-0.243021, -0.207568] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | -0.000124 | [-0.000431, 0.000223] | [-0.000568, 0.000319] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.017036 | [-0.019061, -0.015269] | [-0.019623, -0.014449] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | 0.016635 | [0.012746, 0.020926] | [0.011153, 0.022118] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.016760 | [-0.021136, -0.012845] | [-0.022306, -0.011214] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | 0.218999 | [0.196052, 0.243248] | [0.186873, 0.251124] | LB > 0 | PASS |
| P2-G7 | Savings vs fixed | 0.000262 | [0.000055, 0.000488] | [-0.000029, 0.000553] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.946153 | [-1.045746, -0.860282] | [-1.073606, -0.818701] | LB ≥ −.02 | FAIL |

### Window weighting · L₀ = 32.367661

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.511166 | 0.467606 | 0.370806 | 0.274006 | 0.177205 | 0.080405 | 0.034425 | 0.273660 |
| AF | Remote-Old-Only | 0.736213 | 0.672104 | 0.529640 | 0.387176 | 0.244712 | 0.102248 | 0.034578 | 0.386668 |
| AF | Privileged-Uncompressed-Fresh | 0.061663 | 0.057634 | 0.048681 | 0.039728 | 0.030776 | 0.021823 | 0.017570 | 0.039696 |
| AF | Best-Fixed-Allocation | 0.506892 | 0.463721 | 0.367785 | 0.271849 | 0.175913 | 0.079977 | 0.034407 | 0.271506 |
| AF | Adaptive-Lag-Coder | 0.506892 | 0.463721 | 0.367785 | 0.271849 | 0.175913 | 0.080048 | 0.033883 | 0.271441 |
| AF | Classical-CondGauss-RemoteRD | 0.244179 | 0.226425 | 0.183411 | 0.141542 | 0.098562 | 0.055341 | 0.024940 | 0.139200 |
| AO | Remote-Fresh-Only | 0.511882 | 0.474761 | 0.392270 | 0.309779 | 0.227289 | 0.144798 | 0.105615 | 0.309485 |
| AO | Remote-Old-Only | 0.737096 | 0.680932 | 0.556125 | 0.431317 | 0.306509 | 0.181701 | 0.122417 | 0.430871 |
| AO | Privileged-Uncompressed-Fresh | 0.061548 | 0.056491 | 0.045253 | 0.034014 | 0.022776 | 0.011538 | 0.006199 | 0.033974 |

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 1.885712 | [1.778124, 2.002186] | [1.732010, 2.039414] | LB ≥ 2 | FAIL |
| P2-G2 | C(.01) | -0.225047 | [-0.238087, -0.210776] | [-0.243422, -0.206672] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | -0.000153 | [-0.000454, 0.000195] | [-0.000593, 0.000288] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.017007 | [-0.019001, -0.015235] | [-0.019598, -0.014417] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | 0.016650 | [0.012727, 0.020950] | [0.011146, 0.022154] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.016803 | [-0.021137, -0.012853] | [-0.022369, -0.011237] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | 0.218244 | [0.195416, 0.242463] | [0.186184, 0.250305] | LB > 0 | PASS |
| P2-G7 | Savings vs fixed | 0.000238 | [0.000030, 0.000464] | [-0.000055, 0.000532] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.950011 | [-1.050193, -0.864159] | [-1.077769, -0.822254] | LB ≥ −.02 | FAIL |

## Physical axes, locomotion

| Fold | Evaluation IDs | Old lag | Fixed old bits | Adaptive old bits in p order |
| --- | --- | --- | --- | --- |
| 0 | 1, 14, 23 | 10 | 0 | 0, 0, 0, 0, 0, 0, 3 |
| 1 | 3, 15, 25 | 10 | 0 | 0, 0, 0, 0, 0, 0, 3 |
| 2 | 5, 16, 26 | 10 | 0 | 0, 0, 0, 0, 0, 0, 3 |
| 3 | 6, 17, 27 | 10 | 0 | 0, 0, 0, 0, 0, 0, 3 |
| 4 | 7, 19, 28 | 10 | 0 | 0, 0, 0, 0, 0, 0, 3 |
| 5 | 8, 21, 29 | 10 | 0 | 0, 0, 0, 0, 0, 1, 3 |
| 6 | 11, 22, 30 | 10 | 0 | 0, 0, 0, 0, 0, 0, 3 |

### Equal participants · L₀ = 33.000111

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.448162 | 0.424299 | 0.371269 | 0.318240 | 0.265210 | 0.212180 | 0.186991 | 0.318050 |
| AF | Remote-Old-Only | 0.779122 | 0.733730 | 0.632858 | 0.531987 | 0.431115 | 0.330243 | 0.282329 | 0.531626 |
| AF | Privileged-Uncompressed-Fresh | 0.158697 | 0.151284 | 0.134810 | 0.118336 | 0.101863 | 0.085389 | 0.077564 | 0.118277 |
| AF | Best-Fixed-Allocation | 0.448162 | 0.424299 | 0.371269 | 0.318240 | 0.265210 | 0.212180 | 0.186991 | 0.318050 |
| AF | Adaptive-Lag-Coder | 0.448162 | 0.424299 | 0.371269 | 0.318240 | 0.265210 | 0.212223 | 0.185856 | 0.317894 |
| AF | Classical-CondGauss-RemoteRD | 0.311981 | 0.296201 | 0.264422 | 0.241163 | 0.226874 | 0.195580 | 0.121979 | 0.236886 |
| AO | Remote-Fresh-Only | 0.448165 | 0.424322 | 0.371339 | 0.318356 | 0.265373 | 0.212390 | 0.187223 | 0.318167 |
| AO | Remote-Old-Only | 0.779208 | 0.734584 | 0.635419 | 0.536255 | 0.437090 | 0.337926 | 0.290823 | 0.535900 |
| AO | Privileged-Uncompressed-Fresh | 0.158662 | 0.150936 | 0.133766 | 0.116596 | 0.099427 | 0.082257 | 0.074101 | 0.116535 |

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 2.544481 | [2.303732, 2.882367] | [2.144771, 2.944191] | LB ≥ 2 | PASS |
| P2-G2 | C(.01) | -0.330960 | [-0.349857, -0.314246] | [-0.355520, -0.306399] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | -0.095338 | [-0.105351, -0.084544] | [-0.109495, -0.081181] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.204765 | [-0.227964, -0.182519] | [-0.235956, -0.173575] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | 0.008262 | [0.003412, 0.013281] | [0.001456, 0.015067] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.103600 | [-0.115106, -0.092226] | [-0.119293, -0.087907] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | -0.144274 | [-0.150297, -0.138231] | [-0.152629, -0.135919] | LB > 0 | FAIL |
| P2-G7 | Savings vs fixed | 0.000490 | [0.000306, 0.000676] | [0.000234, 0.000747] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.341974 | [-0.385137, -0.302432] | [-0.399344, -0.284604] | LB ≥ −.02 | FAIL |

### Window weighting · L₀ = 32.543854

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.448005 | 0.424250 | 0.371461 | 0.318671 | 0.265882 | 0.213093 | 0.188018 | 0.318483 |
| AF | Remote-Old-Only | 0.781301 | 0.735892 | 0.634985 | 0.534077 | 0.433169 | 0.332262 | 0.284331 | 0.533717 |
| AF | Privileged-Uncompressed-Fresh | 0.157502 | 0.150171 | 0.133878 | 0.117586 | 0.101293 | 0.085001 | 0.077262 | 0.117528 |
| AF | Best-Fixed-Allocation | 0.448005 | 0.424250 | 0.371461 | 0.318671 | 0.265882 | 0.213093 | 0.188018 | 0.318483 |
| AF | Adaptive-Lag-Coder | 0.448005 | 0.424250 | 0.371461 | 0.318671 | 0.265882 | 0.213132 | 0.186855 | 0.318322 |
| AF | Classical-CondGauss-RemoteRD | 0.311158 | 0.295407 | 0.263877 | 0.241213 | 0.227103 | 0.195670 | 0.122321 | 0.236678 |
| AO | Remote-Fresh-Only | 0.448008 | 0.424280 | 0.371552 | 0.318823 | 0.266095 | 0.213366 | 0.188320 | 0.318635 |
| AO | Remote-Old-Only | 0.781388 | 0.736760 | 0.637588 | 0.538416 | 0.439244 | 0.340072 | 0.292965 | 0.538062 |
| AO | Privileged-Uncompressed-Fresh | 0.157468 | 0.149831 | 0.132860 | 0.115889 | 0.098918 | 0.081947 | 0.073885 | 0.115828 |

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 2.571240 | [2.314759, 2.930205] | [2.147002, 2.995477] | LB ≥ 2 | PASS |
| P2-G2 | C(.01) | -0.333296 | [-0.353566, -0.315212] | [-0.359751, -0.306840] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | -0.096313 | [-0.106758, -0.084948] | [-0.111135, -0.081491] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.207069 | [-0.230191, -0.183854] | [-0.238870, -0.175267] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | 0.008332 | [0.003298, 0.013426] | [0.001370, 0.015294] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.104645 | [-0.116698, -0.092621] | [-0.121077, -0.088212] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | -0.144119 | [-0.150565, -0.137623] | [-0.153119, -0.135119] | LB > 0 | FAIL |
| P2-G7 | Savings vs fixed | 0.000504 | [0.000313, 0.000697] | [0.000240, 0.000767] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.344957 | [-0.386873, -0.305990] | [-0.400787, -0.289127] | LB ≥ −.02 | FAIL |

## Physical axes, all six

| Fold | Evaluation IDs | Old lag | Fixed old bits | Adaptive old bits in p order |
| --- | --- | --- | --- | --- |
| 0 | 1, 14, 23 | 10 | 0 | 0, 0, 0, 0, 0, 0, 0 |
| 1 | 3, 15, 25 | 10 | 0 | 0, 0, 0, 0, 0, 0, 0 |
| 2 | 5, 16, 26 | 10 | 0 | 0, 0, 0, 0, 0, 0, 0 |
| 3 | 6, 17, 27 | 10 | 0 | 0, 0, 0, 0, 0, 0, 0 |
| 4 | 7, 19, 28 | 10 | 0 | 0, 0, 0, 0, 0, 0, 0 |
| 5 | 8, 21, 29 | 10 | 0 | 0, 0, 0, 0, 0, 0, 0 |
| 6 | 11, 22, 30 | 10 | 0 | 0, 0, 0, 0, 0, 0, 0 |

### Equal participants · L₀ = 32.800501

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.522721 | 0.493737 | 0.429326 | 0.364916 | 0.300506 | 0.236096 | 0.205502 | 0.364686 |
| AF | Remote-Old-Only | 0.689630 | 0.649922 | 0.561683 | 0.473444 | 0.385204 | 0.296965 | 0.255051 | 0.473128 |
| AF | Privileged-Uncompressed-Fresh | 0.118530 | 0.112365 | 0.098666 | 0.084967 | 0.071268 | 0.057569 | 0.051062 | 0.084918 |
| AF | Best-Fixed-Allocation | 0.522721 | 0.493737 | 0.429326 | 0.364916 | 0.300506 | 0.236096 | 0.205502 | 0.364686 |
| AF | Adaptive-Lag-Coder | 0.522721 | 0.493737 | 0.429326 | 0.364916 | 0.300506 | 0.236096 | 0.205502 | 0.364686 |
| AF | Classical-CondGauss-RemoteRD | 0.354214 | 0.330848 | 0.292113 | 0.253972 | 0.216077 | 0.164251 | 0.083096 | 0.242082 |
| AO | Remote-Fresh-Only | 0.522721 | 0.493737 | 0.429326 | 0.364916 | 0.300506 | 0.236096 | 0.205502 | 0.364686 |
| AO | Remote-Old-Only | 0.689630 | 0.649922 | 0.561683 | 0.473444 | 0.385204 | 0.296965 | 0.255051 | 0.473128 |
| AO | Privileged-Uncompressed-Fresh | 0.118530 | 0.112365 | 0.098666 | 0.084967 | 0.071268 | 0.057569 | 0.051062 | 0.084918 |

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 1.549424 | [1.466427, 1.639174] | [1.439936, 1.658913] | LB ≥ 2 | FAIL |
| P2-G2 | C(.01) | -0.166909 | [-0.178993, -0.154180] | [-0.182608, -0.151210] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | -0.049549 | [-0.060574, -0.039549] | [-0.063242, -0.035856] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.203989 | [-0.240108, -0.174315] | [-0.247468, -0.160510] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | -0.000000 | [-0.000000, 0.000000] | [-0.000000, 0.000000] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.049549 | [-0.060574, -0.039549] | [-0.063242, -0.035856] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | -0.077776 | [-0.086047, -0.070164] | [-0.087932, -0.067619] | LB > 0 | FAIL |
| P2-G7 | Savings vs fixed | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.506460 | [-0.561162, -0.453521] | [-0.575557, -0.437362] | LB ≥ −.02 | FAIL |

### Window weighting · L₀ = 32.513960

Entries are D / L₀. Lower is better. The last column averages the seven probabilities.

| Sensor | Code | 0.01 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.995 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AF | Remote-Fresh-Only | 0.520920 | 0.492060 | 0.427926 | 0.363792 | 0.299658 | 0.235525 | 0.205061 | 0.363563 |
| AF | Remote-Old-Only | 0.687396 | 0.647864 | 0.560015 | 0.472167 | 0.384318 | 0.296469 | 0.254741 | 0.471853 |
| AF | Privileged-Uncompressed-Fresh | 0.117850 | 0.111732 | 0.098136 | 0.084539 | 0.070943 | 0.057346 | 0.050888 | 0.084491 |
| AF | Best-Fixed-Allocation | 0.520920 | 0.492060 | 0.427926 | 0.363792 | 0.299658 | 0.235525 | 0.205061 | 0.363563 |
| AF | Adaptive-Lag-Coder | 0.520920 | 0.492060 | 0.427926 | 0.363792 | 0.299658 | 0.235525 | 0.205061 | 0.363563 |
| AF | Classical-CondGauss-RemoteRD | 0.353423 | 0.330140 | 0.291534 | 0.253672 | 0.216107 | 0.164431 | 0.083291 | 0.241800 |
| AO | Remote-Fresh-Only | 0.520920 | 0.492060 | 0.427926 | 0.363792 | 0.299658 | 0.235525 | 0.205061 | 0.363563 |
| AO | Remote-Old-Only | 0.687396 | 0.647864 | 0.560015 | 0.472167 | 0.384318 | 0.296469 | 0.254741 | 0.471853 |
| AO | Privileged-Uncompressed-Fresh | 0.117850 | 0.111732 | 0.098136 | 0.084539 | 0.070943 | 0.057346 | 0.050888 | 0.084491 |

| Gate | Measure | Point | Marginal 95% | Simultaneous 95% | Rule | Gate result |
| --- | --- | --- | --- | --- | --- | --- |
| P2-G1 | Fresh / old gain | 1.543982 | [1.459183, 1.637402] | [1.429951, 1.658014] | LB ≥ 2 | FAIL |
| P2-G2 | C(.01) | -0.166476 | [-0.179527, -0.153047] | [-0.183358, -0.149594] | UB ≤ −.05 | PASS |
| P2-G3 | C(.995) | -0.049680 | [-0.060517, -0.039684] | [-0.063229, -0.036131] | LB ≥ .015 | FAIL |
| P2-G4 | (D∞ − Dₒ) / L₀ | -0.203853 | [-0.238554, -0.174991] | [-0.245742, -0.161964] | LB ≥ .01 | FAIL |
| P2-G5 | C(AF) − C(AO) | -0.000000 | [-0.000000, 0.000000] | [-0.000000, 0.000000] | LB ≥ .03 | FAIL |
| P2-G5 | C(AO) at .995 | -0.049680 | [-0.060517, -0.039684] | [-0.063229, -0.036131] | UB < 0 and AF LB > 0 | FAIL |
| P2-G6 | Classical share change | -0.077619 | [-0.085865, -0.070142] | [-0.087683, -0.067554] | LB > 0 | FAIL |
| P2-G7 | Savings vs fixed | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | LB ≥ .05 | FAIL |
| P2-G7 | Savings vs classical | -0.503572 | [-0.558891, -0.451483] | [-0.572607, -0.434537] | LB ≥ −.02 | FAIL |

## Reproduction and audit

Run `bash run_all.sh` here. It selects the frozen interpreter, hides CUDA devices, sets OMP_NUM_THREADS to 8 and keeps caches local. All Python entry points first import the shared audit hook. The [guard log](results/holdout_guard_log.json) records zero blocked accesses. The log covers Python audit events. The earlier incomplete verification entry records a checker error in normalizing share weights. Correcting that denominator left the experimental data unchanged. A second CPU run reproduced all eight [scientific output hashes](results/replay.sha256) byte for byte.

The [fold records](results/stage_c_fits.json) include chosen frequencies, orientations, assignments, bit maps and all lag shares. [Participant rows](results/stage_c_per_participant.csv) retain both delivery losses. The [sweep](results/stage_c_p_sweep.csv) gives unrounded averages. The [summary](results/stage_c_summary.json) contains all intervals. The independent checker reconstructs the rate ledger, p mixtures, weighted summaries, bootstraps and decisions. A [fold-zero perturbation check](results/freeze_check.json) replaces held-out signals with noise for both locomotion representations and verifies unchanged training choices. Changing the last sample alone leaves the remote buffer identical.

**Decision remains KILL.** No evaluation participant was used to tune a replacement representation. The Gaussian proof and speech smoke test do not override a failed development gate.
