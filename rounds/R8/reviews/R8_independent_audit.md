# R8-AUDIT — Independent numerical, code and holdout audit

**Round 8 · 2026-12-28 · Independent read-only review**

| Experiment | Numerical reproduction | Code and accounting | Scientific verdict |
|---|---|---|---|
| R8-C1 | **PASS** | PASS, with methodological limitations | **KILL UPHELD** |
| R8-C3 | **PASS** | PASS, with methodological limitations | **KILL UPHELD** |
| Locked confirmation holdouts | **0/15 observed accesses** | No evidence of contamination | **BLOCKED** |

**Executive finding.** Both experiments reproduce independently. Neither meets its preregistered scientific gates. The C1 results establish a strong negative result for the tested architectures and allocation family, while leaving general continuous-source refinability open. C3 provides particularly convincing evidence against the proposed ordinary-codec reversal on the evaluated populations.

No repository files were modified. This report is returned through stdout as requested.

---

## 1. Audit methodology

I used the specified `frozen_visual_py310` interpreter and independently implemented the numerical reconstruction, including bootstrap resampling directly by cluster indices.

The audit covered the following evidence.

| Evidence | Independently checked |
|---|---:|
| C1 endpoint CSV rows | 3,402 |
| C1 participant CSV rows | 1,134 |
| C1 seed CSV rows | 162 |
| C1 cached fold output files | 252 |
| C1 classical allocation problems | 504 |
| C1 recorded packet decodes | 2,646,720 |
| C1 simultaneous intervals | 32 |
| C3 original image files | 288 |
| C3 per-image CSV rows | 7,040 |
| C3 rate-curve rows | 88 |
| C3 simultaneous intervals | 464 |
| C3 bit-ledger rows | 1,440 |

Both experiments' saved result checksum lists matched their current files. The numerical tables in both Markdown reports also matched their underlying result files at displayed precision.

The worktree HEAD was `99ff6c232017b989fa68b85fd4767dafffdd343e`. The R8 experiment directories were untracked at inspection time. The audit therefore applies to the inspected working files and result digests.

---

## 2. R8-C1 — Free-ACK continuous non-refinability

### 2.1 Stage A — PASS

I independently minimized the two-endpoint Gaussian distortion using derivative-root searches, enforcing both nesting inequalities.

| Endpoint priorities | History probabilities | 128/256 gain | 256/512 gain |
|---|---|---:|---:|
| 1:1 → 1:1 | 0.70 / 0.20 | 0.0000% | 0.0000% |
| 4:1 → 4:1 | 0.70 / 0.20 | 0.0000% | 0.0000% |
| 16:1 → 1:16 | 0.94 / 0.02 | 25.271213% | 16.189866% |

Maximum absolute difference in Gaussian allocations and losses was `5.684341886080802e-14`. All reported gains agreed at their stored precision.

With identical weights, both independently optimal Gaussian endpoint allocations nest. Consequently, the same progressive allocation attains both endpoint minima for every history probability. The zero switching gain follows exactly.

#### Exhaustive six-point witness

I enumerated all \(4^6=4,096\) assignments using exact rational centroid distortions.

| Forecast | Optimal leaves | Short distortion | Long distortion | Expected loss |
|---|---|---:|---:|---:|
| S | 002101 | 1.800000 | 0.861111 | 1.518333 |
| L | 023120 | 2.666667 | 0.166667 | 0.666667 |
| Fixed | 023120 | 2.666667 | 0.166667 | 1.166667 |

\[
L_{\mathrm{switched}}=\frac{1511}{1500}=1.0073333333,
\qquad L_{\mathrm{fixed}}=\frac76.
\]

\[
G=100\left(1-\frac{1511/1500}{7/6}\right)
=\boxed{13.6571428571\%}.
\]

**Finding.** The finite-source counterexample is valid. Identical endpoint utility weights alone do not guarantee zero switching value.

### 2.2 Stage B — Independent loss reconstruction

I reconstructed each participant, seed, codec and setting directly from the eight recorded history/endpoint/task cells.

For task weight \(w\), I used

\[
D_{he}=\frac{wD_{he,A}+D_{he,B}}{w+1},
\]

\[
L=0.28D_{Ss}+0.12D_{Sl}+0.12D_{Ls}+0.48D_{Ll}.
\]

The independently retrained placebo correctly requires probabilities \((0.16,0.24,0.24,0.36)\). Applying the predictive-history distribution to that control would introduce an estimand error.

#### Recomputed expected losses

| Codec | 1:1 low | 1:1 high | 4:1 low | 4:1 high | Residual low | Residual high |
|---|---:|---:|---:|---:|---:|---:|
| Classical fixed | .1515072 | .0857429 | .2303347 | .1320232 | .1935720 | .1173688 |
| Classical ACK | .1515072 | .0857429 | .2303347 | .1320232 | .1935720 | .1173688 |
| Classical endpoint pair | .1515072 | .0857429 | .2303347 | .1320232 | .1935720 | .1173688 |
| Neural fixed | .2237602 | .1790563 | .3266945 | .2613101 | .2639414 | .2150478 |
| Neural ACK | .2238474 | .1789571 | .3267434 | .2615178 | .2642386 | .2158462 |
| Neural endpoint pair | .2169285 | .1726131 | .3175851 | .2524983 | .2565737 | .2071717 |
| Neural placebo | .2238048 | .1791878 | .3265018 | .2612813 | .2634430 | .2156688 |
| Neural shuffled | .2239227 | .1790341 | .3268462 | .2616366 | .2644120 | .2159557 |
| Neural swapped | .2240236 | .1790643 | .3271287 | .2617808 | .2645916 | .2160637 |

Low denotes 128/256 forward bits. High denotes 256/512.

#### Recomputed contrasts and win counts

Wins use strict loss improvement, with equal participant weighting and seed averaging before participant comparisons.

| Setting | Neural history gain | Classical history gain | Neural ACK vs classical ACK | Seed wins vs classical | Participant wins vs classical | Participant wins vs neural fixed |
|---|---:|---:|---:|---:|---:|---:|
| 1:1 low | −0.0390% | 0% | −47.7470% | 0/3 | 0/21 | 9/21 |
| 1:1 high | +0.0554% | 0% | −108.7136% | 0/3 | 0/21 | 12/21 |
| 4:1 low | −0.0150% | 0% | −41.8559% | 0/3 | 0/21 | 10/21 |
| 4:1 high | −0.0795% | 0% | −98.0847% | 0/3 | 0/21 | 8/21 |
| Residual low | −0.1126% | 0% | −36.5066% | 0/3 | 0/21 | 9/21 |
| Residual high | −0.3713% | 0% | −83.9042% | 0/3 | 0/21 | 6/21 |

Across all six settings, the switched neural model beats its fixed counterpart on exactly one of three aggregate seeds. It loses to classical ACK on every individual participant-by-seed comparison.

#### Primary seed results

| Rate | Seed | Neural history gain | ACK advantage over classical | History wins | Classical wins by challenger |
|---|---:|---:|---:|---:|---:|
| Low | 11 | −0.1963% | −47.1134% | 10/21 | 0/21 |
| Low | 29 | +0.2486% | −47.7235% | 12/21 | 0/21 |
| Low | 47 | −0.1707% | −48.4090% | 10/21 | 0/21 |
| High | 11 | −0.1178% | −107.5520% | 8/21 | 0/21 |
| High | 29 | +0.5031% | −109.0039% | 15/21 | 0/21 |
| High | 47 | −0.2249% | −109.5943% | 8/21 | 0/21 |

### 2.3 Simultaneous bootstrap — PASS

I independently generated 10,000 paired 21-participant resamples with NumPy seed `80147`, recalculated ratios of means, and applied the maximum absolute standardized deviation across the 32 registered contrasts.

- Varying contrasts — 30/32.
- Recomputed CSV critical multiplier — `2.7655903166195768`.
- Recomputed full-precision cache multiplier — `2.765590316808295`.
- Reported multiplier — `2.7655903168081712`.

| Contrast | Low estimate [simultaneous 95% CI] | High estimate [simultaneous 95% CI] |
|---|---:|---:|
| Neural history | −0.0390 [−0.3191, +0.2411] | +0.0554 [−0.3904, +0.5013] |
| Classical history | 0 [0, 0] | 0 [0, 0] |
| Increment | −0.0390 [−0.3191, +0.2411] | +0.0554 [−0.3904, +0.5013] |
| Neural vs classical ACK | −47.7470 [−54.7096, −40.7845] | −108.7136 [−123.2249, −94.2022] |
| Placebo | −0.0199 [−0.3488, +0.3090] | −0.0734 [−0.6774, +0.5305] |
| Shuffled | −0.0726 [−0.3529, +0.2077] | +0.0124 [−0.4303, +0.4552] |
| Swapped | −0.1177 [−0.3988, +0.1634] | −0.0045 [−0.4552, +0.4463] |
| Removal margin | +0.0648 [−0.1597, +0.2893] | −0.0013 [−0.3551, +0.3524] |
| Short A degradation | +23.7413 [20.1605, 27.3220] | +57.2056 [50.5382, 63.8730] |
| Short B degradation | +115.5893 [98.6026, 132.5761] | +183.1549 [159.0480, 207.2618] |
| Long A degradation | +56.7854 [46.3707, 67.2002] | +150.4323 [123.4677, 177.3970] |
| Long B degradation | +196.9585 [171.7260, 222.1910] | +315.9138 [285.1719, 346.6558] |
| 4:1 ACK advantage | −41.8559 [−47.8948, −35.8170] | −98.0847 [−111.9740, −84.1954] |

Gains and degradations are percentages. Increment and removal margin are percentage points. The six additional seed-specific intervals were also independently verified.

#### Exact numerical discrepancies

| Comparison | `max_abs_diff` |
|---|---:|
| Endpoint CSV vs full-precision caches | `4.5929926528742726e-11` |
| Reconstructed participant CSV | `9.000133971426294e-12` |
| Reconstructed seed CSV | `5.619060772232842e-12` |
| Summary expected losses | `4.0362158060247566e-13` |
| Summary endpoint means | `8.1556983388964e-13` |
| Summary contrasts, percentage points | `1.5076011550263502e-09` |
| Simultaneous CI endpoints, percentage points | `3.237346390960738e-09` |
| Shuffle removal percentage | `5.91560080920317e-08` |
| Full-precision cache contrasts | `1.4210854715202004e-13` |
| Full-precision cache CI endpoints | `1.3642420526593924e-12` |
| Gate decision mismatches | **0** |

The discrepancies are consistent with CSV serialization to eleven significant digits and floating-point summation. The removal ratio amplifies rounding because its denominator is extremely small.

### 2.4 Packet accounting and causal information — PASS

I inspected `classical.py`, `progressive.py`, `neural.py`, `data.py`, `worker.py`, `guard.py` and the stage collection and analysis logic.

| Accounting item | 128/256 | 256/512 |
|---|---:|---:|
| Classical short header | 2 bits | 2 bits |
| Classical short payload | 126 bits | 254 bits |
| Classical refinement | 128 bits | 256 bits |
| Neural short payload | 128 bits | 256 bits |
| Neural refinement | 128 bits | 256 bits |
| Expected received bits | 204.8 | 409.6 |
| Incremental history feedback | 0 | 0 |
| Hidden sample-dependent mode bits | 0 | 0 |

The classical receiver obtains the cluster identity from the packet's first two bits. Its remaining allocation follows from that ID, the agreed operating point and the shared history. The neural receiver consumes unpacked sign bits, shared history and the observed packet length.

I additionally exercised the actual classical packing and parsing functions using all stored allocation vectors and deterministic test paths. All **4,032** test packet instances passed, including header recovery and progressive prefix equality. Independent neural serialization tests also passed at both rates and all three history inputs.

The historical ledger reconciles to **2,646,720** decoded instances. Original individual packet bytes and trained neural models were not archived, limiting retrospective byte-for-byte verification of the historical transmission.

The zero-feedback claim is valid under the stipulated transport model where both parties already possess \(H\) before transmission. The benchmark does not independently establish that a particular physical transport supplies such history.

### 2.5 Why all 504 classical allocation problems nested

**This finding is genuine within the implemented allocation family.**

The critical distinction is between independent endpoint optimization and progressive feasibility.

`progressive.py` first solves two independent integer allocation problems. Those optimizations impose no cross-endpoint inequality. Only after obtaining both solutions does it test

\[
b_i^{(s)}\le b_i^{(l)}\quad \forall i.
\]

When satisfied, the separate optima attain the joint progressive lower bound at every positive mixture probability. Otherwise, the coupled DP enforces progressive feasibility.

I independently reconstructed the training-fold signals, spectral targets, standardization, residualization, local clusters, PCA bases, scalar-tree costs and unconstrained capacity optimizations.

| Independent check | Result |
|---|---:|
| Local allocation problems reconstructed | 504 |
| Non-nested independent endpoint optima | **0** |
| Stored allocation pairs violating nesting | **0** |
| Different fixed/S/L/unconstrained final allocations | **0** |
| Problems with allocations changed by local refinement | 46 |
| Maximum endpoint allocation L1 change after refinement | 8 bits |

I also constructed an explicit monotone cost matrix

\[
C=\begin{pmatrix}4&1&1\\6&4&0\end{pmatrix}
\]

with capacities 1 and 2. The actual implementation returned independent allocations \((1,0)\) and \((0,2)\), correctly detected non-nesting, and produced different coupled solutions for probabilities 0.70 and 0.20.

This rules out the explanation that `single()` or the nesting test mechanically forces every independent optimum to nest.

The result is consistent with predominantly diminishing marginal scalar quantization benefits and the substantial spacing between endpoint budgets. I nevertheless observed scalar cost sequences violating discrete convexity, so universal diminishing returns cannot explain the result as a theorem.

**Important limitation.** Exact optimization applies to the fixed additive scalar-tree cost before ridge reconstruction. The subsequent exchange search is heuristic, restricts candidate donors and recipients, and explicitly enforces nesting for progressive designs. The unconstrained endpoint reference independently reaching the same final allocations strengthens the empirical result.

The experiment establishes nesting for these 504 fitted problems. It does not establish that the unrestricted empirical multi-task rate-distortion function of UCIHAR-DEV21 is successively refinable.

### 2.6 Neural architecture confounder — material scientific limitation

The switched model has several significant restrictions.

- A fixed 144-dimensional waveform PCA projection from 768 coordinates.
- A shared 192-dimensional representation including 48 spectral coordinates.
- One-bit hard signs trained through a tanh straight-through estimator.
- A width-96 nonlinear branch and restricted history-dependent gating, thresholds and decoder bias.
- Twelve training epochs with no demonstrated convergence study.
- A single global neural representation competing against four locally specialized classical transform banks with multilevel scalar quantization and ridge-refitted synthesis.

The fixed, switched and placebo neural variants have matching nominal parameter counts of 185,696 and 333,664. History-dependent parameters are inactive in the fixed model.

I independently measured the waveform distortion floor induced by the rank-144 projection across the 21 held-out participants. It is approximately **0.0791123 waveform MSE**, contributing **0.0395561** to equal-weight loss before any binary coding error.

The following comparison is more informative than the raw neural-versus-classical deficit.

| Diagnostic | Low | High |
|---|---:|---:|
| Neural fixed vs classical ACK | −47.6895% | −108.8293% |
| Neural switched vs classical ACK | −47.7470% | −108.7136% |
| Neural endpoint pair vs neural fixed | +3.0532% | +3.5984% |
| Neural endpoint pair vs classical ACK | −43.1803% | −101.3148% |
| Switched-model excess loss remaining with endpoint pair | **90.44%** | **93.19%** |

Even granting independently trained, endpoint-specific neural models advance knowledge of the realized rate leaves over 90% of the switched model's absolute excess loss relative to classical ACK.

This strongly implicates the underlying neural representation, quantization and optimization regime. The experiment cannot identify how much each individual architectural restriction contributes because those factors were not separately ablated.

The endpoint-pair improvements are empirical diagnostics. They are not mathematical upper bounds on achievable switching gain.

**Additional independent diagnostic.** Holding the trained switched codec fixed, I compared its correct predictive joint distribution against an exactly independent history assignment using the same recorded endpoint cells. Correct alignment improves expected loss by only approximately **0.0350% low** and **0.0341% high**.

This directly supports the conclusion that the learned codec extracts very little value from the available history.

### 2.7 Participant anomalies

| Participant | Seed 11 | Seed 29 | Seed 47 | Aggregate low gain | Shuffled gain | Swapped gain |
|---|---:|---:|---:|---:|---:|---:|
| 25 | −0.5392% | +2.6748% | +1.3370% | +1.1760% | +1.1646% | +1.0783% |
| 27 | −1.1302% | −1.2368% | −1.3560% | −1.2409% | −1.2564% | −1.4421% |

Participant 25 exhibits substantial optimization sensitivity. The positive effect persists after removing almost all predictive alignment.

Participant 27 exhibits a consistent low-rate disadvantage across seeds. Its persistence under shuffling suggests participant-specific model mismatch or systematic optimization differences. At the high rate, its aggregate history gain changes sign to +0.3757%.

Neither observation establishes a participant-specific causal ACK benefit. Three seeds provide insufficient evidence to distinguish all sources of heterogeneity.

### 2.8 C1 final gate verdict

| Gate | Audit | Reason |
|---|---|---|
| G1 | FAIL | History gains far below 5% |
| G2 | FAIL | Large losses against classical ACK |
| G3 | FAIL | Neither rate achieves the required incremental gain |
| G4 | FAIL | All eight endpoint degradations exceed 3% |
| G5 | FAIL | Placebo equivalence passes, shuffle removal fails |
| G6 | FAIL | Zero classical wins across seeds and participants |
| G7 | PASS | Packet accounting and recorded holdout integrity reconcile |

The high-rate shuffle removal is **77.5818%**, below 80%. Low-rate removal is undefined because the primary history gain is negative.

**R8-C1 verdict — KILL UPHELD.**

The tested neural challenger fails decisively. The classical scalar-tree family admits nested independent endpoint solutions throughout this development benchmark. The broader question of whether stronger continuous-source codecs can exploit free causal ACK history remains open.

---

## 3. R8-C3 — Ordinary non-CND refinement

### 3.1 Stage A — PASS

I independently evaluated the folded-angle closed forms and used 80-point Gauss–Legendre quadrature over the angular-difference distribution.

| Bins | Bits | MSE | Axis risk | CND |
|---:|---:|---:|---:|---:|
| 1 | 0 | 6.000000000 | 0.726760455 | 1.000000 |
| 2 | 1 | 4.378861062 | 0.796516380 | 1.000000 |
| 4 | 2 | 2.757722123 | 0.882891096 | 1.000000 |
| 8 | 3 | 2.201435186 | 0.937884838 | 1.000000 |
| 16 | 4 | 2.051140677 | 0.968093776 | 1.000000 |
| 32 | 5 | 2.012834544 | 0.983840291 | 1.000000 |
| 64 | 6 | 2.003211730 | 0.991869214 | 1.000000 |

Recomputed changes from 1 to 64 bins:

- MSE **−66.61313784%**.
- Axis distortion **+36.47814858%**.
- CND change **0%**.
- Four-bin folded/direct axis ratio **8.7660067207×**, at equal MSE.

| Numerical check | `max_abs_diff` |
|---|---:|
| Independent closed forms vs stored | `9.914291609902648e-14` |
| Independent quadrature vs stored | `7.993605777301127e-15` |
| Independent closed forms vs independent quadrature | `7.993605777301127e-15` |

#### Four-angle witness

For \(z=(1,-1,1,-1)\), the independently reconstructed quadratic forms are:

| Distance | \(z^\top Dz\) |
|---|---:|
| Axis | +3.313708499 |
| Matched CND | 0 within `8.89e-16` |
| Square root of axis | −0.466080668 |

The positive axis quadratic form establishes failure of conditional negative definiteness. The single negative square-root witness does not establish global CND.

### 3.2 Independent image-level reconstruction

I reopened only the three permitted image populations, verified all 288 byte hashes, independently reconstructed the patches and gradient statistics, and evaluated the posterior losses using separate numerical implementations.

| Population | Original clusters | Candidate patches | Retained patches |
|---|---:|---:|---:|
| OI-R6-FIT128 | 128 | 366,400 | 225,154 |
| OI-R6-DEV128 | 128 | 368,960 | 221,670 |
| USC-SIPI-TEX32-CLEAN | 32 | 109,568 | 55,221 |

All 288 image hashes were mutually distinct. USC-SIPI contained 32 distinct canonical physical-texture group identifiers.

#### Recomputed primary empirical PCA curves

| Population | Bits | MSE | Axis | CND |
|---|---:|---:|---:|---:|
| DEV | 2 | .02261601 | .67852772 | .93624057 |
| DEV | 4 | .02087994 | .55713191 | .78988137 |
| DEV | 6 | .01995929 | .51713161 | .73683588 |
| DEV | 8 | .01914157 | .46441265 | .66636553 |
| USC | 2 | .03058333 | .73264902 | .96363938 |
| USC | 4 | .02686593 | .55576349 | .76112619 |
| USC | 6 | .02419480 | .52496247 | .72096860 |
| USC | 8 | .02141576 | .45561073 | .63349403 |

All other codec, decoder and rate combinations were likewise reconstructed.

### 3.3 Primary 2→6-bit effects

I calculated

\[
G_M=100(1-M_6/M_2),\quad
G_A=100(A_6/A_2-1),\quad
G_C=100(C_6/C_2-1).
\]

Positive \(G_A\) indicates the hypothesized reversal.

| Population | Codec | Decoder | \(G_M\) | \(G_A\) | \(G_C\) | Positive axis effects |
|---|---|---|---:|---:|---:|---:|
| DEV | PCA | Empirical | +11.7471% | −23.7862% | −21.2984% | 0/128 |
| DEV | PCA | FIT128 | +11.8594% | −23.9957% | −21.4797% | 0/128 |
| DEV | PCA | FIT64 | +11.9518% | −24.4314% | −21.8890% | 0/128 |
| DEV | Haar | Empirical | +7.8253% | −7.3412% | −6.6374% | 0/128 |
| DEV | Haar | FIT128 | +7.7186% | −7.3791% | −6.6741% | 0/128 |
| DEV | Folded | Empirical | +0.0313% | **+12.2544%** | −0.0518% | 128/128 |
| DEV | Folded | FIT128 | +0.0259% | +12.3383% | −0.0182% | 128/128 |
| DEV | Classical / proposed | Empirical | +11.6930% | −21.8025% | −19.8101% | 0/128 |
| DEV | Classical / proposed | FIT128 | +11.7262% | −21.5800% | −19.6213% | 0/128 |
| USC | PCA | Empirical | +20.8889% | −28.3473% | −25.1827% | 1/32 |
| USC | PCA | FIT128 | +12.2234% | −23.9585% | −21.4222% | 1/32 |
| USC | PCA | FIT64 | +12.3699% | −24.3732% | −21.8283% | 1/32 |
| USC | Haar | Empirical | +15.5130% | −8.0602% | −7.4326% | 0/32 |
| USC | Haar | FIT128 | +8.7612% | −6.4597% | −6.1603% | 1/32 |
| USC | Folded | Empirical | +0.9774% | **+10.6686%** | −0.8745% | 32/32 |
| USC | Folded | FIT128 | −0.0694% | +12.1352% | −0.0215% | 32/32 |
| USC | Classical / proposed | Empirical | +20.9645% | −19.7040% | −17.7630% | 0/32 |
| USC | Classical / proposed | FIT128 | +12.4913% | −18.7885% | −17.1889% | 1/32 |

The ordinary PCA result has the opposite sign from the central hypothesis across both populations and both principal decoder laws.

The deliberately folded positive control succeeds on every original cluster in both populations, demonstrating that the evaluation pipeline detects the intended structural pathology when deliberately introduced.

### 3.4 Bootstrap and trimming — PASS

I independently generated 10,000 paired cluster resamples using seed `830621`, drawing DEV followed by USC, and recomputed every registered refinement, comparison, support statistic, trimming statistic and remedy margin.

| Bootstrap quantity | Recomputed |
|---|---:|
| Contrasts | 464 |
| Varying contrasts | 347 |
| Critical multiplier | 3.564999574483493 |
| Reported multiplier | 3.5649995744803835 |

| Population and comparison | Estimate | Simultaneous 95% CI |
|---|---:|---:|
| DEV PCA empirical \(G_M\) | +11.7471% | [+11.2839, +12.2103] |
| DEV PCA empirical \(G_A\) | −23.7862% | [−25.0380, −22.5345] |
| DEV PCA empirical \(G_C\) | −21.2984% | [−22.4283, −20.1686] |
| DEV PCA trimmed \(G_A\) | −23.3140% | [−24.5697, −22.0583] |
| DEV PCA FIT128 \(G_M\) | +11.8594% | [+11.3826, +12.3362] |
| DEV PCA FIT128 \(G_A\) | −23.9957% | [−25.2604, −22.7309] |
| DEV PCA FIT128 \(G_C\) | −21.4797% | [−22.6215, −20.3379] |
| DEV folded empirical \(G_A\) | +12.2544% | [+12.1626, +12.3462] |
| USC PCA empirical \(G_M\) | +20.8889% | [+14.8912, +26.8866] |
| USC PCA empirical \(G_A\) | −28.3473% | [−37.6342, −19.0605] |
| USC PCA empirical \(G_C\) | −25.1827% | [−33.4334, −16.9321] |
| USC PCA trimmed \(G_A\) | −27.1791% | [−37.1722, −17.1860] |
| USC PCA FIT128 \(G_A\) | −23.9585% | [−33.5266, −14.3903] |
| USC folded empirical \(G_A\) | +10.6686% | [+9.3499, +11.9873] |

Trimming removed seven DEV images and two USC textures with the largest absolute axis-risk differences. The sign and substantive conclusion survive trimming.

#### Exact numerical discrepancies

| Comparison | `max_abs_diff` |
|---|---:|
| Recomputed rate-curve aggregates | `8.526512829121202e-14` |
| Independent image-level MSE | `5.551115123125783e-17` |
| Independent image-level axis | `4.440892098500626e-16` |
| Independent image-level CND | `4.218847493575595e-15` |
| Independent deterministic Bayes risk | `6.661338147750939e-16` |
| Occupancy and orientation probabilities | `8.920642002863133e-14` |
| Interval point estimates | `1.2212453270876722e-15` |
| Simultaneous CI endpoints | `1.60510493785182e-13` |
| Bootstrap critical multiplier | `3.1095126473701384e-12` |
| Numerical fields in `gate_verdict.json` | `1.0935696792557792e-14` |
| Gate decision mismatches | **0** |

C3 interval discrepancies are expressed in the CSV's native fractional units.

The bootstrap correctly resamples original images or physical textures while holding estimated posterior functionals fixed. Its intervals exclude uncertainty from re-estimating the empirical posterior and refitting the transform bank. Zero observed positive images consequently does not establish a zero population probability.

### 3.5 FIT isolation and folded-feature leakage — PASS

I inspected `run_stage_bc.py`, `corpus.py`, `ordering.py`, `posterior.py`, `evaluation.py`, `inference.py` and `guard.py`.

The operative sequence extracts FIT, trains the transforms and orderings, freezes the parameters, and subsequently extracts DEV and USC using the stored thresholds.

| FIT quantity | Independent result |
|---|---|
| Energy threshold | `0.00001728601980007689` |
| Coherence threshold | `0.2815051947693743` |
| PCA eigenvector maximum deviation | `2.7200464103316335e-15` |
| PCA variance maximum deviation | `3.608224830031759e-16` |
| PCA threshold maximum deviation | `1.691355389077387e-17` |
| Haar ranking | `[0,1,2,6,4,5,3,8]` |
| Haar gain maximum deviation | `5.551115123125783e-17` |

The Haar gains require matching the implemented floating-point normalization of the orthogonal basis, particularly for coefficients near zero. Reproducing that convention restored numerical agreement without changing the selected ordering.

The PCA ranking uses FIT covariance eigenvalues. The Haar ranking uses FIT scalar squared-error reduction. Neither ranking consumes folded angles, axis-risk scores or evaluation data.

The common gradient-reliability filter influences the eligible population, as declared. It does not prioritize folded-angle coordinates.

Only the isolated positive control explicitly computes the folded angular code. The FIT128 and FIT64 reference banks use their corresponding FIT populations. Empirical posterior evaluation deliberately uses its declared evaluation population as the reference law.

**No evidence of folded-feature selection leakage or evaluation-to-FIT leakage was found.**

### 3.6 Bit nesting, occupancy and CND monotonicity — PASS

I regenerated codes from the original image patches and frozen transforms and independently reconstructed all 1,440 ledger records.

- All \(r\times n\) payload counts matched.
- All image-level cell histograms matched.
- Every shorter code equaled the corresponding longer-code prefix.
- Every occupied population-level parent split into at least two occupied children.
- All recorded occupancy counts, distinct-image counts and fallback decisions matched.
- The primary DEV PCA FIT128 comparison had 100% support at both endpoints, with zero backoff.
- Six-bit effective FIT reference-image count was `113.96672623455082`.

All **30 empirical adjacent-rate CND comparisons** were strictly decreasing. The largest signed increase was actually `−0.0002456335583309599`, safely below the permitted \(10^{-12}\) tolerance.

The accounting is valid for fixed-rate coding of retained, mean-centered patches. It excludes full-image DC reconstruction, patch-retention signaling and image-position transmission. The results should retain that scope.

### 3.7 Independent exact axis-risk spot-check

I tested the actual `posterior.py::structural` implementation against an independently materialized pairwise distance matrix.

| Test property | Value |
|---|---|
| Population | OI-R6-DEV128 |
| Codec | Ordinary-Energy-PCA |
| Rate | 8 bits |
| Cell | 0 |
| Patches | 508 |
| Distinct original images | 122 |
| Brute-force cell risk | 0.7479600193315367 |
| Maximum per-patch absolute difference | **`1.2212453270876722e-15`** |
| Required tolerance | `<1e-12` |

The sorted-angle implementation correctly identifies positive cosine contributions inside the angular interval \(\theta_i\pm\pi/2\). Its weighted prefix sums recover the absolute-dot-product expectation.

The brute-force check passes by approximately three orders of magnitude. The independent reconstruction of all image-level axis losses provides additional confirmation.

### 3.8 Why the proposed and classical orderings coincide

I replayed both FIT searches using the independently reconstructed FIT patches.

| Depth | Feasible candidates | Selected prefix | Proposed \(Q^+\) |
|---:|---:|---|---:|
| 2 | 9 | 16,17 | 0 |
| 4 | 56 | 16,17,2,3 | 0 |
| 6 | 403 | 16,17,2,3,1,4 | 0 |
| 8 | 424 | 16,17,2,3,1,4,6,7 | 0 |

Both search traces matched `frozen.json`.

The proposed objective first minimizes the sum of positive local child-versus-parent excesses. It then uses the classical summed axis risk as its secondary objective.

I independently computed the maximum signed local excess along the selected path.

| Depth | Maximum signed local excess |
|---:|---:|
| 2 | −0.1433585092 |
| 4 | −0.0123496215 |
| 6 | −0.0002785361 |
| 8 | −0.0000189547 |

Every selected local refinement improves axis risk. Consequently, \(Q^+=0\) exactly at every depth. The classical solution already attains the lowest possible primary proposed penalty, allowing the shared secondary objective to select the same ordering.

There is no evidence of an accidentally hardwired equality between the two methods.

At six bits the proposed and classical methods both improve empirical axis risk relative to PCA by approximately 10.064%. Their improvement relative to each other is exactly **0% [0, 0]**.

The finite beam search establishes equality for this search and candidate bank. It does not establish global equivalence of the two optimization objectives.

### 3.9 C3 final gate verdict

| Gate | Audit | Reason |
|---|---|---|
| G1 | FAIL | MSE improvement below threshold and axis effect reversed in sign |
| G2 | PASS | Empirical monotonicity and independent CND bound satisfied |
| G3 | FAIL | 0/128 positive images and negative trimmed effect |
| G4 | PASS | Complete primary FIT support |
| G5 | FAIL | Independent axis risk decreases substantially |
| G6 | FAIL | No positive ordinary reversal exists to remove |
| G7 | FAIL | Zero improvement over classical ordering |
| G8 | PASS | Nested payloads, FIT isolation and recorded holdout integrity verified |

The six-bit proposed-versus-PCA MSE difference is −1.7267%, with simultaneous interval [−1.9445%, −1.5088%]. This satisfies the local equivalence constraint. It cannot rescue G6 because the required positive excess is absent.

**R8-C3 verdict — KILL UPHELD.**

The non-CND existence result and deliberately folded positive control remain valid. The registered ordinary progressive codecs fail to induce the proposed natural reversal on these populations. Neither the independent decoder nor the external texture check rescues the hypothesis.

---

## 4. Fifteen-holdout integrity audit

I inspected both guard implementations, guard receipts, source access paths, worker launches, cache provenance, experiment logs, dataset registry and scheduling queue. No locked confirmation data were opened during this audit.

### 4.1 Authorized input reconciliation

| Input | SHA-256 prefix | Audit |
|---|---|---|
| UCIHAR-DEV21 | `840bbf28542e39ea` | MATCH |
| OI-R6-FIT128 | `f72318830d556919` | MATCH |
| OI-R6-DEV128 | `d619cad29e91cba8` | MATCH |
| USC-SIPI-TEX32-CLEAN | `742323d9b2cfd721` | MATCH |

C1's recorded access set contains the DEV manifest, training participant file and six training inertial streams. Their hashes matched. All seven folds contain three wholly held-out participants apiece.

C3's permitted manifest digests matched, and all accessed image hashes were independently verified.

C1 reported zero violations in Stage A, Stage B and verification. C3 reported zero violations across its recorded processes, with empty denied-access lists. No C1 guard-failure file exists.

### 4.2 Locked confirmation inventory

| # | Protected holdout | Observed R8 access |
|---:|---|---:|
| 1 | CORD-V2-TEST100 | 0 |
| 2 | FUNSD-TE50 | 0 |
| 3 | FSDD-HOLD-2SPK | 0 |
| 4 | CLINC150-CONFIRM-TEST-V2 | 0 |
| 5 | R2-P3 confirmation seeds 10000–10047 | 0 uses |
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

**Certified observed count — 0/15.**

The R2-P3 protected seeds were checked through source and seed-use inspection. The 10,000 bootstrap draw count is unrelated to those protected random seeds.

`DATASETS.csv` retains both the historical CLINC150 confirmation registration and its V2 replacement. This audit follows the R8 inventory's V2 designation.

### 4.3 Limits of the integrity certificate

The available evidence supports zero confirmation contamination in the audited execution paths. Three limitations prevent an unconditional forensic guarantee.

1. Both guards rely on process-local Python audit hooks and pathname restrictions. They do not provide an operating-system-wide immutable file-access trace.
2. C3 stores event counts and denied paths without retaining a complete chronological list of successful opens. Repeated invocations with the same process label can replace earlier per-process records.
3. C1's cached worker outputs preserve aggregates, allocation vectors and checks rather than original transmitted bytes. R2-P3 seed exclusion also requires source inspection because a pathname guard cannot independently enforce numeric seed separation.

These are evidence-quality limitations. I found no positive indication of holdout access, leakage or deliberate guard circumvention.

---

## 5. Final confirmation authorization

| Decision | Verdict |
|---|---|
| R8-C1 numerical reproduction | **PASS** |
| R8-C1 scientific disposition | **KILL UPHELD** |
| R8-C3 numerical reproduction | **PASS** |
| R8-C3 scientific disposition | **KILL UPHELD** |
| Locked confirmation integrity | **PASS — 0/15 observed accesses** |
| Confirmation authorization | **BLOCKED** |

Neither candidate qualifies for confirmation under the preregistered rules. Preserve all fifteen locked holdouts.

The strongest defensible Round 8 conclusion is that the tested ACK adaptation produces negligible gains against a genuinely nested classical benchmark, while ordinary PCA and Haar refinement consistently reduce structural axis distortion on the evaluated real populations. The underlying mathematical counterexamples survive both negative empirical results.

**Final disposition — 0/2 candidates advance. Zero confirmation opens authorized.**