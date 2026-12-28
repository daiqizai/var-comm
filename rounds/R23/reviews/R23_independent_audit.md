# R23-AUDIT — Independent forensic audit

**Cycle 6 · Round 23 · Blind-4 · `R23-EXP-P1-PILOT`**

## 1. Final adjudication

# **UPHOLD `KILL_STOP-SCIENTIFIC at S2`**

The pilot's scientific rejection is correct. Independent recomputation reproduces its numerical results, and the additional eight-subject diagnostic provides further evidence against advancing this particular mechanism.

| Audit item | Result |
|---|---|
| Raw PAMAP2 SHA-256 verification | **PASS — 9/9** |
| Window reconstruction and subject separation | **PASS** |
| Independent MLP refit fingerprint | **PASS — identical** |
| Mask utilities and permutation arithmetic | **PASS** |
| Channel distributions and analytical identity | **PASS** |
| Exact causal expectation and seeded trace replay | **PASS** |
| Redundancy enumeration and LOESO | **PASS** |
| Pilot compute accounting | **PASS — 68.5973 / 900 CPU-s** |
| Independent forensic computation | **PASS — 114.0273 / 120 CPU-s** |
| GPU consumption | **0.0 GPU-min** |
| Locked confirmation holdouts | **0/18 accessed** |
| Scientific S2 gate | **FAIL — both required conditions** |
| Eight-subject, three-family diagnostic | **0/18 aggregate permutations qualify** |

**Audit integrity.** I independently implemented the recomputations in memory. I did not execute or import `run_r23_p1_pilot.py`. I ran no Git commands and wrote no files. All Python verification used the specified frozen runtime, bytecode suppression, CPU-only execution and single-thread settings.

---

## 2. Artifact integrity and exact numerical reconciliation

### 2.1 Artifact population

All requested artifacts were inspected.

| Artifact | Expected | Observed | Result |
|---|---:|---:|---|
| `per_subject_mask_utilities.csv` | 2 × 9 × 8 | 144 | PASS |
| `permutation_margins.csv` | 2 × 11 × 6 | 132 | PASS |
| `causal_traces_summary.csv` | 3 × 258 × 100 | 77,400 | PASS |
| `cpu_charge.jsonl` | Complete cumulative ledger | 29 entries | PASS |
| `pilot_summary.json` | Complete S1–S5 record | Present | PASS |

All expected composite keys were present. No duplicate utility, permutation or trace-controller keys were found.

The independently calculated source and manifest SHA-256 values match the recorded identities.

| Object | SHA-256 |
|---|---|
| Pilot source | `52ee1dbe8d960864e6ca6a623654f647b6e3ab4e04f2770e30b861b304f59714` |
| Dataset manifest | `bcb2934dcbcbe707d1821269be96c89ba83db19a6566c5f84e849d51b9f42348` |
| Independently refitted MLP | `7cb5c5bf8240ab0164f2c1286a1e6cb4b0258607cd97d4329aa1b3c4891c5e5d` |

The refitted model fingerprint matches `refit_freeze.json` and `pilot_summary.json` exactly.

### 2.2 Exact `max_abs_diff` results

All six sensor permutations were independently calculated from the raw utility CSV for both model families, both aggregate splits and every subject from 101 through 109.

| Independently verified quantity | `max_abs_diff` |
|---|---:|
| Aggregate mask utilities vs JSON | **0.0** |
| Independently refitted MLP development utilities vs CSV | **0.0** |
| \(d_0\) | **0.0** |
| \(d_1\) | **0.0** |
| \(d_1/d_0\) | **0.0** |
| \(0.10d_0-0.20d_1\) | **0.0** |
| \(\Delta_X\) | **0.0** |
| \(\Delta_Y\) | **0.0** |
| \(\Delta_{X+}\) | **0.0** |
| \(\Delta_{Y+}\) | **0.0** |
| Discovery selection objective | **0.0** |
| Selected-order JSON margins | **0.0** |
| S3 JSON utility breakdown | **0.0** |
| Eight-mask enumeration vs analytical formula, all 132 permutations | \(2.3245294578089215\times10^{-16}\) |

The ordering flags, inclusion flags and discovery-choice flags also agree exactly.

The numerical evidence establishes arithmetic correctness throughout the published permutation tables.

---

## 3. S1 — Independent raw-data verification

### 3.1 File identity and window reconstruction

I independently hashed all nine raw `.dat` files and reconstructed the windows directly from their contents.

The reconstruction used the registered 39 sensor channels, 500-row stride, alignment at file row zero, constant nonzero activity labels and joint exclusion of windows containing any entirely missing channel.

| Subject | Raw rows | Complete windows | Accepted | Activities | All-NaN drops | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| 101 | 376,417 | 752 | 487 | 12 | 0 | MATCH |
| 102 | 447,000 | 894 | 513 | 12 | 0 | MATCH |
| 103 | 252,833 | 505 | 337 | 8 | 0 | MATCH |
| 104 | 329,576 | 659 | 452 | 10 | 0 | MATCH |
| 105 | 374,783 | 749 | 531 | 12 | 0 | MATCH |
| 106 | 361,817 | 723 | 486 | 11 | 0 | MATCH |
| 107 | 313,599 | 627 | 453 | 11 | 0 | MATCH |
| 108 | 408,031 | 816 | 511 | 12 | 0 | MATCH |
| 109 | 8,477 | 16 | 11 | 1 | 0 | MATCH |
| **Total** | **2,872,533** | **5,741** | **3,781** | — | **0** | **9/9** |

Additional reconciliation:

- Raw bytes independently verified — **1,301,909,628**.
- Rejected transition or nonconstant windows — **1,960**.
- Discovery windows — **1,789**.
- Eligible development windows — **1,981**.
- Eight-subject diagnostic windows — **3,770**.
- Subject 109 contributes 11 descriptive windows and is correctly excluded from aggregate evaluation.

Every per-activity count matches the recorded JSON.

### 3.2 Leakage and feature integrity

The independent reconstruction verified the following properties.

- Nonoverlapping windows within each subject.
- Disjoint discovery and development identities.
- Train-only normalization in the official refit and diagnostic folds.
- Within-window mean imputation.
- Exclusion of heart rate and invalid orientation channels.
- Exactly 104 features per site, calculated from 13 channels and eight statistics.
- Exactly 312 sensor features plus three explicit mask indicators.
- No use of subject 109 in the eight-subject LOSO diagnostic.

**S1 verdict — PASS.**

The available source and manifest establish the registered split. The audit found no window or subject leakage.

---

## 4. S2 — Scientific failure independently reproduced

### 4.1 Complete aggregate utility tables

Values are balanced accuracy fractions. Masks below use the original **hand, chest, ankle** bit order.

| Mask | Available sensors | MLP discovery | MLP development | RF discovery | RF development |
|---|---|---:|---:|---:|---:|
| 000 | None | 0.097917 | 0.087121 | 0.097917 | 0.087121 |
| 001 | Ankle | 0.625211 | 0.587119 | 0.732164 | 0.737303 |
| 010 | Chest | 0.672746 | 0.667787 | 0.733106 | 0.758561 |
| 011 | Chest + ankle | 0.734826 | 0.731132 | 0.770982 | 0.821309 |
| 100 | Hand | 0.755713 | 0.653691 | 0.746803 | 0.710843 |
| 101 | Hand + ankle | 0.799361 | 0.795158 | 0.884354 | 0.849564 |
| 110 | Hand + chest | 0.779495 | 0.813529 | 0.792018 | 0.892625 |
| 111 | All | 0.805895 | 0.840484 | 0.859445 | 0.871441 |

### 4.2 Discovery selection

Exactly two MLP discovery permutations satisfy \(d_0>d_1>0\).

| A | B | C | \(d_0\) | \(d_1\) | Selection objective |
|---|---|---|---:|---:|---:|
| Hand | Ankle | Chest | 0.130502 | 0.044669 | **0.003258** |
| Hand | Chest | Ankle | 0.082968 | 0.064535 | −0.004795 |

The frozen choice is correct:

\[
\boxed{A=\text{hand},\quad B=\text{ankle},\quad C=\text{chest}}
\]

The independent RF discovery results contain no qualifying ordered permutation.

### 4.3 Frozen-order numerical result

| Metric | Discovery LOSO | Development |
|---|---:|---:|
| \(d_0\) | 0.130502238 | 0.066572026 |
| \(d_1\) | 0.044669478 | 0.082397742 |
| \(d_1/d_0\) | 0.342288983 | **1.237723205** |
| \(d_0-d_1\) | 0.085832759 | **−0.015825715** |
| Boundary | 0.004116328 | **−0.009822346** |
| \(q^*\) | 0.152042458 | −0.420657293 |
| \(\Delta_X\) | 0.025925138 | 0.004283345 |
| \(\Delta_Y\) | −0.008407966 | 0.010613631 |
| \(\Delta_{X+}\) | 0.013050224 | 0.006657203 |
| \(\Delta_{Y+}\) | −0.003258001 | 0.009664089 |

Two independent development failures are decisive.

1. **Ordering failure.** The conditional hand advantage exceeds its standalone advantage.
2. **Boundary failure.** The calculated boundary is −0.009822346, below the required +0.005.

Discovery itself already falls short of the 0.5 pp nonnegative-correlation necessary boundary. Its maximum theoretical reversal magnitude under that bound is only **0.4116 pp**.

The official S2 stopping decision is therefore fully justified.

### 4.4 All six MLP development permutations

| A/B/C | \(d_0\) | \(d_1\) | Ratio | Boundary | Ordered | Both gates |
|---|---:|---:|---:|---:|---|---|
| Ankle/Chest/Hand | −0.080669 | −0.018371 | 0.227737 | −0.004393 | No | FAIL |
| Ankle/Hand/Chest | −0.066572 | −0.082398 | 1.237723 | 0.009822 | No | FAIL |
| Chest/Ankle/Hand | 0.080669 | 0.018371 | 0.227737 | 0.004393 | Yes | FAIL |
| Chest/Hand/Ankle | 0.014097 | −0.064027 | −4.541944 | 0.014215 | No | FAIL |
| Hand/Ankle/Chest | 0.066572 | 0.082398 | 1.237723 | −0.009822 | No | FAIL |
| Hand/Chest/Ankle | −0.014097 | 0.064027 | −4.541944 | −0.014215 | No | FAIL |

Even a retrospective development permutation search produces **zero qualifying MLP permutations**. Such a search would in any event be inadmissible as a replacement for the frozen ordering.

The original 48-tree independent RF evaluation likewise has zero qualifying aggregate development permutations.

---

## 5. Forensic diagnosis — Why the sensor ordering changed

**`AUDIT_FORENSIC_DIAGNOSTIC`**

### 5.1 Per-subject balanced accuracies

All entries except the last two columns are percentages. The final columns report percentage-point differences for the frozen ordering.

| Subject | Hand | Chest | Ankle | Hand+Chest | Hand+Ankle | Chest+Ankle | \(d_0\) | \(d_1\) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 59.99 | 46.42 | 50.36 | 59.45 | 74.68 | 60.53 | +9.63 | −1.08 |
| 102 | 79.53 | 60.77 | 60.87 | 75.80 | 78.56 | 72.50 | +18.66 | +3.31 |
| 103 | 75.75 | 80.70 | 72.66 | 84.73 | 83.81 | 85.58 | +3.09 | −0.85 |
| 104 | 87.02 | 81.22 | 66.20 | 91.82 | 82.69 | 75.32 | +20.82 | +16.49 |
| **105** | **41.93** | 50.48 | **65.54** | 69.75 | 76.06 | 65.92 | **−23.61** | +3.83 |
| 106 | 82.56 | 84.61 | 71.11 | 94.87 | 88.04 | 84.26 | +11.45 | +10.61 |
| **107** | **82.45** | 63.25 | **55.32** | 88.96 | 89.08 | 78.05 | **+27.14** | +10.91 |
| 108 | 54.53 | 68.78 | 42.87 | 71.83 | 64.88 | 64.22 | +11.66 | +7.61 |

The standalone hand–ankle advantage varies by **50.75 pp** between subjects 105 and 107.

The direction of the redundancy interaction also changes.

- Discovery averages \(d_0-d_1=+8.5833\) pp.
- Development averages \(d_0-d_1=-1.5826\) pp.

The two cohorts therefore exhibit materially different conditional utility relationships.

### 5.2 Subject 105 — Why ankle beats hand by 23.61 pp

The independently refitted classifier reproduced the recorded development utilities exactly, allowing direct activity-level attribution.

| Activity | Windows | Hand correct | Ankle correct | Contribution to \(d_0\) |
|---|---:|---:|---:|---:|
| Lying | 47 | 0 | 46 | **−8.16 pp** |
| Walking | 63 | 15 | 62 | **−6.22 pp** |
| Rope jumping | 14 | 0 | 9 | **−5.36 pp** |
| Running | 49 | 13 | 29 | −2.72 pp |
| Descending stairs | 24 | 16 | 23 | −2.43 pp |
| Ironing | 65 | 60 | 41 | +2.44 pp |

Lying, walking and rope jumping alone contribute **−19.73 pp** to the overall hand–ankle difference.

The hand-only confusion pattern is particularly informative.

- **42/47 lying windows** were classified as sitting.
- **22/63 walking windows** were classified as ascending stairs.
- **25/49 running windows** were classified as vacuum cleaning.
- **43/48 cycling windows** were classified as vacuum cleaning.
- **51/51 Nordic walking windows** were classified as vacuum cleaning.
- **13/14 rope-jumping windows** were classified as vacuum cleaning.

This is a structured cross-subject feature-distribution problem.

Adding chest substantially repairs the hand classifier:

| Activity | Hand | Hand + chest | Ankle + chest |
|---|---:|---:|---:|
| Lying | 0/47 | **44/47** | 46/47 |
| Walking | 15/63 | **62/63** | 62/63 |
| Nordic walking | 0/51 | **43/51** | 0/51 |

Consequently, subject 105 changes from

\[
d_0=-23.61\text{ pp}
\quad\text{to}\quad
d_1=+3.83\text{ pp}.
\]

The chest sensor supplies information that disproportionately benefits hand on this subject. This directly opposes the proposed redundancy mechanism.

### 5.3 Subject 107 — Why hand beats ankle by 27.14 pp

| Activity | Windows | Hand correct | Ankle correct | Contribution to \(d_0\) |
|---|---:|---:|---:|---:|
| Sitting | 24 | 22 | 0 | **+8.33 pp** |
| Vacuum cleaning | 42 | 37 | 1 | **+7.79 pp** |
| Walking | 67 | 56 | 0 | **+7.60 pp** |
| Descending stairs | 21 | 17 | 8 | +3.90 pp |
| Ironing | 58 | 54 | 30 | +3.76 pp |
| Cycling | 44 | 10 | 21 | −2.27 pp |

The first three activities contribute **+23.72 pp**.

The ankle classifier produces highly structured errors.

- **66/67 walking windows** were classified as Nordic walking.
- All 24 sitting windows were missed.
- Only **1/42 vacuum-cleaning windows** was correctly recognized.
- **27/58 ironing windows** were classified as standing.

Chest restores substantial missing information for ankle.

| Activity | Ankle | Ankle + chest |
|---|---:|---:|
| Sitting | 0/24 | 23/24 |
| Walking | 0/67 | 20/67 |
| Vacuum cleaning | 1/42 | 28/42 |
| Ironing | 30/58 | 47/58 |

This reduces the hand advantage from +27.14 pp to +10.91 pp.

Subject 107 supplies the intended qualitative mechanism, but its observed \(Y_+\) reversal reaches only **−0.3697 pp**, below the required −0.5 pp.

### 5.4 Direct raw-feature evidence of sensor shifts

I examined the original frozen features, including window-mean acceleration and gyroscope variability.

| Feature summary | Discovery | Subject 105 | Subject 107 |
|---|---|---|---|
| Lying, hand acceleration XYZ median | (6.82, 1.97, 6.28) | **(0.81, 7.39, 6.06)** | (0.45, 4.55, 8.60) |
| Walking, hand gyroscope variability | 3.79 | **2.22** | 2.23 |
| Walking, ankle acceleration XYZ median | (12.36, 0.43, −2.68) | (12.16, 0.95, −3.69) | **(11.62, 1.45, −4.26)** |
| Nordic walking, ankle acceleration XYZ median | (12.46, 1.15, −2.75) | (12.90, 1.13, −3.91) | **(12.00, 1.67, −4.46)** |
| Vacuum cleaning, ankle gyro variability | 1.077 | 1.030 | **0.738** |

Gyroscope variability here is the median Euclidean norm of the three per-axis window standard deviations.

The evidence supports several concrete interpretations.

- Subject 105's lying posture produces a substantial hand acceleration-axis shift relative to discovery.
- Subject 107's walking and Nordic walking have very similar ankle acceleration and gyroscope profiles, consistent with the observed confusion.
- Subject 107's vacuum-cleaning ankle dynamics are substantially weaker than the discovery median.
- The frozen features include orientation-sensitive statistics and temperature, permitting subject-specific variations to influence predictions.

These observations are consistent with posture, placement, motion execution and sensor-distribution differences. The available evidence cannot uniquely determine their physical causes.

Missingness provides little support for an explanation based on gross sensor dropout. For example, subject 105 has approximately 0.53% missing hand measurements, while subject 107 has approximately 0.60%. Both have zero entirely missing-channel window exclusions.

### 5.5 Is subject 105 solely responsible?

Removing subject 105 from the development aggregation produces:

| Metric | All four subjects | Excluding 105 |
|---|---:|---:|
| \(d_0\) | 0.066572 | 0.167467 |
| \(d_1\) | 0.082398 | 0.097092 |
| \(d_0>d_1>0\) | No | Yes |
| Boundary | −0.009822 | **−0.002672** |

Subject 105 explains much of the ordering reversal. Its removal still fails the necessary 0.5 pp boundary.

**The scientific rejection survives this omission.**

---

## 6. Eight-subject full-LOSO alternative-model experiment

**`AUDIT_FORENSIC_DIAGNOSTIC`**

### 6.1 Independent protocol

I ran eight outer folds covering subjects 101–108. Each fold used seven training subjects and one excluded test subject.

The classifier configurations were fixed for this diagnostic.

| Family | Configuration |
|---|---|
| `universal_MLP` | Original 64-unit ReLU, Adam, 40 epochs, seed 2304, uniform eight-mask augmentation |
| `universal_LogReg` | Shared multinomial logistic regression, explicit masks, uniform eight-mask augmentation, L-BFGS, mean cross-entropy plus L2 coefficient 0.01 |
| `independent_RF` | Independent 32-tree forests, minimum leaf size 2, square-root feature sampling, seed 2304 |

All logistic regression folds converged, requiring 59–67 iterations.

**Diagnostic qualification.** The independent RF uses 32 trees per mask and evaluates the six singleton/pair masks sufficient for every requested permutation contrast. This choice kept the forensic computation within the 120 CPU-s cap. The original pilot's RF used 48 trees. Its published utility arithmetic was independently verified separately.

The eight-subject experiment is exploratory because it incorporates former development subjects into training folds. It cannot replace the original frozen evaluation.

### 6.2 Aggregate eight-fold utilities

Balanced accuracy in percent.

| Family | Hand | Chest | Ankle | Hand+Chest | Hand+Ankle | Chest+Ankle |
|---|---:|---:|---:|---:|---:|---:|
| Universal MLP | 77.20 | 80.46 | 67.36 | 88.12 | 83.83 | 84.15 |
| Universal LogReg | 75.90 | 76.23 | 66.89 | 90.40 | 85.60 | 79.77 |
| Independent RF | 76.95 | 82.41 | 79.28 | 87.49 | 89.30 | 86.94 |

### 6.3 All 18 model-permutation combinations

All values below are percentage points. The boundary must reach **+0.5000 pp**, together with \(d_0>d_1>0\).

Abbreviations use H for hand, C for chest and A for ankle.

| Family | Order | \(d_0\) | \(d_1\) | Boundary | Ordered | Both gates |
|---|---|---:|---:|---:|---|---|
| MLP | H/C/A | −3.2581 | −0.3264 | −0.2605 | No | FAIL |
| MLP | H/A/C | 9.8355 | 3.9694 | 0.1897 | Yes | FAIL |
| MLP | C/H/A | 3.2581 | 0.3264 | 0.2605 | Yes | FAIL |
| MLP | **C/A/H** | **13.0937** | **4.2957** | **0.4502** | Yes | **FAIL** |
| MLP | A/H/C | −9.8355 | −3.9694 | −0.1897 | No | FAIL |
| MLP | A/C/H | −13.0937 | −4.2957 | −0.4502 | No | FAIL |
| LogReg | H/C/A | −0.3315 | 5.8255 | −1.1983 | No | FAIL |
| LogReg | H/A/C | 9.0133 | 10.6247 | −1.2236 | No | FAIL |
| LogReg | C/H/A | 0.3315 | −5.8255 | 1.1983 | No | FAIL |
| LogReg | C/A/H | 9.3449 | 4.7992 | −0.0254 | Yes | FAIL |
| LogReg | A/H/C | −9.0133 | −10.6247 | 1.2236 | No | FAIL |
| LogReg | A/C/H | −9.3449 | −4.7992 | 0.0254 | No | FAIL |
| RF | H/C/A | −5.4641 | 2.3657 | −1.0196 | No | FAIL |
| RF | H/A/C | −2.3329 | 0.5503 | −0.3433 | No | FAIL |
| RF | C/H/A | 5.4641 | −2.3657 | 1.0196 | No | FAIL |
| RF | C/A/H | 3.1312 | −1.8154 | 0.6762 | No | FAIL |
| RF | A/H/C | 2.3329 | −0.5503 | 0.3433 | No | FAIL |
| RF | A/C/H | −3.1312 | 1.8154 | −0.6762 | No | FAIL |

### 6.4 Answer to the central forensic question

**Does any aggregate eight-subject ordering in any of the three tested model families satisfy both conditions?**

# **No. Zero of 18.**

The closest permissible result is the MLP ordering **chest, ankle, hand**:

\[
d_0=0.130936608,\qquad d_1=0.042957374.
\]

Its necessary reversal bound is

\[
0.10d_0-0.20d_1
=0.004502186.
\]

That corresponds to **0.4502 pp**, short of the registered cutoff by approximately 0.0498 pp.

At the actual \(Y_+\) distribution, \(q=0.19\), its reversal magnitude is approximately **0.3622 pp**.

The result strengthens the negative evidence across the tested classifiers. It does not establish an intrinsic impossibility for PAMAP2 under every architecture, representation or subject population.

---

## 7. S3 — Exact channel-law verification

### 7.1 Distributions

I independently reconstructed the four review distributions using integer probability weights with denominator 400.

| HLC mask | X | Y | X+ | Y+ |
|---|---:|---:|---:|---:|
| 000 | .0250 | .0250 | .1450 | .1450 |
| 001 | .0250 | .0250 | .0050 | .0050 |
| 010 | .0250 | .2250 | .0525 | .1475 |
| 011 | .2250 | .0250 | .0975 | .0025 |
| 100 | .2750 | .0750 | .1525 | .0575 |
| 101 | .0750 | .2750 | .0975 | .1925 |
| 110 | .1750 | .1750 | .1500 | .1500 |
| 111 | .1750 | .1750 | .3000 | .3000 |
| **Sum** | **1** | **1** | **1** | **1** |
| \(q\) | −.15 | .25 | 0 | .19 |

Every distribution has positive support and exact marginals

\[
(P(H),P(L),P(C))=(0.70,0.60,0.50).
\]

### 7.2 Invariance

| Quantity | X and Y | X+ and Y+ |
|---|---|---|
| Complete \(H,L\) joint, 00–11 | (.05, .25, .35, .35) | (.15, .15, .25, .45) |
| Packet-count histogram, 0–3 | (.025, .325, .475, .175) | (.145, .210, .345, .300) |
| Expected received packets | 1.8 | 1.8 |
| Sent bytes per epoch | 1,272 | 1,272 |
| Expected received bytes | 763.2 | 763.2 |

The joint and packet-count invariances hold within each matched pair. Their values differ between the original and positive-correlation pairs, which is consistent with the contract.

### 7.3 Pairwise correlations

| Regime | \(\rho_{HL}\) | \(\rho_{HC}\) | \(\rho_{LC}\) |
|---|---:|---:|---:|
| X | −0.311805 | −0.436436 | +0.408248 |
| Y | −0.311805 | +0.436436 | −0.408248 |
| X+ | +0.133631 | +0.207307 | +0.398042 |
| Y+ | +0.133631 | +0.621921 | +0.010206 |

All three positive-pair correlations are strictly positive in both X+ and Y+.

| Numerical invariant check | Maximum error |
|---|---:|
| Probability summaries vs JSON | \(5.551115123125783\times10^{-17}\) |
| Expected byte accounting vs JSON | \(1.1368683772161603\times10^{-13}\) |
| Frozen-order enumeration vs analytical identity | \(1.7694179454963432\times10^{-16}\) |
| All 132 permutation enumerations vs analytical identity | \(2.3245294578089215\times10^{-16}\) |

All errors are comfortably below the required \(10^{-10}\).

### 7.4 Subject-level reversal

Routing advantages in percentage points.

| Subject | \(\Delta_X\) | \(\Delta_Y\) | \(\Delta_{X+}\) | \(\Delta_{Y+}\) | Predicted crossover |
|---|---:|---:|---:|---:|---|
| 105 | −6.478 | +4.500 | −2.361 | +2.853 | No |
| 106 | +1.270 | +0.936 | +1.145 | +0.986 | No |
| 107 | +5.148 | −1.343 | +2.714 | −0.370 | Yes |
| 108 | +1.773 | +0.154 | +1.166 | +0.396 | No |

Only **1/4** eligible subjects exhibits the predicted positive-correlation direction. None clears both positive-correlation 0.5 pp margins under the frozen ordering.

Subject 109 was independently included in the numerical reconstruction and excluded from this vote because it has only one represented activity.

**S3 diagnostic outcome — FAIL.**

---

## 8. S4 — Independent causal scheduler and baseline replay

### 8.1 Causality audit

The independent replay regenerated all 100 traces with seeds 23000–23099.

- 4,096 epochs per trace.
- Eight alternating 512-epoch blocks.
- 2,048 epochs per regime in every trace.
- 45 traces starting in X+ and 55 starting in Y+.
- 409,600 total simulated epochs.
- Strictly preceding \(W\) observations for every action.
- Discovery-only utility contrasts for action selection.
- Development utility values used for scoring.

The regenerated trace digest matches exactly:

`6e932d084799cdb11a5862d4772edf54bef8bf4c1b2c9db77094c3b732d9d1ad`

I independently calculated exact scheduler probabilities through forward propagation of the signed-count distributions and their mixed-history sums across all seven switches. This provides an independent implementation of the expected utility calculation.

### 8.2 Exact causal results

| History | \(P(\text{weak}\mid X+)\) | \(P(\text{weak}\mid Y+)\) | Exact utility | 100-trace mean | Exact advantage |
|---|---:|---:|---:|---:|---:|
| 16 | .186238 | .536323 | .66604671 | .66588389 | −0.3211 pp |
| **64** | **.068783** | **.602627** | **.66611729** | **.66600058** | **−0.3141 pp** |
| 128 | .061431 | .598512 | .66616165 | .66605508 | −0.3097 pp |

The scheduler correctly responds to the distributional change. Its discovery-driven switch is detrimental under the development utility table.

For the primary 64-epoch history:

\[
\Delta_{\rm causal}
=0.6661172897321943-0.6692581626495215
=-0.003140872917327231.
\]

The paired trace estimate is **−0.3145 pp**, with 95% CI **[−0.3220, −0.3070] pp**.

The regime-aware A/B oracle chooses the same route in both regimes.

\[
G_{\rm oracle}=0,\qquad
G_{\rm causal}<0.
\]

The retention ratio is consequently undefined.

### 8.3 All principal controls

The following results use \(W=64\). The last column is the paired trace-level causal utility minus the comparator, in percentage points.

| Policy | Exact utility | Trace mean | Causal minus policy |
|---|---:|---:|---:|
| Marginal / A-B-C | .66925816 | .66914576 | −0.3145 |
| Weaker / B-A-C | .66109752 | .66090308 | +0.5097 |
| Discovery static | .66925816 | .66914576 | −0.3145 |
| AB best static | .66925816 | .66914576 | −0.3145 |
| AB aware oracle | .66925816 | .66914576 | −0.3145 |
| Duplication9 static | .66925816 | .66914576 | −0.3145 |
| Duplication9 aware | .67246293 | .67230259 | −0.6302 |
| Whole27 static | .67701355 | .67684115 | −1.0841 |
| Whole27 aware | .67771839 | .67752336 | −1.1523 |
| Half9 static | .66925816 | .66914576 | −0.3145 |
| Half9 aware | .66925816 | .66914576 | −0.3145 |
| Half216 static | .67701355 | .67684115 | −1.0841 |
| Half216 aware | .67771839 | .67752336 | −1.1523 |
| **Causal** | **.66611729** | **.66600058** | **0** |

### 8.4 Exact reconciliation of S4 results

| Independently replayed quantity | `max_abs_diff` |
|---|---:|
| Trace-controller utility, all 77,400 records | \(3.3306690738754696\times10^{-16}\) |
| Exact policy expectations vs CSV | \(2.220446049250313\times10^{-16}\) |
| Exact policy expectations vs JSON | \(2.220446049250313\times10^{-16}\) |
| Mean over 100 traces | \(1.1102230246251565\times10^{-16}\) |
| Trace confidence intervals | \(1.1102230246251565\times10^{-16}\) |
| Individual paired differences | \(3.3306690738754696\times10^{-16}\) |
| JSON paired summaries | \(1.1102230246251565\times10^{-16}\) |
| Exact weak-action probabilities | \(5.551115123125783\times10^{-16}\) |
| Comparison metrics | \(1.1102230246251565\times10^{-16}\) |
| Causal weak-epoch counts | **0.0** |
| CSV-internal means | **0.0** |
| CSV-internal paired differences | **0.0** |

**S4 numerical implementation — PASS.**

**S4 scientific diagnostic — FAIL.**

---

## 9. Redundancy forensic analysis

### 9.1 Exact assignment enumeration

Every assignment was independently decoded for all eight reception masks using the any-two-symbol same-sensor reconstruction rule.

| Control | Assignments | Best static | Best X+ | Best Y+ |
|---|---:|---|---|---|
| AB | 2 | A-B-C | A-B-C | A-B-C |
| Duplication9 | 9 | A-B-C | A-B-C | A-C-C |
| Whole27 | 27 | A-C-B | C-A-B | A-C-B |
| Half9 | 9 | AA-BB-CC | AA-BB-CC | AA-BB-CC |
| Half216 | 216 | AA-CC-BB | CC-AA-BB | AA-CC-BB |

All recorded decoding maps and centralized-ingress byte counts match. Every reported optimum is unique within its corresponding assignment set.

### 9.2 Why half9 ties AB

The distributed half9 family restricts the first two links to AA, AB or BB and fixes CC on the third link.

All nine exact mixture utilities are:

| Assignment | Exact utility |
|---|---:|
| AA-AA-CC | .650729 |
| AA-AB-CC | .586785 |
| **AA-BB-CC** | **.669258** |
| AB-AA-CC | .570106 |
| AB-AB-CC | .535469 |
| AB-BB-CC | .524624 |
| BB-AA-CC | .661098 |
| BB-AB-CC | .533142 |
| BB-BB-CC | .586309 |

AA-BB-CC and A-B-C have identical recovered sensor masks under every possible link reception event.

The same-sensor threshold reconstruction condition explains why mixing harms performance here. For example, AB-AB-CC recovers A and B together only when both H and L arrive.

Its ordered mask-decoding vector is

\[
(0,1,0,1,0,1,6,7).
\]

When exactly one of H and L arrives, the receiver obtains one symbol from each sensor and cannot reconstruct either complete feature vector.

The best genuinely mixed half9 assignment achieves only **0.586785**.

The tie therefore reflects the exact optimum of the registered symbol-recovery model.

### 9.3 Why duplication9/aware wins in Y+

The critical comparison is:

| Assignment | X+ | Y+ | Equal mixture |
|---|---:|---:|---:|
| A-B-C | .66850644 | .67000988 | .66925816 |
| A-C-C | .66123475 | **.67641941** | .66882708 |

Duplicating chest helps in Y+ because the probability of the L-only reception event rises to 0.1475, while the probability of receiving L and C without H falls to 0.0025.

The relevant utility differences are:

\[
U(C)-U(B)=0.08066875,
\]

\[
U(A,C)-U(A,B)=0.01837124.
\]

Chest is more useful than ankle in both of these decoding contexts.

For A-C-C compared with A-B-C, the Y+ event contributions are approximately:

| Reception event | Utility contribution |
|---|---:|
| 010 | +1.1899 pp |
| 011 | −0.0158 pp |
| 110 | +0.2756 pp |
| 111 | −0.8086 pp |
| **Net** | **+0.6409 pp** |

The regime-aware controller exploits that benefit only in Y+. Its equal-mixture gain over A-B-C is **+0.3205 pp**.

Static A-C-C is slightly worse than A-B-C over the equal mixture.

### 9.4 Why whole27 and half216 beat A-B-C

The unrestricted static winner is A-C-B.

It moves chest onto the second link and ankle onto the third link while preserving all three sensors.

| Assignment | X+ | Y+ | Equal mixture |
|---|---:|---:|---:|
| A-B-C | .668506 | .670010 | .669258 |
| A-C-B | .673303 | .680724 | **.677014** |
| C-A-B | .674712 | .667291 | .671002 |

The exact static gain is

\[
0.6770135496708516-0.6692581626495215
=\boxed{0.7755\text{ pp}}.
\]

The unrestricted 216-assignment half-packet optimization selects the whole-packet equivalent AA-CC-BB.

The best genuinely mixed half216 assignment, CC-AA-AB, achieves only **0.644157**.

**The gain comes from better sensor-to-link allocation under the development utility table.** The exhaustive search provides no additional advantage from splitting packets under the registered reconstruction rule.

### 9.5 Physical feasibility qualification

The modeled costs are correct under the pilot assumptions.

| Cost | Bytes |
|---|---:|
| Sensor packet payload | 416 |
| Half-symbol payload | 208 |
| Header per frame | 8 |
| Total transmitted per epoch | 1,272 |
| Expected received per epoch | 763.2 |
| Additional centralized ingress for three sensors | 1,272 |
| Centralized total | 2,544 |

The distributed half9 comparison assumes A and B can supply symbols to both H and L.

A-C-C and A-C-B additionally require access to chest data on alternative links. Their feasibility depends on the actual source-sharing architecture. Their numerical advantages are valid conditional upper bounds.

The distributed comparison alone already defeats the causal scheduler, so this qualification does not change the rejection.

---

## 10. S5 — Leave-one-evaluation-subject-out robustness

The policy remained frozen, and the feasible comparator was reoptimized separately after each omission.

| Omitted subject | Best half9 | Exact advantage | Paired mean | 95% paired CI |
|---|---|---:|---:|---|
| 105 | AA-AA-CC | −0.5655 pp | −0.5775 pp | [−0.5975, −0.5575] |
| 106 | AA-BB-CC | −0.3066 pp | −0.3064 pp | [−0.3133, −0.2995] |
| 107 | AA-BB-CC | −0.4248 pp | −0.4212 pp | [−0.4316, −0.4108] |
| 108 | AA-BB-CC | −0.3656 pp | −0.3649 pp | [−0.3729, −0.3568] |

All four leave-one-out results remain negative.

| LOESO verification | `max_abs_diff` |
|---|---:|
| Exact gains, paired means and intervals | \(1.1102230246251565\times10^{-16}\) |
| Retention ratio | \(1.3145040611561853\times10^{-12}\) |

The retention discrepancy occurs when omitting subject 107, where the oracle gain is only \(8.4727\times10^{-5}\). Division by this small quantity amplifies negligible floating-point differences. The independently reproduced retention remains approximately −50.13755.

The trace-level confidence intervals measure synthetic-channel variability. They do not establish population-level uncertainty over human subjects.

**S5 diagnostic outcome — FAIL.**

---

## 11. Resource and governance audit

### 11.1 Pilot resource accounting

I independently recomputed every ledger increment using the recorded maximum of CPU and wall time plus its reserve.

| Resource | Verified amount |
|---|---:|
| Recorded process CPU time | 57.80590247 s |
| Cumulative charge through main stages | 63.56226126 s |
| Final cumulative charge including reserves | **68.59727078 s** |
| Authorized ceiling | 900 s |
| Maximum cumulative charge plus next projection | 218.44146313 s |
| Budget utilization | 7.62% |
| GPU-min | **0.0** |

All 29 cumulative ledger entries reconcile exactly.

Both startup and final threadpool records contain:

- NumPy OpenBLAS — one thread.
- SciPy OpenBLAS — one thread.
- OpenMP — one thread.

The independent diagnostic runtime also reported these three pools at one thread each.

### 11.2 Independent audit resources

The separately bounded raw-data and alternative-model forensic process consumed **114.027335195 CPU-seconds** according to its final in-process measurement.

The artifact arithmetic and trace reconciliation were performed separately from this bounded forensic process.

No GPU was exposed or used.

### 11.3 Locked holdouts

**Confirmed audit access — 0/18.**

The pilot source restricts its dataset processing to the nine manifest-listed public PAMAP2 Protocol subjects. The manifest records zero locked overlap, and the pilot summary records zero locked holdouts opened.

I did not locate, enumerate, inspect or score any locked confirmation dataset.

An absolute historical filesystem-access guarantee beyond the supplied pilot evidence would require independent system-level access logs. No evidence of prohibited access appears in the audited artifacts.

### 11.4 Procedural qualification

The original review specifies immediate `KILL_STOP` at a failed mandatory gate.

The pilot correctly preserved the official S2 scientific stop and explicitly classified the later computations as `POST_KILL_DIAGNOSTIC_ONLY`.

Its implementation nevertheless continued into RF, S3, S4 and S5 diagnostic computations after the stop. The supplied review alone does not establish a separate authorization for that continuation.

I therefore distinguish the correct scientific verdict from this procedural qualification. None of those later results can upgrade the official outcome.

The new audit experiment is separately labeled `AUDIT_FORENSIC_DIAGNOSTIC` under the present explicit instruction.

---

## 12. Law 23 — Precise evidence-backed formulation

### Law 23 — Conditional redundancy governs reliability-routing reversal

Let \(A,B,C\) denote three sensor sources, and let \(H,L,C_{\rm link}\) denote binary packet-reception indicators.

Define the utility differences

\[
d_0=U(A)-U(B),
\]

\[
d_1=U(A,C)-U(B,C).
\]

Assume a fixed mask-conditioned receiver, equal transmission budgets and a reception law independent of the chosen sensor permutation.

The expected utility advantage of assigning A to H and B to L over swapping them is exactly

\[
\boxed{
\Delta
=d_0[P(100)-P(010)]
+d_1[P(101)-P(011)].
}
\]

Writing

\[
\delta=P(H)-P(L),\qquad
q=P(101)-P(011),
\]

gives the general identity

\[
\boxed{\Delta=\delta d_0-(d_0-d_1)q.}
\]

Under the registered marginals, \(\delta=0.10\).

### 12.1 Exact reversal condition

When \(d_0>d_1>0\),

\[
\boxed{
\Delta<0
\iff
q>\frac{0.10d_0}{d_0-d_1}.
}
\]

Thus a weaker standalone expert can benefit from the more reliable link when conditional redundancy is sufficiently strong and reception dependence crosses the utility-specific threshold.

### 12.2 Nonnegative-correlation boundary

For the registered marginals

\[
P(H)=0.70,\quad P(L)=0.60,\quad P(C)=0.50,
\]

nonnegative pairwise reception dependence implies

\[
P(HC)\leq0.50,\qquad P(LC)\geq0.30.
\]

Therefore,

\[
q\leq0.20.
\]

For \(d_0>d_1>0\),

\[
\Delta\geq-0.10d_0+0.20d_1.
\]

A strict reversal requires

\[
\boxed{\frac{d_1}{d_0}<0.5}.
\]

A reversal of at least 0.5 percentage points requires

\[
\boxed{0.10d_0-0.20d_1\geq0.005}.
\]

These are necessary conditions under the stated channel assumptions.

### 12.3 The stricter registered Y+ boundary

The actual Y+ distribution has \(q=0.19\). Consequently,

\[
\Delta_{Y+}=-0.09d_0+0.19d_1.
\]

The exact condition for its required negative margin is

\[
\boxed{0.09d_0-0.19d_1\geq0.005}.
\]

This condition is stricter than the generic \(q\leq0.20\) necessary boundary.

The positive X+ margin independently requires

\[
0.10d_0\geq0.005.
\]

### 12.4 Stronger impossibility result for the observed development utilities

For the frozen development order,

\[
\Delta(q)=0.006657203+0.015825715q.
\]

The direction of dependence has changed because \(d_1>d_0\).

Even allowing arbitrary dependence under the fixed marginals, the Fréchet bounds give

\[
P(HC)\geq0.20,\qquad P(LC)\leq0.50,
\]

and therefore

\[
q\geq-0.30.
\]

It follows that

\[
\Delta(q)
\geq0.006657203-0.30(0.015825715)
\approx0.00190949>0.
\]

**For the measured frozen development utility table, no admissible reception coupling with those three marginals can reverse the preferred A/B routing.**

This conclusion is stronger than failure on the four registered synthetic distributions. It is conditional on the observed utility table and the fixed marginal probabilities.

### 12.5 Empirical boundaries of Law 23

The audit supports the following conclusions.

- The analytical routing counterexample is mathematically valid.
- Strong conditional redundancy is necessary for the intended positive-correlation reversal.
- The frozen wearable-sensor ordering fails to transfer from discovery to development.
- None of the 18 tested full-LOSO model-permutation combinations satisfies both aggregate conditions.
- Individual subjects can exhibit the phenomenon even when the aggregate fails.
- Equal-budget routing and redundancy controls eliminate the proposed causal advantage in this pilot.
- Classical expected-utility scheduling is sufficient to express the tested routing rule.

The evidence does not establish universal impossibility across all wearable-sensor representations, classifiers or wireless environments. It also provides no demonstrated neural-scheduler novelty.

---

## 13. Final disposition

| Decision | Adjudication |
|---|---|
| Preserve analytical Law 23 | **YES** |
| Preserve pilot numerical results | **YES** |
| Preserve official S2 scientific rejection | **YES** |
| Promote retrospective permutations | **NO** |
| Advance Blind-4 to confirmation | **NO** |
| Claim general neural routing superiority | **NO** |
| Open locked confirmation holdouts | **NO — 0/18** |

**Final verdict — `UPHOLD KILL_STOP-SCIENTIFIC at S2`.**

The decisive finding is that the conditional redundancy required for reliability-routing reversal does not survive the registered cross-subject evaluation. Independent raw-data reconstruction, exact channel analysis, exhaustive control enumeration, causal replay and eight-subject alternative-model diagnostics all support that adjudication.

The mathematical boundary remains scientifically useful as **Law 23**. The proposed empirical research direction should close under its existing contract.