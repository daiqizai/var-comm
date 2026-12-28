# R2-AUDIT — Independent Phase-5 Scientific Audit

**Audit verdict: Numerical verification PASS. Scientific verdicts upheld. One material explanatory correction identified in R2-P2.**

I independently executed Python calculations against the raw CSVs, timing samples, cached features, candidate logs and experimental scripts. I used `summary.json` and `REPORT.md` as comparison targets, without using their reported aggregate values as calculation inputs.

**No files were modified. No holdout data was opened. No experiments were relaunched.**

## 1. Executive summary

| Experiment | Raw evidence checked | Numerical audit | Scientific verdict |
|---|---:|---|---|
| R2-P1 | 1,780 sweep points, 34,029 per-unit rows | PASS | **MIXED** |
| R2-P2 | 108,000 rows, 2,000 utterances | PASS with explanatory correction | **KILL** |
| R2-P3 | 8,064 rows, 11,904 fidelity records, raw GPU timings | PASS | **KILL** |
| R2-P4 | 7,200 rows, 61,440 candidates, 28,800 selection records | PASS | **KILL** |

### Quantitative discrepancy summary

The following maxima cover independently recomputed numerical tables and associated statistics. Report differences use the displayed units. JSON differences use the stored numerical units.

| Experiment | `max_abs_diff` vs `summary.json` | `max_abs_diff` vs `REPORT.md` | Assessment |
|---|---:|---:|---|
| R2-P1 | 5.55 × 10⁻¹⁷ | 4.82 × 10⁻⁸ | Normal rounding |
| R2-P2 | 1.55 × 10⁻¹⁴ | 5.00 × 10⁻⁵ pp | Normal rounding |
| R2-P3 | 1.14 × 10⁻¹³ | 4.98 × 10⁻⁶ pp | Normal rounding |
| R2-P4 | 1.78 × 10⁻¹⁵ | 4.99 × 10⁻⁵ pp | Normal rounding |

P3's separately checked time/waste columns differ by at most 0.00005 displayed units. P4's raw distortion and content-score tables differ by at most 4.95 × 10⁻⁷.

**No consequential numerical transcription error or incorrect scientific gate verdict was found.**

---

# 2. R2-P1 — Interface phase transition

**Verdict: MIXED, independently reproduced.**

### Part A — Exact one-symbol crossovers

I independently calculated the binary entropy, channel mutual information and constrained binary Bayes risk.

With \(h_2\) denoting binary entropy,

\[
C_S=1-\frac{h_2(0.05)+h_2(0.15)}2
=0.5518813690838217.
\]

For the hard channel,

\[
D_H(p,\delta)=p\epsilon+(1-2p)\max(p\epsilon-\delta,0).
\]

At \(p=0.2\), the soft-channel solution is

\[
D_S(0.2,\delta)=\frac{16}{145}
-\frac5{29}\min(\delta,0.06).
\]

Solving the crossover equations independently produced the following results.

| Matching | Recomputed \(p^*\) | Recomputed \(\delta^*\) | CSV agreement |
|---|---:|---:|---|
| Capacity | 0.104507419945441 | 0.072329936488628 | PASS |
| Actual MI | 0.039802304494833 | 0.089447815881375 | PASS |

- Maximum crossover difference from stored roots was approximately **1.02 × 10⁻¹³**.
- Maximum independently calculated Part A distortion difference was **4.07 × 10⁻¹⁴**, including charged-tag controls.
- The original experiment specification's `0.551880...` capacity prefix is inaccurate. `REPORT.md` correctly identifies and corrects it.

I also independently solved the decoder optimization using a dual LP formulation for the remaining sweep points.

| Verification | Maximum absolute difference |
|---|---:|
| Hard distortion | 5.34 × 10⁻¹⁶ |
| Soft distortion | 5.97 × 10⁻¹⁶ |
| Hard MI | 2.66 × 10⁻¹⁵ |
| Soft MI | 3.55 × 10⁻¹⁵ |

### Parts B and C — Reversal counts

Recomputed directly from `D_H − D_S`, using the registered \(10^{-9}\) tie tolerance.

| Part | Matching rule | Reversals | Hard wins |
|---|---|---:|---:|
| B | Capacity | **6/15** | 80/120 |
| B | Actual MI | **9/15** | 79/120 |
| B | Same-map MI | **8/15** | 54/120 |
| B | Maximum MI budget | **8/15** | 49/120 |
| B | Maximum MI attaining | **1/15** | 13/120 |
| C | Capacity | **2/6** | 9/48 |
| C | Actual MI | **5/6** | 33/48 |

All counts and reported winner sequences match.

The maximum-MI-budget distortion optimizer underspends its MI budget in **96/120** cases, with maximum shortfall **0.0698037134 bits**. This confirms the importance of distinguishing budget matching from actual delivered-MI matching.

### Part D — Empirical source distributions

Reconstructed all 16-state distributions from the document records and verified binary state encoding.

| Dataset | Documents | F1 | F2 | F3 | F4 |
|---|---:|---:|---:|---:|---:|
| CORD-V2-VAL100 | 100 | 47 | 16 | 14 | 26 |
| CORD ≤2 items | 73 | 29 | 4 | 7 | 18 |
| CORD >2 items | 27 | 18 | 12 | 7 | 8 |
| FUNSD-TR149 | 149 | 19 | 52 | 50 | 49 |

All counts match. FUNSD thresholded attributes also match their underlying token-count columns.

### Independent paired bootstrap

I reproduced all 4,000 seeded document draws and independently calculated the percentile intervals from the 32,000 recorded bootstrap rows.

The original CSV contains only 16 of the 24 requested intervals. I reconstructed the eight missing intervals in memory using the saved document resample counts, recovered encoder pools, independent MI calibration and constrained decoder optimization.

Values below are \(\Delta=D_H-D_S\), with 95% CIs.

| Dataset | Encoder | δ | Capacity Δ [95% CI] | Actual MI Δ [95% CI] |
|---|---|---:|---|---|
| CORD | Identity | 0 | .044003 [.031825, .050913] | .052324 [.041336, .058140] |
| CORD | Identity | .1 | .028179 [.014969, .037673] | .036260 [.024116, .044509] |
| CORD | Identity | 1† | .017689 [.005179, .029625] | .024164 [.012225, .035494] |
| CORD | Optimized | 0 | .031532 [.018670, .038545] | .028057 [.018773, .035585] |
| CORD | Optimized | .1† | .018644 [.007096, .029641] | .010280 [.002287, .020555] |
| CORD | Optimized | 1 | .014579 [.005037, .026242] | **−.003533 [−.009120, .007545]** |
| FUNSD | Identity | 0 | .039954 [.030583, .047239] | .047779 [.039528, .053941] |
| FUNSD | Identity | .1 | .028598 [.018521, .037367] | .036034 [.026773, .043901] |
| FUNSD | Identity | 1† | .021080 [.010783, .032015] | .027543 [.017720, .038178] |
| FUNSD | Optimized | 0 | .029689 [.021180, .037285] | .035913 [.020588, .044522] |
| FUNSD | Optimized | .1† | .024890 [.014213, .031449] | .022616 [.008986, .029612] |
| FUNSD | Optimized | 1 | .018772 [.010979, .026882] | **−.000625 [−.008999, .007438]** |

† Independently reconstructed during this audit. These intervals were absent from the original artifacts and cannot be compared against their JSON values.

At optimized actual MI and δ=1, Hard wins **1,296/2,000** CORD draws and **1,119/2,000** FUNSD draws.

### P1 findings

- Both empirical MI reversals reproduce, but both endpoint CIs include zero.
- The additional reconstructed optimized δ=.1 intervals favor Soft on both datasets.
- Four-symbol encoder optimization remains conditional on finite candidate pools. The bootstrap omits uncertainty from discovering those pools.
- No rounding typo was found in the checked P1 report tables.
- The dev input allowlist and access receipt contain only CORD validation and FUNSD training files, with **zero recorded holdout opens**.

---

# 3. R2-P2 — Set-valued codebooks

**Verdict: KILL, independently reproduced.**

### Dataset and split integrity

| Check | Recomputed result |
|---|---:|
| CSV rows | 108,000 |
| Unique utterances | 2,000 |
| Unique speakers | 4 |
| Utterances per speaker | 500 |
| Experimental conditions | 54 |
| Top-2 eligible utterances | 1,629 |
| `theo` rows | **0** |
| `yweweler` rows | **0** |
| Receiver accuracy | 63.25% |
| Sender accuracy | 68.75% |

All 54 conditions contain exactly the expected 2,000 filenames. I reconstructed all four LOSO training partitions and verified their 12 split hashes. Each partition contains 900 classifier-training, 300 geometry and 300 calibration utterances.

### Conditional top-2 ambiguity

All entries are percentages, calculated directly from nonblank `amb_top2` values.

| Method | Genie I | Genie II | Genie iid | Imperfect I | Imperfect II | Imperfect iid |
|---|---:|---:|---:|---:|---:|---:|
| MDS-Rand | 8.4919 | 25.0000 | 18.8689 | 19.8077 | 34.4843 | 28.9365 |
| MDS-Opt | 4.3994 | 25.0000 | 15.7996 | 17.0350 | 34.4843 | 26.8570 |
| UEP-Opt | 16.2983 | 31.4917 | 24.7238 | 26.0487 | 39.5795 | 33.6172 |
| UEP-Marg | 12.9118 | 30.0798 | 22.1839 | 25.0460 | 39.6102 | 32.8653 |
| SemCode-Dupl | 2.8852 | 25.9362 | 14.6716 | 16.1449 | 35.7888 | 26.1971 |
| SemCode-Unrestricted-I | 4.2357 | 25.9669 | 15.6845 | 17.2703 | 35.7428 | 27.0411 |
| GeomPerm-Control | 13.7497 | 30.3560 | 23.3333 | 24.9274 | 39.3094 | 33.2382 |

### Regime gaps and speaker robustness

Positive Regime I gaps favor SemCode. Positive Regime II gaps favor MDS.

| Speaker | Eligible n | I gap (pp) | II gap (pp) | Both positive |
|---|---:|---:|---:|---|
| george | 394 | +1.2267 | 0.0000 | No |
| jackson | 432 | +2.6235 | +0.2894 | **Yes** |
| lucas | 378 | −0.3086 | +0.7937 | No |
| nicolas | 425 | −2.9020 | +2.7059 | No |

**Exactly 1/4 speakers passed both signs.**

Independently reproduced paired utterance bootstrap estimates follow.

| Sender | I gap [95% CI], pp | II gap [95% CI], pp |
|---|---|---|
| Genie | +0.1637 [−0.3160, +0.6211] | +0.9669 [+0.7321, +1.2386] |
| Imperfect | −0.2353 [−0.7197, +0.2747] | +1.2584 [+0.9780, +1.5540] |

### Exact four-class witness

I exhaustively enumerated all \(8^4=4,096\) binary three-packet mappings. For two words sharing \(k\) coordinates, the collision probabilities are

\[
P_I=\frac{k+\binom{k}{2}}6,\quad
P_{II}=\frac{1+\binom{k}{2}}4,\quad
P_{\mathrm{iid}}=\frac{2^k}{8}.
\]

| Codebook | I | II | iid |
|---|---:|---:|---:|
| AAA | 16.00% | 37.00% | 26.50% |
| ABC | **16.6667%** | **25.00%** | 25.00% |
| AAB | **11.00%** | **29.00%** | 20.75% |
| Optimum | 11.00% | 25.00% | 20.75% |

The exact witness passes. The 16.67% reference represents the rounded fraction \(1/6\).

### Important correction — Nicolas failure attribution

The saved Nicolas codebook does contain both complete-word merges.

| Digit pair | Words | Eligible observed pairs |
|---|---|---:|
| 0/5 | `222` / `222` | **0** |
| 4/9 | `010` / `010` | **0** |
| 7/8 | `333` / `332` | **41** |
| 3/9 | `011` / `010` | **5** |

I cross-checked the stored fold codebooks against the per-utterance collision signatures across methods and regimes. These signatures uniquely identify the covered top-2 pairs for all 1,629 eligible utterances.

**Neither full-word merge directly caused the observed Nicolas loss.** The principal damaging collisions involved 7/8 and 3/9, whose words share two coordinates.

The raw Nicolas Regime I collision counts give

\[
P_{\mathrm{MDS}}=\frac{142}{6(425)}=5.568627\%,
\]

\[
P_{\mathrm{Sem}}=\frac{78+3(46)}{6(425)}
=8.470588\%.
\]

Their difference is **−2.901961 pp**.

The report's codebook description is accurate. Attributing the measured loss to the two complete-word merges would be misleading.

### Additional P2 caveats

- The geometry-permutation removal ratio of **5,811.875%** reproduces. Its denominator is a very small, statistically uncertain gain.
- Cross-speaker conformal calibration met coverage in **0/54** cells at both risk levels.
- Target-speaker calibration met coverage in **54/54** cells at 95% and **44/54** at 90%. It requires labeled target-speaker examples.
- Imperfect-sender ambiguity alone can conceal incompatible truth labels. Failure probability is an important complementary metric.

Gates G1 and G4 pass. G2, G3 and G5 fail.

---

# 4. R2-P3 — Speculative execution trees

**Verdict: KILL, independently reproduced.**

### Real A800 measured latency

I recalculated medians and percentiles from all 100 `samples_ns` values per operation.

| Branch batch B | Median ms | P90 ms | Cost ratio |
|---:|---:|---:|---:|
| 1 | 25.8531005 | 26.7477600 | 1.000000000 |
| 2 | 37.0454260 | 37.1632388 | 1.432920048 |
| 3 | 50.7515695 | 50.8620600 | 1.963074777 |
| 4 | 62.6923440 | 62.8926359 | 2.424944892 |

The timing profile identifies an NVIDIA A800-SXM4-80GB. Both the timing-profile and score-cache SHA-256 hashes match the recorded receipts.

The resulting deadline is **351.4812365 ms**.

### Episode integrity

- Exactly **48 unique episodes**, numbered 0–47.
- Every one of the 168 experimental cells contains all 48 episodes exactly once.
- Profile seeds, fidelity-cache IDs, trajectory-cache seed metadata and per-unit IDs agree.
- **Zero confirmation seeds** were present.

The earlier master plan contains inconsistent 48/64/200 seed-range specifications. The execution-specific prompt and current status designate 48 development episodes. The observed run complies with that instruction.

### Policy results at forecast accuracy 0.85

Each cell gives **early / late**, in percent. I independently recomputed the CSV means and replayed policies against the endpoint fidelity cache.

#### Sequential costs

| Policy | Uniform completion | Uniform DINO | Skewed completion | Skewed DINO |
|---|---:|---:|---:|---:|
| Wait-and-Generate | 0 / 0 | 93.6711 / 51.6089 | 0 / 0 | 93.8830 / 52.6763 |
| Wide-Fixed | 25 / 0 | 99.0449 / 89.1635 | 32.5 / 0 | 99.3515 / 90.7174 |
| Deep-Fixed | 25 / 25 | 95.2800 / 72.9308 | 40 / 40 | 96.4572 / 80.3044 |
| Best-Static-Anytime | 25 / 0 | 99.4959 / 90.5554 | 27.5 / 0 | 99.5767 / 91.0865 |
| Action-Indep-Precomp | 0 / 0 | 79.1918 / 53.1827 | 0 / 0 | 78.9559 / 53.9216 |
| Single-Path-Late-Correct | 25 / 25 | 95.2800 / 65.3890 | 40 / 40 | 96.4572 / 72.7626 |
| Adaptive-DP-Tree | 25 / 0 | 99.4959 / 90.5554 | 27.5 / 0 | 99.5767 / 91.0865 |

#### Measured A800 costs

| Policy | Uniform completion | Uniform DINO | Skewed completion | Skewed DINO |
|---|---:|---:|---:|---:|
| Wait-and-Generate | 0 / 0 | 93.6711 / 51.6089 | 0 / 0 | 93.8830 / 52.6763 |
| Wide-Fixed | 75 / 0 | 99.8281 / 95.5151 | 82.5 / 0 | 99.8848 / 96.4350 |
| Deep-Fixed | 25 / 25 | 95.2800 / 72.9308 | 40 / 40 | 96.4572 / 80.3044 |
| Best-Static-Anytime | 75 / 0 | 99.9661 / 97.2630 | 78.75 / 0 | 99.9158 / 97.5004 |
| Action-Indep-Precomp | 0 / 0 | 79.1918 / 53.1827 | 0 / 0 | 78.9559 / 53.9216 |
| Single-Path-Late-Correct | 25 / 25 | 95.2800 / 65.3890 | 40 / 40 | 96.4572 / 72.7626 |
| Adaptive-DP-Tree | 75 / 0 | 99.9606 / 97.1523 | 75.75 / 0 | 99.9568 / 97.5161 |

Across all forecast accuracies and policies, the independent fidelity-cache replay matched per-unit completion and DINO values within **2.22 × 10⁻¹⁶**.

### Critical paired contrasts

| Measured-cost contrast | Recomputed gap (pp) | Paired 95% CI (pp) |
|---|---:|---:|
| Uniform late Deep − Wide | **−22.584255** | [−23.681675, −21.474513] |
| Skewed late Deep − Wide | −16.130614 | [−16.997948, −15.228966] |
| Uniform adaptive − static | **−0.058120** | [−0.114325, −0.005263] |
| Skewed adaptive − static | **+0.028344** | [+0.010307, +0.047157] |

The positive skewed gain is statistically distinguishable from zero under the recorded bootstrap, yet far below the registered 5 pp requirement.

### Independent completion-only DP

I implemented a separate memoized Bellman recursion over elapsed time, four branch depths, feasible nonpreemptible batches and remaining arrival possibilities.

| Cost | Prior | Static | Adaptive .75 | Adaptive .85 | Adaptive 1.0 |
|---|---|---:|---:|---:|---:|
| Sequential | Uniform | 37.500% | 37.500% | 37.500% | 37.500% |
| Sequential | Skewed | 52.500% | 52.500% | 52.500% | 52.500% |
| Measured | Uniform | **50.000%** | 56.250% | **58.750%** | **62.500%** |
| Measured | Skewed | **65.000%** | 69.375% | **71.625%** | **75.000%** |

The independent recursion visited 1,871 sequential and 35,973 measured-cost states. Maximum discrepancy from stored optima was **1.11 × 10⁻¹⁶**.

### Episode 43 failure

The minimum late-regime measured-cost uniform-prior Deep-minus-Wide DINO difference occurred at episode **43**.

| Policy | DINO |
|---|---:|
| Deep-Fixed | 66.619680% |
| Wide-Fixed | 96.676528% |
| Difference | **−30.056848 pp** |

### P3 caveats

- The hardware timings are measured. The policy comparisons use deterministic median-latency replay, which excludes service-time variation and live scheduling overhead.
- Completion-only gains do not transfer to the registered continuous-fidelity objective.
- Measured static DINO already exceeds 98.6% under both priors. A further five-point absolute gain is mathematically unavailable.
- The 1,070 phase-boundary rows show maximum adaptive gains of only **0.5891474 pp** and **0.6093749 pp**.

Only the analytical witness gate survives.

---

# 5. R2-P4 — Sketch overfitting

**Verdict: KILL, independently reproduced.**

### Split and raw-record verification

I independently reconstructed the seed-42 permutation from the cached development metadata.

| Check | Result |
|---|---:|
| Total FUNSD training documents | 149 |
| Fit documents | 89 |
| Development documents | 60 |
| Fit/dev overlap | **0** |
| Development targets | 240 |
| Candidate patches | 61,440 |
| Fallback records | 240 |
| Document-level CSV rows | 7,200 |

All candidate source documents belong to the fit partition. All fallback regions belong to the corresponding development document.

I recomputed candidate distortion, NER equality and bigram Dice from cached features and annotations.

| Independent verification | Maximum difference |
|---|---:|
| Candidate distortion | 5.11 × 10⁻¹⁵ |
| NER equality | 0 |
| Bigram Dice | 0 |
| Reconstructed document-level metrics | 1.55 × 10⁻¹⁵ |

### K=1 → 256, receiver-ranked

Oracle distortion falls from **0.435611 to 0.201610** at every rate.

| Bits | Naive D, K=1 | Naive D, K=256 | Relative change | Harmful acceptance, K=1 → 256 | Change |
|---:|---:|---:|---:|---:|---:|
| 32 | .471986 | .346960 | **−26.4894%** | 6.6667% → 20.0000% | **+13.3333 pp** |
| 64 | .459837 | .306232 | −33.4042% | 4.5833% → 11.2500% | +6.6667 pp |
| 128 | .443968 | .272355 | −38.6543% | 3.3333% → 7.0833% | +3.7500 pp |
| 256 | .445006 | .253223 | −43.0966% | 0.8333% → 7.0833% | +6.2500 pp |

For the primary 32-bit comparison, independently reproduced paired document intervals are

- Relative distortion change **−26.4894%**, CI [−32.1705%, −20.2330%].
- Harmful acceptance change **+13.3333 pp**, CI [+7.5000, +19.5833].

At 32 bits, helpful decisions increase from **48 to 175**, while harmful decisions increase from **16 to 48**. The additional helpful decisions more than compensate for the harmful ones.

All three sketch methods achieve their minimum observed distortion at **K=256**, at every rate and in both candidate orders.

### Equal-bit communication comparison, K=256

| Bits | MultAware D | Direct D | Relative excess [95% CI] |
|---:|---:|---:|---:|
| 32 | .347301 | .218980 | **+58.5999%** [50.0738, 68.2856] |
| 64 | .306232 | .210096 | **+45.7580%** [38.3158, 54.7264] |
| 128 | .279655 | .205682 | **+35.9649%** [29.7835, 42.3413] |
| 256 | .253223 | .203836 | **+24.2290%** [20.0335, 28.8465] |

### Independent content metrics

| Bits | MultAware NER | Direct NER | MultAware Dice | Direct Dice |
|---:|---:|---:|---:|---:|
| 32 | .512500 | .541667 | .070283 | .102140 |
| 64 | .462500 | .541667 | .070135 | .115302 |
| 128 | .533333 | .554167 | .087793 | .120474 |
| 256 | .545833 | .595833 | .085981 | .126435 |

All four paired Bigram Dice differences have confidence intervals entirely below zero. NER point estimates also favor direct coding at all four rates.

### Exact bit accounting

I independently reconstructed the Gaussian sketch quantizers and direct PCA-PQ encoders from the fit-only feature bank, packed their messages, decoded them and replayed selection.

| Budget | Sketch | Split allocation | Direct PQ | Retained PCs | Actual bytes |
|---:|---|---|---|---:|---:|
| 32 | 32 × 1 bit | 16 + 16 | 4 × 8 bits | 128 | 4 |
| 64 | 64 × 1 bit | 32 + 32 | 8 × 8 bits | 64 | 8 |
| 128 | 128 × 1 bit | 64 + 64 | 16 × 8 bits | 128 | 16 |
| 256 | 256 × 1 bit | 128 + 128 | 32 × 8 bits | 64 | 32 |

**All 38,400 reconstructed sketch/direct selections matched the saved decisions exactly.**

No transmitted target norm, per-target scale, candidate index, label, text or receiver-private fallback was required.

The accounting is valid for the stated **incremental repair-message model**. It assumes receiver access to region geometry, masked context, degraded target evidence and the public donor library. Delivery of those inputs is outside the reported bit budgets.

### Failure-case verification

| Case | Fallback D | Selected D | Bigram Dice change | Verified decision |
|---|---:|---:|---|---|
| Doc 99, target 1585, 32 bits | .243446 | .547164 | .108108 → .095238 | Rank 230, form 28 |
| Doc 60, target 961, 256 bits | .067653 | .148531 | .761905 → .111111 | Rank 85, form 95 |

Both are the largest harmful Naive changes at their respective rates.

- For Doc 99, no candidate improved the fallback. Direct also failed, choosing rank 142 from form 139 with D=.449169. SplitVal retained the fallback.
- For Doc 60, Direct, SplitVal and Oracle retained the fallback. Naive and MultAware preserved the question tag despite substantial content degradation.

### P4 synthetic and methodological findings

I reproduced all 15 exact binomial probabilities and repeated the seeded 200,000-pool simulations for each sketch dimension. All simulation hit counts matched.

A methodological qualification concerns `MultAware`. It is a fit-calibrated distortion-minimizing threshold procedure. It supplies no formal family-wise false-acceptance guarantee. At 64 and 256 bits its full-pool threshold is zero, so its decisions coincide with Naive.

The execution-specific prompt permits calibrated Gaussian sketches. The earlier master plan describes a more restrictive correction and sketch family. This distinction should remain documented.

---

# 6. Global holdout integrity

| Locked holdout | Independently inspected evidence | Finding |
|---|---|---|
| CORD-V2-TEST100 | P1 dev allowlist, access receipt, dataset identity | **0 recorded opens** |
| FUNSD-TE50 | P1 receipt, P4 input guard, extraction receipt and Linux inotify records | **0 recorded opens** |
| FSDD-HOLD-2SPK | Complete filename enumeration, speaker counts, manifest guard, LOSO hashes | **0 rows, 0 recorded WAV/manifest opens** |
| R2-P3 confirmation seeds | Per-unit CSV, fidelity CSV, profile, trajectory metadata | **0 confirmation episodes** |

P4's extraction receipt records exactly one `train.parquet` open. The P1 and P4 FUNSD training-file hashes agree. P2's development artifact and script hashes verify. No confirmation-output directories were found in P1–P3.

**Holdout integrity verdict: PASS within the audited Phase-4 executions.** All available evidence supports untouched locked holdouts. The artifacts cannot establish an absolute machine-wide historical guarantee covering unrelated processes or activity outside the recorded monitoring windows.

---

# 7. Final discrepancy register

| Severity | Finding | Impact |
|---|---|---|
| **Material** | Nicolas's complete-word merges had zero observed eligible pairs. Actual damaging two-coordinate collisions involved 7/8 and 3/9. | Correct the failure explanation. Numerical verdict unchanged. |
| Moderate | P1 originally saved 16 of the 24 bootstrap intervals requested in this audit. | Eight additional intervals independently reconstructed above. |
| Moderate | P1 optimized intervals condition on discovered encoder pools. | Limits generalization of the empirical crossover. |
| Moderate | P3 master-plan seed ranges differ from the execution-specific instruction. | Documentation inconsistency. No contamination detected. |
| Moderate | P3 policy comparisons use median-cost replay. | Limits claims about live deadline reliability. |
| Moderate | P4 budgets assume substantial pre-existing receiver information. | Limits claims about total communication cost. |
| Minor | P1 original specification understated the soft-channel capacity prefix. | Already corrected in the experimental report. |
| Minor | P2 permutation-removal percentage has a nearly zero denominator. | Large percentage is statistically unstable. |

## Final recommendation

**Accept the four Phase-4 numerical results as reproducible development evidence.**

- **R2-P1:** retain as a mixed, exploratory finding.
- **R2-P2:** uphold KILL and correct the Nicolas failure interpretation.
- **R2-P3:** uphold KILL.
- **R2-P4:** uphold KILL.

The audit finds no numerical basis for upgrading any of the three rejected experiments. P1's empirical evidence remains insufficient to establish a statistically reliable universal phase transition.

**Confirmation remains unexecuted. The worktree remains unchanged.**