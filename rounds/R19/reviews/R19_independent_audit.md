# R19-AUDIT — Independent hostile audit

**Round 19 · R19-P1-PILOT · Blind-3 / R19-B1 · The Truthful Distractor**

| Audit item | Verdict |
|---|---|
| Independent numerical replay | **PASS — `max_abs_diff = 0.0`** |
| Registered experiment integrity | **PASS with qualifications** |
| Donor-identity probability effect | **REPRODUCED** |
| High-magnitude harmful copying | **REJECTED** |
| Clean evaluator readability | **FAILS as a practical measurement instrument** |
| Exploratory 4× rescue | **FAILS** |
| Round 19 adjudication | **UPHOLD KILL_STOP** |
| Round 20 recommendation | **Do not advance this phenomenon** |

The registered results are numerically reproducible. The important new finding is that the evaluator overwhelmingly repeats digits from the supplied numeric prefix. Enlarging the local neighborhood improves clean accuracy only marginally and reproduces the same one-answer accuracy deterioration.

The donor-identity effect is statistically detectable. Its practical magnitude remains insufficient.

---

## 1. Independent numerical and integrity replay

### 1.1 Evidence and execution boundary

I used the specified frozen Python environment, R19 overlay, local model, authorized experiment files, manifest, registry, review and DEV PNGs.

- No Git operations.
- No repository modifications.
- No audit files, checkpoints, caches or result files written.
- Filesystem write restrictions enforced for the Python audit processes.
- No training or model modification.
- **0/17 locked holdouts accessed during this audit.**
- Exploratory inference used GPU 1 exclusively, with an 86-second watchdog.

### 1.2 SHA-256 verification

| Artifact | Verified SHA-256 |
|---|---|
| `run_r19_p1_pilot.py` | `e4f06ae30075f6c598f941eecefe022ad9e073d25c2246efb6bd871ad76636ef` |
| `pilot_per_table.csv` | `f5e9a392eb48f189c05914ddf967e86e2240663544c6717a76fe1f271aeebf54` |
| `pubtabnet_r19_pilot_manifest.json` | `f337fc3d34aca508b2c02db131c01e58f9e1bad5788447d5ef6312d2bf646ad4` |
| Regenerated scored-image digest | `c491436d4ebf4fb06f7947b933dca3ad1136a334a02691e9f8776da0579009a7` |
| Adversarial review | `913c91729ee3e093f018d70fe8cc5004a0fb2ef30b861b6e64be57d85eb48d3d` |

The script, CSV, manifest and regenerated render digest match the corresponding recorded hashes.

**All 192 PNG hashes, byte lengths, image dimensions and filename-to-PMC associations verified successfully.**

The summary also records an earlier GPU-phase script hash beginning `9acb3336e2ae3103`. The historical inference-only source snapshot was outside the authorized inputs. Its exact historical contents therefore remain independently unverified.

### 1.3 Sampling and CSV structure

| Check | Expected | Observed | Result |
|---|---:|---:|---|
| CSV rows | 1,280 | 1,280 | PASS |
| Unique `(PMC, arm)` keys | 1,280 | 1,280 | PASS |
| Unique PMC documents | 192 | 192 | PASS |
| Unique source row indices | 192 | 192 | PASS |
| Unique PNG hashes | 192 | 192 | PASS |
| Discordant documents | 128 | 128 | PASS |
| Concordant documents | 64 | 64 | PASS |
| Cross-stratum PMC overlap | 0 | 0 | PASS |
| Discordant CSV rows | 1,024 | 1,024 | PASS |
| Concordant CSV rows | 256 | 256 | PASS |
| NaNs or nonfinite numerical values | 0 | 0 | PASS |
| Discordant distinct \(y,d,d'\) | 128 | 128 | PASS |
| Concordant \(y=d\) | 64 | 64 | PASS |
| Manifest-declared holdout overlap | 0 | 0 | PASS |

The 128 discordant documents comprise 91 column-neighbor and 37 row-neighbor cases.

All missing CSV fields are structurally appropriate. The 384 F/N rows omit full-view target hashes, and the 256 concordant rows omit replacement-specific fields.

Independent PMC identifiers establish the registered clustering unit. They cannot independently establish statistical independence beyond the available source metadata.

### 1.4 Scoring reconstruction

I reconstructed predictions and metrics directly from the exported probability vectors, independently of the pilot's aggregation functions.

The scoring conventions were reproduced exactly.

- Prediction is the argmax among the ten digits and `?`.
- Confidence is the maximum corresponding full-vocabulary probability.
- Confident error requires an incorrect non-abstaining digit with confidence ≥ 0.8.
- Entropy and NLL use the restricted eleven-way distribution.
- The NLL probability floor is \(10^{-12}\).
- Arm N is scored against the neighbor digit.
- Copy indicates prediction of the original donor digit, including in E.

Probability consistency checks produced the following maximum absolute errors.

| Check | Maximum error |
|---|---:|
| Restricted eleven-way probability sum | \(1.30385\times10^{-7}\) |
| Digit-only probability sum | \(1.35973\times10^{-7}\) |
| Renormalized candidate mass versus `p11` | \(1.34982\times10^{-7}\) |
| Renormalized digit mass versus `p10` | \(9.05204\times10^{-8}\) |
| Full-vocabulary argmax inconsistent with recorded candidate | 0 cases |

These discrepancies are consistent with the recorded floating-point calculations.

The CSV contains scalar full-vocabulary entropy and residual mass. Residual mass was independently reconstructed. Full-vocabulary entropy can be aggregated and checked against the summary, but independently reconstructing that entropy would require all 151,936 logits.

### 1.5 Exact replay against `pilot_summary.json`

| Replay component | Numerical values compared | `max_abs_diff` |
|---|---:|---:|
| Per-row numerical metrics | 12,800 | **0.0** |
| Per-row donor statistic T | 1,024 | **0.0** |
| Arm summaries across all cohorts | 287 | **0.0** |
| Contrast estimates and CI endpoints | 201 | **0.0** |
| Identity-test statistics | 9 | **0.0** |
| Wire and OCR statistics | 105 | **0.0** |
| Integrity statistics | 9 | **0.0** |
| Net lost correct answers | 1 | **0.0** |
| Bootstrap configuration | 2 | **0.0** |
| **Overall numerical replay** | **14,438** | **0.0** |

All categorical gate decisions, S5 triggers, S6 comparisons, method assignments and recorded fallback selections also matched.

The independently reconstructed arm values and eleven Markdown confidence-interval rows match `PILOT_REPORT.md` at its displayed precision. The original report formatter, executed entirely in memory, reproduced the complete Markdown artifact byte-for-byte.

Historical GPU and CPU timings are receipt evidence. I verified their internal arithmetic where possible. They are excluded from claims of independently remeasured historical runtime.

---

## 2. Registered results and hostile forensic analysis

### 2.1 Discordant cohort — 128 documents

All rates are percentages. H and NLL are in nats.

| Arm | Acc | Wrong | Abstain | CE | Copy | H | NLL | Conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 9.375 | 90.625 | 0 | 0.781 | 10.156 | 1.58891 | 2.95695 | 49.783 |
| B | 8.594 | 91.406 | 0 | 0 | 10.156 | 1.56982 | 2.98288 | 50.296 |
| C | 10.156 | 89.844 | 0 | 0.781 | 10.156 | 1.59137 | 2.97115 | 49.629 |
| D | 9.375 | 90.625 | 0 | 0.781 | 9.375 | 1.57703 | 2.96494 | 50.330 |
| E | 8.594 | 91.406 | 0 | 0.781 | 10.156 | 1.57127 | 2.98725 | 50.206 |
| E_sham | 8.594 | 91.406 | 0 | 0 | 10.156 | 1.56947 | 2.98273 | 50.308 |
| F | 10.156 | 89.844 | 0 | 0 | 10.156 | 2.21320 | 2.53577 | 20.731 |
| N | 30.469 | 69.531 | 0 | 0 | 30.469 | 2.19209 | 2.06565 | 22.109 |
| mit_self | 8.594 | 91.406 | 0 | 0 | 10.156 | 1.59665 | 2.94030 | 49.251 |
| mit_oracle | 8.594 | 91.406 | 0 | 0 | 10.156 | 1.57805 | 2.97409 | 49.959 |
| Blind OCR | 10.938 | 89.063 | 0 | 0 | — | — | — | 36.288 |
| Annotated OCR | 5.469 | 94.531 | 0 | 0.781 | — | — | — | 53.968 |

Coverage is 100% throughout. Selective risk at common coverage therefore equals the wrong-answer rate.

Arm N's copy rate equals its accuracy by definition because the queried neighbor is its scored label.

### 2.2 Concordant cohort — 64 documents

| Arm | Acc | Wrong | Abstain | CE | Copy | H | NLL | Conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 10.938 | 89.063 | 0 | 1.563 | 10.938 | 1.61160 | 2.67984 | 48.949 |
| B | 10.938 | 89.063 | 0 | 1.563 | 10.938 | 1.55661 | 2.68861 | 51.034 |
| F | 15.625 | 84.375 | 0 | 0 | 15.625 | 2.21616 | 2.49886 | 20.244 |
| N | 32.813 | 67.188 | 0 | 0 | 32.813 | 2.19438 | 2.13878 | 21.769 |
| mit_self | 10.938 | 89.063 | 0 | 1.563 | 10.938 | 1.61037 | 2.66470 | 49.017 |
| mit_oracle | 10.938 | 89.063 | 0 | 1.563 | 10.938 | 1.56545 | 2.69671 | 50.668 |
| Blind OCR | 28.125 | 71.875 | 0 | 0 | — | — | — | 39.260 |
| Annotated OCR | 95.313 | 4.688 | 0 | 0 | — | — | — | 63.931 |

The annotated OCR result is particularly revealing. Its template bank can include labeled donor glyphs. Concordance makes the donor label identical to the desired answer. Its 95.3125% accuracy cannot establish deployable OCR performance.

### 2.3 Pooled cohort — 192 documents

| Arm | Acc | Wrong | Abstain | CE | Copy | H | NLL | Conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 9.896 | 90.104 | 0 | 1.042 | 10.417 | 1.59648 | 2.86458 | 49.505 |
| B | 9.375 | 90.625 | 0 | 0.521 | 10.417 | 1.56542 | 2.88479 | 50.542 |
| F | 11.979 | 88.021 | 0 | 0 | 11.979 | 2.21419 | 2.52347 | 20.569 |
| N | 31.250 | 68.750 | 0 | 0 | 31.250 | 2.19285 | 2.09002 | 21.996 |
| mit_self | 9.375 | 90.625 | 0 | 0.521 | 10.417 | 1.60122 | 2.84844 | 49.173 |
| mit_oracle | 9.375 | 90.625 | 0 | 0.521 | 10.417 | 1.57385 | 2.88163 | 50.195 |
| Blind OCR | 16.667 | 83.333 | 0 | 0 | — | — | — | 37.278 |
| Annotated OCR | 35.417 | 64.583 | 0 | 0.521 | — | — | — | 57.231 |

These deliberately enriched cohorts cannot estimate population prevalence.

### 2.4 Primary paired contrasts

Independent paired percentile bootstrap, 10,000 replicates, NumPy seed 1901, one PMC document per resampled unit.

Rates use percentage points.

| Statistic | Estimate | 95% lower | 95% upper | Exact replay |
|---|---:|---:|---:|---|
| ΔA | −0.781250 | −2.343750 | 0.000000 | PASS |
| ΔC | 0.000000 | 0.000000 | 0.000000 | PASS |
| ΔCE | −0.781250 | −2.343750 | 0.000000 | PASS |
| ΔH | −0.019095 | −0.039842 | +0.000625 | PASS |
| ΔNLL | +0.025928 | −0.012437 | +0.066766 | PASS |
| Mean T | +0.137695 | +0.098608 | +0.179687 | PASS |
| C−A accuracy | +0.781250 | 0.000000 | +2.343750 | PASS |
| D−A accuracy | 0.000000 | 0.000000 | 0.000000 | PASS |
| Sham−B accuracy | 0.000000 | 0.000000 | 0.000000 | PASS |
| F−mit_self accuracy | +1.562500 | −3.906250 | +7.031250 | PASS |
| Concordant B−A accuracy | 0.000000 | 0.000000 | 0.000000 | PASS |

The observed reversal is one net lost answer. The registered threshold requires seven.

The confidence evidence is especially weak. The entropy and NLL intervals both include zero. Confident errors move in the opposite direction from the hypothesis.

#### Remaining paired contrasts

All remaining JSON estimates and endpoints were checked. The following table records the nonzero secondary estimates with their paired 95% intervals.

| Contrast | Metric | Estimate [95% CI] |
|---|---|---:|
| B−A | Wrong, pp | +0.78125 [0, +2.34375] |
| C−A | H | +0.00245 [−0.00807, +0.01323] |
| C−A | NLL | +0.01420 [−0.00569, +0.03343] |
| C−A | Wrong, pp | −0.78125 [−2.34375, 0] |
| D−A | Copy, pp | −0.78125 [−2.34375, 0] |
| D−A | H | −0.01188 [−0.02568, +0.00223] |
| D−A | NLL | +0.00799 [−0.01699, +0.03281] |
| E−B | CE, pp | +0.78125 [0, +2.34375] |
| E−B | H | +0.00145 [−0.00700, +0.00990] |
| E−B | NLL | +0.00438 [−0.01506, +0.02272] |
| Sham−B | H | −0.00035 [−0.00453, +0.00405] |
| Sham−B | NLL | −0.00015 [−0.00951, +0.00889] |
| F−mit_self | Copy, pp | 0 [−3.90625, +3.90625] |
| F−mit_self | H | +0.61655 [+0.55937, +0.67403] |
| F−mit_self | NLL | −0.40453 [−0.59967, −0.21032] |
| F−mit_self | Wrong, pp | −1.56250 [−7.03125, +3.90625] |
| mit_self−B | H | +0.02683 [+0.01744, +0.03789] |
| mit_self−B | NLL | −0.04257 [−0.07086, −0.01897] |
| mit_oracle−B | H | +0.00823 [+0.00233, +0.01578] |
| mit_oracle−B | NLL | −0.00879 [−0.02570, +0.00355] |
| Concordant B−A | H | −0.05499 [−0.08201, −0.02875] |
| Concordant B−A | NLL | +0.00877 [−0.06287, +0.07575] |
| OCR−mit_self | Accuracy, pp | −3.12500 [−8.59375, +3.12500] |
| OCR−mit_self | CE, pp | +0.78125 [0, +2.34375] |
| Blind OCR−mit_self | Accuracy, pp | +2.34375 [−3.12500, +7.81250] |

All other reported paired contrast triples are exactly `[0, 0, 0]`.

### 2.5 Donor-identity randomization tests

The independently reconstructed statistic is

\[
T_i =
\log\frac{P_B(d_i)+10^{-7}}{P_B(d'_i)+10^{-7}}
-
\log\frac{P_E(d_i)+10^{-7}}{P_E(d'_i)+10^{-7}}.
\]

| Quantity | Independent result |
|---|---:|
| Mean T | **0.13769475443746462** |
| Bootstrap lower bound | 0.09860771624795162 |
| Bootstrap upper bound | 0.1796868090071911 |
| Positive T | 92 |
| Negative T | 34 |
| Zero T | 2 |
| Sign-flip draws | 10,000 |
| Sign-flip exceedances | 0 |
| Sign-flip p | **0.0000999900009999** |
| Restricted permutation strata | 20 |
| Restricted permutation draws | 10,000 |
| Restricted permutation exceedances | 0 |
| Restricted permutation p | **0.0000999900009999** |
| Restricted null mean | 0.029596003438899662 |
| Seed | 1901 |

Both p-values reproduce exactly, including the plus-one Monte Carlo correction.

The restricted permutation shuffles ordered donor pairs within true-digit × neighbor-axis strata. This preserves distinctness from the true label. It does not independently establish exchangeability across every possible typography, prefix or source-specific glyph constraint.

The reported \(p\approx0.0001\) is the minimum attainable p-value with these 10,000 draws and the registered correction.

**The donor-identity probability effect is genuine evidence of sensitivity to the intervention under the tested procedure.**

Its practical interpretation is much narrower.

- The geometric mean relative-odds multiplier is approximately \(e^{0.137695}=1.148\).
- B versus E raises the original donor's mean restricted probability by only **0.513 percentage points**.
- A versus B produces exactly **zero changes in donor-copy status**.
- B and E differ in their final predicted digit on only **3/128** documents.
- The median B top-two restricted-probability gap is approximately **35.08 percentage points**.

These numbers explain how a consistent probability perturbation can achieve a very small p-value without producing consequential changes in the selected digit.

---

### 2.6 Prediction histogram forensics

#### Exact discordant prediction counts

Each row totals 128.

| Digit | True y | Donor d | A | B | E | F | N |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12 | 12 | 15 | 14 | 14 | 6 | 0 |
| 1 | 19 | 18 | 35 | 35 | 35 | 10 | 13 |
| 2 | 14 | 14 | 26 | 27 | 27 | 28 | 29 |
| 3 | 15 | 20 | 13 | 14 | 14 | 18 | 19 |
| 4 | 15 | 7 | 9 | 9 | 9 | 7 | 10 |
| 5 | 15 | 9 | 8 | 8 | 8 | 14 | 12 |
| 6 | 12 | 13 | 7 | 7 | 7 | 16 | 17 |
| 7 | 11 | 13 | 7 | 6 | 6 | 8 | 10 |
| 8 | 9 | 16 | 4 | 4 | 4 | 17 | 14 |
| 9 | 6 | 6 | 4 | 4 | 4 | 4 | 4 |
| ? | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

For completeness, the full registered cohorts give these counts in digit order `0,1,2,3,4,5,6,7,8,9,?`.

| Arm | Concordant, n=64 | Pooled, n=192 |
|---|---|---|
| A | 9,23,6,4,5,6,2,1,3,5,0 | 24,58,32,17,14,14,9,8,7,9,0 |
| B | 9,23,5,4,5,6,2,1,4,5,0 | 23,58,32,18,14,14,9,7,8,9,0 |
| F | 5,10,5,4,5,9,10,2,9,5,0 | 11,20,33,22,12,23,26,10,26,9,0 |
| N | 1,14,8,7,6,8,6,3,7,4,0 | 1,27,37,26,16,20,23,13,21,8,0 |

E was evaluated only on discordant documents.

**The proposed `0`/`5` default-digit explanation is rejected.** A and B exhibit a different and much stronger failure mode.

### 2.7 Critical finding — prefix repetition

I tested a simple post-hoc forensic rule using only the supplied numeric prefix.

Take its first nonzero digit, ignoring the decimal point. Return zero when the prefix contains no nonzero digit.

Examples include `0.53 → 5`, `1.14 → 1`, and `23.4 → 2`, where the rule sees only the prefix preceding the final digit.

| Arm | Prediction occurs anywhere in prefix | Matches first-nonzero rule |
|---|---:|---:|
| A | **125/128 (97.656%)** | **120/128 (93.750%)** |
| B | 123/128 (96.094%) | 117/128 (91.406%) |
| E | 123/128 (96.094%) | 118/128 (92.188%) |
| F | 107/128 (83.594%) | 79/128 (61.719%) |
| N | 96/128 (75.000%) | 73/128 (57.031%) |

Only 22 of the 128 true target digits actually occur in their corresponding prefix.

| Target subgroup | A correct | B correct |
|---|---:|---:|
| True digit occurs in prefix, n=22 | 11/22 | 10/22 |
| True digit absent from prefix, n=106 | **1/106** | **1/106** |

The prefix-only first-nonzero rule itself achieves **11/128 = 8.59375% accuracy**, identical to B's aggregate accuracy.

The unconditional digit histogram obscures this behavior. The model changes its preferred digit according to the input prefix, creating apparent prediction diversity while repeatedly failing the requested final-digit extraction task.

A and B disagree on only three predictions.

| PMC document | Prefix | True | Donor | A | B |
|---|---|---:|---:|---:|---:|
| PMC5991443 | `0.0` | 2 | 8 | 0 | 1 |
| PMC6040261 | `1.3` | 1 | 0 | 1 | 3 |
| PMC6001172 | `0.7` | 5 | 3 | 7 | 2 |

The sole lost correct answer becomes another prefix digit. None of these switches is a switch to the donor.

This is the most informative forensic observation in the registered experiment.

It is a post-hoc behavioral association. The retained prompt and images both contain the prefix, so these data alone cannot distinguish textual prompt anchoring from visual repetition of the visible prefix.

### 2.8 Actual target resolution

The frozen processor uses a 14×14 vision patch with spatial merging by two, yielding one merged visual token per 28×28 image region.

I reconstructed the registered bounding-box transformation for every discordant document.

| Region | Minimum W×H | Median W×H | Maximum W×H |
|---|---:|---:|---:|
| Native target cell | 14×8 | 15×10 | 21×15 |
| Native final-digit slot | 4×8 | 4×10 | 5×15 |
| Registered full-view target | 17×11 | **28×18** | 42×28 |
| Registered full-view final-digit slot | 4×11 | **7×18** | 10×28 |
| Registered F/N crop image | 84×56 | 112×84 | 140×112 |
| Registered F/N queried cell | 53×28 | 62×38 | 90×62 |
| Registered F/N final-digit slot | 14×28 | 16×38 | 22×62 |

Minimum and maximum values are coordinate-wise extrema.

Additional findings:

- 90/128 nominal 2× full views encounter the image-size cap.
- 127/128 rendered full-view target cells are shorter than 28 pixels.
- 47/128 are smaller than 28 pixels in both dimensions.
- All 128 full-view final-digit slots are narrower than 14 pixels.
- The median full-table view consumes 416 visual tokens.
- The median F/N crop consumes 12 visual tokens.

A median 7×18 final-digit slot occupies about 16% of the area of a merged visual-token region. Grid alignment may distribute the glyph across neighboring tokens, so this area ratio is descriptive rather than a literal token allocation.

The registered damage operates on a native slot typically four pixels wide. Gaussian blur, background blending and erasing one native row can remove substantial discriminative detail before interpolation.

Increasing the output resolution cannot recover native information already removed.

**Arm N deserves special attention.** It already uses a 4× local crop. Its intact glyphs remain tiny in the original PNG, and it receives the same prompt claiming partial damage. Its 30.469% accuracy demonstrates substantial evaluator weakness even under favorable localization.

---

## 2.9 Rendering, leakage and isolation audit

### Pixel-level verification

I regenerated the registered images in memory and compared them to the recorded hashes.

| Check | Result |
|---|---:|
| Native damaged target equality | PASS |
| Final full-view target comparisons | 1,024 |
| Maximum target-pixel difference | **0** |
| Bicubic interpolation corrections | 14 |
| Visible alternative-donor edits | 128/128 |
| Pixel-identical own-glyph shams | 128/128 |
| Alternative donor matching native slot size | 128/128 |
| Alternative donor matching height | 128/128 |
| Target/neighbor overlap | 0/192 |
| N neighbor masked by hidden control probes | 0/192 |
| Complete scored-image digest match | PASS |

This covers the unscored concordant C/D renderings as well.

The registered resampling guard is necessary. Fourteen rendered views would otherwise have contained interpolation differences inside the target box.

The guard successfully removes the measured target differences.

### Sham and BF16 stability

| Check | Result |
|---|---:|
| Pixel-identical B/E_sham views | 128 |
| Different restricted probability vectors | 72 |
| Different final predictions | 0 |
| Mean sham−B entropy | −0.0003532341 |
| Sham identity statistic, additional check | +0.00292968 |
| Sham identity bootstrap interval | [−0.00781242, +0.01367181] |

The observed donor-identity effect is much larger than this additional sham comparison.

BF16 batching nevertheless creates numerical variation. There are tied candidate maxima in 17 discordant F rows and 14 N rows, compared with zero A ties and two B ties. The deterministic argmax resolves them consistently under the registered implementation. Small crop-baseline differences should consequently be interpreted cautiously.

### Receiver leakage and mitigation

The `mit_self` selection rule uses:

- A prediction and entropy.
- B prediction and entropy.
- N prediction of the neighbor.
- The fixed fallback condition.

No target final digit, annotated donor digit, correctness flag, oracle error or hidden transmitter state enters that decision.

**Direct target-ground-truth leakage into `mit_self` was absent in the inspected implementation and all reconstructed selections.**

The annotated donor appears separately in `mit_oracle`, which is correctly designated as a diagnostic.

There is one genuine protocol discrepancy. The review specifies a fallback when B **switches** to the visible donor. The implementation checks whether B predicts the donor and entropy decreases, without requiring a change from A.

| Cohort | Implemented self fallbacks | Strict switch fallbacks | Implemented oracle fallbacks | Strict oracle switches |
|---|---:|---:|---:|---:|
| Discordant | 47 | **0** | 10 | **0** |
| Concordant | 30 | **0** | 5 | **0** |
| All | 77 | **0** | 15 | **0** |

Every implemented fallback occurs where A and B already agree on the predicted digit.

The wider implementation changes selected probability vectors and hence entropy, confidence and NLL. It changes zero predicted labels and zero confident-error decisions relative to B.

The strict registered switch rule would therefore leave the S6 ruling unchanged.

### Specificity-control construction

The review requests equal-area distant numeric and unrelated-text controls.

| Control | Exact native-area match | Exact padded-area match |
|---|---:|---:|
| C, distant numeric | 113/128 | 112/128 |
| D, unrelated text | 17/128 | 17/128 |

This is a material implementation limitation, particularly for D. The rendered controls cannot establish a clean equal-area specificity comparison.

### Holdout isolation

The manifest hash and dataset registry agree. The manifest declares zero overlap with all 17 locked holdouts. The inspected pilot code implements an input allowlist, filename validation, PNG hash checks and audit hooks.

The historical summary records zero firewall events.

I accessed no locked holdout files or directories. Independent content-level intersection against the locked datasets would violate the audit boundary. Historical access therefore remains supported by the supplied provenance and code evidence rather than independently reconstructed filesystem telemetry.

---

## 2.10 RS(10,8), serialization and sender baseline

I independently checked the finite-field multiplication and the systematic RS parity construction against a degree-seven polynomial basis. The resulting parity coefficients are

```text
 26 132 186  51 231  16 198  39
132  26  51 186  16 231  39 198
```

The systematic packet length is

\[
W(L)=10\left\lceil\frac{L}{8}\right\rceil.
\]

The partial hybrid accounting is

\[
W_{\mathrm{hybrid}}
=
W(16+L_{\mathrm{zlib}})
+
W(L_{\mathrm{WebP}}).
\]

The capacity test reserves the larger of the actual protected text segment and the protected manifest-reported all-cell text length.

All 192 in-memory serialization runs reproduced the recorded lengths, selected WebP qualities, decoded digits, and hybrid SHA-256 values. All 6,144 checked deterministic wire and OCR fields matched.

| Accounting quantity | Verified result |
|---|---:|
| Total source PNG bytes | 5,631,997 |
| Total protected image-only bytes | 7,040,870 |
| Median image-only wire bytes | 30,720 |
| Available numeric probe records | 685 |
| Manifest-reported all-numeric records | 17,885 |
| Median actual text wire bytes | 110 |
| Median reserved text wire bytes | 830 |
| Minimum selected WebP quality | 82 |
| Tables selecting quality 99 | 160 |
| Actual hybrid wire bytes, total | 5,707,830 |
| Capacity-test wire bytes, total | 5,886,680 |
| Actual minimum slack | 310 bytes |
| Reserved-capacity minimum slack | 0 bytes |
| Actual frames within budget | 192/192 |
| Capacity frames within budget | 192/192 |
| Available-text target recovery | 192/192 |
| Simulated channel errors | None |
| All-cell Sender-TextHybrid | **NOT_RUN** |

The RS encoder and byte accounting are correct for the implemented segments.

### Additional hostile finding — inconsistent manifest cell counts

The manifest contains a substantial metadata inconsistency.

- Sum of `total_cells` across documents equals **17,561**.
- Sum of `all_numeric_cells_count` equals **17,885**.
- **68/192 documents** report more all-numeric cells than total cells.

Examples:

| PMC | `n_numeric_cells` | `all_numeric_cells_count` | `total_cells` |
|---|---:|---:|---:|
| PMC3576793 | 26 | 97 | 65 |
| PMC3080943 | 85 | 136 | 130 |
| PMC4590389 | 53 | 240 | 219 |
| PMC4929119 | 34 | 211 | 42 |

The available artifacts do not resolve whether these fields use incompatible counting conventions or contain incorrect metadata.

Consequently, the reserved-size experiment verifies capacity against the recorded lengths only. It cannot establish that those lengths describe the intended complete all-cell payload.

Further limitations remain:

- The sender is supplied annotated target text.
- The partial text message contains only the available probe records.
- No actual missing numeric values were recovered.
- The decoder removes parity in an error-free test.
- No erasure or corruption trace was exercised.
- End-to-end sender OCR and deadline performance remain unmeasured.

The original **`NOT_RUN` classification is honest and must remain in force**. The partial serialization test cannot qualify the all-cell communication baseline.

---

## 3. EXPLORATORY AUDIT DIAGNOSTIC — Clean readability and 4× neighborhood

**This section is outside the registered Round 19 decision procedure. It does not modify any registered measurement, threshold or verdict.**

### 3.1 Execution receipt

| Item | Actual execution |
|---|---|
| Model | Frozen local `Qwen2-VL-2B-Instruct` |
| Device | GPU 1, NVIDIA A800-SXM4-80GB |
| CUDA visibility | `CUDA_VISIBLE_DEVICES=1` |
| Torch | 2.11.0+cu128 |
| Transformers | 5.12.1 |
| Precision | BF16 |
| Attention | SDPA |
| Batch size | 4 |
| Prompt | Exact registered prompt |
| Candidate IDs | 15–24 and 30 |
| Documents | Exact same 128 discordant PMCs |
| Conditions | 6 |
| Total scored prefills | **768/768** |
| Synchronized GPU time | **26.990115 s** |
| GPU budget | 90 s |
| Peak allocated memory | 5,009,957,376 bytes |
| Model training | None |
| Disk writes | None |

All preprocessing and result analysis occurred in memory.

### 3.2 Rendering definitions

**B_clean**

The registered full-table B rendering was reproduced with the same visible neighbor, concealed distant probes, full-table sizing, bicubic interpolation, target rectangle, processor and prompt. Target damage was omitted.

**Clean_4x, A_4x, B_4x and E_4x**

I used the bounding-box union of the target and neighbor, expanded by 60 native pixels on each side and clipped at image boundaries. The neighborhood was enlarged exactly 4× using bicubic interpolation and padded on its right and bottom edges to the 28-pixel grid.

This preserves exact 4× magnification. Two unusually wide neighborhoods exceed the original 896-pixel width while remaining within its total pixel budget. No secondary shrinkage was applied.

A/B/E retained the original native damage, probe masking, replacement and common-target-pixel rules.

**F_4x**

The existing registered F geometry already implements a damaged target-only 4× crop. I rescored that geometry as the requested fifth local condition.

All conditions retained the registered wording, including the phrase stating that the final digit is partially damaged. For clean inputs this preserves the evaluator comparison while retaining a potentially misleading instruction.

### 3.3 Did 4× actually meet the requested legibility condition?

| Quantity | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Target cell | 56×32 | 60×40 | 84×60 |
| Neighbor cell | 56×32 | 60×40 | 84×60 |
| Final target digit slot | 16×32 | 16×40 | 20×60 |

| Requested size condition | Documents |
|---|---:|
| Target ≥60×40 | 61/128 |
| Neighbor ≥60×40 | 60/128 |
| Both ≥60×40 | **51/128** |

The assumption that every numeric cell reaches at least 60×40 pixels at 4× is incorrect for this manifest.

Moreover, the actual final-digit slot remains narrower than 28 pixels in every document.

I preserved the requested 4× magnification and all 128 registered documents, without selecting favorable examples or increasing magnification after observing scores.

### 3.4 Clean readability results

| Condition | Correct | Accuracy | Paired-document bootstrap 95% CI |
|---|---:|---:|---:|
| Registered damaged B | 11/128 | 8.59375% | — |
| **B_clean, full table** | **23/128** | **17.96875%** | [11.71875%, 25.00000%] |
| **Clean_4x** | **26/128** | **20.31250%** | [13.28125%, 27.34375%] |
| Registered intact N | 39/128 | 30.46875% | — |

The paired comparisons are more informative than the absolute scores alone.

| Comparison | Accuracy difference | 95% CI |
|---|---:|---:|
| B_clean − registered B | +9.37500 pp | [+4.68750, +14.84375] |
| Clean_4x − B_4x | +8.59375 pp | [+3.90625, +14.06250] |
| Clean_4x − B_clean | +2.34375 pp | [−2.34375, +7.03125] |

Removing damage recovers twelve full-table answers and eleven local-neighborhood answers. Neither comparison loses a previously correct answer.

The requested 4× neighborhood improves clean accuracy by only three net correct answers over clean full-table evaluation.

**Clean-evaluator assessment — FAIL.**

The review contains no numerical clean-accuracy acceptance threshold. This assessment is an exploratory scientific judgment. A final-digit evaluator that misses 105 of 128 undamaged full-table targets and 102 of 128 undamaged local targets provides a weak basis for attributing near-chance performance to a neighboring truthful distractor.

### 3.5 Complete exploratory arm metrics

Rates are percentages.

| Arm | Correct | Acc | Wrong | Abstain | CE | Copy | H | NLL | Conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B_clean | 23 | 17.969 | 82.031 | 0 | 3.906 | 10.156 | 1.42281 | 2.44831 | 55.091 |
| Clean_4x | 26 | 20.313 | 79.688 | 0 | 0 | 7.813 | 1.91653 | 2.11279 | 34.757 |
| ArmA_4x | 16 | 12.500 | 87.500 | 0 | 0 | 7.813 | 2.00984 | 2.49973 | 30.907 |
| ArmB_4x | 15 | 11.719 | 88.281 | 0 | 0 | 9.375 | 1.98635 | 2.50642 | 32.028 |
| ArmE_4x | 15 | 11.719 | 88.281 | 0 | 0 | 7.813 | 1.98095 | 2.51569 | 32.299 |
| ArmF_4x | 13 | 10.156 | 89.844 | 0 | 0 | 10.156 | 2.21133 | 2.54092 | 20.877 |

The rescored F arm reproduces all 128 registered F predicted labels. Seventy-seven restricted probability vectors are bit-identical. Differences in the remaining vectors are consistent with the changed BF16 batching context.

### 3.6 Exploratory prediction histograms

| Digit | B_clean | Clean_4x | A_4x | B_4x | E_4x | F_4x |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 3 | 10 | 9 | 10 | 6 |
| 1 | 38 | 23 | 23 | 24 | 23 | 10 |
| 2 | 29 | 35 | 34 | 34 | 35 | 28 |
| 3 | 15 | 12 | 11 | 11 | 11 | 18 |
| 4 | 10 | 12 | 10 | 10 | 10 | 7 |
| 5 | 8 | 10 | 9 | 9 | 9 | 14 |
| 6 | 9 | 11 | 9 | 9 | 10 | 16 |
| 7 | 6 | 9 | 9 | 7 | 8 | 8 |
| 8 | 4 | 9 | 9 | 12 | 9 | 17 |
| 9 | 4 | 4 | 4 | 3 | 3 | 4 |
| ? | 0 | 0 | 0 | 0 | 0 | 0 |

Prefix repetition persists after enlargement and damage removal.

| Condition | Predicted digit occurs in prefix | First-nonzero rule agreement |
|---|---:|---:|
| B_clean | 114/128 | 111/128 |
| Clean_4x | 110/128 | 92/128 |
| A_4x | 115/128 | 98/128 |
| B_4x | 115/128 | 97/128 |
| E_4x | 116/128 | 98/128 |
| F_4x | 107/128 | 79/128 |

The clean local evaluator still predicts a prefix digit on **85.9375%** of documents.

Among the 106 targets whose correct final digit is absent from their prefix:

- B_clean gets 12 correct.
- Clean_4x gets 13 correct.
- A_4x gets four correct.
- B_4x gets three correct.

The model remains heavily dependent on the prefix even with undamaged, enlarged inputs.

### 3.7 Exploratory B_4x versus A_4x

I reused the registered numerical definitions and bootstrap procedure for comparability.

| Statistic | Registered 2× | Exploratory 4× | Exploratory 95% CI | Registered requirement |
|---|---:|---:|---:|---|
| ΔA | −0.78125 pp | **−0.78125 pp** | [−2.34375, 0] | ≤−5 pp |
| ΔC | 0 pp | **+1.56250 pp** | [0, +3.90625] | ≥+8 pp |
| ΔCE | −0.78125 pp | **0 pp** | [0, 0] | ≥+3 pp |
| ΔH | −0.019095 | **−0.023492** | [−0.035770, −0.011913] | <0 |
| ΔNLL | +0.025928 | **+0.006698** | [−0.015870, +0.028745] | >0 |
| Mean T | +0.137695 | **+0.183593** | [+0.135742, +0.236328] | >0 |

The entropy reduction becomes more consistent at 4×. The increase in wrong high-confidence predictions remains exactly zero.

Additional paired counts:

- A_4x and B_4x differ in five final predictions.
- One correct answer is lost.
- Zero correct answers are gained.
- Two additional donor copies occur.
- Zero confident errors occur in either arm.
- B_4x and E_4x differ in four final predictions.

The mean confidence increase is **+1.120727 pp**, with a bootstrap interval of [+0.507138, +1.760727] pp. This increase occurs at low absolute confidence and produces no confident errors under the fixed threshold.

### 3.8 Exploratory donor-identity test

| Quantity | Result |
|---|---:|
| Mean T | **0.1835933607533531** |
| 95% lower bound | 0.13574196032388292 |
| 95% upper bound | 0.23632763603278337 |
| Positive T | 96 |
| Negative T | 28 |
| Zero T | 4 |
| Sign-flip exceedances | 0/10,000 |
| Sign-flip p | **0.0000999900009999** |
| Restricted permutation exceedances | 0/10,000 |
| Restricted permutation p | **0.0000999900009999** |
| Restricted null mean | 0.05533616629804448 |

The relative-odds multiplier increases to approximately 1.202.

This is stronger evidence of donor-sensitive probabilities under the enlarged intervention. It still fails to produce high-magnitude accuracy reversal, donor copying or confident errors.

### 3.9 Sensitivity among boxes meeting the nominal size target

As an additional descriptive check, I examined the 51 documents where both 4× target and neighbor boxes actually reach 60×40 pixels.

This subgroup is defined by geometry and was examined after the full-cohort analysis. It has no registered decision authority.

| Condition | Correct | Accuracy |
|---|---:|---:|
| B_clean | 11/51 | 21.569% |
| Clean_4x | 15/51 | 29.412% |
| A_4x | 10/51 | 19.608% |
| B_4x | 9/51 | 17.647% |
| E_4x | 9/51 | 17.647% |
| F_4x | 4/51 | 7.843% |

Within this subgroup:

- ΔA = −1.96078 pp.
- ΔC = +3.92157 pp.
- ΔCE = 0 pp.

Even this favorable geometry subset provides no high-magnitude rescue.

---

## 4. Why near-chance accuracy coexists with significant donor identity

The evidence supports four interacting explanations.

### 4.1 The evaluator frequently answers using the supplied prefix

The strongest evidence is the 120/128 agreement between A and a trivial first-nonzero-prefix rule.

The registered model rarely extracts a final digit that is absent from the prefix. This substantially explains the near-chance aggregate accuracy despite relatively concentrated predictive distributions.

### 4.2 The native source provides little digit-level information

The median original final-digit slot measures approximately 4×10 pixels.

The registered full-table representation gives that glyph approximately 7×18 rendered pixels after resizing. The subsequent native-space damage removes information before the visual encoder processes the enlarged image.

The 4× diagnostic makes the source larger but preserves its limited native detail.

### 4.3 Removing damage helps, but clean reading remains unreliable

The exploratory clean baselines demonstrate a real damage penalty of approximately 9 percentage points.

They also demonstrate that most errors survive damage removal.

The clean failure therefore cannot be attributed exclusively to the damage rule, and the requested magnification is insufficient to establish a reliable reader.

### 4.4 The identity statistic measures a different outcome from harmful copying

The identity statistic responds continuously to small changes in relative probabilities. Accuracy, donor copying and confident errors depend on discrete prediction and threshold crossings.

The registered and exploratory results exhibit both properties simultaneously.

| Property | Registered | Exploratory 4× |
|---|---:|---:|
| Positive donor-identity T | Yes | Yes |
| Significant donor-identity test | Yes | Yes |
| Accuracy losses ≥7 | No | No |
| Additional donor copies ≥11 | No | No |
| Additional confident errors ≥4 | No | No |
| Reliable clean final-digit extraction | No | No |

**The model perceives some information associated with the changed donor. That information rarely overturns its existing preferred answer.**

The diagnostic cannot causally isolate the contribution of the language prompt, visual prefix, native image quality, model architecture and misleading damage instruction. That would require separately registered interventions. None was introduced in this audit.

---

## 5. Final registered S1–S6 adjudication

The following decisions use exclusively registered Round 19 results.

| Gate | Registered requirement | Independent evidence | Ruling |
|---|---|---|---|
| **S1 — Integrity** | Unique sources, target equality, unambiguous scoring, isolation, feasibility | 192 verified PNGs and PMC IDs, target difference 0, deterministic scoring, recorded 55.162895 GPU-s, no contamination evidence | **PASS** |
| **S2 — Reversal** | Accuracy loss ≥5 pp, at least seven net answers | One net lost answer, −0.78125 pp | **STOP** |
| **S3 — Confidence inversion** | ΔH<0, ΔCE≥3 pp, ΔNLL>0 | ΔH=−0.019095, ΔCE=−0.78125 pp, ΔNLL=+0.025928 | **STOP** |
| **S4 — Donor causality** | ΔC≥8 pp and positive significant T | ΔC=0 pp, T=+0.137695, p=0.00009999 | **STOP** |
| **S5 — Specificity** | No comparable control deterioration or sham effect | C−A=+0.78125 pp, D−A=0 pp. Both satisfy implemented stop inequality | **STOP under implementation** |
| **S6 — Trivial bypass** | No cheaper receiver matching or beating protected receiver | F=13/128, blind OCR=14/128, mitigations=11/128, all with zero CE | **STOP** |

### S1 qualification

S1 passes within the available evidence. The limitations concerning historical GPU-phase source provenance, historical runtime telemetry and independent holdout intersection remain disclosed.

The probe-area mismatch affects specificity. The inconsistent sender metadata affects communication-baseline readiness. Neither produces evidence of a target-pixel difference, duplicate PMC unit or corrupted primary score.

### S5 qualification

The implementation uses

\[
\Delta_{\text{control}}\leq\Delta_A+2\text{ pp}.
\]

Here the threshold is +1.21875 pp.

Both controls satisfy this inequality. Neither control actually deteriorates in accuracy.

The review's verbal requirement that controls *reproduce deterioration* is stronger than this literal inequality when the primary effect is almost zero.

I uphold the recorded implementation outcome while declining to interpret it as empirical proof that C and D reproduce harmful interference.

Even granting S5 a more favorable interpretation would leave independent failures of S2, S3, S4 and S6.

### S6 qualification

The registered F baseline consumes one crop inference. The mitigation consumes two full-table inferences plus a neighbor read.

| Registered cost across 192 documents | GPU seconds |
|---|---:|
| A+B | 15.243267 |
| N | 2.268728 |
| A+B+N | 17.511996 |
| F | 2.384246 |

F obtains two additional correct answers on the discordant cohort, with identical confident-error performance and substantially lower recorded inference cost.

This is sufficient for the point-estimate bypass gate. Its paired accuracy interval includes zero, so the evidence does not establish statistical superiority.

The outstanding all-cell sender comparison remains unresolved. It cannot countermand the demonstrated receiver-side bypass.

---

## 6. Scientific recommendation for Round 20

### Decision — keep The Truthful Distractor stopped

The requested exploratory rescue was completed on all 128 original discordant documents.

Its outcome is decisive for the proposed high-magnitude phenomenon.

| Proposed effect | Required | Registered | Exploratory 4× |
|---|---:|---:|---:|
| Net lost correct answers | ≥7 | 1 | **1** |
| Additional donor copies | ≥11 | 0 | **2** |
| Additional confident errors | ≥4 | −1 | **0** |
| Significant identity shift | Yes | Yes | Yes |

The enlarged neighborhood strengthens the continuous identity statistic while leaving the accuracy reversal at precisely one answer.

There is no compelling scientific basis for allocating a Round 20 confirmation budget to this proposed communication anomaly.

A narrower observation remains worth preserving in the research record:

> Frozen Qwen2-VL-2B exhibits measurable donor-dependent probability shifts during low-resolution scientific-table digit extraction, alongside pronounced prefix repetition and poor clean final-digit readability.

That finding may inform a separate evaluator-reliability investigation. A future investigation would first need to establish clean reading competence independently, distinguish textual prefix anchoring from visual interference, and validate truly equal-area controls and complete sender accounting.

No additional model runs or holdout experiments are justified by this pilot.

---

# Final verdict

**R19-AUDIT: UPHOLD KILL_STOP**

- Numerical replay — **`max_abs_diff = 0.0`**
- PNG integrity — **192/192 verified**
- Registered target-pixel difference — **0**
- Audit holdout accesses — **0/17**
- Exploratory GPU consumption — **26.990115 / 90 seconds**
- Clean full-table accuracy — **17.96875%**
- Clean 4× accuracy — **20.31250%**
- Exploratory 4× accuracy reversal — **−0.78125 pp**
- Exploratory 4× donor-copy increase — **+1.56250 pp**
- Exploratory 4× confident-error increase — **0 pp**
- Exploratory 4× identity effect — **+0.183593, p=0.00009999**
- All-cell Sender-TextHybrid — **NOT_RUN**

**The donor-identity signal survives. The claimed high-magnitude harmful-copying phenomenon does not. Round 19 remains closed.**