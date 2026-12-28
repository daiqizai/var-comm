# Independent forensic audit — R14-P1

**Verdict: KILL UPHELD. G4 FAIL. G5 FAIL against the matched control.**

The published numerical results reproduce. The new CPU decomposition also identifies a substantially more precise explanation for the apparent 25.43% improvement.

**Zero-lookahead stateful relay optimization alone recovers 92.51% of the reported improvement.** Replacing relay-specific future costs with their matched-stratum averages recovers 100.69%.

The experiment demonstrates the value of stateful execution-aware vector quantization. It provides insufficient evidence that individually assigned Preisach suffix costs are responsible for the improvement.

## 1. Independent numerical verification

I used the specified frozen Python environment, CPU-only PyTorch and NumPy, with all diagnostic calculations performed in memory.

The experiment directory contains frozen thresholds and centroid hashes, but no serialized centroid arrays. I regenerated all three codebooks deterministically from TRAIN and verified their SHA-256 hashes before evaluating DEV.

| Verification | Result |
|---|---:|
| Source file hashes | 51/51 matched |
| Eligible TRAIN / CAL / DEV | 22 / 9 / 18 |
| Frozen thresholds | Exact match |
| Frozen codebook hashes | 3/3 exact matches |
| TRAIN memory partition | Exact match |
| Per-subject result rows | 1,512 |
| Independently decoded bitstreams | 1,512/1,512 |
| Hard-cap violations | **0** |
| Decoded error-count mismatches | **0** |
| Permutation audit rows reproduced | 1,080/1,080 |
| Primary control codeword decisions reproduced | 92,160/92,160 |
| Exhaustive suffix identity checks | 7,654,320 passed |

### Maximum absolute discrepancies

| Recomputed quantity | `max_abs_diff` |
|---|---:|
| Individual disagreement rates | 0 |
| Wire lengths and integer error counts | 0 |
| Rate comparison | 2.78 × 10⁻¹⁷ |
| Memory quartile results | 5.55 × 10⁻¹⁷ |
| Permutation counts and fractions | 0 |
| Relative gains and contrast estimates | 2.03 × 10⁻¹⁶ |
| Bootstrap confidence bounds | 3.82 × 10⁻¹⁶ |
| Reselected-baseline confidence bounds | 2.22 × 10⁻¹⁶ |

The largest discrepancy is consistent with floating-point reduction order.

One provenance detail matters. The participant CSV does not contain permutation reassignment counts. I independently reconstructed those from the saved control paths, frozen codebooks, signed suffixes and seeded permutation ordering, then checked them against `permutation_audit.csv`.

## 2. Complete rate recomputation

All entries are mean execution disagreement percentages. Lower is better. The two diagnostic arms are newly evaluated in this audit.

| Encoder | 1,024 bits | **2,048 bits** | 3,072 bits |
|---|---:|---:|---:|
| Direct-ExactRank-AC | 19.72098 | 14.11661 | 10.69507 |
| Direct-RelayEquiv-AC | 19.72105 | 14.11661 | 10.69507 |
| DPCM-Rice | 22.45293 | 15.50206 | 11.33292 |
| PWL-Peak | 30.99061 | 24.71738 | 19.84966 |
| VQ-Waveform | 17.49111 | 11.72198 | 8.87852 |
| VQ-ThresholdLocal | 17.08039 | 11.34419 | 8.37623 |
| VQ-PeakAware | 17.67919 | 11.48487 | 8.78004 |
| **VQ-Stateful-ZeroSuffix — new** | **15.61205** | **8.67531** | **5.25792** |
| Matched Permutation | 15.53318 | 8.46713 | 5.03923 |
| VQ-Preisach | 15.38299 | 8.45917 | 5.06201 |
| **VQ-StratumMean-Suffix — new** | **15.50361** | **8.43938** | **5.01993** |

### Relative gains and paired bootstrap intervals

I reconstructed rates directly from integer error counts, averaged the 20 control realizations within each participant, and resampled the 18 participants jointly across arms and relay groups using 10,000 draws with seed `14003`.

| Cap | Preisach vs ThresholdLocal | Preisach vs matched control |
|---|---:|---:|
| 1,024 | +9.9377% [8.2998, 11.8762] | +0.9669% [0.5687, 1.3735] |
| **2,048** | **+25.4317% [23.8390, 27.1433]** | **+0.0940% [−0.2784, 0.4503]** |
| 3,072 | +39.5670% [37.1250, 41.9819] | **−0.4520% [−0.8003, −0.1315]** |

ThresholdLocal is the strongest registered deployable baseline at all three rates.

At the primary rate, reselecting the strongest baseline inside each bootstrap replicate gives **[22.7753%, 26.8877%]**, also reproducing the report.

### Memory specificity

Absolute reductions and their contrasts are expressed in percentage points.

| Cap | Reference | Long reduction | Short reduction | Long − short, 95% CI |
|---|---|---:|---:|---:|
| 1,024 | ThresholdLocal | +1.39569 | +1.79798 | −0.40229 [−0.86604, 0.13359] |
| 1,024 | Permutation | +0.02911 | +0.19055 | −0.16144 [−0.24825, −0.07008] |
| **2,048** | **ThresholdLocal** | **+4.89638** | **+2.21457** | **+2.68181 [2.17712, 3.22300]** |
| **2,048** | **Permutation** | **+0.06338** | **−0.01052** | **+0.07390 [−0.01428, 0.16256]** |
| 3,072 | ThresholdLocal | +6.10695 | +2.38331 | +3.72364 [2.97740, 4.39798] |
| 3,072 | Permutation | +0.00490 | −0.03201 | +0.03691 [−0.03785, 0.11456] |

### Permutation intervention

| Cap | Nonzero costs | Index changed | Value changed | Cross-stratum |
|---|---:|---:|---:|---:|
| 1,024 | 17,661,080 | 96.0326% | 66.5290% | 0 |
| **2,048** | **15,582,000** | **96.4409%** | **64.2316%** | **0** |
| 3,072 | 15,049,400 | 96.7681% | 62.8814% | 0 |

The intervention genuinely changed a large fraction of signed costs. The small treatment effect cannot be explained by a failed shuffle.

## 3. Critical forensic discovery — the objectives differ

Inspection of [run_r14_p1.py](experiments/R14-P1_preisach_hysteresis/run_r14_p1.py) confirms the proposed explanation.

### A. VQ-ThresholdLocal

Lines 560–571 implement

\[
J_{\mathrm{local}}(c)=
\sum_{t=1}^{8}|q(x_t)-q(c_t)|.
\]

This is stateless rank-distance minimization.

It does not simulate the entering reconstructed relay state, evaluate the 496-relay execution trajectory, or account for future costs.

### B. Matched Permutation

Lines 589–651 and 673–720 implement, up to candidate-independent terms,

\[
J_{\mathrm{perm}}(c)=
\underbrace{
\sum_{t=1}^{8}\sum_r
\mathbf 1[\hat s_{t,r}(c)\ne y_{t,r}]
}_{\text{exact stateful within-block error}}
+
\sum_r\hat s_{8,r}(c)d_{\pi(r)}.
\]

Every candidate receives exact stateful within-block scoring. Each permutation arm maintains its own reconstructed entering state.

### C. VQ-Preisach

The treatment minimizes

\[
J_{\mathrm{Preisach}}(c)=
\sum_{t=1}^{8}\sum_r
\mathbf 1[\hat s_{t,r}(c)\ne y_{t,r}]
+
\sum_r\hat s_{8,r}(c)d_r.
\]

The signed suffix coefficient is computed from the untouched initialized future until the first forcing sample.

**The treatment and control share a much stronger execution-aware objective than ThresholdLocal.** The registered comparison against ThresholdLocal combines the benefit of that objective with the benefit of future suffix information.

## 4. New forensic decomposition at 2,048 bits

Both diagnostic arms use the same 256-word codebook, all 496 relays, the same 8-sample blocks, the same reconstructed state propagation and exactly 256 fixed-width indices.

### Arm 0 — Stateful-ZeroSuffix

I removed the suffix contribution entirely.

\[
J_0(c)=
\sum_{t=1}^{8}\sum_r
\mathbf 1[\hat s_{t,r}(c)\ne y_{t,r}].
\]

This is causal at the block level, requiring no future block.

### Arm 1 — StratumMean-Suffix

I replaced each signed suffix coefficient by its mean within the current matched stratum, including zero-valued coefficients.

\[
\bar d_r=\frac{1}{|S_r|}\sum_{u\in S_r}d_u.
\]

The strata use the original width bins, actual entering state and clipped local transition count. This arm still uses future information.

### Results

| Arm | Disagreement | Total errors | Full gain retained |
|---|---:|---:|---:|
| ThresholdLocal | 11.34419% | 2,074,234 | 0% |
| **Stateful-ZeroSuffix** | **8.67531%** | **1,586,240** | **92.5084%** |
| Matched Permutation | 8.46713% | 1,548,176 average | 99.7242% |
| Preisach | 8.45917% | 1,546,721 | 100% |
| **StratumMean-Suffix** | **8.43938%** | **1,543,102** | **100.6860%** |

Gain retention uses the absolute improvement over ThresholdLocal divided by the full Preisach improvement.

### Paired decomposition

| Comparison | Absolute improvement, pp | Relative improvement |
|---|---:|---:|
| ThresholdLocal → ZeroSuffix | +2.66889 [2.51819, 2.80485] | +23.5265% |
| ZeroSuffix → Permutation | +0.20818 [0.13374, 0.27775] | +2.3996% |
| ZeroSuffix → Preisach | +0.21613 [0.15047, 0.27892] | +2.4914% |
| ZeroSuffix → StratumMean | +0.23593 [0.16231, 0.30605] | +2.7195% |
| StratumMean → Preisach | −0.01979 [−0.05276, 0.01233] | −0.2345% |

ZeroSuffix beats ThresholdLocal on **18/18 participants**. StratumMean beats ZeroSuffix on **17/18**.

### What this establishes

The total primary improvement is 2.88502 percentage points.

- **2.66889 pp** are recovered by exact stateful within-block optimization alone.
- **0.20818 pp** are additionally recovered by the matched permutation.
- Only **0.00796 pp** distinguish the true suffix assignment from the matched permutation.

The stratum-average diagnostic further demonstrates that meaningful aggregate future information survives the permutation intervention. The true relay-specific assignment has no demonstrated advantage over that average at the primary rate.

The same pattern persists at 3,072 bits, where ZeroSuffix recovers **94.09%** of the full improvement and StratumMean actually achieves lower disagreement than Preisach.

This supports a narrower mechanistic conclusion: **most of the improvement comes from optimizing the actual stateful execution loss. A smaller additional benefit comes from future-state information that can largely survive coarse aggregation.**

The decomposition does not separately identify how much of the ZeroSuffix improvement comes from changing the distortion function versus propagating reconstructed state. Those two features change together in this diagnostic.

## 5. Direct lossless coding investigation

I independently reconstructed the arithmetic models, reproduced the CAL context selection, encoded and decoded the exact DEV sequences, and verified zero execution disagreement before fallback.

| Exact coder | Minimum bits | Mean bits | Maximum bits | Mean bits/sample |
|---|---:|---:|---:|---:|
| Direct-ExactRank-AC | 8,207 | 9,305.778 | 10,093 | 4.54384 |
| Direct-RelayEquiv-AC | 7,534 | 8,902.667 | 9,815 | 4.34701 |

Both require **100% fallback at every registered cap**.

These lengths are genuine for the evaluated arithmetic coders. They are not information-theoretic lower bounds.

### Why approximately 4.35 bits/sample?

The raw DEV measurements reveal substantial rank movement.

| Statistic | Walking | Jogging | Combined |
|---|---:|---:|---:|
| Mean absolute rank jump | 4.006 | 6.388 | 5.197 |
| Median absolute rank jump | 3 | 4 | 3 |
| Jump ≥2 bins | 68.49% | 73.35% | 70.92% |
| Jump ≥5 bins | 31.23% | 47.96% | 39.59% |
| Jump ≥10 bins | 9.32% | 24.54% | 16.93% |

There is an important correction to the 20 Hz explanation. Actual sampling intervals vary significantly.

| Median sampling interval | DEV participants |
|---|---:|
| Approximately 20 ms | 10 |
| Approximately 40 ms | 2 |
| Approximately 50 ms | 6 |

Large rank jumps remain common even among the approximately 50 Hz participants.

The relay-equivalent coder also has limited opportunities to compress. Given a reachable entering state, the 33 input ranks produce 32 distinct successor states. Only one adjacent pair merges. The observed saving averages 403.11 bits per participant, far below what would be needed to reach 2,048 bits losslessly.

## 6. Additional exploratory checks — stronger encoders

I ran two additional in-memory diagnostics to investigate the suggested alternative mechanisms. These are exploratory DEV results outside the registered gates.

### Two-block search

I evaluated a width-two search retaining the two best current-block candidates, evaluating all 256 next-block candidates for each, and committing the current decision using the combined two-block error.

| Encoder | Disagreement |
|---|---:|
| Stateful-ZeroSuffix | 8.67531% |
| **Two-block search, width 2** | **8.46783%** |
| Matched Permutation | 8.46713% |
| Preisach | 8.45917% |

The two-block search improves on ZeroSuffix by **0.20747 pp [0.17149, 0.24572]**, winning on all 18 participants.

The remaining Preisach advantage is only **0.00866 pp [−0.04804, 0.06519]**.

This simple search almost reproduces the complete treatment result without explicitly calculating Preisach suffix coefficients. It requires one additional block of lookahead, so it is a delayed encoder rather than strictly zero-lookahead causal.

### Entropy-coded stateful VQ

I also tested a shared TRAIN-only, half-count-smoothed arithmetic model over the 256 ZeroSuffix codeword indices, including arithmetic termination and independent decoding verification.

| Encoder | Mean coded bits | Maximum | Within 2,048 bits |
|---|---:|---:|---:|
| ZeroSuffix + arithmetic coding | 2,009.61 | 2,067 | 15/18 |
| Two-block search + same arithmetic model | 2,008.28 | 2,069 | 15/18 |

There is modest average compression headroom. This elementary entropy model fails the hard cap on three participants, so it cannot be credited as a compliant replacement without additional rate control.

**The strongest demonstrated alternative mechanism is stateful execution-aware VQ with short-horizon search.** A stronger entropy-coded or full Viterbi approach remains an open research possibility. Its superiority has not been established here.

## 7. Isolation, integrity and final gate verdict

The audited implementation correctly separates the subject ranges.

- TRAIN 1600–1623 supplies thresholds, memory partition, codebooks and probability tables.
- CAL 1624–1632 supplies codec and search configuration choices.
- DEV 1633–1650 supplies prospective evaluation.

I found no TRAIN/CAL/DEV leakage in the inspected fitting, calibration and encoding paths.

The `sys.addaudithook` registration occurs before substantive imports, and the script additionally wraps `os.stat` and `os.lstat`. The guard rejected all 36 in-memory synthetic path-marker tests.

One forensic limitation remains. `forbidden_files=0` in the historical summary is a literal assignment at line 947, rather than an independently collected access counter. The inspected code and provenance support the historical isolation claim, but the summary alone cannot prove every historical filesystem access.

| Gate | Audit verdict |
|---|---|
| G1 — Correctness | PASS |
| G2 — Direct coding non-collapse | PASS |
| G3 — Primary effectiveness | PASS |
| G4 — Mechanism versus permutation | **FAIL** |
| G5 — Memory specificity versus permutation | **FAIL** |
| G6 — Search equivalence and reported timing | PASS, consistent with recorded evidence |
| G7 — Wire and resource compliance | PASS, subject to historical logging limitation |

The G5 specification does not explicitly name its comparator. Against ThresholdLocal it passes; against matched permutation it fails. G4 independently establishes the KILL decision under either interpretation.

---

## Final scientific verdict

**R14-P1 remains KILLED. Do not promote its original mechanism claim to confirmation.**

The worthwhile discovery is more specific than the original claim.

> On this DEV screen, replacing stateless rank-distance codeword selection with exact stateful relay execution-loss minimization recovers 92.51% of the primary reported gain without future lookahead. A simple two-block search recovers almost the entire remaining improvement. Relay-specific signed suffix assignment supplies no statistically established primary advantage over matched permutation or stratum-average future costs.

**Audit hygiene**

- Locked confirmation holdouts accessed by this audit: **0/16**
- Files written: **0**
- Git commands executed: **0**
- GPU execution: **0**
- Frozen experimental artifacts modified: **0**

All new findings are DEV-only forensic diagnostics.