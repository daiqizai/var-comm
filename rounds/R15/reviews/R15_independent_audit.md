# R15-AUDIT — Independent scientific audit

**Final verdict: UPHOLD KILL**

**Confirmation authorization: DENIED. All 17 confirmation holdouts remain sealed.**

The original experimental measurements are reproducible. The proposed `C_0` fails four of seven mandatory gates. Furthermore, an independently strengthened, equally rate-constrained RVQ competitor substantially outperforms `C_0`, exposing an additional weakness in the original competitive evaluation.

| Audit item | Finding |
|---|---|
| Original verdict | KILL |
| Independently adjudicated verdict | **UPHOLD KILL** |
| Gates passed | G1, G2, G5 |
| Gates failed | **G3, G4, G6, G7** |
| Raw CSV reproduction | Byte-for-byte identical |
| Selected payload round-trip error | **0.0** |
| SQLite predicate mismatches | **0 / 50,724,864** |
| Independently verified reversal witnesses | **96 / 96** |
| Locked confirmation accesses observed | **0 / 17** |
| Repository modifications | None |

---

## 1. Runtime, data provenance and isolation

### Verified execution environment

| Component | Verified value |
|---|---|
| Python | 3.10.12 |
| NumPy | 2.2.6 |
| SQLite | 3.45.1 |
| Original recorded CPU time | 35.174684410 s |
| Independent complete replay CPU time | 34.957823075 s |
| GPU usage | 0 |
| Replay firewall events | 0 |

The exact requested frozen Python interpreter was used with bytecode generation disabled. All audit computations, SQLite databases and replay outputs remained in memory.

The unmodified runner was executed with its output streams redirected to memory. All three CSV files and `REPORT.md` reproduced byte-for-byte. The only differing `summary.json` fields were timing-related.

### Dataset integrity

| Property | CAL32 | DEV96 |
|---|---:|---:|
| Unique users | 32 | 96 |
| Gaps per user | 128 | 128 |
| Array dtype | int64 | int64 |
| Minimum gap, seconds | 0 | 0 |
| Maximum gap, seconds | 3,996,370 | 12,209,505 |
| Zero-second gaps | 3 | 1 |
| Stored versus recomputed log-gap maximum error | 0.0 | 0.0 |
| Manifest SHA-256 | MATCH | MATCH |

**CAL32–DEV96 user intersection: 0.**

Independently computed SHA-256 values:

```text
CAL32
4be38617ae67ca80f8a257a9ab8176aee216f60d2bb14a2ce2db8b5103126863

DEV96
bc3628c3a7e58b09e398756279cee21dc2188b20812c2df7f6307f87f6b8c25e
```

The independently reproduced frozen-calibration digest is:

```text
377dfb308ce0752f218afceed73854a536e5ccc35719f40bdd17c56c96ac6d3f
```

### Firewall and leakage audit

Inspection of `run_r15_p1.py`, particularly lines 21–39 and 913–929, confirms that the runner implements a default-deny file-access policy and freezes calibration before loading DEV96.

The independent replay recorded the following non-runtime input opens.

| Input | Opens | Calibration frozen |
|---|---:|---|
| R15 manifest | 1 | No |
| CAL32 NPZ | 2 | No |
| DEV96 NPZ | 2 | Yes |
| Raw Gowalla gzip | 0 | — |
| All 17 confirmation datasets combined | 0 | — |

This includes zero accesses to `GOWALLA-R15-CONFIRM128` and `MIDD2014-Q-CONFIRM4`.

**No DEV96 leakage into fitted parameters was found.** The calibration tables, RVQ codebooks, expected histories, shift selection and channel-rate selections are constructed before DEV96 opens.

The confirmation manifest identifies Gowalla confirmation as `LOCKED_UNEXTRACTED_SEALED`. Its user identities are withheld, so confirmation overlap cannot independently be recomputed without violating the isolation requirement.

**Evidence limitation.** The original run has a zero-event summary and corroborating run log. Its historical process-wide file accesses cannot be established with absolute forensic certainty from those artifacts alone. The independently instrumented replay directly confirms zero prohibited accesses through the audited execution path.

---

## 2. Independent raw-CSV recomputation

All 1,632 per-user records were checked for alignment, complete user coverage and zero recorded round-trip error.

The recomputation used 20,000 paired user-bootstrap samples, seed `20261228`, with Bonferroni tails \(0.025/12\) and \(1-0.025/12\).

The eleven compulsory competitor families produce twelve primary comparisons because magnitude-weighted quantization and magnitude-ranked refinement are separate methods.

Positive \(\Delta_b=D_b-D_{C_0}\) favors `C_0`. Favorable counts exclude ties.

### Primary competitive results

| Method | Mean D | Mean E | Δ | R | Favorable /96 | Simultaneous 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| **C_0** | **0.00398639617** | **0.4155183932** | — | — | — | — |
| CartesianTree-64 | 0.00373334303 | 1.4465623556 | −0.00025305314 | −6.7782% | 46 | [−0.001009357, 0.000435195] |
| CalExp-Cbar | 0.00421670021 | 0.4160958936 | 0.00023030404 | 5.4617% | 77 | [0.000065229, 0.000455299] |
| Local-240 | 0.00448782127 | 0.4048229444 | 0.00050142509 | 11.1730% | 72 | [0.000248144, 0.000775038] |
| MagRank-240 | 0.00465417032 | 0.4940763563 | 0.00066777415 | 14.3479% | 82 | [0.000348871, 0.001032285] |
| CausalRVQ-64 | 0.00493820839 | 0.4070995564 | 0.00095181222 | 19.2744% | 77 | [−0.000758694, 0.002400325] |
| TwoHalfMax-64 | 0.00494896305 | 0.4432346840 | 0.00096256688 | 19.4499% | 67 | [0.000467246, 0.001513416] |
| SuffixMaxStack-64 | 0.00642530901 | 1.6236377898 | 0.00243891284 | 37.9579% | 74 | [0.000813250, 0.004522224] |
| RiceDPCM-64 | 0.00700928030 | 0.4299467601 | 0.00302288413 | 43.1269% | 89 | [0.001836328, 0.004467727] |
| MagWeight-SQ | 0.00872522946 | 0.3085556487 | 0.00473883329 | 54.3118% | 91 | [0.003689477, 0.005851018] |
| SQ4-MaxOpt | 0.00874213279 | 1.3065778364 | 0.00475573662 | 54.4002% | 88 | [0.002522524, 0.007844152] |
| GapMAE-240 | 0.01146793606 | 0.3362796082 | 0.00748153989 | 65.2388% | 96 | [0.006460820, 0.008572780] |
| SQ4-ReconOpt | 0.01609099974 | 0.2581648850 | 0.01210460357 | 75.2259% | 96 | [0.009291905, 0.015518006] |

### Additional diagnostics

The intervals below use the same bootstrap tails for descriptive consistency. These diagnostics are excluded from the registered twelve-comparison family.

| Method | Mean D | Mean E | Δ | R | Favorable /96 | Adjusted-tail interval |
|---|---:|---:|---:|---:|---:|---:|
| Placebo-Hist | 0.00421633645 | 0.4150789219 | 0.00022994028 | 5.4536% | 82 | [0.000108880, 0.000380354] |
| FixedThresh-Bitmap-64 | 0.04025369032 | 0.7793222367 | 0.03626729415 | 90.0968% | 96 | [0.030479168, 0.042701998] |
| Lookahead-C1 | 0.00365093138 | 0.4195258280 | −0.00033546479 | −9.1885% | 0 | [−0.000547780, −0.000179576] |
| Lookahead-C2 | 0.00364907249 | 0.4201126945 | −0.00033732369 | −9.2441% | 0 | [−0.000549535, −0.000181670] |

C1 and C2 are privileged noncausal diagnostics. Their exclusion from G6 is correct.

### Numerical reconciliation

| Quantity | `summary.json` max_abs_diff | `REPORT.md` max_abs_diff |
|---|---:|---:|
| Method means, including reported strata | 0 | 4.9744216524×10⁻⁹ |
| Primary Δ | 0 | 4.9062922578×10⁻⁹ |
| Primary R, fractional units | 0 | 4.4415801191×10⁻⁶ |
| Simultaneous CI endpoints | 1.7347234760×10⁻¹⁸ | 4.9966328419×10⁻⁹ |
| G3 quantities | 5.4210108624×10⁻²⁰ | 2.8571428571×10⁻⁶ |
| G4 quantities | 1.2767564783×10⁻¹⁵ | 4.5953148465×10⁻⁶ |
| G5 ratios and contrasts | 8.6736173799×10⁻¹⁹ | 3.6909070289×10⁻⁷ |

All observed numerical differences are consistent with display rounding or floating-point summation order.

The original report omits favorable-user counts, despite their inclusion in the registered inference protocol.

---

## 3. Mechanism validation

### G2 — Exact range-maximum scoring

I independently computed the interval maxima using SQLite window functions, reversing the window traversal relative to the original implementation, and compared them with direct NumPy interval maxima.

The independent SQL computation included truth, `C_0`, both witness reconstructions, `CartesianTree-64` and `CalExp-Cbar`.

| Check | Independent result |
|---|---:|
| DEV users | 96 |
| Intervals per user | 8,256 |
| Total intervals | 792,576 |
| Source and C₀ predicate checks | 50,724,864 |
| Predicate mismatches | **0** |
| SQL versus direct interval maxima | **0.0** |
| SQL versus CSV D, C₀/tree/Cbar | **0.0** |
| Sufficient-statistic versus direct normalized D | 2.615963001773025×10⁻¹⁵ |
| Required tolerance | 10⁻⁹ |

**Tie-breaking qualification.** Two of 768 C₀ decisions changed when recomputing candidate scores through a different floating-point summation order.

- User `15934`, block 7.
- User `7414`, block 4.

The competing candidates have equal mathematical losses under exact summation of their individual error terms. Differences of approximately \(10^{-14}\) arise during floating-point accumulation. The implementation consistently chooses the lowest index among its exact float64 minima, as specified.

G2 therefore passes under the registered float64 tie rule. Cross-implementation decision invariance would require a stronger numerical convention.

### G3 — Actual history versus calibration-expected history

| Criterion | Recomputed | Required | Result |
|---|---:|---:|---|
| Absolute Δ | 0.000230304041312 | ≥0.0005 | **FAIL** |
| Relative R | 5.4617124683% | ≥5% | PASS |
| Paired 95% CI | [0.000107007751, 0.000377396945] | LB > 0 | PASS |
| Differing noninitial decisions | 219/672 = 32.589286% | ≥10% | PASS |

The observed absolute gain reaches only **46.06% of the required minimum**. Even the upper endpoint of the ordinary paired 95% interval falls below 0.0005.

**G3 fails decisively.**

### G4 — Frozen-state and placebo intervention

Recomputed directly from `g4_intervention.csv`, with independent verification of donor identities and frozen cross-block losses.

| State | Actual | Local | Placebo |
|---|---:|---:|---:|
| Frozen | 0.003754834441 | 0.004094137765 | 0.003855910395 |
| Closed loop | 0.003754834441 | 0.004383275527 | 0.004013151080 |

| Effect | Frozen | Closed loop |
|---|---:|---:|
| Actual-history reduction | **8.28754047%** | 14.33724808% |
| Placebo gain retained | **70.21073846%** | 58.89564757% |
| Placebo gain eliminated | **29.78926154%** | 41.10435243% |
| Block-0 changed users | **0/96** | **0/96** |

Independent direct frozen cross-loss recomputation differed from the CSV by at most \(1.22124533\times10^{-15}\).

The mechanism fails both substantive thresholds. The closed-loop improvement over Local-240 cannot substitute for the registered frozen-state intervention.

**Scientific interpretation.** Unrelated calibration histories reproduce approximately 70% of the frozen advantage. Generic historical weighting accounts for much of the gain attributed to user-specific state.

### G5 — Reconstruction/query reversal

| Quantity | Recomputed | Required |
|---|---:|---:|
| E(C₀) / E(MAE) | 1.235633630909 | ≥1.05 |
| D(C₀) / D(MAE) | 0.347612347126 | ≤0.90 |
| Users satisfying both margins | 94/96 | ≥10 |
| Users satisfying both directional inequalities | 96/96 | — |
| Coordinatewise witness users | 96/96 | ≥5 |

| Directional contrast | Mean | Paired 95% CI |
|---|---:|---:|
| E(C₀) − E(MAE) | 0.079238785072 | [0.073887708633, 0.084765434327] |
| D(MAE) − D(C₀) | 0.007481539893 | [0.006762256834, 0.008230945230] |

#### Independent exhaustive witness verification

All 192 hexadecimal trajectories were independently decoded from their transmitted fields using the CAL32-fitted tables.

| Witness check | Result |
|---|---:|
| Verified distinct users | 96 |
| Canonical 240-candidate pairs | 66 |
| Legal refinement-field variants | 30 |
| Invalid payloads | 0 |
| Coordinatewise violations | 0 |
| Strictly improved coordinates across witnesses | 162 |
| Strict coordinates per witness | 1–2 |
| Smallest positive D reversal | 4.4767953953×10⁻⁹ |
| Largest positive D reversal | 0.000688068246 |
| SQL-versus-CSV witness D maximum error | 3.1571967263×10⁻¹⁵ |
| Witness E maximum error | 0.0 |

Every witness satisfies the required coordinatewise inequalities and strictly reversed query distortion.

**G5 is independently verified.** The calibration-expected history failure and the reconstruction/query reversal are separate scientific findings.

---

## 4. Bitstream and causality audit

### Codec-by-codec accounting

| Codec or family | Payload construction | Audit |
|---|---|---|
| C₀, Cbar, Local, GapMAE, MagRank, Placebo | 1 + 48 + 7 + 8 | Exact 64 bits |
| SQ4-MaxOpt | 16 × 4 | Exact |
| SQ4-ReconOpt | 16 × 4 | Exact |
| MagWeight-SQ | 16 × 4 | Exact |
| TwoHalfMax-64 | 2 × (24 + 3 + 5) | Exact |
| CartesianTree-64 | 26 + 38 | Exact |
| SuffixMaxStack-64 | 16 + 48 | Exact |
| RiceDPCM-64 | Charged mode, bounded Rice or 63-bit fallback | Exact |
| CausalRVQ-64 | 4 × 2 × 8 | Exact |
| FixedThresh-Bitmap-64 | 16 × 4 | Exact |
| Lookahead-C1/C2 | Shared 64-bit representation | Noncausal, correctly labeled |

The replay verified:

- **184,320/184,320** shared candidate round-trips.
- **768/768** selected blocks for each ordinary method.
- **12,288/12,288** placebo blocks across sixteen donor trajectories.
- Maximum bit-exact reconstruction discrepancy **0.0**.

The four two-byte headers bring each block to 128 wire bits.

`C_0` uses the current 16-gap block and previously observed suffix maxima. Independent truncated-prefix re-encoding reproduced all 768 block decisions. No future block is required for a causal decision.

The implementation constructs block objects ahead of selection for convenience. The prefix replay establishes that the selected causal outputs do not depend on future blocks.

### CartesianTree-64 discovery

**The Cartesian-tree codec is legitimate, causal, block-memoryless and bit-exact.**

The 16-element Catalan count is

\[
C_{16}=35,357,670,\qquad
2^{25}<C_{16}<2^{26}.
\]

Its allocation is precisely

\[
26+(8+6+5+5+4+4+3+3)=64.
\]

I independently implemented Catalan unranking and reconstructed the priority-dependent value allocation directly from each payload.

| Check | Result |
|---|---:|
| Independently decoded blocks | 768/768 |
| Reconstruction differences | 0 |
| Within-block interval argmax checks | 104,448 |
| Argmax mismatches | 0 |
| Blocks containing repeated source values | 121 |

The decoder derives its node priorities from the transmitted topology, uses fixed CAL32 tables for coded nodes and a fixed calibration median for omitted nodes. Strict parent bounds are reconstructed deterministically.

There is no transmitted floating-point side channel, hidden source value, required previous block or uncharged node-priority signal.

The scientific discovery is consequently genuine on this DEV sample.

| Metric | C₀ | CartesianTree-64 |
|---|---:|---:|
| D | 0.003986396172 | **0.003733343032** |
| E | **0.415518393235** | 1.446562355619 |
| Short D | **0.004673765338** | 0.008587706208 |
| Medium D | 0.003137056702 | **0.001910492141** |
| Long D | 0.005083870362 | **0.002956544178** |

CartesianTree reduces mean D by **6.3479% relative to C₀**, despite substantially worse pointwise reconstruction.

Its ordinary paired interval for \(D_{\rm tree}-D_{C_0}\) is \([-0.0007654412,0.0002225087]\). The observed mean advantage has insufficient statistical support for a population-level superiority claim.

---

## 5. Adversarial competitor-strength audit

I found no evidence of deliberate manipulation. Two competitors nevertheless have materially weak implementations.

### Critical finding — The original RVQ search is inadequate

`run_r15_p1.py` lines 469–478 greedily chooses a first-stage codeword and then a residual codeword using weighted squared error.

This unnecessarily restricts the encoder's search over already available reconstruction vectors.

I tested an alternative that retains:

- Exactly the original two CAL32-trained codebooks.
- Exactly four four-gap subvectors.
- Exactly two eight-bit indices per subvector.
- The same causal within-block multiplicity information.
- The same receiver and 64-bit payload.

The alternative searches all \(256^2=65,536\) codeword pairs per subvector, minimizing multiplicity-weighted absolute reconstruction error.

| Method | CAL32 D | DEV96 D | DEV96 E |
|---|---:|---:|---:|
| Original greedy RVQ | 0.001766459 | 0.004938208 | 0.407099556 |
| **Joint-search RVQ** | **0.001311680** | **0.002303066** | 0.418455912 |
| C₀ | 0.002518974 | 0.003986396 | 0.415518393 |

The alternative improved on CAL32 before its DEV evaluation.

| Independent validation | Result |
|---|---:|
| Payload size | 64 bits |
| Independently reconstructed blocks | 768/768 |
| Second implementation maximum difference | 0.0 |
| SQLite D maximum discrepancy | 1.4918621893×10⁻¹⁵ |
| C₀ favorable users | **24/96** |
| Δ versus C₀ | **−0.001683330658** |
| R versus C₀ | **−73.09087159%** |
| Ordinary paired 95% CI | [−0.002823877, −0.000698058] |

**The strengthened RVQ reduces mean query distortion by 42.2269% relative to C₀.**

The direction remains unfavorable to C₀ after removing its five largest losses, with mean Δ of −0.0006289384 over the remaining 91 users.

This is an exploratory adversarial finding. Its design followed inspection of DEV results, so its interval is descriptive and it does not retroactively enter the frozen G6 family. It also requires more encoder computation.

The original competitive evaluation substantially understated the performance available from the existing RVQ representation.

### RiceDPCM-64 fallback weakness

The original Rice fine mode was used on **0/768** screening blocks. Its reported performance therefore measures the fixed-shift-zero fallback throughout DEV96.

I independently evaluated fixed-shift and causal fallback alternatives, retaining the charged mode bit and the remaining 63 payload bits.

| Fallback | CAL32 D | DEV96 D |
|---|---:|---:|
| Original shift 0, local | 0.004958523 | 0.007009280 |
| Shift 1, local | 0.003595272 | 0.005023812 |
| Shift 0, causal | 0.004681042 | — |
| CAL-selected shift 1, causal | **0.003071443** | **0.004490470** |

The stronger fallback leaves C₀ with only

\[
\Delta=0.000504074299,\qquad R=11.2254\%.
\]

This independently violates the absolute G6 margin.

The original Rice implementation is wire-valid, but its fallback choice materially exaggerates the apparent competitive margin.

### Remaining competitors

The scalar, magnitude-ranked, local, calibration-expected, two-half maximum, stack and Cartesian implementations satisfy their specified structural and rate constraints.

Their heuristic optimization procedures do not establish global optimality. In particular, scalar alternating optimization and the stack's fixed allocation are legitimate implementations with room for improvement. I found no evidence of an invalid rate advantage or deliberate disabling of these methods.

---

## 6. Failure-case diagnosis

The following tables rank users by the signed paired difference \(D_b-D_{C_0}\). Positive values favor C₀.

Peak indices are zero-based. The dominant peak is the true interval-maximum coordinate contributing most strongly in the direction of the observed difference.

### C₀ versus CartesianTree-64

| Rank | User | Δ × 10⁶ | Dominant peak | Intervals owned |
|---|---:|---:|---:|---:|
| Best 1 | 15934 | +6519.64 | 54 | 630 |
| Best 2 | 14726 | +4932.76 | 64 | 54 |
| Best 3 | 61980 | +4029.58 | 118 | 1190 |
| Best 4 | 1752 | +3745.37 | 47 | 35 |
| Best 5 | 121751 | +3609.63 | 58 | 126 |
| Worst 1 | 13654 | −10114.29 | 75 | 4028 |
| Worst 2 | 56744 | −6749.29 | 94 | 3230 |
| Worst 3 | 6246 | −6171.97 | 63 | 4160 |
| Worst 4 | 19577 | −5726.69 | 64 | 4160 |
| Worst 5 | 121655 | −5373.63 | 44 | 3780 |

#### Why C₀ wins

Four of the five strongest wins involve unusually dense, small-gap trajectories.

| User | Gaps below 8 log-seconds | Median log-gap |
|---|---:|---:|
| 15934 | 123/128 | 3.322 |
| 14726 | 108/128 | 4.554 |
| 1752 | 84/128 | 5.931 |
| 121751 | 107/128 | 4.087 |

The tree spends 26 bits on topology and transmits explicit values for only eight nodes. Its coarse low-valued reconstruction and median-based filling generate excessive reconstructed maxima on these trajectories.

For user `14726`, the true peak at coordinate 64 is 5.3219. C₀ reconstructs 5.2479, while the tree reconstructs 9.5157.

User `61980` is a different case. C₀ accurately reconstructs a high peak at coordinate 118 and also gains substantially on short intervals.

#### Why C₀ loses

| User | True peak | C₀ reconstruction | Tree reconstruction |
|---|---:|---:|---:|
| 13654 | 20.8739 | 20.2150 | 20.8538 |
| 56744 | 20.7832 | 20.2150 | 20.7791 |
| 6246 | 22.8708 | 21.5586 | 21.9303 |
| 19577 | 20.7100 | 20.2150 | 20.7791 |
| 121655 | 23.5376 | 21.5586 | 21.9303 |

One extreme central gap can determine approximately half of all 8,256 query answers.

For user `13654`, coordinate 75 determines 4,028 intervals and explains approximately 96% of C₀'s net loss.

The interval-length decomposition makes the mechanism explicit.

| Stratum | Contribution to aggregate tree-minus-C₀ D |
|---|---:|
| Short | +0.000914011385 |
| Medium | −0.000631110254 |
| Long | −0.000535954271 |
| **Total** | **−0.000253053140** |

Removing C₀'s five worst tree comparisons reverses the mean sign to +0.0001081622. This sensitivity helps explain the inconclusive paired confidence interval.

### C₀ versus CalExp-Cbar

| Rank | User | Δ × 10⁶ | Dominant peak | Intervals owned |
|---|---:|---:|---:|---:|
| Best 1 | 104307 | +3926.83 | 95 | 3168 |
| Best 2 | 48784 | +3471.59 | 73 | 3740 |
| Best 3 | 48687 | +2758.50 | 30 | 3038 |
| Best 4 | 153072 | +2094.81 | 94 | 3230 |
| Best 5 | 56744 | +1843.82 | 79 | 1200 |
| Worst 1 | 133024 | −914.54 | 79 | 702 |
| Worst 2 | 8684 | −771.77 | 78 | 572 |
| Worst 3 | 1922 | −523.88 | 45 | 108 |
| Worst 4 | 1497 | −86.48 | 94 | 210 |
| Worst 5 | 44762 | −68.76 | 110 | 132 |

C₀ wins when its actual incoming history causes it to preserve a peak that later dominates many intervals. The benefit can be disproportionately concentrated after the decision block.

For user `104307`, C₀ reconstructs the coordinate-95 peak as 19.0070 against truth 19.0177. Cbar reconstructs that coordinate as 18.6210. Replacing only this C₀ block with Cbar's choice produces approximately 0.00385614 additional distortion on subsequent intervals.

For user `48784`, both methods reconstruct the principal peak similarly. An earlier Cbar overestimate at coordinate 30 instead contaminates later range maxima.

The worst cases reveal the limitation of greedily optimizing intervals ending at the current block.

| User | Current/past effect × 10⁶ | Subsequent effect × 10⁶ |
|---|---:|---:|
| 133024 | +113.19 | −1407.38 |
| 8684 | +7.59 | −568.46 |
| 1922 | +48.46 | −572.33 |
| 1497 | +4.89 | −183.29 |
| 44762 | +47.29 | −287.18 |

These measurements replace only the dominant decision block with Cbar's choice.

In all five cases, C₀'s immediate choice is beneficial, but the later consequence reverses the advantage. This is a genuine causal-horizon limitation.

The five largest wins account for **63.75% of the total net Cbar advantage**.

### Additional failure cases against strengthened RVQ

| Rank | Best user | Δ × 10⁶ | Worst user | Δ × 10⁶ |
|---|---:|---:|---:|---:|
| 1 | 7405 | +11014.05 | 184476 | −28488.58 |
| 2 | 106368 | +8188.53 | 44791 | −22764.51 |
| 3 | 5728 | +5943.07 | 6246 | −21241.83 |
| 4 | 7414 | +4911.22 | 121655 | −21226.78 |
| 5 | 64471 | +2590.61 | 46382 | −10644.65 |

All five largest losses involve a true dominant gap above C₀'s maximum refined reconstruction level of 21.558636.

For user `184476`, the true dominant peak is 23.5415. C₀ saturates at 21.5586, while joint RVQ reconstructs 23.7314. That coordinate owns 4,140 intervals.

The strengthened RVQ benefits from the additive range of residual codewords and substantially better exploitation of its available index combinations.

---

## 7. Hidden confounders and scientific limitations

### A. Calibration-tail coverage

The maximum log-gap is 21.930259 in CAL32 and approximately 23.5415 in DEV96.

- 13 screening users exceed the entire calibration sample's maximum.
- 15 screening users exceed C₀'s highest refinement reconstruction.
- C₀'s two refinement grids saturate at 20.214981 and 21.558636.

The resulting tail sensitivity is especially consequential under range-maximum distortion. This is sampling and representation sensitivity, with no detected leakage.

### B. Historical-state specificity

The frozen placebo preserves 70.21% of the actual-history advantage. Moreover, Placebo-Hist and CalExp-Cbar have almost identical aggregate D.

A substantial portion of the observed improvement can therefore arise from generic cross-block weighting.

### C. Reconstruction reversal has narrower implications

G5 establishes that pointwise reconstruction dominance does not guarantee lower range-query distortion.

It does not establish the superiority of C₀'s historical-state mechanism. The tree and strengthened RVQ findings reinforce that distinction.

### D. Original gate implementation deviates from R15-REV

`run_r15_p1.py` lines 905–908 and the experiment report incorrectly state that separate G6/G7 cutoffs were unavailable.

They are explicitly specified in `rounds/R15/reviews/R15_adversarial_review.md`, lines 673–674.

The original G6 implementation checks only positive mean differences. It omits the mandatory absolute improvement, relative improvement and favorable-user thresholds.

The G7 implementation also checks only simultaneous lower bounds in its final gate expression. Other execution and directional requirements must be independently adjudicated.

These defects do not change the final KILL verdict.

### E. Secondary erasure results

The secondary channel diagnostics reproduce, including the original CAL-selected rates.

| Method | IID D | Burst D |
|---|---:|---:|
| C₀ | 0.01570585 | 0.01287427 |
| CartesianTree-64 | **0.01568459** | **0.01266535** |
| CalExp-Cbar | 0.01577449 | 0.01310647 |
| Local-240 | 0.01594880 | 0.01331293 |

The \(k<4\) condition uses an additional scalar requantization of each method's reconstruction. Consequently, the resulting channel comparison partly measures that outer requantizer. It cannot rescue the failed clean-channel gates.

---

## 8. Final independent adjudication

| Gate | Exact registered requirement | Independently established evidence | Verdict |
|---|---|---|---|
| G1 | Valid split, exact 64-bit payload and 128-bit wire budget, causality, isolation | 32/96 disjoint users, all round-trips exact, prefix causality verified, zero prohibited accesses observed | **PASS** |
| G2 | Normalized discrepancy ≤10⁻⁹, zero SQLite mismatches, consistent float64 ties | 2.615963×10⁻¹⁵, zero predicate mismatches, deterministic registered tie rule | **PASS** |
| G3 | Δ≥0.0005, R≥5%, paired LB>0, disagreement≥10% | Δ=0.000230304, R=5.4617%, LB=0.000107008, disagreement=32.5893% | **FAIL** |
| G4 | Frozen reduction≥10%, elimination≥75%, block-0 difference zero | 8.2875%, 29.7893%, 0/96 | **FAIL** |
| G5 | E ratio≥1.05, D ratio≤0.90, ≥10 joint users, ≥5 witness users | 1.235634, 0.347612, 94 joint users, 96 verified witnesses | **PASS** |
| G6 | Every competitor Δ≥0.0010 and R≥10%, ≥60 favorable users versus strongest | Only 6/12 clear both margins, 46/96 favorable versus tree | **FAIL** |
| G7 | All simultaneous LBs>0, directional G5 intervals, ≤540 CPU-s, zero GPU and holdout access | 10/12 positive LBs, both G5 contrasts pass, 35.174684 CPU-s, zero GPU, zero prohibited accesses observed | **FAIL** |

The two simultaneous lower bounds responsible for statistical failure are:

- `CartesianTree-64`: **−0.001009357130**
- `CausalRVQ-64`: **−0.000758694335**

The adjudication does not depend on the exploratory strengthened competitors. G3 alone already establishes KILL.

---

## 9. Final disposition

### **UPHOLD KILL — R15-P1 / Blind-6**

The independently verified scientific findings are:

1. **The sufficient-statistic computation is valid.**
2. **The coordinatewise reconstruction/query reversal is real.**
3. **The proposed actual-history mechanism fails its registered effect-size and placebo requirements.**
4. **CartesianTree-64 is a legitimate 64-bit causal competitor with lower observed mean distortion.**
5. **The original greedy RVQ baseline materially understates the available competitive performance.**

The strongest adversarial finding is the independently verified **0.002303065514** mean distortion achieved by joint-search RVQ using the original frozen codebooks and unchanged 64-bit budget.

**Confirmation authorization remains denied.** No confirmation extraction, evaluation, retraining or additional confirmation allocation is scientifically justified by these results.

All 17 locked holdouts remained unopened during this audit. No repository files were written, no Git operations were performed, and no unrelated test suites were executed.