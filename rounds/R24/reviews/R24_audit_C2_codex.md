# R24-C2 independent forensic audit

**Verdict — UPHOLD `KILL_STOP-SCIENTIFIC (S3_INSUFFICIENT_MARGIN, GREEDY_DOMINATED)`**, with a narrower scientific interpretation and documented protocol deviations.

H1's failure survives independent implementation checks, alternative plateau-credit definitions, equal-block-count comparisons and correction of the evaluation seed.

The most important new finding is that **greedy's navigation advantage is genuine, but the report misidentifies its mechanism**. The measured advantage over H0 comes overwhelmingly from preserving traversable endpoints. The evidence does not establish superior recovery of disconnected room-to-room corridors.

All verification was performed in memory using the specified frozen Python interpreter and CPU environment. No Git commands were run, no workspace files were written, and no locked confirmation holdouts were inspected or opened.

---

## 1. Stage-gate audit

| Gate | Independent finding | Assessment |
|---|---|---|
| S1 — Archive identity | Exact SHA-256 match, 44 maps | PASS |
| S1 — Crop identity | Eight distinct families, eight unique reconstructed crop hashes | PASS |
| S1 — Eligibility | Original density criterion infeasible, additional undocumented deviations | QUALIFIED |
| S1 — Halo greedy | 844 brute-force candidate comparisons, all exact | PASS |
| S2 — H1 implementation | Independent plateau relabeling reproduced all eight score arrays and rankings | PASS |
| S2 — Wire format | 120/120 streams reconstructed, zero budget violations or false-free voxels | PASS |
| S3 — Navigation | 720/720 rows reproduced, 59,789 paths replayed, zero collisions | PASS |
| S3 — Sampling | Seed differs from review, corrected-seed sensitivity preserves outcome | QUALIFIED |
| S3 — Scientific margin | −4.9167 pp against H0, +1.2917 pp against H2a | **KILL** |
| S4 — Greedy comparison | +7.7500 pp over H1 at 1.6505× selector CPU | **KILL** |
| S4 — Region robustness | H1 exceeds H2a by +0.8333 pp | PASS |
| S5 — Accounting and delivery | CPU accounting consistent, some provenance limitations | QUALIFIED |

S4/S5 correctly retain `POST_KILL_DIAGNOSTIC_ONLY` status.

## 2. Dataset integrity and selection

### Archive and crop verification

Independently computed SHA-256 of the specified 41,836,974-byte archive:

```text
f3059ab31472bcb2e34020602fb2d3df4b8552904b1dbadf18e819919aef19e7
```

It matches the manifest and expected digest exactly. The alphabetical list of 44 `.3dmap` files also matches.

I reconstructed the eight occupancy grids directly from archive coordinates and verified their complete SHA-256 digests, origins, dimensions, mixed-block counts, connected components, reachable-pair counts and coarse retention.

| Map | Family | Free fraction | Eligible windows | Mixed blocks | Crop SHA-256 prefix |
|---:|---|---:|---:|---:|---|
| 0 | A1 | 0.932907 | 1 | 754 | `96e019355a74` |
| 1 | BA1 | 0.941036 | 7 | 743 | `c1f1ec411763` |
| 2 | BB1 | 0.929722 | 8 | 645 | `128d996410f1` |
| 3 | BC1 | 0.920555 | 3 | 897 | `7c80791ac870` |
| 4 | C1 | 0.905678 | 62 | 1,170 | `3cec447715ed` |
| 5 | Complex | 0.944519 | 2 | 632 | `d5dd04fa3b27` |
| 6 | DA1 | 0.941959 | 2 | 639 | `346639dab188` |
| 7 | DB1 | 0.883869 | 3 | 1,106 | `13efdba6a1ef` |

All eight full hashes match [map_selection.csv](experiments/R24-C2_3d_percolation_warframe/map_selection.csv).

### Was the eligibility adjustment cherry-picking?

**I found no selector-dependent selection logic or evidence of performance-based cherry-picking.**

I independently scanned the aligned windows across all 44 public maps. The maximum occupied fraction was **0.15254974**. Consequently, no aligned crop could satisfy the original minimum occupied fraction of 0.20.

Relaxing the free-fraction ceiling was empirically justified. Nevertheless, the report's statement that this was the only adjustment is inaccurate.

Three additional issues emerged from [the selection code](experiments/R24-C2_3d_percolation_warframe/run_r24_c2.py#L1045).

1. **Family representatives.** The runner scans a hardcoded list of first representatives from 18 filename families. Literal alphabetical selection after relaxing the density condition would begin A1–A5 and BA1–BA3. Family diversification is scientifically defensible, but changes the registered selection procedure.
2. **Additional mixed-block cutoff.** The runner requires at least 400 mixed blocks. Removing this cutoff leaves the eight selected medians unchanged.
3. **Occupied bounding-box violation.** The runner uses the occupied minimum and the full map dimensions as its scanning bounds. Complex has an occupied Y extent of only 54 voxels, from 50 through 103. Its selected crop extends through 113. Therefore, Complex has **zero** valid windows under a strict occupied-bounding-box interpretation.

The last issue is real but does not drive the verdict. Excluding Complex gives:

| Uniform `B_mid` contrast | Eight maps | Without Complex |
|---|---:|---:|
| H1 − H0 | −4.917 | −4.905 |
| H1 − H2a | +1.292 | +1.476 |
| Greedy − H1 | +7.750 | +7.905 |
| Greedy − H0 | +2.833 | +3.000 |

All values are percentage points.

The selection is reproducible and selector-blind in the supplied source. Historical preflight decisions cannot be independently dated from these artifacts alone. The experiment should be described as an **empirically amended pilot**.

## 3. Independent statistical reconstruction

I verified the complete factorial structure of [selector_results.csv](experiments/R24-C2_3d_percolation_warframe/selector_results.csv):

\[
8 \times 5 \times 3 \times 3 \times 2 = 720
\]

Every cell contains 100 evaluation pairs. All 720 keys are unique. Navigation and connectivity fractions agree exactly with their integer counts.

For each contrast, I independently averaged within map, formed paired map-level differences, and resampled eight maps with replacement 1,000 times using seed 24400. The reported percentile confidence intervals are reproducible.

### Numerical agreement

| Verification | Maximum absolute difference |
|---|---:|
| 120 contrast rows, unrounded versus stored | 0.000050 pp |
| 240 bootstrap endpoints, unrounded versus stored | 0.000050 pp |
| CSV and JSON contrast fields at published precision | **0.000000** |
| Aggregate navigation/connectivity percentages | 0.00003334 pp |
| Aggregate block counts and bytes | 0.005 |
| IoU/F1 aggregates from six-decimal CSV inputs | 0.000000625 |
| IoU/F1 aggregates from reconstructed grids, published precision | **0** |
| Mean encoder CPU from CSV | 0.000000197 s |
| Total encoder CPU from CSV | 0.00000157 s |

All 1,500 compared numerical contrast fields across [summary_contrasts.csv](experiments/R24-C2_3d_percolation_warframe/summary_contrasts.csv) and [pilot_summary.json](experiments/R24-C2_3d_percolation_warframe/pilot_summary.json) reproduce exactly at their stored precision.

The small unrounded discrepancies are consistent with serialization precision.

### Recomputed aggregate navigation success

Each cell gives uniform / octant-balanced success percentages.

| Budget | H0 | H2b | H2a | H1 | H_greedy |
|---|---:|---:|---:|---:|---:|
| Low | 81.79 / 77.04 | 82.00 / 77.71 | 79.29 / 73.67 | 79.67 / 74.42 | **82.63 / 77.58** |
| Mid | 86.08 / 83.33 | 86.46 / 83.13 | 79.88 / 74.79 | 81.17 / 75.63 | **88.92 / 85.08** |
| High | 91.79 / 88.67 | 92.08 / 89.33 | 81.79 / 76.58 | 83.42 / 78.54 | **94.83 / 92.21** |

### Decisive `B_mid` contrasts

| Sampling | Contrast | Difference, pp | Bootstrap 95% CI | W/T/L |
|---|---|---:|---:|---:|
| Uniform | H1 − H0 | −4.9167 | [−6.2917, −3.6656] | 0/0/8 |
| Uniform | H1 − H2b | −5.2917 | [−6.8344, −3.8323] | 0/0/8 |
| Uniform | H1 − H2a | +1.2917 | [+0.5417, +2.0000] | 5/3/0 |
| Uniform | Greedy − H1 | **+7.7500** | [+5.5406, +10.3344] | 8/0/0 |
| Uniform | Greedy − H0 | **+2.8333** | [+1.3750, +5.2917] | 8/0/0 |
| Octant | H1 − H2a | +0.8333 | [+0.3333, +1.3333] | 6/1/1 |
| Octant | Greedy − H1 | +9.4583 | [+6.0000, +13.1260] | 8/0/0 |
| Octant | Greedy − H0 | +1.7500 | [−0.1250, +4.6250] | 5/1/2 |

The original gate arithmetic is correct. The octant-balanced greedy-versus-H0 confidence interval includes zero, limiting the strength of that particular claim.

With eight deliberately selected maps, these bootstrap intervals characterize variation within the pilot sample. They cannot establish population-wide generalization.

## 4. Was H1 hobbled by its implementation?

**No material implementation defect was found in the joint-plateau calculation.**

I implemented an independent reference using full-volume `ndimage.label` at each relevant squared-clearance level. This uses a different algorithm from the runner's incremental union-find sweep.

For each level, I independently identified the strictly higher-clearance components, connected equal-level plateaus, adjacent component volumes, participating mixed blocks and saddle credits.

The weighted credit is

\[
w(P)=\sum_{i<j}V_iV_j
=\frac{(\sum_i V_i)^2-\sum_iV_i^2}{2}.
\]

The implemented H1 distributes this credit equally among distinct participating mixed blocks.

The independently reconstructed H1 and H2a score arrays and rankings matched **exactly across all eight maps**.

### Important implementation qualifications

- The synchronous plateau evaluation correctly avoids within-level raster-order dependence.
- Map 0's reflected score array has `max_abs_diff = 0`.
- Equal-score tie-breaking favors greater free count and subsequently smaller block ID. The final selection is therefore not completely reflection invariant. On A1, reflecting the map changed one selected block at the original 116-block cutoff.
- Separate plateaus connecting the same higher-level components can receive overlapping credit. H1 is a surrogate ranking heuristic, not an exact marginal reachable-pair objective.
- H2a uses `number_of_adjacent_components − 1` as its unweighted credit. A literal one-credit-per-plateau definition differs for multiway merges.
- H2b ranks by **maximum** within-block clearance, then mean clearance, despite its local-min-clearance name.

These distinctions matter when describing the methods.

### Independent sensitivity experiments

All controls used the original evaluation queries and were performed entirely in memory.

| H1/control definition | A1 uniform | C1 uniform | Eight-map uniform |
|---|---:|---:|---:|
| Original split-credit H1 | 77.67% | 76.67% | 81.17% |
| Unsplit plateau credit | 78.33% | 76.67% | 81.17% |
| Reverse final block-ID tie-break | 77.67% | 76.67% | — |
| Literal unit-credit H2a | 75.00% | 76.67% | 80.04% |
| H0 | 81.33% | 80.33% | 86.08% |
| H_greedy | 82.33% | 91.33% | 88.92% |

Unsplit plateau credit produced exactly the same aggregate uniform success as the supplied H1. It increased octant success slightly, from 75.625% to 75.833%.

**Neither the credit split nor the examined tie-breaking choice explains H1's failure.**

### Equal-block-count control across all eight maps

I forced H0, H1 and greedy to use the same per-map reference count \(k=\mathrm{round}(0.15M)\), independently of their compressed lengths.

| Selector | Uniform success | Octant success |
|---|---:|---:|
| H0 | 84.000% | 80.583% |
| H1 | 81.375% | 75.667% |
| H_greedy | **87.458%** | **83.417%** |

At equal counts:

- H1 − H0 = **−2.625 pp**, CI [−4.126, −1.041].
- Greedy − H0 = **+3.458 pp**, CI [+2.375, +4.876].
- Greedy − H1 = **+6.083 pp**.

Some H1 prefixes exceed their original byte budgets in this diagnostic. That is intentional for isolating block-count effects.

H1 suffers a substantial compression penalty, but its disadvantage persists after removing that penalty.

## 5. Greedy exactness, serialization and collision audit

### Independent full-volume greedy verification

On Map 0/A1, I compared the local-halo implementation against fresh full \(64^3\) EDT calculations and six-connected component labeling.

| Check | Comparisons | Maximum error |
|---|---:|---:|
| Registered D₀/D₁₀ probes | 20 | 0 |
| Exhaustive D₀ mixed-block candidates | 754 | 0 |
| Additional probes at seven refinement depths | 70 | 0 |
| Realized greedy score transitions | 299 | Within floating-point tolerance |

The 844 candidate probes cover 2,532 integer radius-specific marginal comparisons.

The two-voxel halo is geometrically sufficient for the tested `EDT >= r` thresholds through \(r=3\). The cached-root refresh and root deduplication logic behaved correctly.

### Canonical payload verification

I independently built the binary representation using the 16-byte header, 512-byte coarse bitmap, sorted little-endian block IDs, eight-byte occupancy bitmaps and level-6 zlib compression.

I also exhaustively evaluated every prefix length of the generated selector orders.

| Audit item | Result |
|---|---:|
| Reconstructed canonical streams | 120/120 |
| Exact agreement with runner's selected prefixes | 120/120 |
| Budget violations | 0 |
| Maximum unused budget | 10 bytes |
| False-free voxels | 0 |
| Observed non-monotonic compressed-length transitions | 26 |

One engineering caveat remains. The binary search plus 25-prefix scan and greedy's 15-overbudget stopping rule do not constitute a general proof of globally maximal prefix length. The exhaustive check found no incorrect choice among the generated orders.

### Navigation replay

Using the supplied A* routine with independently reconstructed decoded grids, I regenerated the evaluation pairs and replayed every recorded condition.

- **72,000** navigation trials.
- **59,789** connected paths.
- **59,508** successful trials.
- **281** connected paths exceeding the stretch criterion.
- **0 collisions**.
- All 720 recorded connectivity counts, success counts and mean stretches reproduced.

I additionally checked that every decoded traversability mask was a subset of the corresponding true traversability mask.

The conservative decoder provides a sound collision-safety property within this voxelized evaluation model.

### Evaluation seed discrepancy

[Section 4 of the review](rounds/R24/reviews/R24_adversarial_review.md#L62) specifies `24200 + map_idx`.

[The runner](experiments/R24-C2_3d_percolation_warframe/run_r24_c2.py#L1386) instead uses:

```python
24200 + map_idx * 10 + radius
```

I reran all five selectors at `B_mid` using the literal registered seed.

| Selector | Recorded seed | Registered seed |
|---|---:|---:|
| H0 | 86.083% | 86.458% |
| H2b | 86.458% | 87.083% |
| H2a | 79.875% | 80.917% |
| H1 | 81.167% | 81.333% |
| H_greedy | 88.917% | 89.042% |

The corrected-seed greedy gain over H0 is **+2.583 pp**, CI [+1.249, +4.125]. H1 still fails both S3 margins, and greedy still exceeds H1 by +7.708 pp.

This deviation does not overturn the verdict.

## 6. Is the +2.83 pp IoU inversion genuine?

**Yes. The aggregate advantage survives block-count matching. C1's +11 pp advantage is partly amplified by compression.**

### Original equal-byte-cap comparison

| Metric at `B_mid` | H0 | H1 | H_greedy |
|---|---:|---:|---:|
| Mean actual bytes | 1,321.125 | 1,321.500 | 1,320.875 |
| Mean refined blocks | 167.75 | 114.75 | 153.25 |
| Occupancy IoU | **0.463367** | 0.412863 | 0.446442 |
| Uniform navigation | 86.083% | 81.167% | **88.917%** |
| Selector CPU, s/map | 0.002037 | 1.344213 | 2.218666 |

Greedy achieves higher uniform navigation success despite lower occupancy IoU and 14.5 fewer refined blocks on average.

### Stronger control — Equal counts within both byte budgets

For each map, I truncated both selectors to the smaller of their two original `B_mid` prefix counts. Both streams remain within the original target budget.

| Metric | H0 | H_greedy |
|---|---:|---:|
| Mean actual bytes | 1,227.25 | 1,311.125 |
| Occupancy IoU | **0.451913** | 0.445671 |
| Uniform navigation | 85.417% | **88.458%** |
| Octant navigation | 82.208% | **84.917%** |

Greedy retains:

- **+3.042 pp uniform**, CI [+2.042, +4.417].
- **+2.708 pp octant**, CI [+1.208, +4.917].

The selectors use different compressed lengths in this control, so it isolates prefix count rather than equal actual byte consumption. Together with the original byte-capped experiment, it rules out a simple more-blocks explanation.

### C1 decomposition

| C1 comparison | Blocks | Bytes | Occupancy IoU | Uniform success |
|---|---:|---:|---:|---:|
| H0 | 175 | 1,269 | 0.38368 | 80.33% |
| Greedy, equal count | 175 | 1,193 | 0.37291 | 87.67% |
| Greedy, original cap | 200 | 1,271 | 0.37908 | 91.33% |

The original +11.00 pp decomposes into:

- **+7.33 pp** retained at equal block count.
- **+3.67 pp** gained from the additional 25 greedy blocks enabled by its compressed representation.

Greedy's C1 advantage is consequently real and partly compression-assisted.

Removing C1 entirely leaves an aggregate uniform greedy gain of **+1.667 pp**, CI [+1.238, +2.143], across the other seven maps. The aggregate finding survives, although C1 contributes substantially to its magnitude.

## 7. The genuine scientific finding

This is where I disagree most strongly with the interpretation in [PILOT_REPORT.md §6](experiments/R24-C2_3d_percolation_warframe/PILOT_REPORT.md#L130).

I independently classified every `B_mid` query according to whether it failed because:

- At least one endpoint lacked decoded clearance.
- Both endpoints were traversable but belonged to different components.
- A connected path exceeded the stretch cap.

### Uniform queries, 2,400 per selector

| Outcome | H0 | H1 | H_greedy |
|---|---:|---:|---:|
| Endpoint unavailable | 327 | 443 | **259** |
| Endpoints in separate components | 0 | 1 | **0** |
| Stretch failure | 7 | 8 | 7 |
| Success | 2,066 | 1,948 | **2,134** |

The entire aggregate **68-success advantage** of greedy over H0 is accounted for by the reduction from 327 to 259 unavailable-endpoint failures.

The same phenomenon occurs on C1:

| C1 uniform outcome | H0, 175 blocks | Greedy, 175 blocks | Greedy, 200 blocks |
|---|---:|---:|---:|
| Endpoint unavailable | 59 | 37 | 26 |
| Traversable but disconnected | 0 | 0 | 0 |
| Successful | 241 | 263 | 274 |

The claim that the C1 result directly demonstrates recovery of multi-room separation is unsupported by these query outcomes.

The results instead support a narrower and useful principle:

> **Under conservative blockwise occupancy transmission, allocating refinements according to their marginal effect on decoded clearance-aware reachability can preserve more usable navigation endpoints than maximizing recovered free-voxel count, even when conventional occupancy IoU decreases.**

There is a mathematical reason this can happen. If one connected component of size \(V\) dominates a decoded map, adding \(m\) traversable voxels to that component increases its unordered reachable-pair count by

\[
\Delta P=Vm+\frac{m(m-1)}{2}.
\]

The objective can therefore reward expanding an already connected region. It need not be discovering or reconnecting bottlenecks.

This is consistent with the observed endpoint statistics.

### Supermodularity qualification

I reproduced the reported H1 diagnostic, including the 685 of 918 selected blocks with zero initial radius-3 marginal gain and the 30 associated with newly solved paths.

However, the implementation counts proximity to successful paths using a Chebyshev neighborhood. It does not establish that removing each counted block would destroy the path, or that the relevant marginal gain increased.

Those counts are suggestive evidence of possible complementary refinements. They do not independently prove corridor supermodularity.

## 8. Compute accounting, holdouts and artifact integrity

| Item | Finding |
|---|---|
| Recorded wall time | 169.2625 s |
| Recorded CPU time | 169.1094 s |
| Recorded CPU minutes | 2.8185 / 15.0 |
| Recorded GPU minutes | 0.0 |
| Greedy mean selector CPU | 2.218666 s/map |
| Independent replay greedy mean | 2.320 s/map |
| Runner's reported locked holdouts | 0/18 |
| Independent audit holdouts opened | **0/18** |

The [CPU ledger](experiments/R24-C2_3d_percolation_warframe/cpu_charge.jsonl) agrees with the JSON stage records. Every recorded cumulative stage time satisfies its review cap.

The runner contains no GPU computation or holdout-loading path. Its recorded CPU-to-wall ratio is consistent with single-thread execution. My audit environment also reported one process thread.

Three accounting qualifications apply:

- GPU usage and holdout access are declared constants in the runner. The supplied artifacts contain no independent historical GPU telemetry or filesystem-access trace. Source inspection and accounting support the declarations, but cannot prove historical process behavior beyond those records.
- Greedy's 2.2187 seconds measures selector initialization and selection through the chosen prefix. Repeated compression checks and additional stopping steps are excluded. It is not a complete end-to-end encoding latency.
- The S5 timer stops before final artifact serialization. Archive and crop digests are present, but the experiment directory lacks a separate comprehensive output-digest manifest.

I also verified that the existing cached Python bytecode agrees with the supplied source. The generated report body reproduces exactly through its verdict section. Section 6 is additional narrative outside the runner's generated report body.

---

## Final adjudication

| Question | Finding |
|---|---|
| Was H1 defeated by a broken saddle implementation? | **No** |
| Does H1 recover with unsplit plateau credit? | **No** |
| Does H1 recover at equal block counts? | **No** |
| Is greedy's local-halo calculation exact on independent tests? | **Yes** |
| Is the occupancy-IoU inversion robust to count matching? | **Yes** |
| Is C1's +11 pp entirely attributable to packing? | **No. Approximately 3.67 pp is packing-assisted.** |
| Does the experiment establish a general pore-throat or corridor-reconnection law? | **No** |
| Does the scientific kill survive the identified deviations? | **Yes** |

**Final verdict: UPHOLD `KILL_STOP-SCIENTIFIC (S3_INSUFFICIENT_MARGIN, GREEDY_DOMINATED)`.**

Retain the greedy-versus-IoU inversion as a credible exploratory finding. Restrict its interpretation to clearance-aware navigability and endpoint preservation on these eight amended-pilot crops. The evidence does not justify a universal percolation law, general Pareto dominance, or a claim that decoded-map greedy has demonstrated superior multi-room reconnection.