# R16-C2 · KILL

G1 **PASS** | G2 **PASS** | G3 **KILL** | G4 **KILL** | G5 **PASS** | G6 **KILL** | G7 **KILL**

Search and weighting helped within RVQ. The gain over the optimized Cartesian tree was only **0.67%** on full-range ALL. RVQ won 64 of 96 users, yet the mean reduction missed both practical thresholds and its confidence interval included zero. On IN, both corrected ranges fell short of 5%. On TAIL, RVQ had higher mean loss despite winning six of nine users. Neither WISDM workload produced a single subject win.

CAL32 selected **B = 16** at 0.6547 ms encoder p95 per user. The tree took 0.4281 ms, fixing the ceiling at **0.8561 ms**. Prospective p95 was **0.6359 ms** for B = 16 and 9.4453 ms for exhaustive search. G6 also requires G3 through G5. No diagnostic can rescue a failed gate.

## Paired comparisons

Positive gains favor RVQ. The last column counts strict wins against the aggregate winner. Intervals use 20,000 paired whole-unit resamples with seed 160404. Each draw reselects the best mean classical loss.

| Range or workload | Comparator | RVQ D | Comparator D | Gain % | Δ [95% CI] | Wins |
|---|---|---:|---:|---:|---:|---:|
| full/ALL | FullTail-CartesianTree-64-Opt | 0.0028573 | 0.0028766 | 0.67 | 0.0000193 [-0.0008472, 0.0007034] | 64/96 |
| full/IN | FullTail-CartesianTree-64-Opt | 0.0024988 | 0.0026269 | 4.88 | 0.0001281 [-0.0003746, 0.0004628] | 58/87 |
| full/TAIL | FullTail-CartesianTree-64-Opt | 0.0063226 | 0.0052906 | -19.51 | -0.0010320 [-0.0094234, 0.0050196] | 6/9 |
| extrap/ALL | FullTail-CartesianTree-64-Opt | 0.0028574 | 0.0028766 | 0.67 | 0.0000192 [-0.0008473, 0.0007032] | 64/96 |
| extrap/IN | FullTail-CartesianTree-64-Opt | 0.0024989 | 0.0026269 | 4.87 | 0.0001279 [-0.0003746, 0.0004627] | 58/87 |
| extrap/TAIL | FullTail-CartesianTree-64-Opt | 0.0063226 | 0.0052906 | -19.51 | -0.0010320 [-0.0094234, 0.0050196] | 6/9 |
| native/ALL | FullTail-CartesianTree-64-Opt | 0.0030759 | 0.0028508 | -7.89 | -0.0002250 [-0.0011006, 0.0003438] | 62/96 |
| native/IN | FullTail-CartesianTree-64-Opt | 0.0024757 | 0.0026254 | 5.70 | 0.0001497 [-0.0003855, 0.0004731] | 59/87 |
| native/TAIL | FullTail-CartesianTree-64-Opt | 0.0088774 | 0.0050295 | -76.51 | -0.0038479 [-0.0108599, 0.0002375] | 3/9 |
| timestamp_gap | TwoHalfMax-64-FullTail | 0.0259594 | 0.0012162 | -2034.51 | -0.0247432 [-0.0279033, -0.0213099] | 0/18 |
| acceleration_amplitude | FullTail-CartesianTree-64-Opt | 0.0137481 | 0.0012953 | -961.36 | -0.0124527 [-0.0167074, -0.0085828] | 0/18 |
| full/ALL, B=256 | FullTail-CartesianTree-64-Opt | 0.0026448 | 0.0028766 | 8.06 | 0.0002317 [-0.0006083, 0.0008921] | 71/96 |
| full/ALL, matched | FullTail-CartesianTree-64-Opt | 0.0028573 | 0.0028766 | 0.67 | 0.0000193 [-0.0008452, 0.0007034] | 64/96 |
| full/ALL search | Joint-Search RVQ B=1 | 0.0028573 | 0.0063127 | 54.74 | 0.0034555 [0.0021810, 0.0048645] | 79/96 |
| full/ALL weighting | Joint-Search RVQ-Unweighted | 0.0028573 | 0.0096589 | 70.42 | 0.0068016 [0.0055172, 0.0080101] | 92/96 |
| full/IN weighting | Joint-Search RVQ-Unweighted | 0.0024988 | 0.0095001 | 73.70 | 0.0070013 [0.0059992, 0.0080583] | 84/87 |

G3 requires 10% gain, Δ ≥ 0.000200 and 60 user wins. G4 requires at least 48 IN users and 5% on full and extrapolated IN and extrapolated ALL. G5 requires 10% over greedy on ALL and 3% over unweighted on ALL and IN. G7 requires 5% and 13 subject wins on each workload. Each improvement requires a positive lower Δ bound.

The tree selected widths **8, 7, 6, 5, 5, 4, 3** in all ranges. On full/ALL the charged scalar allocator scored 0.0060237. The uncharged oracle scored 0.0011539. Its allocation is unavailable to a 64-bit decoder, so that comparison cannot decide G3. The native upper endpoint was 21.930259, distinct from the prespecified 21.5 stratum cutoff.

## Audit

- G1 used SHA-verified CAL32 and PROSP96 ranks 256–351. The manifest certifies sealed disjointness. Direct ID checks exclude CAL32 and historical DEV overlap. Firewall events total 0.
- G2 used 8 payload and 8 header bytes per block. Each stream has 1,088 within-block and 7,168 cross-block intervals, giving 8,256 per user and 792,576 across 96. D averages clipped absolute SQL maximum errors divided by 32. E averages absolute sample errors.
- SQLite checked 30,910,464 prospective decoded maxima. Mismatch count 0, maximum difference 0.0. Round-trip and block permutation maximum errors were 0.0 and 0.0. Only C_0 uses past blocks at encoding.
- Exact versus greedy had 0 surrogate violations, including 3,072 full-range prospective subvectors tested. After R15 weighted Lloyd training, low-use entries in both books were reserved for endpoints and residual shifts. Native measures CAL support with the same reservation rule.
- The tree sends 26 topology and 38 value bits. The scalar coder sends a 4-bit pattern and 60 value bits, minimizing true local range loss over 16 DP-trained profiles with nearest scalar encoding. Oracle-Alloc-64 optimizes a weighted surrogate with uncharged widths and is ineligible.
- The primary panel retains all six valid classical methods. Matched results also restrict to methods under the common CAL and deployment ceiling. The timing CSV gives algorithmic operation counts for the stated kernels only and cumulative process peak RSS. Latency includes framing and reconstruction, with 15 samples maximum buffering.
- WISDM used subjects 1633–1650 only, averaging A and B per subject. The first 129 contiguous records give 128 gaps in µs and 128 endpoint magnitudes in mm/s². Both use log₂(1 + value) clipped to [0,32] with frozen full-range tables.
- A separate check reproduced 440 confidence intervals from the exported losses across 11 populations. The timing CSV counts repeated first-stage minimum scans in its RVQ comparison bound. These are analytical kernel counts. The reported latencies measure the complete codec paths.
- CPU 59.277 s and wall 73.049 s including a 4 s preflight allowance and the independent CSV check. GPU 0.00 minutes. All results concern the registered development populations only.
