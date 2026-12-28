# Blind-6 · R15-P1 · KILL

DEV screening only. All seven gates are required.

| Gate | Result | Evidence |
|---|---|---|
| G1 | PASS | 32 CAL and 96 DEV users, no overlap, 128 gaps each. Both hashes match. All 184,320 shared candidates and all selected payloads decode exactly. |
| G2 | PASS | Maximum user score discrepancy 2.616e-15. 0 SQL predicate mismatches in 50,724,864 checks. Zero inconsistent ties. |
| G3 | FAIL | Δ 0.000230304, R 5.4617%, 95% CI [0.00010700775081812629, 0.0003773969448971989], decisions differ on 219/672 (32.589%). |
| G4 | FAIL | Cross loss falls 8.288%. Placebo eliminates 29.789% of gain. Block 0 changes for 0/96 users. |
| G5 | PASS | E ratio 1.235634, D ratio 0.347612, 94 joint users, 96 distinct witness users. |
| G6 | FAIL | Positive Δ for 11/12 competitors. |
| G7 | FAIL | Positive simultaneous lower limits for 10/12 competitors. |

No separate G6/G7 cutoffs supplied. G6 requires lower mean D than every primary competitor. G7 requires every adjusted lower bound > 0.

G3 requires Δ ≥ 0.0005, R ≥ 5%, positive lower limit and disagreement ≥ 10%. G4 requires ≥ 10% reduction and ≥ 75% elimination. G5 requires E ratio ≥ 1.05, D ratio ≤ 0.90, ≥ 10 users meeting both and ≥ 5 witness users.

## Causal comparison

All methods use 64 source bits and four 16-bit headers per block. D averages clipped absolute range-maximum error divided by 32 over 8,256 intervals per user. E is gap MAE in log₂ seconds. Strata are conditional means for lengths 1–16, 17–64 and 65–128. Δ is competitor D minus C₀ D. R divides Δ by competitor D. Paired percentile intervals use 20,000 resamples of 96 users with seed 20261228 and tails 0.025/12 and 1−0.025/12.

| Method | D | E | Short | Medium | Long | Δ | R | Simultaneous CI for Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| C_0 | 0.00398640 | 0.41551839 | 0.00467377 | 0.00313706 | 0.00508387 | — | — | — |
| CartesianTree-64 | 0.00373334 | 1.44656236 | 0.00858771 | 0.00191049 | 0.00295654 | -0.00025305 | -6.778% | [-0.00100936, 0.00043519] |
| CalExp-Cbar | 0.00421670 | 0.41609589 | 0.00481613 | 0.00335853 | 0.00541372 | 0.00023030 | 5.462% | [0.00006523, 0.00045530] |
| Local-240 | 0.00448782 | 0.40482294 | 0.00476127 | 0.00374525 | 0.00575091 | 0.00050143 | 11.173% | [0.00024814, 0.00077504] |
| MagRank-240 | 0.00465417 | 0.49407636 | 0.00669216 | 0.00338726 | 0.00535253 | 0.00066777 | 14.348% | [0.00034887, 0.00103229] |
| CausalRVQ-64 | 0.00493821 | 0.40709956 | 0.00549428 | 0.00450967 | 0.00529798 | 0.00095181 | 19.274% | [-0.00075869, 0.00240033] |
| TwoHalfMax-64 | 0.00494896 | 0.44323468 | 0.00618433 | 0.00393697 | 0.00587067 | 0.00096257 | 19.450% | [0.00046725, 0.00151342] |
| SuffixMaxStack-64 | 0.00642531 | 1.62363779 | 0.01642255 | 0.00345337 | 0.00322826 | 0.00243891 | 37.958% | [0.00081325, 0.00452222] |
| RiceDPCM-64 | 0.00700928 | 0.42994676 | 0.00625309 | 0.00597182 | 0.00982902 | 0.00302288 | 43.127% | [0.00183633, 0.00446773] |
| MagWeight-SQ | 0.00872523 | 0.30855565 | 0.00728129 | 0.00831481 | 0.01090186 | 0.00473883 | 54.312% | [0.00368948, 0.00585102] |
| SQ4-MaxOpt | 0.00874213 | 1.30657784 | 0.01587070 | 0.00636624 | 0.00698680 | 0.00475574 | 54.400% | [0.00252252, 0.00784415] |
| GapMAE-240 | 0.01146794 | 0.33627961 | 0.01023275 | 0.01129147 | 0.01297326 | 0.00748154 | 65.239% | [0.00646082, 0.00857278] |
| SQ4-ReconOpt | 0.01609100 | 0.25816488 | 0.00948179 | 0.01552301 | 0.02337724 | 0.01210460 | 75.226% | [0.00929191, 0.01551801] |

## Mechanism checks

Cross loss averages the 7,168 intervals spanning blocks. The frozen intervention uses C₀ incoming reconstructions. Each placebo run substitutes one unrelated CAL history per user, cycling through 16 donors by row offset. Closed trajectories propagate the emitted blocks.

| State | Actual | Local | Placebo | Gain retained |
|---|---:|---:|---:|---:|
| Frozen | 0.003754834 | 0.004094138 | 0.003855910 | 70.211% |
| Closed | 0.003754834 | 0.004383276 | 0.004013151 | 58.896% |

G5 paired 95% intervals are [0.07388770863252392, 0.08476543432660757] for E(C₀) − E(MAE) and [0.006762256833832959, 0.008230945230201795] for D(MAE) − D(C₀). The witness search stops at the first verified pair per user. 66 use canonical candidates. Any remaining pairs vary one legal refinement field. Each hex string contains eight big-endian payloads. These are existence checks on DEV, separate from inference.

## Additional diagnostics

| Method | D | E | Short | Medium | Long |
|---|---:|---:|---:|---:|---:|
| Placebo-Hist | 0.00421634 | 0.41507892 | 0.00485147 | 0.00336661 | 0.00536302 |
| FixedThresh-Bitmap-64 | 0.04025369 | 0.77932224 | 0.02591481 | 0.03952613 | 0.05503064 |
| Lookahead-C1 | 0.00365093 | 0.41952583 | 0.00437639 | 0.00275245 | 0.00481346 |
| Lookahead-C2 | 0.00364907 | 0.42011269 | 0.00438857 | 0.00274763 | 0.00480464 |

Bitmap disagreement on four fixed CAL thresholds is 0.000000%. Its continuous D uses decoded bin medians. C1 and C2 are noncausal lookahead diagnostics with receding beam width 4. Beam search gives no guarantee of optimality.

Each erasure condition uses 16 paired 32-packet traces per user with stationary loss 8%. Burst exit probability is 1/4. Systematic GF(256) RS(4,k) uses two bytes per shard and two header bytes. Each method and channel selects k on CAL. For k below 4 the encoder re-quantizes that method’s reconstruction with a k-bit CAL maximum-weighted scalar table. Unrecoverable blocks use the CAL gap median. Competitors are the three lowest clean DEV D values.

| Method | IID k | IID D | Burst k | Burst D |
|---|---:|---:|---:|---:|
| C_0 | 3 | 0.01570585 | 4 | 0.01287427 |
| CartesianTree-64 | 3 | 0.01568459 | 4 | 0.01266535 |
| CalExp-Cbar | 3 | 0.01577449 | 4 | 0.01310647 |
| Local-240 | 3 | 0.01594880 | 4 | 0.01331293 |

## Reproduction and scope

CAL chose within-cell refinement, self_pass2 histories and MagRank shift 1. Self-consistency uses two CAL history refreshes. SQ4-MaxOpt alternates midpoint thresholds and interval-multiplicity weighted medians. RVQ trains with full CAL multiplicities and encodes with within-block weights. Rice used fine mode in 0/768 blocks. Its fallback fixes shift zero. The Cartesian tree uses exact topology and 8/6/5/5/4/4/3/3 value bits, with strict parent bounds. The suffix stack uses a 16-bit record mask and 48 value bits.

Run `run_r15_p1.py` with the specified frozen Python in this directory. The audit hook allows only the specified inputs and runtime modules. DEV opens after the CAL freeze. SQLite checks both source and reconstruction against direct maxima at 32 half-integer thresholds for all 792,576 intervals. Per-user cross and local errors are conditional means. The C̄ disagreement column repeats the C₀ versus C̄ count for each user. See `summary.json` for timing, precision, trace statistics, and calibration choices. No GPU or locked confirmation data were used.
