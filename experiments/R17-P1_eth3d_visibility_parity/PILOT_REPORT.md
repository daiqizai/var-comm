# R17-P1-PILOT · ETH3D pipes · DEV

PILOT_VERDICT: KILL_STOP

| Gate | Result | Observation and decision rule |
|---|---|---|
| S1_Asset_and_Time | **PASS** | Assets verified = True, ≤26.097 / 180 CPU-s charged, 0 firewall events |
| S2_Clean_Fusion | **PASS** | FP32 accuracy 92.5890% (≥90%), clean false rejection 0.1968% (≤1%) |
| S3_ZeroSupport_Count | **PASS** | 11041 distinct locations (≥256) |
| S4_ZeroSupport_Gain | **STOP** | -0.89529 pp exact over Masked-Partner (≥+5 pp) |
| S5_FifthView_Mechanism | **STOP** | -0.01337 pp reduction in forced E_geo (>0 pp) |
| S6_Beat_Adaptive_6bit_RS53 | **STOP** | Joint vs paid adaptive, clean 9.5284% vs 8.9509%, forced 10.0350% vs 8.9509%. Joint must win at least once. |

## Clean geometry

V0 = DSC_0647.JPG · V1 = DSC_0643.JPG · V2 = DSC_0634.JPG · V3 = DSC_0638.JPG · V4 = DSC_0646.JPG. V4 was withheld from recovery.

Both calibrations matched for all 14 images. A 49-pixel lattice of pinhole centers was projected between all ordered view pairs. The check retained positive, valid in-frame target samples including occlusions. The comparison uses relative error against the target sample.

- z_depth had 28,991 comparisons, median 2.912237e-05 and 98.8928% below 1%.
- ray_dist had 9,910 comparisons, median 0.07380326 and 11.6751% below 1%.

The 6048 × 4032 THIN_PRISM_FISHEYE z maps were inverse-mapped with nearest sampling to 6220 × 4141 PINHOLE. Floor-partitioned cells used exact valid medians with at least 25% valid coverage. Intrinsics scaled by 64/6220 and 48/4141.

Centrality sums the smaller of the two directional counts of valid depth agreements within 3% per camera pair. Sources rank by mutual V4 agreement, then by total directed agreement with the growing group, excluding empty grids. A valid V4 cell qualifies when at least one source has a valid observation at its projection and the point lies no more than 5% behind that observation. The frozen index list is in pilot_summary.json.

**Coverage limitation.** Only DSC_0646 can reach 1,024 cells even with all other sources. V0–V3 had [1142, 89, 23, 101] valid cells and individually covered [1039, 0, 0, 0] eligible V4 cells. Thus V0 supplies the entire low-resolution denominator. A four-way direct overlap test at this scale is infeasible. The full-resolution lattice gave [1113, 63, 0, 154] directed matches from V4 within 3%.

The per-source z-buffer fills empty cells from the closest projection within one pixel, then takes the median across available views. Missing or >3% error counted against 1039 cells, including 77 FP32 errors (E_geo 7.4110%).

The visibility test requires a valid center and uses 4% clearance from the closest valid depth in its 3 × 3 footprint. It rejected 8/4065 clean true 8-bit candidates across all survivor pairs. With all three other views it rejected 4/1355 (0.2952%).

## Wire and decoding

Each serialized stream used 12 × 5 × 260 + 3 × 324 = 16,572 bytes. Each calibration copy includes 60 float32 pose entries, four shared intrinsic floats and, for adaptive coding, two range floats, padded to 320 bytes plus a four-byte header. All depth headers also used four bytes.

The paid source-only range was [1.23463583, 5.91606426] m, ratio 4.7917484. The 62 intervals have h₆ = ln(ratio)/62 = 0.02527250573, multiplicative step 1.025594563, maximum absolute spacing 0.14764029 m and worst relative rounding error 1.2716%.

All other quantizers use 0.25–64 m. Code zero means invalid. XOR passed all 65,536 byte combinations at each of six camera pairs. Both 6-bit codes packed 768 bytes and recovered exactly for all ten packet pairs on every stripe using GF(256) with polynomial 0x11d. The hybrid uses three upper bits in 3 × 128 bytes and four lower bits in 4 × 128 bytes. This is the uniform split that fits the stated substripes. All upper bits survived any two losses. Missing lower nibbles were chosen jointly using XOR and the border prior.

## Forced recovery

All 72 tile and pair interventions used the same 1039 V4 cells. The zero-support mask was frozen before comparing predictions to truth. It contained 26807 occurrences (3339 laser-valid), representing 11041 distinct locations (1299 valid).

| Method | Clean E_geo ↓ | Forced E_geo ↓ | Zero exact ↑ | Valid exact ↑ | Valid within 3% of laser ↑ | Valid within 3% of quantized ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 9.5284% | 10.0350% | 95.5870% | 80.9224% | 81.7610% | 81.8808% |
| Masked-Partner | 9.5284% | 10.0217% | 96.4823% | 80.7727% | 81.6113% | 81.7311% |
| No-Parity-OwnVis | 9.5284% | 11.9586% | 88.3239% | 24.5583% | 30.5481% | 30.7278% |
| Permuted-Partner | 9.5284% | 10.1166% | 95.8705% | 80.3235% | 81.2519% | 81.3717% |
| Global6-RS53 | 23.4841% | 23.4841% | 100.0000% | 100.0000% | 67.8646% | 100.0000% |
| PaidAdaptive6-RS53 | 8.9509% | 8.9509% | 100.0000% | 100.0000% | 100.0000% | 100.0000% |
| Hybrid7 | 16.5544% | 16.6560% | 99.5337% | 96.9452% | 97.1249% | 96.9452% |

Exact rates pool erased occurrences, including invalid labels, in each method’s alphabet. Depth rates use only laser-valid occurrences. The control arms share the 8-bit stream. The classical methods use their own alphabets.

The Joint gain with equal weight per distinct location was -1.03855 pp. The within-3% gain against laser depth was +0.14975 pp.

Each missing symbol used adjacent intact tile borders with weights 4/distance, a smoothed validity prior and capped absolute label differences. Each surviving camera contributes two cost units for a free-space violation. Only C and D enter the shared visibility tables. The support test checks constancy on labels 1–255.

Each pattern evaluated all 256 XOR partners per pixel. The maximum discrepancy against min-sum messages was 0. Masked-Partner removes only partner visibility in each direction. No-Parity-OwnVis uses individual unaries. Permuted-Partner shuffles partner visibility labels independently per pixel and direction with seed 1701.

### Permutation check

Gain destruction equals one minus permuted gain divided by Joint gain, both relative to Masked-Partner. A nonpositive Joint gain leaves destruction undefined. The target is at least 80%.

- zero_exact had Joint gain -0.89529 pp, permuted gain -0.61178 pp and destruction N/A (N/A).
- zero_within3_laser had Joint gain +0.14975 pp, permuted gain -0.35939 pp and destruction 340.0000% (PASS).
- forced_E_geo had Joint gain -0.01337 pp, permuted gain -0.09491 pp and destruction N/A (N/A).

## Execution

The corrected process used 7.097 CPU-s through an initial report write. Cumulative charges include a conservative 19 CPU-s allowance for the first pass, coverage audit, startup checks and finalization. Step 1 charged 19.802 / 30 CPU-s, step 2 charged 0.128 / 30 CPU-s and steps 3–4 charged 6.167 / 120 CPU-s. CUDA was disabled, with 0.00 GPU-minutes. The input allowlist covers the four calibration files and 14 depth maps. Python stat and lstat calls explicitly emit audit events. No other scene was used.

An initial lexicographic tie break admitted two empty source grids. That pass stopped at S4, S5 and S6 (−0.92188 pp exact gain, zero forced gain). The correction used clean overlap to resolve ties among nonempty sources. V4, eligibility, thresholds, costs and all codecs stayed fixed. The initial result is recorded in pilot_summary.json.

The pilot follows the supplied six gates. The external review file was outside the authorized input set. Results apply only to this DEV scene and these interventions.
