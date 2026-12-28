# R16-C1 · KILL

The eight-sample encoder uses no future block. Its first output requires the last sample of the current block. That seven-sample delay alone kills the strict claim. All gates were evaluated.

| Gate | Verdict | Evidence |
|---|---|---|
| G1 Hygiene and replication | PASS | 0 firewall events. WISDM 18 × 2,048 × 496 = 18,284,544 outputs. Local 11.344193% (+0.000193 pp), stateful 8.675305% (+0.000305 pp). Tolerance ±0.005 pp. |
| G2 Wire and causality | KILL | 2458 checked streams including calibration and controls. 0 wire and 0 trace mismatches. Strict delay FAIL, block causality PASS. The review's literal rate also differs. |
| G3 WISDM | PASS | Requires ≥5% gain, ≥0.40 pp, positive lower Δ bound and ≥14/18 wins against the strongest competitor. |
| G4 Mechanism | PASS | 4608 index comparisons, 0 discrepancies across indices, relay outputs and subject losses. Both errors [1685247, 1685247], gain 0.000000%. Hysteresis restored 23.5265% vs local (≥15% required). |
| G5 HAR | KILL | Each channel needs ≥3%, positive lower Δ bound and ≥14/21 wins. Total False, body False. |
| G6 Deployment | KILL | Frozen encoder ceiling 0.073486 ms. Decoder ceiling 2× local by domain. G3/G5 required within ceiling. See timing table. |
| G7 Necessity | KILL | ≥3% with positive lower Δ bound against scalar/DPCM and causal direct separately on all three evaluations, within 120 CPU-s. |

## What survived

On WISDM the challenger made 1,586,240 relay errors versus 2,074,234 for local VQ. It beat the strongest competitor, SC-JointRVQ, by 0.6407 percentage points (6.877% relative), with 15/18 wins. Removing hysteresis erased the difference under the matched objective.

Neither zero-delay state-conditioned scalar method beat the challenger on any domain in aggregate. A different zero-delay method did. Rank5-ZOH reduced HAR total error to 1.42503% versus 2.42139% and body error to 1.60810% versus 3.98186%. The three-sample-delay SC-4bit-Stride4-SQ also won on both channels. The HAR failure persists when the longer-delay historical codecs are excluded.

CAL suffix perturbation after the first sample changed the challenger's output at sample zero. A cut exactly at sample 512 left the preceding block intact. This separates within-block dependence from future-block dependence.

## Paired comparisons

Δ is baseline minus challenger in percentage points. Gain is 100 × (1 − challenger mean / baseline mean). Brackets are paired 95% percentile intervals over 20,000 complete-subject resamples, NumPy seed 160404. Each replicate uses its own best aggregate baseline in each family. Wins use the observed aggregate winner and exclude ties. The overall pool includes even the longer-delay historical codecs. The zero-delay, matched-delay and latency-limited pools isolate those comparisons.

| Domain | Pool | Best baseline | Δ pp [95%] | Gain % [95%] | Wins |
|---|---|---|---:|---:|---:|
| wisdm | overall | SC-JointRVQ | 0.6407 [0.4236, 0.8716] | 6.877 [4.580, 9.402] | 15 |
| wisdm | scalar | SC-4bit-Stride4-SQ | 3.4853 [2.6210, 3.9578] | 28.660 [24.138, 30.803] | 18 |
| wisdm | direct | Boundary5-ZOH | 12.0250 [10.3563, 13.6324] | 58.091 [55.772, 59.897] | 18 |
| wisdm | zero_delay_scalar | SC-ClosedLoop-DPCM | 6.2758 [5.1934, 6.8567] | 41.975 [38.654, 43.670] | 18 |
| wisdm | zero_delay | SC-ClosedLoop-DPCM | 6.2758 [5.1934, 6.8567] | 41.975 [38.654, 43.670] | 18 |
| wisdm | within_ceiling | Boundary5-ZOH | 12.0250 [10.3563, 13.6324] | 58.091 [55.772, 59.897] | 18 |
| wisdm | same_delay | SC-JointRVQ | 0.6407 [0.4236, 0.8716] | 6.877 [4.580, 9.402] | 15 |
| wisdm | historical | VQ-ThresholdLocal | 2.6689 [2.2734, 2.7819] | 23.526 [20.596, 25.079] | 18 |
| wisdm | subsampled | Boundary5-ZOH | 12.0250 [10.3563, 13.6325] | 58.091 [55.772, 59.898] | 18 |
| wisdm | dpcm | SC-2bit-DPCM | 4.3395 [3.6605, 5.0751] | 33.343 [30.634, 35.864] | 18 |
| wisdm | sq | SC-4bit-Stride4-SQ | 3.4853 [2.6210, 3.9578] | 28.660 [24.138, 30.803] | 18 |
| har_total | overall | SC-4bit-Stride4-SQ | -1.7713 [-2.2297, -1.3993] | -272.495 [-596.988, -178.197] | 1 |
| har_total | scalar | SC-4bit-Stride4-SQ | -1.7713 [-2.2259, -1.2901] | -272.495 [-515.030, -159.065] | 1 |
| har_total | direct | Rank5-ZOH | -0.9964 [-1.3555, -0.5885] | -69.919 [-132.473, -34.075] | 1 |
| har_total | zero_delay_scalar | SC-1bit-SQ | 2.4222 [1.6854, 3.1796] | 50.008 [38.312, 60.820] | 21 |
| har_total | zero_delay | Rank5-ZOH | -0.9964 [-1.3555, -0.5885] | -69.919 [-132.473, -34.075] | 1 |
| har_total | within_ceiling | Rank5-ZOH | -0.9964 [-1.3555, -0.5885] | -69.919 [-132.473, -34.075] | 1 |
| har_total | same_delay | SC-JointRVQ | 0.4057 [-0.1846, 0.7512] | 14.350 [-7.393, 24.589] | 14 |
| har_total | historical | Direct-RelayEquiv-AC | -1.7097 [-2.1075, -1.3407] | -240.230 [-561.814, -131.156] | 0 |
| har_total | subsampled | Rank5-ZOH | -0.9964 [-1.3555, -0.5885] | -69.919 [-132.473, -34.075] | 1 |
| har_total | dpcm | SC-2bit-DPCM | 4.2435 [3.6019, 4.8092] | 63.669 [55.724, 71.180] | 21 |
| har_total | sq | SC-4bit-Stride4-SQ | -1.7713 [-2.2259, -1.2901] | -272.495 [-515.030, -159.065] | 1 |
| har_body | overall | DPCM-Rice | -3.3844 [-3.9295, -2.8961] | -566.459 [-1118.804, -367.112] | 0 |
| har_body | scalar | SC-4bit-Stride4-SQ | -2.9887 [-3.3731, -2.6080] | -300.937 [-418.068, -221.854] | 0 |
| har_body | direct | Rank5-ZOH | -2.3738 [-3.0906, -1.6484] | -147.612 [-307.653, -75.833] | 1 |
| har_body | zero_delay_scalar | SC-1bit-SQ | 3.4610 [2.3036, 4.4798] | 46.501 [37.848, 52.334] | 20 |
| har_body | zero_delay | Rank5-ZOH | -2.3738 [-3.0906, -1.6484] | -147.612 [-307.653, -75.833] | 1 |
| har_body | within_ceiling | Rank5-ZOH | -2.3738 [-3.0906, -1.6484] | -147.612 [-307.653, -75.833] | 1 |
| har_body | same_delay | SC-JointRVQ | -0.0585 [-0.4955, 0.3813] | -1.492 [-13.322, 9.320] | 12 |
| har_body | historical | DPCM-Rice | -3.3844 [-3.9295, -2.8953] | -566.459 [-1118.804, -366.803] | 0 |
| har_body | subsampled | Rank5-ZOH | -2.3738 [-3.0906, -1.6484] | -147.612 [-307.653, -75.833] | 1 |
| har_body | dpcm | SC-2bit-DPCM | 2.5168 [1.6176, 3.3825] | 38.728 [27.405, 47.871] | 17 |
| har_body | sq | SC-4bit-Stride4-SQ | -2.9887 [-3.3731, -2.6080] | -300.937 [-418.068, -221.854] | 0 |

## Execution disagreement

All values are percentages. Each WISDM subject and each HAR participant contributes 1,015,808 outputs per evaluation. The delay is the maximum number of subsequent samples needed before release.

| Method | Delay | WISDM | HAR total | HAR body |
|---|---:|---:|---:|---:|
| VQ-Stateful-ZeroSuffix | 7 | 8.67531 | 2.42139 | 3.98186 |
| VQ-ThresholdLocal | 7 | 11.34419 | 3.46167 | 9.73776 |
| VQ-Waveform | 7 | 11.72198 | 2.94593 | 7.06723 |
| VQ-PeakAware | 7 | 11.48487 | 3.03402 | 6.76457 |
| SC-JointRVQ | 7 | 9.31599 | 2.82707 | 3.92334 |
| SC-1bit-SQ | 0 | 15.77027 | 4.84355 | 7.44281 |
| SC-2bit-Stride2-SQ | 1 | 12.56912 | 3.91292 | 4.01670 |
| SC-4bit-Stride4-SQ | 3 | 12.16057 | 0.65005 | 0.99314 |
| SC-Deadzone-SQ | 1 | 12.60863 | 4.77313 | 5.67471 |
| SC-ClosedLoop-DPCM | 0 | 14.95110 | 8.02362 | 8.87451 |
| SC-2bit-DPCM | 1 | 13.01481 | 6.66486 | 6.49871 |
| Rank5-ZOH | 0 | 20.98455 | 1.42503 | 1.60810 |
| Snapshot-8 | 0 | 27.32453 | 16.18077 | 16.54122 |
| Snapshot-16 | 0 | 30.12535 | 14.45819 | 11.97940 |
| Snapshot-32 | 0 | 30.02163 | 7.21170 | 6.25484 |
| Boundary5-ZOH | 0 | 20.70032 | 1.42503 | 1.60810 |
| Direct-LossyRelay-RLE | 0 | 23.39644 | 3.55649 | 5.66850 |
| Subsampled-Relay-2048b | 0 | 20.98455 | 1.42503 | 1.60810 |
| Direct-ExactRank-AC | 1023 | 14.13606 | 0.72651 | 0.91462 |
| Direct-RelayEquiv-AC | 1023 | 14.13606 | 0.71169 | 0.85096 |
| DPCM-Rice | 1023 | 14.69950 | 1.29451 | 0.59746 |
| PWL-Peak | 1023 | 24.71738 | 5.46677 | 7.40045 |

## Deployment

One CPU thread pinned to logical CPU 0, batch one, native CPU kernel, FP64 waveform arithmetic, integer relay scoring. Ten CAL warm-ups per method preceded a cyclic interleaved pass per dataset. Each timed call processes one 2,048-sample subject. Encoder time includes source rank conversion when needed, state tracking, search and packing. Decoder time includes unpacking and reconstruction. Scoring and transport checks are outside the timers. The fastest replay CAL state-aware classical method was Boundary5-ZOH. The frozen ceiling is twice the original fastest p95 (0.0367428 ms). CAL replay would give 0.051118 ms. No rescaling for speed or release delay.

| Domain | Encoder p95 ms | Ceiling ms | Decoder p95 ms | Decoder limit ms | In-budget quality pass |
|---|---:|---:|---:|---:|---|
| wisdm | 4.789990 | 0.073486 | 0.021662 | 0.032697 | True |
| har_total | 4.864906 | 0.073486 | 0.015181 | 0.026894 | False |
| har_body | 4.669086 | 0.073486 | 0.016164 | 0.034142 | False |

| Method | CAL enc/dec p95 ms | WISDM | HAR total | HAR body |
|---|---:|---:|---:|---:|
| VQ-Stateful-ZeroSuffix | 4.7317/0.0137 | 4.7900/0.0217 | 4.8649/0.0152 | 4.6691/0.0162 |
| VQ-ThresholdLocal | 0.1719/0.0133 | 0.1843/0.0163 | 0.1305/0.0134 | 0.1273/0.0171 |
| VQ-Waveform | 0.3714/0.0133 | 0.3707/0.0134 | 0.3705/0.0134 | 0.3470/0.0131 |
| VQ-PeakAware | 2.1055/0.0134 | 2.1053/0.0134 | 2.1643/0.0134 | 2.1575/0.0133 |
| SC-JointRVQ | 4.7456/0.0134 | 4.7447/0.0135 | 4.7169/0.0139 | 4.6922/0.0133 |
| SC-1bit-SQ | 1.5866/1.4365 | 1.5925/1.4471 | 1.5470/1.4263 | 1.5539/1.4416 |
| SC-2bit-Stride2-SQ | 2.4856/2.3424 | 2.5824/2.3497 | 2.4486/2.3450 | 2.4498/2.3682 |
| SC-4bit-Stride4-SQ | 2.0044/1.7976 | 2.0165/1.9442 | 1.9673/1.7848 | 2.2415/1.7895 |
| SC-Deadzone-SQ | 2.5451/2.3989 | 2.5616/2.3990 | 2.4938/2.3907 | 2.4711/2.3698 |
| SC-ClosedLoop-DPCM | 0.1291/0.0246 | 0.1518/0.0312 | 0.1011/0.0244 | 0.0930/0.0244 |
| SC-2bit-DPCM | 0.1348/0.0169 | 0.1299/0.0170 | 0.0967/0.0170 | 0.0937/0.0169 |
| Rank5-ZOH | 0.0253/0.0099 | 0.0280/0.0099 | 0.0194/0.0100 | 0.0199/0.0154 |
| Snapshot-8 | 0.3301/0.2484 | 0.3242/0.2487 | 0.2935/0.2519 | 0.2800/0.2487 |
| Snapshot-16 | 0.1879/0.1237 | 0.1880/0.1290 | 0.1573/0.1237 | 0.1555/0.1243 |
| Snapshot-32 | 0.1282/0.0671 | 0.1334/0.0642 | 0.0978/0.0642 | 0.0973/0.0641 |
| Boundary5-ZOH | 0.0256/0.0097 | 0.0291/0.0102 | 0.0180/0.0097 | 0.0175/0.0097 |
| Direct-LossyRelay-RLE | 0.0436/0.0124 | 0.0439/0.0134 | 0.0445/0.0096 | 0.0357/0.0091 |
| Subsampled-Relay-2048b | 0.0240/0.0097 | 0.0260/0.0111 | 0.0388/0.0155 | 0.0177/0.0096 |
| Direct-ExactRank-AC | 3.1584/0.0562 | 3.3669/0.0606 | 3.2271/0.0419 | 2.7149/0.0400 |
| Direct-RelayEquiv-AC | 3.4226/0.0635 | 3.5414/0.0626 | 2.9317/0.0454 | 2.9093/0.0416 |
| DPCM-Rice | 3.4595/0.0520 | 3.5007/0.0605 | 3.0247/0.0458 | 2.9850/0.0456 |
| PWL-Peak | 0.1377/0.0564 | 0.1390/0.0536 | 0.1026/0.0331 | 0.0990/0.0317 |

The timing CSV gives medians, p95s, totals, cumulative process peak RSS and estimated algorithmic operations per subject. Integer, lookup and floating counts are kernel estimates, excluding loop and copy overhead. RSS measures the shared process high-water mark. Per-codec allocations were not isolated. Individual paired comparisons follow below.

## Protocol and limitations

- The requested R14 rate is 1,024 bits per 1,024-sample episode, exactly 2,048 bits per subject. R16-REV G2 literally requires 2,048 per 1,024. This experiment follows the explicit task and cannot establish a 2-bit/sample result. No variable-length timing channel is used. Frames have a fixed public schedule. Any unused tail bits are zero. The receiver gets only the packed stream and frozen tables. Prefix perturbations on CAL are recorded in the summary.
- WISDM uses the first qualifying A and B runs with resets, SHA-checked manifest, 22/24 eligible TRAIN, 9 CAL and 18 DEV. The R14 32 thresholds match TRAIN quantiles exactly. Float64 Lloyd uses seed 14003 + K, 35 iterations maximum and first-index ties. RVQ jointly searches all 16 × 16 additive pairs. The control rounds pair midpoints toward the nearer extreme at half ranks, sets both thresholds equal, and compares explicit state updates with direct comparator lookup.
- VQ and RVQ release all eight reconstructions on the eighth sample (350 ms initial delay at 20 Hz, 140 ms at 50 Hz). The scalar coders release on the final sample of strides 1, 2 or 4. They solve weighted absolute-distance partitions over the current nested relay outcomes using TRAIN transition counts by decoded rank and trend. Deadzone forces the partition containing the previous rank to reconstruct it. DPCM uses sign persistence, clipped steps, and CAL-selected base and increment. Strided candidates are held constant and selected by exact block Hamming loss.
- Direct snapshots emit 8, 16 or 32 selected relay bits at stride 8, 16 or 32 and immediately hold nearest-neighbor reconstructions. TRAIN trace distances determine the banks. A full 496-bit bank at stride 8 would cost 63,488 bits per episode. Rank5 saturates rank 32 to 31 because 33 raw ranks cannot fit in five bits. Boundary5 instead merges the unique equivalent pair given the receiver state. Both send 204 fields with four padding bits. CAL selected Rank5-ZOH for Subsampled-Relay-2048b. RLE uses unary no-event gaps, a one-bit event flag and five-bit boundary value under a 32-bit window cap, holding when fewer than six bits remain. The event threshold was chosen on CAL.
- The two historical AC families, Rice and PWL retain offline search with independent episode framing to meet the per-episode cap. Their headers, knot positions and termination are charged. These are delayed comparators. Historical VQ-PeakAware uses a CAL-selected peak weight. All baseline results remain in the overall comparison.
- HAR uses only the eight authorized train files. The first two disjoint groups of eight even-offset windows within verified contiguous subject/activity segments were selected in file order. Consecutive source rows must share all 64 overlapping samples across six channels. Participant 1 lacked a full run. Its first four qualifying four-window segments form two frames, with a reset at sample 512 of each. Both ends use the same fixed packet schedule per HAR channel (first four packets of 512 bits, then 40 of 1,024). No individual labels travel to RX. All methods use the same boundaries. This schedule assumes a stream starting at its known origin. Total uses 9.80665 × norm and body uses 9.80665 × norm + 9.80665 m/s². No HAR-derived normalization, calibration or model choice. Row indices and hashes are in the summary.
- CPU 15.196 s including compiler children, wall 16.095 s, GPU 0.00 min. Peak RSS 174252 KiB. Timings vary by machine. The first run stopped on HAR continuity before scoring HAR and before writing the WISDM rows. CAL and WISDM timing therefore ran twice, a deviation from the single-pass plan. The original model, policies and ceiling were verified by matching the first freeze digest. No results were used to alter any codec. Including conservative allowances for the interruption, synthetic checks and continuity inspection gives ≤38.196 CPU-s and ≤64.095 active run seconds.

## All individual paired tests

| Domain | Baseline | Δ pp [95%] | Gain % [95%] | Wins |
|---|---|---:|---:|---:|
| wisdm | VQ-ThresholdLocal | 2.6689 [2.5225, 2.8057] | 23.526 [21.942, 25.343] | 18 |
| wisdm | VQ-Waveform | 3.0467 [2.7394, 3.3691] | 25.991 [23.369, 28.633] | 18 |
| wisdm | VQ-PeakAware | 2.8096 [2.2734, 3.4029] | 24.463 [20.597, 28.375] | 18 |
| wisdm | SC-JointRVQ | 0.6407 [0.4236, 0.8716] | 6.877 [4.580, 9.402] | 15 |
| wisdm | SC-1bit-SQ | 7.0950 [6.3364, 7.8010] | 44.989 [40.929, 48.773] | 18 |
| wisdm | SC-2bit-Stride2-SQ | 3.8938 [3.5323, 4.2835] | 30.979 [28.328, 34.002] | 18 |
| wisdm | SC-4bit-Stride4-SQ | 3.4853 [2.6210, 4.4080] | 28.660 [24.138, 32.521] | 18 |
| wisdm | SC-Deadzone-SQ | 3.9333 [3.5309, 4.3820] | 31.195 [28.224, 34.574] | 18 |
| wisdm | SC-ClosedLoop-DPCM | 6.2758 [5.1934, 7.4365] | 41.975 [38.693, 44.950] | 18 |
| wisdm | SC-2bit-DPCM | 4.3395 [3.6605, 5.0751] | 33.343 [30.634, 35.864] | 18 |
| wisdm | Rank5-ZOH | 12.3092 [10.7404, 13.8355] | 58.659 [56.626, 60.270] | 18 |
| wisdm | Snapshot-8 | 18.6492 [17.2473, 19.9390] | 68.251 [66.668, 69.775] | 18 |
| wisdm | Snapshot-16 | 21.4500 [19.0608, 23.6434] | 71.203 [68.505, 73.617] | 18 |
| wisdm | Snapshot-32 | 21.3463 [19.0379, 23.4331] | 71.103 [68.591, 73.312] | 18 |
| wisdm | Boundary5-ZOH | 12.0250 [10.3563, 13.6325] | 58.091 [55.772, 59.898] | 18 |
| wisdm | Direct-LossyRelay-RLE | 14.7211 [13.4289, 15.9235] | 62.920 [60.503, 65.203] | 18 |
| wisdm | Subsampled-Relay-2048b | 12.3092 [10.7404, 13.8355] | 58.659 [56.626, 60.270] | 18 |
| wisdm | Direct-ExactRank-AC | 5.4608 [4.5692, 6.3642] | 38.630 [35.582, 41.119] | 18 |
| wisdm | Direct-RelayEquiv-AC | 5.4608 [4.5692, 6.3642] | 38.630 [35.582, 41.119] | 18 |
| wisdm | DPCM-Rice | 6.0242 [4.5643, 7.4677] | 40.982 [35.746, 44.929] | 18 |
| wisdm | PWL-Peak | 16.0421 [14.4014, 17.6058] | 64.902 [63.070, 66.544] | 18 |
| har_total | VQ-ThresholdLocal | 1.0403 [0.3971, 1.8148] | 30.051 [14.753, 43.559] | 10 |
| har_total | VQ-Waveform | 0.5245 [0.1579, 0.9418] | 17.805 [6.415, 27.210] | 10 |
| har_total | VQ-PeakAware | 0.6126 [0.1874, 1.0912] | 20.192 [7.177, 31.737] | 10 |
| har_total | SC-JointRVQ | 0.4057 [-0.1846, 1.0040] | 14.350 [-7.388, 32.735] | 14 |
| har_total | SC-1bit-SQ | 2.4222 [1.6854, 3.1796] | 50.008 [38.312, 60.820] | 21 |
| har_total | SC-2bit-Stride2-SQ | 1.4915 [0.8303, 2.1929] | 38.118 [22.500, 52.952] | 16 |
| har_total | SC-4bit-Stride4-SQ | -1.7713 [-2.2259, -1.2901] | -272.495 [-515.030, -159.065] | 1 |
| har_total | SC-Deadzone-SQ | 2.3517 [1.6055, 3.1206] | 49.270 [36.417, 61.137] | 18 |
| har_total | SC-ClosedLoop-DPCM | 5.6022 [5.2103, 5.9577] | 69.822 [64.731, 74.954] | 21 |
| har_total | SC-2bit-DPCM | 4.2435 [3.6019, 4.8092] | 63.669 [55.724, 71.180] | 21 |
| har_total | Rank5-ZOH | -0.9964 [-1.3555, -0.5885] | -69.919 [-132.473, -34.075] | 1 |
| har_total | Snapshot-8 | 13.7594 [12.6992, 14.6661] | 85.035 [81.530, 88.280] | 21 |
| har_total | Snapshot-16 | 12.0368 [11.0633, 12.9181] | 83.252 [79.246, 86.980] | 21 |
| har_total | Snapshot-32 | 4.7903 [4.1174, 5.4740] | 66.424 [59.187, 73.562] | 21 |
| har_total | Boundary5-ZOH | -0.9964 [-1.3555, -0.5885] | -69.919 [-132.473, -34.075] | 1 |
| har_total | Direct-LossyRelay-RLE | 1.1351 [0.4541, 1.8230] | 31.916 [16.500, 42.974] | 15 |
| har_total | Subsampled-Relay-2048b | -0.9964 [-1.3555, -0.5885] | -69.919 [-132.473, -34.075] | 1 |
| har_total | Direct-ExactRank-AC | -1.6949 [-2.0840, -1.3292] | -233.291 [-534.495, -127.396] | 0 |
| har_total | Direct-RelayEquiv-AC | -1.7097 [-2.1024, -1.3407] | -240.230 [-561.814, -130.682] | 0 |
| har_total | DPCM-Rice | -1.1269 [-1.8731, -0.3419] | -87.051 [-203.590, -20.636] | 5 |
| har_total | PWL-Peak | 3.0454 [2.4869, 3.7005] | 55.707 [50.665, 60.962] | 21 |
| har_body | VQ-ThresholdLocal | 5.7559 [4.3970, 7.2381] | 59.109 [51.878, 65.366] | 21 |
| har_body | VQ-Waveform | 3.0854 [2.2698, 4.0003] | 43.657 [35.050, 51.932] | 21 |
| har_body | VQ-PeakAware | 2.7827 [2.1311, 3.5046] | 41.137 [34.042, 48.513] | 21 |
| har_body | SC-JointRVQ | -0.0585 [-0.4955, 0.3813] | -1.492 [-13.322, 9.320] | 12 |
| har_body | SC-1bit-SQ | 3.4610 [2.3036, 4.6336] | 46.501 [37.848, 52.674] | 20 |
| har_body | SC-2bit-Stride2-SQ | 0.0348 [-0.5708, 0.6441] | 0.867 [-15.990, 14.388] | 10 |
| har_body | SC-4bit-Stride4-SQ | -2.9887 [-3.3731, -2.6080] | -300.937 [-418.068, -221.854] | 0 |
| har_body | SC-Deadzone-SQ | 1.6929 [0.6248, 2.8288] | 29.832 [14.037, 40.619] | 12 |
| har_body | SC-ClosedLoop-DPCM | 4.8926 [3.8871, 5.8518] | 55.131 [47.116, 62.129] | 20 |
| har_body | SC-2bit-DPCM | 2.5168 [1.6176, 3.3825] | 38.728 [27.405, 47.871] | 17 |
| har_body | Rank5-ZOH | -2.3738 [-3.0906, -1.6484] | -147.612 [-307.653, -75.833] | 1 |
| har_body | Snapshot-8 | 12.5594 [11.1781, 13.9613] | 75.928 [71.442, 80.003] | 21 |
| har_body | Snapshot-16 | 7.9975 [6.6315, 9.3333] | 66.761 [59.711, 72.854] | 21 |
| har_body | Snapshot-32 | 2.2730 [1.7590, 2.7716] | 36.340 [28.231, 44.253] | 20 |
| har_body | Boundary5-ZOH | -2.3738 [-3.0906, -1.6484] | -147.612 [-307.653, -75.833] | 1 |
| har_body | Direct-LossyRelay-RLE | 1.6866 [0.2802, 3.2271] | 29.755 [6.538, 45.380] | 14 |
| har_body | Subsampled-Relay-2048b | -2.3738 [-3.0906, -1.6484] | -147.612 [-307.653, -75.833] | 1 |
| har_body | Direct-ExactRank-AC | -3.0672 [-3.6909, -2.4495] | -335.355 [-740.007, -187.980] | 1 |
| har_body | Direct-RelayEquiv-AC | -3.1309 [-3.7325, -2.5280] | -367.924 [-812.843, -206.097] | 1 |
| har_body | DPCM-Rice | -3.3844 [-3.9190, -2.8737] | -566.459 [-1090.376, -356.820] | 0 |
| har_body | PWL-Peak | 3.4186 [2.7020, 4.1885] | 46.194 [39.394, 52.526] | 21 |


## Independent checks

Recalculation from all 1,320 subject-method rows reproduced the aggregate error counts, wins, timing medians, p95s and totals. A second implementation using subject multiplicities reproduced both intervals for all 96 individual and family comparisons. The recorded source and freeze hashes matched. The conservative total includes this check.
