# R004 · Stage 5 holdout confirmation

**Attempt 2  /  Independent forensic audit  /  28 December 2026, UTC+8**

Both CPU confirmations completed once. The SVHN observations support a large conditional-guidance loss and the preregistered limits on rescue and routing. In English text, the frequency bias persisted, context reduced the pooled bias, and every tested deployable 1% and 2% protection scheme fell short of 90% error elimination.

## 1 · Decisions and numerical certification

| Locked question | Holdout evidence | Decision |
| --- | --- | --- |
| 1A · Conditional guidance | High-conflict loss of 45.833 / 43.153 pp on C0 / C1. Both lower limits exceed 3 pp. | Supported |
| 1B · Six-gate rescue | 0 of 9 candidates on each channel. Both development selections failed. | Negative boundary supported |
| 1C · Local CSI | Local minus random Top-1 in pp, C0 / C1, 1.395 [0.223, 2.567] / 0.781 [-0.279, 1.842] | No established 3 pp gain |
| 1C · All-slot digital | Rare Top-1 versus γ=2 on C1, 18.611 [11.816, 25.439] pp | Rare gain with lower overall Top-1 |
| 4A · Frequency and context | Pooled posterior gap 88.061 pp, contextual increment −5.632 pp | Frequency direction supported, amplification absent |
| 4B · Protection budget | Rare IV maximum upper endpoints 17.949% and 24.577% | 90% elimination excluded for tested arms |

| Independent comparison | Scalars | Exact maximum absolute error | A field at the maximum |
| --- | --- | --- | --- |
| EXP1 · Estimates and decisions | 1,726 | 6.661338147750939e-16 | `/matched/D0_C0/methods/CFG_gamma1.5/beta_S/lcb95` |
| EXP4 · Stage A and B | 27,840 | 1.1102230246251565e-15 | `/stage_A/PROPN/posterior/A1_Unigram/D_text/estimate` |
| EXP4 · Paired contrasts | 1,728 | 0.0 | All exact |
| EXP4 · Capacity | 388 | 7.105427357601002e-15 | `/transport_bounds/GE2_10/2/low/packet_credit` |

**EXP1 E_max = 6.661338147750939e-16. EXP4 E_max = 7.105427357601002e-15.** Both are below 10⁻¹². The EXP4 headline analysis alone has E_max = 1.1102230246251565e-15. The supplied EXP4 verifier independently recorded 28,404 comparisons and E_max = 1.1102230246251565e-15. Comparisons use native units before display rounding. Exact flags, nulls and method identifiers are checked separately.

I recomputed statistics from the raw archives in standalone Python using no experiment imports. The calculations use 10,000 paired multinomial resamples with replacement. Seed 41804 applies to image pairs and separately to frames. Seed 20261228 applies to documents. Brackets give the 2.5th and 97.5th percentiles. One-sided lower bounds use the 5th percentile. Original unweighted estimates are excluded from percentile calculations. All ratios use resampled totals. Draws with zero denominator are omitted for that statistic. No model was rescored during verification.

![Conditional guidance produces large losses in both channels. The local routing differences fall below three points. Digital protection benefits rare digits. Text upper limits remain below 90 percent.](intervals.svg)

**Figure 1.** Panels A–C show paired differences with two-sided percentile 95% intervals over 900 pairs in A and 112 frames per channel in B–C. The dashed line marks +3 pp in A and B. Panel D shows the largest pointwise upper endpoint for rare in-vocabulary facts, based on 316 documents. The dashed line marks 90%. Circles and squares in D distinguish the two budgets. Tables below give the underlying values.

## 2 · SVHN-New confirmation

The 1,800 images comprised 180 per digit and 20 disjoint pairs for each of 45 distinct digit combinations. SHA-256 intersection sizes were zero against both 2,700 development images and 26,032 original R001 test images. The source archive matched the preserved first-attempt archive byte for byte. Clean and codec Top-1 use all ten digits. Binary accuracy compares the two paired labels.

| Source measure | Accuracy % [95% CI] |
| --- | --- |
| Clean Top-1 | 92.167 [90.889, 93.389] |
| Clean binary | 98.111 [97.444, 98.722] |
| Codec Top-1 | 73.444 [71.389, 75.444] |
| Codec binary | 90.389 [89.000, 91.722] |

### 2.1 · Four layers of high-conflict loss

Each channel contributed 900 pairs × 96 settings = 86,400 observations. I reconstructed the pair ordering, assignments, gains, noise and likelihoods from the seed sequence. C0 is AWGN. C1 has eight Rayleigh blocks and two adjacent erased blocks. High conflict requires L* = 2, S = 3.6 and X = +1. Here A is paired binary accuracy in percent and Δ is the loss in percentage points between consecutive stages. The four deltas sum to the clean-to-γ=2 loss within every draw.

| Channel | Pairs | Rows | High-conflict rows | Identifiable % | Max abs(Λ − S − L*) |
| --- | --- | --- | --- | --- | --- |
| C0 · AWGN | 900 | 86400 | 4728 | 100.000 | 1.2434497875801753e-14 |
| C1 · Fading and burst erasure | 900 | 86400 | 4783 | 100.000 | 1.3988810110276972e-14 |

| Stage or loss | C0 estimate [95% CI] | C0 LCB | C1 estimate [95% CI] | C1 LCB |
| --- | --- | --- | --- | --- |
| A_x | 98.054 [97.341, 98.693] | 97.450 | 98.160 [97.491, 98.753] | 97.602 |
| A_DE | 90.609 [89.204, 91.954] | 89.421 | 90.341 [88.887, 91.726] | 89.099 |
| A_Y | 59.793 [58.400, 61.210] | 58.624 | 55.655 [54.258, 57.047] | 54.496 |
| A_gamma0 | 58.418 [56.996, 59.865] | 57.224 | 53.523 [52.101, 54.942] | 52.322 |
| A_gamma2 | 12.585 [11.641, 13.553] | 11.806 | 10.370 [9.463, 11.318] | 9.616 |
| Delta_render | 7.445 [6.047, 8.874] | 6.288 | 7.819 [6.412, 9.279] | 6.633 |
| Delta_channel | 30.816 [28.893, 32.694] | 29.226 | 34.685 [32.782, 36.533] | 33.095 |
| Delta_uncond | 1.375 [-0.042, 2.787] | 0.191 | 2.133 [0.649, 3.626] | 0.893 |
| Delta_cond | 45.833 [44.268, 47.448] | 44.508 | 43.153 [41.574, 44.716] | 41.821 |
| total | 85.470 [84.272, 86.632] | 84.464 | 87.790 [86.667, 88.877] | 86.854 |

### 2.2 · Slopes, interventions and receiver gates

β_S and β_L are slopes of the plus-minus Reader logit gap on the balanced grid, centered at 1.8 and 0.5 respectively. For fixed Y the intervention changes only S from 0 to 3.6. Its slope is the paired gap change divided by 3.6. The γ=0 raw gaps matched exactly. PSNR is the high-conflict RGB mean in dB. F is mean cosine feature distance.

For each bootstrap draw I matched the feature distance by mixing Direct and γ=2 with weight ρ = (F_direct − F_arm) / (F_direct − F_γ2). Hull excess is rare accuracy minus that mixture’s accuracy. The runner interpolates the expected time-sharing line. It assigns −100 pp to out-of-segment draws for the gate and withholds credit outside the original segment. The non-conflict comparison uses S = 0 and L* = 2. All ten rows are shown. The nine alternatives to γ=2 include Direct. The separate legacy diagnostic has no gate row.

Gate columns, in order, require rare LCB ≥55%, retention LCB ≥50%, hull excess LCB ≥3 pp, zero extra symbols, ≤12 steps with ≤24 branch calls and point non-conflict loss ≤1 pp. A 1 indicates a pass. The joint decision requires 111111.

#### C0 · AWGN

| Method | β_S [95% CI] | β_L [95% CI] | Rare high % | Overall % | F | Steps / calls |
| --- | --- | --- | --- | --- | --- | --- |
| Direct | 0.1510 [0.1362, 0.1655] | 0.1400 [0.1226, 0.1577] | 59.793 [58.400, 61.210] | 51.646 [51.309, 51.978] | 0.6299 [0.6268, 0.6331] | 0 / 0 |
| Wiener | 0.1598 [0.1441, 0.1752] | 0.1564 [0.1387, 0.1741] | 60.618 [59.256, 62.032] | 52.016 [51.688, 52.344] | 0.6220 [0.6186, 0.6254] | 0 / 0 |
| CFG γ=0 | 0.1693 [0.1517, 0.1866] | 0.1640 [0.1450, 0.1833] | 58.418 [56.996, 59.865] | 51.602 [51.273, 51.924] | 0.6535 [0.6503, 0.6566] | 12 / 12 |
| CFG γ=0.5 | -0.1731 [-0.1929, -0.1532] | 0.2358 [0.2136, 0.2590] | 47.631 [46.258, 49.057] | 50.659 [50.319, 50.986] | 0.6242 [0.6209, 0.6274] | 12 / 24 |
| CFG γ=1 | -0.6887 [-0.7107, -0.6669] | 0.2789 [0.2527, 0.3054] | 32.572 [31.305, 33.837] | 48.973 [48.645, 49.303] | 0.6015 [0.5983, 0.6047] | 12 / 12 |
| CFG γ=1.5 | -1.0848 [-1.1067, -1.0628] | 0.2758 [0.2485, 0.3035] | 20.030 [18.892, 21.206] | 47.736 [47.410, 48.060] | 0.5921 [0.5889, 0.5953] | 12 / 24 |
| CFG γ=2 | -1.3116 [-1.3330, -1.2904] | 0.2543 [0.2279, 0.2812] | 12.585 [11.641, 13.553] | 46.829 [46.514, 47.156] | 0.5896 [0.5864, 0.5928] | 12 / 24 |
| VarMatched γ=1 | -0.7230 [-0.7451, -0.7013] | 0.2796 [0.2532, 0.3063] | 31.514 [30.265, 32.776] | 48.859 [48.529, 49.186] | 0.6007 [0.5975, 0.6038] | 12 / 12 |
| VarMatched γ=0 | 0.1693 [0.1518, 0.1867] | 0.1639 [0.1449, 0.1830] | 58.418 [56.994, 59.881] | 51.538 [51.208, 51.863] | 0.6539 [0.6508, 0.6570] | 12 / 12 |
| Projection | -0.2793 [-0.2992, -0.2594] | 0.2450 [0.2223, 0.2683] | 44.310 [42.854, 45.748] | 50.118 [49.780, 50.448] | 0.6126 [0.6094, 0.6158] | 12 / 12 |
| Legacy γ=2 | -1.2947 [-1.3151, -1.2740] | 0.2454 [0.2203, 0.2708] | 12.458 [11.562, 13.356] | 46.554 [46.234, 46.877] | 0.5934 [0.5903, 0.5965] | 12 / 24 |

| Fixed Y | Slope [95% CI] | Accuracy drop pp | PSNR dB |
| --- | --- | --- | --- |
| Direct | — | — | 16.045 [15.899, 16.188] |
| CFG γ=0 | 0.00000 [0.00000, 0.00000] | 0.000 [0.000, 0.000] | 16.391 [16.242, 16.536] |
| CFG γ=1 | -1.00638 [-1.03939, -0.97286] | 32.593 [31.204, 33.979] | 16.229 [16.083, 16.374] |
| CFG γ=2 | -1.72335 [-1.76536, -1.68189] | 53.638 [52.198, 55.077] | 15.991 [15.845, 16.136] |
| VarMatched γ=1 | -1.04389 [-1.07757, -1.00968] | 33.714 [32.303, 35.091] | 16.225 [16.078, 16.370] |

| Arm | Rare LCB % | ρ % | ρ LCB % | Hull pp [95% CI] | Hull LCB pp | Neutral loss pp | Gates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | 58.624 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] | 0.000 | 2.148 [0.648, 3.667] | `100110` |
| Wiener | 59.459 | 19.653 [17.515, 21.846] | 17.849 | 10.103 [8.595, 11.667] | 8.838 | 1.148 [-0.296, 2.611] | `101110` |
| CFG γ=0 | 57.224 | -58.334 [-65.323, -52.124] | -64.084 | Outside | — | 2.593 [1.074, 4.111] | `100110` |
| CFG γ=0.5 | 46.467 | 14.340 [10.961, 17.516] | 11.575 | -5.392 [-7.604, -3.232] | -7.213 | 1.056 [-0.148, 2.278] | `000110` |
| CFG γ=1 | 31.500 | 70.441 [68.520, 72.408] | 68.814 | 6.033 [4.492, 7.536] | 4.750 | 0.167 [-0.704, 1.056] | `011111` |
| CFG γ=1.5 | 19.082 | 93.775 [92.629, 94.978] | 92.815 | 4.506 [3.502, 5.540] | 3.663 | -0.037 [-0.574, 0.519] | `011111` |
| CFG γ=2 | 11.806 | 100.000 [100.000, 100.000] | 100.000 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] | `010111` |
| VarMatched γ=1 | 30.462 | 72.532 [70.627, 74.465] | 70.928 | 5.963 [4.443, 7.447] | 4.725 | 0.093 [-0.778, 0.963] | `011111` |
| VarMatched γ=0 | 57.230 | -59.458 [-66.571, -53.128] | -65.304 | Outside | — | 2.444 [0.962, 3.944] | `100110` |
| Projection | 43.114 | 42.909 [40.985, 44.909] | 41.294 | 4.774 [3.161, 6.367] | 3.438 | 1.148 [0.000, 2.297] | `001110` |

The frozen selection was **Projection**. Its failed gates were rare, perceptual, non conflict.

#### C1 · Fading and burst erasure

| Method | β_S [95% CI] | β_L [95% CI] | Rare high % | Overall % | F | Steps / calls |
| --- | --- | --- | --- | --- | --- | --- |
| Direct | 0.0822 [0.0686, 0.0959] | 0.0934 [0.0775, 0.1094] | 55.655 [54.258, 57.047] | 51.213 [50.883, 51.546] | 0.6479 [0.6452, 0.6506] | 0 / 0 |
| Wiener | 0.1196 [0.1058, 0.1330] | 0.1089 [0.0925, 0.1256] | 57.077 [55.667, 58.477] | 51.390 [51.068, 51.718] | 0.6274 [0.6244, 0.6304] | 0 / 0 |
| CFG γ=0 | 0.0950 [0.0795, 0.1103] | 0.1012 [0.0832, 0.1195] | 53.523 [52.101, 54.942] | 51.164 [50.834, 51.492] | 0.6758 [0.6735, 0.6783] | 12 / 12 |
| CFG γ=0.5 | -0.2464 [-0.2654, -0.2275] | 0.1587 [0.1361, 0.1814] | 42.358 [40.990, 43.714] | 49.733 [49.394, 50.065] | 0.6439 [0.6414, 0.6464] | 12 / 24 |
| CFG γ=1 | -0.7483 [-0.7699, -0.7266] | 0.1994 [0.1732, 0.2249] | 27.263 [26.040, 28.503] | 48.057 [47.726, 48.388] | 0.6179 [0.6153, 0.6206] | 12 / 12 |
| CFG γ=1.5 | -1.1160 [-1.1377, -1.0942] | 0.1904 [0.1646, 0.2157] | 16.580 [15.517, 17.665] | 46.796 [46.473, 47.120] | 0.6076 [0.6048, 0.6104] | 12 / 24 |
| CFG γ=2 | -1.3226 [-1.3441, -1.3011] | 0.1729 [0.1473, 0.1972] | 10.370 [9.463, 11.318] | 46.066 [45.744, 46.383] | 0.6044 [0.6015, 0.6072] | 12 / 24 |
| VarMatched γ=1 | -0.7583 [-0.7803, -0.7367] | 0.2016 [0.1752, 0.2273] | 26.699 [25.499, 27.922] | 47.993 [47.664, 48.323] | 0.6174 [0.6148, 0.6200] | 12 / 12 |
| VarMatched γ=0 | 0.0966 [0.0812, 0.1120] | 0.1015 [0.0837, 0.1199] | 53.920 [52.483, 55.333] | 51.123 [50.793, 51.453] | 0.6759 [0.6735, 0.6783] | 12 / 12 |
| Projection | -0.4623 [-0.4823, -0.4422] | 0.1956 [0.1709, 0.2197] | 37.382 [35.995, 38.785] | 49.225 [48.891, 49.557] | 0.6262 [0.6237, 0.6288] | 12 / 12 |

| Fixed Y | Slope [95% CI] | Accuracy drop pp | PSNR dB |
| --- | --- | --- | --- |
| Direct | — | — | 14.746 [14.628, 14.862] |
| CFG γ=0 | 0.00000 [0.00000, 0.00000] | 0.000 [0.000, 0.000] | 15.108 [14.988, 15.230] |
| CFG γ=1 | -0.89904 [-0.92767, -0.86810] | 30.567 [29.222, 31.942] | 15.044 [14.923, 15.169] |
| CFG γ=2 | -1.52820 [-1.56809, -1.48768] | 47.627 [46.151, 49.089] | 14.919 [14.797, 15.042] |
| VarMatched γ=1 | -0.91429 [-0.94330, -0.88346] | 31.047 [29.680, 32.383] | 15.074 [14.953, 15.198] |

| Arm | Rare LCB % | ρ % | ρ LCB % | Hull pp [95% CI] | Hull LCB pp | Neutral loss pp | Gates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | 54.496 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] | 0.000 | 0.667 [-0.852, 2.148] | `000111` |
| Wiener | 55.905 | 47.208 [43.862, 50.748] | 44.393 | 22.800 [20.643, 24.936] | 21.013 | 0.444 [-1.204, 2.074] | `101111` |
| CFG γ=0 | 52.322 | -64.075 [-71.144, -57.810] | -69.948 | Outside | — | 1.000 [-0.537, 2.537] | `000110` |
| CFG γ=0.5 | 41.199 | 9.355 [6.113, 12.320] | 6.672 | -9.060 [-11.119, -7.090] | -10.762 | 1.019 [-0.297, 2.315] | `000110` |
| CFG γ=1 | 26.235 | 68.877 [67.280, 70.516] | 67.511 | 2.799 [1.488, 4.143] | 1.691 | -0.148 [-1.093, 0.759] | `010111` |
| CFG γ=1.5 | 15.684 | 92.561 [91.619, 93.545] | 91.767 | 2.841 [1.944, 3.727] | 2.085 | 0.241 [-0.370, 0.852] | `010111` |
| CFG γ=2 | 9.616 | 100.000 [100.000, 100.000] | 100.000 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] | `010111` |
| VarMatched γ=1 | 25.689 | 70.112 [68.513, 71.742] | 68.745 | 2.794 [1.487, 4.141] | 1.684 | 0.444 [-0.481, 1.370] | `010111` |
| VarMatched γ=0 | 52.711 | -64.275 [-71.424, -57.966] | -70.159 | Outside | — | 0.944 [-0.574, 2.426] | `000111` |
| Projection | 36.227 | 49.817 [48.132, 51.574] | 48.384 | 4.287 [2.762, 5.835] | 3.016 | 0.463 [-0.685, 1.593] | `001111` |

The frozen selection was **VarMatched γ=0**. Its failed gates were rare, perceptual, hull.

### 2.3 · Deployment at equal channel use and energy

Every channel used 112 complete frames of 16 unique slots, leaving eight images outside the frame analysis. Each frame cost 256 real uses and 256 energy units. The all-slot scheme sent four frozen clean Reader prediction bits per slot as eight extended Hamming BPSK symbols alongside eight normalized PCA symbols. The 32-bit variant substituted even slots only. Both paid zero index bits. I checked the sender IDs, codebook, channel and noise replay, full-slot decisions, even-slot substitution and all five four-of-sixteen masks. The calibrated digital arm was the 64-bit option on both channels.

#### C0 · AWGN

385 rare slots among 1792. Routing weight +1. Maximum absolute frame-energy error 2.842170943040401e-14.

| Arm | Top-1 % | Rare Top-1 % | Binary % | F | Bits | Generated | Steps / calls per slot |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | 34.152 [31.975, 36.384] | 33.766 [29.243, 38.329] | 69.643 [67.578, 71.708] | 0.5345 [0.5270, 0.5418] | 0 | 0 | 0 / 0 |
| Original γ=2 | 79.074 [77.176, 80.971] | 59.481 [54.962, 63.930] | 84.375 [82.757, 85.993] | 0.4089 [0.4011, 0.4166] | 0 | 16 | 12 / 24 |
| Frozen selection | 55.134 [52.567, 57.645] | 49.091 [44.531, 53.543] | 76.507 [74.554, 78.404] | 0.4698 [0.4617, 0.4778] | 0 | 16 | 12 / 12 |
| Local CSI | 40.625 [38.170, 43.136] | 37.143 [32.687, 41.646] | 76.507 [74.442, 78.516] | 0.5173 [0.5095, 0.5251] | 0 | 4 | 3 / 3 |
| Fixed random | 39.230 [36.886, 41.574] | 37.662 [33.429, 41.867] | 71.261 [69.085, 73.327] | 0.5192 [0.5112, 0.5272] | 0 | 4 | 3 / 3 |
| Shuffled CSI | 40.067 [37.667, 42.522] | 36.364 [31.959, 40.782] | 76.395 [74.330, 78.404] | 0.5172 [0.5093, 0.5249] | 0 | 4 | 3 / 3 |
| No CSI | 40.123 [37.723, 42.578] | 36.364 [31.926, 40.816] | 77.065 [75.110, 78.962] | 0.5182 [0.5104, 0.5259] | 0 | 4 | 3 / 3 |
| CSI only | 39.955 [37.556, 42.411] | 38.701 [34.000, 43.296] | 71.987 [69.810, 74.107] | 0.5151 [0.5072, 0.5229] | 0 | 4 | 3 / 3 |
| Digital 32 | 55.301 [53.181, 57.478] | 57.922 [53.278, 62.564] | 81.362 [79.743, 82.924] | 0.5500 [0.5435, 0.5564] | 32 | 0 | 0 / 0 |
| Digital 64 | 75.391 [73.103, 77.623] | 78.961 [74.807, 82.984] | 91.853 [90.513, 93.136] | 0.5618 [0.5548, 0.5687] | 64 | 0 | 0 / 0 |

| Paired comparison | Difference pp [95% CI] | One-sided LCB pp |
| --- | --- | --- |
| Local − random, Top-1 | 1.395 [0.223, 2.567] | 0.391 |
| Local − random, rare Top-1 | -0.519 [-2.933, 1.872] | -2.550 |
| Digital 64 − γ=2, Top-1 | -3.683 [-6.473, -0.949] | -6.027 |
| Digital 64 − γ=2, rare Top-1 | 19.481 [13.716, 25.307] | 14.685 |
| Digital 32 − γ=2, rare Top-1 | -1.558 [-7.547, 4.462] | -6.616 |

#### C1 · Fading and burst erasure

360 rare slots among 1792. Routing weight -1. Maximum absolute frame-energy error 2.842170943040401e-14.

| Arm | Top-1 % | Rare Top-1 % | Binary % | F | Bits | Generated | Steps / calls per slot |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | 19.978 [18.136, 21.875] | 18.056 [14.209, 22.006] | 58.705 [56.529, 60.882] | 0.6087 [0.6013, 0.6160] | 0 | 0 | 0 / 0 |
| Original γ=2 | 72.824 [70.647, 74.944] | 38.889 [34.173, 43.662] | 79.353 [77.455, 81.250] | 0.4681 [0.4597, 0.4764] | 0 | 16 | 12 / 24 |
| Frozen selection | 22.600 [20.703, 24.554] | 20.278 [16.393, 24.370] | 58.203 [55.748, 60.603] | 0.6188 [0.6100, 0.6274] | 0 | 16 | 12 / 12 |
| Local CSI | 21.261 [19.307, 23.326] | 19.167 [15.176, 23.256] | 64.174 [61.886, 66.350] | 0.6121 [0.6044, 0.6197] | 0 | 4 | 3 / 3 |
| Fixed random | 20.480 [18.583, 22.377] | 18.333 [14.516, 22.350] | 59.096 [56.864, 61.272] | 0.6091 [0.6013, 0.6169] | 0 | 4 | 3 / 3 |
| Shuffled CSI | 21.150 [19.196, 23.158] | 18.889 [14.876, 22.961] | 64.397 [62.165, 66.574] | 0.6120 [0.6042, 0.6198] | 0 | 4 | 3 / 3 |
| No CSI | 21.094 [19.141, 23.103] | 18.889 [14.910, 22.989] | 64.342 [62.165, 66.574] | 0.6120 [0.6043, 0.6197] | 0 | 4 | 3 / 3 |
| CSI only | 20.647 [18.862, 22.545] | 19.167 [15.300, 23.167] | 59.208 [56.975, 61.440] | 0.6099 [0.6022, 0.6178] | 0 | 4 | 3 / 3 |
| Digital 32 | 38.225 [36.105, 40.346] | 37.500 [32.884, 42.222] | 72.098 [70.145, 74.051] | 0.6043 [0.5974, 0.6110] | 32 | 0 | 0 / 0 |
| Digital 64 | 57.478 [55.190, 59.710] | 57.500 [52.151, 62.817] | 86.663 [84.989, 88.281] | 0.6067 [0.6010, 0.6124] | 64 | 0 | 0 / 0 |

| Paired comparison | Difference pp [95% CI] | One-sided LCB pp |
| --- | --- | --- |
| Local − random, Top-1 | 0.781 [-0.279, 1.842] | -0.112 |
| Local − random, rare Top-1 | 0.833 [-1.355, 2.872] | -0.875 |
| Digital 64 − γ=2, Top-1 | -15.346 [-18.415, -12.333] | -17.857 |
| Digital 64 − γ=2, rare Top-1 | 18.611 [11.816, 25.439] | 12.948 |
| Digital 32 − γ=2, rare Top-1 | -1.389 [-7.102, 4.360] | -6.232 |

On AWGN, local CSI improved Top-1 by 1.395 pp. Its entire interval was above zero and below 3 pp. The 64-bit digital scheme gained 19.481 pp on rare digits but lost 3.683 pp overall compared with γ=2. On fading, the corresponding rare gain was 18.611 pp while overall Top-1 fell by 15.346 pp. On both channels the digital scheme trades lower overall accuracy for higher rare accuracy.

The deployment outcomes measure digit decisions. The digital comparison does not establish an improvement in image rendering. The [visual ledger](EXP1_checks.csv) also gives all branch costs, slope residuals, subgroup feature distances, lower limits and local-routing contrasts.

## 3 · UD-English-EWT confirmation

The 316 test documents contained 25,094 annotated UD tokens. Byte splitting on ASCII whitespace gave 21,532 reference words for general WER. Document IDs, order, UTF-8 lengths, surface hashes and target counts matched the manifests and raw records. There was no overlap with 440 training, 100 calibration or 318 development documents.

### 3.1 · Direction of substitution under equal erasure

D_text is the rare-to-common probability minus the reverse probability. D_ctx subtracts the unigram gap from the 5-gram gap within each draw. All gaps are percentage points. The pooled posterior uses 958 balanced trials in 161 documents. Both NUM and PROPN clear the +5 pp lower bound. The upper limit for pooled contextual excess is below zero. The original joint positive gate fails because it required a +3 pp lower bound. The Stage 5 prediction of no additional positive amplification holds.

#### Posterior mass

| Group | Trials | Docs | Uniform | Unigram | 5-gram | Shuffled | D_ctx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | 958 | 161 | 0.000 [0.000, 0.000] | 93.693 [93.203, 94.149] | 88.061 [85.601, 90.427] | 93.333 [92.350, 94.197] | -5.632 [-8.011, -3.309] |
| NUM | 220 | 90 | 0.000 [0.000, 0.000] | 95.142 [94.492, 95.843] | 91.758 [86.976, 95.949] | 95.177 [93.538, 96.395] | -3.385 [-7.813, 0.380] |
| PROPN | 738 | 129 | 0.000 [0.000, 0.000] | 93.261 [92.618, 93.834] | 86.959 [83.952, 89.781] | 92.783 [91.508, 93.831] | -6.303 [-9.326, -3.396] |
| NEG | 0 | 0 | — | — | — | — | — |
| OOV_NUM | 203 | 29 | 0.000 [0.000, 0.000] | 95.596 [95.219, 95.949] | 96.524 [95.986, 96.988] | 96.138 [95.743, 96.494] | 0.928 [0.527, 1.299] |
| OOV_PROPN | 774 | 173 | 0.000 [0.000, 0.000] | 94.416 [94.262, 94.571] | 95.480 [95.268, 95.717] | 95.088 [94.883, 95.285] | 1.064 [0.897, 1.259] |
| OOV_NEG | 0 | 0 | — | — | — | — | — |
| NEG_vs_affirmative | 285 | 136 | 0.000 [0.000, 0.000] | -5.389 [-12.289, 1.589] | -65.568 [-72.536, -58.372] | -4.899 [-11.543, 1.768] | -60.179 [-67.129, -53.413] |

#### Maximum a posteriori decisions

| Group | Trials | Docs | Uniform | Unigram | 5-gram | Shuffled | D_ctx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | 958 | 161 | 0.000 [0.000, 0.000] | 100.000 [100.000, 100.000] | 92.067 [89.402, 94.702] | 98.747 [97.740, 99.593] | -7.933 [-10.598, -5.298] |
| NUM | 220 | 90 | 0.000 [0.000, 0.000] | 100.000 [100.000, 100.000] | 95.455 [90.196, 100.000] | 100.000 [100.000, 100.000] | -4.545 [-9.804, 0.000] |
| PROPN | 738 | 129 | 0.000 [0.000, 0.000] | 100.000 [100.000, 100.000] | 91.057 [87.879, 94.154] | 98.374 [97.046, 99.474] | -8.943 [-12.121, -5.846] |
| NEG | 0 | 0 | — | — | — | — | — |
| OOV_NUM | 203 | 29 | 0.000 [0.000, 0.000] | 100.000 [100.000, 100.000] | 100.000 [100.000, 100.000] | 100.000 [100.000, 100.000] | 0.000 [0.000, 0.000] |
| OOV_PROPN | 774 | 173 | 0.000 [0.000, 0.000] | 100.000 [100.000, 100.000] | 100.000 [100.000, 100.000] | 100.000 [100.000, 100.000] | 0.000 [0.000, 0.000] |
| OOV_NEG | 0 | 0 | — | — | — | — | — |
| NEG_vs_affirmative | 285 | 136 | 0.000 [0.000, 0.000] | -14.386 [-26.349, -2.661] | -71.228 [-79.137, -62.934] | -13.684 [-25.000, -2.597] | -56.842 [-68.421, -45.298] |

There were no rare or unseen negation pairs. The separate negative-versus-affirmative comparison does not enter the pool. OOV denotes unseen tokens. The result concerns these statistical priors and this candidate construction.

### 3.2 · Packet ledger and target density

The stream contained 124,703 UTF-8 bytes. Each 64-byte source packet carried a 4-byte header and up to 60 payload bytes. The run used 2,079 packets, 37 padding bytes and 133,056 billed bytes in 19 full groups of 104 and a final group of 103. Position, length and parity data fit inside the additional 64-byte packets. Eight paired loss draws per group included protection packets. I regenerated every mask and verified the per-group integer budget.

| Nominal budget | Added packets | Added bytes | Actual overhead % | T8 frozen sender |
| --- | --- | --- | --- | --- |
| 1% | 20 | 1280 | 0.962 | T6 |
| 2% | 40 | 2560 | 1.924 | T5 |
| 5% | 100 | 6400 | 4.810 | T6 |

| Group | Tokens | Bytes | Packets touched | Packet coverage % |
| --- | --- | --- | --- | --- |
| all | 2902 | 17951 | 1383 | 66.522 |
| R | 294 | 1694 | 283 | 13.612 |
| OOV | 977 | 9120 | 684 | 32.900 |
| low | 1271 | 10814 | 821 | 39.490 |
| NUM | 542 | 2292 | 363 | 17.460 |
| PROPN | 2075 | 14794 | 1090 | 52.429 |
| NEG | 285 | 865 | 275 | 13.228 |
| NUM_R | 35 | 160 | 33 | 1.587 |
| NUM_OOV | 203 | 1364 | 135 | 6.494 |
| NUM_low | 238 | 1524 | 153 | 7.359 |
| PROPN_R | 259 | 1534 | 252 | 12.121 |
| PROPN_OOV | 774 | 7756 | 609 | 29.293 |
| PROPN_low | 1033 | 9290 | 749 | 36.027 |
| NEG_R | 0 | 0 | 0 | 0.000 |
| NEG_OOV | 0 | 0 | 0 | 0.000 |
| NEG_low | 0 | 0 | 0 | 0.000 |

### 3.3 · Maximum upper endpoints for deployable senders

FER counts target spans with any byte error. Q is the fraction of baseline errors eliminated, computed as (errors at T0 − errors after protection) / errors at T0. WER uses word edit counts. R contains tokens observed once or twice in training. Low combines R with OOV. All covers every tagged fact. Each cell gives the largest upper endpoint of a pointwise 95% interval across T1–T8, with ties shown. The 90% threshold is missed in every estimable stratum. The maxima are descriptive and carry no simultaneous coverage guarantee.

| Target group | 1% upper endpoint % | 2% upper endpoint % |
| --- | --- | --- |
| all | 11.295 (IID 5% T5) | 19.721 (IID 5% T3) |
| R | 17.949 (GE3 5% T6, GE3 5% T8) | 24.577 (GE4 5% T1, GE4 5% T7) |
| OOV | 16.191 (IID 5% T5) | 27.147 (IID 5% T5) |
| low | 14.912 (IID 5% T5) | 25.490 (IID 5% T5) |
| NUM | 26.295 (GE3 10% T4) | 37.501 (GE3 10% T4) |
| PROPN | 11.219 (IID 5% T5) | 18.734 (IID 5% T5) |
| NEG | 11.628 (IID 5% T4) | 18.422 (IID 5% T1, IID 5% T7) |
| NUM_R | 52.941 (GE3 10% T4) | 85.714 (GE4 5% T4) |
| NUM_OOV | 33.614 (IID 10% T3) | 62.791 (GE3 5% T5, GE3 5% T8) |
| NUM_low | 37.288 (GE3 10% T4) | 56.604 (GE3 5% T5, GE3 5% T8) |
| PROPN_R | 20.833 (GE3 5% T6, GE3 5% T8) | 24.731 (GE4 5% T1, GE4 5% T7) |
| PROPN_OOV | 16.216 (IID 5% T5) | 25.597 (IID 5% T5) |
| PROPN_low | 14.974 (GE3 5% T6, GE3 5% T8) | 24.356 (IID 5% T5) |
| NEG_R | — | — |
| NEG_OOV | — | — |
| NEG_low | — | — |

| Channel | Realized loss % | R at 1% | R at 2% | All at 1% | All at 2% |
| --- | --- | --- | --- | --- | --- |
| IID 5% | 4.888 | 14.737 (T5) | 22.557 (T5) | 11.295 (T5) | 19.721 (T3) |
| IID 10% | 9.867 | 11.618 (T3) | 19.167 (T3) | 7.997 (T3) | 16.283 (T3) |
| GE2 5% | 4.888 | 14.458 (T3) | 16.667 (T3, T5, T8) | 8.617 (T3) | 13.103 (T5) |
| GE2 10% | 9.963 | 8.091 (T6, T8) | 12.360 (T5, T8) | 6.573 (T3) | 13.866 (T5) |
| GE3 5% | 4.545 | 17.949 (T6, T8) | 18.978 (T1, T7) | 7.178 (T3) | 13.770 (T5, T8) |
| GE3 10% | 10.245 | 15.926 (T4) | 23.198 (T4) | 7.497 (T4) | 12.679 (T4) |
| GE4 5% | 4.606 | 13.725 (T1, T7) | 24.577 (T1, T7) | 7.908 (T3) | 15.925 (T5, T8) |
| GE4 10% | 10.504 | 8.077 (T6, T8) | 9.565 (T3) | 4.260 (T6, T8) | 8.168 (T3) |

The largest subgroup endpoint, 85.714% for NUM_R under GE4 at 5% loss with T4 and 2% protection, rests on just 35 target tokens. The empirical boundary applies to the tested schemes. It does not establish a universal coding limit.

### 3.4 · Full channel and sender results

T0 is unprotected. T1 uses equal protection, T2 random priorities, T3 regex, T4 surprisal, T5 a joint ranking and T6 compact copies. T7 and T8 add receiver calibration to T1 and the frozen selected sender respectively. Gold uses privileged labels and is excluded from all deployable maxima. The 5% budget is diagnostic. Each cell shows a percentage and paired-document 95% interval. The full-precision [Stage B table](stage_B.csv) adds all strata, active errors, timing and overhead. Undefined ratios are left blank.

#### IID 5%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 5.230 [4.282, 6.131] | 0.000 [0.000, 0.000] | 5.139 [4.552, 5.766] | 0.000 [0.000, 0.000] | 6.020 [5.617, 6.415] |
| 1% | T1 | 5.230 [4.282, 6.131] | 0.000 [0.000, 0.000] | 5.134 [4.550, 5.762] | 0.084 [0.000, 0.300] | 6.011 [5.608, 6.405] |
| 1% | T2 | 5.102 [4.167, 5.992] | 2.439 [0.000, 5.714] | 4.979 [4.408, 5.595] | 3.101 [1.293, 5.214] | 5.872 [5.470, 6.274] |
| 1% | T3 | 4.889 [3.947, 5.815] | 6.504 [1.887, 12.000] | 4.785 [4.156, 5.445] | 6.873 [3.890, 10.279] | 5.873 [5.472, 6.272] |
| 1% | T4 | 5.145 [4.205, 6.043] | 1.626 [0.000, 4.000] | 4.945 [4.374, 5.559] | 3.772 [2.044, 5.781] | 5.841 [5.441, 6.233] |
| 1% | T5 | 4.804 [3.835, 5.740] | 8.130 [2.752, 14.737] | 4.717 [4.123, 5.314] | 8.215 [5.128, 11.295] | 5.827 [5.431, 6.227] |
| 1% | T6 | 4.974 [4.051, 5.855] | 4.878 [0.000, 11.628] | 5.009 [4.436, 5.625] | 2.515 [1.304, 4.075] | 5.988 [5.591, 6.377] |
| 1% | T7 | 5.272 [4.316, 6.174] | -0.813 [-2.857, 0.000] | 5.143 [4.561, 5.766] | -0.084 [-0.383, 0.196] | 5.140 [4.805, 5.470] |
| 1% | T8 | 5.017 [4.084, 5.905] | 4.065 [-1.075, 10.938] | 5.018 [4.447, 5.634] | 2.347 [1.078, 3.939] | 5.133 [4.797, 5.463] |
| 1% | Gold | 5.060 [4.098, 6.000] | 3.252 [0.000, 8.247] | 4.712 [4.135, 5.303] | 8.298 [4.655, 12.220] | 5.899 [5.507, 6.298] |
| 2% | T1 | 4.974 [4.049, 5.849] | 4.878 [1.653, 8.824] | 4.734 [4.190, 5.306] | 7.879 [5.160, 10.632] | 5.571 [5.165, 5.976] |
| 2% | T2 | 4.677 [3.784, 5.521] | 10.569 [4.762, 17.544] | 4.725 [4.226, 5.243] | 8.047 [5.008, 11.189] | 5.649 [5.247, 6.046] |
| 2% | T3 | 4.677 [3.758, 5.579] | 10.569 [4.959, 16.822] | 4.342 [3.794, 4.925] | 15.507 [11.257, 19.721] | 5.696 [5.307, 6.094] |
| 2% | T4 | 5.017 [4.055, 5.972] | 4.065 [0.000, 8.772] | 4.695 [4.105, 5.285] | 8.634 [5.432, 11.898] | 5.707 [5.313, 6.100] |
| 2% | T5 | 4.634 [3.566, 5.673] | 11.382 [3.061, 22.557] | 4.424 [3.752, 5.079] | 13.915 [9.290, 19.322] | 5.698 [5.304, 6.099] |
| 2% | T6 | 4.974 [4.051, 5.855] | 4.878 [0.000, 11.628] | 5.001 [4.428, 5.616] | 2.682 [1.429, 4.297] | 5.987 [5.590, 6.376] |
| 2% | T7 | 5.017 [4.087, 5.900] | 4.065 [0.000, 8.333] | 4.742 [4.200, 5.313] | 7.712 [4.967, 10.460] | 4.764 [4.428, 5.105] |
| 2% | T8 | 4.677 [3.601, 5.712] | 10.569 [1.852, 21.831] | 4.432 [3.762, 5.086] | 13.747 [9.075, 19.145] | 4.914 [4.580, 5.250] |
| 2% | Gold | 4.422 [3.472, 5.332] | 15.447 [7.438, 25.000] | 4.247 [3.748, 4.744] | 17.351 [12.041, 22.682] | 5.721 [5.334, 6.111] |
| 5% | T1 | 3.146 [2.320, 3.998] | 39.837 [28.947, 51.305] | 3.187 [2.716, 3.697] | 37.972 [33.060, 43.452] | 3.809 [3.440, 4.183] |
| 5% | T2 | 4.592 [3.741, 5.405] | 12.195 [6.135, 18.853] | 4.415 [3.955, 4.901] | 14.082 [10.749, 17.488] | 5.240 [4.874, 5.605] |
| 5% | T3 | 3.869 [2.899, 4.881] | 26.016 [15.079, 37.391] | 3.511 [2.994, 4.036] | 31.685 [26.120, 36.831] | 5.164 [4.794, 5.549] |
| 5% | T4 | 4.124 [3.109, 5.131] | 21.138 [10.526, 32.867] | 3.773 [3.227, 4.312] | 26.572 [19.901, 32.798] | 5.210 [4.838, 5.587] |
| 5% | T5 | 4.082 [3.070, 5.089] | 21.951 [12.030, 33.750] | 3.765 [3.193, 4.320] | 26.739 [21.390, 32.110] | 5.207 [4.828, 5.590] |
| 5% | T6 | 4.294 [3.355, 5.231] | 17.886 [9.091, 28.000] | 4.596 [4.038, 5.194] | 10.562 [7.246, 14.522] | 5.898 [5.509, 6.278] |
| 5% | T7 | 3.189 [2.362, 4.044] | 39.024 [27.999, 50.476] | 3.192 [2.719, 3.702] | 37.888 [32.978, 43.365] | 3.253 [2.943, 3.561] |
| 5% | T8 | 4.294 [3.355, 5.231] | 17.886 [9.091, 28.000] | 4.600 [4.045, 5.197] | 10.478 [7.148, 14.461] | 5.084 [4.754, 5.408] |
| 5% | Gold | 3.401 [2.553, 4.233] | 34.959 [24.603, 46.154] | 3.295 [2.833, 3.753] | 35.876 [29.549, 41.576] | 5.265 [4.897, 5.649] |

#### IID 10%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 10.162 [9.123, 11.265] | 0.000 [0.000, 0.000] | 10.338 [9.728, 11.008] | 0.000 [0.000, 0.000] | 12.062 [11.487, 12.644] |
| 1% | T1 | 10.162 [9.123, 11.265] | 0.000 [0.000, 0.000] | 10.338 [9.728, 11.008] | 0.000 [0.000, 0.000] | 12.062 [11.487, 12.644] |
| 1% | T2 | 9.949 [8.929, 11.063] | 2.092 [0.383, 4.264] | 10.002 [9.425, 10.658] | 3.250 [1.841, 4.593] | 11.687 [11.135, 12.258] |
| 1% | T3 | 9.439 [8.466, 10.504] | 7.113 [3.000, 11.618] | 9.730 [9.107, 10.424] | 5.875 [3.860, 7.997] | 11.819 [11.249, 12.402] |
| 1% | T4 | 9.821 [8.811, 10.926] | 3.347 [0.000, 7.023] | 9.984 [9.364, 10.679] | 3.417 [1.547, 5.321] | 11.815 [11.253, 12.388] |
| 1% | T5 | 9.694 [8.669, 10.788] | 4.603 [1.172, 8.642] | 9.920 [9.314, 10.589] | 4.042 [2.350, 5.776] | 11.855 [11.289, 12.430] |
| 1% | T6 | 9.779 [8.705, 10.873] | 3.766 [0.993, 7.489] | 9.984 [9.377, 10.626] | 3.417 [2.169, 4.940] | 12.005 [11.435, 12.580] |
| 1% | T7 | 10.204 [9.172, 11.314] | -0.418 [-1.456, 0.000] | 10.351 [9.736, 11.022] | -0.125 [-0.269, 0.000] | 10.497 [10.025, 10.975] |
| 1% | T8 | 9.821 [8.755, 10.914] | 3.347 [0.429, 7.109] | 9.997 [9.390, 10.639] | 3.292 [2.012, 4.855] | 10.457 [9.985, 10.934] |
| 1% | Gold | 9.141 [8.167, 10.144] | 10.042 [5.761, 14.872] | 9.425 [8.847, 10.031] | 8.833 [5.924, 12.035] | 11.752 [11.190, 12.320] |
| 2% | T1 | 10.077 [9.066, 11.159] | 0.837 [0.000, 2.139] | 10.308 [9.689, 10.986] | 0.292 [0.052, 0.562] | 12.012 [11.436, 12.594] |
| 2% | T2 | 9.396 [8.317, 10.513] | 7.531 [3.684, 12.183] | 9.782 [9.181, 10.449] | 5.375 [3.830, 6.929] | 11.431 [10.871, 12.006] |
| 2% | T3 | 8.801 [7.760, 9.883] | 13.389 [7.981, 19.167] | 9.054 [8.392, 9.754] | 12.417 [9.020, 16.283] | 11.539 [10.987, 12.120] |
| 2% | T4 | 9.651 [8.658, 10.733] | 5.021 [1.093, 9.283] | 9.588 [8.996, 10.254] | 7.250 [4.988, 9.467] | 11.542 [10.999, 12.099] |
| 2% | T5 | 9.141 [8.149, 10.231] | 10.042 [5.333, 14.765] | 9.235 [8.548, 9.982] | 10.667 [7.630, 13.756] | 11.582 [11.008, 12.177] |
| 2% | T6 | 9.779 [8.705, 10.873] | 3.766 [0.993, 7.489] | 9.967 [9.363, 10.611] | 3.583 [2.311, 5.102] | 12.001 [11.431, 12.576] |
| 2% | T7 | 10.119 [9.113, 11.204] | 0.418 [-0.990, 1.894] | 10.320 [9.699, 10.998] | 0.167 [-0.123, 0.482] | 10.454 [9.983, 10.932] |
| 2% | T8 | 9.184 [8.188, 10.285] | 9.623 [4.787, 14.483] | 9.248 [8.559, 9.996] | 10.542 [7.514, 13.648] | 10.127 [9.649, 10.622] |
| 2% | Gold | 8.376 [7.313, 9.436] | 17.573 [11.693, 24.107] | 8.813 [8.183, 9.447] | 14.750 [11.238, 18.550] | 11.521 [10.949, 12.104] |
| 5% | T1 | 8.844 [7.753, 10.018] | 12.971 [8.444, 17.573] | 9.071 [8.422, 9.793] | 12.250 [9.636, 14.798] | 10.623 [10.052, 11.220] |
| 5% | T2 | 8.673 [7.519, 9.866] | 14.644 [8.745, 21.608] | 9.149 [8.500, 9.827] | 11.500 [9.084, 14.286] | 10.654 [10.089, 11.237] |
| 5% | T3 | 7.696 [6.611, 8.899] | 24.268 [16.814, 31.680] | 7.598 [6.850, 8.420] | 26.500 [20.569, 32.478] | 10.774 [10.240, 11.353] |
| 5% | T4 | 8.376 [7.217, 9.594] | 17.573 [10.000, 25.379] | 8.374 [7.694, 9.121] | 19.000 [15.104, 22.776] | 10.787 [10.251, 11.337] |
| 5% | T5 | 7.866 [6.663, 9.173] | 22.594 [13.861, 31.449] | 7.736 [6.995, 8.547] | 25.167 [19.599, 30.594] | 10.803 [10.262, 11.373] |
| 5% | T6 | 8.631 [7.492, 9.840] | 15.063 [8.152, 22.838] | 9.257 [8.664, 9.882] | 10.458 [7.940, 13.351] | 11.867 [11.305, 12.434] |
| 5% | T7 | 8.886 [7.789, 10.060] | 12.552 [7.895, 17.255] | 9.084 [8.435, 9.802] | 12.125 [9.534, 14.621] | 9.244 [8.760, 9.740] |
| 5% | T8 | 8.631 [7.492, 9.840] | 15.063 [8.152, 22.838] | 9.265 [8.670, 9.893] | 10.375 [7.869, 13.283] | 10.375 [9.905, 10.852] |
| 5% | Gold | 7.185 [6.147, 8.282] | 29.289 [22.177, 36.437] | 7.383 [6.664, 8.140] | 28.583 [22.478, 34.445] | 10.883 [10.276, 11.500] |

#### GE2 5%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 4.252 [3.289, 5.251] | 0.000 [0.000, 0.000] | 4.480 [3.952, 5.092] | 0.000 [0.000, 0.000] | 6.004 [5.408, 6.659] |
| 1% | T1 | 4.167 [3.202, 5.182] | 2.000 [0.000, 4.878] | 4.381 [3.845, 5.007] | 2.212 [0.688, 3.988] | 5.916 [5.323, 6.573] |
| 1% | T2 | 4.082 [3.140, 5.063] | 4.000 [0.943, 7.692] | 4.325 [3.827, 4.911] | 3.462 [1.403, 5.846] | 5.820 [5.241, 6.452] |
| 1% | T3 | 3.954 [3.036, 4.947] | 7.000 [1.020, 14.458] | 4.256 [3.746, 4.826] | 5.000 [1.872, 8.617] | 5.896 [5.310, 6.540] |
| 1% | T4 | 4.124 [3.169, 5.150] | 3.000 [0.000, 9.677] | 4.346 [3.869, 4.895] | 2.981 [0.602, 6.032] | 5.902 [5.307, 6.549] |
| 1% | T5 | 4.082 [3.135, 5.093] | 4.000 [0.000, 10.834] | 4.290 [3.782, 4.857] | 4.231 [1.254, 7.823] | 5.899 [5.310, 6.542] |
| 1% | T6 | 4.167 [3.197, 5.160] | 2.000 [0.000, 6.780] | 4.329 [3.810, 4.917] | 3.365 [1.509, 5.474] | 5.969 [5.371, 6.626] |
| 1% | T7 | 4.167 [3.202, 5.182] | 2.000 [0.000, 4.878] | 4.385 [3.849, 5.012] | 2.115 [0.572, 3.913] | 4.926 [4.434, 5.466] |
| 1% | T8 | 4.167 [3.197, 5.160] | 2.000 [0.000, 6.780] | 4.333 [3.811, 4.920] | 3.269 [1.392, 5.400] | 4.987 [4.493, 5.528] |
| 1% | Gold | 4.082 [3.167, 5.051] | 4.000 [0.000, 8.791] | 4.204 [3.673, 4.807] | 6.154 [3.023, 9.964] | 5.909 [5.314, 6.556] |
| 2% | T1 | 3.997 [3.061, 5.009] | 6.000 [1.923, 10.256] | 4.088 [3.555, 4.701] | 8.750 [5.876, 11.958] | 5.583 [4.990, 6.232] |
| 2% | T2 | 3.912 [2.984, 4.878] | 8.000 [2.740, 14.141] | 4.204 [3.717, 4.782] | 6.154 [3.739, 8.858] | 5.662 [5.091, 6.297] |
| 2% | T3 | 3.869 [2.958, 4.856] | 9.000 [2.564, 16.667] | 4.079 [3.572, 4.651] | 8.942 [5.187, 12.954] | 5.801 [5.210, 6.443] |
| 2% | T4 | 3.997 [3.046, 5.028] | 6.000 [0.917, 12.987] | 4.126 [3.621, 4.704] | 7.885 [4.405, 11.400] | 5.778 [5.196, 6.427] |
| 2% | T5 | 3.869 [2.958, 4.856] | 9.000 [2.564, 16.667] | 4.075 [3.577, 4.631] | 9.038 [5.364, 13.103] | 5.800 [5.212, 6.440] |
| 2% | T6 | 4.167 [3.197, 5.160] | 2.000 [0.000, 6.780] | 4.325 [3.805, 4.913] | 3.462 [1.625, 5.551] | 5.968 [5.370, 6.625] |
| 2% | T7 | 3.997 [3.061, 5.009] | 6.000 [1.923, 10.256] | 4.092 [3.558, 4.704] | 8.654 [5.754, 11.875] | 4.641 [4.144, 5.180] |
| 2% | T8 | 3.869 [2.958, 4.856] | 9.000 [2.564, 16.667] | 4.079 [3.581, 4.638] | 8.942 [5.263, 13.006] | 4.865 [4.375, 5.409] |
| 2% | Gold | 3.784 [2.944, 4.697] | 11.000 [4.040, 17.757] | 3.898 [3.432, 4.438] | 12.981 [8.273, 17.919] | 5.801 [5.212, 6.445] |
| 5% | T1 | 2.679 [1.942, 3.488] | 37.000 [26.414, 47.312] | 2.886 [2.459, 3.398] | 35.577 [30.129, 40.673] | 4.014 [3.517, 4.567] |
| 5% | T2 | 3.699 [2.800, 4.646] | 13.000 [5.833, 21.349] | 3.946 [3.467, 4.501] | 11.923 [8.824, 15.486] | 5.285 [4.727, 5.906] |
| 5% | T3 | 3.444 [2.611, 4.362] | 19.000 [10.588, 27.174] | 3.399 [2.969, 3.885] | 24.135 [18.437, 29.510] | 5.472 [4.891, 6.112] |
| 5% | T4 | 3.614 [2.662, 4.652] | 15.000 [5.154, 27.275] | 3.653 [3.211, 4.141] | 18.462 [12.390, 24.564] | 5.449 [4.876, 6.083] |
| 5% | T5 | 3.401 [2.562, 4.327] | 20.000 [10.169, 30.233] | 3.433 [2.995, 3.947] | 23.365 [17.360, 29.001] | 5.444 [4.859, 6.083] |
| 5% | T6 | 3.444 [2.500, 4.486] | 19.000 [6.122, 34.167] | 3.997 [3.509, 4.533] | 10.769 [7.551, 14.466] | 5.853 [5.272, 6.492] |
| 5% | T7 | 2.679 [1.942, 3.488] | 37.000 [26.414, 47.312] | 2.890 [2.462, 3.403] | 35.481 [30.010, 40.592] | 3.353 [2.935, 3.817] |
| 5% | T8 | 3.444 [2.500, 4.486] | 19.000 [6.122, 34.167] | 4.002 [3.513, 4.539] | 10.673 [7.463, 14.397] | 4.958 [4.467, 5.497] |
| 5% | Gold | 3.316 [2.565, 4.126] | 22.000 [14.118, 29.126] | 3.205 [2.810, 3.659] | 28.462 [22.869, 34.086] | 5.427 [4.869, 6.048] |

#### GE2 10%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 11.437 [9.810, 13.087] | 0.000 [0.000, 0.000] | 10.510 [9.495, 11.582] | 0.000 [0.000, 0.000] | 12.271 [11.395, 13.200] |
| 1% | T1 | 11.437 [9.810, 13.087] | 0.000 [0.000, 0.000] | 10.506 [9.491, 11.579] | 0.041 [0.000, 0.139] | 12.257 [11.383, 13.190] |
| 1% | T2 | 11.224 [9.595, 12.881] | 1.859 [0.427, 3.530] | 10.351 [9.318, 11.442] | 1.516 [0.644, 2.522] | 12.076 [11.205, 13.007] |
| 1% | T3 | 11.097 [9.384, 12.809] | 2.974 [0.800, 5.705] | 10.040 [9.035, 11.110] | 4.467 [2.617, 6.573] | 12.036 [11.192, 12.938] |
| 1% | T4 | 11.182 [9.644, 12.762] | 2.230 [0.368, 4.714] | 10.183 [9.199, 11.237] | 3.115 [1.457, 4.931] | 12.079 [11.207, 13.006] |
| 1% | T5 | 10.927 [9.324, 12.586] | 4.461 [1.434, 7.822] | 10.071 [9.055, 11.156] | 4.180 [2.101, 6.480] | 12.026 [11.169, 12.939] |
| 1% | T6 | 10.969 [9.277, 12.654] | 4.089 [1.229, 8.091] | 10.234 [9.246, 11.294] | 2.623 [1.614, 3.807] | 12.157 [11.290, 13.082] |
| 1% | T7 | 11.437 [9.810, 13.087] | 0.000 [0.000, 0.000] | 10.519 [9.503, 11.593] | -0.082 [-0.290, 0.091] | 10.194 [9.472, 10.939] |
| 1% | T8 | 10.969 [9.277, 12.654] | 4.089 [1.229, 8.091] | 10.247 [9.260, 11.310] | 2.500 [1.443, 3.728] | 10.181 [9.461, 10.925] |
| 1% | Gold | 10.629 [8.929, 12.322] | 7.063 [3.509, 11.290] | 9.700 [8.736, 10.723] | 7.705 [4.943, 10.768] | 11.992 [11.148, 12.889] |
| 2% | T1 | 11.352 [9.692, 13.030] | 0.743 [0.000, 1.917] | 10.415 [9.380, 11.526] | 0.902 [0.239, 1.711] | 12.157 [11.270, 13.104] |
| 2% | T2 | 10.884 [9.213, 12.549] | 4.833 [2.410, 7.955] | 10.178 [9.167, 11.253] | 3.156 [1.996, 4.412] | 11.880 [11.012, 12.795] |
| 2% | T3 | 10.629 [9.061, 12.188] | 7.063 [4.034, 10.141] | 9.511 [8.526, 10.575] | 9.508 [6.452, 12.652] | 11.774 [10.931, 12.674] |
| 2% | T4 | 10.884 [9.262, 12.581] | 4.833 [1.449, 8.696] | 9.765 [8.686, 10.895] | 7.090 [3.945, 10.509] | 11.774 [10.919, 12.673] |
| 2% | T5 | 10.544 [8.913, 12.204] | 7.807 [3.688, 12.360] | 9.429 [8.413, 10.501] | 10.287 [6.896, 13.866] | 11.749 [10.912, 12.628] |
| 2% | T6 | 10.969 [9.277, 12.654] | 4.089 [1.229, 8.091] | 10.217 [9.235, 11.277] | 2.787 [1.698, 4.066] | 12.154 [11.285, 13.081] |
| 2% | T7 | 11.352 [9.692, 13.030] | 0.743 [0.000, 1.917] | 10.428 [9.388, 11.538] | 0.779 [0.081, 1.617] | 10.108 [9.379, 10.866] |
| 2% | T8 | 10.544 [8.913, 12.204] | 7.807 [3.688, 12.360] | 9.442 [8.419, 10.514] | 10.164 [6.716, 13.811] | 9.853 [9.148, 10.583] |
| 2% | Gold | 10.077 [8.426, 11.706] | 11.896 [7.451, 16.907] | 9.058 [8.093, 10.064] | 13.811 [10.097, 17.757] | 11.732 [10.897, 12.612] |
| 5% | T1 | 10.459 [8.845, 12.120] | 8.550 [5.143, 12.613] | 9.528 [8.461, 10.673] | 9.344 [7.015, 11.869] | 10.981 [10.072, 11.939] |
| 5% | T2 | 10.374 [8.692, 12.027] | 9.294 [5.686, 13.736] | 9.666 [8.689, 10.690] | 8.033 [6.525, 9.703] | 11.122 [10.268, 12.015] |
| 5% | T3 | 9.354 [7.745, 10.960] | 18.216 [12.774, 24.164] | 8.085 [7.087, 9.115] | 23.074 [18.182, 28.043] | 10.973 [10.153, 11.828] |
| 5% | T4 | 9.481 [7.705, 11.246] | 17.100 [10.550, 24.667] | 8.658 [7.463, 9.862] | 17.623 [12.417, 23.894] | 11.108 [10.275, 11.984] |
| 5% | T5 | 8.844 [7.200, 10.523] | 22.677 [15.048, 30.882] | 7.999 [6.892, 9.129] | 23.893 [18.101, 30.312] | 10.938 [10.125, 11.785] |
| 5% | T6 | 9.864 [8.098, 11.642] | 13.755 [7.727, 20.861] | 9.412 [8.419, 10.491] | 10.451 [7.684, 13.371] | 11.938 [11.086, 12.840] |
| 5% | T7 | 10.459 [8.845, 12.120] | 8.550 [5.143, 12.613] | 9.541 [8.470, 10.692] | 9.221 [6.866, 11.778] | 9.183 [8.427, 9.973] |
| 5% | T8 | 9.864 [8.098, 11.642] | 13.755 [7.727, 20.861] | 9.425 [8.425, 10.505] | 10.328 [7.506, 13.301] | 10.100 [9.380, 10.840] |
| 5% | Gold | 8.716 [7.017, 10.378] | 23.792 [16.935, 31.553] | 7.796 [6.684, 8.936] | 25.820 [19.970, 32.205] | 11.115 [10.271, 11.999] |

#### GE3 5%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 4.507 [3.547, 5.521] | 0.000 [0.000, 0.000] | 4.385 [3.709, 5.143] | 0.000 [0.000, 0.000] | 5.713 [4.994, 6.496] |
| 1% | T1 | 4.337 [3.362, 5.377] | 3.774 [0.000, 9.804] | 4.282 [3.602, 5.041] | 2.358 [1.057, 3.976] | 5.560 [4.837, 6.345] |
| 1% | T2 | 4.252 [3.327, 5.239] | 5.660 [1.220, 10.925] | 4.238 [3.593, 4.967] | 3.340 [1.199, 5.593] | 5.597 [4.891, 6.364] |
| 1% | T3 | 4.209 [3.321, 5.132] | 6.604 [1.942, 12.150] | 4.195 [3.538, 4.917] | 4.322 [1.935, 7.178] | 5.603 [4.897, 6.374] |
| 1% | T4 | 4.464 [3.529, 5.462] | 0.943 [0.000, 2.941] | 4.273 [3.623, 5.015] | 2.554 [0.802, 4.469] | 5.613 [4.900, 6.389] |
| 1% | T5 | 4.337 [3.434, 5.286] | 3.774 [0.000, 8.511] | 4.269 [3.619, 4.987] | 2.652 [1.100, 4.489] | 5.621 [4.912, 6.391] |
| 1% | T6 | 4.124 [3.181, 5.072] | 8.491 [2.000, 17.949] | 4.217 [3.567, 4.938] | 3.831 [2.142, 5.821] | 5.630 [4.930, 6.375] |
| 1% | T7 | 4.337 [3.362, 5.377] | 3.774 [0.000, 9.804] | 4.282 [3.602, 5.041] | 2.358 [1.057, 3.976] | 4.528 [3.940, 5.161] |
| 1% | T8 | 4.124 [3.181, 5.072] | 8.491 [2.000, 17.949] | 4.217 [3.567, 4.938] | 3.831 [2.142, 5.821] | 4.651 [4.065, 5.267] |
| 1% | Gold | 4.082 [3.153, 5.033] | 9.434 [3.333, 17.391] | 4.058 [3.422, 4.744] | 7.466 [4.049, 11.507] | 5.548 [4.851, 6.310] |
| 2% | T1 | 3.997 [3.097, 4.935] | 11.321 [4.762, 18.978] | 4.014 [3.365, 4.734] | 8.448 [5.443, 12.118] | 5.180 [4.480, 5.930] |
| 2% | T2 | 4.082 [3.136, 5.088] | 9.434 [3.030, 17.593] | 4.148 [3.507, 4.879] | 5.403 [2.922, 8.034] | 5.440 [4.756, 6.184] |
| 2% | T3 | 4.124 [3.258, 5.039] | 8.491 [3.409, 14.286] | 3.976 [3.341, 4.664] | 9.332 [5.860, 13.325] | 5.500 [4.797, 6.260] |
| 2% | T4 | 4.422 [3.490, 5.435] | 1.887 [0.000, 4.301] | 4.182 [3.545, 4.921] | 4.617 [1.501, 8.144] | 5.505 [4.815, 6.239] |
| 2% | T5 | 4.167 [3.281, 5.102] | 7.547 [2.703, 12.987] | 3.963 [3.367, 4.626] | 9.627 [5.939, 13.770] | 5.499 [4.801, 6.257] |
| 2% | T6 | 4.124 [3.181, 5.072] | 8.491 [2.000, 17.949] | 4.217 [3.567, 4.938] | 3.831 [2.142, 5.821] | 5.630 [4.930, 6.375] |
| 2% | T7 | 3.997 [3.097, 4.935] | 11.321 [4.762, 18.978] | 4.014 [3.365, 4.734] | 8.448 [5.443, 12.118] | 4.200 [3.635, 4.810] |
| 2% | T8 | 4.167 [3.281, 5.102] | 7.547 [2.703, 12.987] | 3.963 [3.367, 4.626] | 9.627 [5.939, 13.770] | 4.527 [3.955, 5.142] |
| 2% | Gold | 3.784 [2.867, 4.692] | 16.038 [8.209, 25.610] | 3.790 [3.192, 4.420] | 13.556 [7.912, 20.335] | 5.444 [4.747, 6.202] |
| 5% | T1 | 2.721 [2.066, 3.514] | 39.623 [28.700, 49.600] | 3.015 [2.482, 3.666] | 31.238 [25.151, 37.046] | 3.912 [3.303, 4.601] |
| 5% | T2 | 3.912 [2.982, 4.886] | 13.208 [6.194, 22.059] | 3.838 [3.246, 4.502] | 12.475 [9.265, 15.882] | 4.940 [4.313, 5.621] |
| 5% | T3 | 3.571 [2.787, 4.432] | 20.755 [12.397, 29.269] | 3.373 [2.837, 3.985] | 23.084 [17.193, 28.714] | 5.128 [4.458, 5.863] |
| 5% | T4 | 3.614 [2.738, 4.642] | 19.811 [7.407, 33.333] | 3.691 [3.092, 4.402] | 15.815 [9.441, 22.396] | 5.161 [4.496, 5.873] |
| 5% | T5 | 3.316 [2.491, 4.253] | 26.415 [15.037, 38.298] | 3.222 [2.679, 3.861] | 26.523 [18.386, 34.503] | 5.042 [4.391, 5.762] |
| 5% | T6 | 3.444 [2.622, 4.280] | 23.585 [13.095, 35.065] | 3.911 [3.291, 4.586] | 10.806 [7.484, 14.712] | 5.504 [4.822, 6.228] |
| 5% | T7 | 2.721 [2.066, 3.514] | 39.623 [28.700, 49.600] | 3.015 [2.482, 3.666] | 31.238 [25.151, 37.046] | 3.151 [2.665, 3.690] |
| 5% | T8 | 3.444 [2.622, 4.280] | 23.585 [13.095, 35.065] | 3.911 [3.291, 4.586] | 10.806 [7.484, 14.712] | 4.618 [4.036, 5.232] |
| 5% | Gold | 2.806 [2.050, 3.566] | 37.736 [28.148, 48.750] | 3.045 [2.542, 3.631] | 30.550 [23.887, 37.324] | 5.116 [4.446, 5.844] |

#### GE3 10%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 11.054 [9.025, 13.432] | 0.000 [0.000, 0.000] | 11.023 [9.899, 12.241] | 0.000 [0.000, 0.000] | 13.014 [11.940, 14.104] |
| 1% | T1 | 11.012 [8.989, 13.390] | 0.385 [0.000, 1.255] | 10.984 [9.874, 12.184] | 0.352 [0.000, 0.953] | 12.980 [11.917, 14.067] |
| 1% | T2 | 10.927 [8.839, 13.333] | 1.154 [0.000, 3.226] | 10.837 [9.746, 12.020] | 1.680 [0.766, 2.813] | 12.706 [11.656, 13.767] |
| 1% | T3 | 10.374 [8.439, 12.547] | 6.154 [2.622, 10.156] | 10.575 [9.493, 11.738] | 4.064 [2.226, 6.106] | 12.756 [11.682, 13.841] |
| 1% | T4 | 10.247 [8.538, 12.037] | 7.308 [0.851, 15.926] | 10.510 [9.467, 11.660] | 4.650 [2.221, 7.497] | 12.727 [11.674, 13.803] |
| 1% | T5 | 10.459 [8.492, 12.663] | 5.385 [1.826, 9.524] | 10.549 [9.441, 11.763] | 4.299 [2.641, 6.136] | 12.656 [11.591, 13.739] |
| 1% | T6 | 10.969 [8.934, 13.347] | 0.769 [0.000, 2.066] | 10.712 [9.579, 11.922] | 2.814 [1.766, 4.158] | 12.776 [11.729, 13.837] |
| 1% | T7 | 11.054 [9.018, 13.436] | 0.000 [-1.172, 1.068] | 11.001 [9.891, 12.198] | 0.195 [-0.248, 0.811] | 10.320 [9.475, 11.172] |
| 1% | T8 | 11.012 [8.957, 13.385] | 0.385 [-0.926, 1.810] | 10.730 [9.595, 11.939] | 2.657 [1.588, 3.991] | 10.308 [9.459, 11.160] |
| 1% | Gold | 10.459 [8.802, 12.201] | 5.385 [0.000, 14.234] | 10.523 [9.474, 11.635] | 4.533 [2.052, 7.804] | 12.810 [11.755, 13.877] |
| 2% | T1 | 10.969 [8.936, 13.357] | 0.769 [0.000, 1.961] | 10.846 [9.731, 12.036] | 1.602 [0.665, 2.741] | 12.859 [11.791, 13.947] |
| 2% | T2 | 10.459 [8.390, 12.868] | 5.385 [2.128, 9.723] | 10.540 [9.466, 11.691] | 4.377 [2.831, 6.036] | 12.330 [11.274, 13.388] |
| 2% | T3 | 10.034 [8.117, 12.227] | 9.231 [5.078, 13.866] | 10.028 [8.961, 11.169] | 9.027 [6.481, 11.913] | 12.443 [11.372, 13.521] |
| 2% | T4 | 9.694 [8.000, 11.458] | 12.308 [3.349, 23.198] | 10.049 [9.068, 11.153] | 8.832 [5.348, 12.679] | 12.401 [11.357, 13.477] |
| 2% | T5 | 10.162 [8.179, 12.404] | 8.077 [3.822, 13.063] | 10.140 [9.076, 11.295] | 8.011 [5.631, 10.622] | 12.477 [11.417, 13.549] |
| 2% | T6 | 10.969 [8.934, 13.347] | 0.769 [0.000, 2.066] | 10.708 [9.571, 11.920] | 2.853 [1.799, 4.204] | 12.774 [11.726, 13.836] |
| 2% | T7 | 11.012 [8.961, 13.418] | 0.385 [-0.962, 1.754] | 10.863 [9.747, 12.058] | 1.446 [0.494, 2.572] | 10.216 [9.360, 11.065] |
| 2% | T8 | 10.204 [8.203, 12.458] | 7.692 [3.265, 12.690] | 10.152 [9.086, 11.312] | 7.894 [5.501, 10.507] | 10.047 [9.216, 10.882] |
| 2% | Gold | 9.779 [8.238, 11.485] | 11.538 [4.369, 19.506] | 9.782 [8.772, 10.919] | 11.254 [7.645, 14.865] | 12.466 [11.414, 13.524] |
| 5% | T1 | 9.991 [7.914, 12.416] | 9.615 [5.618, 14.592] | 9.838 [8.714, 11.055] | 10.746 [8.346, 13.675] | 11.623 [10.585, 12.672] |
| 5% | T2 | 9.906 [7.847, 12.288] | 10.385 [6.000, 15.962] | 10.006 [8.948, 11.122] | 9.222 [7.189, 11.530] | 11.465 [10.477, 12.460] |
| 5% | T3 | 8.631 [6.784, 10.745] | 21.923 [15.417, 28.633] | 8.645 [7.616, 9.825] | 21.571 [16.824, 26.082] | 11.610 [10.565, 12.672] |
| 5% | T4 | 8.461 [6.935, 10.241] | 23.462 [11.764, 35.556] | 8.791 [7.774, 9.972] | 20.242 [13.790, 26.736] | 11.596 [10.575, 12.654] |
| 5% | T5 | 8.673 [6.857, 10.888] | 21.538 [15.358, 28.105] | 8.826 [7.780, 10.024] | 19.930 [15.436, 24.442] | 11.531 [10.517, 12.567] |
| 5% | T6 | 9.226 [7.220, 11.627] | 16.538 [8.299, 25.958] | 9.877 [8.716, 11.094] | 10.395 [7.354, 14.223] | 12.307 [11.297, 13.324] |
| 5% | T7 | 10.034 [7.950, 12.457] | 9.231 [5.128, 14.286] | 9.851 [8.726, 11.067] | 10.629 [8.233, 13.548] | 9.235 [8.423, 10.044] |
| 5% | T8 | 9.226 [7.220, 11.627] | 16.538 [8.299, 25.958] | 9.890 [8.727, 11.110] | 10.277 [7.249, 14.097] | 10.223 [9.378, 11.072] |
| 5% | Gold | 8.333 [6.982, 9.764] | 24.615 [17.130, 31.487] | 8.451 [7.488, 9.501] | 23.329 [18.928, 27.666] | 11.697 [10.666, 12.733] |

#### GE4 5%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 4.379 [3.212, 5.742] | 0.000 [0.000, 0.000] | 4.458 [3.680, 5.321] | 0.000 [0.000, 0.000] | 5.964 [5.219, 6.817] |
| 1% | T1 | 4.082 [2.926, 5.420] | 6.796 [1.370, 13.725] | 4.243 [3.418, 5.145] | 4.831 [2.396, 7.741] | 5.797 [5.032, 6.665] |
| 1% | T2 | 4.294 [3.135, 5.637] | 1.942 [0.000, 5.155] | 4.394 [3.624, 5.243] | 1.449 [0.562, 2.658] | 5.840 [5.104, 6.680] |
| 1% | T3 | 4.124 [2.945, 5.492] | 5.825 [1.205, 11.957] | 4.238 [3.444, 5.104] | 4.928 [2.407, 7.908] | 5.795 [5.080, 6.585] |
| 1% | T4 | 4.294 [3.125, 5.658] | 1.942 [0.000, 5.195] | 4.329 [3.552, 5.194] | 2.899 [1.042, 5.196] | 5.834 [5.096, 6.680] |
| 1% | T5 | 4.167 [3.019, 5.498] | 4.854 [0.820, 10.448] | 4.269 [3.504, 5.114] | 4.251 [2.209, 6.673] | 5.755 [5.043, 6.536] |
| 1% | T6 | 4.252 [3.068, 5.599] | 2.913 [0.000, 7.207] | 4.350 [3.581, 5.203] | 2.415 [1.066, 4.242] | 5.905 [5.163, 6.752] |
| 1% | T7 | 4.082 [2.926, 5.420] | 6.796 [1.370, 13.725] | 4.243 [3.418, 5.145] | 4.831 [2.396, 7.741] | 4.566 [3.985, 5.192] |
| 1% | T8 | 4.252 [3.068, 5.599] | 2.913 [0.000, 7.207] | 4.350 [3.581, 5.203] | 2.415 [1.066, 4.242] | 4.692 [4.122, 5.298] |
| 1% | Gold | 4.124 [2.959, 5.464] | 5.825 [1.786, 11.340] | 4.174 [3.452, 4.956] | 6.377 [2.880, 10.327] | 5.849 [5.111, 6.688] |
| 2% | T1 | 3.699 [2.596, 4.964] | 15.534 [7.692, 24.577] | 3.993 [3.170, 4.910] | 10.435 [6.497, 15.105] | 5.540 [4.768, 6.415] |
| 2% | T2 | 4.209 [3.060, 5.543] | 3.883 [0.000, 9.184] | 4.303 [3.560, 5.136] | 3.478 [1.642, 5.604] | 5.723 [5.006, 6.548] |
| 2% | T3 | 3.784 [2.684, 5.078] | 13.592 [6.780, 21.495] | 3.937 [3.202, 4.727] | 11.691 [7.559, 15.692] | 5.649 [4.945, 6.423] |
| 2% | T4 | 4.167 [3.011, 5.533] | 4.854 [0.000, 11.905] | 4.204 [3.444, 5.053] | 5.700 [2.780, 8.874] | 5.691 [4.979, 6.484] |
| 2% | T5 | 3.827 [2.710, 5.104] | 12.621 [6.186, 20.161] | 3.946 [3.196, 4.748] | 11.498 [7.069, 15.925] | 5.635 [4.931, 6.415] |
| 2% | T6 | 4.252 [3.068, 5.599] | 2.913 [0.000, 7.207] | 4.350 [3.581, 5.203] | 2.415 [1.066, 4.242] | 5.905 [5.163, 6.752] |
| 2% | T7 | 3.699 [2.596, 4.964] | 15.534 [7.692, 24.577] | 3.993 [3.170, 4.910] | 10.435 [6.497, 15.105] | 4.353 [3.774, 4.972] |
| 2% | T8 | 3.827 [2.710, 5.104] | 12.621 [6.186, 20.161] | 3.946 [3.196, 4.748] | 11.498 [7.069, 15.925] | 4.525 [3.963, 5.123] |
| 2% | Gold | 4.039 [2.909, 5.345] | 7.767 [3.226, 13.187] | 3.894 [3.231, 4.625] | 12.657 [8.111, 17.593] | 5.669 [4.957, 6.468] |
| 5% | T1 | 2.551 [1.675, 3.615] | 41.748 [29.661, 54.795] | 2.808 [2.092, 3.706] | 37.005 [27.961, 46.433] | 4.254 [3.510, 5.103] |
| 5% | T2 | 3.784 [2.744, 4.953] | 13.592 [5.618, 22.727] | 4.006 [3.285, 4.814] | 10.145 [6.860, 13.840] | 5.217 [4.577, 5.919] |
| 5% | T3 | 3.316 [2.356, 4.464] | 24.272 [14.563, 33.871] | 3.364 [2.731, 4.052] | 24.541 [18.802, 30.110] | 5.287 [4.624, 6.020] |
| 5% | T4 | 3.827 [2.701, 5.149] | 12.621 [4.630, 22.222] | 3.666 [2.897, 4.536] | 17.778 [11.725, 25.021] | 5.231 [4.550, 5.975] |
| 5% | T5 | 3.274 [2.285, 4.429] | 25.243 [15.294, 35.484] | 3.278 [2.640, 3.974] | 26.473 [20.582, 32.262] | 5.210 [4.549, 5.951] |
| 5% | T6 | 3.571 [2.381, 4.915] | 18.447 [9.615, 30.588] | 3.941 [3.209, 4.764] | 11.594 [7.828, 16.080] | 5.697 [4.984, 6.498] |
| 5% | T7 | 2.551 [1.675, 3.615] | 41.748 [29.661, 54.795] | 2.808 [2.092, 3.706] | 37.005 [27.961, 46.433] | 3.318 [2.766, 3.909] |
| 5% | T8 | 3.571 [2.381, 4.915] | 18.447 [9.615, 30.588] | 3.941 [3.209, 4.764] | 11.594 [7.828, 16.080] | 4.649 [4.088, 5.250] |
| 5% | Gold | 3.316 [2.339, 4.453] | 24.272 [15.294, 33.673] | 3.196 [2.585, 3.858] | 28.309 [23.126, 33.273] | 5.295 [4.603, 6.070] |

#### GE4 10%

| Budget | Arm | FER R | Q R | FER all | Q all | WER general |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | T0 | 10.204 [8.418, 12.126] | 0.000 [0.000, 0.000] | 10.919 [9.616, 12.343] | 0.000 [0.000, 0.000] | 13.601 [12.197, 15.109] |
| 1% | T1 | 10.204 [8.418, 12.126] | 0.000 [0.000, 0.000] | 10.898 [9.599, 12.324] | 0.197 [0.042, 0.381] | 13.521 [12.122, 15.029] |
| 1% | T2 | 9.991 [8.248, 11.901] | 2.083 [0.388, 4.255] | 10.730 [9.463, 12.145] | 1.736 [0.983, 2.497] | 13.361 [11.991, 14.827] |
| 1% | T3 | 9.949 [8.139, 11.892] | 2.500 [0.478, 5.556] | 10.691 [9.341, 12.158] | 2.091 [0.816, 3.788] | 13.389 [12.007, 14.872] |
| 1% | T4 | 10.162 [8.369, 12.105] | 0.417 [0.000, 1.456] | 10.747 [9.492, 12.087] | 1.578 [0.451, 3.201] | 13.388 [12.008, 14.880] |
| 1% | T5 | 10.077 [8.248, 12.037] | 1.250 [0.000, 3.049] | 10.725 [9.389, 12.184] | 1.775 [0.722, 3.163] | 13.401 [12.007, 14.905] |
| 1% | T6 | 9.821 [8.030, 11.722] | 3.750 [0.775, 8.077] | 10.613 [9.336, 12.022] | 2.801 [1.591, 4.260] | 13.453 [12.081, 14.930] |
| 1% | T7 | 10.204 [8.418, 12.126] | 0.000 [0.000, 0.000] | 10.898 [9.599, 12.324] | 0.197 [0.042, 0.381] | 10.623 [9.541, 11.763] |
| 1% | T8 | 9.821 [8.030, 11.722] | 3.750 [0.775, 8.077] | 10.613 [9.336, 12.022] | 2.801 [1.591, 4.260] | 10.666 [9.582, 11.814] |
| 1% | Gold | 9.736 [7.969, 11.634] | 4.583 [1.767, 8.462] | 10.398 [9.054, 11.841] | 4.773 [2.607, 7.655] | 13.278 [11.901, 14.757] |
| 2% | T1 | 10.077 [8.267, 12.025] | 1.250 [0.000, 2.817] | 10.751 [9.433, 12.232] | 1.538 [0.519, 2.884] | 13.372 [11.977, 14.881] |
| 2% | T2 | 9.694 [7.938, 11.644] | 5.000 [1.905, 8.791] | 10.488 [9.232, 11.893] | 3.945 [2.730, 5.263] | 12.955 [11.602, 14.392] |
| 2% | T3 | 9.651 [7.863, 11.584] | 5.417 [2.357, 9.565] | 10.290 [8.943, 11.764] | 5.759 [3.688, 8.168] | 13.139 [11.785, 14.607] |
| 2% | T4 | 9.991 [8.234, 11.908] | 2.083 [0.376, 4.364] | 10.467 [9.213, 11.836] | 4.142 [2.617, 5.783] | 13.113 [11.739, 14.590] |
| 2% | T5 | 9.821 [7.990, 11.835] | 3.750 [1.224, 6.897] | 10.441 [9.125, 11.886] | 4.379 [2.427, 6.408] | 13.202 [11.843, 14.672] |
| 2% | T6 | 9.779 [7.974, 11.673] | 4.167 [0.775, 9.223] | 10.609 [9.334, 12.018] | 2.840 [1.621, 4.312] | 13.450 [12.079, 14.927] |
| 2% | T7 | 10.077 [8.267, 12.025] | 1.250 [0.000, 2.817] | 10.751 [9.433, 12.232] | 1.538 [0.519, 2.884] | 10.509 [9.430, 11.663] |
| 2% | T8 | 9.821 [7.990, 11.835] | 3.750 [1.224, 6.897] | 10.441 [9.125, 11.886] | 4.379 [2.427, 6.408] | 10.510 [9.420, 11.658] |
| 2% | Gold | 9.311 [7.574, 11.151] | 8.750 [4.407, 14.368] | 9.842 [8.561, 11.173] | 9.862 [6.851, 13.551] | 12.965 [11.625, 14.401] |
| 5% | T1 | 9.524 [7.670, 11.548] | 6.667 [2.827, 11.618] | 10.092 [8.795, 11.531] | 7.574 [4.861, 10.712] | 12.414 [11.057, 13.864] |
| 5% | T2 | 9.354 [7.609, 11.261] | 8.333 [4.367, 13.236] | 10.088 [8.831, 11.464] | 7.613 [6.031, 9.491] | 12.206 [10.901, 13.598] |
| 5% | T3 | 8.631 [6.918, 10.529] | 15.417 [9.474, 21.908] | 9.166 [7.892, 10.546] | 16.055 [12.510, 19.742] | 12.404 [11.071, 13.833] |
| 5% | T4 | 9.396 [7.661, 11.285] | 7.917 [4.583, 11.521] | 9.545 [8.289, 10.956] | 12.584 [9.483, 15.784] | 12.241 [10.927, 13.687] |
| 5% | T5 | 8.503 [6.818, 10.386] | 16.667 [9.470, 24.616] | 9.127 [7.928, 10.468] | 16.410 [12.061, 20.631] | 12.240 [10.957, 13.627] |
| 5% | T6 | 8.206 [6.659, 9.877] | 19.583 [11.296, 29.020] | 9.748 [8.589, 10.991] | 10.730 [7.796, 13.816] | 12.987 [11.667, 14.397] |
| 5% | T7 | 9.524 [7.670, 11.548] | 6.667 [2.827, 11.618] | 10.092 [8.795, 11.531] | 7.574 [4.861, 10.712] | 9.784 [8.728, 10.899] |
| 5% | T8 | 8.206 [6.659, 9.877] | 19.583 [11.296, 29.020] | 9.748 [8.589, 10.991] | 10.730 [7.796, 13.816] | 10.578 [9.506, 11.704] |
| 5% | Gold | 7.908 [6.361, 9.595] | 22.500 [16.667, 28.978] | 8.791 [7.610, 10.060] | 19.487 [15.698, 23.615] | 12.378 [11.087, 13.778] |

All 224 channel, budget and arm cells contribute to the [scalar comparison ledger](EXP4_checks.csv). The [paired contrasts](EXP4_paired_checks.csv) cover T3−T1, T5−T1, T6−T1, T5−T3, T6−T3 and T8−T7. The [transport ledger](EXP4_capacity_checks.csv) compares target incidence and analytic bounds with a separate enumeration of packet-loss states and a byte-constrained optimization of compact records.

## 4 · Execution record and scope

The Stage 5 lock’s Section 3 recovery changes supersede the original visual launcher hash. The archived Attempt 1 inventory and preflight receipt record the earlier launcher as `75e297472539ab0edb14fa9929039e4c5ecca2a7f68994fe640c8860016c637c`. The previous source was not substituted or rerun. The short Attempt 1 receipt has a different digest from the one printed beside its name in Section 3. Its linked full report matches the locked digest exactly. All 16 entries of the archived checksum list verified. Both report hashes appear below.

Before execution both first-attempt markers existed and both second-attempt markers were absent. EXP1 contained only the source archive and start marker. EXP4 had only a lock receipt among its holdout outputs. No saved channel scores were present. The archived diagnosis records an OpenMP stall and a U+00A0 alignment halt. Both attempts’ start markers remain intact. Both second-attempt launches used exclusive marker creation. No retries followed.

The frozen interpreter ran on CPU with an empty CUDA device list, bytecode writing disabled by environment and the -B flag, and one OpenBLAS thread. EXP4 used eight workers with one OpenMP/MKL thread. EXP1 used eight spawn workers with four threads each and the locked runner set its CPU parent to 16 PyTorch threads. The runner used float32 model inference. The audit used float64 arithmetic.

Python 3.10.12 · NumPy 2.2.6 · SciPy 1.15.3 · PyTorch 2.11.0+cu128

| Run | Start UTC | Completion UTC | Outcome |
| --- | --- | --- | --- |
| EXP4 and supplied verifier | 2026-12-27T19:26:25Z | 2026-12-27T19:26:56Z | Exit 0 |
| EXP1 | 2026-12-27T19:26:56Z | 2026-12-27T19:42:13Z | Exit 0 |

EXP1 used seed 41704 for pairing, 42004/42005 for matched observations and 42504/42505 for deployment. The text seed was 20261228. CPU timings are measurements. I verified their conversions against recorded nanoseconds and checked the visual runtime against its rounded log entry. The scalar error metric covers recomputable values. It excludes direct clock readings, identity strings and file digests.

### 4.1 · Sealed populations and privacy

| Population | Evidence | Evaluation in this run |
| --- | --- | --- |
| MNIST · 1,800 images | Only the SVHN field of the shared manifest supplied images. No MNIST data file, D1 result or D1 confirmation path was used. | 0 |
| EXP2 · 15 audio pairs | No holdout marker, log or score. Audio output inventory unchanged. | 0 |
| EXP3 · 100 BSDS300 test images | No test marker, log or score. Image output inventory unchanged. | 0 |

I compared names, sizes, modification and change times across 61 files in the EXP2 and EXP3 output trees and EXP1 development and preflight directories. The original 52 R004 files also retained their checksums. These checks support non-evaluation within the observed workspace and run. The evidence cannot establish a complete history of reads by unrelated processes.

The final recursive byte scan of R004 included hidden files, binary content, both text markers and the audit package. It found zero instances of the four specified private path strings, zero Python cache directories and zero compiled Python files. Both text markers were clean and retained.

### 4.2 · SHA-256 ledger

#### Locked inputs and certified development manifests

| Artifact | SHA-256 |
| --- | --- |
| EXP1 / run_exp1.py | `e988a0cc1a4c44ce9c415c8b38c8c7a2ebe91691cf10ecfdde77d13eae279dc3` |
| EXP1 / protocol.py | `1b13d154beb524818bbbbcecd9de6235f36c8f95c2e7389127b925d25f98279c` |
| EXP1 / deployment.py | `3f032f209f576ec824c640e7972a35088053f333641d54f4c84be8572b8a92cc` |
| EXP1 / report.py | `8055b4c81c8a212bb274d109cfbf14f8afbcc21171b5f09ba51dc9da86b3a7a0` |
| R001 / receiver.py | `5c118ba073738566d3df616b7929caf43360d36b6fd69f02e61a2ad091a00cef` |
| Records / R001_exp1/ckpt/backbone.pt | `fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a` |
| EXP1 dev / calibration_lock.json | `f30ea5e6a7ec3369282423b6cda0ff1c1a8a1a324b5406d5f6f14e7fcf4ea8e7` |
| Splits / holdout_locked/exp1_visual_holdout_manifest.json | `c8be773aa1d717308037d27e1805ee2ae333e3a7029cc8199efacd638c3fe79e` |
| EXP4 / run_exp4.py | `29bab9e9cbaf3e218a6e22ed13b494cb6d2839c1d2e01a54be04a1fe981da754` |
| EXP4 / language.py | `901305831b0766788e538e676110306296605e5a15e77059814e095d4db8df37` |
| EXP4 / wire.py | `a34cb07723c6e81608cf83803198fbc2d6523cbe7d6dcc534a954c6581e129e6` |
| EXP4 / report.py | `3bb81324ea88d87e91e335401afe62f52db023b0a1662262c6ea481a57868575` |
| EXP4 / audit.py | `6c2de95b2a2da0061b6fed7cd152c2181eadd956761534b8ef0dbc7ac5cd03c1` |
| EXP4 / calibration_lock.json | `aa18c152048bf7ea77ea0f7f908ad2832d55888edb535ea0e507b20027b3b285` |
| Splits / holdout_locked/exp4_ud_ewt_holdout_manifest.json | `aa0a98740cf0a93bf795b1c305b98824f6e9b68351e81440636c326780f8b853` |
| Records / R004_S5_confirmation_forensics/audit.md | `fed8d09258d36e10969deb740c077997c4e4f1e7ae5545f2bcdeeaefd584127b` |
| EXP1 / confirm_svhn_only.py | `d6e7f5d300d0cbbcd95e4e2e39976c5e9ba7d8cb5cb27bdfe8a9f2cf9b2eaf0b` |
| EXP4 / confirm_holdout_u00a0_safe.py | `e4ad555be6f82bef1fb84843f2ed86b5ccd9b92a2088fdbe115d6d94b47bf39e` |
| Splits / dev_only/exp1_visual_dev_manifest.json | `8e8efa7e2e61f2b834732e4df8a20bb53a69e204d0d5c371a127e9df6663dd9b` |
| Splits / dev_only/exp4_ud_ewt_dev_manifest.json | `cb4a9f0e65a613b3cdf3ecff4b602f8053f137794a04fd031627559285c73863` |

#### Control files and historical receipt

| Artifact | SHA-256 |
| --- | --- |
| STAGE5_CONFIRMATION_LOCK_zh.md | `00c1dc249c3fb7bfb89326abc6903a29203d6b286f9d9e46e245901d6a0f713a` |
| EXP4 / verify_exp4.py | `17132f8dd804aa45a5aa7e46a86da69344e51b6c92ba5a6f75f6e0bce78f2be9` |
| EXP4 / stage5_started.json | `9eb1e3df9cc8903d3733093158cb2e170909e6f1115fe13a874ad95cd24b4df8` |
| EXP4 / dev_summary.json | `0b130458d4f639792811f8515d7b0fff80cb286bf96b22cb4f264680f95348fe` |
| EXP1 / dev_summary.json | `c7088f1a2507048100e0afe52a93fb525be8e5c04fa73e47ba320f2905805327` |
| Visual raw / started | `f0664ad5ea0fd46b6b1b81a48994b852262310d720230c10e776f0097a02eaa5` |
| Text raw / holdout_lock_receipt.json | `64bcf66cee0b2e32fcad2efcfb90b045c4c103cd7b1b760e3c7d83451f88b53e` |
| R001 / backbone.py | `22a04c977e4dd6fdada3ccda445e120a0afb1a378e299d9e0fc00b7597c0c7c4` |
| Records / R004_S5_confirm_audit.md | `dfe421aa187e0d938751361dbee21688e65d3331d9fa4f740a4d41d0f30110b2` |

#### Raw artifacts, markers and exported results

| Artifact | SHA-256 |
| --- | --- |
| Visual raw / confirm_D0.npz | `dc45b2dde40a2f2dd98d4360b7ecc7d1960e6215405d7ef7df50ff2be9320874` |
| Visual raw / confirm_D0_C0.npz | `f98a4bb6d2ce47732317847d60cc0ad8e4ed74724518ce852583f50c218ded04` |
| Visual raw / confirm_D0_C0_frames.npz | `b92ed1a750488e134971468047570ca28422ba7c9b91b314f03cf6429e2cd40f` |
| Visual raw / confirm_D0_C1.npz | `1befa12e4b8b3fab6141f052bd879e6424398662b7e3c1a1b8cb23473da91797` |
| Visual raw / confirm_D0_C1_frames.npz | `5535fb06d1da22fb99109f476fb6e4bd62ab2f2add2cd21bdddd398454eaa624` |
| Visual raw / confirm_svhn_summary.json | `9d10a720aec1918ac70019e91fc2ba011f2cf1ec8377ad454e48781dff8c4643` |
| Visual raw / started_attempt2_spawn | `75b2e38fecfe643fcbb5fdebb2bf6850d77181266e307c9969f5128f548e15f0` |
| EXP1 / holdout_svhn_confirm_summary.json | `9d10a720aec1918ac70019e91fc2ba011f2cf1ec8377ad454e48781dff8c4643` |
| EXP4 / stage5_attempt2_started.json | `b258ddb8f800826ddeb3675ec81ea838bcd202a91414aed5d9b53f92078880ac` |
| EXP4 / holdout_paired.json | `008ff3f865d6a2936cf21149c1f188c80efb2845ef9bcb6068636f58b50f8dad` |
| EXP4 / holdout_summary.json | `993f19b51b3ea2e114c4f2d73a08a9900ed754ce8328ab3491c38102b7c79644` |
| EXP4 / holdout_verification.json | `bdc76c4174db4b03f34bc437aedf26ae8d290dcc3b199c542b1efc370106e942` |
| Text raw / holdout_capacity.json | `435984c7247fc747a9a0a26344367a2ebeda965ff227e82bee30d13d20897217` |
| Text raw / holdout_masks.json | `71eca89caa88ce67439bf9c5f5994224da2496ca73a8b40950abdc913a9399f9` |
| Text raw / holdout_meta.json | `98bbdb451d5ae29b2a2edea523d16e3b2f6d9932dc7b3f7c9d9419b5d027891f` |
| Text raw / holdout_per_doc.jsonl | `acfe351f3073c012f83589ea917504a163dc15af6010eb61a1cb69aa19571886` |
| Audit / exp1.log | `28824815780161ab2d1d08325b64fcb75a61c055fda6fa9218ef38cb6b21961f` |
| Audit / exp4.log | `001e98094cda29562d58aa31167593a0cb517a4ced1e8a1acc16e6df89f844d5` |
| Audit / verify.log | `bdc76c4174db4b03f34bc437aedf26ae8d290dcc3b199c542b1efc370106e942` |
| Audit / attempt1_D0.npz | `dc45b2dde40a2f2dd98d4360b7ecc7d1960e6215405d7ef7df50ff2be9320874` |

The general-purpose figure uses Matplotlib 3.10.9 and the interval data in the numerical supplements. The scientific-visualization skill informed the display and contrast checks. No specific journal format was assumed.

The [package checksums](SHA256SUMS) cover both report formats, the numeric ledgers, the stage B table, the independent calculations and their exact numerical outputs. Inputs and raw holdout records remain in their original locations. The CSV and JSON rates are fractions unless a column names another unit. The report uses percentages and percentage points.

The [visual](exp1.txt), [text](exp4.txt) and [capacity](capacity.txt) supplements are the standalone programs supplied to Python on standard input. They use environment variables for file locations. F designates the private audit directory containing the preserved source archive and run log. A, B and V designate the two raw output roots and the visual confirmation subdirectory. X and Y designate the experiment directories. S designates the split root and O the raw-output parent. LOCAL_DIR designates the local data root.
