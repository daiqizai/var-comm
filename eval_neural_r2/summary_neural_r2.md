# Wireless neural evaluation R2

Evaluated 12,294 clip-seed runs across 72 sequences and 1,260,432 arm-specific wireless frames. Capacity and charge checks passed on all exported frames.

## Primary endpoints

The matched A3 arm spent at least as many REs per frame as S2 on average in each full regime. Significance counts use the two-sided exact paired test after Holm adjustment at 0.05.

| Endpoint | Favors S2 | Significant for S2 | Significant for A3 | S2 minus A3 range |
|---|---:|---:|---:|---:|
| Hold (pp) | 7/7 | 7/7 | 0/7 | -3.704 to -2.037 |
| P10 (dB) | 2/7 | 0/7 | 1/7 | -0.185 to +0.137 |
| Mean (dB) | 0/7 | 0/7 | 7/7 | -0.648 to -0.251 |

## Matched comparisons

Differences are S2_PLH minus A3_Matched. Negative hold differences indicate fewer held frames. Intervals are paired hierarchical bootstrap 95% intervals. Holm correction is applied separately by family and endpoint.

### xiph30/all

| Regime | Peak | RE S2 / matched | Δ hold pp [CI], Holm p | Δ P10 dB [CI], Holm p | Δ mean dB [CI], Holm p |
|---|---:|---:|---:|---:|---:|
| TDLA_30kmh_6dB | 1048 | 1009.76 / 1023.97 | -3.704 [-5.037, -2.593], 1.863e-08 | -0.068 [-0.203, 0.066], 0.5645 | -0.490 [-0.637, -0.340], 7.153e-07 |
| TDLA_30kmh_8dB | 1040 | 1002.38 / 1013.96 | -2.037 [-2.824, -1.333], 5.253e-07 | -0.185 [-0.311, -0.060], 0.02119 | -0.592 [-0.738, -0.444], 1.676e-07 |
| TDLA_30kmh_10dB | 1056 | 995.41 / 1009.08 | -2.231 [-3.056, -1.491], 1.341e-07 | -0.185 [-0.338, -0.036], 0.05903 | -0.648 [-0.773, -0.521], 1.304e-08 |
| TDLC_60kmh_8dB | 1064 | 982.46 / 1000.44 | -2.880 [-4.130, -1.824], 2.98e-08 | -0.169 [-0.326, 0.007], 0.2189 | -0.634 [-0.761, -0.499], 1.118e-07 |
| TDLC_120kmh_8dB | 1064 | 988.12 / 1007.36 | -2.694 [-3.981, -1.694], 1.304e-08 | -0.157 [-0.321, 0.023], 0.2652 | -0.630 [-0.769, -0.493], 1.118e-07 |
| StochBlockage_8dB | 1048 | 995.63 / 1006.67 | -2.046 [-3.046, -1.167], 2.503e-06 | +0.137 [-0.056, 0.343], 0.3446 | -0.251 [-0.348, -0.153], 3.666e-06 |
| StochBlockage_10dB | 1064 | 990.27 / 1006.32 | -2.259 [-2.963, -1.639], 1.304e-08 | +0.026 [-0.166, 0.231], 0.7622 | -0.364 [-0.470, -0.259], 1.118e-07 |

### davis30/all

| Regime | Peak | RE S2 / matched | Δ hold pp [CI], Holm p | Δ P10 dB [CI], Holm p | Δ mean dB [CI], Holm p |
|---|---:|---:|---:|---:|---:|
| TDLA_30kmh_8dB | 1048 | 1015.64 / 1030.60 | -1.825 [-2.857, -0.952], 1.526e-05 | +0.004 [-0.235, 0.336], 1 | -0.069 [-0.210, 0.083], 0.2925 |
| StochBlockage_10dB | 1072 | 1002.53 / 1018.40 | -1.349 [-2.381, -0.397], 0.003662 | +0.019 [-0.231, 0.310], 1 | -0.111 [-0.254, 0.030], 0.1389 |

### davis30/p_only

| Regime | Peak | RE S2 / matched | Δ hold pp [CI], Holm p | Δ P10 dB [CI], Holm p | Δ mean dB [CI], Holm p |
|---|---:|---:|---:|---:|---:|
| TDLA_30kmh_8dB | 1048 | 1016.00 / 1031.25 | -1.966 [-3.077, -1.026], 1.526e-05 | +0.046 [-0.188, 0.391], 0.8815 | -0.049 [-0.198, 0.110], 0.4671 |
| StochBlockage_10dB | 1072 | 1002.97 / 1020.97 | -1.453 [-2.564, -0.427], 0.005127 | +0.183 [-0.100, 0.531], 0.2588 | -0.095 [-0.245, 0.055], 0.2971 |

### hd720/all

| Regime | Peak | RE S2 / matched | Δ hold pp [CI], Holm p | Δ P10 dB [CI], Holm p | Δ mean dB [CI], Holm p |
|---|---:|---:|---:|---:|---:|
| TDLA_30kmh_8dB | 8264 | 8060.25 / 8076.60 | -2.083 [-3.530, -0.752], 0.009766 | +0.054 [-0.263, 0.474], 0.9229 | -0.409 [-0.575, -0.239], 0.001953 |
| StochBlockage_10dB | 8232 | 7993.54 / 8014.28 | -1.157 [-2.604, 0.058], 0.05469 | +0.129 [-0.104, 0.378], 0.4678 | -0.207 [-0.393, -0.019], 0.03369 |

## Mechanism and held-out sensitivity

Mean RGB PSNR in dB. The no-rescue arm uses progressive weights. The frozen rescue arm also changes the weights, so the adjacent comparison combines two changes.

| Xiph regime | A3 | No rescue | Frozen rescue | S2 | Held-out S2 − matched |
|---|---:|---:|---:|---:|---:|
| TDLA_30kmh_6dB | 28.886 | 28.308 | 28.973 | 28.437 | -0.526 |
| TDLA_30kmh_8dB | 29.564 | 28.938 | 29.615 | 29.071 | -0.634 |
| TDLA_30kmh_10dB | 30.234 | 29.538 | 30.305 | 29.710 | -0.704 |
| TDLC_60kmh_8dB | 28.434 | 27.842 | 28.558 | 28.011 | -0.614 |
| TDLC_120kmh_8dB | 28.524 | 27.932 | 28.614 | 28.092 | -0.621 |
| StochBlockage_8dB | 27.606 | 27.264 | 27.743 | 27.465 | -0.266 |
| StochBlockage_10dB | 28.507 | 28.073 | 28.668 | 28.334 | -0.389 |

## Grant sweep

Analytic PCHIP integration uses common log charged RE and quality support on the increasing frontier. CBR is proportional to mean charged RE at fixed geometry.

- TDLA_30kmh_8dB/all S2 versus A3 gives -0.520 dB and +17.381% BD-CBR.
- TDLA_30kmh_8dB/heldout_20 S2 versus A3 gives -0.578 dB and +20.702% BD-CBR.
- AWGN_9dB/all S2 versus A3 gives -0.622 dB and +21.002% BD-CBR.
- AWGN_9dB/heldout_20 S2 versus A3 gives -0.637 dB and +23.000% BD-CBR.

## Empirical Theorem 1 check

Primary frequencies use all slots. Split sensitivity uses identical slots selected by the S2 split indicator in all four arms. h0 uses A2_FBL, h_IR uses A3. L/A is the ratio of mean natural log MSE differences base vs full and TX hold vs full on S2 split slots. No splits or nonpositive A give null margins. Exact sign ties require equal signs. Positive margins predict higher PSNR and lower hold. Correlations use signed S2 minus matched differences. This is a descriptive test across adaptive policies.

- all, psnr across 18 estimable cells gives sign accuracy 0.056, Pearson r -0.245 and Spearman ρ -0.379.
- all, hold across 18 estimable cells gives sign accuracy 0.944, Pearson r -0.749 and Spearman ρ -0.899.
- split, psnr across 18 estimable cells gives sign accuracy 0.444, Pearson r 0.156 and Spearman ρ 0.296.
- split, hold across 18 estimable cells gives sign accuracy 0.722, Pearson r -0.568 and Spearman ρ -0.781.

The all-frame margin agreed with the direction of the hold change in 17 of 18 cells and with mean PSNR in 1 of 18. The two policies choose different source rates and use different full reconstructions. The price margin omits this full reconstruction gap. The table decomposes the measured mean PSNR difference into the TX full reconstruction gap and the difference in realized delivery penalties. The latter includes reference history and can be negative.

| Cell | Split frames | L/A | Margin | Full gap dB | Delivery advantage dB | Δ RGB dB |
|---|---:|---:|---:|---:|---:|---:|
| davis30/TDLA_30kmh_8dB | 756 | 0.1128 | +0.00653 | -0.131 | +0.061 | -0.069 |
| davis30/StochBlockage_10dB | 771 | 0.1184 | +0.00015 | -0.147 | +0.036 | -0.111 |
| hd720/StochBlockage_10dB | 380 | 0.0976 | +0.00609 | -0.253 | +0.046 | -0.207 |
| hd720/TDLA_30kmh_8dB | 476 | 0.0913 | +0.01386 | -0.426 | +0.017 | -0.409 |
| hd720/AWGN_6dB | 554 | 0.1025 | +0.01420 | -0.256 | -0.150 | -0.406 |
| xiph30/TDLA_30kmh_6dB | 6112 | 0.1097 | +0.02788 | -0.496 | +0.006 | -0.490 |
| xiph30/TDLA_30kmh_8dB | 5080 | 0.1124 | +0.01328 | -0.566 | -0.026 | -0.592 |
| xiph30/TDLA_30kmh_10dB | 6174 | 0.1060 | +0.01554 | -0.648 | -0.000 | -0.648 |
| xiph30/TDLC_60kmh_8dB | 5279 | 0.1048 | +0.02025 | -0.561 | -0.073 | -0.634 |
| xiph30/TDLC_120kmh_8dB | 5739 | 0.1071 | +0.01820 | -0.555 | -0.076 | -0.630 |
| xiph30/StochBlockage_8dB | 4430 | 0.1225 | +0.00864 | -0.190 | -0.061 | -0.251 |
| xiph30/StochBlockage_10dB | 5571 | 0.1154 | +0.01027 | -0.368 | +0.003 | -0.364 |
| xiph30/AWGN_0dB | 813 | 0.2319 | -0.02734 | -0.400 | -0.067 | -0.467 |
| xiph30/AWGN_3dB | 779 | 0.1240 | +0.00685 | -0.526 | -0.066 | -0.592 |
| xiph30/AWGN_6dB | 996 | 0.1441 | +0.01027 | -0.377 | -0.155 | -0.532 |
| xiph30/AWGN_9dB | 1339 | 0.1141 | +0.00774 | -0.580 | -0.065 | -0.645 |
| xiph30/AWGN_12dB | 936 | 0.1016 | +0.00546 | -0.535 | -0.069 | -0.603 |
| xiph30/AWGN_15dB | 1340 | 0.1156 | +0.00796 | -0.518 | -0.080 | -0.597 |

## Static and stress sweeps

Each row gives mean RGB PSNR in dB, hold percentage and mean charged RE, in that order. All sweeps use 30 Xiph clips and seed 0.

### AWGN

| Condition | A2_OLLA | A2_FBL | A3 | S2_PLH_Frozen | S2_PLH |
|---|---:|---:|---:|---:|---:|
| xiph30/AWGN_0dB | 24.212 / 0.08 / 1024.0 | 23.936 / 1.86 / 1024.0 | 24.183 / 2.83 / 1024.0 | 24.069 / 2.64 / 1024.0 | 23.716 / 2.08 / 1024.0 |
| xiph30/AWGN_3dB | 26.007 / 0.00 / 1024.0 | 26.464 / 2.17 / 1024.0 | 26.448 / 2.17 / 1024.0 | 26.282 / 2.03 / 1024.0 | 25.855 / 0.92 / 1024.0 |
| xiph30/AWGN_6dB | 27.729 / 0.00 / 1024.0 | 27.442 / 2.64 / 1024.0 | 27.824 / 3.03 / 1024.0 | 27.643 / 2.67 / 1024.0 | 27.292 / 1.00 / 1024.0 |
| xiph30/AWGN_9dB | 28.790 / 0.00 / 1024.0 | 29.480 / 1.75 / 1024.0 | 29.480 / 1.75 / 1024.0 | 29.387 / 1.61 / 1024.0 | 28.835 / 0.83 / 1024.0 |
| xiph30/AWGN_12dB | 30.072 / 0.00 / 1024.0 | 30.590 / 1.33 / 1024.0 | 30.533 / 1.58 / 1024.0 | 30.512 / 1.00 / 1024.0 | 29.929 / 0.81 / 1024.0 |
| xiph30/AWGN_15dB | 31.144 / 0.00 / 1024.0 | 31.108 / 1.64 / 1024.0 | 31.108 / 1.64 / 1024.0 | 31.103 / 1.03 / 1024.0 | 30.510 / 0.75 / 1024.0 |

### Stress

| Condition | A2_OLLA | A3_Matched | S2_PLH |
|---|---:|---:|---:|
| speed/10 | 30.804 / 0.39 / 1024.0 | 30.517 / 1.19 / 1009.6 | 29.818 / 0.67 / 994.5 |
| speed/30 | 29.645 / 0.69 / 1024.0 | 29.506 / 2.33 / 1026.0 | 28.863 / 1.03 / 1012.6 |
| speed/60 | 28.314 / 0.11 / 1024.0 | 28.633 / 4.64 / 1000.7 | 28.032 / 1.97 / 977.9 |
| speed/90 | 28.789 / 0.17 / 1024.0 | 28.945 / 3.92 / 1011.2 | 28.348 / 1.86 / 998.5 |
| speed/120 | 28.455 / 0.19 / 1024.0 | 28.672 / 4.92 / 1009.7 | 28.036 / 1.67 / 984.1 |
| K1/TDLA_30kmh_8dB/1 | 29.616 / 1.86 / 1024.0 | 29.709 / 4.31 / 1013.6 | 29.097 / 2.42 / 1000.3 |
| K1/TDLA_30kmh_8dB/2 | 28.408 / 0.72 / 1024.0 | 28.682 / 7.67 / 1018.2 | 28.233 / 3.11 / 1003.2 |
| K1/TDLA_30kmh_8dB/3 | 28.872 / 1.42 / 1024.0 | 28.955 / 6.67 / 1004.0 | 28.503 / 3.67 / 1003.6 |
| K1/TDLC_60kmh_8dB/1 | 28.314 / 0.11 / 1024.0 | 28.633 / 4.64 / 1000.7 | 28.032 / 1.97 / 977.9 |
| K1/TDLC_60kmh_8dB/2 | 28.434 / 0.03 / 1024.0 | 28.735 / 4.42 / 1008.9 | 28.162 / 1.81 / 987.9 |
| K1/TDLC_60kmh_8dB/3 | 28.582 / 0.06 / 1024.0 | 28.710 / 4.11 / 995.9 | 28.143 / 1.78 / 986.4 |
| MIMO/TDLA_30kmh_8dB | 27.683 / 5.78 / 1024.0 | 27.262 / 21.17 / 1018.8 | 27.445 / 9.47 / 1011.6 |
| MIMO/StochBlockage_10dB | 26.771 / 7.69 / 1024.0 | 26.033 / 25.22 / 1025.9 | 26.279 / 18.11 / 1010.8 |

### Shadow price

| Condition | S2_PLH |
|---|---:|
| price/TDLA_30kmh_8dB/0.00 | 29.097 / 2.42 / 1000.3 |
| price/TDLA_30kmh_8dB/0.25 | 29.068 / 2.39 / 964.5 |
| price/TDLA_30kmh_8dB/0.60 | 28.960 / 1.58 / 898.1 |
| price/TDLA_30kmh_8dB/1.20 | 28.150 / 0.53 / 736.3 |
| price/TDLA_30kmh_8dB/2.50 | 26.712 / 0.00 / 567.0 |
| price/TDLC_120kmh_8dB/0.00 | 28.036 / 1.67 / 984.1 |
| price/TDLC_120kmh_8dB/0.25 | 28.028 / 1.50 / 924.7 |
| price/TDLC_120kmh_8dB/0.60 | 27.962 / 1.08 / 869.1 |
| price/TDLC_120kmh_8dB/1.20 | 27.389 / 0.31 / 748.9 |
| price/TDLC_120kmh_8dB/2.50 | 25.587 / 0.00 / 570.3 |

### Grant

| Condition | A2_OLLA | A3 | S2_PLH |
|---|---:|---:|---:|
| grant/TDLA_30kmh_8dB/512 | 26.920 / 1.39 / 512.0 | 26.465 / 4.08 / 504.2 | 26.007 / 2.19 / 506.0 |
| grant/TDLA_30kmh_8dB/768 | 28.537 / 1.89 / 768.0 | 28.317 / 4.50 / 752.2 | 27.729 / 1.61 / 759.2 |
| grant/TDLA_30kmh_8dB/1024 | 29.616 / 1.86 / 1024.0 | 29.596 / 4.44 / 995.3 | 29.097 / 2.42 / 1000.3 |
| grant/TDLA_30kmh_8dB/1536 | 31.098 / 1.56 / 1536.0 | 31.048 / 4.03 / 1495.0 | 30.548 / 1.53 / 1509.8 |
| grant/TDLA_30kmh_8dB/2048 | 31.903 / 1.61 / 2048.0 | 31.809 / 3.39 / 1962.6 | 31.372 / 1.39 / 2004.9 |
| grant/TDLA_30kmh_8dB/4096 | 33.371 / 1.31 / 4096.0 | 32.998 / 2.92 / 3959.8 | 32.565 / 2.08 / 4009.0 |
| grant/AWGN_9dB/512 | 26.232 / 0.00 / 512.0 | 26.452 / 2.78 / 512.0 | 25.562 / 1.19 / 512.0 |
| grant/AWGN_9dB/768 | 27.730 / 0.00 / 768.0 | 28.303 / 2.39 / 768.0 | 27.677 / 0.78 / 768.0 |
| grant/AWGN_9dB/1024 | 28.790 / 0.00 / 1024.0 | 29.480 / 1.75 / 1024.0 | 28.835 / 0.83 / 1024.0 |
| grant/AWGN_9dB/1536 | 30.733 / 0.00 / 1536.0 | 30.855 / 1.64 / 1536.0 | 30.239 / 0.78 / 1536.0 |
| grant/AWGN_9dB/2048 | 31.234 / 0.00 / 2048.0 | 31.677 / 1.14 / 2048.0 | 31.075 / 0.64 / 2048.0 |
| grant/AWGN_9dB/4096 | 32.893 / 0.00 / 4096.0 | 32.936 / 1.67 / 4096.0 | 32.443 / 1.00 / 4096.0 |

## PUCCH and digest audit

Each row covers 3,600 frames. Rejection counts include missing references. The two feedback probabilities are NACK to ACK and ACK to NACK.

| Regime | Bits | Flip % | Rejects | Invalid rANS | Silent drift | Holds | RGB dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| TDLA_30kmh_8dB | 0 | 0 / 0 | 0 | 73 | 0 | 166 | 28.989 |
| TDLA_30kmh_8dB | 0 | 0.1 / 1 | 0 | 123 | 0 | 210 | 28.726 |
| TDLA_30kmh_8dB | 0 | 0.5 / 1 | 3 | 135 | 0 | 234 | 28.659 |
| TDLA_30kmh_8dB | 0 | 1 / 1 | 3 | 138 | 0 | 238 | 28.648 |
| TDLA_30kmh_8dB | 4 | 0 / 0 | 0 | 0 | 0 | 90 | 29.075 |
| TDLA_30kmh_8dB | 4 | 0.1 / 1 | 22 | 2 | 0 | 107 | 29.002 |
| TDLA_30kmh_8dB | 4 | 0.5 / 1 | 31 | 4 | 0 | 120 | 28.963 |
| TDLA_30kmh_8dB | 4 | 1 / 1 | 33 | 4 | 0 | 123 | 28.961 |
| TDLA_30kmh_8dB | 8 | 0 / 0 | 0 | 0 | 0 | 90 | 29.088 |
| TDLA_30kmh_8dB | 8 | 0.1 / 1 | 25 | 0 | 0 | 113 | 29.007 |
| TDLA_30kmh_8dB | 8 | 0.5 / 1 | 37 | 0 | 0 | 127 | 28.965 |
| TDLA_30kmh_8dB | 8 | 1 / 1 | 39 | 0 | 0 | 130 | 28.962 |
| TDLA_30kmh_8dB | 16 | 0 / 0 | 0 | 0 | 0 | 87 | 29.097 |
| TDLA_30kmh_8dB | 16 | 0.1 / 1 | 23 | 0 | 0 | 117 | 29.010 |
| TDLA_30kmh_8dB | 16 | 0.5 / 1 | 39 | 0 | 0 | 137 | 28.959 |
| TDLA_30kmh_8dB | 16 | 1 / 1 | 41 | 0 | 0 | 142 | 28.948 |
| StochBlockage_10dB | 0 | 0 / 0 | 0 | 148 | 0 | 376 | 28.090 |
| StochBlockage_10dB | 0 | 0.1 / 1 | 0 | 193 | 0 | 434 | 27.969 |
| StochBlockage_10dB | 0 | 0.5 / 1 | 0 | 199 | 0 | 445 | 27.954 |
| StochBlockage_10dB | 0 | 1 / 1 | 0 | 206 | 0 | 452 | 27.939 |
| StochBlockage_10dB | 4 | 0 / 0 | 0 | 0 | 0 | 228 | 28.341 |
| StochBlockage_10dB | 4 | 0.1 / 1 | 25 | 2 | 0 | 265 | 28.261 |
| StochBlockage_10dB | 4 | 0.5 / 1 | 33 | 2 | 0 | 278 | 28.240 |
| StochBlockage_10dB | 4 | 1 / 1 | 38 | 2 | 0 | 285 | 28.232 |
| StochBlockage_10dB | 8 | 0 / 0 | 0 | 0 | 0 | 242 | 28.339 |
| StochBlockage_10dB | 8 | 0.1 / 1 | 26 | 0 | 0 | 274 | 28.259 |
| StochBlockage_10dB | 8 | 0.5 / 1 | 35 | 0 | 0 | 288 | 28.234 |
| StochBlockage_10dB | 8 | 1 / 1 | 39 | 0 | 0 | 294 | 28.226 |
| StochBlockage_10dB | 16 | 0 / 0 | 0 | 0 | 0 | 246 | 28.321 |
| StochBlockage_10dB | 16 | 0.1 / 1 | 31 | 0 | 0 | 278 | 28.237 |
| StochBlockage_10dB | 16 | 0.5 / 1 | 40 | 0 | 0 | 293 | 28.211 |
| StochBlockage_10dB | 16 | 1 / 1 | 49 | 0 | 0 | 299 | 28.198 |

## DAVIS tail check

The window spans t = 4 through 13. Each arm uses the same peak as its all-frame run.

| Regime | Arm | Mean dB | P10 dB | Hold % | RE |
|---|---|---:|---:|---:|---:|
| TDLA_30kmh_8dB | S2_PLH | 28.965 | 27.951 | 1.44 | 1016.43 |
| TDLA_30kmh_8dB | A3 | 28.891 | 27.598 | 3.89 | 1006.93 |
| TDLA_30kmh_8dB | A3_Matched | 29.016 | 27.764 | 3.44 | 1029.87 |
| TDLA_30kmh_8dB | A2_FBL | 28.865 | 27.576 | 3.78 | 1024.00 |
| TDLA_30kmh_8dB | A2_OLLA | 29.427 | 28.140 | 0.78 | 1024.00 |
| TDLA_30kmh_8dB | A1_Unguarded | 28.465 | 26.937 | 7.33 | 1024.00 |
| TDLA_30kmh_8dB | S2_PLH_Frozen | 29.092 | 27.906 | 2.67 | 1011.52 |
| TDLA_30kmh_8dB | Oracle | 29.504 | 28.454 | 1.67 | 1024.00 |
| StochBlockage_10dB | S2_PLH | 27.746 | 25.771 | 6.11 | 1005.56 |
| StochBlockage_10dB | A3 | 27.612 | 25.421 | 7.67 | 966.72 |
| StochBlockage_10dB | A3_Matched | 27.845 | 25.553 | 7.22 | 1022.04 |
| StochBlockage_10dB | A2_FBL | 27.491 | 25.232 | 8.33 | 1024.00 |
| StochBlockage_10dB | A2_OLLA | 27.835 | 25.701 | 4.89 | 1024.00 |
| StochBlockage_10dB | A1_Unguarded | 23.726 | 21.515 | 41.56 | 1024.00 |
| StochBlockage_10dB | S2_PLH_Frozen | 27.812 | 25.655 | 6.44 | 1005.93 |
| StochBlockage_10dB | Oracle | 27.646 | 24.488 | 16.11 | 1024.00 |

## HD720 filmstrips

The [long freeze](filmstrip_hd720/filmstrip.png) and [RV2 example](filmstrip_hd720/rv2/filmstrip.png) show the ground truth, H.265 with RPS, matched A3 and S2. Both include full-resolution PNGs and source-selected crops. The second window was chosen to illustrate successful rescue. Neither window estimates frequency.


## Source coding

Equal clip means at native resolution. The source JSON contains Y, weighted I420, RGB, MS-SSIM and LPIPS curves and per-frame bit counts.

| Suite | Method | QP | bpp | Y dB | YUV dB | RGB dB | MS-SSIM | LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| xiph30/all | DCVC-RT-Prog_Progressive_Base | 8 | 0.0051 | 24.7731 | 27.6917 | 23.0022 | 0.8179 | 0.4597 |
| xiph30/all | DCVC-RT-Prog_Progressive_Base | 20 | 0.0112 | 26.6276 | 29.4104 | 24.7751 | 0.8805 | 0.3407 |
| xiph30/all | DCVC-RT-Prog_Progressive_Base | 32 | 0.0260 | 28.4470 | 31.0562 | 26.4697 | 0.9205 | 0.2445 |
| xiph30/all | DCVC-RT-Prog_Progressive_Base | 44 | 0.0542 | 30.0023 | 32.4552 | 27.8958 | 0.9441 | 0.1707 |
| xiph30/all | DCVC-RT-Prog_Progressive_Base | 54 | 0.0920 | 30.9370 | 33.2904 | 28.7364 | 0.9549 | 0.1269 |
| xiph30/all | DCVC-RT-Prog_Progressive_Base | 63 | 0.1414 | 31.4650 | 33.7620 | 29.2051 | 0.9601 | 0.1027 |
| xiph30/all | DCVC-RT-Prog_Progressive_Full | 8 | 0.0084 | 26.4601 | 29.2565 | 24.6022 | 0.8691 | 0.3932 |
| xiph30/all | DCVC-RT-Prog_Progressive_Full | 20 | 0.0169 | 28.9167 | 31.4816 | 26.8972 | 0.9213 | 0.2734 |
| xiph30/all | DCVC-RT-Prog_Progressive_Full | 32 | 0.0379 | 31.4828 | 33.7093 | 29.1822 | 0.9526 | 0.1842 |
| xiph30/all | DCVC-RT-Prog_Progressive_Full | 44 | 0.0809 | 34.0210 | 35.8633 | 31.3307 | 0.9703 | 0.1166 |
| xiph30/all | DCVC-RT-Prog_Progressive_Full | 54 | 0.1397 | 36.0064 | 37.5126 | 32.9022 | 0.9788 | 0.0782 |
| xiph30/all | DCVC-RT-Prog_Progressive_Full | 63 | 0.2169 | 37.5319 | 38.7576 | 34.0320 | 0.9834 | 0.0565 |
| xiph30/all | DCVC-RT_Monolithic | 8 | 0.0076 | 27.3411 | 30.0940 | 25.4130 | 0.8936 | 0.3335 |
| xiph30/all | DCVC-RT_Monolithic | 20 | 0.0171 | 29.7737 | 32.2647 | 27.6487 | 0.9347 | 0.2337 |
| xiph30/all | DCVC-RT_Monolithic | 32 | 0.0388 | 32.2117 | 34.3675 | 29.7981 | 0.9590 | 0.1573 |
| xiph30/all | DCVC-RT_Monolithic | 44 | 0.0799 | 34.6087 | 36.3750 | 31.7859 | 0.9730 | 0.1021 |
| xiph30/all | DCVC-RT_Monolithic | 54 | 0.1382 | 36.5250 | 37.9522 | 33.2771 | 0.9802 | 0.0711 |
| xiph30/all | DCVC-RT_Monolithic | 63 | 0.2141 | 38.0307 | 39.1768 | 34.3679 | 0.9841 | 0.0525 |
| xiph30/all | DCVC-RT_Progressive_BaseMAP | 8 | 0.0058 | 24.9407 | 27.9194 | 23.1647 | 0.8279 | 0.4176 |
| xiph30/all | DCVC-RT_Progressive_BaseMAP | 20 | 0.0125 | 26.5460 | 29.3967 | 24.7011 | 0.8814 | 0.3180 |
| xiph30/all | DCVC-RT_Progressive_BaseMAP | 32 | 0.0272 | 28.0936 | 30.7931 | 26.1464 | 0.9158 | 0.2360 |
| xiph30/all | DCVC-RT_Progressive_BaseMAP | 44 | 0.0543 | 29.4054 | 31.9667 | 27.3556 | 0.9372 | 0.1698 |
| xiph30/all | DCVC-RT_Progressive_BaseMAP | 54 | 0.0918 | 30.2397 | 32.7097 | 28.1201 | 0.9477 | 0.1315 |
| xiph30/all | DCVC-RT_Progressive_BaseMAP | 63 | 0.1422 | 30.6996 | 33.1298 | 28.5391 | 0.9529 | 0.1097 |
| xiph30/all | DCVC-RT_Progressive_Full | 8 | 0.0090 | 27.3411 | 30.0940 | 25.4130 | 0.8936 | 0.3335 |
| xiph30/all | DCVC-RT_Progressive_Full | 20 | 0.0185 | 29.7737 | 32.2647 | 27.6487 | 0.9347 | 0.2337 |
| xiph30/all | DCVC-RT_Progressive_Full | 32 | 0.0402 | 32.2117 | 34.3675 | 29.7981 | 0.9590 | 0.1573 |
| xiph30/all | DCVC-RT_Progressive_Full | 44 | 0.0814 | 34.6087 | 36.3750 | 31.7859 | 0.9730 | 0.1021 |
| xiph30/all | DCVC-RT_Progressive_Full | 54 | 0.1396 | 36.5250 | 37.9522 | 33.2771 | 0.9802 | 0.0711 |
| xiph30/all | DCVC-RT_Progressive_Full | 63 | 0.2155 | 38.0307 | 39.1768 | 34.3679 | 0.9841 | 0.0525 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Base | 8 | 0.0045 | 25.3416 | 28.1052 | 23.5635 | 0.8367 | 0.4375 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Base | 20 | 0.0099 | 27.1403 | 29.7589 | 25.2559 | 0.8915 | 0.3226 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Base | 32 | 0.0235 | 28.8973 | 31.3320 | 26.8607 | 0.9262 | 0.2293 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Base | 44 | 0.0477 | 30.3616 | 32.6396 | 28.1770 | 0.9461 | 0.1621 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Base | 54 | 0.0789 | 31.2054 | 33.3911 | 28.9186 | 0.9549 | 0.1253 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Base | 63 | 0.1201 | 31.6666 | 33.8043 | 29.3165 | 0.9592 | 0.1053 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Full | 8 | 0.0076 | 27.1296 | 29.7629 | 25.2454 | 0.8860 | 0.3685 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Full | 20 | 0.0154 | 29.6216 | 31.9986 | 27.5331 | 0.9321 | 0.2509 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Full | 32 | 0.0348 | 32.1956 | 34.2067 | 29.7736 | 0.9580 | 0.1662 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Full | 44 | 0.0710 | 34.6632 | 36.2766 | 31.7894 | 0.9714 | 0.1077 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Full | 54 | 0.1185 | 36.5774 | 37.8559 | 33.2304 | 0.9781 | 0.0768 |
| xiph30/heldout_20 | DCVC-RT-Prog_Progressive_Full | 63 | 0.1802 | 38.0023 | 39.0091 | 34.2142 | 0.9821 | 0.0589 |
| xiph30/heldout_20 | DCVC-RT_Monolithic | 8 | 0.0068 | 28.0591 | 30.6192 | 26.0779 | 0.9082 | 0.3106 |
| xiph30/heldout_20 | DCVC-RT_Monolithic | 20 | 0.0156 | 30.5513 | 32.8248 | 28.3278 | 0.9439 | 0.2108 |
| xiph30/heldout_20 | DCVC-RT_Monolithic | 32 | 0.0352 | 32.9832 | 34.9057 | 30.4293 | 0.9635 | 0.1390 |
| xiph30/heldout_20 | DCVC-RT_Monolithic | 44 | 0.0703 | 35.3424 | 36.8633 | 32.3134 | 0.9740 | 0.0930 |
| xiph30/heldout_20 | DCVC-RT_Monolithic | 54 | 0.1185 | 37.1994 | 38.3825 | 33.6842 | 0.9797 | 0.0690 |
| xiph30/heldout_20 | DCVC-RT_Monolithic | 63 | 0.1791 | 38.5948 | 39.5113 | 34.6207 | 0.9829 | 0.0539 |
| xiph30/heldout_20 | DCVC-RT_Progressive_BaseMAP | 8 | 0.0050 | 25.4724 | 28.2842 | 23.6835 | 0.8440 | 0.3976 |
| xiph30/heldout_20 | DCVC-RT_Progressive_BaseMAP | 20 | 0.0109 | 27.0104 | 29.6865 | 25.1333 | 0.8905 | 0.3009 |
| xiph30/heldout_20 | DCVC-RT_Progressive_BaseMAP | 32 | 0.0245 | 28.4941 | 31.0194 | 26.4943 | 0.9205 | 0.2214 |
| xiph30/heldout_20 | DCVC-RT_Progressive_BaseMAP | 44 | 0.0481 | 29.7187 | 32.1070 | 27.6025 | 0.9388 | 0.1619 |
| xiph30/heldout_20 | DCVC-RT_Progressive_BaseMAP | 54 | 0.0793 | 30.4784 | 32.7854 | 28.2875 | 0.9476 | 0.1306 |
| xiph30/heldout_20 | DCVC-RT_Progressive_BaseMAP | 63 | 0.1213 | 30.8910 | 33.1641 | 28.6551 | 0.9520 | 0.1132 |
| xiph30/heldout_20 | DCVC-RT_Progressive_Full | 8 | 0.0083 | 28.0591 | 30.6192 | 26.0779 | 0.9082 | 0.3106 |
| xiph30/heldout_20 | DCVC-RT_Progressive_Full | 20 | 0.0170 | 30.5513 | 32.8248 | 28.3278 | 0.9439 | 0.2108 |
| xiph30/heldout_20 | DCVC-RT_Progressive_Full | 32 | 0.0366 | 32.9832 | 34.9057 | 30.4293 | 0.9635 | 0.1390 |
| xiph30/heldout_20 | DCVC-RT_Progressive_Full | 44 | 0.0717 | 35.3424 | 36.8633 | 32.3134 | 0.9740 | 0.0930 |
| xiph30/heldout_20 | DCVC-RT_Progressive_Full | 54 | 0.1199 | 37.1994 | 38.3825 | 33.6842 | 0.9797 | 0.0690 |
| xiph30/heldout_20 | DCVC-RT_Progressive_Full | 63 | 0.1805 | 38.5948 | 39.5113 | 34.6207 | 0.9829 | 0.0539 |
| hd720/all | DCVC-RT-Prog_Progressive_Base | 8 | 0.0031 | 27.5471 | 30.3510 | 25.8120 | 0.8455 | 0.4333 |
| hd720/all | DCVC-RT-Prog_Progressive_Base | 20 | 0.0070 | 29.5123 | 32.0990 | 27.6442 | 0.8964 | 0.3483 |
| hd720/all | DCVC-RT-Prog_Progressive_Base | 32 | 0.0158 | 31.3825 | 33.7257 | 29.3558 | 0.9280 | 0.2739 |
| hd720/all | DCVC-RT-Prog_Progressive_Base | 44 | 0.0338 | 32.9616 | 35.1083 | 30.7676 | 0.9461 | 0.2167 |
| hd720/all | DCVC-RT-Prog_Progressive_Base | 54 | 0.0593 | 33.9101 | 35.9415 | 31.6054 | 0.9542 | 0.1846 |
| hd720/all | DCVC-RT-Prog_Progressive_Base | 63 | 0.0937 | 34.4890 | 36.4551 | 32.1148 | 0.9582 | 0.1660 |
| hd720/all | DCVC-RT-Prog_Progressive_Full | 8 | 0.0048 | 29.6357 | 32.1446 | 27.7295 | 0.8875 | 0.3853 |
| hd720/all | DCVC-RT-Prog_Progressive_Full | 20 | 0.0108 | 32.2037 | 34.3844 | 30.0423 | 0.9321 | 0.2950 |
| hd720/all | DCVC-RT-Prog_Progressive_Full | 32 | 0.0230 | 34.6000 | 36.4212 | 32.1012 | 0.9561 | 0.2221 |
| hd720/all | DCVC-RT-Prog_Progressive_Full | 44 | 0.0475 | 36.6935 | 38.1800 | 33.7925 | 0.9684 | 0.1742 |
| hd720/all | DCVC-RT-Prog_Progressive_Full | 54 | 0.0831 | 38.1880 | 39.4210 | 34.9220 | 0.9742 | 0.1473 |
| hd720/all | DCVC-RT-Prog_Progressive_Full | 63 | 0.1367 | 39.2838 | 40.3253 | 35.7043 | 0.9776 | 0.1293 |
| hd720/all | DCVC-RT_Monolithic | 8 | 0.0056 | 30.5280 | 32.9408 | 28.5172 | 0.9065 | 0.3496 |
| hd720/all | DCVC-RT_Monolithic | 20 | 0.0119 | 32.9849 | 35.0734 | 30.7174 | 0.9415 | 0.2685 |
| hd720/all | DCVC-RT_Monolithic | 32 | 0.0242 | 35.2703 | 37.0119 | 32.6558 | 0.9602 | 0.2057 |
| hd720/all | DCVC-RT_Monolithic | 44 | 0.0491 | 37.2683 | 38.6794 | 34.2448 | 0.9703 | 0.1643 |
| hd720/all | DCVC-RT_Monolithic | 54 | 0.0859 | 38.6720 | 39.8460 | 35.3018 | 0.9753 | 0.1406 |
| hd720/all | DCVC-RT_Monolithic | 63 | 0.1414 | 39.6941 | 40.6927 | 36.0241 | 0.9782 | 0.1234 |
| hd720/all | DCVC-RT_Progressive_BaseMAP | 8 | 0.0034 | 27.6549 | 30.5100 | 25.9117 | 0.8522 | 0.4118 |
| hd720/all | DCVC-RT_Progressive_BaseMAP | 20 | 0.0078 | 29.3767 | 32.0479 | 27.5259 | 0.8970 | 0.3321 |
| hd720/all | DCVC-RT_Progressive_BaseMAP | 32 | 0.0167 | 30.9388 | 33.4209 | 28.9680 | 0.9243 | 0.2668 |
| hd720/all | DCVC-RT_Progressive_BaseMAP | 44 | 0.0341 | 32.2760 | 34.5929 | 30.1835 | 0.9403 | 0.2170 |
| hd720/all | DCVC-RT_Progressive_BaseMAP | 54 | 0.0595 | 33.1213 | 35.3380 | 30.9453 | 0.9481 | 0.1886 |
| hd720/all | DCVC-RT_Progressive_BaseMAP | 63 | 0.0946 | 33.6858 | 35.8456 | 31.4560 | 0.9523 | 0.1698 |
| hd720/all | DCVC-RT_Progressive_Full | 8 | 0.0057 | 30.5280 | 32.9408 | 28.5172 | 0.9065 | 0.3496 |
| hd720/all | DCVC-RT_Progressive_Full | 20 | 0.0120 | 32.9849 | 35.0734 | 30.7174 | 0.9415 | 0.2685 |
| hd720/all | DCVC-RT_Progressive_Full | 32 | 0.0243 | 35.2703 | 37.0119 | 32.6558 | 0.9602 | 0.2057 |
| hd720/all | DCVC-RT_Progressive_Full | 44 | 0.0492 | 37.2683 | 38.6794 | 34.2448 | 0.9703 | 0.1643 |
| hd720/all | DCVC-RT_Progressive_Full | 54 | 0.0860 | 38.6720 | 39.8460 | 35.3018 | 0.9753 | 0.1406 |
| hd720/all | DCVC-RT_Progressive_Full | 63 | 0.1415 | 39.6941 | 40.6927 | 36.0241 | 0.9782 | 0.1234 |

## Reproduction

Both endpoints use Q4.12 states on the same A800, deterministic cuDNN and TF32 disabled. The local import adapter accepts physical devices 1 and 3. Each process sees one device. S2 and the oracle use the progressive checkpoint. Frozen arms use BaseMAP. All FBL arms use the width model and the corresponding R2 source table.
Plan matching uses the full clip-seed cohort in each regime. Nested subgroups use those same peaks. The history includes nominal trials. Matched HD peaks may exceed the nominal PHY grid. The local budget adapter keeps 8-RE rounding and the same NR TBS function, with the frozen PPV offset clamped at its grid boundary.
Mean RGB8 PSNR, frame P10, hold percentage, longest hold run, charged RE, MS-SSIM and LPIPS are computed by clip and seed then averaged. DAVIS windows start at indices 0, 1 and 4, including any emergency refresh. Feedback audit rates are NACK-to-ACK / ACK-to-NACK. Truncated one-packet intra is scored as a delivered monolithic frame.
Eager and CUDA graph execution agreed on the sanity clip. Canonical and homogeneous wireless event equality on that clip was True. All 14 frames were delivered in both modes. Packet lengths and some controller decisions differed. Mean PSNR was 24.641 dB on GPU and 24.629 dB with the canonical prior. See sanity_r2.json for both traces.

Run `bash launch.sh resume` from this directory to resume or reproduce the cache and regenerate all reports. Run `sha256sum -c SHA256SUMS` to verify the exports.
