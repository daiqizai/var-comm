# Frozen and progressive PLH at matched wireless cost

Across the 11 primary fading and blockage cells, Frozen had higher mean PSNR than Prog in **11/11** and Prog had fewer holds than Frozen in **11/11**. These are descriptive counts at the same nominal grant. The matched comparisons below use each policy’s own A3 budget.

Frozen uses the original DCVC-RT weights. Prog is the erasure-tuned S2_PLH checkpoint. A3 uses the monolithic controller with incremental redundancy. A2_FBL uses one transmission. B3 and B6 use H.265 and H.266/VVC respectively, with OLLA, RPS and RPR.

## Primary comparisons

Differences are PLH minus comparator. Lower hold and higher PSNR favor PLH. Counts cover Xiph (7 regimes), DAVIS (2) and HD720 (2), excluding AWGN. Significant wins use two-sided Holm-adjusted p ≤ 0.05 within each suite and endpoint.

| Contrast | Hold wins / significant | P10 wins / significant | Mean wins / significant |
|---|---:|---:|---:|
| Frozen vs A3 matched to Frozen | 11 / 7 | 10 / 0 | 11 / 0 |
| Frozen vs A3 | 11 / 9 | 11 / 4 | 11 / 9 |
| Frozen vs A2_FBL | 11 / 9 | 11 / 4 | 11 / 9 |
| Prog vs A3 matched to Prog | 11 / 10 | 6 / 0 | 0 / 0 |
| Frozen vs B3 | 3 / 0 | 11 / 9 | 11 / 11 |
| Frozen vs B6 | 1 / 0 | 11 / 11 | 11 / 11 |

Frozen reduced holds relative to its matched A3 in all 11 primary cells. The reduction was significant in all seven Xiph regimes. The small positive mean PSNR differences did not reach significance in any cell. These tests do not establish equivalence. Prog reduced holds significantly in ten cells and had lower mean PSNR in all eleven.

Across the 18 theorem cells, the mean TX full PSNR difference between Frozen and its matched A3 ranged from -0.155 to +0.110 dB. This comparison controls the checkpoint while allowing the policies to adapt their source and reference choices.

### Quality and continuity at the nominal grant

Each cell shows mean RGB PSNR in dB / held frames in percent. Only the PLH columns use the same nominal grant. The two comparator columns use the separately selected peaks below.

| Cell | Frozen | A3 matched to Frozen | Prog | A3 matched to Prog |
|---|---:|---:|---:|---:|
| xiph30/TDLA_30kmh_6dB | 28.973 / 3.972 | 28.939 / 6.120 | 28.437 / 2.759 | 28.927 / 6.463 |
| xiph30/TDLA_30kmh_8dB | 29.615 / 3.111 | 29.612 / 4.713 | 29.071 / 2.398 | 29.663 / 4.435 |
| xiph30/TDLA_30kmh_10dB | 30.305 / 2.194 | 30.280 / 3.694 | 29.710 / 1.491 | 30.358 / 3.722 |
| xiph30/TDLC_60kmh_8dB | 28.558 / 3.028 | 28.506 / 4.389 | 28.011 / 1.722 | 28.645 / 4.602 |
| xiph30/TDLC_120kmh_8dB | 28.614 / 3.500 | 28.608 / 4.259 | 28.092 / 1.815 | 28.723 / 4.509 |
| xiph30/StochBlockage_8dB | 27.743 / 9.611 | 27.693 / 10.574 | 27.465 / 8.565 | 27.716 / 10.611 |
| xiph30/StochBlockage_10dB | 28.668 / 7.759 | 28.650 / 9.157 | 28.334 / 6.935 | 28.698 / 9.194 |
| davis30/TDLA_30kmh_8dB | 28.394 / 3.016 | 28.274 / 3.651 | 28.270 / 1.825 | 28.339 / 3.651 |
| davis30/StochBlockage_10dB | 27.314 / 6.905 | 27.300 / 7.778 | 27.234 / 6.508 | 27.345 / 7.857 |
| hd720/TDLA_30kmh_8dB | 31.535 / 8.970 | 31.501 / 9.433 | 31.054 / 7.639 | 31.463 / 9.722 |
| hd720/StochBlockage_10dB | 30.421 / 12.616 | 30.354 / 13.137 | 30.098 / 12.326 | 30.305 / 13.484 |

## Charged RE matching

All 31 cohorts meet the lower bound. 7 match exactly and 7 exceed Frozen by more than 8 RE/frame. The largest excess is 19.750 RE/frame on hd720/TDLA_30kmh_8dB.

Each search uses the complete cohort for that row. Starting at nominal, Frozen’s comparator takes the first 8-RE peak on the grid whose total charge meets or exceeds Frozen’s. Every lower trial from nominal is recorded in `matching_frozen.history`. No outcome metric enters the search. The grid constrains the peak increment. Changes in retransmission and allocation can move mean charge by more than 8 RE.

Prog retains the published A3_Matched comparison. All charges are RE per frame. The preceding column shows A3 minus Frozen one peak step earlier. A dash indicates that nominal already met the target.

| Cell | Peak F match | Frozen | A3 F | Excess | Preceding Δ | Peak P match | Prog | A3 P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| davis30/TDLA_30kmh_8dB | 1032 | 1012.743 | 1017.651 | +4.908 | -6.076 | 1048 | 1015.638 | 1030.603 |
| davis30/StochBlockage_10dB | 1064 | 1003.035 | 1005.289 | +2.254 | -5.581 | 1072 | 1002.527 | 1018.400 |
| hd720/StochBlockage_10dB | 8264 | 8033.792 | 8034.898 | +1.106 | -18.236 | 8232 | 7993.542 | 8014.282 |
| hd720/TDLA_30kmh_8dB | 8200 | 8042.185 | 8061.935 | +19.750 | -37.278 | 8264 | 8060.245 | 8076.602 |
| hd720/AWGN_6dB | 8192 | 8192.000 | 8192.000 | +0.000 | — | 8192 | 8192.000 | 8192.000 |
| xiph30/TDLA_30kmh_6dB | 1032 | 1009.156 | 1016.484 | +7.329 | -7.984 | 1048 | 1009.758 | 1023.968 |
| xiph30/TDLA_30kmh_8dB | 1032 | 1001.883 | 1009.130 | +7.247 | -6.863 | 1040 | 1002.377 | 1013.957 |
| xiph30/TDLA_30kmh_10dB | 1032 | 990.567 | 997.332 | +6.765 | -17.950 | 1056 | 995.406 | 1009.084 |
| xiph30/TDLC_60kmh_8dB | 1032 | 983.877 | 984.828 | +0.951 | -29.413 | 1064 | 982.461 | 1000.436 |
| xiph30/TDLC_120kmh_8dB | 1032 | 988.577 | 993.585 | +5.008 | -28.929 | 1064 | 988.124 | 1007.356 |
| xiph30/StochBlockage_8dB | 1040 | 994.161 | 998.509 | +4.348 | -0.113 | 1048 | 995.631 | 1006.666 |
| xiph30/StochBlockage_10dB | 1056 | 986.281 | 997.653 | +11.372 | -0.099 | 1064 | 990.265 | 1006.324 |
| xiph30/AWGN_0dB | 1024 | 1024.000 | 1024.000 | +0.000 | — | 1024 | 1024.000 | 1024.000 |
| xiph30/AWGN_3dB | 1024 | 1024.000 | 1024.000 | +0.000 | — | 1024 | 1024.000 | 1024.000 |
| xiph30/AWGN_6dB | 1024 | 1024.000 | 1024.000 | +0.000 | — | 1024 | 1024.000 | 1024.000 |
| xiph30/AWGN_9dB | 1024 | 1024.000 | 1024.000 | +0.000 | — | 1024 | 1024.000 | 1024.000 |
| xiph30/AWGN_12dB | 1024 | 1024.000 | 1024.000 | +0.000 | — | 1024 | 1024.000 | 1024.000 |
| xiph30/AWGN_15dB | 1024 | 1024.000 | 1024.000 | +0.000 | — | 1024 | 1024.000 | 1024.000 |
| speed/10 | 1032 | 985.944 | 988.000 | +2.056 | -19.018 | 1064 | 994.518 | 1009.649 |
| speed/30 | 1032 | 1010.296 | 1013.818 | +3.522 | -6.213 | 1048 | 1012.596 | 1025.993 |
| speed/60 | 1032 | 980.940 | 982.342 | +1.402 | -28.567 | 1064 | 977.942 | 1000.669 |
| speed/90 | 1032 | 1000.069 | 1011.062 | +10.993 | -20.598 | 1056 | 998.527 | 1011.164 |
| speed/120 | 1032 | 986.489 | 992.107 | +5.618 | -27.860 | 1064 | 984.144 | 1009.738 |
| K1/TDLA_30kmh_8dB/1 | 1032 | 1000.802 | 1009.876 | +9.073 | -5.511 | 1040 | 1000.300 | 1013.636 |
| K1/TDLA_30kmh_8dB/2 | 1032 | 1005.509 | 1009.911 | +4.402 | -19.269 | 1056 | 1003.240 | 1018.158 |
| K1/TDLA_30kmh_8dB/3 | 1032 | 1009.356 | 1017.533 | +8.178 | -5.360 | 1024 | 1003.631 | 1003.996 |
| K1/TDLC_60kmh_8dB/1 | 1032 | 980.940 | 982.342 | +1.402 | -28.567 | 1064 | 977.942 | 1000.669 |
| K1/TDLC_60kmh_8dB/2 | 1032 | 989.129 | 995.298 | +6.169 | -27.980 | 1064 | 987.884 | 1008.944 |
| K1/TDLC_60kmh_8dB/3 | 1032 | 990.371 | 1001.489 | +11.118 | -25.702 | 1056 | 986.416 | 995.867 |
| MIMO/TDLA_30kmh_8dB | 1032 | 1010.349 | 1011.071 | +0.722 | -12.831 | 1048 | 1011.604 | 1018.782 |
| MIMO/StochBlockage_10dB | 1040 | 1006.300 | 1014.373 | +8.073 | -0.131 | 1056 | 1010.780 | 1025.909 |

## Paired effects

Each entry gives the mean difference, paired hierarchical bootstrap 95% interval and Holm p. P10 is computed within each run. All tests use 30 Xiph, 30 DAVIS or 12 HD720 clips. We pair seeds 0–2 except for B6, where only seed 0 covers every clip. The seed effect is unidentifiable for that comparison. Secondary B6 models use all 50 available clip-seed pairs per Xiph and DAVIS regime, with a separate fit on their ten complete three-seed clips. HD720 has no additional B6 seeds.

The bootstrap resamples clips and then paired seeds within clip for 20,000 draws. Exact two-sided tests flip clip-average contrasts, including ties. The mixed model fits crossed clip and seed random intercepts by constrained REML. Its balanced fixed-effect estimate equals the paired mean. Exact counts, raw p, Holm p, variance estimates, Wald intervals and the secondary DAVIS window are in `stats_pareto_r2.json`.

### Frozen vs A3 matched to Frozen

| Cell | Δ hold pp | Δ P10 dB | Δ mean dB | Mixed SE in same order |
|---|---:|---:|---:|---:|
| xiph30/TDLA_30kmh_6dB | -2.148 [-3.250, -1.139], 2.684e-05 | +0.026 [-0.143, +0.162], 1 | +0.034 [-0.035, +0.103], 1 | 0.512 / 0.078 / 0.034 |
| xiph30/TDLA_30kmh_8dB | -1.602 [-2.333, -0.963], 5.58e-06 | +0.068 [-0.019, +0.153], 0.5069 | +0.003 [-0.055, +0.057], 1 | 0.306 / 0.036 / 0.024 |
| xiph30/TDLA_30kmh_10dB | -1.500 [-2.148, -0.907], 2.168e-05 | +0.062 [-0.052, +0.173], 1 | +0.025 [-0.037, +0.081], 1 | 0.408 / 0.050 / 0.026 |
| xiph30/TDLC_60kmh_8dB | -1.361 [-2.259, -0.593], 0.0004697 | +0.003 [-0.080, +0.088], 1 | +0.052 [-0.024, +0.139], 1 | 0.393 / 0.042 / 0.050 |
| xiph30/TDLC_120kmh_8dB | -0.759 [-1.472, -0.167], 0.001851 | -0.026 [-0.126, +0.087], 1 | +0.006 [-0.072, +0.095], 1 | 0.344 / 0.044 / 0.037 |
| xiph30/StochBlockage_8dB | -0.963 [-1.602, -0.380], 0.0004697 | +0.039 [-0.195, +0.232], 1 | +0.049 [-0.026, +0.128], 0.7994 | 0.245 / 0.088 / 0.035 |
| xiph30/StochBlockage_10dB | -1.398 [-2.231, -0.620], 0.001517 | +0.076 [-0.069, +0.231], 1 | +0.018 [-0.039, +0.079], 1 | 0.402 / 0.062 / 0.041 |
| davis30/TDLA_30kmh_8dB | -0.635 [-1.825, +0.476], 0.2841 | +0.157 [-0.105, +0.476], 0.4717 | +0.120 [-0.033, +0.283], 0.1838 | 0.497 / 0.127 / 0.068 |
| davis30/StochBlockage_10dB | -0.873 [-1.905, +0.079], 0.1021 | +0.133 [-0.143, +0.428], 0.4717 | +0.014 [-0.101, +0.136], 0.7651 | 0.404 / 0.115 / 0.047 |
| hd720/TDLA_30kmh_8dB | -0.463 [-2.083, +0.984], 0.9258 | +0.077 [-0.208, +0.396], 0.5825 | +0.034 [-0.067, +0.155], 0.71 | 0.686 / 0.137 / 0.050 |
| hd720/StochBlockage_10dB | -0.521 [-1.852, +0.810], 0.9258 | +0.165 [-0.104, +0.500], 0.5547 | +0.067 [-0.074, +0.219], 0.71 | 0.652 / 0.134 / 0.068 |

### Frozen vs A3

| Cell | Δ hold pp | Δ P10 dB | Δ mean dB | Mixed SE in same order |
|---|---:|---:|---:|---:|
| xiph30/TDLA_30kmh_6dB | -2.472 [-3.472, -1.546], 1.017e-06 | +0.107 [-0.058, +0.248], 0.2914 | +0.087 [+0.001, +0.170], 0.03583 | 0.460 / 0.071 / 0.038 |
| xiph30/TDLA_30kmh_8dB | -1.574 [-2.343, -0.917], 1.431e-06 | +0.074 [-0.022, +0.171], 0.2873 | +0.051 [+0.003, +0.101], 0.03583 | 0.314 / 0.045 / 0.021 |
| xiph30/TDLA_30kmh_10dB | -1.611 [-2.370, -0.963], 1.095e-05 | +0.129 [+0.026, +0.245], 0.03337 | +0.071 [+0.017, +0.125], 0.01271 | 0.349 / 0.049 / 0.024 |
| xiph30/TDLC_60kmh_8dB | -1.398 [-2.287, -0.630], 0.0003043 | +0.072 [-0.020, +0.165], 0.2873 | +0.124 [+0.050, +0.204], 0.001857 | 0.365 / 0.051 / 0.040 |
| xiph30/TDLC_120kmh_8dB | -0.824 [-1.491, -0.222], 0.002997 | +0.062 [-0.033, +0.175], 0.2914 | +0.090 [+0.027, +0.164], 0.01219 | 0.355 / 0.047 / 0.033 |
| xiph30/StochBlockage_8dB | -1.343 [-2.009, -0.769], 1.095e-05 | +0.220 [+0.098, +0.350], 0.0005174 | +0.137 [+0.069, +0.219], 7.313e-05 | 0.270 / 0.053 / 0.036 |
| xiph30/StochBlockage_10dB | -1.685 [-2.389, -1.028], 1.095e-05 | +0.203 [+0.079, +0.341], 0.002142 | +0.162 [+0.100, +0.226], 3.063e-05 | 0.309 / 0.054 / 0.038 |
| davis30/TDLA_30kmh_8dB | -1.111 [-2.063, -0.397], 0.007812 | +0.156 [-0.022, +0.389], 0.07031 | +0.178 [+0.084, +0.296], 3.946e-05 | 0.356 / 0.101 / 0.045 |
| davis30/StochBlockage_10dB | -1.349 [-2.460, -0.317], 0.007812 | +0.266 [-0.020, +0.568], 0.04848 | +0.193 [+0.082, +0.317], 0.0002662 | 0.556 / 0.124 / 0.047 |
| hd720/TDLA_30kmh_8dB | -0.926 [-2.141, +0.116], 0.1484 | +0.110 [-0.055, +0.323], 0.3008 | +0.050 [-0.021, +0.152], 0.2305 | 0.764 / 0.082 / 0.041 |
| hd720/StochBlockage_10dB | -0.984 [-2.199, +0.174], 0.1562 | +0.163 [-0.070, +0.501], 0.3008 | +0.106 [-0.009, +0.262], 0.1875 | 0.537 / 0.138 / 0.068 |

### Frozen vs A2_FBL

| Cell | Δ hold pp | Δ P10 dB | Δ mean dB | Mixed SE in same order |
|---|---:|---:|---:|---:|
| xiph30/TDLA_30kmh_6dB | -2.269 [-3.306, -1.296], 2.411e-05 | +0.085 [-0.075, +0.227], 0.2865 | +0.092 [+0.004, +0.174], 0.04547 | 0.493 / 0.071 / 0.039 |
| xiph30/TDLA_30kmh_8dB | -1.528 [-2.343, -0.833], 2.596e-05 | +0.078 [-0.022, +0.182], 0.2456 | +0.054 [-0.002, +0.119], 0.04994 | 0.478 / 0.056 / 0.028 |
| xiph30/TDLA_30kmh_10dB | -1.898 [-2.843, -1.083], 1.965e-05 | +0.171 [+0.055, +0.297], 0.005999 | +0.069 [+0.008, +0.130], 0.03974 | 0.459 / 0.050 / 0.026 |
| xiph30/TDLC_60kmh_8dB | -1.509 [-2.352, -0.769], 0.0001229 | +0.064 [-0.029, +0.170], 0.2865 | +0.113 [+0.043, +0.192], 0.005851 | 0.385 / 0.059 / 0.038 |
| xiph30/TDLC_120kmh_8dB | -1.213 [-1.917, -0.611], 1.669e-05 | +0.101 [+0.005, +0.214], 0.1327 | +0.092 [+0.014, +0.175], 0.03974 | 0.298 / 0.049 / 0.034 |
| xiph30/StochBlockage_8dB | -1.491 [-2.111, -0.917], 4.739e-06 | +0.185 [+0.013, +0.363], 0.08882 | +0.144 [+0.055, +0.245], 0.004635 | 0.257 / 0.074 / 0.053 |
| xiph30/StochBlockage_10dB | -2.324 [-3.259, -1.491], 1.708e-06 | +0.343 [+0.179, +0.525], 7.729e-05 | +0.210 [+0.127, +0.295], 1.425e-05 | 0.418 / 0.069 / 0.047 |
| davis30/TDLA_30kmh_8dB | -0.952 [-1.905, -0.159], 0.03125 | +0.166 [-0.026, +0.405], 0.06418 | +0.196 [+0.099, +0.315], 2.525e-05 | 0.389 / 0.088 / 0.047 |
| davis30/StochBlockage_10dB | -1.587 [-2.619, -0.714], 0.0001221 | +0.379 [+0.119, +0.644], 0.0003557 | +0.277 [+0.145, +0.421], 2.629e-05 | 0.403 / 0.111 / 0.058 |
| hd720/TDLA_30kmh_8dB | -0.579 [-2.315, +0.984], 0.3896 | +0.281 [-0.047, +0.705], 0.1187 | +0.056 [-0.051, +0.166], 0.2642 | 0.719 / 0.233 / 0.047 |
| hd720/StochBlockage_10dB | -1.505 [-2.778, -0.231], 0.08203 | +0.282 [+0.052, +0.583], 0.02344 | +0.147 [+0.001, +0.311], 0.1396 | 0.621 / 0.143 / 0.091 |

### Prog vs A3 matched to Prog

| Cell | Δ hold pp | Δ P10 dB | Δ mean dB | Mixed SE in same order |
|---|---:|---:|---:|---:|
| xiph30/TDLA_30kmh_6dB | -3.704 [-5.037, -2.593], 1.863e-08 | -0.068 [-0.203, +0.066], 0.5645 | -0.490 [-0.637, -0.340], 7.153e-07 | 0.592 / 0.061 / 0.072 |
| xiph30/TDLA_30kmh_8dB | -2.037 [-2.824, -1.333], 5.253e-07 | -0.185 [-0.311, -0.060], 0.02119 | -0.592 [-0.738, -0.444], 1.676e-07 | 0.344 / 0.058 / 0.074 |
| xiph30/TDLA_30kmh_10dB | -2.231 [-3.056, -1.491], 1.341e-07 | -0.185 [-0.338, -0.036], 0.05903 | -0.648 [-0.773, -0.521], 1.304e-08 | 0.375 / 0.075 / 0.065 |
| xiph30/TDLC_60kmh_8dB | -2.880 [-4.130, -1.824], 2.98e-08 | -0.169 [-0.326, +0.007], 0.2189 | -0.634 [-0.761, -0.499], 1.118e-07 | 0.585 / 0.082 / 0.069 |
| xiph30/TDLC_120kmh_8dB | -2.694 [-3.981, -1.694], 1.304e-08 | -0.157 [-0.321, +0.023], 0.2652 | -0.630 [-0.769, -0.493], 1.118e-07 | 0.725 / 0.083 / 0.070 |
| xiph30/StochBlockage_8dB | -2.046 [-3.046, -1.167], 2.503e-06 | +0.137 [-0.056, +0.343], 0.3446 | -0.251 [-0.348, -0.153], 3.666e-06 | 0.437 / 0.084 / 0.044 |
| xiph30/StochBlockage_10dB | -2.259 [-2.963, -1.639], 1.304e-08 | +0.026 [-0.166, +0.231], 0.7622 | -0.364 [-0.470, -0.259], 1.118e-07 | 0.480 / 0.083 / 0.073 |
| davis30/TDLA_30kmh_8dB | -1.825 [-2.857, -0.952], 1.526e-05 | +0.004 [-0.235, +0.336], 1 | -0.069 [-0.210, +0.083], 0.2925 | 0.384 / 0.131 / 0.077 |
| davis30/StochBlockage_10dB | -1.349 [-2.381, -0.397], 0.003662 | +0.019 [-0.231, +0.310], 1 | -0.111 [-0.254, +0.030], 0.1389 | 0.407 / 0.110 / 0.059 |
| hd720/TDLA_30kmh_8dB | -2.083 [-3.530, -0.752], 0.009766 | +0.054 [-0.263, +0.474], 0.9229 | -0.409 [-0.575, -0.239], 0.001953 | 0.645 / 0.191 / 0.085 |
| hd720/StochBlockage_10dB | -1.157 [-2.604, +0.058], 0.05469 | +0.129 [-0.104, +0.378], 0.4678 | -0.207 [-0.393, -0.019], 0.03369 | 0.576 / 0.158 / 0.084 |

### Frozen vs B3

| Cell | Δ hold pp | Δ P10 dB | Δ mean dB | Mixed SE in same order |
|---|---:|---:|---:|---:|
| xiph30/TDLA_30kmh_6dB | +2.130 [+0.676, +3.935], 0.01952 | +2.292 [+1.817, +2.770], 3.725e-08 | +2.564 [+2.126, +3.014], 1.304e-08 | 0.835 / 0.247 / 0.229 |
| xiph30/TDLA_30kmh_8dB | +1.287 [+0.148, +2.704], 0.1631 | +2.195 [+1.739, +2.664], 3.725e-08 | +2.411 [+1.990, +2.840], 1.304e-08 | 0.649 / 0.238 / 0.225 |
| xiph30/TDLA_30kmh_10dB | +0.435 [-0.472, +1.472], 1 | +2.359 [+1.907, +2.818], 2.608e-08 | +2.329 [+1.901, +2.744], 1.304e-08 | 0.497 / 0.230 / 0.218 |
| xiph30/TDLC_60kmh_8dB | +2.963 [+1.611, +4.537], 2.086e-07 | +2.541 [+2.052, +3.023], 2.608e-08 | +3.037 [+2.548, +3.527], 1.304e-08 | 0.743 / 0.252 / 0.252 |
| xiph30/TDLC_120kmh_8dB | +3.352 [+1.870, +5.093], 2.682e-06 | +2.470 [+1.995, +2.954], 2.608e-08 | +2.947 [+2.459, +3.437], 1.304e-08 | 0.861 / 0.248 / 0.249 |
| xiph30/StochBlockage_8dB | -0.398 [-3.028, +2.139], 1 | +1.199 [+0.425, +2.027], 0.003395 | +1.941 [+1.505, +2.387], 1.304e-08 | 1.378 / 0.386 / 0.222 |
| xiph30/StochBlockage_10dB | -0.139 [-2.158, +1.797], 1 | +1.570 [+0.973, +2.273], 2.194e-06 | +2.141 [+1.727, +2.576], 1.304e-08 | 0.960 / 0.323 / 0.214 |
| davis30/TDLA_30kmh_8dB | +2.143 [+0.317, +4.762], 0.02783 | +1.501 [+0.901, +2.043], 3.461e-05 | +2.028 [+1.469, +2.521], 5.756e-07 | 1.172 / 0.293 / 0.270 |
| davis30/StochBlockage_10dB | -3.571 [-8.095, +0.714], 0.07766 | +2.285 [+1.476, +3.122], 2.872e-06 | +2.265 [+1.720, +2.770], 1.565e-07 | 1.923 / 0.368 / 0.260 |
| hd720/TDLA_30kmh_8dB | +7.870 [+4.919, +11.285], 0.0009766 | +0.301 [-0.261, +0.783], 0.5664 | +0.826 [+0.478, +1.195], 0.003906 | 1.627 / 0.266 / 0.195 |
| hd720/StochBlockage_10dB | +7.060 [+3.704, +10.706], 0.0009766 | +0.104 [-0.352, +0.537], 0.5664 | +0.568 [+0.206, +0.925], 0.009766 | 2.005 / 0.211 / 0.191 |

### Frozen vs B6

| Cell | Δ hold pp | Δ P10 dB | Δ mean dB | Mixed SE in same order |
|---|---:|---:|---:|---:|
| xiph30/TDLA_30kmh_6dB | +2.000 [+0.556, +3.750], 0.07892 | +4.728 [+4.018, +5.452], 1.304e-08 | +6.056 [+5.272, +6.847], 1.304e-08 | — |
| xiph30/TDLA_30kmh_8dB | +1.167 [+0.028, +2.639], 0.2697 | +4.724 [+4.064, +5.427], 1.304e-08 | +6.173 [+5.453, +6.895], 1.304e-08 | — |
| xiph30/TDLA_30kmh_10dB | +0.667 [-0.250, +1.750], 0.5066 | +4.975 [+4.363, +5.564], 1.304e-08 | +6.314 [+5.581, +7.017], 1.304e-08 | — |
| xiph30/TDLC_60kmh_8dB | +3.278 [+1.778, +4.944], 6.676e-05 | +4.863 [+4.176, +5.557], 1.304e-08 | +6.276 [+5.509, +7.032], 1.304e-08 | — |
| xiph30/TDLC_120kmh_8dB | +3.250 [+1.694, +5.083], 0.0003548 | +4.780 [+4.138, +5.462], 1.304e-08 | +6.195 [+5.439, +6.956], 1.304e-08 | — |
| xiph30/StochBlockage_8dB | -0.139 [-3.083, +2.861], 0.93 | +3.368 [+2.414, +4.348], 3.651e-07 | +5.180 [+4.550, +5.775], 1.304e-08 | — |
| xiph30/StochBlockage_10dB | +1.611 [+0.111, +3.250], 0.2453 | +4.709 [+3.881, +5.618], 1.304e-08 | +5.929 [+5.277, +6.603], 1.304e-08 | — |
| davis30/TDLA_30kmh_8dB | +2.143 [+0.238, +5.000], 0.125 | +3.118 [+2.463, +3.707], 7.823e-08 | +4.601 [+4.017, +5.163], 3.725e-09 | — |
| davis30/StochBlockage_10dB | +0.952 [-3.571, +4.762], 0.7812 | +3.121 [+2.202, +4.046], 1.047e-06 | +4.676 [+3.995, +5.353], 3.725e-09 | — |
| hd720/TDLA_30kmh_8dB | +8.333 [+5.382, +11.632], 0.0009766 | +2.452 [+1.822, +3.073], 0.0009766 | +4.677 [+3.881, +5.448], 0.0009766 | — |
| hd720/StochBlockage_10dB | +6.597 [+3.125, +10.243], 0.007812 | +2.660 [+1.406, +4.059], 0.002441 | +5.015 [+3.576, +6.663], 0.0009766 | — |

## Empirical Theorem 1 check

All frames primary. Split sensitivity pairs on the left policy split slots. L and A are mean log MSE differences on those slots for base vs full and TX hold vs full. Margin = h_comparator - h - b L/A. Undefined for no splits or nonpositive A. Positive predicts lower hold and higher PSNR. Exact sign ties require equal signs. Pearson and Spearman use signed left minus right changes, so inverse association is expected for hold.

**Shared weights do not enforce equal full distortion.** The controller can change scale, QP and reference history. The measured TX full PSNR gap below tests the premise directly. A nonzero gap limits the interpretation of the sign check. Even a zero mean gap would not imply framewise equality.

The all-frame comparison spans 18 cells including six Xiph AWGN controls and HD720 AWGN. Split sensitivity restricts both arms to the same PLH split slots.

| Contrast | Slots | Endpoint | Sign hits | Accuracy | Pearson r | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| Frozen vs A3 matched to Frozen | all | hold | 10/18 | 0.5556 | -0.7299 | -0.6278 |
| Frozen vs A3 matched to Frozen | all | psnr | 13/18 | 0.7222 | 0.3752 | 0.3581 |
| Frozen vs A3 matched to Frozen | split | hold | 12/18 | 0.6667 | -0.6903 | -0.8720 |
| Frozen vs A3 matched to Frozen | split | psnr | 14/18 | 0.7778 | 0.4607 | 0.6471 |
| Frozen vs A3 | all | hold | 12/18 | 0.6667 | -0.7643 | -0.8260 |
| Frozen vs A3 | all | psnr | 15/18 | 0.8333 | 0.4972 | 0.4613 |
| Frozen vs A3 | split | hold | 13/18 | 0.7222 | -0.6979 | -0.8906 |
| Frozen vs A3 | split | psnr | 16/18 | 0.8889 | 0.4926 | 0.6533 |
| Frozen vs A2_FBL | all | hold | 16/18 | 0.8889 | -0.8783 | -0.9272 |
| Frozen vs A2_FBL | all | psnr | 14/18 | 0.7778 | 0.2189 | 0.2838 |
| Frozen vs A2_FBL | split | hold | 14/18 | 0.7778 | -0.7271 | -0.9195 |
| Frozen vs A2_FBL | split | psnr | 14/18 | 0.7778 | 0.2211 | 0.3932 |
| Prog vs A3 matched to Prog | all | hold | 17/18 | 0.9444 | -0.7485 | -0.8989 |
| Prog vs A3 matched to Prog | all | psnr | 1/18 | 0.0556 | -0.2453 | -0.3787 |
| Prog vs A3 matched to Prog | split | hold | 13/18 | 0.7222 | -0.5681 | -0.7812 |
| Prog vs A3 matched to Prog | split | psnr | 8/18 | 0.4444 | 0.1556 | 0.2962 |

### Frozen vs A3 matched to Frozen on all frames

| Cell | Split frames | L/A | Margin | Δ hold pp | Full gap dB | Delivery dB | Δ mean dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| davis30/TDLA_30kmh_8dB | 453 | 0.1219 | -0.0006 | -0.6349 | +0.1097 | +0.0098 | +0.1196 |
| davis30/StochBlockage_10dB | 679 | 0.1406 | -0.0032 | -0.8730 | +0.0023 | +0.0118 | +0.0141 |
| hd720/StochBlockage_10dB | 486 | 0.0829 | 0.0003 | -0.5208 | +0.0112 | +0.0557 | +0.0668 |
| hd720/TDLA_30kmh_8dB | 345 | 0.0902 | 0.0001 | -0.4630 | +0.0418 | -0.0075 | +0.0343 |
| hd720/AWGN_6dB | 278 | 0.1590 | -0.0025 | -0.5787 | +0.0120 | -0.0389 | -0.0269 |
| xiph30/TDLA_30kmh_6dB | 5161 | 0.1148 | 0.0140 | -2.1481 | -0.0009 | +0.0345 | +0.0336 |
| xiph30/TDLA_30kmh_8dB | 4009 | 0.1161 | 0.0104 | -1.6019 | -0.0084 | +0.0111 | +0.0027 |
| xiph30/TDLA_30kmh_10dB | 4856 | 0.1174 | 0.0086 | -1.5000 | +0.0098 | +0.0152 | +0.0250 |
| xiph30/TDLC_60kmh_8dB | 4882 | 0.1311 | 0.0041 | -1.3611 | +0.1076 | -0.0555 | +0.0521 |
| xiph30/TDLC_120kmh_8dB | 4871 | 0.1236 | -0.0010 | -0.7593 | +0.0273 | -0.0213 | +0.0060 |
| xiph30/StochBlockage_8dB | 3650 | 0.1273 | 0.0000 | -0.9630 | +0.0906 | -0.0414 | +0.0493 |
| xiph30/StochBlockage_10dB | 4507 | 0.1249 | 0.0034 | -1.3981 | +0.0375 | -0.0192 | +0.0183 |
| xiph30/AWGN_0dB | 902 | 0.2163 | -0.0185 | -0.1944 | -0.0919 | -0.0225 | -0.1144 |
| xiph30/AWGN_3dB | 783 | 0.1217 | -0.0012 | -0.1389 | -0.1551 | -0.0106 | -0.1657 |
| xiph30/AWGN_6dB | 948 | 0.1210 | -0.0001 | -0.3611 | -0.1332 | -0.0472 | -0.1804 |
| xiph30/AWGN_9dB | 1436 | 0.1162 | -0.0005 | -0.1389 | -0.0767 | -0.0157 | -0.0925 |
| xiph30/AWGN_12dB | 1050 | 0.0993 | 0.0038 | -0.5833 | +0.0290 | -0.0498 | -0.0208 |
| xiph30/AWGN_15dB | 1248 | 0.1055 | 0.0060 | -0.6111 | +0.0441 | -0.0491 | -0.0050 |

### Frozen vs A3 on all frames

| Cell | Split frames | L/A | Margin | Δ hold pp | Full gap dB | Delivery dB | Δ mean dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| davis30/TDLA_30kmh_8dB | 453 | 0.1219 | 0.0041 | -1.1111 | +0.1429 | +0.0346 | +0.1775 |
| davis30/StochBlockage_10dB | 679 | 0.1406 | 0.0015 | -1.3492 | +0.1962 | -0.0030 | +0.1931 |
| hd720/StochBlockage_10dB | 486 | 0.0829 | 0.0049 | -0.9838 | +0.0706 | +0.0358 | +0.1065 |
| hd720/TDLA_30kmh_8dB | 345 | 0.0902 | 0.0048 | -0.9259 | +0.0347 | +0.0158 | +0.0505 |
| hd720/AWGN_6dB | 278 | 0.1590 | -0.0025 | -0.5787 | +0.0120 | -0.0389 | -0.0269 |
| xiph30/TDLA_30kmh_6dB | 5161 | 0.1148 | 0.0172 | -2.4722 | +0.0360 | +0.0514 | +0.0874 |
| xiph30/TDLA_30kmh_8dB | 4009 | 0.1161 | 0.0101 | -1.5741 | +0.0364 | +0.0143 | +0.0507 |
| xiph30/TDLA_30kmh_10dB | 4856 | 0.1174 | 0.0097 | -1.6111 | +0.0579 | +0.0131 | +0.0710 |
| xiph30/TDLC_60kmh_8dB | 4882 | 0.1311 | 0.0045 | -1.3981 | +0.1592 | -0.0349 | +0.1243 |
| xiph30/TDLC_120kmh_8dB | 4871 | 0.1236 | -0.0003 | -0.8241 | +0.0877 | +0.0027 | +0.0904 |
| xiph30/StochBlockage_8dB | 3650 | 0.1273 | 0.0038 | -1.3426 | +0.1706 | -0.0336 | +0.1370 |
| xiph30/StochBlockage_10dB | 4507 | 0.1249 | 0.0063 | -1.6852 | +0.1835 | -0.0217 | +0.1618 |
| xiph30/AWGN_0dB | 902 | 0.2163 | -0.0185 | -0.1944 | -0.0919 | -0.0225 | -0.1144 |
| xiph30/AWGN_3dB | 783 | 0.1217 | -0.0012 | -0.1389 | -0.1551 | -0.0106 | -0.1657 |
| xiph30/AWGN_6dB | 948 | 0.1210 | -0.0001 | -0.3611 | -0.1332 | -0.0472 | -0.1804 |
| xiph30/AWGN_9dB | 1436 | 0.1162 | -0.0005 | -0.1389 | -0.0767 | -0.0157 | -0.0925 |
| xiph30/AWGN_12dB | 1050 | 0.0993 | 0.0038 | -0.5833 | +0.0290 | -0.0498 | -0.0208 |
| xiph30/AWGN_15dB | 1248 | 0.1055 | 0.0060 | -0.6111 | +0.0441 | -0.0491 | -0.0050 |

### Frozen vs A2_FBL on all frames

| Cell | Split frames | L/A | Margin | Δ hold pp | Full gap dB | Delivery dB | Δ mean dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| davis30/TDLA_30kmh_8dB | 453 | 0.1219 | 0.0026 | -0.9524 | +0.1639 | +0.0317 | +0.1957 |
| davis30/StochBlockage_10dB | 679 | 0.1406 | 0.0039 | -1.5873 | +0.2523 | +0.0251 | +0.2774 |
| hd720/StochBlockage_10dB | 486 | 0.0829 | 0.0102 | -1.5046 | +0.1185 | +0.0280 | +0.1465 |
| hd720/TDLA_30kmh_8dB | 345 | 0.0902 | 0.0013 | -0.5787 | +0.0705 | -0.0140 | +0.0565 |
| hd720/AWGN_6dB | 278 | 0.1590 | 0.0149 | -2.3148 | +0.4077 | +0.0518 | +0.4595 |
| xiph30/TDLA_30kmh_6dB | 5161 | 0.1148 | 0.0152 | -2.2685 | +0.0483 | +0.0438 | +0.0920 |
| xiph30/TDLA_30kmh_8dB | 4009 | 0.1161 | 0.0097 | -1.5278 | +0.0722 | -0.0177 | +0.0544 |
| xiph30/TDLA_30kmh_10dB | 4856 | 0.1174 | 0.0126 | -1.8981 | +0.0527 | +0.0161 | +0.0688 |
| xiph30/TDLC_60kmh_8dB | 4882 | 0.1311 | 0.0056 | -1.5093 | +0.1484 | -0.0352 | +0.1132 |
| xiph30/TDLC_120kmh_8dB | 4871 | 0.1236 | 0.0035 | -1.2130 | +0.1077 | -0.0157 | +0.0921 |
| xiph30/StochBlockage_8dB | 3650 | 0.1273 | 0.0053 | -1.4907 | +0.1733 | -0.0292 | +0.1441 |
| xiph30/StochBlockage_10dB | 4507 | 0.1249 | 0.0127 | -2.3241 | +0.2036 | +0.0060 | +0.2096 |
| xiph30/AWGN_0dB | 902 | 0.2163 | -0.0282 | +0.7778 | +0.1678 | -0.0345 | +0.1333 |
| xiph30/AWGN_3dB | 783 | 0.1217 | -0.0012 | -0.1389 | -0.1713 | -0.0108 | -0.1821 |
| xiph30/AWGN_6dB | 948 | 0.1210 | -0.0040 | +0.0278 | +0.2158 | -0.0146 | +0.2011 |
| xiph30/AWGN_9dB | 1436 | 0.1162 | -0.0005 | -0.1389 | -0.0767 | -0.0157 | -0.0925 |
| xiph30/AWGN_12dB | 1050 | 0.0993 | 0.0013 | -0.3333 | -0.0454 | -0.0324 | -0.0778 |
| xiph30/AWGN_15dB | 1248 | 0.1055 | 0.0060 | -0.6111 | +0.0441 | -0.0491 | -0.0050 |

### Prog vs A3 matched to Prog on all frames

| Cell | Split frames | L/A | Margin | Δ hold pp | Full gap dB | Delivery dB | Δ mean dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| davis30/TDLA_30kmh_8dB | 756 | 0.1128 | 0.0065 | -1.8254 | -0.1305 | +0.0614 | -0.0691 |
| davis30/StochBlockage_10dB | 771 | 0.1184 | 0.0002 | -1.3492 | -0.1468 | +0.0360 | -0.1108 |
| hd720/StochBlockage_10dB | 380 | 0.0976 | 0.0061 | -1.1574 | -0.2527 | +0.0455 | -0.2072 |
| hd720/TDLA_30kmh_8dB | 476 | 0.0913 | 0.0139 | -2.0833 | -0.4260 | +0.0169 | -0.4091 |
| hd720/AWGN_6dB | 554 | 0.1025 | 0.0142 | -2.7199 | -0.2563 | -0.1499 | -0.4062 |
| xiph30/TDLA_30kmh_6dB | 6112 | 0.1097 | 0.0279 | -3.7037 | -0.4956 | +0.0057 | -0.4899 |
| xiph30/TDLA_30kmh_8dB | 5080 | 0.1124 | 0.0133 | -2.0370 | -0.5662 | -0.0257 | -0.5919 |
| xiph30/TDLA_30kmh_10dB | 6174 | 0.1060 | 0.0155 | -2.2315 | -0.6480 | -0.0001 | -0.6480 |
| xiph30/TDLC_60kmh_8dB | 5279 | 0.1048 | 0.0203 | -2.8796 | -0.5610 | -0.0727 | -0.6337 |
| xiph30/TDLC_120kmh_8dB | 5739 | 0.1071 | 0.0182 | -2.6944 | -0.5549 | -0.0755 | -0.6305 |
| xiph30/StochBlockage_8dB | 4430 | 0.1225 | 0.0086 | -2.0463 | -0.1899 | -0.0611 | -0.2510 |
| xiph30/StochBlockage_10dB | 5571 | 0.1154 | 0.0103 | -2.2593 | -0.3676 | +0.0034 | -0.3642 |
| xiph30/AWGN_0dB | 813 | 0.2319 | -0.0273 | -0.7500 | -0.3999 | -0.0669 | -0.4668 |
| xiph30/AWGN_3dB | 779 | 0.1240 | 0.0069 | -1.2500 | -0.5257 | -0.0665 | -0.5922 |
| xiph30/AWGN_6dB | 996 | 0.1441 | 0.0103 | -2.0278 | -0.3770 | -0.1549 | -0.5318 |
| xiph30/AWGN_9dB | 1339 | 0.1141 | 0.0077 | -0.9167 | -0.5802 | -0.0650 | -0.6452 |
| xiph30/AWGN_12dB | 936 | 0.1016 | 0.0055 | -0.7778 | -0.5348 | -0.0686 | -0.6033 |
| xiph30/AWGN_15dB | 1340 | 0.1156 | 0.0080 | -0.8889 | -0.5178 | -0.0796 | -0.5974 |

## Grant curves

Each curve uses all six grants at seed 0. PCHIP integrates the increasing frontier on common log charged RE for BD-PSNR and common quality support for BD-CBR. Positive dB and negative percent favor PLH. The JSON records overlap ranges and frontier sizes.

B3 uses the nominal R2 export, the original ten Xiph clips from the R1 grant cache and CPU x265 runs for the twenty additional clips at the five remaining grants.

| Regime / clips | Contrast | BD-PSNR dB | BD-CBR % |
|---|---:|---:|---:|
| TDLA_30kmh_8dB/all | Frozen vs A3 | -0.0002 | 0.0193 |
| TDLA_30kmh_8dB/all | Frozen vs A2_OLLA | -0.0765 | 2.0966 |
| TDLA_30kmh_8dB/all | Frozen vs B3 | 1.7077 | -35.0056 |
| TDLA_30kmh_8dB/all | Prog vs A3 | -0.5198 | 17.3808 |
| TDLA_30kmh_8dB/all | Prog vs A2_OLLA | -0.5963 | 19.2671 |
| TDLA_30kmh_8dB/all | Prog vs B3 | 1.1881 | -27.1775 |
| TDLA_30kmh_8dB/heldout_20 | Frozen vs A3 | -0.0235 | 0.7990 |
| TDLA_30kmh_8dB/heldout_20 | Frozen vs A2_OLLA | -0.1125 | 3.1746 |
| TDLA_30kmh_8dB/heldout_20 | Frozen vs B3 | 1.4015 | -32.4307 |
| TDLA_30kmh_8dB/heldout_20 | Prog vs A3 | -0.5784 | 20.7019 |
| TDLA_30kmh_8dB/heldout_20 | Prog vs A2_OLLA | -0.6675 | 22.3845 |
| TDLA_30kmh_8dB/heldout_20 | Prog vs B3 | 0.8503 | -24.1751 |
| AWGN_9dB/all | Frozen vs A3 | -0.0643 | 1.9285 |
| AWGN_9dB/all | Frozen vs A2_OLLA | 0.3414 | -10.0188 |
| AWGN_9dB/all | Frozen vs B3 | 2.5895 | -50.3912 |
| AWGN_9dB/all | Prog vs A3 | -0.6220 | 21.0019 |
| AWGN_9dB/all | Prog vs A2_OLLA | -0.2163 | 6.3969 |
| AWGN_9dB/all | Prog vs B3 | 2.0318 | -42.0024 |
| AWGN_9dB/heldout_20 | Frozen vs A3 | -0.0753 | 2.3464 |
| AWGN_9dB/heldout_20 | Frozen vs A2_OLLA | 0.2830 | -8.8587 |
| AWGN_9dB/heldout_20 | Frozen vs B3 | 2.3334 | -45.9806 |
| AWGN_9dB/heldout_20 | Prog vs A3 | -0.6370 | 23.0000 |
| AWGN_9dB/heldout_20 | Prog vs A2_OLLA | -0.2787 | 8.4657 |
| AWGN_9dB/heldout_20 | Prog vs B3 | 1.7717 | -38.5533 |

## Single-seed Xiph sweeps

Each entry is mean RGB PSNR in dB / hold percentage / mean charged RE over 30 clips. Speed uses TDLC. MIMO uses 8×2. Feedback labels give CRC tag bits and NACK-to-ACK probability. ACK-to-NACK is 0.01 for nonzero error settings and zero otherwise.

| Condition | Frozen | Prog | A3 | A2_OLLA | B3 |
|---|---:|---:|---:|---:|---:|
| grant/TDLA_30kmh_8dB/512 | 26.453 / 3.806 / 506.17 | 26.007 / 2.194 / 505.98 | 26.465 / 4.083 / 504.23 | 26.920 / 1.389 / 512.00 | 23.987 / 1.500 / 512.00 |
| grant/TDLA_30kmh_8dB/768 | 28.241 / 2.917 / 758.04 | 27.729 / 1.611 / 759.18 | 28.317 / 4.500 / 752.20 | 28.537 / 1.889 / 768.00 | 25.781 / 1.917 / 768.00 |
| grant/TDLA_30kmh_8dB/1024 | 29.642 / 2.944 / 1000.80 | 29.097 / 2.417 / 1000.30 | 29.596 / 4.444 / 995.29 | 29.616 / 1.861 / 1024.00 | 27.186 / 1.806 / 1024.00 |
| grant/TDLA_30kmh_8dB/1536 | 31.106 / 2.306 / 1508.63 | 30.548 / 1.528 / 1509.82 | 31.048 / 4.028 / 1494.99 | 31.098 / 1.556 / 1536.00 | 29.144 / 1.583 / 1536.00 |
| grant/TDLA_30kmh_8dB/2048 | 31.878 / 2.639 / 1985.36 | 31.372 / 1.389 / 2004.86 | 31.809 / 3.389 / 1962.60 | 31.903 / 1.611 / 2048.00 | 30.549 / 1.528 / 2048.00 |
| grant/TDLA_30kmh_8dB/4096 | 33.046 / 2.389 / 4009.81 | 32.565 / 2.083 / 4008.96 | 32.998 / 2.917 / 3959.80 | 33.371 / 1.306 / 4096.00 | 33.675 / 1.417 / 4096.00 |
| grant/AWGN_9dB/512 | 26.229 / 2.250 / 512.00 | 25.562 / 1.194 / 512.00 | 26.452 / 2.778 / 512.00 | 26.232 / 0.000 / 512.00 | 23.204 / 0.000 / 512.00 |
| grant/AWGN_9dB/768 | 28.226 / 2.250 / 768.00 | 27.677 / 0.778 / 768.00 | 28.303 / 2.389 / 768.00 | 27.730 / 0.000 / 768.00 | 24.881 / 0.000 / 768.00 |
| grant/AWGN_9dB/1024 | 29.387 / 1.611 / 1024.00 | 28.835 / 0.833 / 1024.00 | 29.480 / 1.750 / 1024.00 | 28.790 / 0.000 / 1024.00 | 25.956 / 0.000 / 1024.00 |
| grant/AWGN_9dB/1536 | 30.841 / 1.000 / 1536.00 | 30.239 / 0.778 / 1536.00 | 30.855 / 1.639 / 1536.00 | 30.733 / 0.000 / 1536.00 | 28.819 / 0.000 / 1536.00 |
| grant/AWGN_9dB/2048 | 31.633 / 1.056 / 2048.00 | 31.075 / 0.639 / 2048.00 | 31.677 / 1.139 / 2048.00 | 31.234 / 0.000 / 2048.00 | 29.118 / 0.000 / 2048.00 |
| grant/AWGN_9dB/4096 | 32.922 / 1.667 / 4096.00 | 32.443 / 1.000 / 4096.00 | 32.936 / 1.667 / 4096.00 | 32.893 / 0.000 / 4096.00 | 32.224 / 0.000 / 4096.00 |

| Condition | Frozen | Prog |
|---|---:|---:|
| price/TDLA_30kmh_8dB/0.00 | 29.642 / 2.944 / 1000.80 | 29.097 / 2.417 / 1000.30 |
| price/TDLA_30kmh_8dB/0.25 | 29.618 / 2.667 / 972.08 | 29.068 / 2.389 / 964.50 |
| price/TDLA_30kmh_8dB/0.60 | 29.534 / 2.361 / 902.92 | 28.960 / 1.583 / 898.08 |
| price/TDLA_30kmh_8dB/1.20 | 28.877 / 1.000 / 777.46 | 28.150 / 0.528 / 736.33 |
| price/TDLA_30kmh_8dB/2.50 | 27.342 / 0.000 / 568.18 | 26.712 / 0.000 / 566.95 |
| price/TDLC_120kmh_8dB/0.00 | 28.620 / 3.444 / 986.49 | 28.036 / 1.667 / 984.14 |
| price/TDLC_120kmh_8dB/0.25 | 28.607 / 2.694 / 931.46 | 28.028 / 1.500 / 924.70 |
| price/TDLC_120kmh_8dB/0.60 | 28.411 / 1.861 / 877.37 | 27.962 / 1.083 / 869.14 |
| price/TDLC_120kmh_8dB/1.20 | 27.966 / 0.778 / 765.69 | 27.389 / 0.306 / 748.90 |
| price/TDLC_120kmh_8dB/2.50 | 26.234 / 0.000 / 572.24 | 25.587 / 0.000 / 570.28 |

| Condition | Frozen | A3 matched to Frozen | Prog | A3 matched to Prog | A3 | A2_OLLA |
|---|---:|---:|---:|---:|---:|---:|
| speed/10 | 30.456 / 1.167 / 985.94 | 30.324 / 1.222 / 988.00 | 29.818 / 0.667 / 994.52 | 30.517 / 1.194 / 1009.65 | 30.336 / 1.194 / 966.93 | 30.804 / 0.389 / 1024.00 |
| speed/30 | 29.487 / 2.306 / 1010.30 | 29.419 / 2.667 / 1013.82 | 28.863 / 1.028 / 1012.60 | 29.506 / 2.333 / 1025.99 | 29.404 / 2.611 / 1004.08 | 29.645 / 0.694 / 1024.00 |
| speed/60 | 28.619 / 3.389 / 980.94 | 28.480 / 4.444 / 982.34 | 28.032 / 1.972 / 977.94 | 28.633 / 4.639 / 1000.67 | 28.427 / 4.556 / 952.37 | 28.314 / 0.111 / 1024.00 |
| speed/90 | 28.929 / 3.111 / 1000.07 | 28.886 / 3.861 / 1011.06 | 28.348 / 1.861 / 998.53 | 28.945 / 3.917 / 1011.16 | 28.775 / 3.889 / 979.47 | 28.789 / 0.167 / 1024.00 |
| speed/120 | 28.620 / 3.444 / 986.49 | 28.582 / 4.722 / 992.11 | 28.036 / 1.667 / 984.14 | 28.672 / 4.917 / 1009.74 | 28.501 / 4.611 / 958.63 | 28.455 / 0.194 / 1024.00 |
| K1/TDLA_30kmh_8dB/1 | 29.642 / 2.944 / 1000.80 | 29.650 / 4.583 / 1009.88 | 29.097 / 2.417 / 1000.30 | 29.709 / 4.306 / 1013.64 | 29.596 / 4.444 / 995.29 | 29.616 / 1.861 / 1024.00 |
| K1/TDLA_30kmh_8dB/2 | 28.709 / 4.472 / 1005.51 | 28.648 / 7.472 / 1009.91 | 28.233 / 3.111 / 1003.24 | 28.682 / 7.667 / 1018.16 | 28.511 / 7.306 / 986.24 | 28.408 / 0.722 / 1024.00 |
| K1/TDLA_30kmh_8dB/3 | 28.961 / 4.194 / 1009.36 | 28.967 / 6.889 / 1017.53 | 28.503 / 3.667 / 1003.63 | 28.955 / 6.667 / 1004.00 | 28.955 / 6.667 / 1004.00 | 28.872 / 1.417 / 1024.00 |
| K1/TDLC_60kmh_8dB/1 | 28.619 / 3.389 / 980.94 | 28.480 / 4.444 / 982.34 | 28.032 / 1.972 / 977.94 | 28.633 / 4.639 / 1000.67 | 28.427 / 4.556 / 952.37 | 28.314 / 0.111 / 1024.00 |
| K1/TDLC_60kmh_8dB/2 | 28.616 / 3.250 / 989.13 | 28.615 / 4.167 / 995.30 | 28.162 / 1.806 / 987.88 | 28.735 / 4.417 / 1008.94 | 28.469 / 4.556 / 961.15 | 28.434 / 0.028 / 1024.00 |
| K1/TDLC_60kmh_8dB/3 | 28.697 / 3.417 / 990.37 | 28.648 / 4.194 / 1001.49 | 28.143 / 1.778 / 986.42 | 28.710 / 4.111 / 995.87 | 28.577 / 4.333 / 964.67 | 28.582 / 0.056 / 1024.00 |
| MIMO/TDLA_30kmh_8dB | 27.549 / 12.167 / 1010.35 | 27.209 / 21.500 / 1011.07 | 27.445 / 9.472 / 1011.60 | 27.262 / 21.167 / 1018.78 | 27.190 / 21.083 / 997.52 | 27.683 / 5.778 / 1024.00 |
| MIMO/StochBlockage_10dB | 26.455 / 18.667 / 1006.30 | 26.008 / 25.000 / 1014.37 | 26.279 / 18.111 / 1010.78 | 26.033 / 25.222 / 1025.91 | 25.962 / 25.528 / 993.26 | 26.771 / 7.694 / 1024.00 |

| Condition | Frozen | Prog |
|---|---:|---:|
| feedback/TDLA_30kmh_8dB/0/0.0 | 29.591 / 4.111 / 1004.18 | 28.989 / 4.611 / 998.12 |
| feedback/TDLA_30kmh_8dB/0/0.001 | 29.259 / 6.250 / 1006.00 | 28.726 / 5.833 / 999.03 |
| feedback/TDLA_30kmh_8dB/0/0.005 | 29.176 / 6.889 / 1006.24 | 28.659 / 6.500 / 997.66 |
| feedback/TDLA_30kmh_8dB/0/0.01 | 29.216 / 6.694 / 1005.81 | 28.648 / 6.611 / 997.78 |
| feedback/TDLA_30kmh_8dB/4/0.0 | 29.723 / 2.667 / 1003.89 | 29.075 / 2.500 / 1001.66 |
| feedback/TDLA_30kmh_8dB/4/0.001 | 29.602 / 3.389 / 1004.71 | 29.002 / 2.972 / 1001.38 |
| feedback/TDLA_30kmh_8dB/4/0.005 | 29.572 / 3.694 / 1004.83 | 28.963 / 3.333 / 1001.09 |
| feedback/TDLA_30kmh_8dB/4/0.01 | 29.531 / 4.028 / 1004.98 | 28.961 / 3.417 / 1000.74 |
| feedback/TDLA_30kmh_8dB/8/0.0 | 29.726 / 2.667 / 1003.57 | 29.088 / 2.500 / 1001.75 |
| feedback/TDLA_30kmh_8dB/8/0.001 | 29.585 / 3.528 / 1004.23 | 29.007 / 3.139 / 1001.02 |
| feedback/TDLA_30kmh_8dB/8/0.005 | 29.551 / 3.889 / 1004.04 | 28.965 / 3.528 / 1000.98 |
| feedback/TDLA_30kmh_8dB/8/0.01 | 29.508 / 4.250 / 1004.11 | 28.962 / 3.611 / 1000.63 |
| feedback/TDLA_30kmh_8dB/16/0.0 | 29.642 / 2.944 / 1000.80 | 29.097 / 2.417 / 1000.30 |
| feedback/TDLA_30kmh_8dB/16/0.001 | 29.522 / 3.778 / 1002.60 | 29.010 / 3.250 / 998.40 |
| feedback/TDLA_30kmh_8dB/16/0.005 | 29.512 / 3.972 / 1002.21 | 28.959 / 3.806 / 996.28 |
| feedback/TDLA_30kmh_8dB/16/0.01 | 29.461 / 4.500 / 1002.06 | 28.948 / 3.944 / 996.22 |
| feedback/StochBlockage_10dB/0/0.0 | 28.457 / 10.722 / 986.00 | 28.090 / 10.444 / 985.87 |
| feedback/StochBlockage_10dB/0/0.001 | 28.176 / 12.611 / 987.08 | 27.969 / 12.056 / 985.05 |
| feedback/StochBlockage_10dB/0/0.005 | 28.156 / 12.944 / 987.01 | 27.954 / 12.361 / 984.40 |
| feedback/StochBlockage_10dB/0/0.01 | 28.150 / 12.944 / 988.14 | 27.939 / 12.556 / 984.80 |
| feedback/StochBlockage_10dB/4/0.0 | 28.680 / 7.167 / 986.02 | 28.341 / 6.333 / 991.35 |
| feedback/StochBlockage_10dB/4/0.001 | 28.578 / 8.389 / 985.52 | 28.261 / 7.361 / 990.36 |
| feedback/StochBlockage_10dB/4/0.005 | 28.571 / 8.611 / 984.80 | 28.240 / 7.722 / 991.41 |
| feedback/StochBlockage_10dB/4/0.01 | 28.541 / 8.917 / 983.76 | 28.232 / 7.917 / 991.29 |
| feedback/StochBlockage_10dB/8/0.0 | 28.631 / 7.528 / 984.98 | 28.339 / 6.722 / 990.16 |
| feedback/StochBlockage_10dB/8/0.001 | 28.548 / 8.472 / 985.41 | 28.259 / 7.611 / 991.46 |
| feedback/StochBlockage_10dB/8/0.005 | 28.553 / 8.778 / 984.40 | 28.234 / 8.000 / 992.12 |
| feedback/StochBlockage_10dB/8/0.01 | 28.531 / 8.972 / 983.97 | 28.226 / 8.167 / 992.00 |
| feedback/StochBlockage_10dB/16/0.0 | 28.673 / 6.833 / 983.29 | 28.321 / 6.833 / 986.83 |
| feedback/StochBlockage_10dB/16/0.001 | 28.556 / 8.194 / 981.91 | 28.237 / 7.722 / 988.78 |
| feedback/StochBlockage_10dB/16/0.005 | 28.509 / 8.944 / 981.80 | 28.211 / 8.139 / 988.32 |
| feedback/StochBlockage_10dB/16/0.01 | 28.509 / 9.000 / 982.70 | 28.198 / 8.306 / 986.62 |

## Coverage and reproduction

The pre-extension cache contained 13,446 files including 1,152 additional A3 matching trials. Verify the originals with `sha256sum -c --quiet runtime/pre_pareto.sha256`.

The neural export includes all 12,294 original runs, 1,740 additional Frozen runs and 1,398 selected A3 matches including aliases. It covers 1,610,136 neural arm-frames. Intermediate peaks remain cached. Conventional records are indexed separately.

Run `bash pareto.sh` here to resume and export. Six neural workers each see one physical GPU, three on 1 and three on 3. Conventional x265 and analysis use CPU only. The original R2 results and summary are inputs or preserved references. Verify the reports and code with `sha256sum -c SHA256SUMS`.
