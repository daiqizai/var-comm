# Conventional wireless and source benchmarks

4,548 clip-seed runs cover 72 clips and 425,144 displayed frames. The export includes 2,168 verified R1 runs and 2,380 new runs.

Each arm uses the frozen R1 encoder, search, rate adaptation and link. R1 verification checked input checksums, identical source files and GOPs, canonical job hashes, published metrics, regenerated channel shadowing, MCS, capacities and deterministic air-noise keys. The trace uses the unqualified clip name and seed index, pilot LMMSE, four receive antennas, K1 = 1 and clean feedback. Generate T = 120, 14 and 48 samples for Xiph, DAVIS and HD respectively. The channel covariance factorization depends on T. Truncating a 120-frame fading trace would break pairing on DAVIS and HD. Xiph and DAVIS use 1,024 RE. HD uses 8,192 RE.

In `results_conv_r2.json`, `runs` includes every record. The balanced `points` matrices below use seeds 0–2 for B2–B5 and seed 0 for B6, with equal clip-seed weights. Extra B6 seeds on original Xiph fading runs and new DAVIS runs remain in `runs`. For cross-arm paired comparisons with B6, select seed 0 for every arm.

PSNR is the mean of displayed RGB8 frame PSNRs. P10 is the linearly interpolated within-run 10th percentile. Freeze is the within-run longest consecutive hold count, averaged in the table. Hold percentages include CRC, reference and source overflow holds. The P columns omit exactly t = 0 and retain later refreshes. JSON hold rates are fractions. MS-SSIM and AlexNet LPIPS use displayed RGB. New scoring ran on CPU. The original metrics are preserved.

| Arm | Policy |
|---|---|
| B2 | H264 OLLA RPS |
| B3 | H265 OLLA RPS |
| B4 | H265 IR HARQ |
| B5 | H265 TwoStage |
| B6 | VVC OLLA RPS |

## xiph30

| Regime | Arm | RGB dB | Hold % | P10 dB | Freeze | P dB | P hold % | MS-SSIM | LPIPS | RE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TDLA_30kmh_6dB | B2 | 22.53 | 1.85 | 21.77 | 0.94 | 22.53 | 1.86 | 0.7859 | 0.4799 | 1024.0 |
| TDLA_30kmh_6dB | B3 | 26.41 | 1.84 | 24.25 | 0.97 | 26.44 | 1.85 | 0.9022 | 0.2886 | 1024.0 |
| TDLA_30kmh_6dB | B4 | 26.11 | 1.72 | 24.10 | 0.91 | 26.14 | 1.72 | 0.8970 | 0.3060 | 851.7 |
| TDLA_30kmh_6dB | B5 | 25.15 | 0.03 | 23.18 | 0.03 | 25.18 | 0.03 | 0.8790 | 0.3653 | 865.2 |
| TDLA_30kmh_6dB | B6 | 22.92 | 1.83 | 21.87 | 0.97 | 22.91 | 1.85 | 0.7973 | 0.4965 | 1024.0 |
| TDLA_30kmh_8dB | B2 | 22.91 | 1.86 | 22.22 | 0.91 | 22.91 | 1.86 | 0.8022 | 0.4489 | 1024.0 |
| TDLA_30kmh_8dB | B3 | 27.20 | 1.82 | 25.07 | 0.94 | 27.24 | 1.83 | 0.9156 | 0.2516 | 1024.0 |
| TDLA_30kmh_8dB | B4 | 27.02 | 1.71 | 24.82 | 0.91 | 27.06 | 1.72 | 0.9119 | 0.2597 | 862.8 |
| TDLA_30kmh_8dB | B5 | 25.90 | 0.03 | 23.78 | 0.03 | 25.92 | 0.03 | 0.8935 | 0.3225 | 869.9 |
| TDLA_30kmh_8dB | B6 | 23.47 | 1.78 | 22.51 | 0.90 | 23.46 | 1.79 | 0.8204 | 0.4571 | 1024.0 |
| TDLA_30kmh_10dB | B2 | 23.35 | 1.76 | 22.58 | 0.94 | 23.35 | 1.76 | 0.8183 | 0.4134 | 1024.0 |
| TDLA_30kmh_10dB | B3 | 27.98 | 1.76 | 25.67 | 0.92 | 28.01 | 1.75 | 0.9252 | 0.2214 | 1024.0 |
| TDLA_30kmh_10dB | B4 | 27.94 | 2.02 | 25.68 | 0.93 | 27.97 | 2.01 | 0.9247 | 0.2226 | 899.7 |
| TDLA_30kmh_10dB | B5 | 26.64 | 0.02 | 24.27 | 0.02 | 26.66 | 0.02 | 0.9065 | 0.2818 | 864.7 |
| TDLA_30kmh_10dB | B6 | 24.00 | 1.58 | 23.10 | 0.90 | 24.00 | 1.57 | 0.8384 | 0.4247 | 1024.0 |
| TDLC_60kmh_8dB | B2 | 21.97 | 0.06 | 21.27 | 0.08 | 21.97 | 0.07 | 0.7584 | 0.5313 | 1024.0 |
| TDLC_60kmh_8dB | B3 | 25.52 | 0.06 | 23.68 | 0.08 | 25.55 | 0.07 | 0.8877 | 0.3406 | 1024.0 |
| TDLC_60kmh_8dB | B4 | 25.52 | 0.08 | 23.72 | 0.10 | 25.55 | 0.08 | 0.8884 | 0.3413 | 820.4 |
| TDLC_60kmh_8dB | B5 | 24.38 | 0.00 | 22.45 | 0.00 | 24.41 | 0.00 | 0.8606 | 0.4203 | 861.5 |
| TDLC_60kmh_8dB | B6 | 22.34 | 0.11 | 21.41 | 0.13 | 22.34 | 0.11 | 0.7722 | 0.5396 | 1024.0 |
| TDLC_120kmh_8dB | B2 | 22.08 | 0.14 | 21.37 | 0.16 | 22.08 | 0.14 | 0.7643 | 0.5228 | 1024.0 |
| TDLC_120kmh_8dB | B3 | 25.67 | 0.15 | 23.80 | 0.16 | 25.70 | 0.15 | 0.8909 | 0.3315 | 1024.0 |
| TDLC_120kmh_8dB | B4 | 25.64 | 0.16 | 23.82 | 0.18 | 25.67 | 0.16 | 0.8907 | 0.3350 | 821.3 |
| TDLC_120kmh_8dB | B5 | 24.55 | 0.00 | 22.61 | 0.00 | 24.57 | 0.00 | 0.8654 | 0.4087 | 862.5 |
| TDLC_120kmh_8dB | B6 | 22.42 | 0.19 | 21.48 | 0.20 | 22.42 | 0.20 | 0.7773 | 0.5324 | 1024.0 |
| StochBlockage_8dB | B2 | 22.31 | 11.56 | 20.85 | 5.80 | 22.31 | 11.54 | 0.7757 | 0.4739 | 959.9 |
| StochBlockage_8dB | B3 | 25.80 | 10.01 | 22.47 | 4.87 | 25.83 | 9.98 | 0.8803 | 0.2940 | 975.0 |
| StochBlockage_8dB | B4 | 25.51 | 10.81 | 22.13 | 5.41 | 25.55 | 10.78 | 0.8734 | 0.3063 | 788.1 |
| StochBlockage_8dB | B5 | 24.66 | 11.31 | 21.39 | 6.03 | 24.68 | 11.29 | 0.8563 | 0.3575 | 817.2 |
| StochBlockage_8dB | B6 | 22.63 | 9.17 | 20.14 | 3.77 | 22.63 | 9.16 | 0.7771 | 0.4989 | 979.6 |
| StochBlockage_10dB | B2 | 22.78 | 8.52 | 21.43 | 3.88 | 22.78 | 8.52 | 0.7944 | 0.4434 | 987.8 |
| StochBlockage_10dB | B3 | 26.53 | 7.90 | 23.31 | 3.46 | 26.56 | 7.86 | 0.8947 | 0.2675 | 994.1 |
| StochBlockage_10dB | B4 | 26.50 | 8.24 | 23.16 | 3.74 | 26.54 | 8.21 | 0.8938 | 0.2671 | 828.6 |
| StochBlockage_10dB | B5 | 25.38 | 9.64 | 22.11 | 5.09 | 25.41 | 9.62 | 0.8718 | 0.3222 | 829.1 |
| StochBlockage_10dB | B6 | 22.74 | 5.22 | 19.97 | 1.73 | 22.74 | 5.18 | 0.7751 | 0.5001 | 1016.6 |
| AWGN_9dB | B2 | 22.16 | 0.00 | 21.57 | 0.00 | 22.16 | 0.00 | 0.7696 | 0.5181 | 1024.0 |
| AWGN_9dB | B3 | 25.96 | 0.00 | 24.21 | 0.00 | 25.98 | 0.00 | 0.8978 | 0.3182 | 1024.0 |
| AWGN_9dB | B4 | 26.30 | 0.00 | 24.50 | 0.00 | 26.33 | 0.00 | 0.9026 | 0.3000 | 1023.8 |
| AWGN_9dB | B5 | 25.96 | 0.00 | 24.21 | 0.00 | 25.98 | 0.00 | 0.8978 | 0.3182 | 1024.0 |
| AWGN_9dB | B6 | 22.72 | 0.00 | 21.96 | 0.00 | 22.71 | 0.00 | 0.7906 | 0.5104 | 1024.0 |

## davis30

| Regime | Arm | RGB dB | Hold % | P10 dB | Freeze | P dB | P hold % | MS-SSIM | LPIPS | RE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TDLA_30kmh_8dB | B2 | 23.35 | 0.79 | 23.01 | 0.11 | 23.34 | 0.77 | 0.8047 | 0.4579 | 1024.0 |
| TDLA_30kmh_8dB | B3 | 26.37 | 0.87 | 25.04 | 0.12 | 26.55 | 0.85 | 0.8981 | 0.3284 | 1024.0 |
| TDLA_30kmh_8dB | B4 | 26.10 | 0.71 | 24.76 | 0.10 | 26.27 | 0.77 | 0.8928 | 0.3443 | 831.2 |
| TDLA_30kmh_8dB | B5 | 25.27 | 0.00 | 23.87 | 0.00 | 25.41 | 0.00 | 0.8732 | 0.4085 | 957.5 |
| TDLA_30kmh_8dB | B6 | 23.88 | 0.71 | 23.50 | 0.10 | 23.80 | 0.77 | 0.8274 | 0.4793 | 1024.0 |
| StochBlockage_10dB | B2 | 22.74 | 11.83 | 20.96 | 1.42 | 22.75 | 11.88 | 0.7683 | 0.4634 | 958.3 |
| StochBlockage_10dB | B3 | 25.05 | 10.48 | 22.34 | 1.18 | 25.22 | 10.34 | 0.8444 | 0.3623 | 971.9 |
| StochBlockage_10dB | B4 | 24.96 | 11.19 | 22.24 | 1.27 | 25.14 | 11.03 | 0.8417 | 0.3616 | 803.8 |
| StochBlockage_10dB | B5 | 24.01 | 12.94 | 21.06 | 1.49 | 24.15 | 12.91 | 0.8141 | 0.4287 | 886.4 |
| StochBlockage_10dB | B6 | 22.76 | 5.95 | 21.72 | 0.73 | 22.68 | 5.90 | 0.7566 | 0.5273 | 1008.1 |

## hd720

| Regime | Arm | RGB dB | Hold % | P10 dB | Freeze | P dB | P hold % | MS-SSIM | LPIPS | RE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TDLA_30kmh_8dB | B2 | 25.28 | 1.16 | 24.83 | 0.50 | 25.24 | 1.12 | 0.8142 | 0.4833 | 8192.0 |
| TDLA_30kmh_8dB | B3 | 30.71 | 1.10 | 28.43 | 0.44 | 30.76 | 1.06 | 0.9238 | 0.2745 | 8192.0 |
| TDLA_30kmh_8dB | B4 | 30.56 | 2.03 | 28.20 | 0.81 | 30.59 | 2.07 | 0.9211 | 0.2792 | 6990.5 |
| TDLA_30kmh_8dB | B5 | 29.47 | 0.00 | 26.97 | 0.00 | 29.49 | 0.00 | 0.9079 | 0.3175 | 6640.5 |
| TDLA_30kmh_8dB | B6 | 26.76 | 1.74 | 26.19 | 0.67 | 26.73 | 1.60 | 0.8546 | 0.4314 | 8192.0 |
| StochBlockage_10dB | B2 | 25.47 | 5.79 | 24.15 | 1.06 | 25.44 | 5.73 | 0.8163 | 0.4768 | 8174.4 |
| StochBlockage_10dB | B3 | 29.85 | 5.56 | 26.62 | 0.97 | 29.90 | 5.50 | 0.9049 | 0.3032 | 8187.6 |
| StochBlockage_10dB | B4 | 29.82 | 6.60 | 26.53 | 1.14 | 29.86 | 6.50 | 0.9040 | 0.3049 | 6907.0 |
| StochBlockage_10dB | B5 | 28.92 | 5.73 | 25.75 | 1.22 | 28.95 | 5.61 | 0.8925 | 0.3385 | 6757.7 |
| StochBlockage_10dB | B6 | 25.65 | 6.08 | 24.30 | 1.00 | 25.58 | 6.21 | 0.7995 | 0.4990 | 8192.0 |
| AWGN_6dB | B2 | 23.99 | 0.00 | 23.64 | 0.00 | 23.93 | 0.00 | 0.7736 | 0.5671 | 8192.0 |
| AWGN_6dB | B3 | 28.55 | 0.00 | 26.52 | 0.00 | 28.57 | 0.00 | 0.8949 | 0.3567 | 8192.0 |
| AWGN_6dB | B4 | 28.47 | 0.00 | 26.42 | 0.00 | 28.49 | 0.00 | 0.8934 | 0.3598 | 6729.4 |
| AWGN_6dB | B5 | 28.55 | 0.00 | 26.52 | 0.00 | 28.57 | 0.00 | 0.8949 | 0.3567 | 8192.0 |
| AWGN_6dB | B6 | 25.20 | 0.00 | 24.74 | 0.00 | 25.14 | 0.00 | 0.8094 | 0.5031 | 8192.0 |

## Error-free source coding

The source export contains 1,512 clip-method-QP rows across 30 Xiph and 12 HD clips. VVEnc 1.14.0 uses low-delay P coding. All methods use native resolution and GOP 30 or 24. Rate counts payload bytes after removal of encoder identification SEI, excluding wireless headers. The JSON retains original Annex B lengths and per-frame bit counts. BD metrics use the common support of monotone PCHIP curves versus x265 medium, with equal clip means.

| Split | Encoder | QP 32 bpp | QP 32 RGB dB | BD-rate % | BD-PSNR dB |
|---|---|---:|---:|---:|---:|
| xiph30 | x265_veryslow_zl | 0.15720 | 31.82 | -7.98 | 0.293 |
| xiph30 | x265_medium_zl | 0.15558 | 31.56 | 0.00 | 0.000 |
| xiph30 | x264_veryslow_zl | 0.16557 | 31.71 | 5.27 | -0.175 |
| xiph30 | x264_medium_zl | 0.16362 | 31.66 | 3.32 | -0.112 |
| xiph30 | VVC_vvenc_medium_ldp | 0.14490 | 32.47 | -28.89 | 1.216 |
| xiph30 | VVC_vvenc_fast_ldp | 0.14954 | 32.23 | -21.96 | 0.885 |
| hd720 | x265_veryslow_zl | 0.07544 | 33.26 | -4.65 | 0.117 |
| hd720 | x265_medium_zl | 0.07874 | 33.33 | 0.00 | 0.000 |
| hd720 | x264_veryslow_zl | 0.08940 | 33.15 | 30.49 | -0.648 |
| hd720 | x264_medium_zl | 0.08617 | 33.15 | 21.33 | -0.475 |
| hd720 | VVC_vvenc_medium_ldp | 0.06742 | 34.08 | -36.05 | 1.113 |
| hd720 | VVC_vvenc_fast_ldp | 0.06877 | 33.89 | -29.37 | 0.873 |

## Reproduction

Run `bash reproduce.sh` from this directory. It hides GPUs, sets one thread per CPU worker, and uses up to 24 workers. Set `WORKERS` to lower that limit. Completed AWGN, wireless and source jobs are reused from `runtime/`. The script verifies frozen R1 inputs, rebuilds the reports, runs regression checks and verifies `SHA256SUMS`.

See [PPV calibration and phase verification](ppv_phase_r2.md) for model limitations.
