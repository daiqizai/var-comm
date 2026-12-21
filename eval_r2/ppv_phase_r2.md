# Length-aware PPV and Theorem 1

The requested offset-only model misses the R² and log-error targets on the original audit. Adding a fitted width reaches all three targets on fitted audit curves. Neither model reaches them on unseen lengths. Use the held-out rows when judging interpolation.

## AWGN calibration

The fit uses synthetic LDPC trials only. It excludes all fading, video, and source distortion measurements. The table minimizes unweighted squared BLER error independently per MCS, stage and length. It interpolates dB offsets linearly in ln n, where n counts RV0 REs or total accumulated REs. Outside the knots the nearest endpoint applies. The controller nests combined failure under first failure. Calibration evaluates the unconditional combined measurements directly.

The original audit contributes 312,000 trials. The 756+252 reference adds 68,640. The requested 4096+1368 and 6144+1904 brackets add 62,400. To reach both stage endpoints, 192+64 and 6080+2112 contribute combined observations only and 8192 contributes RV0 only. These add 46,800 trials for a total of 489,840. Each new curve has six SNRs with 200 scored trials each after independent scouting. Endpoint-only rows use null for the unmeasured stage.

LOLO removes the entire length pair before interpolation, including both stages when present. Linear MAE and R² use all listed points, weighted equally. The waterfall subset uses measured BLER from 0.005 to 0.20 inclusive. Log RMSE uses log10 BLER at measured rates from 0.01 to 0.10 inclusive. The 756+252 curves include saturated observations, so pooled R² has a different denominator.

| Sample | Model | Points | MAE | R² | Band points | Log RMSE |
|---|---|---:|---:|---:|---:|---:|
| Original | R1 fixed | 780 | 0.04172 | -0.0969 | 429 | 2.6077 |
| Original | Offset fit | 780 | 0.00896 | 0.9669 | 429 | 0.3204 |
| Original | Offset LOLO | 780 | 0.04893 | -1.6174 | 429 | 1.0310 |
| Original | Offset + width fit | 780 | 0.00500 | 0.9898 | 429 | 0.1508 |
| Original | Offset + width LOLO | 780 | 0.04602 | -1.1901 | 429 | 0.6549 |
| Original + two brackets | R1 fixed | 1092 | 0.04712 | -0.3728 | 614 | 8.1966 |
| Original + two brackets | Offset fit | 1092 | 0.01188 | 0.9328 | 614 | 0.7090 |
| Original + two brackets | Offset LOLO | 1092 | 0.05419 | -1.8852 | 614 | 1.2630 |
| Original + two brackets | Offset + width fit | 1092 | 0.00568 | 0.9860 | 614 | 0.1696 |
| Original + two brackets | Offset + width LOLO | 1092 | 0.04754 | -1.0158 | 614 | 0.6878 |
| Extended waterfall | R1 fixed | 909 | 0.04711 | -0.9162 | 614 | 8.1966 |
| Extended waterfall | Offset fit | 909 | 0.01334 | 0.8779 | 614 | 0.7090 |
| Extended waterfall | Offset LOLO | 909 | 0.05601 | -3.6201 | 614 | 1.2630 |
| Extended waterfall | Offset + width fit | 909 | 0.00624 | 0.9747 | 614 | 0.1696 |
| Extended waterfall | Offset + width LOLO | 909 | 0.04938 | -2.2767 | 614 | 0.6878 |
| All AWGN | R1 fixed | 1612 | 0.04133 | 0.9184 | 771 | 10.7187 |
| All AWGN | Offset fit | 1612 | 0.01221 | 0.9948 | 771 | 0.7752 |
| All AWGN | Offset LOLO | 1612 | 0.05224 | 0.8079 | 771 | 1.4500 |
| All AWGN | Offset + width fit | 1612 | 0.00607 | 0.9988 | 771 | 0.1751 |
| All AWGN | Offset + width LOLO | 1612 | 0.04619 | 0.8650 | 771 | 0.6801 |
| All AWGN waterfall | R1 fixed | 1140 | 0.04725 | -0.9548 | 771 | 10.7187 |
| All AWGN waterfall | Offset fit | 1140 | 0.01457 | 0.8555 | 771 | 0.7752 |
| All AWGN waterfall | Offset LOLO | 1140 | 0.05670 | -3.6059 | 771 | 1.4500 |
| All AWGN waterfall | Offset + width fit | 1140 | 0.00679 | 0.9692 | 771 | 0.1751 |
| All AWGN waterfall | Offset + width LOLO | 1140 | 0.04941 | -2.2395 | 771 | 0.6801 |

The offset shifts the waterfall horizontally. It cannot change its shape independently. The optional model jointly fits an offset and a multiplier on the PPV standard deviation. For example, with 4096+1368 at MCS 12 one combined point measured 2/200 failures and the offset-only fit predicted about 2 × 10⁻⁷. A small count also makes the empirical tail noisy.

Use `FBLControllerLenR2` from `ppv_len_model_r2.py` in place of `FBLControllerR2`. The default uses only the offset. Set `use_width=True` for the separate width experiment. Selection and first-CRC feedback use the same model. Positive RE price enables PLH_Eco in the full policy. It reserves RV2 for a first NACK and skips detail on a first ACK. Its expected charge is pilots + n₁ + Pr(NACK) n₂.

## Theorem 1 phase verification

The frozen R1 v2 continuous-source experiment holds expected data charge at 1,008 RE, excludes pilots, and uses clean feedback. The phase calculation uses the default offset model. The QP 24 source fit is used only for this experiment. With A = ln(D_H/D_F) and L = ln(D_B/D_F), the criterion h + bL/A < min(h_IR, h_G0) compares PLH to both alternatives. All 494 cells pass the probability, charge and dominance checks. The robust decision requires both hold and expected log-distortion gains above 10⁻¹⁰.

PLH wins in 156 cells. The R1 fixed model wins in 157 with 1 changed decisions. Reducing the 1,536-node integration to 768 nodes changes 0 decisions. The maximum charge residual is 3.41e-13 RE.

| Mean SINR (dB) | Winning standard deviations (dB) |
|---:|---|
| 0 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 1 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 2 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 3 | 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 4 | 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 5 | 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 6 | 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 7 | 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 8 | 5, 5.25, 5.5, 5.75, 6 |
| 9 | 5.75, 6 |
| 10 | — |
| 11 | — |
| 12 | — |
| 13 | — |
| 14 | — |
| 15 | — |
| 16 | — |
| 17 | — |
| 18 | — |
