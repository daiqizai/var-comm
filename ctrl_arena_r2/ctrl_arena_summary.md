# R2 controller and evaluation arena

## Corpus

| Split | Clips | Frames per clip | GOP | Frames per seed | Scheduled I / P |
|---|---:|---:|---:|---:|---:|
| xiph30 | 30 | 120 | 30 | 3,600 | 120 / 3,480 |
| davis30 | 30 | 14 | 14 | 420 | 30 / 390 |
| hd720 | 12 | 48 | 24 | 576 | 24 / 552 |
| Evaluation | 72 | | | 4,596 | 174 / 4,422 |

The manifest covers 132 distinct RGB hashes including 40 DAVIS fit and 20 cal clips. Use split-qualified names because two unrelated sources are called bus. The first ten Xiph entries reuse R1. The other twenty are separate CIF sequences from the [Derf archive](https://media.xiph.org/video/derf/y4m/). Each new file uses bytes 0–19,500,000 inclusive, PyAV RGB24, then rows 16–271 and columns 48–303 inclusive. The 288-pixel CIF short side already has the reference size. All 26 available 14-frame Xiph references match pixel for pixel. Across 435 pairs, minimum RGB RMSE on 16×16 thumbnails sampled every tenth frame was 40.21. Hashes and this check support content distinctness. Statistical inference should cluster by clip.

The first 15 test and first 15 external rows in the two DAVIS manifests preserve the old twenty scenes. Archive directory checks found 31–127 contiguous frames per scene. All 420 source JPEG CRCs match the cached windows. A common 30-frame crop would be possible by fetching additional JPEGs. The published split retains the frozen 14-frame crops without repetition or concatenation. See [raw lengths and offsets](davis_raw_audit.json). Native 1280×720 arrays are mapped read-only. Other arrays are 256×256 RGB8. Use `frame_info(split,name,t,idr=...)` to separate scheduled GOP starts from actual refreshes.

## Controller

R1 started with 3.24 dB² of process variance. At constant CSI, 14 updates still leave 0.333 dB². Conditioning on an ACK upweights higher SINRs. A correctly calibrated ACK/NACK mixture would cancel the conditional shifts in expectation. On a deterministic reliable link, a broad predictive distribution overstates the NACK tail. R1 accumulated half of each positive ACK shift without forgetting, even after the initial uncertainty disappeared. The +6 dB upper bound was never reached in the archived 1,024 RE static runs. At 9 dB, peak prior corrections were +0.951 dB for PLH and +0.985 dB for A3. With 120 forced first-round ACKs at 9 dB, fixed hold MSE 1,000 and unadjusted delayed CSI in both policies, R1 ended at +3.065 and +1.352 dB respectively. Both R2 biases ended below 10⁻¹² dB in magnitude. This stress test isolates feedback behavior. The end-to-end comparisons also include scheduling and margin changes.

R2 starts at 0.0625 dB². The second observation replaces that prior with the nonnegative squared CSI increment less both pilot variances, capped at 2.25 dB². Through observation six the step is max(0.15, 1/(t−1)), then 0.15. The cap prevents a single shadow transition from dominating subsequent slots. Constant observations give zero process variance by frame two.

Use `observe_channel(ch,k1)` with arena traces. From delayed CSI the controller subtracts the pilot penalty and 5.1(1−ρ²) dB for precoder aging. The latter is an empirical approximation from synthetic TDL traces. The lower-level `observe` accepts optional rho and pilot_db for callers with their own CSI. With lag variance L = k1 q + c², R2 uses σ² = 0.1² + v + L and gain L/σ². At zero q the residual c² is gated off. The first CRC updates c to 0.82 c plus gain times the posterior shift bounded to ±0.75 dB, then clips to [−18, 3] dB. Static feedback therefore decays. G0 wins within 0.025 natural-log cost units when σ ≤ 0.5 dB.

Both controllers search G0 and IR at 0.50, 0.57, 0.67 and 0.75 rounded to eight data RE. Both consider one-TB I pictures with k = 1 through 4. The truncated bitstream and reconstruction use the matching Base row. `action.k` selects coded stages and `action.cut` selects a split. The roundtrip checks cover all four k and verify byte equality with each corresponding Base packet.

For the mechanism ladder use `mono=True` for A3 or matched A3, then `split_no_rescue=True`, then ordinary PLH with BaseMAP, then the same policy with the separate unlocked completion codec. In the no-rescue arm G0 and IR remain available. A split sends Detail on ACK and stops on NACK. In the forced NACK check this cost 712 RE versus 1,024 with RV2. The audit uses the frozen R1 BaseMAP codec throughout, equal peak grants and zero RE price. Matched-grant selection and the unlocked codec comparison belong to the downstream evaluation.

A1 and A2 subtract 10 log₁₀(1 + mean(err_var)/noise) and the conventional 1.95 dB static or 1.25 + 7.5(1−ρ²) dB fading margin. They use frozen 5% thresholds, ACK +0.5/19 dB, NACK −0.5 dB and bounds [−12, 1]. All 1,800 decisions and offsets matched B2/B3. `A2_FBL` restricts the FBL solver to G0.

## Controller measurements

The [audit](controller_audit_r2.json) separates synthetic PPV feedback from actual LDPC trials with encoded video. Both use rank two, four receive antennas, pilot LMMSE, clean ACKs and one CSI sample of delay. PSNR is the arithmetic mean of displayed RGB8 frame PSNR. A hold repeats the receiver display, initially gray 128. Only DAVIS calibration and synthetic probes informed settings. No held-out clip was used to choose parameters.

At 1,024 RE, mean PSNR on the 20 DAVIS calibration clips increased across all six static SNRs.

| AWGN dB | 0 | 3 | 6 | 9 | 12 | 15 |
|---|---:|---:|---:|---:|---:|---:|
| A3 | 23.364 | 24.938 | 26.109 | 27.397 | 28.273 | 28.974 |
| PLH | 23.246 | 24.927 | 26.022 | 27.334 | 28.272 | 28.983 |

At 9 dB the six grant means were strictly increasing for both arms. All twelve cells had zero holds across 280 frames each. Monotonicity here concerns means across clips.

| Grant RE | 512 | 768 | 1,024 | 1,536 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| A3 | 25.025 | 26.515 | 27.397 | 28.665 | 29.758 | 32.181 |
| PLH | 24.952 | 26.353 | 27.334 | 28.667 | 29.754 | 32.199 |

The paired Xiph comparison uses the original ten 120-frame clips, 1,024 RE and the same R1 air keys. Static 9 dB uses seeds 0–2. Fading uses seed 0. The table reports sample means, without a significance claim. The additional twenty Xiph clips remain untouched by controller measurements.

| Regime | Arm | R1 PSNR | R2 PSNR | Δ dB | R1 holds/clip | R2 holds/clip |
|---|---|---:|---:|---:|---:|---:|
| TDLC_120kmh_8dB | PLH | 26.955 | 27.095 | +0.140 | 4.50 | 1.70 |
| TDLC_120kmh_8dB | A3 | 26.639 | 27.014 | +0.376 | 9.10 | 3.10 |
| StochBlockage_8dB | PLH | 26.000 | 26.585 | +0.585 | 8.00 | 6.00 |
| StochBlockage_8dB | A3 | 25.733 | 26.344 | +0.611 | 11.50 | 7.70 |
| StochBlockage_10dB | PLH | 26.823 | 27.397 | +0.574 | 7.20 | 5.30 |
| StochBlockage_10dB | A3 | 26.576 | 27.208 | +0.632 | 10.10 | 6.40 |
| TDLA_30kmh_8dB | PLH | 28.147 | 28.214 | +0.066 | 1.60 | 2.40 |
| TDLA_30kmh_8dB | A3 | 27.841 | 27.966 | +0.125 | 4.40 | 4.60 |
| AWGN_9dB | PLH | 26.480 | 28.061 | +1.581 | 18.40 | 0.30 |
| AWGN_9dB | A3 | 25.516 | 27.968 | +2.452 | 26.43 | 0.50 |

Both arms improved mean PSNR and reduced holds on TDL-C and both blockage traces. On TDL-A at 30 km/h, higher PSNR came with more holds. At static 9 dB the R2 peak absolute feedback bias was 0.00114 dB. The remaining holds were concentrated in hall_monitor and football. The separate synthetic 9 dB run averaged 0.4 holds per 120 frames over five seeds for each arm.

## Frozen PPV extrapolation

The [point data and metrics](ppv_audit_r2.json) use the original 756+252 offset pair per MCS without refitting. Each of five lengths and thirteen MCSs has separate RV0 and unconditional RV0+RV2 curves. A fixed random TB per pair and MCS goes through TBS quantization, CRC, segmentation, LDPC, rate matching, scrambling, two-layer AWGN, max-log demapping and 24-iteration normalized min-sum. RV2 combines with RV0 for the same payload. Independent pilot trials locate six SNRs targeting 20%, 10%, 6%, 3%, 1.5% and 0.5% BLER. Each scored point uses 400 fresh noise realizations.

| Data RE | Linear MAE | Linear R² | log₁₀ RMSE | Band points |
|---|---:|---:|---:|---:|
| 256+128 | 0.03960 | 0.257 | 0.997 | 87 |
| 384+128 | 0.04832 | −0.900 | 0.814 | 88 |
| 512+256 | 0.02902 | 0.518 | 0.817 | 82 |
| 1,024+512 | 0.03738 | 0.099 | 2.978 | 85 |
| 2,048+680 | 0.05428 | −0.513 | 4.751 | 87 |
| Pooled | 0.04172 | −0.097 | 2.608 | 429 |

Linear scores weight all 780 points equally. R² is 1 − SSE/SST against measured BLER. The log error uses only measured BLER from 1% to 10% inclusive with no clipping. Every curve contributes. Restricting linear scores to the 636 observed points between 0.5% and 20% gives MAE 0.04146 and R² −0.539. The pooled log RMSE is 1.533 for RV0 and 3.351 for combined reception. At 2,048+680 and MCS 7, one combined point measured 5/400 errors against a prediction below 10⁻¹⁶. The fixed offset model is unreliable for absolute outage estimates at unseen lengths. Near 1% only four failures are expected in 400 trials, so individual tail estimates are noisy.

## Slot timing and source commit

At 30 kHz SCS, μ = 1 with normal CP, each 10 ms NR radio frame has 20 slots of 14 symbols, or 0.5 ms per slot. A 30 fps **video** frame spans 33.333 ms or 66⅔ slots. An integer-slot scheduler can alternate 67, 67 and 66 slots over three video frames. See [TS 38.211 §4.3.2](https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/18.02.00_60/ts_138211v180200p.pdf#page=14).

For equal DL/UL numerology, PDSCH ending in slot n maps to feedback in slot n + K₁. K₁ of 1, 2, 3 or 4 gives a nominal slot offset of 0.5, 1, 1.5 or 2 ms. The requested 0.5–2 ms two-stage budget is an idealized arena assumption. K₁ specifies the feedback slot. A full rescue or Detail transmission needs separate scheduling, processing and potentially another ACK. See [TS 38.213 §9.2.3](https://www.etsi.org/deliver/etsi_ts/138200_138299/138213/15.14.00_60/ts_138213v151400p.pdf#page=58) and [TS 38.214 §5.3](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/19.02.00_60/ts_138214v190200p.pdf#page=215).

For an illustrative full-slot schedule, stage 1 occupies n, ACK or NACK arrives in n + K₁, stage 2 occupies n + K₁ + 1, and its ACK arrives in n + 2K₁ + 1. Through the end of that last slot the budget is 2–5 ms. This assumes feasible UL/DL directions, a ready second allocation and sufficient processing time. Additional scheduler or decoding delays extend it. The simulation holds one channel over both branches and charges pilots once. Its `K1_delay` counts 2 ms channel samples (1–3 samples, 2–6 ms CSI age). That channel clock is independent of NR HARQ timing and the video cadence. The trace uses consecutive 2 ms channel samples for consecutive source pictures, so its inter-picture correlation is a modeling assumption.

At video step t the transmitter uses the committed parent from t−1, retains candidate Full and Base states locally and waits for the branch result. A successful Detail commits Full, a Base-only outcome commits Base, and a failed Base uses guarded rollback or refresh. The decision must be available before the reference-dependent work for t+1. Capture and independent preprocessing may overlap. If the deadline is missed, a practical implementation needs a stall, an older mutually known parent or a refresh. The simulator assumes the commit is ready at the next step.

At 30 fps a serial sender has 28.33–31.33 ms left after the illustrative radio exchange, before other overhead. R1's `neural_r1/timing_audit.json` reports 256² source search at 30.87 ms median and 44.20 ms p95, with 15.36 ms median Full decode. Pipelining can hide independent work, but the p95 search alone exceeds a frame interval. These data do not establish real-time end-to-end operation.

## Reproduction

Run from this directory in Bash. Use the supplied environment for read-only R1 imports and local caches. The video audit uses only GPU 3. The raw DAVIS inspection and missing Derf downloads use the specified proxy.

```bash
source env.sh
"$PY" fetch_xiph_r2.py
"$PY" dataset_r2.py
"$PY" inspect_davis.py
"$PY" ppv_multilen_audit.py
"$PY" test_controller_r2.py
"$PY" test_link_r2.py
for split in cal xiph30 extra; do
    "$PY" run_audit.py "$split" 0 1
done
"$PY" report_audit.py
./checksum.sh
```

The scripts reuse complete per-job files in `runtime/`. For a fresh experiment use an empty local runtime directory. `extra` adds the two additional static seeds. The paired report reads the original R1 job logs. The checksum list covers source, reports, manifests and all data paths including symlink targets. Transient caches are excluded.
