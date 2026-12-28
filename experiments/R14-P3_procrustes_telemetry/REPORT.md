# R14-P3 · Blind-7 · Phase-4 prospective DEV screen

**KILL. Five of eight mandatory gates failed.** At the same 4,096-bit budget, DescFree-RS83 attained 0.039526 primary waveform MSE against 0.412658 for IN. The proposed decoder had **10.44 times the primary error** and **4.36 times the unconditional error** of that codec. All six participants favored the descriptor-free codec. The projection itself was numerically correct and met the decoding deadline.

## What failed

1. **The observed inside-loop advantage is uncertain.** IN improved primary waveform MSE by 13.28% against the strongest outside-loop decoder, OUT-efficient. Four of six people improved. Participants 11 and 21 lost 21.23% and 9.87% respectively. Dropping any one participant preserved a positive point estimate, but the participant bootstrap also permits repeated draws of both adverse subjects. Its 95% lower bound was −1.85%. G2 requires a strictly positive lower bound.
2. **Temporal fidelity got worse for every participant.** IN increased first-difference error by 27.33% relative to OUT-efficient. Ordinary OUT had even lower first-difference MSE, 0.141808. SOFT beat IN on both primary measures. These outcomes are consistent with the freedom to change temporal directions while keeping mean and covariance fixed. They cannot establish which frequencies the projection altered or whether arbitrary null-space completion caused the temporal losses.
3. **Paying for a descriptor displaced useful waveform protection.** In all 182 primary masks (33.003223% of the mixture), at least three packets arrive. RS83 therefore recovers every one of its 186 waveform bytes. Its primary error stays near 0.0395 from three through five erasures, while IN rises from 0.3505 to 0.5572. The full RS83 network also receives the survivor flags, explaining why identical recovered coefficients need not produce identical outputs. The descriptor-bearing code recovers its statistics but loses unique recovery of the 288-byte waveform. Even UEP, which keeps this weaker waveform code, reached 0.147934 by protecting low frequencies instead. RS86 also beat IN. The conclusion survives the contiguous-burst restriction.
4. **The neural reconstruction itself is a limitation.** At 0–2 losses the waveform is completely decoded, yet IN's MSE is 0.120574 versus 0.026920 for POCS with the same payload. The residual network can overwrite received coefficients. Under primary losses, Gaussian conditional completion followed by one projection attained 0.205328. Thus a large part of the observed shortfall remains even against conventional descriptor-bearing receivers. It cannot be attributed solely to the 42-byte allocation.
5. **The optimization evidence is adverse.** Average training losses in the last 100 updates exceeded those in the first 100 for all four projected neural arms. Straight-through gradients ignore the local derivative of the projection and may be a poor optimization proxy. The fixed-budget result is decisive for this screen. The experiment leaves convergence, alternative gradient rules and the best attainable accuracy of either architecture unresolved. No post-DEV retraining or configuration changes were made.

## Gates

| Gate | Required | Observed | Result |
| --- | ---: | ---: | ---: |
| G1 Projection | <1e−10 and <1e−4 | 2.59e-15 FP64, 1.91e-06 deployment | PASS |
| G2 Waveform | ≥3%, lower bound >0 | +13.284% vs OUT-efficient [-1.852, +21.971] | **FAIL** |
| G3 First differences | ≥2%, lower bound >0 | -27.330% vs OUT-efficient [-49.517, -15.693] | **FAIL** |
| G4 Descriptor cost | ≥2%, lower bound >0 | -944.019% vs DescFree-RS83 [-1074.827, -858.281] | **FAIL** |
| G5 Full mixture | ≥−1% | -336.383% vs DescFree-RS83 [-376.672, -305.236] | **FAIL** |
| G6 Joint wins | ≥5/6 | 0/6 | **FAIL** |
| G7 Deadline | IN p99 ≤20 ms | 3.246 ms | PASS |
| G8 Parity and budget | ±5%, ≤45 GPU-min, ≤25 CPU-min, firewall | -2.32% median, 12.564 GPU-min, 12.189 CPU-min, 0 prohibited reads | PASS |

Brackets show 95% paired participant-bootstrap intervals in percentage points. G5 uses the point estimate.

## Reconstruction risk

| Arm | Primary MSE | Primary Δ MSE | Full MSE | Burst MSE | 0–2 MSE | 6–8 MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IN | 0.412658 | 0.302043 | 0.233680 | 0.449487 | 0.120574 | 1.047856 |
| OUT | 0.480513 | 0.141808 | 0.283652 | 0.545699 | 0.162874 | 1.047856 |
| OUT-efficient | 0.475871 | 0.237213 | 0.272849 | 0.526497 | 0.148654 | 1.047856 |
| SOFT | 0.402895 | 0.273980 | 0.224251 | 0.440601 | 0.111054 | 1.047856 |
| DescFree-UEP | 0.147934 | 0.049241 | 0.077222 | 0.154745 | 0.021567 | 0.795761 |
| DescFree-RS86 | 0.353398 | 0.054219 | 0.147614 | 0.412410 | 0.028269 | 0.696551 |
| DescFree-RS83 | 0.039526 | 0.028261 | 0.053549 | 0.039525 | 0.039539 | 0.817315 |
| POCS | 0.280194 | 0.077296 | 0.128905 | 0.330896 | 0.026920 | 1.047856 |
| MMSE | 0.205328 | 0.066203 | 0.106400 | 0.240863 | 0.030299 | 1.047856 |
| KLT | 0.291648 | 0.069603 | 0.131155 | 0.342225 | 0.024573 | 1.047856 |

Δ MSE is the mean squared error of first differences. Burst MSE conditions on contiguous losses.

### Waveform MSE by loss count

| Losses | Mixture mass | IN | OUT | OUT-efficient | DescFree-UEP | DescFree-RS86 | DescFree-RS83 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 18.2459% | 0.120574 | 0.162874 | 0.148654 | 0.021415 | 0.026317 | 0.039578 |
| 1 | 24.6395% | 0.120574 | 0.162874 | 0.148654 | 0.021542 | 0.027888 | 0.039535 |
| 2 | 22.3095% | 0.120574 | 0.162874 | 0.148654 | 0.021719 | 0.030286 | 0.039510 |
| 3 | 17.3134% | 0.350488 | 0.389195 | 0.402627 | 0.125727 | 0.284546 | 0.039507 |
| 4 | 10.7784% | 0.446674 | 0.524330 | 0.516266 | 0.161102 | 0.390230 | 0.039529 |
| 5 | 4.9114% | 0.557167 | 0.706261 | 0.645419 | 0.197317 | 0.515275 | 0.039585 |
| 6 | 1.5052% | 1.047856 | 1.047856 | 1.047856 | 0.771782 | 0.664686 | 0.794982 |
| 7 | 0.2744% | 1.047856 | 1.047856 | 1.047856 | 0.906773 | 0.842474 | 0.921045 |
| 8 | 0.0224% | 1.047856 | 1.047856 | 1.047856 | 1.047803 | 1.051031 | 1.047884 |

## Participant effects

The first three numeric columns give primary waveform MSE. G2–G5 give percentage gains in gate order. Negative values favor the comparator.

| Subject | IN | OUT-efficient | DescFree-RS83 | G2 % | G3 % | G4 % | G5 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.603864 | 0.817779 | 0.066473 | +26.158 | -12.413 | -808.430 | -295.224 |
| 11 | 0.291501 | 0.240460 | 0.021368 | -21.226 | -99.404 | -1264.168 | -427.242 |
| 21 | 0.265478 | 0.241623 | 0.027042 | -9.873 | -42.969 | -881.730 | -282.893 |
| 22 | 0.374752 | 0.502580 | 0.037021 | +25.434 | -13.349 | -912.279 | -322.440 |
| 29 | 0.422179 | 0.453722 | 0.035091 | +6.952 | -16.518 | -1103.101 | -390.382 |
| 30 | 0.518176 | 0.599064 | 0.050160 | +13.502 | -33.303 | -933.038 | -349.968 |

### Leave one participant out

Each row drops the named participant and recomputes ratios of equal-weight means on the other five.

| Omitted | IN | OUT-efficient | DescFree-RS83 | G2 % | G3 % | G4 % | G5 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.374417 | 0.407490 | 0.034136 | +8.116 | -33.027 | -996.826 | -351.323 |
| 11 | 0.436890 | 0.522954 | 0.043157 | +16.457 | -21.094 | -912.316 | -326.560 |
| 21 | 0.442094 | 0.522721 | 0.042023 | +15.424 | -25.800 | -952.036 | -343.926 |
| 22 | 0.420239 | 0.470530 | 0.040027 | +10.688 | -30.070 | -949.891 | -339.013 |
| 29 | 0.410754 | 0.480301 | 0.040413 | +14.480 | -29.735 | -916.393 | -326.760 |
| 30 | 0.391555 | 0.451233 | 0.037399 | +13.226 | -25.752 | -946.965 | -332.931 |

## Optimization and seed sensitivity

Each of the first three columns gives primary DEV waveform MSE for one fit. The last two give the average training loss across seeds in the first and last 100 updates. The training target varies by codec and those losses are only comparable within a row.

| Arm | 14 | 114 | 1014 | First 100 | Last 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| IN | 0.422913 | 0.414831 | 0.400231 | 0.271220 | 0.281460 |
| OUT | 0.482781 | 0.524171 | 0.434587 | 0.229682 | 0.260460 |
| OUT-efficient | 0.475804 | 0.515285 | 0.436525 | 0.224924 | 0.259772 |
| SOFT | 0.414947 | 0.401677 | 0.392062 | 0.269745 | 0.274583 |
| DescFree-UEP | 0.148337 | 0.147819 | 0.147645 | 0.119599 | 0.110016 |
| DescFree-RS86 | 0.355296 | 0.353152 | 0.351744 | 0.297527 | 0.241272 |
| DescFree-RS83 | 0.039712 | 0.039402 | 0.039464 | 0.047397 | 0.040764 |

## Numerical checks

| Rank | Max completed error | Median truncated error | Median truncated, rotated probe |
| --- | ---: | ---: | ---: |
| 0 | 9.489e-16 | 1 | 1 |
| 1 | 1.278e-15 | 0.5642 | 0.9019 |
| 2 | 1.605e-15 | 0.3073 | 0.737 |
| 3 | 2.261e-15 | 0.1373 | 0.5736 |
| 4 | 2.558e-15 | 0.06809 | 0.4126 |
| 5 | 2.487e-15 | 0.0305 | 0.237 |
| 6 | 2.594e-15 | 6.985e-16 | 6.682e-16 |

The primary FP64 test kept the first k non-DC columns of each of 384 real DEV windows. For the additional check, seeded orthogonal frames rotate real coefficient columns in the SVD input, decoupling their direction from the target factor. Rank truncation can discard little or substantial energy depending on this alignment. Full rank loses none. The supplemental test covered all 27 combinations of factor width 1–6 and input rank 0 through width. Its worst relative Gram error was 2.269e-15 and maximum absolute deviation from the nuclear-norm optimum was 4.974e-14. Repeated projection of the same inputs reproduced the outputs.

Deployment errors below are maxima over recovered windows, masks and seeds versus the **decoded** covariance after synthesizing and recentering the time signal.

| Arm | 0 lost | 1 lost | 2 lost | 3 lost | 4 lost | 5 lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IN | 1.34e-06 | 1.34e-06 | 1.34e-06 | 1.64e-06 | 1.68e-06 | 1.75e-06 |
| OUT | 1.39e-06 | 1.39e-06 | 1.39e-06 | 1.87e-06 | 1.72e-06 | 1.72e-06 |
| OUT-efficient | 1.77e-06 | 1.77e-06 | 1.77e-06 | 1.65e-06 | 1.88e-06 | 1.91e-06 |
| SOFT | 1.14e-06 | 1.14e-06 | 1.14e-06 | 1.61e-06 | 1.61e-06 | 1.78e-06 |
| POCS | 2.87e-15 | 2.87e-15 | 2.87e-15 | 3.85e-15 | 3.85e-15 | 3.62e-15 |
| MMSE | 3.01e-15 | 3.01e-15 | 3.01e-15 | 3.88e-15 | 4.53e-15 | 4.53e-15 |
| KLT | 3.36e-15 | 3.36e-15 | 3.36e-15 | 4.15e-15 | 4.15e-15 | 4.15e-15 |

## Latency

| Arm | Updates | Median ms | p99 ms | Primary median ms | Primary p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| IN | 3 | 2.262 | 3.246 | 2.267 | 3.276 |
| OUT | 3 | 2.096 | 3.119 | 2.101 | 3.147 |
| OUT-efficient | 10 | 2.209 | 3.214 | 2.215 | 3.291 |
| SOFT | 3 | 2.098 | 3.016 | 2.104 | 3.016 |
| DescFree-UEP | 3 | 1.072 | 1.558 | 1.075 | 1.553 |
| DescFree-RS86 | 3 | 1.036 | 1.502 | 1.037 | 1.513 |
| DescFree-RS83 | 3 | 1.020 | 1.479 | 1.029 | 1.482 |
| POCS | 0 | 0.679 | 1.103 | 0.680 | 1.106 |
| MMSE | 0 | 0.469 | 0.755 | 0.470 | 0.746 |
| KLT | 0 | 0.358 | 0.552 | 0.361 | 0.551 |

Final timing used the seed-14 models individually, 96 warmups and four shuffled passes over all 256 masks per arm, with randomized arm order within a mask. Batch size was one. The clock starts with surviving packets in host memory and stops after waveform synthesis and CUDA synchronization. The path includes header parsing, GF recovery, CPU FP64 SVD, host/device transfers, GPU FP32 convolution and inverse DCT. No network transit or encoder time is charged. All-mask timing samples masks uniformly. G8 compares warmed median latency and G7 uses the IN all-mask p99. Both primary-only percentiles and all-arm p99 values are shown for sensitivity to load. Pilot timing on CAL selected 10 updates for OUT-efficient by median proximity. The final timings use the frozen choice.

GPU 0 was a shared NVIDIA A800-SXM4-80GB. No device settings changed. Full-process screening through aggregation took 771.328 s wall and 731.351 s process CPU. GPU time is the elapsed interval from device initialization through the synchronized final profile, 753.813 s, including intervening host work. This counts occupied time conservatively. The separate CPU preflight, independent audit and unrelated repository regressions are outside that process timer.

## How the screen was run

### Cohort and evaluation unit

The only signal source was UCI HAR DEV21 via the Round 7 manifest. All six SHA-256 checks passed. The three total acceleration axes precede the three body gyroscope axes. Each window contains 128 samples at 50 Hz. The training set included all 4,249 windows of subjects 1, 3, 5, 6, 14, 15, 16, 17, 23, 25, 26 and 27. Channel means and population standard deviations, the KLT, the Wiener prior and the missing-descriptor prior use training data only. The manifest, fold assignments and input dimensions were checked before fitting.

For calibration and prospective DEV, a run continued only across adjacent source rows of the same participant and label with **all 384 overlapping values exactly equal**. The implementation took every other row from each run and rounded equally spaced indices including both ends of each participant's eligible list. A final pairwise check rejected any selected adjacent rows with a matching half-window, including across activity changes. The full source row lists are in `calibration.json` and the scored rows in `per_window_primary.csv`.

| Split | Subject | Verified links | Same-label breaks | Eligible | Used |
|---|---:|---:|---:|---:|---:|
| CAL | 7 | 280 | 16 | 159 | 64 |
| CAL | 19 | 332 | 12 | 189 | 64 |
| CAL | 28 | 353 | 15 | 198 | 64 |
| DEV | 8 | 252 | 17 | 147 | 64 |
| DEV | 11 | 287 | 17 | 164 | 64 |
| DEV | 21 | 380 | 12 | 211 | 64 |
| DEV | 22 | 293 | 14 | 168 | 64 |
| DEV | 29 | 315 | 17 | 177 | 64 |
| DEV | 30 | 355 | 14 | 198 | 64 |

### Transmission and calibration

Each 2.56 s block costs 8 × 64 B, or 4,096 bits at 1,600 bit/s. Two bytes identify the format version and packet position. The experiment fixes the codec at both endpoints and assumes a block boundary. Only surviving datagrams reach the receiver. GF(256) uses polynomial 0x11d and a systematic Vandermonde generator at points 1 through 8. All 56 and 28 minimum-size generator submatrices passed inversion checks. A four-window CAL packet test also exercised all 256 masks for every selected codec.

* The descriptor carries six means and 21 row-major lower-triangle entries. A diagonal ridge of 1e−9 won the CAL mean relative covariance-error search over 1e−9, 1e−7 and 1e−5. Each field uses linear 12-bit quantization between its CAL extrema with clipping and nearest-even rounding. The last 12 bits are reserved zeros checked on recovery. Every packet contains 14 B from this RS(8,3) stream and 48 B from the RS(8,6) stream carrying the first 48 non-DC DCT coefficients per channel.
* Waveform bytes use signed codes −127 through 127 offset by 128. The encoder clips each coefficient at its CAL maximum absolute value, applies normalized asinh companding and rounds to nearest even. Parameter 8 won over 0, 2 and 32 for all selected transforms. CAL scoring averaged primary and unconditional mixture MSE under zero-fill reconstruction with terminal projection where applicable. This is a finite proxy search before fitting the neural networks. It compares both cyclic interleaver directions, identity and training KLT where allowed, and uniform versus energy-ranked frequency allocation for the descriptor-free alternatives. Descriptor arms keep the prescribed 48 × 6 allocation. The exact scales, indices, bases, generators and candidate scores are in `calibration.json`.
* UEP protects the six DC and first 36 AC bytes with RS(8,3), and 288 additional waveform bytes with RS(8,6). RS86 and RS83 use all 62 payload bytes per packet at their respective rates, carrying 372 and 186 waveform bytes including DC. All three chose energy-ranked allocation after the required low band. UEP and RS86 chose the original channel basis. RS83 chose KLT. Free codecs put DC in the final network slot and omit AC index 127. All payload positions carry coded waveform bytes.
* On partial recovery, all receivers obtain the systematic observations and the surviving generator rows with their byte-valued right-hand sides. Neural inputs encode parity bytes and row availability in unused frequency slots. The classical estimators use the uniquely known real coefficients and leave the underdetermined finite-field equations unused. Equal access does not establish efficient exploitation of those equations. At 6–8 losses, every descriptor arm returns the same training mean trajectory, even if some waveform bytes remain.

### Reconstruction and optimization

In the orthonormal non-DC DCT basis, let A = LᵀZ/√128. The thin FP64 SVD supplies the nonzero singular subspaces. With tolerance 127 times FP64 machine epsilon times the largest singular value, missing left and right directions are filled separately by projecting the least-represented canonical axis twice, breaking ties by the first index. The returned coordinates √128 LUVᵀ have the specified population Gram matrix because U and V have orthonormal columns. The transmitted means are restored after inverse DCT. The completion rule uses no clean target. A matched covariance alone leaves temporal order and phase ambiguous.

The kernel-3, same-padded 51 → 32 → 32 → 6 network has SiLU hidden activations, 8,614 parameters and 1,085,088 convolution MACs per update. Three tied updates cost 3,255,264 MACs and ten cost 10,850,880. These counts exclude SVD, feature construction, transforms and FEC. The 51 channels contain the state, received values, availability, spectral features and 27 conditioning values. Free models use survivor flags and zero padding in place of descriptor fields. IN, OUT and SOFT perform three intermediate SVDs plus a terminal SVD. All compute exact and soft intermediate candidates. IN feeds back the exact candidate, OUT preserves the unconstrained residual state, and SOFT feeds back the shrinkage candidate. The next update can use the soft feature with singular weights σ/(σ+0.01). OUT-efficient uses only the final SVD. Gradients pass through the spectral maps as the identity in all arms.

Each neural arm starts independently at seeds 14, 114 and 1014. All receive the same sampled row and mask schedule within a seed, 1,000 AdamW steps of 64 examples, cosine learning rate 0.001 to 0.0001 and gradient norm clipping at 1. The training law averages the primary and full mixtures equally. Training minimizes coefficient MSE on the modeled coordinates. The descriptor prior has no trainable gradient when unavailable. All fits ran for the full budget without early stopping or DEV tuning. POCS alternates five consistency corrections and exact projections before a final projection. MMSE uses the empirical joint 762-dimensional training covariance with 1e−7 observation ridge and Gaussian conditioning on known coefficients. KLT uses the eigenvectors of mean training within-window covariance, zero fills missing transform coordinates and projects after inverse rotation.

### Estimation

Each arm saw all 384 × 256 = 98,304 window-mask pairs per fit. The two losses average squared normalized sample error and squared error of adjacent first differences over 128 and 127 time points respectively. Neural losses are averaged across seeds **before** mask weighting and participant aggregation. This scores a typical individual fit and avoids projecting or scoring an ensemble waveform. For each mask with e losses, its weight is the mean of pᵉ(1−p)⁸⁻ᵉ at p = 0.10, 0.25 and 0.40. Regimes renormalize those per-mask weights. Bursts are the 15 nonwrapping contiguous patterns of lengths three to five.

Gains are 100 × (1 − mean IN loss / mean comparator loss) with equal participant weights. Positive favors IN. The primary waveform winner among OUT arms also defines the temporal comparison. The descriptor-free winner is chosen separately for primary and full risk. Comparators stay fixed in each of 10,000 paired six-participant resamples (NumPy PCG64 seed 14003) and each leave-one-out calculation. Intervals are percentile 95% intervals conditional on those comparisons. G6 counts the intersection of the two positive waveform effects. Six clusters give limited precision and the intervals do not adjust for comparator selection.

## Audit and reproducibility

Run from this experiment directory with the registered frozen environment. The first command runs the entire screen, overwriting its output tables and logs. Timing and the CAL-selected update count depend on machine load. The second verifies the saved results and repeats the additional geometry checks. Omitting `--geometry` verifies the result tables without reopening signal data.

```bash
export CUDA_VISIBLE_DEVICES=0
PYTHON=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$PYTHON" -B -u run_r14_p3.py > screening.log 2>&1
"$PYTHON" -B check_r14_p3.py --geometry
```

The independent audit reconciled 3,840 primary arm-window rows, 2,560 arm-mask rows, 1,020 participant-regime rows and 170 aggregate rows. It recomputed the bootstrap via participant multiplicities and LOSO via subtraction of participant totals. All eight gate decisions agreed. The main script's SHA-256 and environment versions are in `summary_metrics.json`. The preflight used 4.28 CPU seconds and the additional audit including geometry used 4.01 CPU seconds. Including these yields about 12.33 CPU-minutes for screening and validation.

Both scripts install a Python audit hook before scientific imports and guard metadata calls, including stat. Input paths are checked against the designated training directory and the explicit filenames. The prohibited-read count records the successful guarded path, without an independent kernel-level file trace. During the separate repository test collection a metadata request outside the permitted set was rejected before stat. The retry restricted discovery to the requested test suites. No protected data were accessed.

Repository checks are separate from the experimental gates. `tools/verify_repository.py` stopped on the absent sparse-checkout file `demos/pelican_bicycle_svg_animation.html`. `tools/run_cpu_checks.py` reported 247 passed, 1 skipped, 10 failed and 6 errors. Failures include missing historical result tables and an existing publication-manifest mismatch for `.gitignore`. Those unrelated artifacts were left unchanged. No protected files, raw datasets, weights or environments belong to this delivery.
