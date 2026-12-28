# R21-EXP-P1-PILOT · Phantom continuation

**KILL_STOP at S3.** The 48 voiced pitch transitions had a median of **0 ms** of excess old pitch after repeat concealment. Only **4 of 48** reached 20 ms. The preregistered materiality requirement failed overall and in both directions. S4, S5 and S6 remain **NOT_RUN**. The separately authorized diagnostic below does not change the verdict.

## Sequential evidence

| Gate | Observed | Required | Result |
| --- | --- | --- | --- |
| S1 split decoder | Maximum per-source normalized RMS error 0 at both splits | ≤0.0001 | PASS |
| S1 branch identity | A–D pre-recovery waveform maximum absolute difference 0, all bit comparisons passed | Exact equality | PASS |
| S2 low → high, high → low | 99.67%, 95.18% | ≥90% each | PASS |
| S2 voiced → unvoiced, unvoiced → voiced | 100%, 98.03% | ≥90% each | PASS |
| S2 same-state sham, zero gap | 0 ms, 0 ms median excess | ≤5 ms | PASS |
| S3 median excess, A | 0 ms | ≥20 ms | FAIL |
| S3 transitions with ≥20 ms excess | 4/48 | ≥24/48 | FAIL |
| S3 low → high, high → low medians | 5 ms, 0 ms | ≥10 ms each | FAIL |

The distinction between old pitch and other recovery failures matters here. On pitch transitions, A averaged 5.625 ms raw old pitch and the clean reconstruction averaged 0.3125 ms. The mean excess was 5.3125 ms. **15.68%** of A windows were invalid or unvoiced, compared with **2.41%** on clean audio. A zero median old-pitch count therefore does not establish transparent recovery.

## Measurement and controls

The offline frozen EnCodec 24 kHz model ran in evaluation mode on the single mapped A800 at cuda:0 with deterministic algorithms, FP32 and TF32 disabled. Four 10-bit quantizers at 75 Hz give 3.0 kbps. The reference is uninterrupted codec reconstruction. Each clip has 90 frames, with a transition at frame 45. Gaps [43,48) and [41,50) repeat frames 42 and 40 respectively. The recovery window starts at sample 15,360 or 16,000 and spans exactly 4,800 samples.

The split preserves the concealed layer-0 output and the residual LSTM prefix. A carries concealment state, B freezes state before the gap, C resets both tensors to zero, and D injects only the uninterrupted hidden and cell states. Each state tensor has shape (2,64,512) in S1. The four branches share the very same suffix input and preceding convolutional history. The oracle has no deployment role.

Seed 20260621 generated 24 transitions per pitch direction and 8 per voicing direction. The tilted pulse trains use three resonant spectral peaks, randomized phase and level, and a common phase at the transition. Noise uses a 2–7 kHz Butterworth bandpass. Both segments have matching RMS. The same-state sham extends the target sound through the whole clip. Zero-gap controls split an uninterrupted reconstruction at each paired recovery index. The control CSV gap field indexes the paired schedule, including for the zero-gap control.

The independent CPU evaluator uses 19 overlapping 480-sample windows at 240-sample stride. YIN uses overlap-normalized differences and cumulative mean normalization, integer lags 63–320, the first qualifying trough below 0.25 and an RMS floor of 0.0001. A separate sanity check recovered 110, 145, 220 and 290 Hz tones within 1 Hz and rejected silence and broadband noise. A voiced event requires ±20% pitch agreement. A nonsilent unvoiced window can match a defined unvoiced event. Silent and out-of-class windows are invalid. The CSV label strings encode old (O), new (N) and invalid (X). Unvoiced and invalid fractions are also logged separately and may overlap.

Raw persistence is 10 ms per old window. T is raw persistence minus the matched clean count in milliseconds, with no clipping. L is the sum of squared sample errors divided by the clean energy plus 1e-12. Both gaps receive equal weight within each independent source before computing statistics. All error aggregates below are arithmetic means of these normalized source errors.

## DIAGNOSTIC_ONLY

The S3 decision was recorded before the diagnostic began. The diagnostic reused the existing synthetic A and clean records and completed the remaining arms. All speech records are diagnostic. No later gate was scored.

| Arm | Synthetic 64 median T (ms) | Mean T (ms) | Mean L | Speech 32 median T (ms) | Mean T (ms) | Mean L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 7.031 | 0.321979 | 0 | 4.219 | 10.150606 |
| B | 5 | 9.922 | 0.309893 | 0 | 4.688 | 10.764732 |
| C | 0 | 2.500 | 0.328721 | 0 | 3.906 | 7.126585 |
| D | 0 | 2.344 | 0.056971 | 0 | 2.812 | 7.987619 |
| ZeroFill | 0 | 5.234 | 0.392059 | 17.5 | 15.625 | 4.922899 |
| LinearFade | 0 | 4.062 | 0.344730 | 12.5 | 10.938 | 3.020803 |
| Replay2Pre | 0 | 4.375 | 0.270376 | 2.5 | 4.531 | 11.181791 |
| Replay4Pre | 0 | 6.250 | 0.288527 | 0 | 4.219 | 10.928632 |
| Replay2Post | 0 | 3.438 | 0.337876 | 0 | 4.219 | 9.560159 |
| Replay4Post | 0 | 3.906 | 0.317500 | 0 | 2.969 | 9.783214 |
| Clean | 0 | 0.000 | 0.000000 | 0 | 0.000 | 0.000000 |

ZeroFill and LinearFade change the gap latents. The fade scales the last valid latent down by 1/g per erased frame through zero. Pre replay warms a zero-state LSTM with the last 2 or 4 valid pre-gap layer-0 inputs. Post replay buffers the first 2 or 4 valid recovery inputs, warms from zero, reruns the suffix and linearly crossfades from A over the buffered interval. This adds 26.7 or 53.3 ms of lookahead.

### What the state intervention explains

| Group | A mean L | A − D | State-sensitive share | D residual | Residual share |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 64 synthetic | 0.321979 | 0.265007 | 82.31% | 0.056971 | 17.69% |
| Pitch 48 | 0.130320 | 0.103536 | 79.45% | 0.026785 | 20.55% |
| Voicing 16 | 0.896955 | 0.749423 | 83.55% | 0.147532 | 16.45% |
| Speech 32 | 10.150606 | 2.162987 | 21.31% | 7.987619 | 78.69% |

A − D measures the change in normalized error from replacing the recurrent state alone. D − Clean is the residual with concealed convolutional history, including its downstream interactions with the LSTM. An exact additive decomposition of the measured error differences is possible. A unique mechanistic allocation to convolution alone is not identifiable from these interventions. On pitch transitions, D lowered the mean T to 0.417 ms and invalid windows to 4.44%, while both A and D had median T of 0 ms.

| Source group | Recovery frames | A contribution to L | A − D | D residual |
| --- | --- | ---: | ---: | ---: |
| Synthetic | 0–6 | 0.185524 | 0.139307 | 0.046217 |
| Synthetic | 7–14 | 0.136455 | 0.125701 | 0.010755 |
| Speech | 0–6 | 10.141871 | 2.159457 | 7.982414 |
| Speech | 7–14 | 0.008735 | 0.003530 | 0.005205 |

The seven-frame marker is 93.33 ms. It describes the first convolution's kernel span. It does not guarantee a sharp cutoff for the entire decoder. The decay CSV gives per-gap and per-arm frame error normalized by that frame's clean energy (L_k) and by the full 200 ms clean energy (L_contribution). The latter sums to the reported whole-window L. Each pitch window contributes once, in the frame containing its center. The companion frame split CSV gives A − D and the D residual at every frame for both error measures and T.

### Speech scope and sensitivity

The 32 distinct speakers passed the manifest exclusion check. Audio hashes were verified before decoding and 16 kHz audio was resampled by 3/2. Candidate boundaries were ranked on clean audio at 75 Hz using voicing change or absolute log2 pitch contrast plus 0.15 times absolute log2 energy-amplitude contrast. Local label stability and a minimum signal level screened candidates. The highest-ranked candidate passing the no-loss codec label checks was fixed per speaker before speech erasures. This yielded 23 unvoiced-to-voiced, 8 voiced-to-unvoiced and 1 low-to-high event. The sample offers little evidence for natural pitch switches specifically.

Speech mean L is sensitive to low clean energy. One speaker contributed 62.7% of summed A error. Median speaker L was 0.10725 for A and 0.09516 for D. LinearFade had a lower mean L than D and a higher median L of 0.19041. No sources were removed or reweighted. These descriptive comparisons cannot establish transfer or select a policy.

## Budget and audit

Timing began before model loading. The first attempt reached S2 and hit a duplicate CSV keyword for the synthetic phase angle before any S2 result. The retry renamed that field and deducted the original charges from the stage and total caps. Both attempts are included. Runtime imports and offline reporting are outside the model timer.

| Phase | Wall seconds | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: | ---: |
| Initial S1 | 4.404 | 1122.6 | 1380 |
| Initial S2 logging error | 0.237 | 1052.9 | 1380 |
| S1 | 4.319 | 1122.6 | 1380 |
| S2 | 0.612 | 1085.8 | 1380 |
| S3 | 0.221 | 1082.2 | 1380 |
| DIAGNOSTIC_ONLY | 4.232 | 1214.6 | 1386 |

Cumulative charged wall time including interphase overhead was **14.043 s (0.2341 A800 GPU-min)** against 900 s. The S3 stop was recorded at 9.796 s. The diagnostic stayed within its separate 30 s cap. Memory values use PyTorch allocator peaks.

The offline audit in `verify_pilot.py` checked script hashes, charges, paired source coverage, labels, S1–S3 decisions, aggregate errors and the additive decay profiles. It verified 1,408 synthetic records, 704 speech records, 256 controls and 660 decay records. The original failed-attempt script and receipt are retained as `attempt1_error.py` and `attempt1_error.json`. The current runner protects the existing charge log from another launch. No confirmation audio was used.
