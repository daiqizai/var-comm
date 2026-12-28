# R21-AUDIT — Independent adversarial audit

**Experiment:** `R21-EXP-P1-PILOT`  
**Disposition:** **UPHOLD KILL_STOP at S3**  
**Numerical reproducibility:** PASS  
**GPU forensic diagnostic:** COMPLETED  
**Locked confirmation access:** `0/18`  
**Disk writes:** `0`  
**Git commands:** `0`

The pilot's primary negative result survives independent numerical replay and real-weight reproduction. The forensic diagnostic also identifies a substantially different phenomenon underlying the apparently persistent waveform error.

**The synthetic error plateau is overwhelmingly driven by eight voiced-to-unvoiced noise transitions.** Their recovered noise waveforms become nearly decorrelated from the uninterrupted reconstruction. A single phase or lag adjustment cannot repair this discrepancy. The 48 actual pitch transitions exhibit considerably smaller, decaying late errors.

The recurrent-state intervention has a genuine measurable effect on waveform reconstruction. The evidence does not establish material phantom continuation of the previous pitch.

---

## 1. Executive findings

| Audit item | Result |
|---|---|
| CSV-to-JSON numerical replay | **PASS — `max_abs_diff = 0.0`** |
| Numeric summary fields compared | 432 |
| Synthetic records verified | 1,408 |
| Speech records verified | 704 |
| Decay records verified | 660 |
| Unlocked development speakers | 32/32 distinct |
| Overlap with excluded speakers | 0/16 |
| Audio SHA-256 verification | 32/32 PASS |
| Runner, manifest, model and configuration hashes | PASS |
| Original cumulative GPU charge | 14.04303542431444 s |
| Synthetic GPU reconstruction discrepancy | **0.0** |
| Speech GPU reconstruction discrepancy | **0.0** |
| Original FP32 evaluator label discrepancies | 0 |
| Independent audit GPU charge | **6.790856882929802 s** |
| S1 | PASS |
| S2 | PASS |
| S3 | **FAIL** |
| S4, S5, S6 | NOT_RUN |
| Final adjudication | **UPHOLD KILL_STOP** |

No gate-changing implementation defect was found.

There are two qualifications to the original report. Its speech results are extremely sensitive to low-energy denominators, and its post-S3 diagnostic requires separate authorization under a literal reading of `R21-REV`.

---

## 2. Exact numerical replay

### 2.1 Independent reconstruction methodology

I used the specified frozen Python 3.10 interpreter and `py_overlay_r19`, with inline execution and filesystem write restrictions.

The replay independently reconstructed the measurements as follows.

- Checked complete source × arm × gap coverage and uniqueness.
- Reconstructed raw persistence from the count of `O` labels.
- Reconstructed clean persistence from corresponding clean labels.
- Recomputed signed excess persistence without clipping.
- Checked correct and invalid fractions against the 19 recorded labels.
- Averaged the two gap lengths within each source before computing group statistics.
- Recomputed all four diagnostic populations and all 11 arms.
- Checked the additive decay contributions against source-level waveform errors.

The three named CSVs do not contain the separate sham and zero-gap control records. I independently reconstructed these controls during the real-weight diagnostic.

### 2.2 Exact discrepancies

| Comparison | Maximum absolute discrepancy |
|---|---:|
| S2 clean-correct fractions | **0.0** |
| S3 median, count and directional medians | **0.0** |
| Diagnostic summary statistics, all groups and arms | **0.0** |
| Speech direction counts | **0.0** |
| Combined 432 numerical JSON fields | **0.0** |
| Decay persistence and invalid fractions reconstructed from labels | **0.0** |
| Synthetic additive decay closure | 5.551115123125783e−17 |
| Speech additive decay closure | 1.0658141036401503e−14 |

The decay closure differences are floating-point summation effects.

`median_L` is absent from the JSON arm summaries. I independently calculated it from the per-source records and verified the rounded speech medians reported in the Markdown.

**Exact CSV-to-summary `max_abs_diff = 0.0`.**

---

## 3. Sequential gate adjudication

### S1 — Instrumentation

**PASS.**

The independently executed frozen model reproduced both registered split configurations exactly.

| Check | Five-frame gap | Nine-frame gap |
|---|---:|---:|
| Uninterrupted split reconstruction NRMSE | 0.0 | 0.0 |
| Pre-recovery A–D waveform identity | Exact | Exact |
| Clean donor prefix versus full clean convolution prefix | Exact | Exact |
| Maximum donor convolution prefix difference | 0.0 | 0.0 |

The decoder exposes both hidden and cell states for both LSTM layers. The A–D branches retain the shared concealed convolutional history and common recovered suffix.

The donor intervention is appropriately isolated for diagnostic use.

### S2 — Evaluator validity

**PASS.**

| Direction | Correct windows | Replayed accuracy | Required |
|---|---:|---:|---:|
| Low → high | 909/912 | 99.671053% | ≥90% |
| High → low | 868/912 | 95.175439% | ≥90% |
| Voiced → unvoiced | 304/304 | 100.000000% | ≥90% |
| Unvoiced → voiced | 298/304 | 98.026316% | ≥90% |

Independent control reconstruction yielded:

- Same-state sham median excess of **0 ms**.
- Zero-gap median excess of **0 ms**.

The CPU pitch-detector sanity check returned 110.092, 144.578, 220.184 and 289.157 Hz for the four reference tones. Silence and broadband noise were rejected.

An independent double-precision implementation agreed with every synthetic label. Three speech labels differed at an exact floating-point decision boundary, discussed in Section 9. The original FP32 implementation reproduced all labels exactly.

### S3 — Material phenomenon

**FAIL on every required criterion.**

| Criterion | Independently observed | Required |
|---|---:|---:|
| Median excess old pitch | **0 ms** | ≥20 ms |
| Transitions reaching 20 ms | **4/48** | ≥24/48 |
| Low → high median | **5 ms** | ≥10 ms |
| High → low median | **0 ms** | ≥10 ms |

The full distribution after averaging gaps within source is:

| Excess persistence | Independent sources |
|---:|---:|
| 0 ms | 27 |
| 5 ms | 11 |
| 10 ms | 4 |
| 15 ms | 2 |
| 20 ms | 1 |
| 35 ms | 2 |
| 40 ms | 1 |

Additional measurements:

- Mean A raw persistence is 5.625 ms.
- Mean clean persistence is 0.3125 ms.
- Mean excess persistence is 5.3125 ms.
- Individual five-frame and nine-frame schedules each have a median of 0 ms.
- The source-bootstrap 95% interval for median excess is **[0, 5] ms**.
- The bootstrap 95% interval for the proportion reaching 20 ms is **[2.08%, 16.67%]**.

The failure is far from the registered materiality boundary.

A separate concern remains that A produces invalid or unvoiced classifications in 15.6798% of pitch windows, compared with 2.4123% for Clean. Low measured persistence therefore cannot establish satisfactory acoustic recovery.

---

## 4. Complete diagnostic replay

All measurements below use equal weighting of gaps within each independent source.

`Invalid` and `UV` are percentages. They can overlap.

### 4.1 All 64 synthetic transitions

| Arm | Median T, ms | Mean T, ms | Mean L | Median L | Invalid % | UV % |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 | 1.809 | 14.556 |
| A | 0 | 7.031 | 0.321979 | 0.125493 | 11.760 | 25.576 |
| B | 5 | 9.922 | 0.309893 | 0.114000 | 7.689 | 21.916 |
| C | 0 | 2.500 | 0.328721 | 0.090786 | 4.811 | 18.832 |
| D | 0 | 2.344 | 0.056971 | 0.027539 | 3.331 | 17.146 |
| ZeroFill | 0 | 5.234 | 0.392059 | 0.215720 | 16.488 | 30.715 |
| LinearFade | 0 | 4.063 | 0.344730 | 0.157167 | 11.637 | 25.946 |
| Replay2Pre | 0 | 4.375 | 0.270376 | 0.077154 | 6.291 | 20.066 |
| Replay4Pre | 0 | 6.250 | 0.288527 | 0.087609 | 6.620 | 20.313 |
| Replay2Post | 0 | 3.438 | 0.337876 | 0.100517 | 5.674 | 19.984 |
| Replay4Post | 0 | 3.906 | 0.317500 | 0.097229 | 6.291 | 20.354 |

### 4.2 Pitch transitions only, N = 48

| Arm | Median T, ms | Mean T, ms | Mean L | Median L | Invalid % | UV % |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 | 2.412 | 2.412 |
| A | 0 | 5.313 | 0.130320 | 0.125493 | 15.680 | 14.967 |
| B | 5 | 9.271 | 0.117545 | 0.114000 | 10.252 | 10.143 |
| C | 0 | −0.313 | 0.088774 | 0.084905 | 6.360 | 6.195 |
| D | 0 | 0.417 | 0.026785 | 0.025446 | 4.441 | 4.441 |
| ZeroFill | 0 | 0 | 0.212784 | 0.211611 | 21.711 | 21.711 |
| LinearFade | 0 | 0.104 | 0.159851 | 0.155448 | 15.961 | 15.961 |
| Replay2Pre | 0 | 3.021 | 0.080027 | 0.074988 | 8.388 | 8.279 |
| Replay4Pre | 0 | 5.729 | 0.089875 | 0.085546 | 8.772 | 8.772 |
| Replay2Post | 0 | 0.417 | 0.091748 | 0.091014 | 7.566 | 7.566 |
| Replay4Post | 0 | 1.667 | 0.102908 | 0.097229 | 8.388 | 8.388 |

C improves average pitch-transition waveform error over A while failing to reproduce D's accuracy. The old-pitch median remains zero throughout most arms.

### 4.3 Voicing transitions only, N = 16

| Arm | Median T, ms | Mean T, ms | Mean L | Median L | Invalid % | UV % |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 | 0 | 50.987 |
| A | 5 | 12.188 | 0.896955 | 0.571925 | 0 | 57.401 |
| B | 5 | 11.875 | 0.886939 | 0.563264 | 0 | 57.237 |
| C | 0 | 10.938 | 1.048562 | 1.006903 | 0.164 | 56.743 |
| D | 5 | 8.125 | 0.147532 | 0.102096 | 0 | 55.263 |
| ZeroFill | 7.5 | 20.938 | 0.929883 | 0.789029 | 0 | 61.513 |
| LinearFade | 5 | 15.938 | 0.899364 | 0.760841 | 0 | 58.882 |
| Replay2Pre | 5 | 8.438 | 0.841422 | 0.562713 | 0 | 55.674 |
| Replay4Pre | 5 | 8.125 | 0.884484 | 0.569406 | 0 | 55.263 |
| Replay2Post | 5 | 12.5 | 1.054461 | 1.015625 | 0 | 58.224 |
| Replay4Post | 5 | 9.688 | 0.961274 | 0.625126 | 0 | 56.908 |

### 4.4 Development speech, N = 32

| Arm | Median T, ms | Mean T, ms | Mean L | Median L | Invalid % | UV % |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 | 12.582 | 36.513 |
| A | 0 | 4.219 | 10.150606 | 0.107246 | 12.500 | 40.872 |
| B | 0 | 4.688 | 10.764732 | 0.106907 | 12.500 | 39.556 |
| C | 0 | 3.906 | 7.126585 | 0.103565 | 12.500 | 40.625 |
| D | 0 | 2.813 | 7.987619 | 0.095163 | 12.664 | 38.651 |
| ZeroFill | 17.5 | 15.625 | 4.922899 | 0.230910 | 14.885 | 47.615 |
| LinearFade | 12.5 | 10.938 | 3.020803 | 0.190413 | 13.734 | 45.066 |
| Replay2Pre | 2.5 | 4.531 | 11.181791 | 0.110687 | 12.500 | 40.214 |
| Replay4Pre | 0 | 4.219 | 10.928632 | 0.106076 | 12.500 | 40.132 |
| Replay2Post | 0 | 4.219 | 9.560159 | 0.116318 | 12.500 | 40.625 |
| Replay4Post | 0 | 2.969 | 9.783214 | 0.108030 | 13.405 | 39.803 |

### 4.5 State-sensitive waveform error shares

| Population | Mean A | Mean D | A − D | State-sensitive share | D residual share |
|---|---:|---:|---:|---:|---:|
| Synthetic 64 | 0.321979 | 0.056971 | 0.265007 | **82.3059%** | 17.6941% |
| Pitch 48 | 0.130320 | 0.026785 | 0.103536 | **79.4471%** | 20.5529% |
| Voicing 16 | 0.896955 | 0.147532 | 0.749423 | **83.5519%** | 16.4481% |
| Speech 32 | 10.150606 | 7.987619 | 2.162987 | **21.3089%** | 78.6911% |

These are relative changes in aggregate normalized waveform error attributable to the specified state intervention. They do not establish a unique physical partition of decoder corruption into independent recurrent and convolutional components.

### 4.6 Additive temporal decomposition

I reconstructed the early and late contributions using the full 200 ms clean-energy denominator.

| Arm | Synthetic 0–6 | Synthetic 7–14 | Speech 0–6 | Speech 7–14 |
|---|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 |
| A | 0.185524 | 0.136455 | 10.141871 | 0.008735 |
| B | 0.176948 | 0.132946 | 10.694596 | 0.070135 |
| C | 0.154821 | 0.173900 | 7.014446 | 0.112138 |
| D | 0.046217 | 0.010755 | 7.982414 | 0.005205 |
| ZeroFill | 0.241332 | 0.150727 | 4.798747 | 0.124152 |
| LinearFade | 0.204994 | 0.139736 | 2.907837 | 0.112966 |
| Replay2Pre | 0.141001 | 0.129628 | 11.078186 | 0.103454 |
| Replay4Pre | 0.152818 | 0.135818 | 10.868573 | 0.060058 |
| Replay2Post | 0.165615 | 0.172261 | 9.421375 | 0.138783 |
| Replay4Post | 0.158183 | 0.159316 | 9.663166 | 0.120049 |
| **A − D** | **0.139307** | **0.125701** | **2.159457** | **0.003530** |

The original A–D temporal decomposition is verified.

---

## 5. Robust paired statistics and uncertainty

I used 100,000 paired nonparametric bootstrap replicates with NumPy seed `20260621`. Each resampled unit retains both gap lengths and all paired arms.

Synthetic resampling operates on independent constructed sources. Speech resampling operates on speakers. Intervals are percentile 95% confidence intervals.

### 5.1 Median source-level waveform error

| Population | A median [95% CI] | C median [95% CI] | D median [95% CI] |
|---|---|---|---|
| Pitch 48 | 0.12549 [0.11667, 0.13607] | 0.08491 [0.07859, 0.09100] | 0.02545 [0.02374, 0.02702] |
| Synthetic 64 | 0.12549 [0.11579, 0.14039] | 0.09079 [0.08419, 0.09951] | 0.02754 [0.02550, 0.03190] |
| Speech 32 | 0.10725 [0.06414, 0.14961] | 0.10357 [0.06254, 0.16526] | 0.09516 [0.05567, 0.12393] |

### 5.2 Paired wins and median paired improvements

Positive differences favor D.

| Population | Comparison | D wins | Median paired improvement | 95% CI |
|---|---|---:|---:|---|
| Pitch 48 | A − D | 48/48 | 0.102054 | [0.089384, 0.109037] |
| Pitch 48 | C − D | 48/48 | 0.059209 | [0.052212, 0.065182] |
| Synthetic 64 | A − D | 63/64 | 0.102054 | [0.088565, 0.110456] |
| Synthetic 64 | C − D | 62/64 | 0.061229 | [0.052212, 0.067685] |
| Speech 32 | A − D | **23/32** | **0.012618** | **[0.003540, 0.024155]** |
| Speech 32 | C − D | **16/32** | **−0.000040** | **[−0.019728, 0.018318]** |

There were no exact ties in these comparisons.

### 5.3 Aggregate relative error reductions

| Population | D versus A | Bootstrap 95% CI | D versus C | Bootstrap 95% CI |
|---|---:|---|---:|---|
| Pitch 48 | 79.45% | [77.09%, 81.52%] | 69.83% | [67.60%, 71.98%] |
| Synthetic 64 | 82.31% | [73.24%, 87.91%] | 82.67% | [72.39%, 88.48%] |
| Speech 32 | 21.31% | [16.70%, 36.40%] | −12.08% | [−29.46%, 6.75%] |

The speech evidence favors D over A on typical paired error. It does not establish superiority over the zero-state reset C.

The wide speech mean-error intervals illustrate the normalization problem:

- A mean L of 10.1506 has a 95% interval of [1.2226, 25.0861].
- D mean L of 7.9876 has a 95% interval of [0.7764, 20.0815].
- The paired mean improvement of 2.1630 has a 95% interval of [0.3228, 4.8158].

These are descriptive diagnostic intervals. No later gate has been retrospectively scored.

---

## 6. Speech outlier forensic diagnosis

### Speaker `5456`

| Field | Value |
|---|---|
| Utterance | `5456-58161-0025` |
| Direction | Voiced → unvoiced |
| Old F0 | 117.07317 Hz |
| Selected boundary | Frame 155 |
| Candidate rank | 2 |
| Mean A error | **203.655415** |
| Share of summed speech A error | **62.698046%** |
| Share of summed A − D improvement | **49.158309%** |

### Directly measured recovery energies

| Measurement | Five-frame gap | Nine-frame gap |
|---|---:|---:|
| Clean 200 ms squared energy | **0.001207621353** | **0.000252184780** |
| Clean 200 ms RMS | 0.000501585 | 0.000229213 |
| Median clean energy across speakers | 31.732001 | 28.932589 |
| A squared error numerator | 0.08337869 | 0.08530581 |
| A normalized L | **69.043740** | **338.267090** |
| C normalized L | 35.261330 | 271.720586 |
| D normalized L | 36.993025 | 302.267382 |
| Fraction of A error in frame 0 | 84.20% | 97.99% |
| Fraction of A error in frames 0–6 | 99.9960% | 99.9952% |

### What happened

The chosen boundary leads into an extremely quiet recovery interval. Concealment leaves a brief residual signal at recovery.

For the nine-frame gap, the first reconstructed A frame has RMS approximately 0.01630, while its clean counterpart has RMS approximately 0.000486.

The residual decays rapidly. The denominator remains extremely small throughout the normalized measurement.

The two error numerators are approximately equal, yet the normalized nine-frame error is nearly five times the five-frame error because its clean energy is much smaller.

Both schedules have **zero raw old-pitch persistence and zero clean old-pitch persistence** for A.

This is a denominator-amplified recovery transient, with no detected phantom old pitch.

### Sensitivity analysis

Removing speaker 5456 solely as an audit sensitivity calculation gives:

| Arm | All 32 mean L | Remaining 31 mean L |
|---|---:|---:|
| A | 10.150606 | 3.908516 |
| B | 10.764732 | 5.031022 |
| C | 7.126585 | 2.405153 |
| D | 7.987619 | 2.773342 |

The original 32-speaker analysis remains intact. No source was excluded from the registered measurements.

---

## 7. Real-weight GPU phase-versus-spectrum forensic diagnostic

### 7.1 Execution identity and reproducibility

The diagnostic used:

- Physical GPU 1, mapped to `cuda:0`.
- NVIDIA A800-SXM4-80GB.
- GPU UUID `99d5530c-0a5c-980d-e8f8-e0b068477acf`.
- PyTorch `2.11.0+cu128`.
- Transformers `5.12.1`.
- Frozen local EnCodec-24kHz weights.
- FP32 inference, TF32 disabled.
- Deterministic algorithms and disabled cuDNN benchmarking.
- Original synthetic generation seed and speech boundary selection.
- Both registered gap schedules.
- Independent A–D branch reconstruction.

All 32 speech boundary selections and synthetic metadata matched the original records.

| Dataset | Gap | Clean | A | B | C | D |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic | 5 | 0 | 0 | 0 | 0 | 0 |
| Synthetic | 9 | 0 | 0 | 0 | 0 | 0 |
| Speech | 5 | 0 | 0 | 0 | 0 | 0 |
| Speech | 9 | 0 | 0 | 0 | 0 | 0 |

Entries are maximum absolute discrepancies against recorded whole-window `L`.

**All 640 synthetic and 320 speech measurements reproduce exactly.**

Real-weight decay reconstruction also agrees to numerical precision.

| Quantity | Synthetic maximum difference | Speech maximum difference |
|---|---:|---:|
| `L_k` | 2.220446049250313e−16 | 1.1368683772161603e−13 |
| `L_contribution` | 6.938893903907228e−18 | 7.105427357601002e−15 |

### 7.2 Forensic measurement definitions

The exact intervals were:

- Early, samples `[0,2240)`, corresponding to 0–93.333 ms.
- Late, samples `[2240,4800)`, corresponding to 93.333–200 ms.

For each arm and interval, I calculated:

**Raw waveform error**

\[
L_{\mathrm{segment}}
=\frac{\lVert y-x\rVert_2^2}
{\lVert x\rVert_2^2+10^{-12}}.
\]

Here \(x\) is uninterrupted EnCodec reconstruction.

**STFT magnitude error**

\[
E_{\mathrm{mag}}
=\frac{\lVert |\mathrm{STFT}(y)|-|\mathrm{STFT}(x)|\rVert_F}
{\lVert |\mathrm{STFT}(x)|\rVert_F}.
\]

The STFT uses FFT length 512, hop 160, a periodic Hann window and independent centered reflection padding within each interval.

**Log-magnitude spectral distance**

The RMS difference between the two STFT magnitudes in dB, using a common floor 80 dB below the clean segment's peak STFT magnitude.

**Lag-aligned waveform error**

I searched all integer lags from −144 to +144 samples, corresponding to ±6 ms. Correlation and aligned error use a fixed interior clean support, excluding 144 samples at each endpoint. This prevents varying overlap lengths from creating artificial improvements.

I also independently minimized normalized squared error over the same lags to check whether the correlation criterion concealed a better alignment.

All calculations were performed per source and gap before aggregation. The segment-normalized errors below have their own energy denominators and consequently differ from the additive contributions in Section 4.6.

### 7.3 Early recovery, frames 0–6

| Dataset | Arm | Raw L | STFT relative L2 | Log spectral distance, dB |
|---|---|---:|---:|---:|
| Synthetic 64 | Clean | 0 | 0 | 0 |
| | A | 0.402067 | 0.425777 | 7.739 |
| | B | 0.383620 | 0.409391 | 7.680 |
| | C | 0.334917 | 0.346022 | 7.844 |
| | D | 0.099305 | 0.260676 | 5.649 |
| Speech 32 | Clean | 0 | 0 | 0 |
| | A | 21.626810 | 1.863372 | 8.149 |
| | B | 23.291200 | 1.912978 | 8.111 |
| | C | 14.872700 | 1.525579 | 9.676 |
| | D | 16.789680 | 1.646729 | 7.188 |

Speech early normalized errors are heavily influenced by the quiet-reference events documented above.

### 7.4 Late recovery, frames 7–14

| Dataset | Arm | Raw L | STFT relative L2 | Log spectral distance, dB |
|---|---|---:|---:|---:|
| Synthetic 64 | Clean | 0 | 0 | 0 |
| | A | **0.257941** | **0.154207** | **4.608** |
| | B | 0.251281 | 0.141547 | 4.475 |
| | C | **0.326804** | **0.215337** | **5.841** |
| | D | **0.020901** | **0.030980** | **2.084** |
| Speech 32 | Clean | 0 | 0 | 0 |
| | A | 0.052643 | 0.091125 | 3.056 |
| | B | 0.146801 | 0.107240 | 3.400 |
| | C | 0.243967 | 0.190435 | 6.690 |
| | D | 0.047040 | 0.056845 | 2.014 |

A and C retain measurable magnitude-spectrum discrepancies well into the synthetic recovery interval.

D reduces both waveform and magnitude-spectrum discrepancies. A purely uniform phase displacement would be insufficient to explain these results.

### 7.5 Best-lag test on late recovery

| Dataset | Arm | Zero-lag correlation | Best correlation | Common-support L | Aligned L | Error removed |
|---|---|---:|---:|---:|---:|---:|
| Synthetic | A | 0.86837 | 0.88689 | 0.257775 | 0.222394 | **13.73%** |
| | B | 0.87072 | 0.88845 | 0.250907 | 0.217351 | 13.37% |
| | C | 0.85473 | 0.87505 | 0.327451 | 0.282974 | **13.58%** |
| | D | 0.98929 | 0.99077 | 0.021262 | 0.018071 | 15.01% |
| Speech | A | 0.97258 | 0.97423 | 0.053778 | 0.049571 | 7.82% |
| | B | 0.91866 | 0.93744 | 0.161392 | 0.126397 | 21.68% |
| | C | 0.88401 | 0.91152 | 0.256584 | 0.201176 | 21.59% |
| | D | 0.97515 | 0.97680 | 0.049377 | 0.046381 | 6.07% |

Even directly optimizing squared error yields synthetic late errors of 0.222021 for A and 0.282331 for C.

**Approximately 86% of synthetic A/C late error survives the best single-lag correction.**

The hypothesis that the observed plateau is simply a correct waveform shifted by a small constant delay is rejected.

---

## 8. Principal forensic discovery — the plateau is a mixture effect

### 8.1 Correct interpretation of the quoted plateau

The supplied approximate late-frame values correspond closely to the five-frame gap specifically.

| Arm | Five-frame gap mean late `L_k` | Nine-frame gap | Both gaps |
|---|---:|---:|---:|
| A | 0.245463 | 0.271544 | **0.258503** |
| B | 0.241833 | 0.261933 | 0.251883 |
| C | 0.342696 | 0.314390 | **0.328543** |
| D | 0.037494 | 0.004597 | **0.021045** |

The large gap dependence of D is particularly informative.

### 8.2 Stratification by existing transition type

The original source types provide an immediate forensic separation without introducing new data.

#### Late segment measurements

| Group | Arm | Raw L | STFT relative L2 | Spectral dB | Best correlation | Aligned L |
|---|---|---:|---:|---:|---:|---:|
| Pitch 48 | A | 0.021938 | 0.087431 | 4.181 | 0.98967 | 0.021286 |
| | B | 0.016622 | 0.072188 | 4.046 | 0.99204 | 0.016347 |
| | C | 0.035819 | 0.132012 | 4.994 | 0.98529 | 0.035651 |
| | D | 0.005374 | 0.026299 | 2.227 | 0.99725 | 0.005527 |
| Voiced → unvoiced, 8 | A | **1.928377** | **0.657480** | **8.844** | **0.15831** | **1.648002** |
| | B | 1.907514 | 0.651944 | 8.808 | 0.15645 | 1.637792 |
| | C | **2.354585** | **0.755396** | **9.475** | **0.10006** | **2.005730** |
| | D | 0.134311 | 0.069076 | 1.945 | 0.94288 | 0.110792 |
| Unvoiced → voiced, 8 | A | 0.003523 | 0.051588 | 2.934 | 0.99882 | 0.003434 |
| | B | 0.002999 | 0.047306 | 2.717 | 0.99891 | 0.002933 |
| | C | 0.044932 | 0.175229 | 7.289 | 0.98863 | 0.044154 |
| | D | 0.000652 | 0.020970 | 1.365 | 0.99973 | 0.000610 |

Only eight of 64 synthetic transitions have a noise target after a voiced source. Yet those eight dominate the mean late waveform error.

| Quantity attributable to the eight VU sources | A | C |
|---|---:|---:|
| Share of late mean `L_k` | **93.34%** | **89.77%** |
| Share of late additive L contribution | **93.22%** | **89.85%** |
| Share of late segment-normalized L | **93.45%** | **90.06%** |

This is the strongest forensic finding of the audit.

### 8.3 The actual pitch-transition curve decays

The following compares equal-gap mean `L_k` for A.

| Recovery frame | All 64 | Pitch 48 | VU 8 | UV 8 |
|---:|---:|---:|---:|---:|
| 7 | 0.2690 | 0.03708 | 1.9229 | 0.00685 |
| 8 | 0.2580 | 0.03108 | 1.8728 | 0.00497 |
| 9 | 0.2658 | 0.02537 | 1.9698 | 0.00461 |
| 10 | 0.2610 | 0.02240 | 1.9503 | 0.00344 |
| 11 | 0.2584 | 0.02017 | 1.9434 | 0.00284 |
| 12 | 0.2482 | 0.01615 | 1.8860 | 0.00241 |
| 13 | 0.2429 | 0.01403 | 1.8564 | 0.00232 |
| 14 | 0.2647 | 0.01238 | 2.0415 | 0.00189 |

The pitch-only A curve decreases approximately 67% between frames 7 and 14. The aggregate curve stays almost flat because of the noise-target subgroup.

For C, pitch-only `L_k` likewise decreases from 0.04744 to 0.02878.

### 8.4 What the noise-target error means physically

For approximately equal-energy waveforms,

\[
L \approx 2(1-\rho),
\]

where \(\rho\) is normalized waveform correlation.

Two independently varying noise-like waveforms with similar energy and negligible correlation naturally produce normalized squared error near 2.

That pattern is directly visible in the VU subgroup.

| Late VU measurement | A | C | D |
|---|---:|---:|---:|
| Mean reconstructed-to-clean RMS ratio | 0.9735 | 1.1038 | 0.9891 |
| Mean zero-lag correlation | 0.0104 | −0.0625 | 0.9311 |
| Mean best-lag correlation | 0.1583 | 0.1001 | 0.9429 |
| Mean full-resolution STFT magnitude error | 0.6575 | 0.7554 | 0.0691 |
| Time-averaged spectral magnitude error | 0.1482 | 0.2208 | 0.0260 |
| Coarse 16-band spectral error | 0.0444 | 0.1317 | 0.0154 |

The additional coarse spectral diagnostic pools time-averaged power into 16 frequency bands. It shows substantial preservation of the broad noise spectrum, particularly for A.

The individual VU observations are especially revealing:

- A produces near-decorrelated late noise in **15/16** source-gap observations.
- C does so in **16/16**.
- D produces nearly exact late waveform recovery in **15/16**.
- D's exceptional observation is `syn56`, five-frame gap.

All eight VU sources have **zero detected raw old-pitch persistence** in A, B, C and D across both gaps.

### Mechanistic adjudication

The evidence supports the following interpretation:

1. Concealment changes recurrent decoder state.
2. For some noise-like targets, different recurrent initial conditions produce substantially different waveform realizations despite identical received suffix latents.
3. The broad spectral envelope can remain similar while instantaneous waveform correlation and fine spectral detail diverge.
4. Restoring the uninterrupted donor state usually restores the original waveform realization.
5. A constant temporal shift explains little of the discrepancy.

This is consistent with **state-sensitive decorrelation of reconstructed noise**, accompanied by measurable fine-scale spectral differences.

There is insufficient evidence to infer persistent obsolete pitch, universal recurrent instability, perceptual damage proportional to waveform MSE, or a unique internal dynamical mechanism. Those stronger interpretations would require additional evidence.

---

## 9. Code and protocol compliance audit

### 9.1 Correct implementation choices

| Runner location | Finding |
|---|---|
| Lines 42–77 | Seeded synthetic generation reproduces all 64 original metadata records. |
| Lines 98–104 | Registered 3 kbps encoding and four-quantizer tensor shape are enforced. |
| Lines 106–120 | Residual LSTM split reconstruction is correct. |
| Lines 122–139 | Integer gap placement, repeated-latent concealment and A–D state construction are correct. |
| Lines 152–169 | Common prefix and suffix handling preserve A–D branch comparability. |
| Lines 179–216 | Recovery indexing, signed persistence and normalized waveform scoring are correct. |
| Lines 223–243 | Gap aggregation precedes source-level statistical testing. |
| Lines 277–299 | S2 and S3 thresholds implement the registered review. |
| Lines 363–393 | Speech manifest checks and clean-only boundary selection precede speech erasures. |
| Lines 491–516 | Retry charge deduction and sequential stop logic preserve the recorded S3 failure. |

I found no evidence that the deployable A, B or C branches receive unavailable clean donor information. D remains an explicitly privileged diagnostic branch.

### 9.2 Finding A — Post-stop authorization qualification

**Severity: governance qualification.**

`R21-REV`, lines 459–461, requires immediate termination following a failed gate.

The runner, lines 509–510, permits a separate diagnostic after certain failures. The pilot report says that this extension was separately authorized.

The original review alone does not establish that additional authorization. No independent authorization receipt was included in the requested audit files.

The recorded chronology confirms that S3 was decided first, followed by a separately identified diagnostic. S4–S6 remain NOT_RUN.

I therefore uphold the S3 verdict while qualifying full historical authorization compliance as **unverified beyond the supplied review and report**. The present audit diagnostic was explicitly authorized by the current request.

### 9.3 Finding B — Speech transition annotations are limited

**Severity: material for any future transfer claim.**

The original review requires independently established speech transition annotations.

The implementation derives candidate boundaries using YIN and energy from original audio, then validates them using clean codec reconstruction and the same family of pitch measurements.

This selection precedes erasure evaluation, so I found no direct treatment-outcome leakage. However, annotation and evaluation share measurement machinery.

The selected population contains:

- 23 unvoiced-to-voiced events.
- 8 voiced-to-unvoiced events.
- 1 low-to-high pitch transition.
- 0 high-to-low pitch transitions.

Consequently, it cannot establish transfer of a bidirectional natural pitch-continuation effect.

### 9.4 Finding C — Low-energy reference conditioning

**Severity: high for interpretation of speech mean L.**

The candidate filter at lines 352–354 requires adequate signal on the louder side of the transition. It permits an extremely quiet recovery interval.

The scoring formula then divides by the clean energy of that quiet interval.

Speaker 5456 demonstrates the resulting sensitivity. This behavior follows the implemented metric, so it is not a CSV arithmetic error. It materially limits interpretation of mean normalized speech error.

### 9.5 Finding D — Floating-point classification boundary

**Severity: negligible.**

An independently implemented double-precision pitch detector reproduced every synthetic label and differed on three of 6,080 audited speech-window labels.

All three discrepancies concern the same event:

- Speaker `1272`.
- Five-frame gap.
- Window index 15.
- Clean, A and B.
- Reference frequency 113.20755004882812 Hz.
- Lower 20% tolerance boundary 90.5660400390625 Hz.

The double-precision lag-derived frequency is 90.56603773584905 Hz. FP32 rounds it exactly onto the inclusive tolerance boundary.

The original FP32 evaluator reproduces all three classifications exactly. The matched Clean and A difference cancels in excess persistence.

No S3 effect follows.

### 9.6 Finding E — Dormant S5 fallback mismatch

**Severity: latent protocol discrepancy, unexecuted.**

`R21-REV` line 473 makes unmodified A available as a fallback when assessing artifact-eligible fixed policies.

The runner's S5 implementation at lines 321–323 returns failure if no fixed comparator qualifies, without implementing that fallback.

The issue is confined to an unexecuted branch. It cannot affect this pilot's S3 result.

### 9.7 Finding F — Timing and retry audit

The failed first attempt records the duplicate `phase` keyword exception during S2 instrumentation.

The charge log's first two entries exactly equal the retained attempt-one receipt. The retry correctly deducts the previous stage execution times from the respective caps.

| Charge component | Seconds |
|---|---:|
| Attempt 1 S1 | 4.404425355 |
| Attempt 1 S2 error | 0.236847604 |
| Retry S1 | 4.319087442 |
| Retry S2 | 0.612345132 |
| Retry S3 | 0.221201506 |
| Diagnostic | 4.232123074 |
| Stage-duration sum | 14.026030113 |
| Interphase overhead | 0.017005311 |
| **Cumulative total** | **14.043035424** |

The original S3 stop occurred at 9.796336886 seconds.

The JSON summary, charge log and failed-attempt receipt agree exactly. The original cumulative charge is **0.23405059040524065 GPU-minutes**.

---

## 10. Data provenance, isolation and resource accounting

### 10.1 Manifest verification

| Check | Result |
|---|---:|
| Manifest utterances | 32 |
| Unique speaker IDs | 32 |
| Excluded speaker IDs | 16 |
| Intersection | **0** |
| `r20_fit` | 8 |
| `r20_dev` | 16 |
| `train.100_unlocked` | 8 |
| Matching audio SHA-256 hashes | **32/32** |
| Matching selected boundary records | **32/32** |

The manifest SHA-256 is:

```text
dbe6b84266c3dde89a8481108a445ab9325adefccf0391273290722cd6d727a0
```

The frozen model weight SHA-256 is:

```text
37a7cb100f71a29e6c1d815aca8666a1d7ea8885ebe44c306c751a5103559d57
```

The current runner SHA-256 is:

```text
a6685486bec23e7b51c8718cbfcac96a07c20e75257719c1f06fe74d244db1b5
```

All match the pilot summary.

### 10.2 Independent audit GPU timing

Two in-memory GPU passes were performed. The second resolved the precision-sensitive speech labels and extended the spectral-envelope diagnostic.

Timing started before CUDA model loading and ended after synchronization.

| Audit pass | GPU wall seconds |
|---|---:|
| Primary reproduction and forensic capture | 3.3518484216183424 |
| Precision and spectral-envelope verification | 3.4390084613114595 |
| **Total synchronized GPU wall time** | **6.790856882929802** |
| Conservative total including process exit | **7.084901623427868** |
| Authorized maximum | 45.000000000000000 |

Peak PyTorch allocation was 1,228,232,704 bytes.

All waveform transfers between diagnostic processes used anonymous memory pipes. Spectral measurements and bootstrap calculations were executed on CPU.

### 10.3 Isolation attestation

| Restriction | Audit result |
|---|---|
| Git commands executed | **0** |
| Repository files created, modified or deleted | **0** |
| Cache files created, modified or deleted | **0** |
| Disk writes | **0** |
| Existing locked confirmation holdouts accessed | **0/17** |
| Locked LibriSpeech speakers accessed | **0/16** |
| Total locked confirmation holdouts accessed | **0/18** |
| Training performed | **None** |
| Later experimental gates executed | **None** |

Python bytecode generation and CUDA caching were disabled. The numerical execution processes additionally used kernel-enforced filesystem write restrictions. No pilot artifact was overwritten.

---

## 11. Final independent adjudication

### **UPHOLD KILL_STOP at S3**

The registered primary hypothesis fails decisively.

The median excess old pitch is zero, only four independent pitch transitions reach 20 ms, and neither transition direction meets its required median. Independent real-weight reproduction confirms the measurements exactly.

The surprising waveform-error result is scientifically distinguishable from the failed hypothesis:

- **82.31%** of aggregate synthetic normalized waveform error is sensitive to the donor-state intervention.
- **93.34%** of A's late per-frame waveform error comes from the eight voiced-to-noise transitions.
- Those transitions exhibit near-zero waveform correlation while retaining much of the broad noise spectrum.
- Best-lag alignment removes only approximately **13.7%** of aggregate synthetic A late error.
- The actual pitch-transition waveform error decays substantially during the late interval.
- Speech D beats A on 23/32 speakers and C on only 16/32 speakers.
- One quiet-reference speaker accounts for **62.70%** of summed speech A error.

The defensible secondary finding is **recurrent-state sensitivity of reconstructed noise and fine spectral detail following concealment**. Its perceptual importance and practical communication value remain unestablished.

It provides no basis for reopening the registered phantom-pitch continuation gates.

```text
R21-AUDIT
NUMERICAL_REPLAY             PASS
CSV_SUMMARY_MAX_ABS_DIFF     0.0
GPU_SYNTH_L_MAX_ABS_DIFF     0.0
GPU_SPEECH_L_MAX_ABS_DIFF    0.0
S1                           PASS
S2                           PASS
S3                           FAIL
S4                           NOT_RUN
S5                           NOT_RUN
S6                           NOT_RUN
VERDICT                      UPHOLD_KILL_STOP_AT_S3
ORIGINAL_GPU_SECONDS         14.04303542431444
AUDIT_GPU_SECONDS             6.790856882929802
LOCKED_CONFIRMATION_ACCESS   0/18
LOCKED_LIBRISPEECH_ACCESS    0/16
DISK_WRITES                  0
GIT_COMMANDS                 0
```