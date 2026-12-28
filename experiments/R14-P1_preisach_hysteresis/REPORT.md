# R14-P1 · Blind-1 · Phase-4 prospective DEV screen

**KILL at 2,048 bits.** VQ-Preisach reduced disagreement from 11.34419% to 8.45917% against VQ-ThresholdLocal, the best of seven deployable competitors. Shuffling the signed suffix costs within matched strata gave 8.46713%. The shuffled sweep retained **99.72%** of the absolute improvement over VQ-ThresholdLocal. The experiment therefore gives little support to the claim that assigning each relay its own suffix cost accounts for the gain.

The direct coders triggered no early kill. Both needed lossy fallback for every participant at every cap. The decisive failure was G4. The control-based interpretation of G5 also failed.

## Decision at the primary cap

| Gate | Result | Prospective evidence unless noted |
|---|---|---|
| G1 · Correctness | PASS | 7,654,320 exhaustive suffix comparisons, zero errors. All 10,063,872 CAL candidate objectives matched replay across rates, maximum absolute difference 0. |
| G2 · Direct coding | PASS | Each capped direct method had zero disagreement on 0 of 18 participants. The shortest exact relay-equivalent stream needed 7,534 bits. |
| G3 · Effectiveness | PASS | 25.4317% relative reduction vs VQ-ThresholdLocal, paired 95% interval [23.8390%, 27.1433%]. Required ≥8% and lower bound >0. |
| G4 · Permutation | **FAIL** | 0.0940% relative reduction, [−0.2784%, 0.4503%]. Required ≥5% and lower bound >0. The control changed 64.2316% of nonzero costs. |
| G5 · Memory specificity | **FAIL** | Long minus short absolute reduction vs matched control was +0.07390 percentage points [−0.01428, 0.16256]. The lower bound had to exceed zero. |
| G6 · Search and timing | PASS | Same initial words, full candidate sets, one forward sweep. Across CAL and the DEV subset all 12,300,288 objectives matched. Generic/cached wall ratio was 1.740× on primary CAL and 0.913× on the primary DEV subset. |
| G7 · Budget and hygiene | PASS | 1,512/1,512 transmitted streams within cap, all decoded and checked again. Main run 0.962924 GPU-min and 1.028849 CPU-min. No forbidden data accessed. |

G5 specifies a long–short comparison without naming the reference encoder. The analysis uses the 20-permutation control to isolate the effect of relay-specific costs. Against the strongest deployable baseline instead, the contrast **passes** at +2.68181 points [2.17712, 3.22300]. This choice cannot change the overall decision because G4 fails independently. G6 requires exact equivalence and a reported timing ratio. Caching did not win every timing comparison.

## Prospective disagreement and wire use

Each cell gives mean execution disagreement in percent followed by mean / maximum transmitted bits. Each participant contributes exactly 1,015,808 binary outputs. The control row includes 20 streams per participant at each cap. The other rows each include one. Secondary rates are descriptive.

| Encoder | **2,048 bits** | 1,024 bits | 3,072 bits |
|---|---:|---:|---:|
| Direct-ExactRank-AC | 14.11661% · 1930.72 / 2014 | 19.72098% · 979.22 / 1018 | 10.69507% · 2864.72 / 3056 |
| Direct-RelayEquiv-AC | 14.11661% · 1930.72 / 2014 | 19.72105% · 978.83 / 1018 | 10.69507% · 2864.72 / 3056 |
| DPCM-Rice | 15.50206% · 1873.39 / 2038 | 22.45293% · 926.28 / 1010 | 11.33292% · 2877.89 / 3059 |
| PWL-Peak | 24.71738% · 2040 / 2040 | 30.99061% · 1000 / 1000 | 19.84966% · 3068 / 3068 |
| VQ-Waveform | 11.72198% · 2048 / 2048 | 17.49111% · 1024 / 1024 | 8.87852% · 3072 / 3072 |
| VQ-ThresholdLocal | 11.34419% · 2048 / 2048 | 17.08039% · 1024 / 1024 | 8.37623% · 3072 / 3072 |
| VQ-PeakAware | 11.48487% · 2048 / 2048 | 17.67919% · 1024 / 1024 | 8.78004% · 3072 / 3072 |
| **VQ-Preisach** | **8.45917% · 2048 / 2048** | 15.38299% · 1024 / 1024 | 5.06201% · 3072 / 3072 |
| Matched permutation | 8.46713% · 2048 / 2048 | 15.53318% · 1024 / 1024 | 5.03923% · 3072 / 3072 |

### Exact direct streams before fallback

| Coder | Exact bits, min / mean / max | Exact mean bits/sample | Fallback at 1,024 / 2,048 / 3,072 |
|---|---:|---:|---:|
| Direct-ExactRank-AC | 8,207 / 9,305.778 / 10,093 | 4.543837 | 100% / 100% / 100% |
| Direct-RelayEquiv-AC | 7,534 / 8,902.667 / 9,815 | 4.347005 | 100% / 100% / 100% |

The exact probes decoded with zero execution errors. They were measured before selecting the capped stream and were never transmitted over budget. Merging saved 403.11 bits per unit on average. At the primary cap both coders selected the same coarse modes. Ten units used step 3 and 7 levels, six used step 2 and 4 levels, one used step 5 and 17 levels, and one used step 4 and 9 levels. These widely separated rank representatives leave no adjacent supported pair to merge. This explains the identical primary fallback results.

### Mechanism and inference

The participant is the sampling unit. Both activities remain together. Control outcomes are averaged within each participant over 20 fixed permutations before resampling. Relative gain is one minus the ratio of mean disagreements. All intervals use paired percentile bootstrap resampling of 18 participants, 10,000 draws, NumPy default RNG seed 14003. The same indices apply to every encoder, relay group and rate. G3 fixes the strongest mean DEV comparator across the seven named methods. Re-selecting it inside each bootstrap draw gives a primary interval of [22.7753%, 26.8877%].

| Cap | Relative gain vs strongest baseline, 95% interval | Relative gain vs control, 95% interval | Participants beating control |
|---|---:|---:|---:|
| **2,048** | 25.4317% [23.8390, 27.1433] | 0.0940% [−0.2784, 0.4503] | 9/18 |
| 1,024 | 9.9377% [8.2998, 11.8762] | 0.9669% [0.5687, 1.3735] | 16/18 |
| 3,072 | 39.5670% [37.1250, 41.9819] | −0.4520% [−0.8003, −0.1315] | 5/18 |

VQ-ThresholdLocal was the strongest baseline at all three rates. At the primary rate VQ-Preisach beat it on all 18 participants. Across 18,284,544 binary decisions, VQ-ThresholdLocal made 2,074,234 errors, the control averaged 1,548,176 and VQ-Preisach made 1,546,721. The advantage over the control averaged just 80.83 decisions per participant. The 3,072-bit control even outperformed treatment on average. A common feature of both sweeps is exact within-block relay scoring with the updated entering state. The experiment leaves that feature and other shared search effects as possible explanations. It does not separate their contributions.

| Primary group | VQ-Preisach | Control | VQ-ThresholdLocal | Control minus treatment in percentage points, 95% interval |
|---|---:|---:|---:|---:|
| Long, 124 relays | 7.47167% | 7.53505% | 12.36804% | +0.06338 [−0.01395, 0.14163] |
| Short, 372 relays | 8.78834% | 8.77782% | 11.00291% | −0.01052 [−0.04517, 0.02558] |

Each relay's mean hold duration is the number of TRAIN samples divided by its number of constant-state runs, counting the initial run separately in each episode. Sorting before CAL gave a top quartile starting at 10.91737 samples and a remaining group ending at 10.79444 samples. Rates use each group's own output count.

### Permutation audit

Both arms start identically and compute true and shuffled candidate scores at each decision. Each control follows its own previous selections. Strata match threshold-index distance in bins 1–8, 9–16, 17–24 and 25–31, the actual reconstructed entering bit, and target transitions from that entering bit through the eight samples, capped at two. CAL compared bin widths 2, 4, 8 and 16 using three trial permutations, selecting the finest width reaching 60% changed values at each rate. The DEV draws use a fixed PyTorch generator seeded 14003, independently ordering each row within equal keys. No exchanges crossed a stratum.

| Cap | Singleton strata / occupied | Nonzero costs | Different source index | Different numerical value | Minimum changed fraction per participant-permutation |
|---|---:|---:|---:|---:|---:|
| **2,048** | 53,138 / 1,185,658 (4.4817%) | 15,582,000 | 15,027,423 (96.4409%) | 10,008,571 (64.2316%) | 57.4777% |
| 1,024 | 54,494 / 1,305,788 (4.1733%) | 17,661,080 | 16,960,390 (96.0326%) | 11,749,738 (66.5290%) | 63.0659% |
| 3,072 | 47,477 / 1,112,357 (4.2681%) | 15,049,400 | 14,563,023 (96.7681%) | 9,463,277 (62.8814%) | 56.1854% |

The stricter value-change fraction counts originally nonzero positions whose received signed cost differs numerically. Equal-valued exchanges only count in the source-index column. Passing this check verifies the intervention changed many costs. It does not imply it changed the minimizing word at every coordinate.

## Data and codec contract

- **Source.** Official UCI WISDM phone accelerometer files listed in the R14 manifest. All 51 SHA-256 hashes matched. The manifest digest and subject lists are in `summary_metrics.json`. The hook precedes imports other than sys, and stat/lstat have explicit path checks. No locked confirmation data was accessed.
- **Eligibility.** First contiguous 1,024 finite magnitudes independently for A and B, in file order. Broken row adjacency, nonpositive time differences or gaps over 75,000,000 ns break a run. No gap filling. TRAIN 1609 and 1616 lacked B, with maximum A/B runs 3,577/0 and 7,844/0. TRAIN 1613 started B at activity offset 36 and 1619 started A at 558. All other eligible starts were zero. Eligibility was logged before DEV scoring. Eligible counts were 22/24 TRAIN, 9/9 CAL and 18/18 DEV.
- **Relay operator.** The 32 pooled linear quantiles at j/33 on 45,056 TRAIN samples were strictly increasing and frozen before CAL and DEV. Each episode resets to zero. Switching is inclusive at both thresholds. The 33-symbol shortcut checks for ties on numerical inputs. No source or evaluated codebook tie occurred. The validation process also used inclusive numerical comparisons directly.
- **Direct coding.** TRAIN count tables use half-count smoothing. CAL exact totals for order 1, order 2 and clipped delta context were 86,430 / 88,140 / 86,412 bits for ExactRank and 83,464 / 84,901 / 83,345 for RelayEquiv. Both selected last rank plus clipped previous delta. The integer arithmetic coder transmits a mode bit, two 6-bit initial ranks per episode, a joint payload and termination. Fallback adds a 7-bit mode index. The encoder tries 89 predefined combinations of rank coarsening and temporal subsampling and minimizes transmitter-side execution error among fitting modes. CAL selected linear rank reconstruction. Reconstruction between coded points occurs only inside complete episodes.
- **Equivalence.** Given last rank r, all boundaries below r−1 have an active row and all above r have an inactive column. The adjacent relay determines which of r−1 or r merges, with an endpoint rule for 0 and 32. The coder pools the two masses and advances using the lower canonical rank. It checks all 33 successors for every two-rank history and verifies exact full-stream execution at decode.
- **Classical codecs.** DPCM quantizes magnitude, differences from zero at each episode start, then uses signed folding and Rice coding. Nine mode bits cover step, quantizer and Rice parameter. CAL selected linear reconstruction. Douglas–Peucker splits at the largest vertical residual. Each episode sends fixed-count knots with 10-bit interior positions and quantized magnitudes including endpoints. TRAIN supplied the 99.95th percentile upper limit. CAL selected 3, 3 and 4 amplitude bits at 1,024, 2,048 and 3,072 bits.
- **VQ.** TRAIN-only Lloyd fitting uses 5,632 eight-sample blocks and 16, 256 or 4,096 words. All arms at each rate share one codebook. The 256 fixed-width indices consume the full cap. The method and cap are fixed for each comparison. No adaptive table, target information or state accompanies the indices. Waveform minimizes squared error, ThresholdLocal minimizes summed absolute rank error, and PeakAware adds four times the squared minimum and maximum errors as selected on CAL. CAL selected ThresholdLocal initialization at 2,048 bits and Waveform at both secondary rates.
- **Sweep.** Each episode has 128 forward decisions. Before the sweep the reverse minimum over forcing positions gives the first reset in each initialized suffix. The signed cost is the sum of 1−2y before that reset. The cached score includes prefix errors, exact eight-sample errors, the suffix cost from state zero and the signed correction for active ending bits. Generic replay shares the fixed prefix then explicitly simulates every candidate and every remaining sample without the identity. Both visit every word once per coordinate and take the first minimum. Exhaustive tests cover lengths 1 through 6, five inputs including both threshold equalities, all binary targets, every cut and both starting states.

## Timing and verification

Synchronized wall times in seconds. Replay ratios divide generic time by cached time. The cached benchmark includes building the cache and a duplicate score output, with permutation generation disabled. The actual matched experiment computes both tensors with permutations enabled. Single timings on a shared GPU are sensitive to workload and batch size.

| Subjects | Bits | Candidate scores | Cached | Generic | Ratio | Max absolute difference |
|---|---:|---:|---:|---:|---:|---:|
| All 9 CAL | 2,048 | 589,824 | 0.153721 | 0.267542 | 1.740× | 0 |
| All 9 CAL | 1,024 | 36,864 | 0.155402 | 0.138958 | 0.894× | 0 |
| All 9 CAL | 3,072 | 9,437,184 | 0.153935 | 3.199859 | 20.787× | 0 |
| DEV 1633–1634 | 2,048 | 131,072 | 0.155212 | 0.141635 | 0.913× | 0 |
| DEV 1633–1634 | 1,024 | 8,192 | 0.150783 | 0.137357 | 0.911× | 0 |
| DEV 1633–1634 | 3,072 | 2,097,152 | 0.152674 | 0.600530 | 3.933× | 0 |

Main screening ran on 2026-12-28 from 00:15:26.547846 to 00:16:29.000785 UTC on GPU 1, NVIDIA A800-SXM4-80GB, UUID 99d5530c-0a5c-980d-e8f8-e0b068477acf. PyTorch 2.11.0+cu128 supplied tensors and reductions. NVRTC compiled the candidate kernel on the current PyTorch CUDA stream. Peak allocated tensor memory was 2,078.98 MiB. The 21-arm DEV sweep took 0.342671, 0.267084 and 2.703023 seconds at 2,048, 1,024 and 3,072 bits.

| Stage | Wall seconds | CPU seconds | GPU interval seconds |
|---|---:|---:|---:|
| Main screen through metrics | 62.452910 | 61.730953 | 57.775451 |
| Separate wire validation | 24.051716 | 23.426479 | 0.338136 |

The main GPU interval runs from device initialization through the final synchronization, including CPU coding while the GPU was idle. Validation times the codebook rebuild on GPU. These are elapsed intervals, not hardware kernel occupancy. The separate validator regenerated all three codebook hashes and decoded every saved stream using only receiver-visible configuration and bits. Direct numerical relay simulation reproduced every total and both group counts. See `wire_validation.json`.

Preflight work is separate from these measured runs. It included eligibility checks, TRAIN/CAL smoke tests, an unsuccessful Triton build due to missing Python headers, and an initial CUDA context load failure before any DEV scoring. The latter was fixed by allocating a PyTorch tensor before loading the module. Individual preflight CPU and GPU times were not instrumented. From the first environment check at 00:10:51 UTC through completed validation before 00:17:05 UTC, less than 6.24 minutes elapsed, including development and preflight. The experiment ran serially with single-thread CPU math and one visible GPU. Both resource limits had substantial margin.

## Reproduction and artifacts

Run in this experiment directory using the specified frozen runtime. Keep Python assertions enabled.

```bash
export CUDA_VISIBLE_DEVICES=1
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$PY" -B run_r14_p1.py
"$PY" -B validate_wires.py
```

The primary evidence files are [summary metrics](summary_metrics.json), [all participant streams](per_subject_results.csv), [rate comparison](rate_comparison.csv), [permutation audit](permutation_audit.csv) and [memory groups](memory_quartile_results.csv). [Eligibility](eligibility.json), [thresholds](thresholds.json), [relay holds](memory.json), [calibration](calibration.json), [wire bits](wire_bits.json) and [validation](wire_validation.json) support reproduction. The data support a DEV screening decision only.
