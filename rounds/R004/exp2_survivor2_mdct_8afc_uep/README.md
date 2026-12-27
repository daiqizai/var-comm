# R004-EXP2 · Weak-speaker recovery under RVQ

## Dev result

**Veto at B1.** The dev run covered 28 pairs, 56 speakers and 1,568 distinct files. The holdout remained sealed. `all_7_holdout_unlock_gates_passed` is false.

Neither wideband comparator passed admission at all three depths. TradBest is undefined. The tables show diagnostic comparisons for both variants. The unsuffixed contrasts in the JSON use T_Energy for diagnosis only.

### Strong-source admission at −18 dB

| Codec | Gain | Correlation | RMS bias (dB) | 4–8 kHz correlation | Pass |
|---|---:|---:|---:|---:|:---:|
| EnCodec_Bypass_DE | 0.968 | 0.975 | -0.063 | 0.027 | No |
| EnCodec_2 | 0.785 | 0.850 | -0.736 | -0.002 | No |
| EnCodec_4 | 0.869 | 0.910 | -0.419 | 0.006 | No |
| EnCodec_8 | 0.926 | 0.951 | -0.240 | 0.014 | No |
| T_Energy_2 | 0.840 | 0.850 | -0.104 | 0.098 | No |
| T_Energy_4 | 0.917 | 0.924 | -0.067 | 0.220 | No |
| T_Energy_8 | 0.955 | 0.961 | -0.056 | 0.416 | Yes |
| T_Mask_2 | 0.796 | 0.806 | -0.115 | 0.297 | No |
| T_Mask_4 | 0.886 | 0.895 | -0.093 | 0.520 | Yes |
| T_Mask_8 | 0.926 | 0.936 | -0.093 | 0.714 | Yes |

### Paired estimates and 95% intervals

The EnCodec interaction I was 0.1506 [0.1331, 0.1679]. The continuous bypass had D = 0.1426.

| −18 dB contrast | Against T_Energy | Against T_Mask |
|---|---:|---:|
| J | -0.1392 [-0.1754, -0.0968] | -0.0291 [-0.0598, 0.0025] |
| J_S | -0.1260 [-0.1685, -0.0769] | -0.0183 [-0.0551, 0.0192] |
| J_env | -0.2463 [-0.3136, -0.1778] | -0.1215 [-0.1742, -0.0679] |
| Q | 0.0564 [0.0358, 0.0763] | 0.0564 [0.0358, 0.0763] |
| Recovery interaction | -0.2394 [-0.2834, -0.1939] | -0.0053 [-0.0174, 0.0072] |
| 8AFC K2 advantage for traditional codec | -0.1964 [-0.3214, -0.0893] | -0.1071 [-0.1964, -0.0357] |
| 8AFC interaction | 0.0179 [-0.1250, 0.1429] | -0.0357 [-0.1607, 0.0893] |

Mean recovery was 1.0000 for raw, 8.57e-19 for strong alone, 0.0000 for silence and -0.0012 for mismatch. Strong-only Top-1 was 0.3214 [0.1607, 0.4821] against chance 0.125. The control checks failed.

The strong-only receiver hit 1/16 on Mini-LibriSpeech and 17/40 on AudioMNIST. All 40 AudioMNIST target lists use the digit order 0 through 7, including both members of each pair. Each foil list uses four digits. Shared content and list structure can make the true candidate predictable even without the weak signal. File disjointness alone cannot remove that cue. The 8AFC results cannot establish weak-content recovery here.

### Channel diagnostics

Out-of-fold detector AUROC was 0.8017. The differences below average over the channel grid.

| Strong weight | Blind − fixed | Oracle − fixed | Blind − shuffled |
|---:|---:|---:|---:|
| 0.5 | -0.0039 [-0.0049, -0.0028] | -0.0034 [-0.0044, -0.0022] | 0.0005 [0.0001, 0.0009] |
| 0.7 | -0.0041 [-0.0050, -0.0031] | -0.0038 [-0.0049, -0.0027] | 0.0001 [-0.0001, 0.0003] |
| 0.3 | -0.0042 [-0.0054, -0.0031] | -0.0026 [-0.0036, -0.0016] | 0.0018 [0.0008, 0.0028] |

Maximum absolute reconstruction error was 3.331e-15. Maximum sign-scramble energy error was 3.908e-14. The first four pair records reproduced preflight exactly apart from the stage label. The independent dev report check gave a maximum absolute difference of 1.78e−15.

## Reproduction

Use Python 3.10 with NumPy 2.2.6, SciPy 1.15.3, SoundFile 0.14.0, scikit-learn 1.7.2, PyTorch 2.7.1+cu128 and Transformers 4.49.0. Run from this directory. Set `DEV` to the certified dev JSON, `MODEL` to the local 24 kHz EnCodec directory and `RAW` to the designated local R004_exp2 output directory. Keep raw data outside the public tree.

```bash
export CUDA_VISIBLE_DEVICES=3 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$RAW" XDG_CACHE_HOME="$RAW/cache" HF_HOME="$RAW/cache/hf"
export CUDA_CACHE_PATH="$RAW/cache/cuda" CUBLAS_WORKSPACE_CONFIG=:4096:8
python3.10 -B test_exp2.py -v
python3.10 -B run_exp2.py --manifest "$DEV" --encodec_dir "$MODEL" --out_dir "$RAW" --preflight
python3.10 -B verify_exp2.py --out_dir "$RAW" --preflight
python3.10 -B run_exp2.py --manifest "$DEV" --encodec_dir "$MODEL" --out_dir "$RAW"
python3.10 -B verify_exp2.py --out_dir "$RAW"
```

The runner checks the certified manifest hash, its R003 parent digest field, all source hashes, speaker identity, candidate disjointness and the 8/20 corpus and four-fold counts. The certification of R003 target identity comes from the supplied manifest. No separate parent manifest was opened. Each segment is trimmed at 1.5% peak with 20 ms margins, concatenated, resampled to 24 kHz, truncated or repeated to 48,000 samples and scaled to RMS 0.08. All 16 candidates use the same peak-safe pair gain from the two targets. The legacy other-speaker foil fields are ignored.

Stage 4 rejects the sealed path component before filesystem access and disallows symlinks in supplied paths. Confirmation requires a separate invocation with both `--stage 5` and `--allow_holdout_confirm` and a positive dev decision before opening any confirmation input. There was no confirmation invocation.

## B1 · Intervention and admission

The MDCT is a 100-block circular orthogonal transform with a 480-sample hop, a 960-sample sine window and orthonormal folded DCT-IV. Periodic overlap cancels aliasing at both endpoints. Four frames form one of 25 units. The 16 Bark-like bands span 0–12 kHz, with boundaries at 4 and 8 kHz. Each real packet includes 1 mode bit, an 11-bit envelope reference, 8 bits of global RMS and 25 sets of eight DCT-II log-RMS coefficients at 6/5/4/3/3/3/2/2 bits. This costs exactly 720 bits. The 375, 750 and 1,500 byte packets carry 2,280, 5,280 and 11,280 remaining bits. The decoder derives every field width from the header and packet length. Sparse cells transmit signed peak locations and levels. Dense cells use signed deadzone levels in implicit order.

T_Energy distributes bits proportionally to reconstructed total cell energy with saturation. T_Mask uses an asymmetric spreading kernel on reconstructed mean-square band energy, a frequency floor plus 0.08 times the global mean density and spreading weight 0.25. Reverse water filling minimizes the modeled weighted squared error with a factor of `2^(-2 bits/dimension)`. Both variants redistribute fractional pulses and assign integer remainders deterministically. The mask floor was calibrated on the first four development pairs, which are included in the full result. The narrow control is the R003 deadzone codec. The neural bypass passes the continuous encoder output directly to the decoder. RVQ depths share an eight-layer encoding after a native prefix check.

Both speakers take both roles at −12, −18 and −24 dB. For target u and interferer v, the strong response is half the difference of decoded `±u + av`, and the weak response is the difference of decoded `v ± au` divided by 2a. Project onto u and normalize by its squared norm. The isolated denominator uses the same signed procedure on `±au`. Strong correlation, RMS bias and 4–8 kHz correlation compare the strong response with u. Admission requires mean gain and correlation at least 0.70, absolute mean RMS bias at most 1 dB and mean band correlation above 0.30 at each of K = 2, 4, 8.

For phase-insensitive gain, subtract the zero-target baseline in the space of frame-band magnitudes for each sign, concatenate both differences, and project onto the corresponding uncompressed differences. The baselines are av for strong and v for weak. This avoids the cancellation of a direct plus-minus magnitude difference under sign symmetry. Both STFT analyses use 25 and 100 ms Hann windows, 50% overlap and six bands split at 250, 500, 1,000, 2,000 and 4,000 Hz.

At −18 dB, D = G_strong − G_weak, S = 1 − G_weak / max(G_strong, 1e−6), I = D₂ − D₈, and J = I_neural − I_traditional. Analogous contrasts use S and D_env. Equivalence requires the whole interval within ±0.03. Each scramble uses one shared diagonal sign sequence for both speakers, with seeds 171 and 318. L subtracts the mean scrambled I from natural I and Q subtracts traditional L from neural L. The traditional comparator is the admitted MDCT variant with largest mean I. When neither qualifies, TradBest is null and the largest-I variant supplies descriptive contrasts only. Both variants are reported separately.

## B2 · Single-mixture recovery

Each positive mixture is encoded once per representation and decoded once per depth. The receiver reads only this waveform and the candidate bank. B1 reuses the identical decode. The offline evaluator projects the decoded waveform and scaled weak stem off the clean strong stem separately in each complex time-band block. It sums twice the real residual inner product and divides by the sum of squared residual norms over both resolutions. Empty blocks contribute zero. AUC_R is the equal-weight mean over the seven requested SIRs. AWGN has the exact measured mixture MSE for its corresponding neural depth. The mismatch control substitutes the first disjoint same-speaker foil in the mixture while retaining the original reference.

Blind scoring applies 0.97 pre-emphasis, then averages the 12 centered, unit-norm STFT magnitude correlations. M subtracts the largest foil score. Ties count against the target. Every candidate score is in the local log. AudioMNIST targets contain eight source files and foils contain four. The certified lists and preprocessing are preserved. Interpret the pure-strong control alongside potential differences in duration and repetition. Control checks use exact raw and silence identities, absolute strong recovery below 0.02, absolute mean mismatch below 0.02 and inclusion of 1/8 in the pair-bootstrap interval for strong-only accuracy.

## B3 · Exact channel and policy comparison

A depth costs 1,500 bits per layer before byte rounding. All single-tier depths 2 through 8 and all ordered thresholds for the specified 2+2 and 2+2+4 layer partitions are enumerated. Action names give cumulative depth @ minimum received packets. There are 37 single-tier and 32 two-tier fixed actions. Reserving one byte per packet for the mode nibble and CRC nibble leaves 33 single-tier and 32 two-tier adaptive actions. Only two choices need signaling at a given channel setting. The model charges for the header and evaluates ideal MDS recovery by count. No channel simulation or physical parity encoder is needed. The smallest three-tier payload is 32 + 32 + 63 = 127 bytes, so neither ledger admits a triple.

The grid key is burst length followed by loss percent, with zero for independent losses. A stationary good/bad chain emits delivery/erasure deterministically. Bad-to-good probability is 1/L and good-to-bad probability is p/((1−p)L). Dynamic programming gives all 13 survival probabilities. Each cell includes the complete fixed-utility vector in the insertion order of the fixed ledger. A lost base yields zero. Single utility clips clean gain, and overlap utility mixes separately clipped strong gain and recovery. Weight keys give the strong share. The single/overlap prior is 0.7/0.3.

The detector sees only waveform periodicity, spectral flatness, energy and modulation statistics. Scaling and logistic regression are fitted on the three training folds. A 0.5 threshold selects the state. The blind and shuffled policies also choose the two per-state actions on training folds only. The full-development fixed frontier and label oracle optimize expected utility separately at each channel setting. The shuffled control permutes predictions once with the experiment seed. Aggregate differences average all 24 settings equally.

## Decision and audit scope

The two directions are averaged before resampling 28 pairs with replacement 10,000 times using seed 20261228. Intervals use the 2.5th and 97.5th percentiles. They condition on the observed comparator, policy fits and action choices. The full grid is measured for diagnosis. Only the cumulative decision can advance a claim.

The permitted R003 references do not contain R004-S3 §3.5. The seven reported checks group the supplied criteria into admission, J lower bound ≥ 0.05, positive envelope interaction, recovery interaction lower bound ≥ 0.05, retrieval lower bound ≥ 0.05 on either stated contrast, and two provisional B3 checks. Those last checks require positive lower bounds against fixed and shuffled policies at equal utility weights averaged over channels. They are working assumptions. The official seven-condition mapping remains uncertified. Stage 5 stays disabled.

The independent verifier checks every logged trial, the raw digest, arithmetic identities, score ranks, byte ledgers and all report fields. It uses bootstrap multiplicities, separate policy refits and explicit enumeration of all 4,096 packet histories. It evaluates the saved observations without rerunning the neural model. The CPU tests also check direct MDCT basis values, endpoint impulses, identity metrics and decoding all six packet types in a fresh interpreter.
