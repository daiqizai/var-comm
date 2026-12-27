# R004-EXP1 · Cand-R4-1

## Development verdict

**No tested rescue passes all six gates.** Conditional guidance accounts for the largest of the four high-conflict losses on SVHN-New. Switching the likelihood denominator alone leaves the negative γ = 1 slope in place. The idealized slope law predicts the direction of the change with guidance, but its magnitude differs from the measured Reader slopes.

All four matched cells have 900 independent evaluation pairs, 86,400 observations and 100% identifiability. The maximum absolute error in Λ = L* + S is 1.49 × 10⁻¹⁴. The table shows β_S in Reader logit units.

| Domain and link | Direct | γ = 0 | γ = 0.5 | γ = 1 | γ = 1.5 | γ = 2 | VarMatched 0 | VarMatched 1 | Projection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SVHN-New AWGN | 0.155 | 0.180 | −0.172 | −0.692 | −1.089 | −1.307 | 0.180 | −0.726 | −0.286 |
| SVHN-New fading | 0.082 | 0.099 | −0.239 | −0.746 | −1.106 | −1.303 | 0.100 | −0.757 | −0.465 |
| MNIST AWGN | 0.225 | 0.283 | −0.006 | −0.472 | −0.903 | −1.191 | 0.283 | −0.506 | −0.096 |
| MNIST fading | 0.133 | 0.172 | −0.110 | −0.549 | −0.923 | −1.158 | 0.172 | −0.557 | −0.282 |

**MNIST is diagnostic only (OOD_ENCODER_COLLAPSE).** Its clean and codec top-1 accuracies were 82.56% and 69.22%, below 95% and 85%. SVHN-New reached 91.50% and 75.00%. The 5.78 pp codec gap met the 10 pp cap. The two MNIST absolute thresholds failed. Calibration-only inversion reduced MNIST codec accuracy from 69.22% to 65.56%.

### High-conflict SVHN-New

Each row below measures the same rare observations through all stages. Losses are signed percentage points. The final column is binary accuracy.

| Channel | Rare rows | Clean | Rendering loss | Channel loss | Unconditional loss | Conditional loss (95% CI) | γ = 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AWGN | 4,737 | 97.76% | 8.00 | 30.69 | 0.44 | 46.46 [44.84, 48.02] | 12.16% |
| Fading | 4,765 | 97.94% | 7.93 | 34.92 | −0.23 | 44.72 [43.15, 46.35] | 10.60% |

On AWGN the calibrated stepwise projection beat time sharing at matched F by 6.22 pp (one-sided lower bound 4.99 pp). Its rare accuracy and perceptual retention lower bounds were only 43.05% and 43.36%. On fading, the selected variance-matched γ = 0 had a rare lower bound of 54.37% and worse F than Direct, outside the mixing segment. The fading Wiener baseline reached a retention point estimate of 50.72% but its lower bound was 47.60%, and its non-conflict loss was 1.07 pp.

### SVHN-New deployment at 256 uses and 256 energy units

The 112 frames per channel use natural forward observations. Rare here means the positive context digit across all S values. Aggregate ten-way accuracy can therefore favor a different arm from the matched rare-cell test.

| Receiver | AWGN top-1 | AWGN rare | Fading top-1 | Fading rare | Mean steps |
|---|---:|---:|---:|---:|---:|
| Direct | 34.32% | 35.59% | 18.53% | 18.73% | 0 |
| γ = 2 | 81.58% | 60.05% | 74.33% | 41.95% | 12 |
| Selected rescue | 57.92% | 50.85% | 21.15% | 17.68% | 12 |
| Local CSI | 41.24% | 37.29% | 19.64% | 19.00% | 3 |
| Random four | 40.23% | 39.71% | 18.92% | 18.21% | 3 |
| Conflict only | 41.18% | 37.53% | 19.81% | 19.26% | 3 |
| CSI only | 40.51% | 37.53% | 19.53% | 19.53% | 3 |
| Shuffled CSI | 41.35% | 37.29% | 19.75% | 19.00% | 3 |
| Fixed even, 32 bits | 55.36% | 55.69% | 39.90% | 41.16% | 0 |
| All slots, 64 bits | 75.00% | 76.76% | 59.43% | 60.95% | 0 |

Calibration selected all-slot digital protection on both links. It achieved the highest rare top-1 while γ = 2 led overall. Local CSI minus random routing was +1.00 pp on AWGN (95% CI −0.50 to +2.40) and +0.73 pp on fading (−0.11 to +1.62). Neither interval excludes zero. Shuffling CSI changed the local comparison by just 0.11 pp on each link.

### Verification record

The independent verifier passed preflight (maximum absolute difference 1.33 × 10⁻¹⁴) and development (3,906 numerical comparisons, maximum absolute difference 3.11 × 10⁻¹⁴). Worst frame energy error was 5.69 × 10⁻¹⁴. The checkpoint digest was unchanged. The development summary SHA256 is `c7088f1a2507048100e0afe52a93fb525be8e5c04fa73e47ba320f2905805327`. No Stage 5 data was accessed.

## Reproduce the development experiment

Use Python 3.11 with PyTorch 2.5.1+cu121, NumPy 1.26.4 and SciPy 1.17.1. Run from this directory. Set `RAW` to the designated R004_exp1 output directory, `DEV` to the certified development JSON, `SVHN` to the training MAT file, `MNIST` to the directory containing both compressed t10k IDX files, and `CKPT` to the frozen R001 checkpoint directory. Keep the R001 reference directory in its original location relative to this directory.

```bash
export CUDA_VISIBLE_DEVICES=3 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir -p "$RAW/tmp"
export TMPDIR="$RAW/tmp" XDG_CACHE_HOME="$RAW/tmp" CUDA_CACHE_PATH="$RAW/tmp/cuda"
common=(--svhn_train_mat "$SVHN" --mnist_dir "$MNIST" --ckpt_dir "$CKPT" --out "$RAW")
python -u run_exp1.py "${common[@]}" --manifest "$DEV" --preflight > "$RAW/preflight.log" 2>&1
python verify_exp1.py --out "$RAW" --preflight
python -u run_exp1.py "${common[@]}" --manifest "$DEV" > "$RAW/dev.log" 2>&1
python verify_exp1.py --out "$RAW"
```

Preflight uses 32 pairs per split and domain. The full run writes calibration decisions and matrices to `dev/calibration_lock.json` before reading evaluation images. The summary binds the lock, inference code, certified manifest, reference receiver and checkpoint by SHA256. Keep the raw directory outside version control. Raw NPZ files hold pair indices, observations, channel states, truth, per-arm outcomes and frame logs. For each matched or deployment arm the columns are the plus-minus logit gap, feature distance and ten logits. Digital logits are soft channel scores. Their feature distances come from the analog rendering.

The verifier uses NumPy and the standard library independently of the model and reporting modules. It replays statistics from the saved predictions, including cluster resampling, calibration choices, digital decoding, PCA recovery, routing and energy accounting. The tolerance applies to this statistical replay. GPU inference can change slightly with kernels and batch shape.

### Stage 5 only

Development rejects locked paths and requires the exact development manifest digest. A separate confirmation invocation uses the same `common` arguments with `--allow_holdout_confirm --holdout_manifest "$CONFIRM" --frozen_lock "$RAW/dev/calibration_lock.json"` and omits the development manifest. It validates the lock against the public summary and code, exclusively creates a one-shot marker before loading confirmation data, skips calibration, and writes only under `confirm/`. The expected schema is one row list per domain with the same row fields and a key beginning with the domain name and containing holdout or confirm. This interface has not been run on confirmation data.

## Measurement choices

* R001 weights remain in evaluation mode with gradients disabled. Reading the four state dictionaries checks the backbone source hash. Development checks each selected source image, label and digest, split disjointness, and SVHN training-image hash exclusion. Exclusion against the original test archive relies on the certified manifest. The archive was outside the permitted inputs.
* The R001 pair construction with seed 41704 uses all 45 unordered digit combinations, with 10 and 20 repeats on calibration and evaluation. Lifting the original 17-repeat cap gives 450 and 900 disjoint pairs. Each pair supplies both orientations and all 48 combinations of S, L* and σ. The positive digit is rare. Truth is drawn with probability sigmoid(L*). A binary tie goes to the positive digit. Health uses ten-way top-1 for the gate and reports pairwise accuracy separately. MNIST uses bilinear resizing with align_corners disabled and three replicated channels. Inversion is calibration-only.
* C0 uses unit gains. C1 draws eight independent exponential powers, repeats each amplitude on two coordinates and zeros a circular run of two adjacent blocks. With d = H(z₊ − z₋)/σ and u = d/‖d‖, the matched observation is H(z₊ + z₋)/2 + σ[(I − uuᵀ)ξ + u(L* + S)/‖d‖]. This fixes the log-likelihood ratio while retaining perpendicular Gaussian noise. The runner stops on a non-identifiable observation to avoid silently changing the balanced grid.
* All arms share the observation, context and target. Direct decodes Y. Diffusion starts at v = Y with 12 equal angle steps from atan(σ) to zero and η = tan(t). The R001 formula is εᵤ + γ(ε꜀ − εᵤ) − η Hᵀ(Y − Hv)/σ². γ = 0 uses the ten-digit score with zero context, γ = 1 uses the conditional score alone, and γ = 2 doubles the score difference. The sweep and deployment use true σ. The additional AWGN control calls R001's fixed-σ default verbatim at 1.05. The variance-matched denominator is σ² + η²h² per coordinate. Stepwise projection takes the γ = 1 prior step p, then minimizes ‖v − p‖² + w‖Y − Hv‖² with w = τ η(η − η_next)/σ² and τ in {0.25, 1, 4}.
* β_S and β_L are OLS coefficients for the frozen Reader gap on S and L* with an intercept, pooled over orientations and noise levels. The balanced grid makes the centered columns orthogonal. Under the idealized log-odds law Λ − γS, substitution gives L* + (1 − γ)S. This predicts −1 at γ = 2. The observed logit units need not follow that law. The four signed losses use identical rare observations at S = 3.6 and L* = 2, including their clean and codec readouts. Negative losses indicate gains.
* F averages one minus cosine similarity of frozen Reader features to the transmitted clean image across the whole grid. The summary also records rare-cell F. For Wiener filtering, calibration covariance C gives CHᵀ(HCHᵀ + σ²I)⁻¹Y. Calibration searches radius-four normalization on/off and unsharp strengths {0, 0.25, 0.5, 1} using a 3×3 local mean. Wiener and projection maximize rare accuracy minus F. Among generation alternatives to γ = 2, the calibration score adds 0.25 times perceptual retention clipped to [0, 1], with zero bonus when the reference has no positive gain. These utility weights are implementation choices.
* Random time sharing uses one uniform coin per observation and thresholds q = 0, 0.1, …, 1 for switching from Direct to γ = 2. The expected line interpolates both endpoints per observation. At matched F the exact mixing probability is ρ_P. No extrapolation is credited. If the reference fails to improve F or a resample falls outside the segment, that resample contributes the worst possible accuracy difference of −1 to the hull bound. A missing point comparison is reported as null.
* Each interval uses 2,000 paired multinomial resamples of entire image pairs or entire frames, seed 41804. The one-sided lower bound uses the fifth percentile and the two-sided interval uses the 2.5th and 97.5th. The six tests require rare LCB ≥ 0.55, retention LCB ≥ 0.50, excess LCB ≥ 0.03, zero extra uses, at most 12 steps and 24 branch evaluations, and at most 0.01 point-estimate accuracy loss against γ = 2 on S = 0, L* = 2 across both truths. The Direct comparison is also reported. Single-branch arms take 12 evaluations, dual-branch arms take 24. The two endpoints appear as internal checks.

## Natural deployment

Each channel uses an independent random permutation of SVHN images without replacement, dropping the final incomplete frame. There are 56 calibration frames and 112 evaluation frames per channel. For every block, S and σ are independently uniform on their grids. The context pairs the observed label with a uniformly sampled different digit and assigns the true digit to the rare position with probability sigmoid(−S). This creates the shared binary prior for the experiment. No matched L* enters the forward link. Every method sees the same noise and gains within a channel. Top-1 accuracy is the primary deployment measure.

The local gate ranks blocks by 1/(1 + |gap|) + 1[gap ≥ 0] S/3.6 plus a calibrated weight times mean σ²/(σ² + h²). The gap comes from Direct. Weights in {±1, ±2, ±4} maximize calibration top-1 minus F. Ablations drop either term, shuffle CSI within frames, or use a seeded random ranking. Each route actually runs the selected generator on just four blocks and uses Direct elsewhere. Routing does not inspect truth. The budget is three steps per block on average. The summary counts Score calls separately.

The digital sender takes the clean Reader argmax. An extended (8,4) Hamming code maps the four bits to eight unit-energy BPSK symbols. The other eight uses carry the centered top-eight calibration PCA projection normalized to energy eight. Calibration cross-covariances of the latent and normalized projection give an affine LMMSE reconstruction conditional on gains and noise. The receiver overrides classification by maximum likelihood over the ten valid codewords, or the two context digits for binary accuracy. Digital facts never enter the feature metric. Even-slot protection uses 32 information bits per frame and sends ordinary latents in the other eight slots. Protecting every slot uses 64 information bits. Both schedules need zero index bits and spend exactly 256 real uses with total energy 256. Calibration selects by top-1 minus F and the 32-bit baseline remains separately visible.
