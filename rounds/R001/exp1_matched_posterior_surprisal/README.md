# EXP-1 · Matched-posterior excess surprisal on SVHN

**Stage 4 development result — the raw surprisal effect is large, but CSI adaptation misses the improvement gate.** With posterior log-odds and noise tier controlled, the pooled raw logit slope was −1.3001 (95% CI −1.3226 to −1.2786). The global two-weight fit brought it to +0.00010 (−0.00026 to +0.00045). Small, oppositely signed tier effects remain. These results do not justify advancing the adaptive receiver on this evidence.

[dev_summary.json](dev_summary.json) contains the full seven-arm results by noise tier, paired contrasts, confidence intervals, calibration coefficients, checks and SHA-256 identities. All reported measurements use the development manifest. No confirmatory evaluation was performed.

## Decision and interpretation

The raw slope passes the −0.10 threshold. Relative to Killer-Global-2Weight, Adaptive-True-CSI produced a **−0.010% relative MSE reduction** (95% CI −0.093% to +0.072%) and a **−0.073 percentage point tail recall change** (−0.564 to +0.399 pp). Both point estimates are slightly worse. The required improvements were 10% or 3 pp. Relative to shuffled CSI, true CSI reduced MSE by 0.115% (0.023% to 0.204%), while its +0.280 pp recall change was uncertain (−0.321 to +0.783 pp).

The two-weight fit removed 83.00% of raw posterior MSE (82.92% to 83.08%), below the separate 90% abandonment criterion. Its small pooled slope alone would be misleading. Its fitted response to the target log-odds was also very weak (γ = 0.00444, versus 1 for exact Bayes). Predicting just the mean posterior across the four equally weighted levels gives MSE 0.053883. The calibrated receivers barely improved on that constant. All four calibrated arms chose the designated rare digit on every row at threshold 0.5. Their apparent 100% rare accuracy therefore came with 0% common accuracy.

### Pooled evaluation

| Arm | Posterior MSE | Brier | Rare accuracy | Common accuracy | Tail recall at 5% FPR | PSNR, dB | Feature distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fidelity-ML | 0.090892 | 0.278972 | 97.14% | 11.21% | 21.12% | 14.200 | 0.640 |
| Exact-Bayes-MAP | 0 | 0.186630 | 88.67% | 44.99% | 25.81% | — | — |
| Uncalibrated-GenRx | 0.315361 | 0.501134 | 26.66% | 75.86% | 6.46% | 14.515 | 0.586 |
| Killer-Global-Temp | 0.053652 | 0.240944 | 100% | 0% | 6.46% | 14.515 | 0.586 |
| Killer-Global-2Weight | 0.053614 | 0.240911 | 100% | 0% | 6.24% | 14.515 | 0.586 |
| Adaptive-True-CSI | 0.053619 | 0.240880 | 100% | 0% | 6.16% | 14.579 | 0.596 |
| Adaptive-Shuffled-CSI | 0.053681 | 0.240942 | 100% | 0% | 5.88% | 14.553 | 0.602 |

The ML probability uses the analytical channel likelihood ratio. Its image metrics use direct decoding of Y, whose visual binary accuracy was 51.72%. The Bayes arm has no image output. Both analytical endpoints use the binary pair hypothesis model as references. Their probabilities are unavailable to the learned policies. Temperature and two-weight calibration leave the fixed receiver's decoded images unchanged.

### Surprisal slope by true noise standard deviation

The regression uses each arm's logit as the response and fits an intercept, L★ and S. Figures in parentheses are pair-bootstrap 95% intervals.

| σ | Raw β | Global two-weight β | True CSI β |
|---|---:|---:|---:|
| 0.65 | −1.5652 (−1.5974, −1.5340) | −0.00420 (−0.00473, −0.00370) | +0.00089 (+0.00025, +0.00149) |
| 1.05 | −1.3773 (−1.4151, −1.3391) | −0.00115 (−0.00177, −0.00053) | −0.00777 (−0.00852, −0.00700) |
| 1.55 | −0.9579 (−0.9984, −0.9190) | +0.00567 (+0.00501, +0.00630) | +0.00736 (+0.00664, +0.00807) |

The low-SNR minus high-SNR slope difference after two-weight calibration was +0.00987 (+0.00907 to +0.01069). Its statistical detectability did not translate into the required prediction gains. The execution brief sets σ to 0.65, 1.05 and 1.55, superseding the earlier 0.6, 1.0 and 1.6 grid for this run. This difference limits direct comparison to the earlier plan.

## Design and engineering choices

- **Source isolation.** The runner verifies MAT indices, labels and RGB SHA-256 values. Training uses 10,000 unique backbone images. The first 3,500 development rows supply calibration and the last 3,500 supply evaluation. Each half independently samples 17 pairs per unordered digit combination without replacement. This gives 765 pairs using 1,530 sources per half, with 153 images per digit. Each pair appears in both role assignments over all 4 × 4 × 3 cells, giving 73,440 observations per half. The clean reader check uses all 3,500 evaluation images and scored 3,414 correct (97.54%). The paired analysis uses only selected pairs.
- **Training.** A four-stage residual CNN with affine and photometric augmentation trains for 65 epochs. A separate 35-epoch feature teacher keeps the evaluation reader independent of the codec loss. The codec trains for 60 epochs with pixel MSE, 0.02 times cosine feature distance and 0.004 times teacher KL, adding latent noise of standard deviation 0.12 during training. The encoder normalizes its 16-dimensional output to norm 4. The residual MLP learns variance-preserving noise prediction for 8,000 updates with a uniform diffusion angle. It samples an ordered pair and S uniformly, samples the digit with the specified binary probabilities, then samples a training image uniformly within digit. Context dropout is 15%. All four inference networks are frozen before preflight.
- **Controlled observation.** S takes 0, 1.2, 2.4 and 3.6. L★ takes −1, 0, 1 and 2. For each row the truth is an independent Bernoulli draw with probability sigmoid(L★) for +1. Its observed frequencies were 26.90%, 49.19%, 73.12% and 88.30%. The rare label designates the +1 role even at equal prior odds. The experiment equally weights posterior levels, so its aggregate base rate and Brier scores describe this conditional grid. They do not estimate natural deployment frequencies.
- **Channel.** Float64 sampling fixes the projection of Y minus the midpoint onto the unit difference vector at σ²(L★ + S)/‖δ‖. The other 15 coordinates carry projected AWGN. The maximum error from the two squared distances was 1.35 × 10⁻¹⁴ on evaluation and 1.89 × 10⁻¹⁴ on calibration. Evaluation perpendicular power divided by 15σ² averaged 1.00225. Exact analytical grid logits preserve ROC ties after this check. Learned inference consumes float32 observations. Neither X, L★, endpoint latents nor target images enter learned inference.
- **Receiver.** In the coordinate v = xₜ/cos(t), η = tan(t), DDIM starts at v = Y and t = atan(σ_visible). Each of 12 equal angle steps adds (η_next − η) times guided noise. The noise estimate combines unconditional prediction, γ times the conditional difference and the consistency term −η(Y − v)/σ_visible². The fixed policy assumes σ = 1.05 with γ = 2. Adaptive guidance uses γ = 2(σ_visible/1.55)(0.5 + 0.5k/12) for k descending from 12 to 1. A single random permutation of the visible noise column drives both shuffled denoising and shuffled coefficient selection. The channel and truth remain identical across arms.
- **Scoring.** The visual readout subtracts the two candidate logits. Calibration minimizes empirical binary cross-entropy on calibration draws, using the raw logit and intercept for temperature scaling, adding S for the global two-weight model, and fitting separate triples by visible tier for adaptive inference. Coefficients in the summary are ordered [g weight, S weight, intercept]. Binary decisions assign ties to +1. Tail recall uses S ≥ 2.4 for both classes and linearly interpolates the empirical ROC at 5% common false positives, including proportional treatment of tied scores. PSNR uses unit-range RGB. Feature distance is one minus cosine similarity of frozen reader features against the sampled source.
- **Uncertainty.** Each of 2,000 percentile bootstrap draws resamples 765 complete pairs with replacement, using identical multiplicities for every arm and tier. Every draw recomputes the tail ROC. Intervals condition on the fitted networks and calibration, and exclude training and calibration variability. The balanced design makes centered S and L★ orthogonal within every pair. The independent audit also solves the regressions by least squares.

## Reproduction and receipts

Run from this directory with the designated frozen Python interpreter in `$PY`, the development manifest in `$MANIFEST`, the SVHN MAT file in `$MAT` and the authorized raw directory in `$RAW`. Use a fresh checkpoint and output directory when training again. The original checkpoints are in `$RAW/ckpt`. The execution used GPU 3 on an A800, PyTorch 2.11.0+cu128, NumPy 2.2.6 and SciPy 1.15.3. Seed 41703 controls the run. The actual run trained the backbone first and then used `--reuse_backbone` to fit development calibration and evaluate it. The default invocation performs both stages.

```bash
export CUDA_VISIBLE_DEVICES=3 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$RAW/tmp" XDG_CACHE_HOME="$RAW/cache" CUDA_CACHE_PATH="$RAW/cache/cuda"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
"$PY" run_exp1.py --manifest "$MANIFEST" --svhn_mat "$MAT" \
  --ckpt_dir "$RAW/fresh/ckpt" --out_dir "$RAW/fresh" \
  --summary_out "$RAW/fresh/dev_summary.json"
```

To replay without training or fitting, use the original frozen checkpoint directory. On the development manifest this evaluates the second half only. For a future authorized evaluation manifest, provide a JSON object containing one evaluation row list or specify its key with `--eval_key`. Each row must have `mat_index`, `digit` and `rgb_sha256`. The runner rejects overlap with saved training or calibration sources. A new evaluation split writes `eval_per_sample.jsonl`.

```bash
"$PY" run_exp1.py --eval_only --manifest "$MANIFEST" --svhn_mat "$MAT" \
  --ckpt_dir "$RAW/ckpt" --out_dir "$RAW/replay" \
  --summary_out "$RAW/replay/summary.json"
"$PY" audit_exp1.py --manifest "$MANIFEST" --out_dir "$RAW" --summary_out dev_summary.json
```

The four-pair preflight tested high-SNR behavior, exact channel evidence and JSONL reconstruction before the full run. Its maximum latent drift at σ = 0.0001 was 0.00005734. The full evaluation JSONL round trip reproduced all point estimates exactly. The separate audit checked role balance, source separation, calibration, independent point estimates and ROC calculations on explicitly replicated clusters. Its maximum numerical difference across 366 comparisons was 8.33 × 10⁻¹⁴. A frozen development replay reproduced the JSONL and summary byte for byte.

Raw files include `ckpt/backbone.pt`, `ckpt/calibration.json`, `preflight.jsonl`, `dev_cal_per_sample.jsonl` and `dev_per_sample.jsonl`. Each observation records the two MAT IDs and digits, pair index, design variables, Y, measured likelihood ratio, sampled truth, visible shuffled tier, four image readouts and quality scores, and each arm's logit and probability. The summary includes hashes for the input manifest, evaluation log, model, calibration and execution sources.
