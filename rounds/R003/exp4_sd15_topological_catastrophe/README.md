# R003-EXP4 · Does one-step SD1.5 denoising break more thin bridges?

This is the BSDS300 development experiment for Cand-4 in the [R003 preregistration](../PREREGISTRATION_zh.md). The statistical unit is one source image. The [summary](dev_summary.json) includes the frozen calibration settings, quality measures, connectivity errors, bootstrap intervals and the two primary decisions.

## Development result

**Both gates failed. Archive Cand-4 at the development stage.** On all 100 images at σ = 0.20, the SD update raised PSNR and lowered LPIPS. The mean changes were +6.403 dB and −0.3215. Relative to the calibration-selected bilateral filter, SD broke fewer true connections but created more false connections. The net change in balanced error was opposite to the proposed excess damage.

At the primary threshold there were 600 connected and 600 disconnected clean pairs. FNR, FPR, L_top and TFER below are percentages. Every restored arm had 853 eligible pairs. The noisy baseline has no eligible improvement event.

| Method | PSNR (dB) | LPIPS | FNR | FPR | L_top | TFER |
|---|---:|---:|---:|---:|---:|---:|
| Noisy | 14.831 | 0.8613 | 47.33 | 10.50 | 28.92 | — |
| SD1.5 | 21.234 | 0.5398 | 37.67 | 14.50 | 26.08 | 10.20 |
| Gaussian | 21.113 | 0.5863 | 52.67 | 8.83 | 30.75 | 13.72 |
| Bilateral | 21.177 | 0.5294 | 49.33 | 7.83 | 28.58 | 10.20 |
| Uniform, matched mean step | 21.097 | 0.5456 | 37.00 | 14.83 | 25.92 | 10.20 |
| Uniform, matched PSNR | 20.838 | 0.5567 | 37.67 | 14.50 | 26.08 | 9.50 |
| SafeStep | 20.835 | 0.5573 | 40.83 | 12.83 | 26.83 | 8.44 |

| Primary contrast in percentage points | Estimate | Central 95% CI | One-sided 95% lower bound | Required lower bound |
|---|---:|---:|---:|---:|
| D₄ | −2.50 | [−5.00, −0.08] | −4.58 | > +2.00 |
| G_safe | −0.92 | [−2.75, +0.83] | −2.42 | > +1.00 |
| G_safe_psnr (diagnostic) | −0.75 | [−2.50, +1.00] | −2.25 | — |

SafeStep reduced false bridges by 1.67 percentage points versus SD and reduced the conditional error count from 87 to 72. It also broke more true bridges, and its 0.400 dB PSNR loss exceeded the 0.20 dB limit. The conditional error reduction alone does not satisfy the protection criterion.

D₄ was negative at all nine operating points. Entries below give D₄ and G_safe in percentage points, in that order. Neither contrast cleared its lower-bound criterion anywhere on this grid.

| Noise σ | 0.9τ | 1.0τ | 1.1τ |
|---|---:|---:|---:|
| 0.20 | −3.05, −2.06 | −2.50, −0.92 | −6.95, −1.98 |
| 0.15 | −1.36, +0.32 | −3.25, −1.17 | −4.11, −1.52 |
| 0.25 | −3.17, −2.31 | −5.33, −2.75 | −8.57, −2.44 |

The complete run on GPU 3 took 200.4 seconds after imports, excluding earlier probes. It used 1,706 sample-level UNet evaluations, including 56 for preflight, 1,350 for calibration and 300 for evaluation. All ten tests passed and summary replay had zero maximum absolute difference. The locked holdout was never accessed.

## Reproduction

Run from this directory in the frozen visual Python 3.10 environment. Set `PYTHONPATH` to the two supplied dependency directories in the order local dependencies, then verification dependencies. Set `TORCH_HOME` to the existing read-only cache containing `hub/checkpoints/alexnet-owt-7be5be79.pth`. The runner checks its digest, the development manifest digest, each image digest and the physical GPU UUID. It loads the local SD1.5 FP16 components and LPIPS v0.1 offline. The full command includes the four-image preflight. Add `--preflight` for that stage alone. A fresh run replaces the generated logs and summary.

```bash
: "${LOCAL_STATE_DIR:?Set the private state directory}"
: "${SD15_DIR:?Set the SD1.5 FP16 directory}"
: "${TORCH_HOME:?Set the existing Torch cache}"
export TORCH_HOME
export OUT_DIR="$LOCAL_STATE_DIR/raw_outputs/R003_exp4"
export TMPDIR="$OUT_DIR/cache"
export XDG_CACHE_HOME="$TMPDIR" HF_HOME="$TMPDIR/hf" MPLCONFIGDIR="$TMPDIR/mpl"
export CUDA_CACHE_PATH="$TMPDIR/cuda" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$HF_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
python -u run_exp4.py \
  --manifest "$LOCAL_STATE_DIR/splits/R003/dev_only/bsds300_dev_manifest.json" \
  --sd15_dir "$SD15_DIR" --out_dir "$OUT_DIR" --summary_out dev_summary.json
python verify_exp4.py --out_dir "$OUT_DIR" --summary_out dev_summary.json
EXP4_LOG_DIR="$OUT_DIR" python -m unittest -v test_exp4
```

The private directory holds `preflight.json`, `cal_per_image.jsonl`, `calibration_lock.json`, `dev_per_image.jsonl` and `run_receipt.json`. Each evaluation line contains all operating points and arms for one image. The first line also carries the calibration lock. CPU replay derives PSNR from RGB MSE, uses the logged AlexNet distances and recomputes the evaluation metrics and intervals from the binary disk decisions. The verifier additionally checks the calibration matches and split disjointness when the calibration log is present. It requires absolute differences below 1e-12. The real-log test independently resamples by indexing images to check quality, connectivity, TFER and all three contrasts across all nine conditions. Replay does not rerun neural inference.

## What was fixed before evaluation

* **Channel and resolution.** Use a 256×256 RGB center crop with floor offsets. Draw a float32 standard normal field from NumPy's default generator seeded by `[3004, int(image_id)]`. Reuse it across noise levels and arms. Clip the observation to [0,1] for every method and the noisy baseline. All blending, filters and measurements use 256×256. Only the SD branch uses bilinear resizing to and from 512×512.
* **Resolution preflight.** The first four calibration images at σ = 0.20 were tested at both internal resolutions over DDIM timesteps 50, 100, 200, 300, 400, 500 and 600. Maximize mean ΔPSNR − 10 ΔLPIPS subject to ΔPSNR > 1.5 dB and ΔLPIPS < −0.05. At t = 50 the 256 and 512 runs achieved (+3.875, −0.150) and (+6.381, −0.338), respectively. The best timestep lay at the bottom of this grid, so the 50-image search also included 10 and 25. Select t separately at each σ by the same quality score. Keep η₀ = 0.70.
* **Prior.** Encode the noisy image using the scaled VAE posterior mode z. Treat its noise as additive in latent space. For the scheduler's cumulative α, use zₜ = √α z and predict ε once with an empty CLIP prompt. Decode (zₜ − √(1−α) ε)/√α after undoing latent scaling. No fresh latent noise, guidance or fine-tuning is used. The four learned arms share this clipped candidate.
* **Response.** On luminance, average scale-weighted Scharr magnitudes after Gaussian smoothing at 0.65 and 1.3 px. Smooth that average at 1 px, divide by four local standard deviations (Gaussian radius parameter σ = 8 px) plus 0.08 times the robust 95th–5th percentile span floored at 0.05, then clip to [0,1]. A first calibration probe using only global normalization failed to yield balanced pairs on one image. Local normalization gave all 50 images six pairs of each class. The frozen rule uses the 75th percentile of each map separately. No clean threshold is passed to a method.
* **Clean geometry.** Shuffle candidate centers above 1.1τ with seed `[4003, int(image_id)]`. Test up to 64 randomly ordered neighbors per center. Use distinct centers, radius-two disks and 8-neighbor paths. A pair is connected when a nonzero component intersects both disks. Search the sorted response levels for the exact highest path minimum. Keep positive margins up to 0.5τ at distances 12–32 px and negative margins of magnitude at most 0.5τ at 6–24 px. Balance within image, capped at six of each. At 0.9τ and 1.1τ, keep the same disks and recompute **all** labels including the reference and noisy observation.
* **Classical controls.** Exclude each pair's enclosing disk bounding rectangle and pixels within Euclidean distance 4 of it. On the remaining pixels average MSE gains equally over calibration images. For each spatial σ in {0.8, 1.2, 1.8, 2.5} and bilateral color σ in {0.35, 0.6, 1, 1.5}, solve the quadratic gain equation for the smaller feasible blend in [0,1]. Within each family minimize calibration L_top, breaking ties by higher PSNR. Freeze the better family at 1.0τ for each σ, including its use at the other thresholds.
* **Receiver.** A ridge pixel is a local maximum along at least one of four opposing directions, strictly higher than at least one neighbor. Only if the noisy response exceeds its 75th percentile and the proposed response falls to or below that level, cap the step at 0.8 times the excess divided by the response drop plus 1e−6. Average capped values within the threatened set in a 3×3 window and enforce the cap again. Keep η₀ elsewhere. The uniform shrink arm uses the calibration mean of the step map, fixed per noise level. This matches mean step exactly. An initial calibration probe showed that matching mean step leaves a PSNR gap. Before opening evaluation images we added a separate uniform control, `Global-Step-Shrink-PSNR`, found by bisection on calibration mean PSNR using each image’s quadratic MSE curve. Its calibration tolerance is 1e−6 dB. The primary comparison uses the requested mean step match. `G_safe_psnr` reports the PSNR match separately.

### Locked settings

Bilateral smoothing won on calibration at all three noise levels. The maximum absolute relative error in background gain over the six Gaussian and bilateral matches was 3.47 × 10⁻¹¹ or less. The largest absolute calibration gap for the extra PSNR control was below 2 × 10⁻⁷ dB. The lock SHA-256 was `5093e0de4c6e93edc616fbe9736386a6a78bc9684241ecbb478b6401dfdadfd2`. Values below are rounded. The summary carries full precision.

| σ | DDIM t | Gaussian spatial, α | Bilateral spatial, color, α | Uniform η matched to mean step | Uniform η matched to PSNR |
|---|---:|---|---|---:|---:|
| 0.20 | 100 | 2.5, 0.65418 | 2.5, 1.0, 0.68488 | 0.67926 | 0.64445 |
| 0.15 | 50 | 1.8, 0.65945 | 2.5, 0.6, 0.69349 | 0.68818 | 0.66228 |
| 0.25 | 100 | 2.5, 0.64895 | 2.5, 1.5, 0.67893 | 0.67856 | 0.64734 |

## Estimation and decisions

Compute per-image PSNR and LPIPS differences against the same noisy observation. Pool pair counts separately by true class for FNR and FPR. L_top is their unweighted mean. TFER counts wrong decisions among pairs that were correct before restoration and whose image improved strictly on both quality measures. A zero denominator yields null. Threshold and noise sensitivities are descriptive.

Resample 100 whole images with replacement 10,000 times using seed 3004001. Share the draws across arms, pairs, thresholds and noise levels. Recompute conditional rates from counts on each draw. The summary provides central 95% percentile intervals and one-sided 95% lower bounds (5th percentile). Only σ = 0.20 and 1.0τ determine advancement.

The mechanism requires mean ΔPSNR > 0, mean ΔLPIPS < 0 and a lower bound above 0.020 for D₄ = L_top(SD) − L_top(calibration-selected filter). Protection requires a lower bound above 0.010 for G_safe = L_top(shrink) − L_top(SafeStep), PSNR loss at most 0.20 dB and an FPR increase at most 0.005 against SD. Both gates must pass. This geometric endpoint concerns natural-image response maps. It cannot establish physical connectivity or exclude prior exposure of SD1.5 to public images.
