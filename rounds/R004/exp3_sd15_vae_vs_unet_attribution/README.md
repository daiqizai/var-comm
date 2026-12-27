# R004-EXP3 · SD1.5 false-bridge attribution on BSDS300

## Development findings

At σ=0.20 the UNet step accounts for **35 of the 40 net additional false
connections** relative to bilateral. The γ=0 blend accounts for five. These
are differences in counts over the same 600 gaps. Individual gaps can change
in either direction. At the same time γ=1 breaks 70 fewer of 600 true bridges
than bilateral. All four baseline rates reproduce R003 exactly.

| Arm at σ=0.20 | FNR % | FPR % | L_top % | PSNR dB | bg MSE | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| Bilateral | 49.33 | 7.83 | 28.58 | 21.177 | .007606 | .52937 |
| Raw VAE | 55.33 | 8.83 | 32.08 | 20.677 | .008599 | .60233 |
| γ=0 | 53.17 | 8.67 | 30.92 | 20.636 | .008616 | .56513 |
| γ=.25 | 48.50 | 10.00 | 29.25 | 20.970 | .007986 | .55044 |
| γ=.50 | 42.17 | 11.00 | 26.58 | 21.171 | .007636 | .54050 |
| γ=1 | 37.67 | 14.50 | 26.08 | 21.234 | .007553 | .53978 |
| Permuted residual | 67.67 | 8.17 | 37.92 | 19.899 | .010201 | .58645 |
| Closing search winner | 49.33 | 7.83 | 28.58 | 21.177 | .007606 | .52937 |
| Local gate | 37.67 | 14.67 | 26.17 | 21.234 | .007553 | .53986 |
| Shuffled gate | 37.67 | 14.33 | 26.00 | 21.234 | .007553 | .53977 |

### Additive FPR changes in percentage points

Values in brackets are paired 95% intervals. Rounded columns may not add exactly.
The program checks the identity in every bootstrap sample.

| σ | t | VAE minus bilateral | UNet increment | Total |
|---|---:|---:|---:|---:|
| 0 | 25 | 1.17 [−1.17, 3.67] | 4.50 [2.17, 6.83] | 5.67 [3.17, 8.33] |
| 0 | 10 | 1.17 [−1.17, 3.67] | 2.67 [0.83, 4.50] | 3.83 [1.33, 6.50] |
| .10 | 25 | −0.17 [−2.83, 2.33] | 2.67 [0.17, 5.17] | 2.50 [0.33, 4.67] |
| .20 | 100 | 0.83 [−1.50, 3.17] | 5.83 [3.17, 8.50] | 6.67 [3.67, 9.83] |
| .30 | 100 | 0.00 [−2.33, 2.17] | 5.17 [2.83, 7.67] | 5.17 [2.50, 7.83] |

At σ=0.20 the UNet increment exceeds the VAE increment by 5.00 points
[0.83, 9.00]. The directed residual produces 6.33 points more false connections
than the norm-matched permutation [3.33, 9.50]. Shuffling also severely disrupts
true bridges, so this control does not isolate semantics from spatial coherence.
The channel interaction I_ch is 1.33 points [−2.17, 4.83] using clean t=25
and 3.17 points [0.00, 6.50] using t=10. The data do not establish an increase
specific to channel noise. Both contrasts also change the time step.

The closing search chose β=0 in every condition. Its nearest primary calibration
FNR was 44.67%, against 36.67% for γ=1. This leaves an eight-point mismatch,
so there is no matched-FNR conclusion. The local gate chose the lowest tested
cutoff (−100) at σ=0.20. It added one false connection relative to γ=1 with
no net FNR change. Shuffling the scores produced two fewer false connections
than the local gate. The receiver showed no rescue here.

### Crop sensitivity

The common phase set retains 562 bridges and 565 gaps. At σ=0.20 the
γ=0 FPR range exceeds the bilateral range by **2.65 percentage points**
[1.77, 4.79]. The corresponding SD difference is 0.59 points [0.43, 1.09].
All unshifted phase decisions agree with the center-crop decisions on this set.

| σ | Bilateral range / SD | γ=0 range / SD | Raw VAE range / SD |
|---|---:|---:|---:|
| 0 | 2.83 / 0.85 | 4.60 / 1.07 | 3.72 / 0.81 |
| .20 | 0.71 / 0.20 | 3.36 / 0.79 | 3.72 / 0.98 |

All entries are percentage points. Regenerate the figure from the summary
with `"$PY" -B plot_phases.py`.

![Six grids of FPR by crop offset for clean and noisy observations](phase_grid.svg)

### Verification and decision status

The four-image preflight passed. GPU 3 processed 500 evaluation sample NFEs
and 12,800 shifted VAE images with zero additional UNet calls. Independent
replay of all 10,000 paired bootstrap draws returned a maximum absolute
difference of 7.11 × 10⁻¹⁵. The lock SHA-256 is
`d7b7733a65a8f5db5f0e09710b9b4ee1f39df0fbcacec8e34c0b5070e7046858`.

Under the **exploratory** rules frozen before evaluation, UNet_dominant
and Phase_sensitive are true. VAE_dominant, Dual_pathway and Gate_rescued
are false. The five official §4.4 decisions remain unscored because their
definitions were absent from the authorized materials.

## Scope and reproducibility

Stage 4 uses the R003 development manifest, SHA-256
`34110699427fba2903953b27e332f944a2f875b92535534214a97ca925aa7986`.
Fifty training images supply calibration and a disjoint 100 supply evaluation.
The preflight uses only the first four calibration records. It checks the image crop,
common noise, permutation norm, LPIPS improvement and pixel equality with the R003
learned and bilateral outputs. The runner checks the R003 summary and source hashes
and imports the original inference setup, observation generator and topology code
from the adjacent R003 experiment. Run with the specified frozen Python environment,
offline dependencies and read-only model assets. Set the path variables externally.

```bash
export CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$RAW/cache" CUDA_CACHE_PATH="$RAW/cache/cuda"
export MPLCONFIGDIR="$RAW/cache/mpl" HF_HOME="$RAW/cache/hf"
export TORCH_EXTENSIONS_DIR="$RAW/cache/ext" TRITON_CACHE_DIR="$RAW/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RAW/cache/torchinductor"
common=(--out_dir "$RAW" --sd15_dir "$SD15_DIR" --alexnet "$ALEXNET")
"$PY" -B run_exp3.py "${common[@]}" --manifest "$MANIFEST" --preflight
"$PY" -B run_exp3.py "${common[@]}" --manifest "$MANIFEST"
"$PY" -B verify_exp3.py --out_dir "$RAW"
```

Use the experiment's designated raw directory as `RAW`. Set `ALEXNET` to the
local `alexnet-owt-7be5be79.pth` in its Torch hub checkpoints directory.
The specified Torch cache was absent in this environment. The default runtime
cache supplied the same R003 SHA-256 verified weights. The runner checks the
physical UUID of GPU 3 and requires exactly one visible device.

## Intervention and controls

* Within each split, all clean center crops, disk pairs and background masks are
  fixed before inference. R003 uses radius-2 disks, 8-connectivity and the image's
  own 75th percentile response threshold. The clean signs distinguish bridges
  from gaps. All center-crop arms use the same pairs, with no observation-dependent
  filtering. R003 noise uses the image ID and seed 3004 with common draws across σ.
* R003 locked the 512-pixel input and t=100 at σ=0.20. Its remaining lock entries
  are for 0.15 and 0.25. For 0.10 and 0.30 this run repeats the R003 nine-step
  candidate search on calibration images, maximizing mean PSNR improvement
  minus ten times mean LPIPS change. The R003 bilateral selection matches
  background MSE gain at those noise levels. Clean controls reuse the 0.10
  bilateral filter. The primary clean comparison uses t(0.10) and the sensitivity
  comparison uses t=10. Both clean observations equal the reference.
* Each evaluation image has one deterministic posterior mode per observation,
  shared across the two clean times, and one UNet evaluation per time.
  Upsampling, latent scaling, epsilon prediction, decoder clipping and bilinear
  downsampling follow R003. The four γ values 0, 0.25, 0.50 and 1 scale only
  the predicted latent residual. The endpoint uses the original denoised latent
  to preserve R003 rounding. Every blend is `clip(y + 0.70 * (prior - y))`.
  The unblended diagnostic is `vae_raw`. A common permutation across channels
  shuffles spatial 4×4 latent blocks using [4004, image ID]. The norm ratio
  is one by construction and checked with sorted float64 norms.
* For each σ and clean time, the morphological search compares the matched filter
  with two full bilateral filters. RGB closing uses a disk, horizontal line or
  vertical line of size 3 or 5 and β in {0, .15, .30, .50, .75, 1}. Shared β=0
  cases are evaluated once per filter. The closest calibration FNR to γ=1 wins,
  with lower FPR breaking ties. The lock records the achieved match and the
  nondominated FNR/FPR choices. A nearest match can leave an FNR difference.
* The receiver forms 8-connected components where γ=1 response exceeds its
  own threshold and bilateral response does not exceed its own. Each patch is
  the component dilated by a 5×5 square. The score sums RGB squared error to
  bilateral minus that to γ=1, divided by 2σ². At zero noise the sign gives
  the limiting decision, with equal errors scored zero. The union of patches
  below the cutoff falls back to bilateral. The cutoff minimizes calibration
  L_top, then FPR, then the cutoff itself. The control shuffles patch scores
  within image using [4004, image ID, 2]. Neither receiver sees clean labels,
  masks or coordinates. The Gaussian score is a proxy because y is clipped.
* The phase sweep shifts a real 256×256 window through a 263×263 region starting
  at the center-crop origin. The original noise field is preserved exactly
  in the center crop and extended into the new border using [4004, image ID, 1].
  No reflected or synthetic image pixels are used. Both endpoints are translated
  by (−dy, −dx). Pairs whose disks leave any shifted crop are dropped from **all**
  phase points for **all** arms, including phase zero. Quality uses each shifted
  clean window and its translated background mask. All 64 positions are evaluated
  for γ=0, raw VAE and bilateral at both noise levels without a UNet call.
  At 512 input, a one-pixel window shift is two VAE input pixels, so the nominal
  8× compression corresponds to four source pixels. The 64 windows also change
  boundary context and global response quantiles. Spread alone cannot isolate
  aliasing from these effects.

## Reading the output

`dev_summary.json` gives fractions for topology, mean per-image PSNR in dB,
mean image background MSE and AlexNet LPIPS. FPR pools false connections over
clean gaps and FNR pools broken connections over clean bridges. L_top is their
arithmetic mean. Bootstrap samples use 10,000 common draws of whole images
with replacement, seed 3004. Intervals use the 2.5th and 97.5th percentiles.
Each draw recomputes pooled rates, paired differences, phase extrema and
population standard deviations. Phase points use index 8×dy+dx. A bootstrap
range is nonnegative and subject to selection bias when extrema change across
draws. Interpret these intervals descriptively.

The decomposition compares γ=0 against bilateral, then γ=1 against γ=0.
Their sum is the γ=1 excess over bilateral. The VAE term includes resizing,
the codec and the fixed blend relative to that particular filter. The UNet
term measures the finite step through the decoder. Neither establishes a
unique semantic cause. I_ch compares that second term at 0.20 with clean
input. The separate t=10 contrast tests sensitivity to the clean schedule.

`calibration_lock.json` was frozen before development evaluation. It includes
the fitted parameters and the rules used for exploratory flags. The permitted
R003 files do not specify the R004-S3 §4.4 decision criteria. The five
`preregistered_gates` entries are null pending those definitions. The
`exploratory_gates` entries must not be treated as preregistered decisions.

The raw directory holds the preflight, run logs, calibration and evaluation
JSONL, checkpoints and receipt. `verify_exp3.py` reads per-image decisions,
distortions and LPIPS, reconstructs the full summary independently, checks
source and log hashes, calibration choices, support, pairing, additivity and
reference rates, and requires absolute error below 1e−12. This is statistical
replay from measured image quantities. It does not run a second model inference.

## Stage 5 boundary

Development does not load the locked manifest or test images. Confirmation
requires a separate invocation containing all of `--eval_holdout`,
`--holdout_manifest`, `--frozen_lock` and `--allow_holdout_confirm`, with
neither `--manifest` nor `--preflight`. It checks the existing development lock,
skips tuning and uses distinct output names. The confirmation path has not
been run. Its input must supply an image record list with R003-style image IDs,
paths and SHA-256 digests.
