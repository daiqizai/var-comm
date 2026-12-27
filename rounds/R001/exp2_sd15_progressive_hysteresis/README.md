# EXP-2 · Progressive SD1.5 reception

Stage 4 development experiment on 80 independent scene groups, two color assignments per group. [Full estimates and paired 95% intervals](dev_summary.json).

## Development results

**No observed binding hysteresis.** Shallow and deep guesses differed before arrival in 18/80 groups. After arrival, deep minus shallow D was 0.00 (paired 95% CI [0, 0]), below the +0.10 threshold. Deep inheritance did worsen LPIPS by 0.1229 [0.1141, 0.1317]. Zero-event bootstrap intervals reflect this sample's floor and cannot rule out rare failures.

| Arm | D (%) | R_bind (%) | LPIPS ↓ | PSNR (dB) ↑ |
|---|---:|---:|---:|---:|
| 1 Wiener | 0 | 0 | 0.7056 | 20.41 |
| 2 Wait | 0 | 0 | 0.4658 | 23.55 |
| 3 Shallow | 0 | 0 | 0.4981 | 22.27 |
| 4 Deep | 0 | 0 | 0.6210 | 20.46 |
| 5 Direct overwrite | 0 | 0 | 0.5250 | 22.08 |
| 6 Fixed reset | 0 | 0 | 0.5061 | 23.07 |
| 7 Low-SNR placebo | 0 | 0 | 0.5176 | 22.90 |
| 8 True CSI | 0 | 0 | 0.5285 | 20.06 |
| 9 Shuffled CSI | 12.50 | 6.25 | 0.7842 | 12.93 |

True CSI reduced binding error versus shuffled CSI by 6.25 percentage points (arm 8 minus 9, −6.25 [−10.00, −3.125] pp). It tied deep, both killer baselines and placebo at 0 pp difference [0, 0], missing the required 5 pp gain. Fixed reset beat true CSI on LPIPS by 0.0224 [0.0110, 0.0344]. Wait had the best mean LPIPS and PSNR. These results do not support advancing the adaptive reset claim. The assignment score alone cannot establish complementary color recovery in the faded object.

GPU 3 (A800) completed the run including preflight in 293.76 s. Wiener classified all 8 reliable colors in preflight correctly. All 1,440 rows replayed exactly. A second calculation using bootstrap frequencies reproduced 207 estimates and bounds within 3.56 × 10⁻¹⁵.

## Reproduce

Run from this directory in a fresh Bash shell with the frozen runtime and its existing Torch cache. The full command includes the first four groups as an automatic preflight. Add `--preflight` to run only those four and write separate files under `$OUT`.

```bash
: "${LOCAL_STATE_DIR:?Set LOCAL_STATE_DIR to local non-versioned state directory}"
: "${PY:=python3}"
: "${SD15_DIR:?Set SD15_DIR to local Stable Diffusion 1.5 FP16 checkpoint directory}"
OUT="$LOCAL_STATE_DIR/raw_outputs/R001_exp2"
export CUDA_VISIBLE_DEVICES=3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="${TORCH_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/torch}"
export XDG_CACHE_HOME="$OUT/cache" TMPDIR="$OUT/tmp" HF_HOME="$OUT/cache/hf"
export CUDA_CACHE_PATH="$OUT/cache/cuda" MPLCONFIGDIR="$OUT/cache/mpl"
export TRITON_CACHE_DIR="$OUT/cache/triton" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
args=(--manifest "$LOCAL_STATE_DIR/splits/R001/dev_only/exp2_dev_manifest.json"
      --sd15_dir "$SD15_DIR" --out_dir "$OUT"
      --summary_out dev_summary.json)
"$PY" -u run_exp2.py "${args[@]}"
"$PY" -u run_exp2.py "${args[@]}" --verify
```

The runner checks the development manifest SHA-256, physical GPU UUID and cached AlexNet SHA-256. It saves `dev_per_sample.jsonl`, preflight logs and `run_receipt.json` under `$OUT`. Replay checks every key, pairing, NFE count, mean and interval against the saved summary.

## Channel and compute accounting

- The two 512² renders share a seeded five-frequency neutral texture and silhouettes. Manifest colors have unequal luminance. The structural input uses the pair's **mean BT.601 luma** replicated across channels so swapping colors cannot change Y0. Frozen FP16 SD1.5 uses scaled VAE posterior modes, CLIP and UNet, with FP32 DDIM arithmetic.
- Y0 and Y1 each send 4 × 64 × 64 real latent coordinates, **32,768 real channel uses per scene** in total, or 16,384 complex uses with I/Q packing. These analog uses have no specified digital bit rate. Y0 also conveys one of four unordered prompts (2 bits with a shared codebook, 592–632 bits as raw UTF-8). Four scalar SNRs are observed as CSI. Explicitly signaling one of 12 SNR layouts would cost 4 fixed-length bits. No masks, signs or noise seeds are sent.
- Unit-reference AWGN uses standard deviation `10^(-dB/20)`. Y0 gets 8 dB. Y1 has 4,096 real uses per quadrant at +10, +8, −6 and −6 dB in manifest order. Each pair shares all draws, seeded with `channel_seed` plus 0, 1, 17 and 18 for Y0, Y1, prefix and post-arrival noise respectively.
- Wiener fusion is `Y0 + w (Y1 − Y0)` with `w = r/(1+r)` for linear SNR r, a unit-variance residual prior centered at Y0. Guided DDIM updates the clean prediction toward Y1 with gain `v r/(1+v r)`, where `v = 1 − alpha_bar(t)`, then recomputes epsilon. Direct overwrite uses CFG alone after blending.
- Prefix timesteps are 750 → 650 → 180 after 0, 2 and 10 steps. The checkpoint gives alpha-bar ≈ 0.056 at 750. Wiener and Wait spend 0 prefix NFE, shallow spends 2 and the rest spend 10. After arrival, Wiener spends 0 and all other arms spend **10 NFE** to timestep 0. Each NFE batches two CFG branches at scale 7.5. The run shares the prefix across signs and arms, for 800 prefix and 12,800 post-arrival sample evaluations.
- Wait starts at 650. Fixed reset noises a 50/50 deep/Wiener blend at 600. Local resets noise only the selected half at 600, blending deep toward Y1 by w and retaining deep elsewhere at the jump. All blocks then evolve. Placebo selects the two weak blocks. Adaptive selects the two strong blocks. Shuffled rolls the four dB entries by one for both reset and guidance, preserving received tensors.
- The execution brief and manifest set shallow depth to 2 and deep fades to −6 dB, versus 3 and −4 dB in preregistration. Fixed reset uses the specified 600 without a development sweep. All nine enumerated arms are included.

## Scoring

Only the offline evaluator uses object masks to compare the two assignments by summed squared distances from mean object RGB to palette RGB (ties favor +1). D is the fraction of pairs with identical predictions. R_bind is the fraction of incorrect assignments. A correct relative assignment can coexist with an incorrect individual color. Image scores use unit-peak RGB PSNR and cached LPIPS-Alex v0.1. Each bootstrap draw samples 80 whole groups with replacement across all arms and signs. Intervals are percentile bounds from 2,000 paired draws with seed 20261227.
