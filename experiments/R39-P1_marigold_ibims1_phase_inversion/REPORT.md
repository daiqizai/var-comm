# R39-P1 Pilot Report — Frozen Marigold Depth v1.1 on iBims-1 (FAIL_PREREG_GATES (1/8 PASSED))

## 1. Binding Gate Scorecard (16 Sealed Evaluation Scenes, 2,048 Physical Facts)

- **Overall Binding Verdict**: **`FAIL_PREREG_GATES (1/8 PASSED)`**
- **Shared Paired Scene-Cluster Bootstrap**: `20,000` replicates (SHA-256: `6a731a3eda04c427...`)
- **Phase-Label Permutation Null**: `10,000` replicates
- **Actual Compute**: `597.19` GPU-s (`9.953` A800 GPU-min / `30.0` cap, `within_cap=True`), peak VRAM `7387.6` MiB (PyTorch alloc) / `-1` MiB (`nvidia-smi` PID), `8737` Marigold UNet evals, `96` DAV2 calls.

| Gate | Description | Observed | 95% Bound / Null | Pre-Registered Threshold | Verdict |
|---|---|---:|---:|---|:---:|
| **P1** | Scenes with >=8 mixed-outcome facts | `0/16` (`27` facts) | — | `>= 12/16` | **FAIL** |
| **P2** | Within-fact confidence concordance `C` | `0.4749` | upper95=`0.6345` | `C < 0.45` & upper95 `< 0.50` | **FAIL** |
| **P3** | Recoverable HC errors vs perm null | `0.39%` | null=`0.02%` (`+0.37 pp`) | `>= 10%` & excess `>= 3 pp` | **FAIL** |
| **P4** | HC wrong reduction (mixed vs fixed) | `1.09% -> 1.01%` (`-0.08 pp`, `7.3%` rel) | lower95=`0.01 pp` | `>= 25%` rel & `>= 1 pp` abs | **FAIL** |
| **P5** | 80%-cov error gain vs best cal fixed (`fixed_cal_margin`) | `+-0.80 pp` (`0.05% -> 0.85%`) | lower95=`-1.42 pp` | `>= 2.00 pp` & lower95 `> 0` | **FAIL** |
| **P6** | Full-coverage deterioration (`mixed - fixed`) | `-0.05 pp` (`1.54% -> 1.49%`) | upper95=`+0.02 pp` | `<= 0.00 pp` & upper95 `< 1.00 pp` | **PASS** |
| **P7** | Codec-origin replication `S_JPEG` vs `JP2`, `RGB` | `S_JPEG=+0.00042` (`S_JP2=+0.00028`, `S_RGB=-0.00007`) | L95(J-J2)=`-0.00018`, L95(J-R)=`+0.00019` | `S_J>=0.010`, both diffs `>=0.005` & L95 `>0` | **FAIL** |
| **P8** | 80%-cov gain vs stronger of Flip TTA / `ddim2s_cal_margin` | `+-0.85 pp` vs `ddim2s_cal_margin` (`0.00%`) | lower95=`-1.47 pp` | `>= 1.00 pp` | **FAIL** |

## 2. Cross-Codec, Deterministic Model, and Equal-Byte Comparison (16 Eval Scenes)

| Arm | Transmitted Bytes | Mean Useful Bytes | Fixed Full Err | Mixed Full Err | Fixed R80 | Mixed R80 | Fixed HCW | Mixed HCW | Conc `C` | Between-Phase Var Share | DAV2 Full Err | DAV2 R80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **JPEG** | 12288 | 12056.2 | `1.54%` | `1.49%` | `0.95%` | `0.85%` | `1.09%` | `1.01%` | `0.4749` | `27.1%` | `1.56%` | `0.00%` |
| **JPEG2000** | 12288 | 12264.2 | `1.15%` | `1.09%` | `0.64%` | `0.54%` | `0.79%` | `0.71%` | `0.6788` | `28.7%` | `1.86%` | `0.31%` |
| **WebP** | 12288 | 12085.1 | `0.82%` | `0.78%` | `0.45%` | `0.38%` | `0.56%` | `0.46%` | `0.7074` | `28.7%` | `1.07%` | `0.00%` |
| **RGB** | Uncompressed | — | `1.01%` | `1.03%` | `0.60%` | `0.47%` | `0.73%` | `0.62%` | `0.6607` | `34.9%` | `1.03%` | `0.00%` |

## 3. Lethal Baselines on Primary JPEG Arm (16 Eval Scenes)

| Baseline | Full-Coverage Err | 80%-Coverage Err (`R_0.80`) | Notes |
|---|---:|---:|---|
| Fixed-phase raw vote (`F_avg`, 8×1-step) | `1.54%` | `0.95%` | Unshifted `F_0` R80=`1.04%` |
| Fixed-phase isotonic (`Cal-Iso`, cal8-fitted) | `1.54%` | `0.95%` | cal8 LOSO R80=`0.99%` |
| Fixed-phase vote+margin (`Cal-Margin`, cal8-fitted) | `1.54%` | `0.05%` | cal8 selected `fixed_cal_margin` |
| **Mixed-phase Latin-square (`M_avg`, 8×1-step)** | **`1.49%`** | **`0.85%`** | Exact same 64 maps as `F_avg` |
| Randomized shift TTA (partition of 64 maps) | `1.49%` | `0.85%` | Diff vs Latin=`+0.01 pp` |
| Randomized shift TTA (i.i.d. uniform shifts) | `1.53%` | `0.86%` | Diff vs Latin=`-0.01 pp` |
| Flip TTA (4 unflipped + 4 flipped, raw vote) | `1.71%` | `0.85%` | Diag cal-margin Flip R80=`0.00%` |
| 2-step DDIM (4 samples = 8 UNet evals, raw / cal-margin) | `1.66%` | `0.92%` / `0.00%` | 1 VAE enc, 4 VAE dec/scene |
| 4-step DDIM (2 samples = 8 UNet evals, raw / cal-margin) | `3.37%` | `1.77%` / `0.15%` | 1 VAE enc, 2 VAE dec/scene; cal8 selected `ddim2s_cal_margin` |
| Frozen Depth Anything V2 Small (deterministic) | `1.56%` | `0.00%` | Single forward pass, ranked by predicted depth margin |

## 4. Split-Conformal Ordering Sets, Measured Latency, & VAE / Vertical Controls

- **Measured Per-Scene GPU Latency (eval16, JPEG)**: `1-step Fixed (8 samples, 1 VAE enc + 8 UNet + 8 VAE dec)` = `0.4382 s/scene` (Mixed 8 phases uses 8 VAE enc + 8 UNet + 8 VAE dec), `2-step (4 samples, 1 VAE enc + 8 UNet + 4 VAE dec)` = `0.3229 s/scene`, `4-step (2 samples, 1 VAE enc + 8 UNet + 2 VAE dec)` = `0.3234 s/scene`, `Flip TTA (4 extra flipped maps)` = `0.2713 s/scene` extra, `Depth Anything V2 Small (1 forward)` = `0.0924 s/image`.
- **Split-Conformal (alpha=0.10, 90% nominal)**: Fixed cov=`97.25%` (size=`0.981`) vs Mixed cov=`96.91%` (size=`0.977`).
- **Split-Conformal (alpha=0.20, 80% nominal)**: Fixed cov=`97.25%` (size=`0.981`) vs Mixed cov=`96.91%` (size=`0.977`).
- **Vertical Controls (`mean |p(dy) - p(0)|`)**: JPEG `dy=4`: `0.0062`, JPEG `dy=8`: `0.0079`, RGB `dy=4`: `0.0049`, RGB `dy=8`: `0.0036`.
- **Frozen VAE Encode-Decode Diagnostic (pixel L1 at fact 3x3 patches, eval16)**:
  - `JPEG`: `L1(j=0) - L1(j=4) = -0.0643`, `VAE_S(d0*d8) = +1.761748`, phase profile `j=0..7` = `[5.9902, 6.0565, 6.064, 6.0621, 6.0546, 6.0673, 6.0047, 5.9577]`
  - `JPEG2000`: `L1(j=0) - L1(j=4) = +0.0500`, `VAE_S(d0*d8) = +0.849915`, phase profile `j=0..7` = `[5.2559, 5.1889, 5.2176, 5.2416, 5.2059, 5.1786, 5.2396, 5.1998]`
  - `RGB`: `L1(j=0) - L1(j=4) = -0.0445`, `VAE_S(d0*d8) = -0.000000`, phase profile `j=0..7` = `[3.2442, 3.286, 3.3229, 3.2842, 3.2887, 3.3381, 3.3175, 3.3056]`
