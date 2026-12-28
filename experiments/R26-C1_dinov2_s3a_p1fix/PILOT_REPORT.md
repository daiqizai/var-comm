# R26-C1-P1FIX · Exact P1 & P2 Audit Closure for Stage-3 Phase-A (`R25-C1-S3A`)

**Phase-A Verdict:** `PHASE_A_MIXED` (ALL 5 P1/P2 audit revisions closed)

**Locked Confirmation Holdouts Opened:** `0/18` (strictly sealed)

> **Adjudication Summary:** Mixed mechanism with strong receiver x calibration interaction: under fixed_beta1 (M1 V60>wrong_pose=True, L1..L3 full-gate pass=1/3), the ordered fixed-beta-first 3-part decomposition of the M1 kappa3 gap (0.5910) assigns 28.83% to rigid shared-phase constraint (indep->wrong), 34.02% to true 3D relative-angle alignment (wrong->common) [combined fixed-beta receiver change=62.85%], and 37.15% to subsequent subset-size recalibration on common_pose; reversing order (recalibration on indep_pose first) assigns 4.87% to recalibration and 95.13% to subset-beta receiver change, reflecting a significant interaction I=-0.1908 (95% CI [-0.2528, -0.0871]).

## 1. Exact Reproduction Command, Asset Provenance & R24 Historical Parity (P2-1)

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$SEMCOM_CACHE_DIR/py_overlay_r19 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 TMPDIR=$SEMCOM_CACHE_DIR/tmp PYTHONDONTWRITEBYTECODE=1 $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B $SEMCOM_WORKTREE/experiments/R26-C1_dinov2_s3a_p1fix/run_r26_c1_p1fix.py
```

- `COIL-100` ZIP SHA-256: `fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7` (exact match to unlocked dev manifest, `0/18` holdouts).
- `DINOv2-wReg-B` `model.safetensors` SHA-256: `7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362`.
- **Bootstrap Specification (P1-3 preserved)**: `PCG64`, seed `2501`, `10,000 × 100` object-clustered draw matrix SHA-256 `084076b498da5f28fcf5865559e88fc96cd9e09aaece11c54daefba98d95e87f`.
- **BitImageProcessor FP32 vs GPU Bicubic BF16 Equivalence (`n=8`)**:
  - Clean images: min cosine `0.998608`, mean `0.999466`.
  - Degraded `M1` images: PIL-uint8 min `0.999136` / mean `0.999568`; exact-FP32 min `0.997921` / mean `0.998776`.
- **R24-C1 `M1` Exact Reproduction Check (P2-1 fixed reference)**:
  - `common_pose/subset_beta`: `κ₃=0.1569317055866608` vs R24 `0.1569317055866608` (`|diff|=0.00e+00`).
  - `feature_avg/subset_beta`: `κ₃=0.6895421954213246` vs R24 `0.6895421954213246` (`|diff|=0.00e+00`).
  - `indep_pose/fixed_beta1` vs R24 `log_opinion_pool`: `κ₃=0.7479717353039117` vs `0.7479717353039119` (`|diff|=2.22e-16`).
- **Mathematical Identities**: max `single_range=6.661e-16`, max Law 22 `|E_H-E_L-κ₃/16|=2.637e-16`, max `0_D |κ₃-1|=4.441e-16`, H=16 fast vs brute-force max diff `1.318e-15`.

## 2. Live 1-Seed L1 Probe Receipt (`l1_probe_receipt.json`, P2-2) & Frozen 4-Point Ladder

Executed LIVE on GPU 3 in dedicated stage `S1_L1_PROBE` (`5.46 s` wall / `5.45 s` GPU; receipt SHA-256 `a8c30bc2cc04debf12ee897f3e70f7a3b011a616a918f118363520ba8708529c`).

| Probe Candidate | Blur σ | Cutout | Noise σ | Live 1-Seed `cp` Acc1 (Count/2400) | Live 1-Seed `fa` Acc1 | Status |
|---|---:|---:|---:|---|---:|---|
| `initial_proposed_L1` | 1.00 | 24×24 | 0.10 | 84.54% (2029/2400) | 81.58% | `OUTSIDE_25_80_ADJUSTED_ONCE` |
| `adjusted_frozen_L1` | 1.25 | 28×28 | 0.13 | 71.08% (1706/2400) | 69.33% | `FROZEN_IN_RANGE` |
| `frozen_L2` | 1.40 | 32×32 | 0.15 | 59.33% (1424/2400) | 59.75% | `UNCHANGED_IN_RANGE` |
| `frozen_L3` | 1.70 | 40×40 | 0.20 | 32.75% (786/2400) | 34.79% | `UNCHANGED_IN_RANGE` |
| `frozen_M1` | 2.00 | 48×48 | 0.25 | 16.12% (387/2400) | 17.29% | `EXACT_R24_C1_STRESS` |

| Frozen Level | Blur σ (px) | Cutout | Noise σ | 5-Seed 1-View Acc (`common_pose`) | 5-Seed 1-View Acc (`feature_avg`) | Target Band |
|---|---:|---:|---:|---:|---:|---|
| `L1` | 1.25 | 28×28 | 0.13 | 70.99% | 69.24% | [25%, 80%] bridge |
| `L2` | 1.40 | 32×32 | 0.15 | 60.16% | 59.60% | [25%, 80%] bridge |
| `L3` | 1.70 | 40×40 | 0.20 | 33.57% | 34.24% | [25%, 80%] bridge |
| `M1` | 2.00 | 48×48 | 0.25 | 15.48% | 16.69% | R24-C1 stress |

## 3. Full `4 × 2` Mechanism Factorial at `60°` — Frozen-Weight vs Exploratory Best-Weight Separation (P2-1)

| Level | Receiver | Cal Mode | Acc 1→3 | κ₃ [95% CI] | V_AAA (60°) | ΔV_ang [95% CI] | Frozen `w=0.23` Pass | Frozen Level-`w` Pass (`L1/L2=0.16`, `L3/M1=0.23`) | Exploratory Best-`w` Pass (Any `w`) | Shared Passing `w` |
|---|---|---|---:|---|---:|---|---:|---:|---:|---|
| `L1` | `common_pose` | `fixed_beta1` | 71.0%→78.6% | `0.8835` [0.852, 0.913] | 0.7243 | `0.0195` [0.011, 0.028] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.15`) | `0.12–0.19` |
| `L1` | `common_pose` | `subset_beta` | 71.0%→78.6% | `0.8765` [0.844, 0.907] | 0.7271 | `0.0216` [0.011, 0.032] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.15`) | `0.12–0.19` |
| `L1` | `wrong_pose` | `fixed_beta1` | 71.0%→76.9% | `0.9048` [0.873, 0.936] | 0.7196 | `0.0148` [0.006, 0.023] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.15`) | `0.12–0.19` |
| `L1` | `wrong_pose` | `subset_beta` | 71.0%→76.9% | `0.9010` [0.868, 0.934] | 0.7224 | `0.0168` [0.006, 0.027] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.16`) | `0.12–0.19` |
| `L1` | `indep_pose` | `fixed_beta1` | 71.0%→78.5% | `0.8933` [0.871, 0.914] | 0.7238 | `0.0181` [0.014, 0.023] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.15`) | `0.12–0.19` |
| `L1` | `indep_pose` | `subset_beta` | 71.0%→78.5% | `0.8881` [0.866, 0.908] | 0.7267 | `0.0203` [0.015, 0.026] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.16`) | `0.12–0.19` |
| `L1` | `feature_avg` | `fixed_beta1` | 69.2%→75.4% | `0.8872` [0.863, 0.908] | 0.7258 | `0.0211` [0.016, 0.027] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.15`) | `0.12–0.19` |
| `L1` | `feature_avg` | `subset_beta` | 69.2%→75.4% | `0.8862` [0.862, 0.908] | 0.7261 | `0.0213` [0.016, 0.028] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.15`) | `0.12–0.19` |
| `L2` | `common_pose` | `fixed_beta1` | 60.2%→70.8% | `0.8083` [0.759, 0.851] | 0.7496 | `0.0323` [0.021, 0.045] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.17`) | `0.14–0.20` |
| `L2` | `common_pose` | `subset_beta` | 60.2%→70.8% | `0.7882` [0.739, 0.832] | 0.7575 | `0.0383` [0.024, 0.053] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.18`) | `0.15–0.21` |
| `L2` | `wrong_pose` | `fixed_beta1` | 60.2%→69.3% | `0.8461` [0.803, 0.886] | 0.7417 | `0.0245` [0.013, 0.036] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.18`) | `0.14–0.21` |
| `L2` | `wrong_pose` | `subset_beta` | 60.2%→69.3% | `0.8361` [0.794, 0.879] | 0.7488 | `0.0296` [0.015, 0.043] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.18`) | `0.15–0.22` |
| `L2` | `indep_pose` | `fixed_beta1` | 60.2%→69.6% | `0.8434` [0.814, 0.869] | 0.7427 | `0.0244` [0.019, 0.030] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.17`) | `0.13–0.20` |
| `L2` | `indep_pose` | `subset_beta` | 60.2%→69.6% | `0.8330` [0.806, 0.858] | 0.7482 | `0.0279` [0.022, 0.034] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.17`) | `0.14–0.21` |
| `L2` | `feature_avg` | `fixed_beta1` | 59.6%→68.1% | `0.8373` [0.809, 0.863] | 0.7454 | `0.0282` [0.022, 0.035] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.17`) | `0.14–0.20` |
| `L2` | `feature_avg` | `subset_beta` | 59.6%→68.1% | `0.8351` [0.807, 0.861] | 0.7462 | `0.0287` [0.022, 0.036] | 0/5 | 5/5 (`w=0.16`) | 5/5 (`best=0.17`) | `0.14–0.20` |
| `L3` | `common_pose` | `fixed_beta1` | 33.6%→44.9% | `0.5695` [0.422, 0.674] | 0.8317 | `0.0889` [0.060, 0.129] | 4/5 | 4/5 (`w=0.23`) | 5/5 (`best=0.23`) | `0.24–0.25` |
| `L3` | `common_pose` | `subset_beta` | 33.6%→44.9% | `0.4830` [0.383, 0.561] | 0.8765 | `0.1277` [0.097, 0.167] | 0/5 | 0/5 (`w=0.23`) | 5/5 (`best=0.28`) | `0.28–0.28` |
| `L3` | `wrong_pose` | `fixed_beta1` | 33.6%→43.5% | `0.6690` [0.564, 0.744] | 0.8059 | `0.0631` [0.043, 0.090] | 1/5 | 1/5 (`w=0.23`) | 5/5 (`best=0.24`) | `0.24–0.26` |
| `L3` | `wrong_pose` | `subset_beta` | 33.6%→43.5% | `0.6309` [0.565, 0.686] | 0.8379 | `0.0891` [0.068, 0.114] | 0/5 | 0/5 (`w=0.23`) | 5/5 (`best=0.29`) | `0.29–0.30` |
| `L3` | `indep_pose` | `fixed_beta1` | 33.6%→41.8% | `0.7423` [0.687, 0.783] | 0.7822 | `0.0351` [0.028, 0.045] | 5/5 | 5/5 (`w=0.23`) | 5/5 (`best=0.20`) | `0.17–0.23` |
| `L3` | `indep_pose` | `subset_beta` | 33.6%→41.8% | `0.7197` [0.690, 0.747] | 0.7974 | `0.0442` [0.035, 0.054] | 5/5 | 5/5 (`w=0.23`) | 5/5 (`best=0.22`) | `0.19–0.24` |
| `L3` | `feature_avg` | `fixed_beta1` | 34.2%→42.3% | `0.7282` [0.687, 0.761] | 0.7917 | `0.0406` [0.033, 0.050] | 5/5 | 5/5 (`w=0.23`) | 5/5 (`best=0.21`) | `0.18–0.23` |
| `L3` | `feature_avg` | `subset_beta` | 34.2%→42.3% | `0.7229` [0.690, 0.752] | 0.7951 | `0.0427` [0.034, 0.052] | 5/5 | 5/5 (`w=0.23`) | 5/5 (`best=0.21`) | `0.19–0.24` |
| `M1` | `common_pose` | `fixed_beta1` | 15.5%→21.6% | `0.3765` [-0.001, 0.589] | 0.8906 | `0.1474` [0.085, 0.254] | 0/5 | 0/5 (`w=0.23`) | 0/5 (`best=0.27`) | `none` |
| `M1` | `common_pose` | `subset_beta` | 15.5%→21.6% | `0.1569` [-0.047, 0.303] | 1.0183 | `0.2664` [0.201, 0.363] | 0/5 | 0/5 (`w=0.23`) | 0/5 (`best=0.40`) | `none` |
| `M1` | `wrong_pose` | `fixed_beta1` | 15.5%→19.7% | `0.5776` [0.330, 0.721] | 0.8300 | `0.0868` [0.048, 0.151] | 0/5 | 0/5 (`w=0.23`) | 0/5 (`best=0.29`) | `none` |
| `M1` | `wrong_pose` | `subset_beta` | 15.5%→19.7% | `0.4990` [0.370, 0.597] | 0.8938 | `0.1419` [0.104, 0.195] | 0/5 | 0/5 (`w=0.23`) | 0/5 (`best=0.38`) | `none` |
| `M1` | `indep_pose` | `fixed_beta1` | 15.5%→17.7% | `0.7480` [0.646, 0.804] | 0.7784 | `0.0273` [0.020, 0.039] | 0/5 | 0/5 (`w=0.23`) | 5/5 (`best=0.19`) | `0.17–0.22` |
| `M1` | `indep_pose` | `subset_beta` | 15.5%→17.7% | `0.7192` [0.692, 0.749] | 0.7996 | `0.0388` [0.031, 0.047] | 5/5 | 5/5 (`w=0.23`) | 5/5 (`best=0.22`) | `0.19–0.24` |
| `M1` | `feature_avg` | `fixed_beta1` | 16.7%→19.5% | `0.6996` [0.636, 0.742] | 0.8030 | `0.0365` [0.029, 0.048] | 5/5 | 5/5 (`w=0.23`) | 5/5 (`best=0.22`) | `0.20–0.24` |
| `M1` | `feature_avg` | `subset_beta` | 16.7%→19.5% | `0.6895` [0.657, 0.718] | 0.8109 | `0.0409` [0.033, 0.050] | 5/5 | 5/5 (`w=0.23`) | 5/5 (`best=0.23`) | `0.21–0.25` |

### 3.1 Ordered Fixed-Beta-First 3-Part Decomposition, Reversed-Order Sensitivity & Interaction CI (P1-1)

Every causal attribution decomposes the total `60°` gap `Δ_total = κ₃(indep,fix) − κ₃(common,sub)` along BOTH intervention orders, with exact receiver × calibration interaction `I = (κ₃(indep,fix) − κ₃(indep,sub)) − (κ₃(cp,fix) − κ₃(cp,sub))` (`10,000`-draw paired object-clustered 95% CIs):

| Level | Total Gap `Δ_total` [95% CI] | Ordered-A Step 1: Rigid Shared-Phase (`indep→wrong`, fix) | Ordered-A Step 2: True 3D Alignment (`wrong→common`, fix) | Ordered-A Combined Fixed-β Receiver (`indep→common`) | Ordered-A Step 3: Recalibration on `cp` (`fix→sub`) | Reversed-B: Recal on `indep` / Subset-β Receiver | Interaction `I` [95% CI] (`-I` = `cp` Recal Amp) |
|---|---|---|---|---|---|---|---|
| `L1` | `0.0168` [-0.004, 0.036] | `-0.0115` (-68.30%) | `0.0212` (126.34%) | `0.0097` (58.05%) | `0.0070` (41.95%) | 31.13% / 68.87% | `-0.0018` [-0.0046, 0.0012] (`-I=0.0018`) |
| `L2` | `0.0552` [0.025, 0.085] | `-0.0027` (-4.92%) | `0.0378` (68.57%) | `0.0351` (63.65%) | `0.0201` (36.35%) | 18.85% / 81.15% | `-0.0097` [-0.0163, -0.0025] (`-I=0.0097`) |
| `L3` | `0.2594` [0.200, 0.326] | `0.0733` (28.26%) | `0.0995` (38.37%) | `0.1728` (66.63%) | `0.0866` (33.37%) | 8.72% / 91.28% | `-0.0639` [-0.0870, -0.0351] (`-I=0.0639`) |
| `M1` | `0.5910` [0.467, 0.736] | `0.1704` (28.83%) | `0.2011` (34.02%) | `0.3715` (62.85%) | `0.2196` (37.15%) | 4.87% / 95.13% | `-0.1908` [-0.2528, -0.0871] (`-I=0.1908`) |

### 3.2 Reversed-Chirality Sensitivity Check (`wrong_pose_rev60` = `(0°, -60°, -120°)`, Exported in `diagnostic_per_object_utilities.csv.gz`)

| Level | Cal Mode | Acc3 (`cp` / `wp_180_90` / `wp_rev60`) | κ₃ (`cp` / `wp_180_90` / `wp_rev60`) | ΔV₆₀ (`cp` − `wp_rev60`) [95% CI] |
|---|---|---|---|---|
| `L1` | `fixed_beta1` | 78.6% / 76.9% / 77.9% | 0.8835 / 0.9048 / 0.8893 | `0.0026` [0.0018, 0.0037] |
| `L1` | `subset_beta` | 78.6% / 76.9% / 77.9% | 0.8765 / 0.9010 / 0.8820 | `0.0027` [0.0017, 0.0039] |
| `L2` | `fixed_beta1` | 70.8% / 69.3% / 70.1% | 0.8083 / 0.8461 / 0.8143 | `0.0026` [0.0017, 0.0035] |
| `L2` | `subset_beta` | 70.8% / 69.3% / 70.1% | 0.7882 / 0.8361 / 0.7939 | `0.0025` [0.0015, 0.0036] |
| `L3` | `fixed_beta1` | 44.9% / 43.5% / 44.5% | 0.5695 / 0.6690 / 0.5768 | `0.0034` [0.0024, 0.0047] |
| `L3` | `subset_beta` | 44.9% / 43.5% / 44.5% | 0.4830 / 0.6309 / 0.4914 | `0.0036` [0.0023, 0.0052] |
| `M1` | `fixed_beta1` | 21.6% / 19.7% / 21.5% | 0.3765 / 0.5776 / 0.3838 | `0.0024` [0.0011, 0.0039] |
| `M1` | `subset_beta` | 21.6% / 19.7% / 21.5% | 0.1569 / 0.4990 / 0.1678 | `0.0034` [0.0013, 0.0057] |

### 3.3 Complete Fitted Beta Ledger (`fitted_betas.csv`, P1-3 Zero Omitted Fits)

- Total fitted beta records exported: `1280` (`960` factorial + `80` diagnostic subset-size `{'wrong_pose_rev60': 40, 'wrong_pose_0I_scrambled': 40}` + `240` codec; omitted fits = `0`).
- Note: diagnostic receivers `wrong_pose_rev60` and `wrong_pose_0I_scrambled` share the exact `gallery24` singleton `β₁` with `common_pose` (verified `|Δβ₁| <= 1e-11`); all 80 newly fitted `|S| ∈ {2, 3}` diagnostic betas are exported in `fitted_betas.csv`.
- **Zero infinite betas verified**: `min=22.1760`, `max=49.3696` (bounds `[1e-4, 100.0]`), lower/upper boundary hits = `0` / `0`.

## 4. End-to-End Serialized Bitstream Round-Trip Codec & Unequal-Pair Audit (`60°`, P1-2)

| Codec | Bytes/View (Bits) | Views/Pkt | Payload Bits/Pkt | Explicit Zero-Pad Bits | Total Pkt Bits (Match) | Static Meta Bytes (dtype) | 1% Amort Pkts | 3-Cam Coop | Max Round-Trip Diff |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| `uncoded_fp32` | 3072 (24576) | 1 | 24576 | 0 | 24576 (`uncoded_fp32`) | 0 (`none`) | 0 | False | `0.0e+00` |
| `uncoded_full768_int8` | 768 (6144) | 1 | 6144 | 0 | 6144 (`uncoded_full768_int8`) | 6,144 (`float32`) | 800 | False | `0.0e+00` |
| `rs31_pca256_fp32` | 1024 (8192) | 3 | 24576 | 0 | 24576 (`uncoded_fp32`) | 789,504 (`float32`) | 25700 | True | `0.0e+00` |
| `rs31_pca256_int8` | 256 (2048) | 3 | 6144 | 0 | 6144 (`uncoded_full768_int8`) | 791,552 (`float32`) | 103067 | True | `0.0e+00` |
| `rs31_full768_2bit` | 192 (1536) | 3 | 4608 | 1536 | 6144 (`uncoded_full768_int8`) | 6,144 (`float32`) | 800 | True | `0.0e+00` |

| Level | RX | Pair Mode | V_AAA (FP32) | INT8 Δ vs FP32 [95% CI] | λ* (+1 blk) | ΔRS(3,2) sys | ΔRS(3,1) PCA256-FP32 [95% CI] | ΔRS(3,1) PCA256-INT8 vs INT8 [95% CI] | ΔRS(3,1) Full768-2bit (padded) vs INT8 [95% CI] |
|---|---|---|---:|---|---:|---:|---|---|---|
| `L1` | `common_pose` | `uniform_avg` | 0.7271 | -0.0001 [-0.0001, -0.0000] | 0.1231 | -0.0674 | 0.0149 [0.0082, 0.0214] | 0.0148 [0.0082, 0.0213] | 0.0176 [0.0114, 0.0238] |
| `L1` | `common_pose` | `fixed_adj_60` | 0.7271 | -0.0001 [-0.0001, -0.0000] | 0.1228 | -0.0683 | 0.0149 [0.0082, 0.0214] | 0.0148 [0.0082, 0.0213] | 0.0176 [0.0114, 0.0238] |
| `L1` | `common_pose` | `fixed_wide_120` | 0.7271 | -0.0001 [-0.0001, -0.0000] | 0.1235 | -0.0655 | 0.0149 [0.0082, 0.0214] | 0.0148 [0.0082, 0.0213] | 0.0176 [0.0114, 0.0238] |
| `L1` | `feature_avg` | `uniform_avg` | 0.7261 | -0.0001 [-0.0001, -0.0000] | 0.1227 | -0.0681 | 0.0171 [0.0131, 0.0215] | 0.0171 [0.0131, 0.0215] | 0.0177 [0.0141, 0.0218] |
| `L1` | `feature_avg` | `fixed_adj_60` | 0.7261 | -0.0001 [-0.0001, -0.0000] | 0.1225 | -0.0690 | 0.0171 [0.0131, 0.0215] | 0.0171 [0.0131, 0.0215] | 0.0177 [0.0141, 0.0218] |
| `L1` | `feature_avg` | `fixed_wide_120` | 0.7261 | -0.0001 [-0.0001, -0.0000] | 0.1232 | -0.0664 | 0.0171 [0.0131, 0.0215] | 0.0171 [0.0131, 0.0215] | 0.0177 [0.0141, 0.0218] |
| `L2` | `common_pose` | `uniform_avg` | 0.7575 | -0.0001 [-0.0002, -0.0001] | 0.1212 | -0.0720 | 0.0311 [0.0216, 0.0409] | 0.0311 [0.0216, 0.0410] | 0.0312 [0.0224, 0.0405] |
| `L2` | `common_pose` | `fixed_adj_60` | 0.7575 | -0.0001 [-0.0002, -0.0001] | 0.1207 | -0.0739 | 0.0311 [0.0216, 0.0409] | 0.0311 [0.0216, 0.0410] | 0.0312 [0.0224, 0.0405] |
| `L2` | `common_pose` | `fixed_wide_120` | 0.7575 | -0.0001 [-0.0002, -0.0001] | 0.1221 | -0.0683 | 0.0311 [0.0216, 0.0409] | 0.0311 [0.0216, 0.0410] | 0.0312 [0.0224, 0.0405] |
| `L2` | `feature_avg` | `uniform_avg` | 0.7462 | -0.0001 [-0.0002, -0.0001] | 0.1211 | -0.0722 | 0.0292 [0.0236, 0.0353] | 0.0293 [0.0237, 0.0353] | 0.0274 [0.0226, 0.0328] |
| `L2` | `feature_avg` | `fixed_adj_60` | 0.7462 | -0.0001 [-0.0002, -0.0001] | 0.1209 | -0.0732 | 0.0292 [0.0236, 0.0353] | 0.0293 [0.0237, 0.0353] | 0.0274 [0.0226, 0.0328] |
| `L2` | `feature_avg` | `fixed_wide_120` | 0.7462 | -0.0001 [-0.0002, -0.0001] | 0.1216 | -0.0702 | 0.0292 [0.0236, 0.0353] | 0.0293 [0.0237, 0.0353] | 0.0274 [0.0226, 0.0328] |
| `L3` | `common_pose` | `uniform_avg` | 0.8765 | -0.0004 [-0.0006, -0.0003] | 0.1117 | -0.0957 | 0.0957 [0.0774, 0.1184] | 0.0957 [0.0773, 0.1184] | 0.0857 [0.0687, 0.1072] |
| `L3` | `common_pose` | `fixed_adj_60` | 0.8765 | -0.0004 [-0.0006, -0.0003] | 0.1103 | -0.1015 | 0.0957 [0.0774, 0.1184] | 0.0957 [0.0773, 0.1184] | 0.0857 [0.0687, 0.1072] |
| `L3` | `common_pose` | `fixed_wide_120` | 0.8765 | -0.0004 [-0.0006, -0.0003] | 0.1146 | -0.0841 | 0.0957 [0.0774, 0.1184] | 0.0957 [0.0773, 0.1184] | 0.0857 [0.0687, 0.1072] |
| `L3` | `feature_avg` | `uniform_avg` | 0.7951 | -0.0004 [-0.0006, -0.0003] | 0.1165 | -0.0838 | 0.0584 [0.0501, 0.0676] | 0.0583 [0.0501, 0.0675] | 0.0478 [0.0412, 0.0554] |
| `L3` | `feature_avg` | `fixed_adj_60` | 0.7951 | -0.0004 [-0.0006, -0.0003] | 0.1162 | -0.0851 | 0.0584 [0.0501, 0.0676] | 0.0583 [0.0501, 0.0675] | 0.0478 [0.0412, 0.0554] |
| `L3` | `feature_avg` | `fixed_wide_120` | 0.7951 | -0.0004 [-0.0006, -0.0003] | 0.1171 | -0.0812 | 0.0584 [0.0501, 0.0676] | 0.0583 [0.0501, 0.0675] | 0.0478 [0.0412, 0.0554] |
| `M1` | `common_pose` | `uniform_avg` | 1.0183 | -0.0013 [-0.0019, -0.0009] | 0.0983 | -0.1292 | 0.1660 [0.1273, 0.2190] | 0.1661 [0.1272, 0.2191] | 0.1514 [0.1147, 0.2021] |
| `M1` | `common_pose` | `fixed_adj_60` | 1.0183 | -0.0013 [-0.0019, -0.0009] | 0.0963 | -0.1374 | 0.1660 [0.1273, 0.2190] | 0.1661 [0.1272, 0.2191] | 0.1514 [0.1147, 0.2021] |
| `M1` | `common_pose` | `fixed_wide_120` | 1.0183 | -0.0013 [-0.0019, -0.0009] | 0.1024 | -0.1128 | 0.1660 [0.1273, 0.2190] | 0.1661 [0.1272, 0.2191] | 0.1514 [0.1147, 0.2021] |
| `M1` | `feature_avg` | `uniform_avg` | 0.8109 | -0.0011 [-0.0016, -0.0008] | 0.1148 | -0.0880 | 0.0605 [0.0506, 0.0701] | 0.0603 [0.0504, 0.0698] | 0.0481 [0.0413, 0.0555] |
| `M1` | `feature_avg` | `fixed_adj_60` | 0.8109 | -0.0011 [-0.0016, -0.0008] | 0.1145 | -0.0893 | 0.0605 [0.0506, 0.0701] | 0.0603 [0.0504, 0.0698] | 0.0481 [0.0413, 0.0555] |
| `M1` | `feature_avg` | `fixed_wide_120` | 0.8109 | -0.0011 [-0.0016, -0.0008] | 0.1155 | -0.0853 | 0.0605 [0.0506, 0.0701] | 0.0603 [0.0504, 0.0698] | 0.0481 [0.0413, 0.0555] |

## 5. Complete H=16 Conditional-Shuffle Audit (`conditional_shuffle_full.csv.gz`, P1-3) & Compute Ledger

- Total qualifying row-weight pairs exported: `5557` (`4644` passing, `0` zero-gain exceptions).
- Minimum conditional-shuffle removal across ALL qualifying pairs: `128.91%`; across ALL passing pairs: `128.91%` (`>= 80%` required).

| Stage | Result | Wall s | CPU s | GPU s | Peak VRAM (GiB) | Cumul Wall s / Cap s |
|---|---|---:|---:|---:|---:|---:|
| `S1` | `PASS` | 83.06 | 21.48 | 4.83 | 6.72 | 83.06 / 100 |
| `S1_L1_PROBE` | `PASS` | 5.47 | 5.17 | 5.45 | 6.78 | 88.53 / 110 |
| `S2` | `PASS` | 129.90 | 126.34 | 128.98 | 7.58 | 218.44 / 225 |
| `S3` | `PASS` | 6.25 | 6.17 | 0.00 | 7.58 | 224.74 / 232 |
| `S4` | `PASS` | 9.86 | 8.90 | 8.47 | 7.58 | 234.61 / 237 |
| `S5` | `PASS` | 2.15 | 2.07 | 0.00 | 7.58 | 236.76 / 240 |

## 6. Artifact Inventory & Size Compliance (`< 4 MB`; Complete Digests in `sha256_ledger.json`)

- `l1_probe_receipt.json`: `3,362` bytes, SHA-256 `a8c30bc2cc04debf12ee897f3e70f7a3b011a616a918f118363520ba8708529c`
- `factorial_results_5seed.csv`: `576` rows, `323,707` bytes, SHA-256 `a335b149988f51d6bfd87dd0957947d1ea98f750de38427845c884e856610b1a`
- `fitted_betas.csv`: `1,280` rows, `152,402` bytes, SHA-256 `d993b6efb6362dece14827c1c399729455f18a4b0e9103b79d0d15d8993fcf87`
- `protocol_matched_codec.csv`: `48` rows, `95,934` bytes, SHA-256 `3890094c6131ac38f0063abbbcf5a170941b1d4da583817a763b777795b5307d`
- `per_object_utilities.csv.gz`: `48,000` rows, `1,668,332` bytes, SHA-256 `e5736a41542448a8aab7bce20abfa0602147169ab1acac98b7374af7e925f0d8`
- `diagnostic_per_object_utilities.csv.gz`: `8,000` rows, `413,827` bytes, SHA-256 `6bec3d05e91704929f2f5448b29eb1b9d8214a3c12f277b405387671490e17d8`
- `codec_per_object_utilities.csv.gz`: `28,000` rows, `1,079,149` bytes, SHA-256 `bdd95efb9f7502b8b136d3253262f9fd21ac6c0c7e2943b8f6a3910514b41495`
- `conditional_shuffle_full.csv.gz`: `5,557` rows, `326,961` bytes, SHA-256 `453b54818d8ee154d810c5bc11d506c1b5134c00deb31fcf0ece615083d067b9`

## 7. Stage-3 Phase-B Freeze Readiness

**ALL P1 & P2 AUDIT ITEMS RESOLVED — READY FOR UNCONDITIONAL PHASE-B PREREGISTRATION FREEZE**: Phase-B non-COIL (`ALOI-VIEW`) evaluation MUST specify dual separated endpoints: (1) confounder-free `fixed_beta1` mechanism contrasts (`common_pose` vs `wrong_pose` & `indep_pose`) alongside ordered + reversed-order attribution and interaction CI; (2) frozen single-weight Law 22 H=16 survival (`w = 0.23` global stress + level-appropriate `w = 0.16` intermediate) strictly separated from exploratory best-weight survival; and (3) exact serialized bitstream codec accounting with explicit metadata amortization and cooperation assumptions.
