# R25-C1-S3A · Stage-3 Phase-A Mechanism Resolution & Matched-Rate Codec Audit

**Phase-A Verdict:** `PHASE_A_MIXED`

**Locked Confirmation Holdouts Opened:** `0/18` (strictly sealed)

> **Adjudication Summary:** Mixed mechanism: genuine 3D geometric alignment contributes significantly under fixed_beta1 (M1 V60>wrong_pose=True, L1..L3 all-pass=1/3), while subset-size recalibration ALSO drives a substantial fraction of the M1 kappa3 drop (pure geometry=62.8%, subset recalibration=37.2%).

## 1. Exact Reproduction Command & Asset Provenance

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$SEMCOM_CACHE_DIR/py_overlay_r19 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 TMPDIR=$SEMCOM_CACHE_DIR/tmp PYTHONDONTWRITEBYTECODE=1 $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B $SEMCOM_WORKTREE/experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py
```

- `COIL-100` ZIP SHA-256: `fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7` (exact match to unlocked dev manifest, `0/18` holdouts).
- `DINOv2-wReg-B` `model.safetensors` SHA-256: `7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362`.
- **BitImageProcessor FP32 vs GPU Bicubic BF16 Equivalence (`n=8`)**:
  - Clean images: min cosine `0.998608`, mean `0.999466`.
  - **Degraded `M1` images (closes R24 audit caveat)**: PIL-uint8 min `0.999136` / mean `0.999568`; exact-FP32 min `0.997921` / mean `0.998776`.
- **R24-C1 `M1` Exact Reproduction Check**: `common_pose/subset_beta` `κ₃=0.156932` vs R24 `0.156932` (|diff|=`0.00e+00`); `indep_pose/fixed_beta1` `κ₃=0.747972` vs R24 `log_opinion_pool` `0.747972` (|diff|=`2.22e-16`).
- **Mathematical Identities**: max `single_range=6.661e-16`, max Law 22 `|E_H-E_L-κ₃/16|=2.637e-16`, max `0_D |κ₃-1|=4.441e-16`, H=16 fast vs brute-force max diff `1.318e-15`.

## 2. Frozen Intermediate Optical Degradation Ladder (`L1..L3` + `M1`)

One-seed probe flagged initial `L1 (σ=1.0, cut=24, noise=0.10)` at `83.83% > 80%`; `L1` was adjusted once deterministically to `(σ=1.25, cut=28, noise=0.13)` while `L2`, `L3`, and `M1` stayed unchanged.

| Level | Blur σ (px) | Cutout | Noise σ | 5-Seed 1-View Acc (`common_pose`) | 5-Seed 1-View Acc (`feature_avg`) | Target Band |
|---|---:|---:|---:|---:|---:|---|
| `L1` | 1.25 | 28×28 | 0.13 | 70.99% | 69.24% | [25%, 80%] bridge |
| `L2` | 1.40 | 32×32 | 0.15 | 60.16% | 59.60% | [25%, 80%] bridge |
| `L3` | 1.70 | 40×40 | 0.20 | 33.57% | 34.24% | [25%, 80%] bridge |
| `M1` | 2.00 | 48×48 | 0.25 | 15.48% | 16.69% | R24-C1 stress |

## 3. Full `4 × 2` Mechanism Factorial at `60°` (`5`-Seed Aggregates, `10,000`-Draw Object-Clustered CIs)

| Level | Receiver | Cal Mode | Acc 1→3 | g₂ | g₃ | κ₃ [95% CI] | V_AAA (60°) | ΔV_ang [95% CI] | Ang Share | H16 Full−Six (×10⁻³) | Pass Seeds |
|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| `L1` | `common_pose` | `fixed_beta1` | 71.0%→78.6% | 0.065 | 0.014 | `0.8835` [0.852, 0.913] | 0.7243 | `0.0195` [0.011, 0.028] | 53.0% | 3.462 | 5/5 |
| `L1` | `common_pose` | `subset_beta` | 71.0%→78.6% | 0.070 | 0.016 | `0.8765` [0.844, 0.907] | 0.7271 | `0.0216` [0.011, 0.032] | 54.5% | 3.411 | 5/5 |
| `L1` | `wrong_pose` | `fixed_beta1` | 71.0%→76.9% | 0.055 | 0.015 | `0.9048` [0.873, 0.936] | 0.7196 | `0.0148` [0.006, 0.023] | 46.0% | 3.513 | 5/5 |
| `L1` | `wrong_pose` | `subset_beta` | 71.0%→76.9% | 0.058 | 0.018 | `0.9010` [0.868, 0.934] | 0.7224 | `0.0168` [0.006, 0.027] | 48.3% | 3.511 | 5/5 |
| `L1` | `indep_pose` | `fixed_beta1` | 71.0%→78.5% | 0.062 | 0.017 | `0.8933` [0.871, 0.914] | 0.7238 | `0.0181` [0.014, 0.023] | 49.9% | 3.492 | 5/5 |
| `L1` | `indep_pose` | `subset_beta` | 71.0%→78.5% | 0.066 | 0.020 | `0.8881` [0.866, 0.908] | 0.7267 | `0.0203` [0.015, 0.026] | 51.8% | 3.433 | 5/5 |
| `L1` | `feature_avg` | `fixed_beta1` | 69.2%→75.4% | 0.065 | 0.018 | `0.8872` [0.863, 0.908] | 0.7258 | `0.0211` [0.016, 0.027] | 55.1% | 3.449 | 5/5 |
| `L1` | `feature_avg` | `subset_beta` | 69.2%→75.4% | 0.066 | 0.018 | `0.8862` [0.862, 0.908] | 0.7261 | `0.0213` [0.016, 0.028] | 55.3% | 3.442 | 5/5 |
| `L2` | `common_pose` | `fixed_beta1` | 60.2%→70.8% | 0.108 | 0.025 | `0.8083` [0.759, 0.851] | 0.7496 | `0.0323` [0.021, 0.045] | 52.1% | 3.173 | 5/5 |
| `L2` | `common_pose` | `subset_beta` | 60.2%→70.8% | 0.121 | 0.030 | `0.7882` [0.739, 0.832] | 0.7575 | `0.0383` [0.024, 0.053] | 54.6% | 3.070 | 5/5 |
| `L2` | `wrong_pose` | `fixed_beta1` | 60.2%→69.3% | 0.091 | 0.028 | `0.8461` [0.803, 0.886] | 0.7417 | `0.0245` [0.013, 0.036] | 45.1% | 3.295 | 5/5 |
| `L2` | `wrong_pose` | `subset_beta` | 60.2%→69.3% | 0.100 | 0.036 | `0.8361` [0.794, 0.879] | 0.7488 | `0.0296` [0.015, 0.043] | 48.2% | 3.231 | 5/5 |
| `L2` | `indep_pose` | `fixed_beta1` | 60.2%→69.6% | 0.093 | 0.029 | `0.8434` [0.814, 0.869] | 0.7427 | `0.0244` [0.019, 0.030] | 44.2% | 3.293 | 5/5 |
| `L2` | `indep_pose` | `subset_beta` | 60.2%→69.6% | 0.100 | 0.034 | `0.8330` [0.806, 0.858] | 0.7482 | `0.0279` [0.022, 0.034] | 46.0% | 3.246 | 5/5 |
| `L2` | `feature_avg` | `fixed_beta1` | 59.6%→68.1% | 0.097 | 0.031 | `0.8373` [0.809, 0.863] | 0.7454 | `0.0282` [0.022, 0.035] | 48.7% | 3.286 | 5/5 |
| `L2` | `feature_avg` | `subset_beta` | 59.6%→68.1% | 0.098 | 0.031 | `0.8351` [0.807, 0.861] | 0.7462 | `0.0287` [0.022, 0.036] | 49.0% | 3.277 | 5/5 |
| `L3` | `common_pose` | `fixed_beta1` | 33.6%→44.9% | 0.248 | 0.065 | `0.5695` [0.422, 0.674] | 0.8317 | `0.0889` [0.060, 0.129] | 61.6% | 2.215 | 5/5 |
| `L3` | `common_pose` | `subset_beta` | 33.6%→44.9% | 0.312 | 0.106 | `0.4830` [0.383, 0.561] | 0.8765 | `0.1277` [0.097, 0.167] | 67.6% | 1.882 | 5/5 |
| `L3` | `wrong_pose` | `fixed_beta1` | 33.6%→43.5% | 0.197 | 0.063 | `0.6690` [0.564, 0.744] | 0.8059 | `0.0631` [0.043, 0.090] | 53.3% | 2.591 | 5/5 |
| `L3` | `wrong_pose` | `subset_beta` | 33.6%→43.5% | 0.236 | 0.103 | `0.6309` [0.565, 0.686] | 0.8379 | `0.0891` [0.068, 0.114] | 59.3% | 2.464 | 5/5 |
| `L3` | `indep_pose` | `fixed_beta1` | 33.6%→41.8% | 0.156 | 0.054 | `0.7423` [0.687, 0.783] | 0.7822 | `0.0351` [0.028, 0.045] | 37.1% | 2.918 | 5/5 |
| `L3` | `indep_pose` | `subset_beta` | 33.6%→41.8% | 0.176 | 0.071 | `0.7197` [0.690, 0.747] | 0.7974 | `0.0442` [0.035, 0.054] | 40.2% | 2.766 | 5/5 |
| `L3` | `feature_avg` | `fixed_beta1` | 34.2%→42.3% | 0.168 | 0.064 | `0.7282` [0.687, 0.761] | 0.7917 | `0.0406` [0.033, 0.050] | 39.0% | 2.867 | 5/5 |
| `L3` | `feature_avg` | `subset_beta` | 34.2%→42.3% | 0.173 | 0.068 | `0.7229` [0.690, 0.752] | 0.7951 | `0.0427` [0.034, 0.052] | 39.7% | 2.821 | 5/5 |
| `M1` | `common_pose` | `fixed_beta1` | 15.5%→21.6% | 0.354 | 0.084 | `0.3765` [-0.001, 0.589] | 0.8906 | `0.1474` [0.085, 0.254] | 72.6% | 1.484 | 0/5 |
| `M1` | `common_pose` | `subset_beta` | 15.5%→21.6% | 0.528 | 0.213 | `0.1569` [-0.047, 0.303] | 1.0183 | `0.2664` [0.201, 0.363] | 80.5% | 0.550 | 0/5 |
| `M1` | `wrong_pose` | `fixed_beta1` | 15.5%→19.7% | 0.244 | 0.066 | `0.5776` [0.330, 0.721] | 0.8300 | `0.0868` [0.048, 0.151] | 60.9% | 2.221 | 0/5 |
| `M1` | `wrong_pose` | `subset_beta` | 15.5%→19.7% | 0.323 | 0.144 | `0.4990` [0.370, 0.597] | 0.8938 | `0.1419` [0.104, 0.195] | 68.8% | 1.922 | 0/5 |
| `M1` | `indep_pose` | `fixed_beta1` | 15.5%→17.7% | 0.151 | 0.050 | `0.7480` [0.646, 0.804] | 0.7784 | `0.0273` [0.020, 0.039] | 30.0% | 2.881 | 5/5 |
| `M1` | `indep_pose` | `subset_beta` | 15.5%→17.7% | 0.178 | 0.075 | `0.7192` [0.692, 0.749] | 0.7996 | `0.0388` [0.031, 0.047] | 34.6% | 2.803 | 5/5 |
| `M1` | `feature_avg` | `fixed_beta1` | 16.7%→19.5% | 0.186 | 0.072 | `0.6996` [0.636, 0.742] | 0.8030 | `0.0365` [0.029, 0.048] | 31.6% | 2.734 | 5/5 |
| `M1` | `feature_avg` | `subset_beta` | 16.7%→19.5% | 0.196 | 0.081 | `0.6895` [0.657, 0.718] | 0.8109 | `0.0409` [0.033, 0.050] | 33.2% | 2.679 | 5/5 |

### 3.1 Paired Mechanism Contrasts & κ₃ Gap Attribution (`fixed_beta1` vs `subset_beta`)

| Level | κ₃(`indep`,`fix`) | κ₃(`wrong`,`fix`) | κ₃(`common`,`fix`) | κ₃(`common`,`sub`) | Pure Geom Δκ₃ vs `wrong` [95% CI] | Pure Geom ΔV₆₀ vs `wrong` [95% CI] | Pure Cal Δκ₃ (`sub`−`fix` on `cp`) [95% CI] | Geom Share / Cal Share of Total Gap |
|---|---:|---:|---:|---:|---|---|---|---|
| `L1` | 0.8933 | 0.9048 | 0.8835 | 0.8765 | `-0.0212` [-0.036, -0.009] | `0.0047` [0.001, 0.009] | `-0.0070` [-0.016, 0.004] | 58.0% / 42.0% |
| `L2` | 0.8434 | 0.8461 | 0.8083 | 0.7882 | `-0.0378` [-0.058, -0.021] | `0.0079` [0.003, 0.013] | `-0.0201` [-0.036, -0.001] | 63.6% / 36.4% |
| `L3` | 0.7423 | 0.6690 | 0.5695 | 0.4830 | `-0.0995` [-0.153, -0.060] | `0.0258` [0.012, 0.043] | `-0.0866` [-0.140, -0.012] | 66.6% / 33.4% |
| `M1` | 0.7480 | 0.5776 | 0.3765 | 0.1569 | `-0.2011` [-0.345, -0.115] | `0.0606` [0.030, 0.109] | `-0.2196` [-0.334, -0.013] | 62.8% / 37.2% |

### 3.2 Reversed-Chirality Sensitivity Check (`wrong_pose_rev60` = `(0°, -60°, -120°)`)

| Level | Cal Mode | Acc3 (`cp` vs `wp_180_90` vs `wp_rev60`) | κ₃ (`cp` vs `wp_180_90` vs `wp_rev60`) | ΔV₆₀ (`cp` − `wp_rev60`) [95% CI] |
|---|---|---|---|---|
| `L1` | `fixed_beta1` | 78.6% / 76.9% / 77.9% | 0.8835 / 0.9048 / 0.8893 | `0.0026` [0.002, 0.004] |
| `L1` | `subset_beta` | 78.6% / 76.9% / 77.9% | 0.8765 / 0.9010 / 0.8820 | `0.0027` [0.002, 0.004] |
| `L2` | `fixed_beta1` | 70.8% / 69.3% / 70.1% | 0.8083 / 0.8461 / 0.8143 | `0.0026` [0.002, 0.004] |
| `L2` | `subset_beta` | 70.8% / 69.3% / 70.1% | 0.7882 / 0.8361 / 0.7939 | `0.0025` [0.002, 0.004] |
| `L3` | `fixed_beta1` | 44.9% / 43.5% / 44.5% | 0.5695 / 0.6690 / 0.5768 | `0.0034` [0.002, 0.005] |
| `L3` | `subset_beta` | 44.9% / 43.5% / 44.5% | 0.4830 / 0.6309 / 0.4914 | `0.0036` [0.002, 0.005] |
| `M1` | `fixed_beta1` | 21.6% / 19.7% / 21.5% | 0.3765 / 0.5776 / 0.3838 | `0.0024` [0.001, 0.004] |
| `M1` | `subset_beta` | 21.6% / 19.7% / 21.5% | 0.1569 / 0.4990 / 0.1678 | `0.0034` [0.001, 0.006] |

### 3.3 Fitted Beta Ledger & Boundary Audit (`fitted_betas.csv`)

- Total fitted beta records exported: `1200` (`960` factorial + codec fits).
- **Zero infinite betas verified**: `min=22.1759`, `max=49.3695` (bounds `[1e-4, 100.0]`).
- Boundary hits across ALL records: lower (`1e-4`) = `0`, upper (`100.0`) = `0` (factorial upper hits = `0`).

| Level | Receiver | Mean β₁ | Mean β₂ (60°) | Mean β₃ (60°) | Upper Hits (`β=100`) |
|---|---|---:|---:|---:|---:|
| `L1` | `common_pose` | 35.56 | 43.63 | 45.83 | 0 |
| `L1` | `wrong_pose` | 35.56 | 42.50 | 45.92 | 0 |
| `L1` | `indep_pose` | 35.56 | 43.28 | 46.34 | 0 |
| `L1` | `feature_avg` | 34.62 | 37.21 | 37.66 | 0 |
| `L2` | `common_pose` | 33.05 | 42.25 | 45.05 | 0 |
| `L2` | `wrong_pose` | 33.05 | 40.33 | 44.25 | 0 |
| `L2` | `indep_pose` | 33.05 | 39.61 | 42.26 | 0 |
| `L2` | `feature_avg` | 34.26 | 36.73 | 37.31 | 0 |
| `L3` | `common_pose` | 28.54 | 40.00 | 44.20 | 0 |
| `L3` | `wrong_pose` | 28.54 | 36.89 | 41.32 | 0 |
| `L3` | `indep_pose` | 28.54 | 34.22 | 36.56 | 0 |
| `L3` | `feature_avg` | 33.15 | 36.34 | 37.58 | 0 |
| `M1` | `common_pose` | 22.28 | 34.55 | 39.68 | 0 |
| `M1` | `wrong_pose` | 22.28 | 29.85 | 33.72 | 0 |
| `M1` | `indep_pose` | 22.28 | 26.51 | 28.35 | 0 |
| `M1` | `feature_avg` | 28.69 | 31.82 | 33.12 | 0 |

## 4. True Matched-Rate `FP32` / `Full-768 INT8` Codec & Unequal-Pair Protocol Audit (`60°`, `subset_beta`)

> **Side-Information & Cooperation Accounting:** Uncoded FP32: 24576b/view (0b header, no cross-camera coop); Uncoded Full768-INT8: 6144b/view (49152b static quant bounds, no cross-camera coop); RS(3,1) PCA256-FP32: 8192b/view = 1/3 FP32 (6316032b static PCA basis, requires 3-cam coop); RS(3,1) PCA256-INT8: 2048b/view = 1/3 INT8 (6332416b static PCA+quant, requires 3-cam coop); RS(3,1) Full768-2bit: 1536b/view = 1/4 INT8 (49152b static quant bounds, requires 3-cam coop).

| Level | RX | Pair Mode | V_AAA (FP32) | V_AAA (INT8 self / Δ vs FP32) | λ* (+1 blk) | ΔRS(3,2) sys | ΔRS(3,1) PCA256-FP32 (true f32) | ΔRS(3,1) PCA256-INT8 (vs INT8 / vs FP32) | ΔRS(3,1) 2-bit (vs INT8 / vs FP32) |
|---|---|---|---:|---|---:|---:|---:|---|---|
| `L1` | `common_pose` | `uniform_avg` | 0.7271 | 0.7271 (-0.0001) | 0.1231 | -0.0674 | 0.0149 | 0.0148 / 0.0148 | 0.0176 / 0.0176 |
| `L1` | `common_pose` | `fixed_adj_60` | 0.7271 | 0.7271 (-0.0001) | 0.1228 | -0.0683 | 0.0149 | 0.0148 / 0.0148 | 0.0176 / 0.0176 |
| `L1` | `common_pose` | `fixed_wide_120` | 0.7271 | 0.7271 (-0.0001) | 0.1235 | -0.0655 | 0.0149 | 0.0148 / 0.0148 | 0.0176 / 0.0176 |
| `L1` | `feature_avg` | `uniform_avg` | 0.7261 | 0.7261 (-0.0001) | 0.1227 | -0.0681 | 0.0171 | 0.0171 / 0.0170 | 0.0177 / 0.0176 |
| `L1` | `feature_avg` | `fixed_adj_60` | 0.7261 | 0.7261 (-0.0001) | 0.1225 | -0.0690 | 0.0171 | 0.0171 / 0.0170 | 0.0177 / 0.0176 |
| `L1` | `feature_avg` | `fixed_wide_120` | 0.7261 | 0.7261 (-0.0001) | 0.1232 | -0.0664 | 0.0171 | 0.0171 / 0.0170 | 0.0177 / 0.0176 |
| `L2` | `common_pose` | `uniform_avg` | 0.7575 | 0.7575 (-0.0001) | 0.1212 | -0.0720 | 0.0311 | 0.0311 / 0.0309 | 0.0312 / 0.0311 |
| `L2` | `common_pose` | `fixed_adj_60` | 0.7575 | 0.7575 (-0.0001) | 0.1207 | -0.0739 | 0.0311 | 0.0311 / 0.0309 | 0.0312 / 0.0311 |
| `L2` | `common_pose` | `fixed_wide_120` | 0.7575 | 0.7575 (-0.0001) | 0.1221 | -0.0683 | 0.0311 | 0.0311 / 0.0309 | 0.0312 / 0.0311 |
| `L2` | `feature_avg` | `uniform_avg` | 0.7462 | 0.7462 (-0.0001) | 0.1211 | -0.0722 | 0.0292 | 0.0293 / 0.0291 | 0.0274 / 0.0272 |
| `L2` | `feature_avg` | `fixed_adj_60` | 0.7462 | 0.7462 (-0.0001) | 0.1209 | -0.0732 | 0.0292 | 0.0293 / 0.0291 | 0.0274 / 0.0272 |
| `L2` | `feature_avg` | `fixed_wide_120` | 0.7462 | 0.7462 (-0.0001) | 0.1216 | -0.0702 | 0.0292 | 0.0293 / 0.0291 | 0.0274 / 0.0272 |
| `L3` | `common_pose` | `uniform_avg` | 0.8765 | 0.8765 (-0.0004) | 0.1117 | -0.0957 | 0.0957 | 0.0957 / 0.0952 | 0.0857 / 0.0853 |
| `L3` | `common_pose` | `fixed_adj_60` | 0.8765 | 0.8765 (-0.0004) | 0.1103 | -0.1015 | 0.0957 | 0.0957 / 0.0952 | 0.0857 / 0.0853 |
| `L3` | `common_pose` | `fixed_wide_120` | 0.8765 | 0.8765 (-0.0004) | 0.1146 | -0.0841 | 0.0957 | 0.0957 / 0.0952 | 0.0857 / 0.0853 |
| `L3` | `feature_avg` | `uniform_avg` | 0.7951 | 0.7949 (-0.0004) | 0.1165 | -0.0838 | 0.0584 | 0.0583 / 0.0579 | 0.0478 / 0.0473 |
| `L3` | `feature_avg` | `fixed_adj_60` | 0.7951 | 0.7949 (-0.0004) | 0.1162 | -0.0851 | 0.0584 | 0.0583 / 0.0579 | 0.0478 / 0.0473 |
| `L3` | `feature_avg` | `fixed_wide_120` | 0.7951 | 0.7949 (-0.0004) | 0.1171 | -0.0812 | 0.0584 | 0.0583 / 0.0579 | 0.0478 / 0.0473 |
| `M1` | `common_pose` | `uniform_avg` | 1.0183 | 1.0183 (-0.0013) | 0.0983 | -0.1292 | 0.1660 | 0.1661 / 0.1645 | 0.1514 / 0.1499 |
| `M1` | `common_pose` | `fixed_adj_60` | 1.0183 | 1.0183 (-0.0013) | 0.0963 | -0.1374 | 0.1660 | 0.1661 / 0.1645 | 0.1514 / 0.1499 |
| `M1` | `common_pose` | `fixed_wide_120` | 1.0183 | 1.0183 (-0.0013) | 0.1024 | -0.1128 | 0.1660 | 0.1661 / 0.1645 | 0.1514 / 0.1499 |
| `M1` | `feature_avg` | `uniform_avg` | 0.8109 | 0.8106 (-0.0011) | 0.1148 | -0.0880 | 0.0605 | 0.0603 / 0.0591 | 0.0481 / 0.0470 |
| `M1` | `feature_avg` | `fixed_adj_60` | 0.8109 | 0.8106 (-0.0011) | 0.1145 | -0.0893 | 0.0605 | 0.0603 / 0.0591 | 0.0481 / 0.0470 |
| `M1` | `feature_avg` | `fixed_wide_120` | 0.8109 | 0.8106 (-0.0011) | 0.1155 | -0.0853 | 0.0605 | 0.0603 / 0.0591 | 0.0481 / 0.0470 |

## 5. Exact H=16 Conditional-Shuffle Audit & Compute Ledger

- Qualifying zero-gain (`Full−Six <= 1e-14`) exceptions across all 576 factorial rows: `0`.
- Minimum conditional-shuffle removal across ALL passing weights: `128.91%` (`>= 80%` required).

| Stage | Result | Wall s | CPU s | GPU s | Peak VRAM (GiB) | Cumul Wall s / Cap s |
|---|---|---:|---:|---:|---:|---:|
| `S1` | `PASS` | 59.92 | 11.32 | 3.39 | 5.12 | 59.92 / 90 |
| `S2` | `PASS` | 134.85 | 134.37 | 129.00 | 7.49 | 194.77 / 270 |
| `S3` | `PASS` | 5.29 | 5.25 | 0.00 | 7.49 | 200.07 / 320 |
| `S4` | `PASS` | 5.00 | 4.56 | 4.03 | 7.49 | 205.07 / 350 |
| `S5` | `PASS` | 0.79 | 0.78 | 0.00 | 7.49 | 205.87 / 360 |

## 6. Artifact Digests & Size Compliance (`< 4 MB`)

- `factorial_results_5seed.csv`: `576` rows, `270,637` bytes, SHA-256 `311d742c241a01634546b6c4dea87d4e5ba5d01bc671aafc7e0aeebb1d4694dd`
- `fitted_betas.csv`: `1,200` rows, `142,581` bytes, SHA-256 `e289ecad081e9cb55e6293bf6bd46b4ce5b621c27da0672b30c232bae007cbeb`
- `protocol_matched_codec.csv`: `48` rows, `67,303` bytes, SHA-256 `6fae6398367627ed905cc54ffcddc130713ef03cc20b773b0598bed28a59cd24`
- `per_object_utilities.csv.gz`: `48,000` rows, `1,451,384` bytes, SHA-256 `500246fd45b13e5a16d5d0af001ce06012cac55c6e781a5785df1de24bc5928c`

## 7. Stage-3 Phase-B Readiness Recommendation

**CONDITIONAL PHASE-B FREEZE (REQUIRES EXPLICIT DUAL-ENDPOINT DESIGN)**: Both 3D geometry and subset-size recalibration contribute meaningfully. Phase-B preregistration MUST evaluate both `fixed_beta1` (primary confounder-free mechanism endpoint) and `subset_beta` (secondary) separately, alongside `feature_avg` Law 22 survival across intermediate and stress degradations.
