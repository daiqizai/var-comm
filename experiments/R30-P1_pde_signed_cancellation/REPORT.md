# R30-P1 Experiment Report — Signed Forecast-Error Cancellation in Scientific PDE Packetization (`PDEBench 1D Burgers`)

- **Experiment ID**: `R30-P1` (`R30-REV` sole authorized pilot: `Blind-1`)
- **Contract Source**: [R30_adversarial_review.md](../../rounds/R30/reviews/R30_adversarial_review.md) Section 2 (`A..F`)
- **Execution Mode**: Pure CPU (`0.0` GPU-min, `0.2799 / 45.0` core-min, `24.79 s` wall, `1635.9 / 2048` MiB peak RSS, zero training)
- **Data Acquisition**: Official HuggingFace `pdebench/Burgers` (`1D_Burgers_Sols_Nu{0.001,0.1}.hdf5`) via bounded HTTP `206` range reads fetching indices `0..255` at `t=0` and contiguous range `t=20..25` (retaining `t ∈ {0, 20, 25}`; `14.64 / 512.0` MiB recorded network transfer; trajectories `256..9999` unfetched in saved slices; `0 / 18` locked holdouts touched; per `R30-AUDIT-P1`, historical acquisition resource bounds rely on custodian receipts and custodian CPU/RAM are not included in `compute_charge.jsonl`).
- **Independent Forensic Audit (`R30-AUDIT-P1`, `agy-codex --effort xhigh`)**: **`VALID_WITH_MINOR_NOTES`** (`9/9` SHA-256 PASS, `384/384` eval trajectories reconstructed from scratch at `max_abs_diff = 0.0`, `43,008/43,008` XOR cases bit-exact, `2,000`-draw bootstrap `max_abs_diff = 2.11e-15`; all 6 required report narrowings incorporated below).
- **Primary Binding Verdict**: **`STOP_S2_INSUFFICIENT_HEADROOM`** (also fails **`S3` magnitude gate** and **`S4` engineering parity gate**, while cleanly passing **`S1` integrity** and **`Q >= 0.50` mechanistic prediction**!)

---

## 1. Exact Contract & Integrity Verification (`S1` — PASS)

| Check | Primary ($\nu=0.001$) | Secondary ($\nu=0.1$) | Contract Requirement | Status |
|---|---:|---:|---|---|
| Calibration / Eval trajectories | `64` (`0..63`) / `192` (`64..255`) | `64` / `192` | `0..63` cal, `64..255` eval (`<= 384` raw) | PASS |
| Unique IC clusters (`round(u0, 6)`, cross-$\nu$ dedup) | `192` (`0` overlap w/ cal) | `192` (`0` overlap w/ cal; paired on same `256` ICs as $\nu=0.001$) | `>= 160` per regime | PASS |
| Frozen Rusanov FV Burgers stability (`64` substeps, `dt=0.050000012`, `dx=1/64`) | `all_finite=True`, `max_CFL=0.1419` | `all_finite=True`, `max_CFL=0.3182` | `all_finite` & `CFL <= 1.0` | PASS |
| Discrete mass conservation `max |mean(F(u)) - mean(u)|` | `4.44e-16` | `4.44e-16` | Exact periodic conservation | PASS |
| Orthonormal 2-level Haar roundtrip / orthogonality error | `1.11e-15` / `0.0` | `1.11e-15` / `0.0` | Machine precision | PASS |
| Input-MSE invariance spread across 105 matchings ($\max_M I_{aM} - \min_M I_{aM}$) | `4.163e-17` (`4.16e-7 × tol`) | `5.551e-17` (`5.55e-7 × tol`) | `<= 1e-10 * max(1, mean_I_a)` | PASS |
| Negative-control spread (2-of-8 uniform erasure w/o replacement) | `R`: `4.163e-17`, `I`: `5.551e-17` | `R`: `1.110e-16`, `I`: `8.327e-17` | `<= 1e-10 * max(1, mean_I_a)` | PASS |
| Equal 384-bit metadata accounting | `121+7+256`, `123+5+256`, `128+0+256` | Identical | Exact `384` bits; `38` encoder / `1` rx evals | PASS |
| Real 64-bit XOR parity bit-exact recovery (`4` slot erasures × `192` trajs) | `192 / 192` bit-exact (`0` errors) | `192 / 192` bit-exact (`0` errors) | Genuine bit-level XOR check | PASS |
| Fresh disk self-replay from `raw_metrics.npz` & `per_trajectory_eval.csv` | `max_abs_diff = 0.0` | `max_abs_diff = 0.0` | `<= 1e-12` | PASS |

---

## 2. Main Quantitative Results (Float64; `2,000` Paired IC-Cluster Bootstrap, `seed = 30802`)

### 2A. Primary Regime: $\nu = 0.001$ (Shock-Forming Burgers, `192` unique IC clusters)

- **Centered unscaled explanatory score**: **$Q = +0.7389$** (`LB95 = +0.5648`, 95% CI `[+0.5362, +0.8662]`; Pearson $r = +0.8657$, OLS slope `1.1344`; fixed unit slope with no fitted rescaling -> **clears `Q >= 0.50` mechanistic threshold!** Primary leave-one-out $Q \in [0.7314, 0.8381]$, with `traj=189` alone contributing `42.33%` of the $Q$ residual numerator.)
- **Baseline forecast floor**: `F(x) -> y` MSE = `3.3783e-3`; zero-erasure `F(z_121) -> y` MSE = `4.1894e-3`; erasure-added MSE under Random = `+1.1164e-3`.
- **Win rates**: At `1e-12` tolerance, `Signed` vs `Random` achieves **`189` wins, `2` ties, `1` loss** (`traj=189`; raw float64 `191/192` includes rounding-only `traj=76` where all 105 losses are identical), beats `Opposite-sign` on `189 / 192` (`98.44%`) trajectories, and captures **`93.7%`** of the omniscient true-target pairing oracle (`+0.61%` out of `+0.65%`).
- **Lethal parity dominance**: Causal `Adaptive omission + XOR parity (123-bit)` eliminates **`83.2%`** of the erasure-added MSE (`+0.1877e-3` vs `+1.1164e-3`), beating `Signed (121-bit)` on **`191 / 192` (`99.48%`)** trajectories (sole primary loss: `traj=234`; median per-trajectory MSE reduction `+22.57%`)! Note: fixed-operation parity accounting is modeled (receiver results reuse cached forecasts and explicit parity checks are run on the two parity arms without dummy parity ops on pairing arms).

| Arm (Bit Budget: Coarse + Meta + Payload = 384) | Mean MSE ($\times 10^{-3}$) | Median MSE ($\times 10^{-3}$) | P90 MSE ($\times 10^{-3}$) | $G_b = 1 - \sum R_{\text{signed}} / \sum R_b$ | One-Sided 95% LB | 95% Cluster Bootstrap CI |
|---|---:|---:|---:|---:|---:|---|
| **`Signed` (`121+7+256`)** | **5.273503** | **3.895838** | **8.681249** | `0.00%` | `0.00%` | `[0.00%, 0.00%]` |
| `Opposite-sign control` (`121+7+256`) | 5.362154 | 3.984668 | 8.774960 | **+1.65%** | **+1.29%** | `[+1.24%, +2.13%]` |
| `Sign-blinded` (`121+7+256`) | 5.301654 | 3.932249 | 8.717781 | +0.53% | +0.42% | `[+0.40%, +0.68%]` |
| `Source-energy balance` (`121+7+256`) | 5.312578 | 3.931510 | 8.705464 | +0.74% | +0.56% | `[+0.52%, +0.98%]` |
| `Forecast-energy balance` (`121+7+256`) | 5.313306 | 3.936078 | 8.753174 | +0.75% | +0.58% | `[+0.55%, +1.00%]` |
| `Random` (`121+7+256`, exact 105-mean) | 5.305809 | 3.930324 | 8.718055 | +0.61% | +0.48% | `[+0.46%, +0.78%]` |
| `Negative control` (`121+7+256`, 2-of-8 unif.) | 5.305809 | 3.930324 | 8.718055 | +0.61% (0.00% diff under neg. channel) | +0.48% | `[+0.46%, +0.78%]` |
| `Direct nonlinear` (`121+7+256`, causal $F(x)$) | 5.271671 | 3.895838 | 8.681249 | -0.03% | -0.09% | `[-0.10%, -0.00%]` |
| `Best fixed` (`128+0+256`, cal `0..63`) | 5.299646 | 3.932237 | 8.735237 | +0.49% | +0.34% | `[+0.31%, +0.71%]` |
| **`Adaptive omission + XOR parity` (`123+5+256`)** | **4.372868** | **2.786527** | **7.599243** | **-20.60%** | **-26.10%** | `[-26.96%, -15.14%]` |
| `Fixed omission + XOR parity` (`128+0+256`, cal) | 5.318629 | 4.056971 | 9.131104 | +0.85% | -1.93% | `[-2.52%, +3.94%]` |
| `Oracle true-target pairing` (`121`, S2 diag.) | 5.271342 | 3.895838 | 8.681249 | -0.04% (Oracle vs Rand = **+0.65%**) | -0.10% | `[-0.11%, -0.01%]` |
| `Oracle omission + parity` (`123`, diag. only) | 4.327404 | 2.773738 | 7.551583 | -21.86% | -27.75% | `[-28.59%, -16.07%]` |
| `Random` (`128+0+256`, supp. diag.) | 5.299000 | 3.906531 | 8.737612 | +0.48% | +0.33% | `[+0.30%, +0.69%]` |

### 2B. Secondary Regime: $\nu = 0.1$ (Diffusion-Dominated Burgers, `192` paired IC clusters)

- **Centered unscaled explanatory score**: **$Q = +0.9524$** (`LB95 = +0.8750`, 95% CI `[+0.8570, +0.9988]`; Pearson $r = +0.9759$, OLS slope `0.9921`; nonlinear residual `mean_pair_h_norm2 = 6.56e-12` — nearly exact linear cancellation!).
- **Aggregate MSE & Leverage**: `6 / 192` trajectories exceed the coarse-band calibration maximum `cal_max_abs(a2)=2.7440` (`[98, 139, 199, 200, 211, 244]`, max `1.662×`); `traj=200` alone contributes **`58.91%`** of secondary signed aggregate MSE (`0.1776 / 0.3016`) and **`96.35%`** of the secondary $Q$ residual numerator (removing `traj=200` raises secondary $Q$ to `0.99815`). Aggregate `Oracle vs Random` is `+0.03%` (`Signed` `1.5706e-3`, `Random` `1.5710e-3`, `Adaptive parity` `1.5570e-3`, `G_signed = -0.87%`, `LB95 = -3.64%`).
- **Sensitivity diagnostic on subsets within the coarse-band calibration maximum (`186 / 192`; detail-band clipping still present)** and stricter audit exclusions (exploratory; does not alter registered verdicts):
  - $\nu = 0.001$ within coarse-band max (`186/192`): `Q = 0.7384`, `Oracle vs Rand = +0.812%`, `Signed vs Rand = +0.760%`, `Signed vs Opp = +2.071%`, **`Signed vs AdaptPar = -26.66%`** (`AdaptPar vs Rand = +21.65%`). (Per `R30-AUDIT-P1`, removing all actually saturated cases `182/192` gives `Oracle = +0.812%, S4 = -26.00%`; removing all subband exceedances `177/192` gives `Oracle = +0.832%, S4 = -26.17%`; shared clean `168`-IC subset gives `Q = 0.8430, Oracle = +0.793%, S4 = -26.48%`.)
  - $\nu = 0.1$ within coarse-band max (`186/192`): `Oracle vs Rand = +1.522%`, `Signed vs Rand = +1.521%` (`99.9%` of oracle), `Signed vs Opp = +3.232%`, **`Signed vs AdaptPar = -36.90%`** (`AdaptPar vs Rand = +28.07%`).
  - No saturation exclusion, quantization convention (`2^(b-1)` scale or two's-complement), or fixed-parity calibration variant changes ANY binding `S1..S4` decision. Note also an exact-real float64 tie-breaking nuance on `src_energy` (`19` primary / `12` secondary ties at `<= 2.22e-16`, shifting `src_energy` `0.73552% -> 0.73768%`, `S3` joint bound unchanged).

---

## 3. Binding Stop Conditions Summary (`S1..S4`)

| Stop Condition | Metric (Primary $\nu=0.001$) | Threshold | Outcome |
|---|---|---|---|
| **S1 — Integrity** | `192` ICs/regime, `max_CFL=0.1419/0.3182`, `max_I_spread=4.16e-17/5.55e-17`, `max_neg_R_spread=4.16e-17/1.11e-16`, `384` bits charged, `14.64 MiB` transfer | All integrity checks pass | **PASS** |
| **S2 — Headroom** | `Oracle vs Random = +0.65%` (`LB95 = +0.51%`) | `>= +5.0%` | **STOP (FAIL)** |
| **S3 — Mechanism** | `Q = +0.7389` (`PASS >= 0.50`), BUT `G_s3_joint = +0.53%` (`LB95 = +0.42%`) | `Q >= 0.50` AND `G_s3_joint LB95 >= +5.0%` | **STOP (FAIL on magnitude)** |
| **S4 — Engineering** | vs best (`adaptive_parity_123`): `G_s4_joint = -20.60%` (`LB95 = -26.10%`) | `point >= -1.0%` AND `LB95 >= -1.0%` | **STOP (FAIL)** |

---

## 4. Failure-Case Forensics & Scientific Interpretation

1. **Why signed cancellation is real yet tiny (`S2`/`S3` magnitude collapse)**: On primary $\nu=0.001$, spatially adjacent residual groups account for **`99.598%`** of absolute pairwise dot products $|d_i^\top d_j|$ (non-adjacent interactions are measurable but tiny, `< 0.41%`). Because every equal-marginal matching still loses every group with probability `1/4`, it must absorb the full diagonal self-energy $\frac{1}{4}\sum_i \|d_i\|^2$ and baseline solver+quantization floor $\|F(z)-y\|^2$, capping even the omniscient pairing oracle at `+0.65%`. The lone $\nu=0.001$ trajectory where `Signed` lost to `Random` (`traj=189`: `1.0436e-2` vs `1.0430e-2`, `+5.91e-6` MSE vs predicted `-3.56e-5`) is confirmed by nonlinear decomposition to arise from the interaction between nonlinear residual $h_{ij}$ and existing forecast error, contributing `42.33%` of the primary $Q$ residual numerator.
2. **Why `Adaptive omission + XOR parity` crushes equal-marginal pairing (`S4`)**: Spending `5` protected metadata bits to omit the two least damaging spatial blocks on the current snapshot and protecting the remaining 6 blocks with one 64-bit XOR parity packet slashes primary aggregate MSE by `17.58%` vs Random (`-20.60%` for `G_signed`, `LB95 = -26.10%`; even under a strict common-121-bit base audit check, `S4 = -20.47%`), winning on `191/192` trajectories (sole loss: `traj=234`). While the calibration-selected `Fixed omission + parity` pair `(5, 7)` lost slightly in aggregate (`+0.85%` worse than `Signed`), `R30-AUDIT-P1` notes that `9 / 28` retrospective static omission pairs beat `Signed` in primary aggregate MSE (exploratory, unavailable operationally), so calibration-fixed loss does not by itself prove content adaptation is strictly necessary for static parity to beat pairing — rather, the causal adaptive-omission gain (`-20.60%`) overwhelmingly dominates both.

---

## 5. Exact Reproduction Command & Artifacts

```bash
CUDA_VISIBLE_DEVICES="" python experiments/R30-P1_pde_signed_cancellation/run_r30_p1.py
```

- Script: `experiments/R30-P1_pde_signed_cancellation/run_r30_p1.py`
- Custodian & Manifest: `rounds/R30/manifests/prepare_r30_p1_pdebench_custodian.py`, `rounds/R30/manifests/r30_p1_pdebench_manifest.json`
- Outputs: `summary.json`, `per_trajectory_eval.csv` (`384` rows), `raw_metrics.npz` (`1.41 MB`), `compute_charge.jsonl`, `sha256_ledger.json`.
