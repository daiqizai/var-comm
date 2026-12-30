# R57-A1 Archival Evidence Recomputation, Common-Weight Reversal, Cross-Backbone Concordance & Recognition-Gap Diagnostic (`0.0` GPU-min)

- **Strict Data-Boundary Compliance**: Executed strictly read-only on archived, published derived outputs (`experiments/R55-CONFIRM_aloi_bifurc_blind/per_object_utilities.npz`, `summary.json`, `table_a_common_weight.csv`, `table_b_dev_midpoint.csv`, `common_weight_grid.csv`, and `experiments/R54-LOCK_bifurc_confirm_protocol/r54_dev_calib_utilities.npz` + locked `frozen_decision_bundle.json`). **ZERO** raw `ALOI-BIFURC-CONFIRM` images loaded or re-inferred; legacy `ALOI-CONFIRM` (`ranks 101..200`, `0/1`) and `COCO` (`0/128`) remain 100% sealed.
- **Reproducible Script**: [`reverify_r55_and_common_w.py`](reverify_r55_and_common_w.py) (`0.0` GPU-min, pure CPU).
- **Machine-Readable Outputs**:
  - [`r57_archival_reverify_summary.json`](r57_archival_reverify_summary.json)
  - [`r57_common_weight_la_minus_qg.csv`](r57_common_weight_la_minus_qg.csv)
  - [`r57_recognition_gap_table.csv`](r57_recognition_gap_table.csv)
  - [`r57_cross_backbone_concordance.csv`](r57_cross_backbone_concordance.csv)
  - Core Operating-Weight Policy Figure: [`fig_R57_weight_regime_policy_map.png`](fig_R57_weight_regime_policy_map.png) ｜ [`fig_R57_weight_regime_policy_map.pdf`](fig_R57_weight_regime_policy_map.pdf)

---

## 1. Exact Primary Endpoint Recomputation (`H = 16`, `pair = 110`, DEV-Frozen Midpoints)

Computing same-receiver `Full − Six` first, then `LearnedAttn_COIL − QualityGate_COIL` across the **same `N = 100` shared physical objects** (NOT `200` independent objects!), reproduces archived R55 results to **`max_abs_diff = 0.00e+00`**. All values below are **calibrated log-likelihood utility differences in `nat` / `mnat` (`10^-3 nat`)**, never classification accuracy percentage points (`pp`):

| Endpoint | Backbone (Shared `N=100` Cohort) | `Δ(Full − Six)` (`LA − QG`, mnat) | 95% Paired CI (mnat) | Bonferroni 97.5% CI (mnat) | `p_Holm2_1s` | MME (mnat) | Pos / Neg Objects | Max Diff vs R55 |
|---|---|---:|---|---|---:|---:|---:|---:|
| **`E1`** | **`VGGT-DINOv2-L`** | **`+2.3479`** | `[+1.6186, +3.0976]` | `[+1.5159, +3.2056]` | `2.00e-5` | `+1.00` | `75 / 25` | `0.00e+00` |
| **`E2`** | **`DINOv2-wReg-B`** | **`+2.0069`** | `[+0.8825, +3.1668]` | `[+0.7261, +3.3261]` | `3.70e-4` | `+0.50` | `61 / 39` | `0.00e+00` |

---

## 2. Common-Weight Diagnostic (`w = 0.20`, `w = 0.34`, and Full Frozen 9-Weight Grid)

Evaluated strictly using frozen DEV bitmaps on `ALOI-BIFURC-CONFIRM` (`N = 100` objects). All CIs and two-sided permutation `p`-values in this grid table are **exploratory pointwise diagnostics** (without simultaneous multiplicity adjustment across the 9 weights). This diagnostic explicitly separates **higher-order adaptation gain (`Full − Six` and `Full − Static`)** from **total auxiliary-weighted utility (`U_full`)** and **primary recognition accuracy (`Acc3`)**. **It does NOT alter the pre-registered primary endpoints (`E1/E2`)**, and it directly proves that **no universal fixed-`w` ordering holds across all operating weights**:

| Backbone | Common `w` | `LA` `Full−Six` (mnat) | `QG` `Full−Six` (mnat) | Paired `LA − QG` `Δ(Full−Six)` [95% CI] (mnat) | Pointwise 2-Sided `p` | `LA − QG` `Δ(Full−Static)` (mnat) | Total `LA − QG` `ΔU_full` [95% CI] (nat) | Active Adapting Receiver(s) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `VGGT-L` | `0.15` | `+0.17` | `0.00` | `+0.17 [+0.03, +0.31]` | `0.0143` | `+0.20` | `+0.4675 [+0.2973, +0.6400]` | `LA` only |
| `VGGT-L` | `0.18` | `+3.13` | `0.00` | `+3.13 [+2.06, +4.19]` | `1.0e-5` | `+8.23` | `+0.4756 [+0.3044, +0.6489]` | `LA` only |
| **`VGGT-L`** | **`0.20`** | **`+2.63`** | **`0.00`** | **`+2.63 [+1.94, +3.32]`** | **`1.0e-5`** | **`+5.21`** | **`+0.4800 [+0.3079, +0.6545]`** | **`LA` only** |
| `VGGT-L` | `0.22` | `+1.17` | `0.00` | `+1.17 [+0.44, +1.92]` | `0.00195` | `+1.58` | `+0.4849 [+0.3117, +0.6605]` | `LA` only |
| `VGGT-L` | `0.30` | `0.00` | `+0.29` | `-0.29 [-1.36, +0.83]` | `0.6078` | `-0.58` | `+0.5170 [+0.3356, +0.7014]` | `QG` only |
| **`VGGT-L`** | **`0.34`** | **`0.00`** | **`+0.24`** | **`-0.24 [-1.13, +0.61]` (REVERSED, CI spans 0)** | **`0.5918`** | **`-0.46`** | **`+0.5320 [+0.3461, +0.7215]`** | **`QG` only** |
| `DINOv2-B` | `0.18` | `+1.99` | `0.00` | `+1.99 [+0.11, +3.99]` | `0.0465` | `+3.77` | `+0.1953 [-0.0456, +0.4429]` | `LA` only |
| **`DINOv2-B`** | **`0.20`** | **`+2.69`** | **`0.00`** | **`+2.69 [+1.40, +4.11]`** | **`3.0e-5`** | **`+7.71`** | **`+0.1992 [-0.0428, +0.4472]`** | **`LA` only** |
| `DINOv2-B` | `0.22` | `+2.10` | `0.00` | `+2.10 [+1.37, +2.83]` | `1.0e-5` | `+3.93` | `+0.2035 [-0.0395, +0.4522]` | `LA` only |
| `DINOv2-B` | `0.25` | `-0.26` | `0.00` | `-0.26 [-1.66, +1.12]` | `0.7158` | `-0.65` | `+0.2110 [-0.0335, +0.4614]` | `LA` only |
| **`DINOv2-B`** | **`0.34`** | **`0.00`** | **`+1.39`** | **`-1.39 [-2.44, -0.43]` (POINTWISE NEGATIVE REVERSAL)** | **`0.00704`** | **`-6.97`** | **`+0.2519 [-0.0066, +0.5156]`** | **`QG` only** |

**Key Counterexample Against Universal Ordering**: At **`w = 0.34`**, both backbones exhibit **reversed point estimates** for `Δ(Full − Six)` (`VGGT-L: -0.2402 mnat`, pointwise 95% CI `[-1.1304, +0.6144]` spanning zero; `DINOv2-B: -1.3928 mnat`, pointwise 95% CI `[-2.4376, -0.4346]` strictly negative, pointwise `p_2s = 0.00704`) because `w = 0.34` sits inside `QualityGate_COIL`'s rightward-shifted DEV switching band while `LearnedAttn_COIL` stays static `AAB`! Notice also the sharp distinction between adaptation gain and total utility: even at `w = 0.34` where `QG` has higher `Full − Six`, total utility `ΔU_full` point estimates still favor `LA` on both backbones (`VGGT-L: +0.5320 [+0.3461, +0.7215] nat`; `DINOv2-B: +0.2519 [-0.0066, +0.5156] nat`, whose 95% CI slightly spans zero).

---

## 3. Cross-Backbone Object Concordance & Negative-Tail Stability (`N = 100` Shared Physical Objects)

Because `VGGT-L` and `DINOv2-B` evaluate the **exact same `N = 100` physical objects** (`ALOI-BIFURC-CONFIRM`), they constitute a paired two-backbone cohort (`100` objects, NOT `200` independent samples):
- **Both positive (`VGGT > 0` AND `DINO > 0`)**: **`50 / 100`** objects.
- **Opposite directions**: **`36 / 100`** objects (**`25`** `VGGT > 0, DINO <= 0` + **`11`** `VGGT <= 0, DINO > 0`).
- **Both non-positive (`VGGT <= 0` AND `DINO <= 0`)**: **`14 / 100`** objects.
- **Cross-backbone stability**: `Pearson r = 0.4535`, `Spearman ρ = 0.3950`.
- **Negative-tail quantiles (`LA − QG`, mnat, matching `r57_archival_reverify_summary.json` identically)**:
  - `VGGT-L`: `min = -6.33`, `p05 = -2.91`, `p10 = -1.81`, `p25 = -0.0014`, `median = +1.98`, `p75 = +4.31`, `p90 = +6.98`, `max = +13.22`.
  - `DINOv2-B`: `min = -13.33`, `p05 = -6.41`, `p10 = -5.20`, `p25 = -1.10`, `median = +1.75`, `p75 = +5.30`, `p90 = +9.21`, `max = +24.21`.

---

## 4. Recognition-Capability Gaps (`Acc1`, `Acc3`, `u_1`, `u_3`) & Strict Separation of Matching Concepts

We explicitly distinguish **(i) Accuracy Matching (`Acc3`)**, **(ii) Calibrated Log-Utility Matching (`u_3`)**, and **(iii) Mechanism Matching (`W, w_mid`)**, and **never** treat a non-significant `p`-value as proof of equivalence:

| Split | Backbone | Contrast | `ΔAcc1` [95% CI] (pp) | `ΔAcc3` [95% CI] (pp) | `Δu_1` [95% CI] (nat) | `Δu_3` [95% CI] (nat) |
|---|---|---|---:|---:|---:|---:|
| `DEV` (`ALOI-CALIB`) | `VGGT-L` | `LA − QG` | `+11.04 [+5.00, +17.15]` | `+12.50 [+5.06, +19.98]` | `+0.822 [+0.591, +1.057]` | `+0.924 [+0.642, +1.210]` |
| `DEV` (`ALOI-CALIB`) | `DINOv2-B` | `LA − QG` | `+3.79 [-1.58, +9.31]` | `-0.63 [-7.52, +6.37]` | `+0.216 [-0.066, +0.498]` | `+0.025 [-0.315, +0.367]` |
| `CONFIRM` (`R55`) | `VGGT-L` | `LA − QG` | **`+11.27 [+6.44, +16.31]`** | **`+12.19 [+6.10, +18.58]`** | **`+0.655 [+0.433, +0.881]`** | **`+0.688 [+0.427, +0.953]`** |
| `CONFIRM` (`R55`) | `DINOv2-B` | `LA − QG` | **`+9.25 [+4.02, +14.62]`** | **`+10.44 [+3.56, +17.54]`** | **`+0.365 [+0.055, +0.682]`** | **`+0.225 [-0.153, +0.612]`** |
| `CONFIRM` (`R55`) | `VGGT-L` | `QG − FA` | `0.00 [0.00, 0.00]` | `+0.88 [+0.31, +1.56]` | `+2.68e-8` | `+0.092 [+0.063, +0.122]` |
| `CONFIRM` (`R55`) | `DINOv2-B` | `QG − FA` | `0.00 [0.00, 0.00]` | `+5.65 [+3.67, +7.83]` | `-3.33e-9` | `+0.278 [+0.204, +0.357]` |

**Scientific Implication Driving Reinforcement 2 (`R57-M2`)**: Even on `DINOv2-B`, where `DEV` point estimates looked close (`ΔAcc3 = -0.63 pp`, wide 95% CI `[-7.52, +6.37] pp` — NOT equivalence!), blind confirm `ΔAcc3` diverged to `+10.44 [+3.56, +17.54] pp` while `Δu_3 = +0.225 [-0.153, +0.612] nat` spanned zero. Consequently, separating raw recognition capability from single-view vs multi-view information usage requires a **purpose-built, matched-parameter, DEV-selected capability-matching intervention** evaluated on a brand-new independent cohort (see `experiments/R57-M2_capacity_match_design/CAPACITY_MATCH_DESIGN.md`).

![R57 Operating-Weight Policy Map](fig_R57_weight_regime_policy_map.png)
