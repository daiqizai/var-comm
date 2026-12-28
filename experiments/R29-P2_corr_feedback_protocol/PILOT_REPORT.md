# R29-P2 (Blind-3) — Forward-Reverse Correlated Erasure Channel Protocol Reversal & CORD-v2 Empirical-Prior Stress Test

- **Primary Verdict (`PRIMARY_STRICT_COMPLETE`, uniform 50/50)**: **`RETAIN_ORDERING_THEOREM_ONLY_TERMINATE_ADAPTIVE_FEEDBACK`**
- **Sensitivity Verdict (`SENSITIVITY_FULL_VALID`, uniform 50/50)**: **`KILL_STOP_EMPIRICAL_GATE_FAIL`**
- **Compute**: `865.14 s` wall, `733.66 s` CPU (`12.2277 / 60.0` CPU-core-min), **`0.0` GPU-min**
- **Holdout Hygiene**: `0/18` locked holdouts opened (`CORD-V2-TEST100` `SEALED_UNTOUCHED`; `60` CORD-train clusters `RESERVED_LOCKED`); self-replay `max_abs_diff = 0.000e+00`

## 1. Exact Analytical Verification (`R29-REV` Independent Table)
- Verified all 14 analytical protocol cells (`0.3750, 0.3000, 0.4375, 0.3750, 0.3000`) and all 11 points of $L^*(r)=\min(3/8, 3/4-r/2)$ to `<= 1e-14`.

## 2. CORD-v2 Empirical-Prior Gate Summary (`uniform_50_50`)

| Cohort | EVAL Clusters (Receipts) | `S1` Data | `S2` r=0.50 Detail>Common [95% CI] | `S2` r=0.90 Common>Detail [95% CI] | `S3` Intent Gain r=0.90 [95% CI] | `S3` Cross-Regime Inc [95% CI] | `S4` Unr vs Best Static (ShG / Switch) | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `PRIMARY_STRICT_COMPLETE` | 120 (226) | True | +0.0498 [+0.0399, +0.0612] | +0.0420 [+0.0241, +0.0645] | +0.0420 [+0.0241, +0.0645] | +0.0420 [+0.0241, +0.0645] | +0.0000 / +0.0394 | `RETAIN_ORDERING_THEOREM_ONLY_TERMINATE_ADAPTIVE_FEEDBACK` |
| `SENSITIVITY_FULL_VALID` | 178 (426) | True | +0.0546 [+0.0393, +0.0718] | +0.0297 [-0.0090, +0.0672] | +0.0297 [-0.0090, +0.0672] | +0.0297 [-0.0090, +0.0672] | +0.0000 / +0.0013 | `KILL_STOP_EMPIRICAL_GATE_FAIL` |

## 3. Intent-Prior Stress Test (`PRIMARY_STRICT_COMPLETE`, `EVAL` Expected Loss)

| Intent Prior | Unr (r=0.50 / 0.90) | CommonFirst (0.50 / 0.90) | DetailFirst (0.50 / 0.90) | NoIntent (0.50 / 0.90) | SharedG Avg | Switch Avg | Unr Avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform_50_50` | 0.2544 / 0.2124 | 0.3042 / 0.2124 | 0.2544 / 0.2544 | 0.2544 / 0.2544 | 0.2334 | 0.2728 | 0.2334 |
| `skew_65_35` | 0.2442 / 0.2020 | 0.2905 / 0.2020 | 0.2442 / 0.2442 | 0.2442 / 0.2442 | 0.2231 | 0.2399 | 0.2231 |
| `skew_35_65` | 0.2398 / 0.2227 | 0.3055 / 0.2227 | 0.2398 / 0.2398 | 0.2398 / 0.2398 | 0.2313 | 0.2624 | 0.2313 |
| `negctrl_80_20` | 0.2031 / 0.2031 | 0.2613 / 0.1917 | 0.2031 / 0.2031 | 0.2031 / 0.2031 | 0.2031 | 0.2070 | 0.2031 |
| `negctrl_20_80` | 0.2252 / 0.2252 | 0.3069 / 0.2331 | 0.2252 / 0.2252 | 0.2252 / 0.2252 | 0.2252 | 0.2675 | 0.2252 |
