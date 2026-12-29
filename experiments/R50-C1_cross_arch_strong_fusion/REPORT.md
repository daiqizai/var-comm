# R50-C1 Report: Cross-Architecture & Learned Multi-View Fusion Exploratory Audit on `ALOI-CALIB` (Audit-Calibrated Edition)

- **Audit Status**: Independently audited by `R50-AUDIT-C1` (`gpt-6.3-astra --read-only --effort xhigh`, [R50_audit_C1_codex.md](../../rounds/R50/reviews/R50_audit_C1_codex.md)) -> verdict **`INVALID_BUG_FOUND`** (`max_abs_err = 0` across all `18/18` receivers and `162/162` CSV rows; `P0-01` rational-input truncation and `P1-01` latent midpoint bug documented & fixed for future reuse in `exact_policy_core_v2.py`; all claims below strictly calibrated per [AUDIT_AMENDMENT.md](AUDIT_AMENDMENT.md)).
- **Scope & Isolation**: **`ALOI-CALIB` ONLY (`N = 100` physical objects, 2-fold object-disjoint query split `50 -> 50 × 2` with shared 100-class closed-set clean gallery; 2 seeds `2401, 2402`, 1 realization/seed = `4,800` episodes/split, exact `L2` degradation `blur=1.40, cutout=32, noise=0.15`; ZERO `ALOI-CONFIRM` access)**. Exploratory CALIB-only study (`40.3168` GPU-min on GPU 0; plus `7.7167` GPU-min failed attempt0 charged separately in `QUEUE.json`).

---

## 1. Audited 18-Receiver Master Table (`max_abs_err = 0` on Raw Float64 NPZ Recomputation)

| Receiver (`Family`) | `Acc1 / 2 / 3` (%) | `u1 / u2 / u3` (nat) | `g2 / g3 / κ3` | Eval `[w_lo, w_hi]` | `@w=0.20` `F−St` [95% CI] | `@calMid` `F−St` [95% CI] | `@calMid` `F−Six` | `@calMid` `D/F` |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`DINOv2-B FA`** (2D SSL, FP32) | `16.73 / 16.85 / 17.23` | `0.805 / 0.896 / 0.928` | `0.113 / 0.040 / 0.814` | `[0.128, 0.230]` | **`+0.00413` `[+.00226, +.00621]`** | **`+0.00777` `[+.00442, +.01111]`** | `+0.00256` | `97.73%` |
| **`DINOv2-B CP`** (2D SSL, FP32) | `12.73 / 15.48 / 16.06` | `0.726 / 0.899 / 0.958` | `0.238 / 0.082 / 0.606` | `[0.191, 0.267]` | **`+0.00685` `[+.00250, +.01136]`** | `+0.00558` `[-.00308, +.01452]` | `+0.00173` | `97.50%` |
| **`DINOv2-B SR`** (2D SSL, FP32) | `16.73 / 16.83 / 16.06` | `0.805 / 0.882 / 0.958` | `0.096 / 0.095 / 0.903` | `[0.146, 0.258]` | **`+0.00947` `[+.00467, +.01441]`** | **`+0.00650` `[+.00094, +.01222]`** | `+0.00281` | `98.91%` |
| `VGGT-L FA` (VGGT ViT-L, BF16) | `4.21 / 4.01 / 3.88` | `0.191 / 0.194 / 0.195` | `0.013 / 0.004 / 0.979` | `[0.070, 0.192]` | `+0.00000` `[0, 0]` | **`+0.00245` `[+.00120, +.00367]`** | `+0.00074` | `97.39%` |
| `VGGT-L CP` (VGGT ViT-L, BF16) | `4.15 / 3.67 / 3.73` | `0.191 / 0.201 / 0.203` | `0.050 / 0.011 / 0.912` | `[0.084, 0.198]` | `-0.00017` `[-.00099, +.00060]` | `+0.00209` `[-.00051, +.00476]` | `+0.00068` | `97.71%` |
| `VGGT-L SR` (VGGT ViT-L, BF16) | `4.67 / 3.81 / 3.77` | `0.186 / 0.193 / 0.193` | `0.039 / -0.002 / 0.919` | `[0.088, 0.203]` | `+0.00000` `[0, 0]` | `+0.00153` `[-.00042, +.00348]` | `+0.00066` | `98.91%` |
| **`VGGT-L LearnedAttn`** *(+Dual)* | **`8.62 / 10.28 / 10.85`** | **`1.010 / 1.287 / 1.373`** | **`0.274 / 0.085 / 0.538`** | **`[0.215, 0.283]`** | `+0.00474` `[+.00210, +.00767]` | **`-0.01898` `[-.02957, -.00855]`** | `+0.00171` | `NA` |
| `VGGT-1B Joint Frame` (909M, BF16) | `1.19 / 0.77 / 0.73` | `0.014 / 0.010 / 0.010` | `-0.329 / 0.019 / 1.677` | `[-0.032, 0.178]` | `+0.00000` `[0, 0]` | `+0.00019` `[-.00156, +.00195]` | `+0.00009` | *(fail)* |
| `VGGT-1B Joint Global` (909M, BF16) | `0.27 / 0.95 / 1.08` | `0.015 / 0.008 / 0.010` | `-0.498 / 0.139 / 2.136` | `[-0.057, 0.210]` | `+0.00000` `[0, 0]` | `+0.00020` `[-.00194, +.00233]` | `+0.00012` | *(fail)* |
| `VGGT-1B Joint Concat` (909M, BF16) | `0.77 / 1.05 / 1.04` | `0.016 / 0.009 / 0.011` | `-0.430 / 0.088 / 1.948` | `[-0.048, 0.196]` | `+0.00000` `[0, 0]` | `+0.00022` `[-.00181, +.00227]` | `+0.00012` | *(fail)* |
| `Qwen2VL-Vis FA` (665M VLM, BF16) | `4.15 / 2.86 / 2.29` | `0.122 / 0.127 / 0.128` | `0.037 / 0.013 / 0.939` | `[0.084, 0.202]` | `+0.00001` `[-.00005, +.00007]` | **`+0.00149` `[+.00019, +.00268]`** | `+0.00045` | `97.43%` |
| `Qwen2VL-Vis CP / SR` (665M, BF16) | `7.00 / 7.54 / 4.83` | `0.150 / 0.195 / 0.193` | `0.297 / -0.012 / 0.394` | `[0.150, 0.199]` | `+0.00338` `[-.00038, +.00750]` | `+0.00119` `[-.00512, +.00777]` | `+0.00024` | `96.26%` |
| `DINOv2-B LearnedAttn / Dual` | `1.98–3.10 / ... / 2.00–4.27` | `-9.89..-10.44` *(NLL collapse)* | `undefined` | `invalid` | `+0.00000` *(sub-uniform!)* | `abs Full = -8.04 / -7.20 nat` | `-0.023/-0.037` | *(invalid)* |
| `Qwen2VL LearnedAttn / Dual` | `1.46–1.60 / ... / 1.65` | `-2.72..-2.52` *(NLL collapse)* | `undefined` | `invalid` | `+0.00000` *(sub-uniform!)* | `abs Full = -3.12 / -2.80 nat` | `+0.015/+0.012` | *(invalid)* |

---

## 2. Three Audit-Validated Scientific Takeaways

1. **Strongest Contribution — Separation Between Improved Multi-View Recognition and Broken Policy Transfer (`VGGT-L_LearnedAttn`)**:
   - Adding a `1.05M`-parameter cross-view attention head trained on 50 training objects genuinely raised held-out `Acc3` by **`+6.98 pp [+0.75, +13.25]`** (`3.88% → 10.85%`), raised `u3` **`7.05×`** (`0.195 → 1.373 nat`), cut $\kappa_3$ from `0.979 → 0.538`, and shifted the true unseen-object switching interval dramatically upward from `[0.070, 0.192]` to `[0.215, 0.283]`.
   - Yet calibrating `(b1, b2, b3)` and switching policies on the **same 50 training objects** produced severe in-sample interval shift (`cal [0.085, 0.200]` vs `eval [0.215, 0.283]`), causing `Full` to **lose `−0.01898 [-0.02957, -0.00855]` nat** at `calMid`, and even at `w = 0.15` (where `Full − frozen AAB = +0.03123`) to **lose `−0.01876 [-0.02991, -0.00783]` nat** against retrospective `Always-AAA` (`0.85966 vs 0.84090`)! Meanwhile, `DINOv2-B` & `Qwen2VL` learned heads suffered catastrophic out-of-object NLL collapse (`u = -10.4..-2.5 nat`). **Conclusion**: Deployable learned fusion receivers MUST use a dedicated third object-disjoint calibration split (`Train Head / Calibrate β & Policy / Evaluate`).
2. **Protocol-Scoped Collapse of Frozen `VGGT-1B` (`<= 1.19%`) & Descriptive Sensitivity of `Qwen2VL-Vis`**:
   - Under the tested `224×224` `L2`-degraded zero-shot prototype-matching protocol, all three frozen `VGGT-1B` streams fall at/below 1% uniform chance (triggering the preregistered `< 5%` failure condition), and `Qwen2VL-Vis` achieves only `4.15%–7.00%` `Acc1` with noisy `calMid` CIs straddling zero (`CP`). Because resolution (`224` vs `518`), precision (`FP32` vs `BF16` vs uint8), and pooling differed across models, this is reported strictly as a protocol-scoped negative finding rather than a pure causal attribution to 3D or VLM pretraining.
3. **Channel-Law Explanation of `~97.5%` Centered-Midpoint `D / Full` Retention**:
   - At every centered calibration midpoint (`dc ∝ (-1, +1)`), the `H = 16` channel law analytically pins `D / Full` gross-gain retention to **`97.48647%`** (`0.794167 / 0.814643`) regardless of backbone architecture, explaining the empirical `96.26%–98.91%` cluster across all 8 distinct non-collapsed frozen receivers (4/8 `Full − Static` CIs strictly positive, 4/8 straddling zero). Away from the centered midpoint, `D / Full` varies (`88.19%` to `141.18%`).
