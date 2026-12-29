# AUDIT AMENDMENT — `R50-C1` (`INVALID_BUG_FOUND` — Original Artifacts Preserved Unmodified; All `P0/P1/P2` Corrections Applied & Verified)

- **Audit Report**: [`rounds/R50/reviews/R50_audit_C1_codex.md`](../../rounds/R50/reviews/R50_audit_C1_codex.md) (`agy-codex`, `gpt-6.3-astra`, `--read-only --ephemeral --effort xhigh`, `10m43s`, `0.0` GPU-min)
- **Binding Verdict**: **`INVALID_BUG_FOUND`** (All `18 / 18` receiver NPZ arrays and `162 / 162` CSV rows independently reproduced with **`max_abs_err = 0`**; zero `ALOI-CONFIRM` access; two code-level qualification bugs + material methodological confounders identified and corrected below without rewriting audited files).
- **Preservation Attestation**: All five audited files (`exact_policy_core.py`, `run_r50_c1.py`, `r50_c1_summary.json`, `r50_c1_cross_arch_summary.csv`, `r50_c1_per_object_utilities.npz`) are preserved **100% unmodified**; the `P0-01` rational-input fix is issued separately in `exact_policy_core_v2.py` (verified `0` error across all auditor fixtures).

---

## 1. Code & Qualification Fixes (`P0-01`, `P1-01`)

1. **`P0-01` (Rational-Input Truncation in `exact_policy_core.py:143–157, 169–183`)**:
   - **Defect**: `u_f = [Fraction(float(x)) for x in u8]` coerced exact `Fraction` inputs through `binary64`, failing the embedded self-test (`dc_E + dc_O = +1/180143985094819840`) and reversing the auditor's exact-tie counterexample (`u[3]=9/20, u[5]=7/20, w=1/5`, flipping `AAA -> AAB` with `H=16` rate errors of `0.016951` Full, `0.032982` Six, `0.074757` D).
   - **Scope Impact**: Did NOT alter any reported `R50-C1` binary64 empirical table row (`max_abs_err = 0` across all `18/18` receivers and `324/324` fold policies, all invariant under ±1 ULP root perturbations), but invalidates any claim that `exact_policy_core.py` passed exact-rational qualification.
   - **Fix Verified (`exact_policy_core_v2.py`, `0.0` GPU-min)**: Preserves `Fraction`/`int` directly (`x if isinstance(x, Fraction) else (Fraction(x) if isinstance(x, int) else Fraction(float(x)))`) in both `action_diffs_exact_frac` and `compute_switching_roots_exact`, separates exact-rational fixtures from binary64 fixtures, and asserts exact decision rates & SHA-256 hashes on all auditor counterexamples (`[-1, 1]`, `[-1, 1/3]`, `[-1, 1/9]`, `[-1, 1-2^-60]`, `11/20+1/4`, and `9/20+7/20`).
2. **`P1-01` (Silent Zero Initialization on Invalid Calibration Midpoints in `run_r50_c1.py:375, 424–433, 475–488`)**:
   - **Defect**: If either fold's calibration root were invalid, `mid_obj` retained zero arrays and still aggregated `0 [0, 0]`. (All `36/36` submitted calibration roots in `R50-C1` were valid, so no published table was corrupted.)
   - **Fix**: Fixed in `exact_policy_core_v2.py` to return explicit `None` midpoint statistics whenever any fold root is invalid.
3. **Persistence & Docstring Disclosures (`P1/P2`)**:
   - `run_r50_c1.py` did not serialize `u_cal_fold_8`, exact midpoint/rate fractions, or decision digests into `r50_c1_summary.json` (auditor conditionally reconstructed all `324/324` policies from persisted fold roots). Future runs MUST persist full fold `u_cal_8`, fractions, hashes, and calibration scores.
   - Executed run used **2 seeds (`2401, 2402`), 1 realization/seed (`4,800` episodes/split, RNG `100s+2` / `100s+1002`), exact `L2` (`1.40 / 32 / 0.15`)**, deviating from `R46`'s 5 seeds × 3 realizations (`36,000` episodes/split) and from stale docstrings/progress messages in `run_r50_c1.py:7–8, 100, 594` (which still said 3 seeds / `2.0/48/0.35`).
   - `w = 0.40` in `r50_c1_cross_arch_summary.csv` is explicitly labeled an **exploratory addition** beyond the registered `[0.10, 0.30]` grid in `R50_RESEARCH_DESIGN.md:21`.
   - `cal_midpoint` CSV column `w_val` is the average of the two fold-specific applied calibration midpoints (`0.5*(fold0_w_mid + fold1_w_mid)`), distinct from the pooled evaluation midpoint `w_mid`.
   - Cost accounting correction: `VGGT-DINOv2-L` `ms_per_view` (`run_r50_c1.py:688–708`) included the joint single-view aggregator forward pass; `vram_peak_gib` (`5.713 / 7.033 GiB`) is global rather than per-receiver; learned-head inference latency was omitted.

---

## 2. Mandatory Scientific Claim Calibrations (`R50_audit_C1_codex.md §4`)

1. **`DINOv2-B` vs `R46-C1` Parity (Partial, NOT Exact)**:
   - `FA` (`κ3: 0.8145 vs 0.8139`, `@0.20 F−St: +0.00411 vs +0.00413`) and `SR` (`κ3: 0.9203 vs 0.9030`, `@0.20 F−St: +0.01016 vs +0.00947`) agree closely; **`CP` differs materially (`R46: −0.00474` vs `R50: +0.00685`, paired difference `+0.01159 [+0.00208, +0.02128]` nat)** due to seed/realization count and protocol differences. Exact parity across all three receivers is withdrawn.
2. **`VGGT-1B` & `VGGT-DINOv2-L` Scope Limits (No Pure Causal Attribution)**:
   - All three frozen `VGGT-1B` streams collapsed to uniform chance (`Acc1 = 0.27%–1.19%`, singleton utility CIs straddling 0 in `3,708–4,752 / 20,000` bootstrap draws), triggering the preregistered failure condition (`Acc1 < 5%`).
   - Because backbones differed simultaneously in checkpoint provenance (`VGGT`-fine-tuned ViT-L vs standard DINOv2-L), resolution (`224×224` vs `VGGT` native `518×518`), precision (`FP32` vs `BF16` vs uint8-rounded `Qwen2VL`), and pooling descriptor (`CLS` vs mean-patch vs mean-merged-token), **`R50-C1` does NOT isolate a pure causal effect of 3D pretraining or cross-view attention**. The warranted claim is strictly protocol-scoped: *under this `224×224` `L2`-degraded zero-shot prototype-matching protocol, frozen `VGGT-1B` descriptors fail identity recognition (`<= 1.19%`)*.
3. **`Qwen2VL-Vis` Exploratory Observation**:
   - `CP` raised `Acc1` (`4.15% → 7.00%`, paired `+2.85 pp [-0.06, +6.08]`, CI straddles 0) and shifted `κ3` (`0.939 → 0.394`), but `Acc3` fell to `4.83%` (`g3 = -0.012`), `calMid F−St` CI crossed zero (`[-0.00512, +0.00777]`), and fold-1 reversed the `E/O` root order. Treated strictly as exploratory.
4. **Core Confirmed Finding — Recognition vs Policy-Transfer Separation in Learned Fusion (`VGGT-L_LearnedAttn`)**:
   - `VGGT-L_LearnedAttn` genuinely boosted unseen-object `Acc3` (`3.88% → 10.85%`, paired `+6.98 pp [+0.75, +13.25]`) and `u3` (`0.195 → 1.373 nat`) on the closed-set 100-class gallery, while shifting evaluation roots upward (`[0.070, 0.192] → [0.215, 0.283]`).
   - However, reusing the 50 training objects for temperature & policy calibration (with `6/6` VGGT-L Attn betas hitting the `100.0` cap and `41/108` total betas hitting `100.0`) caused severe calibration-to-evaluation root mismatch (`cal [0.085, 0.200]` vs `eval [0.215, 0.283]`), making `calMid Full − Static = −0.01898 [-0.02957, -0.00855]` nat!
   - **Counterfactual Audit Proof at `w = 0.15`**: The apparent `+0.03123 [+0.02443, +0.03808]` gain of `Full` over frozen static `AAB` (`0.84090 vs 0.80967`) is a **wrong-static-baseline artifact** — retrospective `Always-AAA` achieves **`0.85966 nat` (`Full − Always-AAA = −0.01876 [-0.02991, -0.00783]` nat)**! Information-dependent gain survives over `Shuffled` (`+0.00692`) and `Six` (`+0.00386`) but cannot overcome the transferred static-action error.
   - Similarly, on `DINOv2-B` & `Qwen2VL` `LearnedAttn/Dual`, extreme training overfit (`u_cal ≈ 4.3–4.6` vs `u_eval = −10.4` to `−2.5 nat`) produced sub-uniform absolute Full utilities (`−8.04` to `−2.80 nat`); their apparent positive `Full − Static` deltas are invalid for practical communication claims.
5. **Channel-Mechanism Explanation of `97.5%` `D / Full` Midpoint Retention (Universal Sufficiency Withdrawn)**:
   - Across the 8 distinct non-collapsed frozen receivers, `calMid` `D / Full` point estimates fall in `96.26%–98.91%`, **but 4/8 `Full − Static` CIs cross zero** (`Qwen CP` has `7,433/20,000` non-positive bootstrap denominators).
   - **Key Mathematical Insight (Auditor §4.E)**: Every centered calibration midpoint induces the exact same normalized decision problem `dc ∝ (-1, +1)`. At `H = 16`, `Full` gives `P(AAA|E)=0.101154, P(AAA|O)=0.915797` (`sep = 0.814643`) while `D` gives `P(AAA|E)=0.140295, P(AAA|O)=0.934462` (`sep = 0.794167`), whose exact ratio is **`97.48647%`** purely from the `H = 16` channel law! Away from the centered midpoint, retention varies widely (`88.19%` on `VGGT-L SR @ 0.10`, `90.33%` on `DINO-B CP @ 0.25`, `141.18%` on `DINO-B SR @ 0.15`). Claim is rigorously narrowed to this exact channel-level property.
