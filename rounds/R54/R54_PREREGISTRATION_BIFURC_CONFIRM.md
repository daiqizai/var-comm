# Round 54 Pre-Registration & Protocol Lock — Independent Blind Verification of Two-Mechanism Multi-View Fusion Bifurcation (`ALOI-BIFURC-CONFIRM`, `N = 100` Unseen Physical Objects)

- **Document ID**: `R54_PREREGISTRATION_BIFURC_CONFIRM_v1`
- **Authorization & Quota Scope**: One-time grant `C-R53-VERIFY-01` (`60.0000` A800 GPU-min cap, strictly separate from prior intact rolling window `359.9268 / 360.0000` GPU-min; rehearsal `<= 10.0` GPU-min, single blind confirmation run target `~5–15` GPU-min, hard cap `<= 25.0` GPU-min; never renewed automatically).
- **Stage Mission Focus**: Multi-view higher-order packet loss (`P_E` vs `P_O`) and two-mechanism fusion bifurcation (`LearnedAttn_COIL` vs `QualityGate_COIL`). All new `VAR` experiments are paused while preserving all audited `R50–R52` code, outputs, and negative evidence (retaining the `R52` judgment that perceptual `LPIPS` improvement does not substitute for factual accuracy).
- **Historical Evidence Classification**:
  - `R53-C1 v1` (`run_r53_c1.py` & root CSVs): Permanently labeled **corrected historical version (`INVALID_BUG_FOUND`)**, preserved unmodified as forensics. Authoritative theory synthesis is **`R53-C1 v2`** (`run_r53_c1_v2.py` & `v2/`, audited `PASS_WITH_AMENDMENTS`, `max_abs_err = 0.0` across `20,844` cells).
  - `R50–R53` `ALOI-CALIB` (`ranks 1–100`, `100` objects) & `COIL-100` (`100` objects): Permanently classified as **development / calibration evidence (`DEV`)** — never used as independent confirmation.

---

## 1. The Single Scientific Question

> **Under equal 1-packet and 2-packet arrival probabilities with distinct 3-packet joint arrival laws (`P_E: P(111)=9/32` vs `P_O: P(111)=11/32`), why do two receivers with nearly identical final 3-view recognition performance yield vastly different channel-adaptation gains? Can we predict this difference strictly from development data (`COIL-100` + `ALOI-CALIB`) and verify it on brand-new unseen physical objects that never participated in training, hyperparameter tuning, temperature fitting, or policy selection?**

---

## 2. Cohort Governance, Holdout Isolation & Representativeness

### 2.1 Read-Only Audit of Legacy `ALOI-CONFIRM` (`ranks 101–200`) — Kept 100% Sealed

Read-only inspection of `rounds/R28/reviews/R28_audit_C1_codex.md`, `experiments/R49-QUAL3_aloi_confirm_final_lock/AUDIT_AMENDMENT.md`, `rounds/R49/reviews/R49_qual3_audit_codex.md`, and `QUEUE.json` (with **zero listing, reading, decoding, or caching** of `ALOI_CONFIRM` PNGs or `aloi_confirm_manifest.json`) confirms:
- **Purpose & Locked Scope**: `ALOI-CONFIRM` (`ranks 101–200`, `100` objects, `7,200` PNGs) was locked in `R28/R46/R49` specifically for legacy `DINOv2-B` Track 1 (`6` frozen/late-fusion rx × `2` beta × `3` spacing × `3` degradation levels × `5` seeds + `24,000`-burst `INT8` wire test) and Track 2 (`FFCFFCC, w = 0.20`).
- **Consumption Status**: **`0 / 1` confirmation attempts consumed; `0` confirmation PNGs decoded in `R28–R53`**.
- **Decision**: **Preserve `ALOI-CONFIRM` (`ranks 101–200`) 100% SEALED (`0/1`)** without modifying its legacy commitments, `R49 NO-GO` forensic record, or legacy eligibility gates. All `18/18` historical holdouts and `COCO2017` `128` confirm images (`0/128`) likewise remain 100% sealed.

### 2.2 Pre-Registration of Brand-New Unseen Cohort `ALOI-BIFURC-CONFIRM` (`ranks 201–300`)

To test the `R51–R53` two-mechanism fusion bifurcation prediction without altering legacy `ALOI-CONFIRM` commitments or peeking at previously extracted directories, we pre-register a brand-new, physically unextracted cohort drawn deterministically from the existing `R28` cryptographic permutation of the official `ALOI-VIEW` archive (`aloi_red4_view.tar`, `1,913,379,328` bytes, SHA-256 `4439e76259179587935e7b124b89e83ef703fb4b5d74fe040bd7f097975cc34f`, research-only license):
- **Deterministic Object Definition**: Rank all `1,000` integer object IDs `1..1000` by `SHA-256(f"R28-ALOI-v1/{oid:04d}")` ascending (breaking ties numerically).
  - Ranks `1..100` (`100` objects): `ALOI-CALIB` (**DEV** — permanently used for calibration/development).
  - Ranks `101..200` (`100` objects): Legacy `ALOI-CONFIRM` (**SEALED `0/1`**, never touched).
  - **Ranks `201..300` (`N = 100` physical objects, `7,200` PNGs)**: **`ALOI-BIFURC-CONFIRM`** (**NEW BLIND CONFIRMATION COHORT**).
  - Ranks `301..1000` (`700` objects): Permanently unextracted `RESERVED`.
- **Verified Zero Overlap & Physical Non-Extraction Prior to `GO`**:
  - Independently verified that `ranks 201..300` is a 100% strict subset of `aloi_reserved_lock_only.json["reserved_object_ids"]` (`800` physically unextracted objects; `extracted_images = 0`, `decoded_images = 0`), with **0 overlap** with `ALOI-CALIB`, **0 overlap** with legacy `ALOI-CONFIRM`, and **0 overlap** with `COIL-100`.
  - **Physical Isolation Rule**: During all of `R54` (head training, DEV temperature/policy freezing, GPU rehearsal, independent `xhigh` pre-unseal audit, and GitHub Plan-A SHA lock), **`ranks 201..300` remain 100% physically unextracted inside `aloi_red4_view.tar`** (`0` extracted PNGs on disk). Extraction occurs **only** inside the single authorized blind `R55` confirmation run after explicit `R54-AUDIT-GO == GO` and remote SHA verification.
- **Representativeness & Honest Scope Limitations**:
  - *What it validly tests*: Out-of-sample physical-object generalization across 100 completely unseen 3D real-world objects (different shapes, textures, reflectance, symmetries) under closed-set 100-class multi-view retrieval with clean gallery (`vi % 3 == 0`) and L2 optical query degradation (`blur_sigma=1.40, cutout=32, noise_sigma=0.15`, `vi % 3 == 2`, `2` seeds).
  - *What it does NOT test*: Cross-studio lighting/background shifts, outdoor wild viewpoints, open-set distractor galleries, non-turntable camera baselines, or non-L2 channel/sensor models. Claims in `R55–R56` will stay strictly inside this verified domain.

---

## 3. One-Page Closure Table of All 19 `R49-QUAL3` P0 Items (`P0-01..P0-19`)

Per the explicit directive to stop expanding security-sandbox engineering unrelated to the scientific question and focus strictly on scientific integrity, every `R49-QUAL3` P0 item (`rounds/R49/reviews/R49_qual3_audit_codex.md`) is accounted for below:

| R49 Item | R49 Status | R54 Disposition | Concrete Technical Basis in Simplified R54–R55 Protocol |
|---|---|---|---|
| **P0-01** | PASS | `FIXED_IN_R54` | All script paths canonicalized via `Path(...).resolve()`; zero relative-path ambiguity. |
| **P0-02** | PASS | `FIXED_IN_R54` | Offline frozen checkpoints (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) verified by SHA-256 on both backbones. |
| **P0-03** | FAIL_BLOCKER | `NOT_APPLICABLE_IN_SIMPLIFIED_DESIGN` | Bespoke `LD_PRELOAD` syscall interposer (`open_audit_confirm_v3.so`) retired per stop-loss directive; replaced by **physical non-extraction** of `ranks 201–300` until after `R54-AUDIT-GO` + GitHub SHA lock. |
| **P0-04** | FAIL_BLOCKER | `NOT_APPLICABLE_IN_SIMPLIFIED_DESIGN` | Nested RO bind-mount harness retired per stop-loss directive; archive SHA-256 (`4439e762...`) & member traversal checks enforce exact `ranks 201–300` extraction. |
| **P0-05** | PASS | `FIXED_IN_R54` | Both backbone weights (`dinov2_wreg_base/model.safetensors`, `vggt_1b/model.safetensors`) and all 4 `COIL-100` `.pt` heads verified by full 64-hex SHA-256 before inference; `DINOv2-B` FP32 (`allow_tf32=False`), `VGGT-L` BF16 matching `R51/R52`. |
| **P0-06** | PASS | `FIXED_IN_R54` | Single canonical CPU `float64` bounded `brentq` (`β_cap = 5000.0`, strictly interior `0` capped) called **only** in DEV (`train_and_freeze_dev.py`), never inside `eval_confirm_blind.py`. |
| **P0-07** | FAIL_BLOCKER | `FIXED_IN_R54` | Exact `Fraction` arithmetic (`exact_policy_core_v2.py` + `bifurc_core.py`) from input through `action_diffs_exact_frac` & integer cross-multiplied policy solve; `0` tie flips on ALL `R49` rational (`[-1, 1/3]`, `[-1, 1/9]`, `[-1, 1-2^-60]`) & `binary64` tie fixtures. |
| **P0-08** | FAIL_BLOCKER | `FIXED_IN_R54` | Strict finite validation (rejects `NaN`/`Inf`/`complex`/object nonfinites across all outputs) and explicit denominator-validity counting (`u_aux / 2 > 1e-12`) with zero blanket null exemptions. |
| **P0-09** | FAIL_BLOCKER | `NOT_APPLICABLE_IN_SIMPLIFIED_DESIGN` | Legacy `24,000`-burst `INT8` wire interleaver belongs solely to sealed legacy `ALOI-CONFIRM` Track 1 (`R28/R46`), not the `R54–R55` two-mechanism fusion bifurcation test. |
| **P0-10** | FAIL_BLOCKER | `FIXED_IN_R54` | **Both R49 defects permanently eliminated**: (1) `ranks 201–300` are **physically unextracted** during DEV freezing; (2) `eval_confirm_blind.py` **directly consumes serialized exact frozen decision bitmaps** (`full_bits`, `six_bits`, `d_bits`, `static_bit`) and never recomputes policies (reproduced & tested on R49's exact Gate-C reversal vector `v`). |
| **P0-11** | PASS | `FIXED_IN_R54` | Direct complementary-mask exact rational slopes (`u_aux / 2 > 1e-12`), collapsed/equal root checks, and off-midpoint exact triangle verified in `test_r54_protocol.py`. |
| **P0-12** | FAIL_BLOCKER | `FIXED_IN_R54` | Adjudication strictly consumes frozen bitmaps & audited per-object outputs with explicit 4-way taxonomy (`CONFIRMED` / `BELOW_MME` / `INCONCLUSIVE` / `FALSIFIED`); tamper-rejection tests verify hard abort (`exit 2`) on any 1-bit policy or weight mutation. |
| **P0-13** | FAIL_BLOCKER | `FIXED_IN_R54` | Atomic one-shot lock (`.semcom_lead_cache/.r55_bifurc_confirm_oneshot.lock`) acquired **inside** `try..finally` after all preflight/hash/GO checks pass, with guaranteed charge receipt & wall/VRAM logging on both success and failure. |
| **P0-14** | FAIL_BLOCKER | `STILL_BLOCKING_LEGACY_ALOI_CONFIRM` (Shared GPU) / `FIXED_IN_R54` (Auth) | Shared A800 nodes host 5–6 foreign PIDs per card, permanently blocking legacy `R49`'s 0-foreign-PID exclusivity clause (legacy `ALOI-CONFIRM` stays sealed). For `R55`: strict structured `GO` parser requires exact target audit file path `rounds/R54/reviews/R54_audit_go_codex.md`, exact anchored line `Binding verdict — GO`, matching bundle/prereg SHA-256s, and explicit `CUDA_VISIBLE_DEVICES` single-GPU cap (`<= 25%` VRAM, co-resident safe). |
| **P0-15** | FAIL_BLOCKER | `FIXED_IN_R54` | No contradictory replay gap: `eval_confirm_blind.py` saves lossless per-object `per_object_utilities.npz` (`u_eval_obj_8`, `acc_eval_obj_8`, `u_pol_obj`), `run_receipt.json`, `tables.csv`, and `summary.json`; independent `xhigh` auditor recomputes all tables, Holm p-values, and bootstrap CIs directly from frozen bundle + saved arrays without re-running inference. |
| **P0-16** | FAIL_BLOCKER | `FIXED_IN_R54` | Every claimed verification (`G*=|K|TV/64`, off-midpoint, R49 Gate-C reversal & immunity, 1-bit bitmap/weight tamper rejection, `0` extraction check, real-GPU `ALOI-CALIB` rehearsal) is actually executed and logged in `R54` before `GO`. |
| **P0-17** | PASS | `FIXED_IN_R54` | Historical `R28` incremental `g2 = (u2-u1)/u1`, `g3 = (u3-u2)/u1`, `kappa3 = 1 - 2*g2 + g3` preserved verbatim in `bifurc_core.py`. |
| **P0-18** | PASS | `FIXED_IN_R54` | All public digests in `frozen_bundle_public_manifest.json` & reports are generated programmatically as exact 64-hex SHA-256 strings. |
| **P0-19** | PASS | `FIXED_IN_R54` | Zero module-level access to any confirmation archive/path; tar path is passed only via explicit CLI flag after all tamper & `GO` checks succeed. |

---

## 4. Exact Models, Training, Freezing & Visible-Information Specification

### 4.1 Receivers Under Comparison (10 Total — 5 Paired Per Backbone, ZERO ALOI Training)

For **both** frozen visual backbones — **Primary Backbone `VGGT-DINOv2-L`** (`D = 1024`, BF16, `~304M` params, `~2.3 GiB`) and **Independent Replication Backbone `DINOv2-wReg-B`** (`D = 768`, FP32, `allow_tf32=False`, `~86.6M` params, `~1.0 GiB`):
1. **`LearnedAttn_COIL`** (`ResidualCrossViewAttentionHead`, trained strictly on `COIL-100` `cal` views across masks `(1,2,3,4,5,6,7)`, `18` epochs, `lr=1.5e-3`, AdamW `wd=1e-2`, seed `5400`, exact `R51/R52` architecture).
2. **`QualityGate_COIL`** (`SubspaceQualityGateHead`, trained strictly on `COIL-100` `cal` views across masks `(3,5,6,7)`, `18` epochs, `lr=2e-3`, AdamW `wd=1e-2`, seed `5200`, mathematically identity on `|S|=1`, exact `R51/R52` architecture).
3. **`Frozen_FA`** (zero-parameter L2-normalized feature average across arrived views — frozen baseline).
4. **`Frozen_CP`** (zero-parameter common-pose minimum cosine distance across 24 gallery poses — frozen spatial-alignment baseline).
5. **`Frozen_SR`** (zero-training per-subset receiver choosing `FA` vs `CP` per arrival mask `m ∈ {1..7}` strictly on `ALOI-CALIB` `cal` views and fixed thereafter).

### 4.2 Strictly DEV-Only Calibration & Policy Freezing (`ALOI-CALIB`, `N_dev = 100`)

1. **Temperature Fitting (`β_1, β_2, β_3`)**: Fit on `ALOI-CALIB` `cal` views (`vi % 3 == 1`, `2` L2 degradation seeds `2401, 2402`, `100` objects → `14,400 / 14,400 / 4,800` queries for `|S| = 1, 2, 3`) using canonical CPU `brentq` with `b_lo = 1e-3, b_hi = 5000.0` (must verify `0` upper-bound saturation across all receivers!).
2. **DEV Operating-Point & Decision-Bitmap Freezing**: Using the fitted DEV `(β_1, β_2, β_3)`, evaluate `u_dev_8` on the disjoint `ALOI-CALIB` `eval` views (`vi % 3 == 2`, independent L2 seeds `2401, 2402` offset `+1000`, `4,800` queries/mask). From `u_dev_8` alone, compute:
   - Exact rational `w_mid_dev(rx)` (`pair = "110"`) and verify validity (`u_aux / 2 > 1e-12` and `K_dev != 0`; if invalid, explicitly mark `INVALID_DEV_INTERVAL` and abstain from adaptive switching rather than forcing an arbitrary midpoint).
   - Exact `H = 16` decision bitmaps (`full_bits`, `six_bits`, `d_bits`, `static_bit`, `oracle_bits`) via exact integer cross-multiplication (tie rule: choose `AAA` iff expected `AAA - AAB >= 0`) at:
     - `w_mid_dev(rx)` (receiver-specific DEV midpoint — **Primary `E1/E2` & Table B**),
     - `w_common_la = Fraction(1, 5)` (`0.20` — **Table A1**, common application weight),
     - `w_common_qg = Fraction(17, 50)` (`0.34` — **Table A2**, symmetric common application weight),
     - Diagnostic common grid `w ∈ {0.10, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.34, 0.40}` (all bitmaps frozen strictly from DEV!).
3. **Serialization & Public Hash Lock**: Save full `frozen_decision_bundle.json` and 4 `.pt` head weights locally outside Git (`.semcom_lead_cache/r54_frozen_lock/`), and publish **`frozen_bundle_public_manifest.json`** (containing full SHA-256 digests of the bundle, every bitmap, every `.pt` weight file, every backbone file, and all DEV predictions) to GitHub **before** extracting `ALOI-BIFURC-CONFIRM`.
4. **Blind Confirmation Execution (`R55`)**: `eval_confirm_blind.py` verifies all SHA-256 digests, extracts `ranks 201–300` once, computes clean gallery prototypes (`vi % 3 == 0`) and L2-degraded query embeddings (`vi % 3 == 2`, seeds `2401, 2402`) of `ALOI-BIFURC-CONFIRM`, scores each frozen receiver using its **DEV-frozen `(β_1, β_2, β_3)`**, and directly applies its **DEV-frozen decision bitmaps** (ZERO refitting, ZERO re-solving, ZERO threshold adjustment!).

---

## 5. Pre-Registered Endpoints, `Six` vs `D` Disambiguation, Multiplicity & Adjudication Rules

### 5.1 Explicit Disambiguation of `Six` vs 6-Bit `D`

- **`Six` (Low-Order Marginals Only)**: Exact 6-tuple of 1-packet and 2-packet arrival counts over $H = 16$ blocks — `(c_1, c_2, c_3, c_{12}, c_{13}, c_{23})` (`194,769` distinct states, **zero 3-packet joint arrival information**; `TV_16(Six) = 0.563393`).
- **`D = N_1 - N_2` (1D Higher-Order Summary, `6` Bits)**: Exact signed count difference between exact-1-packet blocks and exact-2-packet blocks (`33` states in `[-16, +16]`, requiring `⌈log2(33)⌉ = 6` raw bits at `H = 16`; captures `TV_16(D) = 0.794166 = 97.486%` of `Full`'s `0.814643`!). They are completely distinct statistics and are reported in separate columns in all tables.

### 5.2 Primary Confirmatory Family (`Holm-2`, FWER $\alpha = 0.05$, Direction `LearnedAttn_COIL − QualityGate_COIL`)

Evaluated strictly at `H = 16`, `pair = "110"`, each receiver at its DEV-locked `w_mid_dev(rx)`, using paired object-level differences across $N = 100$ physical objects of `ALOI-BIFURC-CONFIRM`:

| Endpoint ID | Backbone (Reported Separately!) | Primary Statistic (Direction: `LA_COIL − QG_COIL`) | DEV Reference (`R52-C1` `β_cap=5000`) | Pre-Registered MME | Multiple Testing |
|---|---|---|---|---:|---|
| **`E1` (Primary)** | **`VGGT-DINOv2-L`** | $\Delta(\text{Full} - \text{Six}) = (U_{\text{Full}}^{\text{LA}} - U_{\text{Six}}^{\text{LA}}) - (U_{\text{Full}}^{\text{QG}} - U_{\text{Six}}^{\text{QG}})$ | `+0.00278 [+0.00200, +0.00357]` nat | **`+0.00100` nat** | `Holm-2` ($\alpha=0.05$) |
| **`E2` (Replication)** | **`DINOv2-wReg-B`** | $\Delta(\text{Full} - \text{Six}) = (U_{\text{Full}}^{\text{LA}} - U_{\text{Six}}^{\text{LA}}) - (U_{\text{Full}}^{\text{QG}} - U_{\text{Six}}^{\text{QG}})$ | `+0.00143 [+0.00041, +0.00244]` nat | **`+0.00050` nat** | `Holm-2` ($\alpha=0.05$) |

- **Statistical Tests**: Paired object-level sign-flip permutation (`100,000` draws, seed `20261254`; primary one-sided directional $p_{\text{1s}}$ adjusted by `Holm-2`, two-sided $p_{\text{2s}}$ also reported) + paired object-level percentile bootstrap (`20,000` draws, seed `20261255`; both pointwise `95% CI` and simultaneous `97.5% CI`).
- **Four-Way Per-Backbone Adjudication**:
  1. **`CONFIRMED`**: `p_Holm2_1s <= 0.05` AND $\hat{\Delta} \ge \text{MME}$ AND `95% CI lower > 0`.
  2. **`STATISTICALLY_POSITIVE_BELOW_MME`**: `p_Holm2_1s <= 0.05` AND `95% CI lower > 0` AND $0 < \hat{\Delta} < \text{MME}$.
  3. **`INCONCLUSIVE`**: `p_Holm2_1s > 0.05` AND `95% CI` spans both `0` and `MME` (neither confirmed nor cleanly ruled out).
  4. **`FALSIFIED_OR_BELOW_MME`**: `p_Holm2_1s > 0.05` AND `95% CI upper < MME` (cleanly rejects claimed MME).
- **Joint Success / Scope-Restriction Rule**:
  - Both `E1` & `E2` `CONFIRMED` → cross-backbone independent confirmation established.
  - Only `E1` `CONFIRMED` → restrict confirmation strictly to `VGGT-DINOv2-L` and explicitly report `DINOv2-wReg-B` failure/inconclusiveness.
  - Only `E2` `CONFIRMED` → primary `VGGT-L` prediction FAILS; do not promote `E2` to primary.
  - Neither `CONFIRMED` → primary hypothesis not confirmed; publish honest boundary/negative paper.

### 5.3 Pre-Registered Mechanism Diagnostics (`M1–M4`, `Holm-4` Per Backbone, Strictly Secondary)

Cannot rescue a failed primary endpoint (`E1/E2`). Direction `LearnedAttn_COIL − QualityGate_COIL`, per backbone separately:
- **`M1` (`ΔK > 0`)**: Exact 3rd-order interaction difference `K_LA − K_QG` on confirm objects.
- **`M2` (`Δwidth > 0`)**: Switching-band width difference `width_LA − width_QG` (reporting valid bootstrap draw fraction; flagged if `< 95%` valid).
- **`M3` (`Δw_mid < 0`)**: Switching-midpoint shift `w_mid_LA − w_mid_QG` (one-sided negative test).
- **`M4` (`Δ(Full − Static(dev)) > 0`)**: Full minus DEV-frozen static gain difference at DEV-locked `w_mid_dev(rx)`.
- **Additional Information-Value Diagnostic (`D_info`)**: Per-receiver `U_Full − U_MargMatchedRandom` (confirming that `0` significant grid points against retrospective `BestFixedEval` does not imply zero information value!).

### 5.4 Dual Evaluation Tables & Practical Feedback/Cost Accounting

1. **Table A — Common Application Weight (Fair Same-`w` Comparison)**:
   - Evaluated at **both** `w_common_la = 0.20` and `w_common_qg = 0.34`, listing all 10 receivers across `Static(dev)`, `Six(dev)`, `D(dev)`, `Full(dev)`, `Oracle`, `MargMatchedRandom`, and post-hoc `BestFixedEval` (labeled *diagnostic only*), alongside raw `u1/u2/u3` (nat), `Acc1/Acc2/Acc3` (%), and net utility under 1-bit / 6-bit / 9-bit bit charges.
2. **Table B — Receiver-Specific DEV Midpoint (`w_mid_dev(rx)`) & Deployment Overhead**:
   - Lists `Static(dev)`, `Six(dev)`, `D(dev)`, `Full(dev)`, `Oracle`, `BestFixedEval` (diagnostic), `Full − MargMatchedRandom`, `D/Full` retention, `Acc1/Acc2/Acc3`, and **1-bit RX action feedback vs 6-bit `D` vs 9-bit `Full` accounting**:
     - Explicitly separates *state identification accuracy* (`0.5 + 0.5*TV_H`) from *communication utility gain* (`G`).
     - Explicitly states RX information requirements for `1`-bit RX action feedback (RX must know history, view orientation, application weight `w`, calibrated decision threshold, and synchronized action codebook, versus `6`-bit `D` / `9`-bit `Full` shifting decision lookup to TX) and notes excluded FEC/header/sync overheads.
     - Evaluates feedback corruption under `1`-bit `BSC(ε ∈ {0, 0.01, 0.05, 0.10, 0.20})` and feedback staleness/drift under causal Markov state switching `ρ_stay ∈ {0.99, 0.98, 0.95, 0.90}` (`200,000` retained steps + `5,000` burn-in, exact integer window-tie LUT).

---

## 6. Exact Gain Law `G* = |K| · TV / 64` & Off-Midpoint Recomputation Theory

For any normalized 8-mask utility vector $u \in \mathbb{R}^8$ ($u_0 = 0$), pair `plabel ∈ {110, 101, 011}`, and pair-aligned marginals $(a, b, c) = (u_{\text{aux}}, \bar{\Delta}_2, \Delta_3)$ with valid positive slope $a/2 > 10^{-12}$, equal-1st/2nd-moment erasure pair $P_E = \frac{1}{32}(11,1,1,3,1,3,3,9)$ vs $P_O = \frac{1}{32}(9,3,3,1,3,1,1,11)$, equal environment prior $\Pr(E)=\Pr(O)=1/2$, two actions (`AAA` vs `AAB`), and signed curvature $K \equiv \sum_m (-1)^{3-|m|} f(m) = a - 2b + c$:
1. **Centered Midpoint Law ($w = w_{\text{mid}} = \frac{a+2b+5c}{8a}$)**:
   $$\Delta_O(w_{\text{mid}}) = -\Delta_E(w_{\text{mid}}) = \frac{K}{32}, \qquad G_{\mathcal{S}}^*(H) \equiv U_{\mathcal{S}}^*(H) - U_{\text{Static}}(w_{\text{mid}}) = \frac{|K|}{64}\,\mathrm{TV}\!\left(P_{E,\mathcal{S}}^{(H)}, P_{O,\mathcal{S}}^{(H)}\right).$$
2. **Off-Midpoint Law ($w = w_{\text{mid}} + \delta$, $\delta \neq 0$)**:
   $$\Delta_E(w) = -\frac{K}{32} - \frac{a}{2}\delta, \qquad \Delta_O(w) = \frac{K}{32} - \frac{a}{2}\delta, \qquad G_{\text{Oracle}}(w) = \max\!\left(0,\; \frac{|K|}{64} - \frac{a}{4}|w - w_{\text{mid}}|\right).$$
   Whenever $\delta \neq 0$, $|\Delta_E(w)| \neq |\Delta_O(w)|$: the Bayes-optimal likelihood-ratio threshold tilts away from $1$ to $\tau(w) = |\Delta_E(w)| / |\Delta_O(w)|$, so finite-horizon $G_{\mathcal{S}}(H, w)$ is **not** equal to $G_{\text{Oracle}}(w)\,\mathrm{TV}_H$ and practical deployment away from $w_{\text{mid}}$ **must** recompute the exact Bayes decision bitmap for the target operating weight $w$ (and collapses to `0` for all $|\delta| \ge |K|/(16a)$ where $\Delta_E, \Delta_O$ share the same sign).

---

## 7. Pre-Unseal Authorization Gate (`GO` Conditions for `R55`)

`R55` blind extraction and single-shot execution of `ALOI-BIFURC-CONFIRM` (`ranks 201–300`) is authorized **if and only if ALL six gates pass**:
1. `test_r54_protocol.py` passes 100% (`G*=|K|TV/64`, off-midpoint triangle & tilted-Bayes check, R49 Gate-C reversal reproduction & frozen-bitmap immunity proof, deliberate 1-bit policy & weight tamper rejection `exit != 0`, and verified `0` extracted files for `ranks 201–300`).
2. `train_and_freeze_dev.py` completes with `0` upper-bound `β` saturation (`β_cap = 5000`) and serializes `frozen_decision_bundle.json` + `frozen_bundle_public_manifest.json` + 4 `.pt` heads.
3. Real-GPU rehearsal (`eval_confirm_blind.py --cohort rehearsal_calib`) passes with `max_abs_err = 0.0`, real wall-clock & peak VRAM logged, and total `R54` GPU spend strictly `<= 10.0` GPU-min (leaving `>= 45.0` GPU-min in `C-R53-VERIFY-01`).
4. Independent read-only auditor (`R54-AUDIT-GO`, `agy-codex --read-only --ephemeral --effort xhigh`) verifies all proofs, rehearsal replay, and `0` extraction of `ranks 201–300`, issuing exact line **`Binding verdict — GO`** in `rounds/R54/reviews/R54_audit_go_codex.md`.
5. All public R54 protocol files, code, rehearsal summary, and `frozen_bundle_public_manifest.json` (hashes of frozen decisions & weights) are committed and pushed via Plan-A to `refs/heads/explore/semcom-lead-20261227` and verified via exact `git ls-remote` SHA match **before** extracting `ranks 201–300`.
6. Once launched, `R55` executes **strictly once**: no retuning, no object filtering, no endpoint changes, and independent `R55-AUDIT-CONFIRM` (`xhigh`) recomputes all results read-only from archived outputs without re-running inference on confirmation images.
