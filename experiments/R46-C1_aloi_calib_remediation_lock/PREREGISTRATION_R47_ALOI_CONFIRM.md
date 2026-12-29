# PREREGISTRATION LOCK — Round 47 (`R47-C1`): One-Shot Irreversible External Confirmation on `ALOI-CONFIRM` (`N = 100` Sealed Objects)

- **Status**: **`FROZEN_PRE_UNSEAL_PROPOSAL`** — **NOT YET EXECUTED**. `ALOI-CONFIRM` remains **100% SEALED** until independent `--effort xhigh` `R46-AUDIT` audits `R46-C1` AND explicitly signs off **`GO`** on this exact lock!
- **Authoring Basis**: Built directly on audited `R28` (`rounds/R28/reviews/R28_adversarial_review.md`, `R28_S2_amendment_codex.md`), `R45-AUDIT` §21.1–21.5 (`rounds/R45/reviews/R45_audit_codex.md`), and remediated `R46-C1` (`experiments/R46-C1_aloi_calib_remediation_lock/REPORT.md`, `self_replay_max_err = 0.000e+00`, `max_singleton_diff = 0.000e+00`).
- **Non-Rescue Principle**: This preregistration locks **two strictly separated tracks** — **Track 1 (Original R28 Locked Confirmation)** and **Track 2 (Prospective Two-Axis Geometric Law & 1D `D = N1 - N2` Protocol Confirmation)**. Each track receives its own independent verdict; **neither track may rescue a failure on the other track**.

---

## 1. Shared Scope, Data Custody, Preprocessing & Optical Eligibility Pre-Gate

### 1.1 Dataset, Splits, Precision & Custody
| Item | Binding Specification |
|---|---|
| Dataset | `ALOI-CONFIRM`: exact `100` previously sealed physical objects listed in `rounds/R28/manifests/aloi_confirm_manifest.json` (`7,200` RGB PNGs, `192×144`, SHA-256 verified single-read via `io.BytesIO`, ranked `0..99` strictly in manifest `object_ids_ordered`) |
| Physical Isolation | Executed strictly inside `supervisor_r47_c1.py` (`unshare -m -n` + `LD_PRELOAD open_audit.so`), overmounting ALL non-CONFIRM datasets/holdouts (`ALOI_CALIB`, `aloi_view`, `COIL-100`, `COCO`, `datasets_r*` except `datasets_r28/extracted/ALOI_CONFIRM`, `external_datasets`, `hf`, `models`, `public_vision_datasets`). Only `ALOI_CONFIRM` PNGs, `aloi_confirm_manifest.json`, and frozen `dinov2_wreg_base` (`SHA-256 7a6f7b3b...`) are readable! |
| Viewpoint Partition | Disjoint `24 / 24 / 24`: `gal = 0::3`, `cal = 1::3`, `eval = 2::3` |
| Geometry & Realizations | Spacings `60°` (`((0,1,2),(0,4,8))`), `0_D` (`((0,0,0),(0,0,0))`), `0_I` (`((0,1,2),(0,0,0))`); `wrong_pose` at `60°` uses `(0,12,6)`; `N_REAL = 3`; Seeds `2401, 2402, 2403, 2404, 2405` |
| Optical Levels | Full 3-level matrix (`L2`, `L3`, `M1`) retained for diagnostic completeness; **locked primary level = `L2`** (`blur_sigma=1.40, cutout=32, noise_sigma=0.15, seed_slot=2`, NO reselection!) |
| Inference & Preprocessing | Pure `FP32` (`allow_tf32 = False`, `matmul_precision = highest`, ZERO `BF16`). Clean gallery (`0::3`): **live canonical `HF AutoImageProcessor` FP32** (`extract_hf_fp32_pil`). Degraded queries (`1::3`, `2::3`): Torch bicubic FP32 (`extract_gpu_fp32`), gated by a hard `min_cos >= 0.995` dual-reference abort check (`HF-PIL-uint8` AND `HF-Continuous-FP32`) on `64` stratified `ALOI-CONFIRM` images across `L2, L3, M1`! |
| Inference Unit & Uncertainty | Sampling unit = **physical object** (`N = 100`, manifest order `0..99`). All seeds, views, and realizations remain coupled inside each object. **`20,000` paired cluster bootstrap draws**, NumPy **`PCG64(20261229)`**, **linear quantile interpolation** (`method="linear"`), 95% intervals `[2.5%, 97.5%]`. |
| Utility Scale | Exact R26/R28 information gain `u(S) = log(100) + log p_S(y_true)` (`u(000) = 0.0`). Report BOTH raw nats and R28 normalized accuracy-equivalent utility `u(S) / u1` (`u1 = mean(u(001), u(010), u(100))`). |
| Temperature Calibration | `fixed_beta1` for 4 base receivers (`feature_avg`, `common_pose`, `wrong_pose`, `indep_pose`) = **`{1: b1, 2: b1, 3: b1}`** (fitted singleton inverse temperature; hard runtime assert `max|u_fixed_singleton - u_subset_singleton| <= 1e-12` and `max|acc_fixed - acc_subset| == 0.0`!). `subset_beta` = `{1: b1, 2: b2, 3: b3}`. All fits strictly on `1::3` cal views, bounded `[1e-4, 100.0]`, asserting `|grad| <= 1e-8` for interior solutions; raw `L2 60°` cal scores archived locally for independent `brentq` refit audit! |

### 1.2 Shared Optical Eligibility Pre-Gate (Gates BOTH Track 1 and Track 2)
Compute $a_{\mathrm{confirm}}$ as the 5-seed (`2401..2405`) mean single-view top-1 accuracy (exact fractional treatment of ties, unrounded) of `feature_avg`, `subset_beta`, `60°`, `eval (2::3)` at locked primary level **`L2`**.
- **Binding Eligibility Criterion**: Require **BOTH**
  $$a_{\mathrm{confirm}} \in \left[\frac{3307}{36000},\; \frac{8707}{36000}\right] \quad (\text{inclusive, unrounded}) \qquad\text{AND}\qquad \left|a_{\mathrm{confirm}} - \frac{5972}{36000}\right| \le 0.10.$$
- **Disposition on Failure**: Immediate verdict **`OUT_OF_REGIME_INCONCLUSIVE`** for **BOTH Track 1 and Track 2**. No level substitution (`L3` or `M1`), no tolerance expansion, no relabeling; complete 3-level diagnostic tables still exported honestly.

---

## 2. Track 1 — Original R28 Locked Confirmation (Preserved 100% Verbatim)

All definitions match `rounds/R28/reviews/R28_adversarial_review.md` and `R28_S2_amendment_codex.md`:
- **Primary Configuration**: `L2`, `feature_avg`, `subset_beta`, `pair = 110`, `w = 0.23`, `H = 16`, normalized accuracy-equivalent utility `u / u1`, `20,000` draws `PCG64(20261229)`. All nuisance parameters (`betas`, static action, Bayes thresholds) fit on `ALOI-CONFIRM 1::3` cal views only.
- **Gate A (Law 22 Transfer — 6 Conjunctive Criteria)**:
  1. $F - S \ge 0.001$;
  2. $L_{95}(F - S) > 0$;
  3. $F - S > 0$ in all `5 / 5` seeds (`2401..2405`);
  4. $L_{95}(F - Q) > 0$ (`Q` = exact conditional shuffle given Six-Stat);
  5. $Q - S \le 0.10\,(F - S)$ (`>= 90%` removal, uncapped ratio exported);
  6. $L_{95}(F - \mathrm{BestStatic}) > 0$.
  - *Transparent Pre-Unseal Forecast*: On `ALOI-CALIB L2`, `feature_avg (110)` has interval `[0.1259, 0.2286]`, so `w = 0.23` yields `F - S = 0.00000` (`FAIL`). If `w_hi(FA, 110) < 0.23` persists on `ALOI-CONFIRM`, Track 1 Gate A is explicitly forecast to **FAIL** — this is recorded prospectively and will NOT be masked by Track 2.
- **Gate B (Law 24A Suppression & 3-Way Decomposition — 8 Conjunctive Criteria + Exact Telescoping)**:
  - Using corrected `fixed_beta1 = {1: b1, 2: b1, 3: b1}`:
    1. $T \ge 0.10 \wedge L_{95}(T) > 0$;
    2. $L_{95}(R) > 0$;
    3. $L_{95}(A) > 0$;
    4. $L_{95}(B) > 0$;
    5. $U_{95}(J) < 0$;
    6. $|K_{\mathrm{FA},1}| - |K_{C,1}| \ge 0.05 \wedge L_{95} > 0$;
    7. $L_{95}(T_{60^\circ} - T_{0^\circ D}) > 0$;
    8. $L_{95}(T_{60^\circ} - T_{0^\circ I}) > 0$;
    9. Ordered (`R+A+B=T`), reversed (`R'+A'+B'=T`), and interaction (`J=B'-B`) telescoping errors `<= 1e-12`.
  - If criteria `(1, 6, 7, 8, 9)` pass while any of `(2, 3, 4, 5)` fails -> classify Gate B as **`SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED`** (exact R28 rule).
- **Gate C (Real Framed INT8 + Reversible `+1`-Block Interleaver)**:
  - Actual `784 B/pkt` (`16 B` header + `768 B` uint8 payload, CRC32 verified) + `6,144 B` FP32 metadata round-trip (`0.0` byte error); `L_{95}(U_{\mathrm{INT8}} - U_{\mathrm{FP32}}) > -0.005`; `L_{95}(\mathrm{INT8}\ F - S) > 0`.
  - Paired `576,000`-slot reversible `+1`-block interleaver (`TRACE_SEED = 280401`, explicit 1/24 flush cost, byte-level verified `<= 1e-12`): separate engineering verdict `INTERLEAVING_SUPPORTED` (`lambda_lat* >= 0.001 & L95 > 0`) / `INTERLEAVING_HARMFUL` (`U95 < 0`) / `INTERLEAVING_UNRESOLVED`. Cannot rescue failed Gate A or Gate B.
- **Track 1 Verdicts**:
  - `TRACK1_R28_FULL_PASS`: Eligibility ∧ Gate A ∧ Gate B (`FULL_MECHANISM_PASS`) ∧ Gate C (`INT8` fidelity & `INT8 F-S`);
  - `TRACK1_R28_SUPPRESSION_ONLY`: Eligibility ∧ Gate B (`SUPPRESSION_ONLY` or `FULL`) while Gate A fails (explicitly distinguishing mechanism transfer from legacy `w=0.23` interval miss!);
  - `TRACK1_R28_FAIL`: Eligibility passes, neither full pass nor Gate B suppression survives.

---

## 3. Track 2 — Prospective Two-Axis Geometric Law & 1D `D = N1 - N2` Protocol Confirmation

### 3.1 Explicit Parameter-by-Parameter Transfer vs Re-Estimation Specification (Resolving `R45-AUDIT` §21.3)

| Parameter / Component | Primary Rule for `R47-C1` Track 2 | Zero Eval-Leakage Guarantee |
|---|---|---|
| Optical level | **TRANSFERRED FROZEN from CALIB**: **`L2`** | No reselection |
| Calibration mode | **TRANSFERRED FROZEN from CALIB**: **`subset_beta`** | Locked prospectively |
| Hybrid strong receiver route (`001,010,011,100,101,110,111`) | **TRANSFERRED FROZEN from CALIB**: **`FFCFFCC`** | Fixed before CONFIRM open (we ALSO report `CONFIRM 1::3` refitted route as a separate non-gating diagnostic!) |
| Primary view pair | **TRANSFERRED FROZEN from CALIB**: **`110`** | Mandatory **`101`** sensitivity row separately reported; never substituted |
| Primary weight `w` | **TRANSFERRED FROZEN (COIL R43-informed)**: **`w = 0.20`** | Secondary ladder `w ∈ {0.15, 0.25}` & supplementary `w ∈ {0.16, 0.23}` strictly labeled non-primary |
| Channel law & history | **TRANSFERRED FROZEN**: `P_E, P_O`, `H = 16`, `D = N1 - N2` | Fixed exact analytical operators |
| Subset temperatures `(b1, b2, b3)` | **RE-ESTIMATED on `ALOI-CONFIRM 1::3` cal views ONLY** | Zero `2::3` eval labels/utilities |
| Static action (`AAA`/`AAB`) & Bayes decision thresholds (`Full, D, Six, Rep-5`) | **RE-ESTIMATED on `ALOI-CONFIRM 1::3` cal views ONLY** | Zero `2::3` eval labels/utilities |
| INT8 quantization bounds `(0.001, 0.999)` | **RE-ESTIMATED on `ALOI-CONFIRM 1::3` cal features ONLY** | Zero `2::3` eval features |
| *Auxiliary Fully-Transported Diagnostic (non-gating)* | Apply `ALOI-CALIB`'s exact frozen `(b1, b2, b3)`, `FFCFFCC`, static action & Bayes decision rules directly to `CONFIRM 2::3` with ZERO `CONFIRM 1::3` fitting | Separately isolates *structural/algorithmic transfer* (primary) from *zero-shot parameter transport* (auxiliary)! |

### 3.2 Four Objectively Falsifiable Conjunctive Primary Gates (`T2-P1` – `T2-P4`)

All four are evaluated on `ALOI-CONFIRM` `eval (2::3)` at locked **`L2`**, **`subset_beta`** (except `T2-P4` which uses both `fixed_beta1` and `subset_beta`), **`pair = 110`**, **`20,000` paired object draws `PCG64(20261229)`**:

1. **`T2-P1` — Two-Axis Switching-Interval Ordering & Strict Containment (at `pair = 110`)**:
   - Let $[w_L^{\mathrm{FA}}, w_H^{\mathrm{FA}}]$, $[w_L^{\mathrm{SR}}, w_H^{\mathrm{SR}}]$, $[w_L^{\mathrm{CP}}, w_H^{\mathrm{CP}}]$ be the `eval (2::3)` switching intervals at `L2`, `subset_beta`, `pair = 110` for `feature_avg` (`FFFFFFF`), frozen `strong_rx` (`FFCFFCC`), and `common_pose` (`CCCCCCC`), respectively.
   - **PASS iff ALL FIVE strict inequalities hold**:
     $$w_L^{\mathrm{FA}} < w_L^{\mathrm{SR}} < w_L^{\mathrm{CP}}, \qquad w_H^{\mathrm{FA}} < w_H^{\mathrm{SR}} < w_H^{\mathrm{CP}}, \qquad w_L^{\mathrm{SR}} < 0.20 < w_H^{\mathrm{SR}}.$$
   - *Descriptive (non-gating) forecast*: `ALOI-CALIB` observed `[0.1447, 0.2498]` for `FFCFFCC (110)` and near-zero legacy `w = 0.23` gain for `FA (110)`; numerical endpoint values and `w = 0.23` behavior are explicitly **descriptive forecasts**, NOT equivalence claims.

2. **`T2-P2` — Positive Policy Gains at Unique Primary `(L2, subset_beta, FFCFFCC, 110, w = 0.20)` (Raw Nats)**:
   - **PASS iff ALL THREE hold**:
     1. Point $\Delta_{\mathrm{Full-Static}} \ge 0.0020\text{ nat}$ AND $L_{95}(\Delta_{\mathrm{Full-Static}}) > 0.0$;
     2. Point $\Delta_{\mathrm{Full-Six}} \ge 0.0010\text{ nat}$ AND $L_{95}(\Delta_{\mathrm{Full-Six}}) > 0.0$;
     3. $\Delta_{\mathrm{Full-Six}} > 0.0$ in all `5 / 5` seeds (`2401..2405`).
   - *(R28 normalized accuracy-equivalent utility, conditional shuffle `Q`, and `pair = 101` sensitivity are exported alongside; `101` cannot rescue `110`.)*

3. **`T2-P3` — 1D `D = N1 - N2` Linear Non-Inferiority `>= 95%` of `Full` at Unique Primary**:
   - Positive denominator guard: require $\Delta_{\mathrm{Full-Static}} > 0$ (if `<= 0`, `T2-P3 = FAIL`).
   - Define uncapped $r_D = \Delta_{D-\mathrm{Static}} / \Delta_{\mathrm{Full-Static}}$ (retain values `> 1.0` honestly!) and linear paired margin $M_{95} = (U_D - U_{\mathrm{Static}}) - 0.95\,(U_{\mathrm{Full}} - U_{\mathrm{Static}})$.
   - **PASS iff BOTH hold**:
     $$r_D \ge 0.95 \qquad\text{AND}\qquad L_{95}(M_{95}) > 0.0.$$

4. **`T2-P4` — Corrected `fixed_beta1` Geometric Suppression & Synergy at `L2` (`60°` vs `0_D`/`0_I`)**:
   - Directly anchored to the remediated `R46-C1` `ALOI-CALIB` finding (`T = +0.2927`, `A = +0.1240`, `J = -0.0943`):
   - **PASS iff ALL FIVE hold**:
     1. $T \ge 0.10 \wedge L_{95}(T) > 0.0$;
     2. $A \ge 0.05 \wedge L_{95}(A) > 0.0$ (ordered geometric pose alignment);
     3. $U_{95}(J) < 0.0$ (strictly negative alignment–recalibration synergy);
     4. $L_{95}(T_{60^\circ} - T_{0^\circ D}) > 0.0 \wedge L_{95}(T_{60^\circ} - T_{0^\circ I}) > 0.0$;
     5. Telescoping errors `<= 1e-12`, `max|u_fixed_singleton - u_subset_singleton| <= 1e-12`, and `n_nonpos_u1_boot == 0` at `L2`.
   - *(Explicit Non-Substitution Clause: `T2-P4` tests the `ALOI-CALIB`-calibrated `(T, A, J, 0_D, 0_I)` mechanism; it does NOT substitute for Track 1 Gate B's full 8-criterion test including `L95(R) > 0` and `L95(B) > 0`.)*

---

## 4. Final Decision Function, Edge Cases & Single-Attempt Custody Rules (Resolving `R45-AUDIT` §21.5)

| Condition | Binding Verdict & Action |
|---|---|
| Optical Eligibility Pre-Gate fails (`a_confirm` outside `[3307/36000, 8707/36000]` or `|a_confirm - 5972/36000| > 0.10`) | **`OUT_OF_REGIME_INCONCLUSIVE`** for BOTH Track 1 & Track 2; stop without reselection |
| Any non-finite value, failed beta convergence (`|grad| > 1e-8` interior), singleton invariant breach (`> 1e-12`), `n_nonpos_u1_boot > 0` on `L2`, parity `< 0.995`, or self-replay error `> 1e-12` | **`INVALID_EXECUTION_FAILURE`**; no cherry-picking, no object filtering |
| Track 2: Eligibility ∧ `T2-P1` ∧ `T2-P2` ∧ `T2-P3` ∧ `T2-P4` | **`TRACK2_TWOAXIS_CONFIRMED`** (all 4 conjunctive predictions confirmed on untouched external object bank!) |
| Track 2: Eligibility ∧ `T2-P1` ∧ `T2-P2` ∧ (`¬T2-P3` ∨ `¬T2-P4`) | **`TRACK2_PARTIAL_POLICY_ONLY`** (report exact failing sub-gate honestly!) |
| Track 2: Eligibility ∧ (`¬T2-P1` ∨ `¬T2-P2`) | **`TRACK2_REFUTED`** (narrow claim to COIL-100 / ALOI-CALIB regime; stop expanding main track!) |
| Exact ties / zero denominators | Exact ties (`<= 1e-12`) in strict inequalities count as **`FAIL`**; zero or negative denominators in `T2-P3` count as **`FAIL`** |
| Secondary / sensitivity findings (`w ∈ {0.15, 0.25, 0.16, 0.23}`, `pair = 101`, `INT8`, `Rep-5`, `L3/M1`, refitted route, fully-transported zero-shot) | Strictly descriptive unless explicitly adjusted by Holm–Bonferroni across the entire declared secondary family; **NEVER** used to rescue primary verdicts |
| Single-Attempt Budget & Supervision | **Exactly ONE authorized confirmation attempt** under hardened `supervisor_r47_c1.py`: prospective wall cap **`1,200.0 s` (`20.0` GPU-min)**, VRAM cap **`16,384.0 MiB`**, two-phase `768 MiB` host-PID handshake, `0.5 s` external polling (`8.0 s` timeout, `0 UNKNOWN`, `0 ZERO`, `max_gap <= 10.0 s`), raw post-exit `nvidia-smi` snapshot, fresh disk self-replay `<= 1e-12`, followed by mandatory independent `--effort xhigh` `R47-AUDIT` before any final claim. Any failed/aborted attempt is permanently logged, charged to the rolling 6.00 GPU-h budget, and requires a new explicit audit sign-off before any retry — **ALOI-CONFIRM can NEVER be re-tuned after viewing any CONFIRM outcome!** |
