# Round 55 Blind Confirmation Report — Independent Verification of Two-Mechanism Multi-View Fusion Bifurcation (`ALOI-BIFURC-CONFIRM`, `N = 100` Unseen Physical Objects)

- **Status**: **COMPLETED & AUDITED (`PASS_WITH_AMENDMENTS`, `0` P0 Defects, `max_abs_err = 0.0`)** — Independent read-only audit [`rounds/R55/reviews/R55_audit_confirm_codex.md`](../../rounds/R55/reviews/R55_audit_confirm_codex.md) (`agy-codex --read-only --effort xhigh`, `11m45s`, `0.0` GPU-min) verified all `19,509,100` frozen bitmap positions, `8,000` derived per-object utilities, `5,793` CSV numeric cells, `579` summary leaves, and `1,050` Markdown table entries (`0` mismatches); all `P1-01..P1-06` and `P2` scientific/precision amendments are incorporated below and logged in [`AUDIT_AMENDMENT.md`](AUDIT_AMENDMENT.md).
- **Execution Mode & Custody Scope**: Single irreversible blind run (`attempt = 1/1`, atomic lock permanently acquired, ZERO refitting, ZERO threshold/temperature/bitmap adjustment on confirmation data). *Custody scope (`P2`)*: SHA-256 digests, cohort ordering, receipt, lock, and grant arithmetic were independently verified by the auditor from permitted records, whereas external remote Git history, raw archive image provenance, checkpoint bytes, and historical physical non-extraction remain documented custody attestations.
- **Pre-Unseal Locked GitHub Plan-A SHA**: `f83a949b6a1f01ab2c479b8628a441f300d09810` (`explore/semcom-lead-20261227`)
- **Independent Pre-Unseal `GO` Authorization**: `rounds/R54/reviews/R54_audit_go_v7_codex.json` (`SHA-256: 623eb09ec32178a67c1240c2112bb4ded9b37d61d0918186919a065e7e1cc075`, `binding_verdict = GO`, `p0_blockers = []`)
- **Frozen Bundle & Public Manifest Digests (100% Unmodified Since R54 Lock)**:
  - `frozen_decision_bundle.json`: `94ad78f4dccbe27021b44a6f766a06485a13413cc9b464a0aa4a5f1341b47cdb` (content SHA-256 `d584961d131b97935aca413eba77dcd919ae3eaf327058dc0fa954d52a4229d4`)
  - `frozen_bundle_public_manifest_v2.json`: `3a435bc07360bb73aa5e093746f6a0b6293cbbdd0c0c43d87ab16ad4cc15e73d`
  - `R54_PREREGISTRATION_BIFURC_CONFIRM.md`: `c0a04d3fd2e996380dcfbaab902ff150dc2a3fc0bf619c6c5b7cb80d32e61e76`
  - `R54_PREREGISTRATION_AMENDMENT_v1_1.md`: `e490306c62cf63564e92a85fc9af173d32d64626601d9adb50e397256b249480`
- **Blind Cohort Provenance & Physical Isolation**:
  - Cohort: **`ALOI-BIFURC-CONFIRM`** (`ranks 201..300` of deterministic `R28-ALOI-v1` SHA-256 permutation of `aloi_red4_view.tar`, `SHA-256: 4439e76259179587935e7b124b89e83ef703fb4b5d74fe040bd7f097975cc34f`, `N = 100` unseen physical objects, `0` overlap with `COIL-100`, `ALOI-CALIB`, or legacy `ALOI-CONFIRM`).
  - Streaming Verification: `7200` target views verified with `0` duplicates; `4800` gallery+eval PNGs decoded; `2400` calibration views skipped; `decoded_images_manifest_sha256 = 93527f2dc4a5ba07f1f1b77b997d60fbbdf3373d3b0386733737f5c2db148a71`.
  - Sealed Holdouts Preserved Untouched: Legacy `ALOI-CONFIRM` (`ranks 101..200`, `0/1`), `COCO2017` `128` confirm (`0/128`), and all `18/18` historical holdouts remain **100% SEALED**.
- **Measured Compute & Grant Ledger (`C-R53-VERIFY-01`)**:
  - Single blind run (`GPU 0`, `NVIDIA A800-SXM4-80GB`): Evaluator-measured wall time **`103.54 s` (`1.7257` GPU-min)** (starts before authorization preflight and lock acquisition; queue timestamps span `177 s` and lock-to-receipt spans `84 s` — `P2` timing distinction; load `16.76 s`, `VGGT-L` extract `31.52 s` @ `2.372 GiB`, `DINOv2-B` extract `22.50 s` @ `2.185 GiB`; overall peak **`2.372 GiB`** vs `25.0` min cap).
  - Prior intact rolling window (`R1–R53`): `359.9268 / 360.0000` GPU-min (frozen).
  - One-time grant `C-R53-VERIFY-01`: `12.4599` (`R54-DEV-FREEZE`) + `3.4018` (`R54-REHEARSAL-CALIB`) + `1.7257` (`R55-CONFIRM-BLIND`) = **`17.5874 / 60.0000` GPU-min** (**`42.4126` GPU-min remaining**).

---

## 1. Pre-Registered Primary Confirmatory Family (`Holm-2`, alpha = 0.05, `H = 16`, `pair = 110`)

**Joint Primary Verdict**: **`BOTH_BACKBONES_CONFIRMED`** — Both the primary backbone (`VGGT-DINOv2-L`) and the paired replication backbone (`DINOv2-wReg-B`, evaluated on the same shared `N = 100` object cohort) decisively cleared `p_Holm2_1s <= 0.05`, `95% CI lower > 0`, AND point estimate >= MME strictly using DEV-frozen `(β_1, β_2, β_3)`, DEV-frozen `w_mid_dev(rx)`, and DEV-frozen `H = 16` decision bitmaps.

| Endpoint | Backbone (Shared Cohort `N=100` Objects) | Direction (`LA_COIL − QG_COIL`) | DEV Prediction (`R54` `ALOI-CALIB`) | Blind Confirm Point Estimate (nat) | Paired 95% CI (20k Boot) | Bonferroni 97.5% CI (95% Family) | Sampled Sign-Flip `p_1s` / `p_2s` (100k Exact-Int) | `Holm-2` Adjusted `p_1s` | Positive Objects | Median / Q10 / Q90 | Pre-Registered MME | Adjudication |
|---|---|---|---|---:|---|---|---:|---:|---:|---|---:|---|
| **`E1` (Primary)** | **`VGGT-DINOv2-L`** | `Δ(Full − Six)` @ `w_mid_dev` | `+0.002674` `[+0.001943, +0.003446]` | **`+0.002348`** | `[+0.001619, +0.003098]` | `[+0.001516, +0.003206]` | `1/100001` / `1/100001` | **`2/100001` (`2.00e-05`)** | `75/100` | `+0.00198` / `-0.00181` / `+0.00698` | `+0.00100` | **`CONFIRMED`** |
| **`E2` (Replication)** | **`DINOv2-wReg-B`** | `Δ(Full − Six)` @ `w_mid_dev` | `+0.001334` `[+0.000316, +0.002363]` | **`+0.002007`** | `[+0.000882, +0.003167]` | `[+0.000726, +0.003326]` | `37/100001` / `69/100001` | **`37/100001` (`3.70e-04`)** | `61/100` | `+0.00175` / `-0.00520` / `+0.00921` | `+0.00050` | **`CONFIRMED`** |

*Statistical notes (`P2`)*: (1) Resampling uses **exact integer evaluation of `20,000` sampled bootstrap draws and `100,000` sampled sign flips** (Monte Carlo permutation under within-object sign exchangeability under the null); the `97.5%` intervals are individual Bonferroni-adjusted intervals targeting `95%` joint family coverage (and both `97.5%` lower bounds also exceed their respective MMEs). (2) `E1` and `E2` evaluate the **same `N = 100` physical objects** (`Pearson r = 0.4535`, `14` objects negative on both backbones) and therefore represent paired cross-backbone replication on a shared cohort rather than independent object samples.

---

## 2. Pre-Registered Secondary Mechanism Diagnostics (`M1–M4`, `Holm-4` Per Backbone) — `8 / 8` Confirmed

All four directional mechanism predictions (`ΔK > 0`, `Δwidth > 0`, `Δw_mid < 0`, `Δ(Full − Static(dev)) > 0`) replicated blindly on **both** backbones after per-backbone `Holm-4` adjustment, with `>= 99.995%` bootstrap denominator validity (`20,000/20,000` on `VGGT-L`, `19,999/20,000` on `DINOv2-B`).

| Backbone | Diagnostic | Predicted Sign | DEV Point (`R54`) | Blind Confirm Point | Paired 95% CI | Valid Boot / Perm Draws | Raw `p_1s` | `Holm-4` `p_1s` | Pos Objects |
|---|---|---|---:|---:|---|---|---:|---:|---:|
| **`VGGT-DINOv2-L`** | **`M1: ΔK`** | `> 0` | `+0.6812` | **`+0.5840`** | `[+0.4050, +0.7669]` | `20,000 / 100,000` | `1/100001` | **`4.00e-05`** | `75/100` |
| **`VGGT-DINOv2-L`** | **`M2: Δwidth`** | `> 0` | `+0.0286` | **`+0.0313`** | `[+0.0217, +0.0526]` | `20000 / 20000` | `5.00e-05` | **`1.00e-04`** | — |
| **`VGGT-DINOv2-L`** | **`M3: Δw_mid`** | `< 0` | `-0.1193` | **`-0.1360`** | `[-0.2380, -0.0926]` | `20000 / 20000` | `5.00e-05` | **`1.00e-04`** | — |
| **`VGGT-DINOv2-L`** | **`M4: Δ(Full−Static)`** | `> 0` | `+0.00867` | **`+0.01081`** | `[+0.00595, +0.01574]` | `20,000 / 100,000` | `3/100001` | **`9.00e-05`** | `68/100` |
| **`DINOv2-wReg-B`** | **`M1: ΔK`** | `> 0` | `+0.3398` | **`+0.4742`** | `[+0.2151, +0.7399]` | `20,000 / 100,000` | `29/100001` | **`5.80e-04`** | `63/100` |
| **`DINOv2-wReg-B`** | **`M2: Δwidth`** | `> 0` | `+0.0280` | **`+0.0553`** | `[+0.0322, +0.0893]` | `19999 / 20000` | `5.00e-05` | **`2.00e-04`** | — |
| **`DINOv2-wReg-B`** | **`M3: Δw_mid`** | `< 0` | `-0.1193` | **`-0.1900`** | `[-0.3702, -0.1125]` | `19999 / 20000` | `5.00e-05` | **`2.00e-04`** | — |
| **`DINOv2-wReg-B`** | **`M4: Δ(Full−Static)`** | `> 0` | `+0.00432` | **`+0.01493`** | `[+0.00323, +0.02729]` | `20,000 / 100,000` | `817/100001` | **`0.00817`** | `52/100` |

*Display precision note (`P2`)*: For `VGGT-L M4`, exact rational `Holm-4` adjustment `9/100001` rounds to `8.999910000899990e-05` vs archived binary64 `8.999910000899992e-05` (`1.355e-20`, zero adjudication effect).

---

## 3. Critical Scientific Qualification: Out-of-Sample `Acc3`/`u3` Shift vs Scale-Free Curvature Bifurcation

### 3.1 DEV vs Blind Confirm Geometry (All 10 Receivers)

| Receiver | DEV `Acc3` / `u3` | Blind Confirm `Acc3` / `u3` | `u1` (DEV -> Confirm) | Exact `κ3 = K/u1 = 8W` (DEV -> Confirm) | `K` (`pair=110`, DEV -> Confirm) | Scale-Norm. `width = K/(8 u[1])` | `w_mid` (DEV -> Confirm) |
|---|---|---|---|---|---|---|---|
| `DINOv2-B_Frozen_CP` | `16.06%` / `0.963` | `10.79%` / `0.533` | `0.739` -> `0.483` | `0.623` -> `0.815` | `0.461` -> `0.393` | `0.0779` -> `0.1018` | `0.2232` -> `0.1550` |
| `DINOv2-B_Frozen_FA` | `17.23%` / `0.933` | `8.83%` / `0.467` | `0.813` -> `0.440` | `0.821` -> `0.930` | `0.667` -> `0.409` | `0.1026` -> `0.1163` | `0.1772` -> `0.1484` |
| `DINOv2-B_Frozen_SR` | `16.06%` / `0.963` | `10.79%` / `0.533` | `0.813` -> `0.440` | `0.831` -> `0.819` | `0.676` -> `0.360` | `0.1039` -> `0.1024` | `0.1932` -> `0.1452` |
| `DINOv2-B_LearnedAttn_COIL` | `23.71%` / `1.278` | `24.92%` / `0.969` | `1.029` -> `0.805` | `0.729` -> `0.765` | `0.750` -> `0.616` | `0.0911` -> `0.0956` | `0.2141` -> `0.2001` |
| `DINOv2-B_QualityGate_COIL` | `24.33%` / `1.253` | `14.48%` / `0.744` | `0.813` -> `0.440` | `0.505` -> `0.322` | `0.410` -> `0.142` | `0.0631` -> `0.0403` | `0.3334` -> `0.3900` |
| `VGGT-DINOv2-L_Frozen_CP` | `4.21%` / `0.207` | `2.15%` / `0.213` | `0.193` -> `0.194` | `0.907` -> `0.915` | `0.175` -> `0.177` | `0.1134` -> `0.1143` | `0.1528` -> `0.1785` |
| `VGGT-DINOv2-L_Frozen_FA` | `4.54%` / `0.196` | `2.12%` / `0.207` | `0.190` -> `0.200` | `0.966` -> `0.956` | `0.184` -> `0.191` | `0.1208` -> `0.1194` | `0.1347` -> `0.1378` |
| `VGGT-DINOv2-L_Frozen_SR` | `4.21%` / `0.207` | `2.15%` / `0.213` | `0.193` -> `0.194` | `0.907` -> `0.915` | `0.175` -> `0.177` | `0.1134` -> `0.1143` | `0.1528` -> `0.1785` |
| `VGGT-DINOv2-L_LearnedAttn_COIL` | `18.25%` / `1.209` | `15.19%` / `0.988` | `1.013` -> `0.855` | `0.775` -> `0.815` | `0.785` -> `0.697` | `0.0969` -> `0.1019` | `0.1984` -> `0.1826` |
| `VGGT-DINOv2-L_QualityGate_COIL` | `5.75%` / `0.285` | `3.00%` / `0.300` | `0.190` -> `0.200` | `0.547` -> `0.565` | `0.104` -> `0.113` | `0.0684` -> `0.0706` | `0.3177` -> `0.3186` |

### 3.2 Honest Boundary on "Nearly Identical 3-View Recognition" & Post-Hoc Multiplicative Decomposition (Audit-Amended `P1-02..P1-04`, `P1-06`)

1. **Honest Empirical Caveat (`P1-06`)**: On DEV (`ALOI-CALIB`), `DINOv2-B` exhibited **approximate observed similarity** in 3-view recognition (`LearnedAttn_COIL` `Acc3 = 23.71%`, `u3 = 1.278` vs `QualityGate_COIL` `Acc3 = 24.33%`, `u3 = 1.253`; exact statistical equivalence was not demonstrated). On unseen blind objects (`ALOI-BIFURC-CONFIRM`), **`LearnedAttn_COIL` achieved substantially higher top-1 `Acc3` as well** (`DINOv2-B`: `24.92%` vs `14.48%`, exploratory paired `LA − QG` `ΔAcc3 = +10.44 pp [+3.56, +17.54] pp`; `u3 = 0.969` vs `0.744`, exploratory `Δu3 = +0.225 [-0.153, +0.612]` nat, whose 95% CI includes zero; `VGGT-L`: `Acc3 = 15.19%` vs `3.00%`, `u3 = 0.988` vs `0.300`). Therefore, exact iso-`u3` parity holds strictly as an analytical theorem (`R53-C1 v2` iso-`u3` derivative), and DEV `DINOv2-B` provides approximate empirical similarity — NOT blind empirical `Acc3` equality on `ALOI-BIFURC-CONFIRM`, where `LearnedAttn_COIL` dominates on both `Acc3` generalization and higher-order adaptation.
2. **Post-Hoc Diagnostic — Exact Auxiliary Index, Algebraic Identity & Descriptive Log-Ratio Decomposition (`P1-02`, `P1-03`)**:
   - For `pair = 110`, the complementary auxiliary mask is **`001` (`a = u[1]`)**, with `b = ((u[5]-u[4]) + (u[3]-u[2])) / 2` and `c = u[7] - u[6]`. Consequently, **`K = a - 2b + c = u[1] + u[2] + u[4] - u[3] - u[5] - u[6] + u[7] = 3 u1 - 3 u2 + u3 = u1 * κ3`** holds **identically** (exact rational residual `0`, binary64 `<= 4.44e-16`), even when `u[3] != u[5]`. All 10 receiver mean vectors satisfy `u[1] == u[2] == u[4]` identically (at individual-object resolution, `7` receiver-object rows show floating-point spread `<= 8.88e-16`).
   - Whenever `a = u[1] > 0` (`a/2 > 1e-12`) and `K > 0`, the **scale-normalized third-order interaction width** `W = w_O - w_E = K / (8 u[1]) = κ3 / 8` (unsigned `|K| / (8a)` in general; verified to `0.0` in binary64) and `w_mid` are **0-homogeneous** (invariant to uniform positive rescaling `u -> alpha * u`), so uniform scale factors cancel in `M2` (`Δwidth`) and `M3` (`Δw_mid`). Note that positive `K` alone does not establish all submodularity inequalities.
   - As a **descriptive multiplicative decomposition** of `log(K_LA / K_QG) = log(u[1]_LA / u[1]_QG) + log(W_LA / W_QG)` (log-ratio shares, NOT causal mechanism shares and NOT direct decompositions of `Full − Six`):
     - **`DINOv2-wReg-B`**: `K_LA / K_QG = 4.343x = (1.830x auxiliary scale, 41.2% log-ratio share) * (2.373x scale-normalized width W, 58.8% log-ratio share)`.
     - **`VGGT-DINOv2-L`**: `K_LA / K_QG = 6.162x = (4.272x auxiliary scale, 79.9% log-ratio share) * (1.443x scale-normalized width W, 20.1% log-ratio share)`.
   - *Off-midpoint contribution to observed `Full − Six` (`P1-03`)*: Because confirmation applies frozen `w_mid_dev` rather than oracle confirmation midpoints, exact `Full − Six` equals centered curvature gain plus off-midpoint offset: `VGGT LA: +2.737 + 0.054 = +2.791 mnat`; `VGGT QG: +0.444 - 0.001 = +0.443 mnat`; `DINO LA: +2.419 + 0.045 = +2.464 mnat`; `DINO QG: +0.557 - 0.100 = +0.457 mnat`.
3. **Post-Hoc Diagnostic — Descriptive Monotonicity Counterexample (`QualityGate_COIL` vs `Frozen_FA`, `P1-04`)**:
   - On **both** backbones on blind unseen objects, `QualityGate_COIL` and `Frozen_FA` have **approximately matched single-view utility `u1`** (`0.440035592` vs `0.440035595`, diff `-3.33e-9` on `DINOv2-B`; `0.200210086` vs `0.200210059`, diff `+2.68e-8` on `VGGT-L`), and `QualityGate_COIL` achieves **higher `Acc3` and `u3`** (`+60%` / `+44%` higher `u3`), yet exhibits **smaller `K` (`-65%` / `-41%`), narrower `W` (`-65%` / `-41%`), and smaller `Full − Six` at each receiver's DEV midpoint** (`+0.46` vs `+1.66` mnat on `DINOv2-B`; `+0.44` vs `+0.75` mnat on `VGGT-L`).
   - *Operating-weight qualification (`P1-04`)*: This serves as a descriptive counterexample to universal recognition monotonicity at receiver-specific midpoints, **not** an unconditional dominance ordering across all operating weights — at the common weight **`w = 0.34`**, the `Full − Six` ordering reverses (`QG > FA`: `1.39` vs `0.00` mnat on `DINOv2-B`; `0.24` vs `0.00` mnat on `VGGT-L`) because `Frozen_FA` lies outside its switching band at `w = 0.34`.

---

## 4. Table B — Receiver-Specific DEV Midpoint (`w_mid_dev`, Mechanism & Overhead Comparison)

*Explicit separation of metrics*: `Six` (6-tuple low-order marginals, `194,769` states, `TV_16 = 0.563393`, state-ID accuracy `78.17%`) and 6-bit `D = N_1 − N_2` (`33` states, `TV_16 = 0.794166`, state-ID accuracy `89.71%`) are distinct statistics; `Full` (`289` reduced-LR states, `9` raw bits, `TV_16 = 0.814643`, state-ID accuracy `90.73%`) is reported separately. Better state identification accuracy does **not** translate automatically into communication gain — for `DINOv2-B QualityGate_COIL`, DEV midpoint drift (`0.3334 -> 0.3900`) turns `Full − Static(dev)` negative (`-0.00431` nat) despite `90.73%` state accuracy. `BestFixedEval` is post-hoc diagnostic only.

| Receiver | `w_mid_dev` | `St(dev)` / `BestEv*` | `Acc3` / `u3` | `Full − Static(dev)` [95% CI] | `Full − BestEv*` [95% CI] | `Full − Six` [95% CI] | `Full − MargRand` [95% CI] | `D/Full` Ret. | Break-even `1b / 6b(D) / 9b` (mnat/b) | Net @ `c=1 mnat/b` (`1b / 6b / 9b`, mnat) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `DINOv2-B_Frozen_CP` | `0.2232` | `AAA` / `AAB` | `10.79%` / `0.533` | `+0.01310` `[+0.00635, +0.02000]` | `-0.00337` `[-0.00929, +0.00251]` | `+0.00168` `[+0.00112, +0.00222]` | `+0.00501` `[+0.00334, +0.00663]` | `95.41%` | `+13.10` / `+2.08` / `+1.46` | `+12.10` / `+6.50` / `+4.10` |
| `DINOv2-B_Frozen_FA` | `0.1772` | `AAA` / `AAB` | `8.83%` / `0.467` | `+0.00833` `[+0.00535, +0.01120]` | `+0.00198` `[-0.00145, +0.00570]` | `+0.00166` `[+0.00099, +0.00233]` | `+0.00521` `[+0.00301, +0.00740]` | `96.23%` | `+8.33` / `+1.34` / `+0.93` | `+7.33` / `+2.02` / `-0.67` |
| `DINOv2-B_Frozen_SR` | `0.1932` | `AAA` / `AAB` | `10.79%` / `0.533` | `+0.00977` `[+0.00596, +0.01353]` | `-0.00078` `[-0.00600, +0.00466]` | `+0.00150` `[+0.00078, +0.00223]` | `+0.00459` `[+0.00218, +0.00700]` | `95.70%` | `+9.77` / `+1.56` / `+1.09` | `+8.77` / `+3.35` / `+0.77` |
| `DINOv2-B_LearnedAttn_COIL` | `0.2141` | `AAA` / `AAB` | `24.92%` / `0.969` | `+0.01062` `[+0.00504, +0.01670]` | `+0.00497` `[+0.00073, +0.00923]` | `+0.00246` `[+0.00165, +0.00332]` | `+0.00784` `[+0.00527, +0.01050]` | `96.61%` | `+10.62` / `+1.71` / `+1.18` | `+9.62` / `+4.26` / `+1.62` |
| `DINOv2-B_QualityGate_COIL` | `0.3334` | `AAA` / `AAA` | `14.48%` / `0.744` | `-0.00431` `[-0.01640, +0.00729]` | `-0.00431` `[-0.01640, +0.00729]` | `+0.00046` `[-0.00035, +0.00126]` | `+0.00181` `[-0.00033, +0.00394]` | `N/A` | `-4.31` / `-0.67` / `-0.48` | `-5.31` / `-10.00` / `-13.31` |
| `VGGT-DINOv2-L_Frozen_CP` | `0.1528` | `AAA` / `AAA` | `2.15%` / `0.213` | `+0.00103` `[-0.00205, +0.00414]` | `+0.00103` `[-0.00205, +0.00414]` | `+0.00068` `[+0.00027, +0.00107]` | `+0.00226` `[+0.00101, +0.00347]` | `101.48%` | `+1.03` / `+0.17` / `+0.11` | `+0.03` / `-4.95` / `-7.97` |
| `VGGT-DINOv2-L_Frozen_FA` | `0.1347` | `AAA` / `AAA` | `2.12%` / `0.207` | `+0.00228` `[+0.00117, +0.00338]` | `+0.00228` `[+0.00117, +0.00338]` | `+0.00075` `[+0.00039, +0.00110]` | `+0.00244` `[+0.00127, +0.00358]` | `97.71%` | `+2.28` / `+0.37` / `+0.25` | `+1.28` / `-3.77` / `-6.72` |
| `VGGT-DINOv2-L_Frozen_SR` | `0.1528` | `AAA` / `AAA` | `2.15%` / `0.213` | `+0.00103` `[-0.00205, +0.00414]` | `+0.00103` `[-0.00205, +0.00414]` | `+0.00068` `[+0.00027, +0.00107]` | `+0.00226` `[+0.00101, +0.00347]` | `101.48%` | `+1.03` / `+0.17` / `+0.11` | `+0.03` / `-4.95` / `-7.97` |
| `VGGT-DINOv2-L_LearnedAttn_COIL` | `0.1984` | `AAA` / `AAB` | `15.19%` / `0.988` | `+0.01221` `[+0.00819, +0.01623]` | `+0.00542` `[+0.00238, +0.00855]` | `+0.00279` `[+0.00208, +0.00353]` | `+0.00887` `[+0.00659, +0.01122]` | `96.57%` | `+12.21` / `+1.96` / `+1.36` | `+11.21` / `+5.79` / `+3.21` |
| `VGGT-DINOv2-L_QualityGate_COIL` | `0.3177` | `AAA` / `AAA` | `3.00%` / `0.300` | `+0.00140` `[-0.00245, +0.00512]` | `+0.00140` `[-0.00245, +0.00512]` | `+0.00044` `[+0.00012, +0.00076]` | `+0.00144` `[+0.00053, +0.00233]` | `97.59%` | `+1.40` / `+0.23` / `+0.16` | `+0.40` / `-4.64` / `-7.60` |

**1-Bit RX Action Feedback vs 6-Bit `D` / 9-Bit `Full` Information & Overhead Accounting (`P2`)**:
- *Ratio & precision definitions*: `D/Full` retention is defined as `(U_D − U_Static) / (U_Full − U_Static)` whenever `U_Full − U_Static > 1e-12` (blank `N/A` otherwise; can exceed `100%` or turn negative when the denominator is small or negative). All table CIs are exploratory pointwise 95% intervals without multiplicity adjustment across tables; `BestFixedEval` is chosen from confirmation means and held fixed in bootstrap comparisons (selection-unadjusted diagnostic only).
- **1-bit RX action feedback** achieves the lowest raw reverse-link rate (`1` bit/block, point-estimate break-even `12.21 / 10.62 mnat/bit` for `LA_COIL`), **ONLY IF** the receiver already holds the `H=16` arrival history, view-pair index (`110`), application operating weight `w`, calibrated DEV policy table, and synchronized action codebook (`AAA`/`AAB`), and excludes reverse-channel FEC/header/CRC/scheduling/synchronization overheads.
- **6-bit `D = N_1 − N_2`** shifts policy lookup to TX (RX transmits only the 6-bit signed counter `D ∈ [-16, +16]` without needing `w` or the receiver utility table) while retaining **`96.57%` (`VGGT-L`) / `96.61%` (`DINOv2-B`)** of `Full`'s gain; at the reference price `c = 1 mnat/bit`, `LA_COIL` achieves positive **point-estimate** net utility for `1b`, `6b D`, and `9b Full` (`+11.21 / +5.79 / +3.21` mnat on `VGGT-L`, `+9.62 / +4.26 / +1.62` mnat on `DINOv2-B` — note that for `DINOv2-B 6b D`, the `95% CI` lower bound `+4.94 mnat` is below `6.0 mnat`, so `6b` profitability is point-estimate positive while `1b` is CI-positive on both backbones), whereas `QualityGate_COIL` and `VGGT-L Frozen_*` are point-estimate net-negative under `6b` and `9b`.

---

## 5. Table A — Fair Common Application Weight (`w = 0.20` and `w = 0.34`)

Comparing all 10 receivers at the **exact same operating weight `w`** (zero receiver-specific tuning of `w`):

| Receiver | `w` | `St(dev)` / `BestEv*` | `Acc3` / `u3` | `Full − Static(dev)` [95% CI] | `Full − BestEv*` [95% CI] | `Full − Six` [95% CI] | `Full − MargRand` [95% CI] | `D/Full` Ret. | Net @ `c=1 mnat/b` (`1b / 6b / 9b`, mnat) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `DINOv2-B_Frozen_CP` | `0.20` | `AAA` / `AAB` | `10.79%` / `0.533` | `+0.00907` `[+0.00349, +0.01473]` | `-0.00179` `[-0.00916, +0.00560]` | `+0.00391` `[+0.00159, +0.00627]` | `+0.00463` `[+0.00310, +0.00614]` | `94.42%` | `+8.07` / `+2.57` / `+0.07` |
| `DINOv2-B_Frozen_CP` | `0.34` | `AAB` / `AAB` | `10.79%` / `0.533` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `DINOv2-B_Frozen_FA` | `0.20` | `AAB` / `AAB` | `8.83%` / `0.467` | `+0.00008` `[-0.00217, +0.00254]` | `+0.00008` `[-0.00217, +0.00254]` | `+0.00043` `[-0.00038, +0.00130]` | `+0.00500` `[+0.00289, +0.00710]` | `-224.84%` | `-0.92` / `-6.18` / `-8.92` |
| `DINOv2-B_Frozen_FA` | `0.34` | `AAB` / `AAB` | `8.83%` / `0.467` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `DINOv2-B_Frozen_SR` | `0.20` | `AAB` / `AAB` | `10.79%` / `0.533` | `-0.00127` `[-0.00609, +0.00373]` | `-0.00127` `[-0.00609, +0.00373]` | `+0.00090` `[-0.00000, +0.00182]` | `+0.00458` `[+0.00218, +0.00700]` | `N/A` | `-2.27` / `-7.10` / `-10.27` |
| `DINOv2-B_Frozen_SR` | `0.34` | `AAB` / `AAB` | `10.79%` / `0.533` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `DINOv2-B_LearnedAttn_COIL` | `0.20` | `AAA` / `AAA` | `24.92%` / `0.969` | `+0.00771` `[+0.00284, +0.01303]` | `+0.00771` `[+0.00284, +0.01303]` | `+0.00269` `[+0.00140, +0.00411]` | `+0.00772` `[+0.00519, +0.01034]` | `98.98%` | `+6.71` / `+1.63` / `-1.29` |
| `DINOv2-B_LearnedAttn_COIL` | `0.34` | `AAB` / `AAB` | `24.92%` / `0.969` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `DINOv2-B_QualityGate_COIL` | `0.20` | `AAA` / `AAA` | `14.48%` / `0.744` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `DINOv2-B_QualityGate_COIL` | `0.34` | `AAB` / `AAA` | `14.48%` / `0.744` | `+0.00697` `[-0.00087, +0.01530]` | `-0.00404` `[-0.01712, +0.00857]` | `+0.00139` `[+0.00043, +0.00244]` | `+0.00179` `[-0.00033, +0.00391]` | `98.36%` | `+5.97` / `+0.85` / `-2.03` |
| `VGGT-DINOv2-L_Frozen_CP` | `0.20` | `AAB` / `AAB` | `2.15%` / `0.213` | `+0.00110` `[-0.00022, +0.00238]` | `+0.00110` `[-0.00022, +0.00238]` | `+0.00062` `[-0.00010, +0.00132]` | `+0.00180` `[+0.00080, +0.00277]` | `89.22%` | `+0.10` / `-5.02` / `-7.90` |
| `VGGT-DINOv2-L_Frozen_CP` | `0.34` | `AAB` / `AAB` | `2.15%` / `0.213` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `VGGT-DINOv2-L_Frozen_FA` | `0.20` | `AAB` / `AAB` | `2.12%` / `0.207` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `VGGT-DINOv2-L_Frozen_FA` | `0.34` | `AAB` / `AAB` | `2.12%` / `0.207` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `VGGT-DINOv2-L_Frozen_SR` | `0.20` | `AAB` / `AAB` | `2.15%` / `0.213` | `+0.00110` `[-0.00022, +0.00238]` | `+0.00110` `[-0.00022, +0.00238]` | `+0.00062` `[-0.00010, +0.00132]` | `+0.00180` `[+0.00080, +0.00277]` | `89.22%` | `+0.10` / `-5.02` / `-7.90` |
| `VGGT-DINOv2-L_Frozen_SR` | `0.34` | `AAB` / `AAB` | `2.15%` / `0.213` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `VGGT-DINOv2-L_LearnedAttn_COIL` | `0.20` | `AAB` / `AAB` | `15.19%` / `0.988` | `+0.00521` `[+0.00228, +0.00822]` | `+0.00521` `[+0.00228, +0.00822]` | `+0.00263` `[+0.00194, +0.00332]` | `+0.00887` `[+0.00659, +0.01122]` | `99.86%` | `+4.21` / `-0.80` / `-3.79` |
| `VGGT-DINOv2-L_LearnedAttn_COIL` | `0.34` | `AAB` / `AAB` | `15.19%` / `0.988` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `VGGT-DINOv2-L_QualityGate_COIL` | `0.20` | `AAA` / `AAA` | `3.00%` / `0.300` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `+0.00000` `[+0.00000, +0.00000]` | `N/A` | `-1.00` / `-6.00` / `-9.00` |
| `VGGT-DINOv2-L_QualityGate_COIL` | `0.34` | `AAB` / `AAB` | `3.00%` / `0.300` | `+0.00046` `[-0.00155, +0.00254]` | `+0.00046` `[-0.00155, +0.00254]` | `+0.00024` `[-0.00061, +0.00113]` | `+0.00132` `[+0.00049, +0.00213]` | `96.59%` | `-0.54` / `-5.56` / `-8.54` |

**Key Fair Common-Weight Findings**:
1. At **`w = 0.20`**: **ONLY `LearnedAttn_COIL`** beats retrospective `BestFixedEval` with strictly positive 95% CI on **both** backbones (`VGGT-L: +0.00521 [+0.00228, +0.00822]`, `D/Full = 99.86%`; `DINOv2-B: +0.00771 [+0.00284, +0.01303]`, `D/Full = 98.98%`). `QualityGate_COIL` sits outside its switching band (`0.0`, static `AAA`).
2. At **`w = 0.34`** (`P1-06` switching-band clarification): `LearnedAttn_COIL` sits outside both its DEV and confirmation switching bands (`0.0`, static `AAB`). For **`DINOv2-B QualityGate_COIL`**, `w = 0.34` lies **inside its DEV switching band (`[0.3019, 0.3650]`)** (so its DEV-frozen policy adapts), but **outside its shifted confirmation switching band (`[0.3699, 0.4102]`)** (where confirmation utility geometry favors static `AAA` in both environments); this mismatch explains why `Full − Static(dev)` (`AAB`) is positive (`+0.00697 [-0.00087, +0.01530]`) while `Full − BestFixedEval` (`AAA`) is negative (`-0.00404 [-0.01712, +0.00857]`). On `VGGT-L QualityGate_COIL`, `0.34` lies inside both DEV and confirmation bands (`[0.2832, 0.3539]`) yet `Full − BestFixedEval` (`+0.00046 [-0.00155, +0.00254]`) remains statistically indistinguishable from zero. Even so, exploratory pointwise intervals for `Full − MargRand` (`+0.00132 [+0.00049, +0.00213]` on `VGGT-L`) and `Full − Six` (`+0.00139 [+0.00043, +0.00244]` on `DINOv2-B`) stay positive — illustrating that zero significant grid points against retrospective static does not imply zero statistical value of higher-order information.

---

## 6. Feedback Noise (`BSC`) & Staleness / Channel Drift (`Markov ρ_stay`) Stress Tests

Evaluated at `w_mid_dev(rx)` using exact `BSC` attenuation applied to the **1-bit action decision** (including the `D`-derived 1-bit action, NOT bitwise corruption of a transmitted 6-bit counter or 9-bit state) and `200,000`-step causal `HMM` / strictly-preceding `H = 16` sliding-window simulations (`5,000`-step burn-in, exact integer tie LUT; exploratory pointwise 95% CIs capture object-resampling uncertainty conditional on the single realized channel trajectory and omit channel-simulation-seed variance — `P1-05`, `P2`):

| Receiver | `BSC ε=0` (`Full−St`) | `BSC ε=0.10` [95% CI] | `BSC ε=0.20` [95% CI] | `Markov ρ=0.95` `Causal HMM` [95% CI] | `Markov ρ=0.95` `Win-Full` / `Win-D` | `Markov ρ=0.90` `Causal HMM` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `VGGT-DINOv2-L_LearnedAttn_COIL` | `+0.01221` | `+0.01045` `[+0.00673, +0.01411]` | `+0.00868` `[+0.00523, +0.01203]` | `+0.00831` `[+0.00490, +0.01160]` | `+0.00738` / `+0.00701` | `+0.00701` `[+0.00376, +0.01013]` |
| `VGGT-DINOv2-L_QualityGate_COIL` | `+0.00140` | `+0.00111` `[-0.00259, +0.00469]` | `+0.00082` `[-0.00273, +0.00425]` | `+0.00076` `[-0.00278, +0.00417]` | `+0.00062` / `+0.00061` | `+0.00054` `[-0.00291, +0.00386]` |
| `VGGT-DINOv2-L_Frozen_FA` | `+0.00228` | `+0.00180` `[+0.00091, +0.00266]` | `+0.00131` `[+0.00066, +0.00194]` | `+0.00120` `[+0.00060, +0.00178]` | `+0.00097` / `+0.00096` | `+0.00083` `[+0.00041, +0.00124]` |
| `DINOv2-B_LearnedAttn_COIL` | `+0.01062` | `+0.00906` `[+0.00382, +0.01478]` | `+0.00750` `[+0.00257, +0.01285]` | `+0.00717` `[+0.00228, +0.01249]` | `+0.00635` / `+0.00604` | `+0.00602` `[+0.00130, +0.01112]` |
| `DINOv2-B_QualityGate_COIL` | `-0.00431` | `-0.00470` `[-0.01646, +0.00655]` | `-0.00508` `[-0.01650, +0.00583]` | `-0.00521` `[-0.01663, +0.00568]` | `-0.00521` / `-0.00472` | `-0.00553` `[-0.01679, +0.00517]` |
| `DINOv2-B_Frozen_FA` | `+0.00833` | `+0.00730` `[+0.00452, +0.00988]` | `+0.00627` `[+0.00364, +0.00864]` | `+0.00606` `[+0.00344, +0.00840]` | `+0.00548` / `+0.00517` | `+0.00530` `[+0.00273, +0.00756]` |

- **`LearnedAttn_COIL` maintains statistically positive exploratory gains under tested 1-bit BSC corruption and Markov drift on BOTH backbones**: Even at `1`-bit `BSC ε = 0.20` and `Markov ρ_stay = 0.90` (mean dwell `10` blocks, shorter than `H = 16`), `Full/HMM − Static(dev)` stays positive with conditional 95% CIs above zero (`VGGT-L`: `+0.00868 [+0.00523, +0.01203]` @ `ε=0.20`, `+0.00701 [+0.00376, +0.01013]` @ `ρ=0.90`; `DINOv2-B`: `+0.00750 [+0.00257, +0.01285]` @ `ε=0.20`, `+0.00602 [+0.00130, +0.01112]` @ `ρ=0.90`), and `Win-Full − Win-D` spans `0.31–0.40 mnat`.
- **`QualityGate_COIL` shows no statistically established positive gain under any tested stress condition (`P1-05`)**: Its zero-noise `Full − Static(dev)` 95% CIs already include zero on both backbones (`VGGT-L: [-0.00245, +0.00512]`, `DINOv2-B: [-0.01640, +0.00729]`), and all BSC/Markov 95% CIs likewise straddle zero (insufficient evidence of positive gain, rather than statistically proven degradation relative to zero noise).

---

## 7. Object-Level Failure Tails & Worst-5 Objects (`N = 100` Unseen Physical Objects, Audit-Amended `P1-01`)

Although population averages are highly significant (`p_Holm2_1s <= 3.7e-4`), **not every unseen object favors `LearnedAttn_COIL` over `QualityGate_COIL`**: `25/100` objects on `VGGT-DINOv2-L` and `39/100` objects on `DINOv2-wReg-B` exhibit **negative between-receiver contrasts** (`Δ(Full − Six) = LA(F−6) − QG(F−6) < 0`; `14` objects are negative on both backbones). Importantly (`P1-01`), these negative contrasts do **not** occur exclusively when `LA` has `u3 < 0` or negative absolute adaptation gain:
- **`VGGT-DINOv2-L` (`25` negative contrasts)**: `18/25` have `LA u3 < 0` and `7/25` have `LA u3 >= 0`; `7/25` actually retain **positive absolute `LA(F−6) > 0`** (relative underperformance vs `QG`, not absolute failure), while `26/100` total objects have `LA(F−6) < 0`.
- **`DINOv2-wReg-B` (`39` negative contrasts)**: `23/39` have `LA u3 < 0` and `16/39` have `LA u3 >= 0`; **`22/39` retain positive absolute `LA(F−6) > 0`** (e.g., Worst-5 object **`893`** has `LA u3 = +0.335` and `LA(F−6) = +0.001862 > 0`, losing solely because `QG(F−6) = +0.008386` is larger!), while `24/100` total objects have `LA(F−6) < 0`. Thus negative `LA u3` is associated with the worst-tail entries (e.g., `989, 56, 843, 841`), but relative `QG` outperformance on `u3 >= 0` objects accounts for `28%` (`7/25`) to `41%` (`16/39`) of the negative contrast tails:

### `E1` (`VGGT-DINOv2-L`) — Worst-5 & Top-3 Objects (`oid` from `ALOI-BIFURC-CONFIRM`)

| Rank | Object ID | `Δ(Full−Six)` (nat) | `LA (F−6)` | `QG (F−6)` | `Δ(Full−Static)` | `LA Acc3` / `QG Acc3` | `LA u3` / `QG u3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Worst-1 | `989` | `-0.006329` | `-0.003580` | `+0.002749` | `-0.046992` | `0.0%` / `0.0%` | `-1.412` / `+0.814` |
| Worst-2 | `56` | `-0.005971` | `-0.004812` | `+0.001159` | `-0.023618` | `0.0%` / `0.0%` | `-2.139` / `+0.375` |
| Worst-3 | `984` | `-0.004392` | `-0.002049` | `+0.002343` | `-0.035294` | `0.0%` / `0.0%` | `-0.829` / `+0.660` |
| Worst-4 | `929` | `-0.004137` | `-0.003975` | `+0.000161` | `-0.018129` | `0.0%` / `0.0%` | `-1.567` / `+0.064` |
| Worst-5 | `386` | `-0.003364` | `-0.000921` | `+0.002443` | `-0.026148` | `0.0%` / `0.0%` | `-0.488` / `+0.875` |
| Top-1 | `47` | `+0.013223` | `+0.010781` | `-0.002443` | `+0.084007` | `100.0%` / `0.0%` | `+4.044` / `-0.512` |
| Top-2 | `554` | `+0.012109` | `+0.008563` | `-0.003546` | `+0.067539` | `100.0%` / `0.0%` | `+3.531` / `-1.147` |
| Top-3 | `493` | `+0.011718` | `+0.010446` | `-0.001272` | `+0.080906` | `100.0%` / `0.0%` | `+3.802` / `+0.475` |

### `E2` (`DINOv2-wReg-B`) — Worst-5 & Top-3 Objects (`oid` from `ALOI-BIFURC-CONFIRM`)

| Rank | Object ID | `Δ(Full−Six)` (nat) | `LA (F−6)` | `QG (F−6)` | `Δ(Full−Static)` | `LA Acc3` / `QG Acc3` | `LA u3` / `QG u3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Worst-1 | `843` | `-0.013327` | `-0.002919` | `+0.010408` | `-0.124422` | `0.0%` / `100.0%` | `-1.871` / `+3.033` |
| Worst-2 | `989` | `-0.008549` | `-0.004890` | `+0.003659` | `-0.079037` | `0.0%` / `0.0%` | `-1.914` / `+0.308` |
| Worst-3 | `841` | `-0.007142` | `-0.004408` | `+0.002734` | `-0.048429` | `0.0%` / `0.0%` | `-1.864` / `+0.699` |
| Worst-4 | `768` | `-0.007121` | `-0.003166` | `+0.003956` | `-0.051329` | `0.0%` / `0.0%` | `-1.753` / `+1.021` |
| Worst-5 | `893` | `-0.006523` | `+0.001862` | `+0.008386` | `-0.070403` | `0.0%` / `68.8%` | `+0.335` / `+3.124` |
| Top-1 | `705` | `+0.024205` | `+0.016166` | `-0.008039` | `+0.201239` | `100.0%` / `0.0%` | `+4.518` / `-3.382` |
| Top-2 | `354` | `+0.018593` | `+0.013023` | `-0.005569` | `+0.212797` | `100.0%` / `91.7%` | `+4.487` / `+4.000` |
| Top-3 | `609` | `+0.013780` | `+0.006096` | `-0.007685` | `+0.158872` | `89.6%` / `0.0%` | `+3.064` / `-0.199` |

---

## 8. Reproducibility & Independent Read-Only Audit Entry

- **Archived Per-Object Outputs**: `experiments/R55-CONFIRM_aloi_bifurc_blind/per_object_utilities.npz` (`101` lossless arrays), `summary.json`, `run_receipt.json`, `table_a_common_weight.csv`, `table_b_dev_midpoint.csv`, `common_weight_grid.csv`, `bsc_feedback_sensitivity.csv`, `markov_drift_sensitivity.csv`.
- **Prohibition on Re-Execution**: `eval_confirm_blind.py --cohort confirm_201_300` is permanently locked (`1/1` consumed); all subsequent verification MUST be strictly read-only recomputation from archived `per_object_utilities.npz` + `frozen_decision_bundle.json` (zero re-inference of confirmation images).
