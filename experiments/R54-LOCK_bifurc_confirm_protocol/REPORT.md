# R54 Pre-Unseal Qualification, Freeze & Rehearsal Report (`R54-LOCK_bifurc_confirm_protocol`)

- **Pre-Registration Governing Document**: [`rounds/R54/R54_PREREGISTRATION_BIFURC_CONFIRM.md`](../../rounds/R54/R54_PREREGISTRATION_BIFURC_CONFIRM.md) (SHA-256: `c0a04d3fd2e996380dcfbaab902ff150dc2a3fc0bf619c6c5b7cb80d32e61e76`)
- **Authorization & Quota Accounting (`C-R53-VERIFY-01`)**:
  - Prior intact rolling window (`R1–R53`): **`359.9268 / 360.0000` GPU-min** (untouched, never reset).
  - One-time grant `C-R53-VERIFY-01`: **`60.0000` A800 GPU-min** total.
    - `R54` DEV head training & frozen-bitmap lock (`train_and_freeze_dev.py`, GPU 0): **`12.4599` GPU-min** (`747.59 s`, peak `2.372 GiB`).
    - `R54` Real-GPU full `N = 100` rehearsal (`eval_confirm_blind.py --cohort rehearsal_calib`, GPU 0): **`3.4018` GPU-min** (`204.11 s`, peak `2.372 GiB`, strictly `<= 10.0` GPU-min rehearsal guidance).
    - **Remaining `C-R53-VERIFY-01` balance**: **`44.1383 / 60.0000` GPU-min** (~`10×` the predicted `~3.5–4.5` GPU-min cost of the single blind `R55` run on `ALOI-BIFURC-CONFIRM`, well under the `25.0` GPU-min single-run cap!).
- **Holdout Isolation Status**:
  - Legacy **`ALOI-CONFIRM` (`ranks 101–200`)**: **100% SEALED (`0/1` attempts consumed, zero access)**.
  - Brand-new **`ALOI-BIFURC-CONFIRM` (`ranks 201–300`, `N = 100` objects, `7,200` PNGs)**: **100% PHYSICALLY UNEXTRACTED (`0` extracted files on disk, `0` overlap with `ALOI-CALIB` and `ALOI-CONFIRM`, atomic one-shot lock `.r55_bifurc_confirm_oneshot.lock` absent)**.
  - `COCO` confirm (`0/128`) and `18/18` historical holdouts: **100% SEALED**.

---

## 1. Frozen Cryptographic Lock Digests (Committed & Pushed Before Unsealing)

| Artifact | Scope / Storage | Bytes | Full 64-Hex SHA-256 |
|---|---|---:|---|
| `R54_PREREGISTRATION_BIFURC_CONFIRM.md` | Public (Git) | — | `c0a04d3fd2e996380dcfbaab902ff150dc2a3fc0bf619c6c5b7cb80d32e61e76` |
| `frozen_decision_bundle.json` | Local private lock (`.semcom_lead_cache/r54_frozen_lock/`) | see manifest | `94ad78f4dccbe27021b44a6f766a06485a13413cc9b464a0aa4a5f1341b47cdb` |
| `bundle_content_sha256` (canonical JSON payload) | Verified inside bundle & manifest | — | `d584961d131b97935aca413eba77dcd919ae3eaf327058dc0fa954d52a4229d4` |
| `frozen_bundle_public_manifest.json` | Public (Git) | — | `67d82f1bdc419ee34e5ecde647cace4dd8d3b93267babd38639e1081fd7ea152` |
| `ALOI-BIFURC-CONFIRM` ordered 100 IDs (`ranks 201..300`) | Deterministic R28 hash slice | — | `6b486fec136efc98e989eea76a9864502b2f598f51105ddb611fb0d9a92c3acb` |
| `VGGT_DINOv2_L_LearnedAttn_COIL.pt` (`1,052,930` params) | Local private weights | `4,218,921` | `d8f6c3bbb697a410790c345965147afb4766f2738c0d504cc7961389ed0c8e61` |
| `VGGT_DINOv2_L_QualityGate_COIL.pt` (`180,994` params) | Local private weights | `728,226` | `cee225c40f723a1faf12257c314dfdca41e1165efd3a464daca3f57e02a9300a` |
| `DINOv2_B_LearnedAttn_COIL.pt` (`921,602` params) | Local private weights | `3,693,420` | `9b53b62293688a23d2ba08a7736267ab2e0d2d441ab77c417d7e092195b0936f` |
| `DINOv2_B_QualityGate_COIL.pt` (`148,226` params) | Local private weights | `597,079` | `079cd9f604542b57012eeb7c7d88fde1ac2e15c9fb8df157b61a501d0ceabdc0` |

---

## 2. Pure-CPU Proof, R49 Reversal Prevention & Deliberate Tamper-Rejection Suite (`test_r54_protocol.py`, `0.0` GPU-min)

| Test ID | Target Requirement | Result | Key Verified Metric |
|---|---|---|---|
| `T1` | Exact `G*_S(H) = \|K\| · TV_H(S) / 64` across `H ∈ {4,8,16}` × 3 fixtures × 3 pairs | **PASS** | **`108 / 108` exact `Fraction` identities (`0` rational error)** |
| `T2` | Off-midpoint Oracle triangle `max(0, \|K\|/64 - (a/4)\|w-w_mid\|)` & tilted Bayes necessity | **PASS** | Exact triangle across 7 operating points; `2/2` interior tilted-Bayes improvements; midpoint reuse loses strictly outside switching band |
| `T3` | Reproduction of `R49-QUAL3-AUDIT §4.2` Gate-C 1-ULP sign reversal + R54 immunity | **PASS** | Reproduced `-0.003085987 FAIL` vs `+0.003085987 PASS` on legacy dual-mean recomputation; **`0.000e+00` drift** via `consume_frozen_policy_entry` |
| `T4` | Exact rational & `binary64` zero-sum tie handling (`[-1,1/3]`, `[-1,1/9]`, `[-1,1-2^-60]`, R49 `u_tie`) | **PASS** | Exact tie sum `0` -> registered `AAA` tie-break (`0` tie flips) |
| `T5a–5g` | Deliberate 1-bit bitmap flip, rehashed `static_bit`, 1-byte `.pt` weight tamper, `beta` edit, forged audit path, and inner bitmap-SHA & bitmap-to-rate tamper bypassing outer bundle hashes | **PASS** | **`7 / 7` tamper cases hard-rejected (`exit code 2`, `TAMPER_OR_AUTH_REJECTED`) before any image access** |
| `T6` | Physical non-extraction & zero-overlap proof of `ALOI-BIFURC-CONFIRM` (`ranks 201..300`) | **PASS** | `0` extracted files (`extracted/` has only `ALOI_CALIB` & `ALOI_CONFIRM`), `0` overlap with `ALOI-CALIB`, `100%` subset of `aloi_reserved_lock_only.json`, one-shot lock absent |

---

## 3. DEV Freeze (`COIL-100` Train + `ALOI-CALIB` Calibrate) & Full `N = 100` Real-GPU Rehearsal (`0.000e+00` Replay Parity)

All `30/30` DEV inverse temperatures `(β_1, β_2, β_3)` across all `10` receivers converged strictly interior (`0/30` capped at `β_cap = 5000.0`, `max β = 167.52`). Running `eval_confirm_blind.py --cohort rehearsal_calib` in a fresh GPU process verified **exact bit-for-bit replay parity (`max_u_diff = 0.000e+00`, `max_acc_diff = 0.000e+00` across all `20` saved utility/accuracy arrays)** in **`204.11 s` (`3.4018` GPU-min, peak `2.372 GiB`)**:

| Receiver (Strictly `DEV`: `ALOI-CALIB` `N = 100`) | Frozen `(β_1, β_2, β_3)` | `Acc1 / Acc3` | `u3` (nat) | `K_dev` | `w_mid_dev` | `width_dev` |
|---|---|---:|---:|---:|---:|---:|
| **`VGGT-DINOv2-L_LearnedAttn_COIL`** | `(101.14, 111.17, 115.21)` | `15.60% / 18.25%` | `1.2093` | `0.7854` | `0.1984` | `0.0969` |
| **`VGGT-DINOv2-L_QualityGate_COIL`** | `(128.72, 154.52, 167.52)` | `4.56% / 5.75%` | `0.2853` | `0.1042` | `0.3177` | `0.0684` |
| `VGGT-DINOv2-L_Frozen_FA` | `(128.72, 131.72, 132.76)` | `4.56% / 4.54%` | `0.1957` | `0.1840` | `0.1347` | `0.1208` |
| `VGGT-DINOv2-L_Frozen_CP` / `Frozen_SR` | `(128.45, 134.47, 135.80)` | `3.96% / 4.21%` | `0.2070` | `0.1751` | `0.1528` | `0.1134` |
| **`DINOv2-B_LearnedAttn_COIL`** | `(22.00, 23.74, 24.36)` | `20.50% / 23.71%` | `1.2779` | `0.7500` | `0.2141` | `0.0911` |
| **`DINOv2-B_QualityGate_COIL`** | `(19.04, 21.74, 23.15)` | `16.71% / 24.33%` | `1.2531` | `0.4102` | `0.3334` | `0.0631` |
| `DINOv2-B_Frozen_FA` | `(19.04, 20.02, 20.31)` | `16.71% / 17.23%` | `0.9328` | `0.6671` | `0.1772` | `0.1026` |
| `DINOv2-B_Frozen_CP` | `(16.64, 21.54, 23.15)` | `12.71% / 16.06%` | `0.9635` | `0.4608` | `0.2232` | `0.0779` |
| `DINOv2-B_Frozen_SR` | `(19.04, 21.22, 23.15)` | `16.71% / 16.06%` | `0.9635` | `0.6757` | `0.1932` | `0.1039` |

- **DEV Pre-Unseal Benchmark Predictions (Strictly DEV Rehearsal on `ALOI-CALIB`, NOT Confirmation)**:
  - **`E1` (`VGGT-DINOv2-L`, `LA − QG`, `H=16`, `w_mid_dev`)**: `Δ(Full − Six) = +0.00267 [+0.00194, +0.00345] nat` (`p_Holm2_1s = 2.0×10⁻⁵`, `MME = +0.00100`); `ΔK = +0.6812`, `Δwidth = +0.0286`, `Δw_mid = −0.1193`, `Δ(Full − Static) = +0.00867 [+0.00314, +0.01454]`.
  - **`E2` (`DINOv2-B`, `LA − QG`, `H=16`, `w_mid_dev`)**: `Δ(Full − Six) = +0.00133 [+0.00032, +0.00236] nat` (`p_Holm2_1s = 0.00602`, `MME = +0.00050`); `ΔK = +0.3398`, `Δwidth = +0.0280`, `Δw_mid = −0.1193`, `Δ(Full − Static) = +0.00432 [−0.00745, +0.01647]`.
  - Notice the clean iso-`u3`/iso-`Acc3` contrast on `DINOv2-B`: `QualityGate_COIL` matches or slightly exceeds `LearnedAttn_COIL` in 3-view recognition (`Acc3 = 24.33%` vs `23.71%`, `u3 = 1.2531` vs `1.2779`), yet shifts `w_mid` upward by `+0.1193` and compresses switching width by `−30.8%`!

---

## 4. Next Gate: Independent `--effort xhigh` Pre-Unseal Audit (`R54-AUDIT-GO`)

Ready for independent read-only audit (`rounds/R54/reviews/R54_audit_go_codex.md`). Extraction and single-shot blind evaluation of `ALOI-BIFURC-CONFIRM` (`ranks 201..300`) remain strictly prohibited until `R54-AUDIT-GO` issues standalone **`Binding verdict — GO`** and all public R54 artifacts + SHA-256 digests are pushed and verified on `origin/explore/semcom-lead-20261227`.
