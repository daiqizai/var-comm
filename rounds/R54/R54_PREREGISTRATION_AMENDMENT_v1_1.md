# Round 54 Pre-Unseal Amendment `v1.1` (Zero Retraining, Zero Endpoint Change — Closes `R54-AUDIT-GO` `P0-A..P0-E` & `P1/P2`)

- **Preserved Original Pre-Registration**: [`rounds/R54/R54_PREREGISTRATION_BIFURC_CONFIRM.md`](R54_PREREGISTRATION_BIFURC_CONFIRM.md) (SHA-256 `c0a04d3fd2e996380dcfbaab902ff150dc2a3fc0bf619c6c5b7cb80d32e61e76`, preserved 100% unmodified).
- **Preserved Original Frozen Bundle & 4 `.pt` Weights**: `frozen_decision_bundle.json` (SHA-256 `94ad78f4dccbe27021b44a6f766a06485a13413cc9b464a0aa4a5f1341b47cdb`) and all 4 `COIL-100`-trained checkpoints (`VGGT-L` & `DINOv2-B` × `{LearnedAttn_COIL, QualityGate_COIL}`) remain **100% unmodified** (`0.0` additional GPU-min spent on this amendment!).
- **Independent Audit Trigger**: [`rounds/R54/reviews/R54_audit_go_codex.md`](reviews/R54_audit_go_codex.md) (`Binding verdict — NO-GO`, verifying `max_abs_err = 0.000e+00` across all `19,509,100` frozen bitmap positions and `6,400` rehearsal CSV fields while identifying 5 pre-unseal engineering/statistical/wording blockers `P0-A..P0-E` + `P1/P2`).
- **Holdout Isolation Attestation**: Both legacy `ALOI-CONFIRM` (`ranks 101..200`, `0/1`) and new `ALOI-BIFURC-CONFIRM` (`ranks 201..300`, `0` extracted files, atomic lock absent) remain **100% untouched**.

---

## 1. Pre-Unseal Amendments Closing `P0-A .. P0-E`

1. **`P0-E` (Budget Gate Clarification — Rehearsal Cap vs Total DEV Spend)**:
   - Original §7 Gate 3 conflated the `<= 10.0` GPU-min *rehearsal* guidance with total `R54` spend (which also includes one-time `COIL-100` head training & `100`-policy freezing `12.4599` GPU-min).
   - **Amended Gate 3 (Pre-Unseal)**:
     - Real-GPU end-to-end rehearsal (`eval_confirm_blind.py --cohort rehearsal_calib`, `N = 100`) must satisfy `<= 10.0` GPU-min (verified actual: **`3.4018` GPU-min**, peak `2.372 GiB` — **PASS**).
     - Remaining balance in one-time grant `C-R53-VERIFY-01` must satisfy **`>= 40.0` GPU-min** (verified actual: `12.4599 + 3.4018 = 15.8617 / 60.0000` used, **`44.1383` GPU-min remaining** vs `25.0` GPU-min hard single-run cap — **PASS**).
   - Zero scientific endpoints, MMEs, seeds, or frozen models are altered.

2. **`P0-C` (Exact Integer-Multiplicity Bootstrap Boundary & Fallback Classification)**:
   - Decision-critical bootstrap CI bounds (`ci95`, `ci975`, `pos_ci95`, `neg_ci95`) now compute exact integer multiplicities `bc_int` and evaluate every draw within the quantile boundary guard band using **exact binary64-scaled Python integer arithmetic (`d_int[j] = int(Fraction(d[j]) * 2^k)`)** — eliminating binary64 cancellation errors such as `R54-AUDIT-GO`'s `2.168e-19` false-positive boundary on `d1 = [0.006]*60 + [-0.006]*40`.
   - **Explicit Boundary Fallback Rule**: If `p_Holm2_1s <= 0.05` and $\hat{\Delta} > 0$, but exact `ci95[0] <= 0.0`, the endpoint is classified strictly as **`INCONCLUSIVE`** (never `CONFIRMED` or `STATISTICALLY_POSITIVE_BELOW_MME`).

3. **`P0-A` (Full Cryptographic Cross-Binding of Bundle, Manifest, 4 Weights & Preregistration)**:
   - `bifurc_core.verify_bundle_and_weights` now:
     - Converts malformed JSON / decode errors to `TamperVerificationError` (`exit 2`),
     - Enforces exact equality between `bundle["payload"]` and `manifest` on `head_weights_sha256` (exact 4 expected `.pt` filenames!), `backbone_sha256` (exact 4 expected backbone files!), `beta_cap`, `l2_cfg`, `seeds`, `horizon_H`, and `pair_label`,
     - Independently hashes `R54_PREREGISTRATION_BIFURC_CONFIRM.md` and `R54_PREREGISTRATION_AMENDMENT_v1_1.md` on disk against `frozen_bundle_public_manifest_v2.json`.

4. **`P0-B` (Strict Standalone `GO` Verdict & Labeled-Digest Authorization Parser)**:
   - `eval_confirm_blind.py:verify_go_audit_authorization` now:
     - Requires exact target audit file path `rounds/R54/reviews/R54_audit_go_v2_codex.md`,
     - Strips fenced code blocks before scanning,
     - Requires **exactly one** exact standalone line `Binding verdict — GO` (optional bold `**...**`) and rejects ANY other `NO-GO` or `Binding verdict` mention outside fences,
     - Requires exact uniquely labeled `key = <64-hex>` lines matching ALL FOUR independently recomputed digests: `bundle_file_sha256`, `public_manifest_v2_sha256`, `preregistration_sha256`, and `preregistration_amendment_sha256`.

5. **`P0-D` (Pre-Lock Archive Preflight, Atomic Lock Ownership, Receipt Preservation & Hard `25.0`-Min Deadline)**:
   - For `--cohort confirm_201_300`: `--aloi-tar` is now strictly required (no implicit default path, also closing R49 `P0-19`); archive existence, exact byte length (`1,913,379,328`), exact SHA-256 (`4439e762...`), `aloi_reserved_lock_only.json` / `aloi_calib_manifest.json` zero-overlap checks, AND refusal to overwrite any previously `COMPLETED` `run_receipt.json` all execute **BEFORE** acquiring `ONESHOT_LOCK_PATH`.
   - `lock_acquired = True` is set immediately upon `os.open(..., O_CREAT | O_EXCL)` success, before writing lock metadata.
   - An enforceable `1,500.0 s` (`25.0` min) hard wall-clock deadline (`SIGALRM` + stage boundary checks) prevents budget overruns.

---

## 2. `P1` & `P2` Scientific, Statistical & Documentary Clarifications

- **Exact 7,200-View Member Tracking (`P1`)**: `extract_and_load_confirm_201_300` tracks `seen_views[100, 72]` across ALL `7,200` target members (including all `2,400` skipped `cal` views) and rejects any duplicate skipped calibration view.
- **Strict Null-Schema Validation (`R49 P0-08`)**: `assert_all_finite_tree` now rejects `None` unless the path matches an explicit allowlist (`error`, `auth_receipt`, `sr_route`, `weight_file`, `d_retention` when `full_minus_static <= 1e-12`, `g2/g3/kappa3` when `u1 <= 1e-12`, and `M2/M3` when denominator invalid).
- **Statistical & Scope Qualifications (`P1`)**:
  - `M2` and `M3` explicitly report `valid_ge_95pct = (valid_boot_draws >= 19000)`.
  - Both backbones (`VGGT-L` and `DINOv2-B`) evaluate the **same `N = 100` physical objects** (`ALOI-BIFURC-CONFIRM`); therefore `E1` + `E2` constitute **paired cross-backbone replication on a shared object cohort**, not independent object samples. Paired sign-flip and object-swap permutation tests rely on within-object sign/label exchangeability under the null.
  - **Scope of "Nearly Identical 3-View Recognition"**: Holds strictly on **`DINOv2-B`** (DEV `Acc3 = 23.71%` vs `24.33%`, `u3 = 1.278` vs `1.253`), whereas on **`VGGT-DINOv2-L`**, `LearnedAttn_COIL` (`Acc3 = 18.25%`, `u3 = 1.209`) substantially exceeds `QualityGate_COIL` (`Acc3 = 5.75%`, `u3 = 0.285`) in 3-view recognition itself. All `R55–R56` claims will restrict the iso-`Acc3`/iso-`u3` interpretation strictly to `DINOv2-B` (or verify empirically on `ALOI-BIFURC-CONFIRM`)!
- **Exact State Counts & Net Charged Utility (`P2`)**:
  - `Full` has exactly **`289`** distinct reduced-likelihood ratio states at `H = 16` (correcting the earlier `2,931` typo; `Six` has `194,769`, `D` has `33`).
  - `Six` omits the explicit 3-packet joint count while retaining partial finite-sample discriminatory power (`TV_16 = 0.563393`).
  - Both `table_a_common_weight.csv` and `table_b_dev_midpoint.csv` now report BOTH break-even bit costs (`c_fb_1b_mnat`, `c_fb_6b_d_mnat`, `c_fb_9b_full_mnat`) AND explicit net charged utility at reference `c = 1.0 mnat/bit` (`net_u_full_minus_static_1b_c1`, `net_u_d_minus_static_6b_c1`, `net_u_full_minus_static_9b_c1`).
