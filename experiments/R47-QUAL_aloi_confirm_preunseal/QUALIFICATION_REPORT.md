# R47-QUAL — Executable Pre-Unseal Qualification Report (All 16 `R46-AUDIT` §25 Patches)

- **Experiment ID**: `R47-QUAL` (`experiments/R47-QUAL_aloi_confirm_preunseal/`)
- **GPU Budget Used**: **`0.0` GPU-min (`0.0000` GPU-h)** — 100% pure CPU executable qualification; cumulative rolling R1–R47 budget remains unchanged at **`179.2459 / 360.0` GPU-min (`2.9874 / 6.00` A800 GPU-h, `50.21%` remaining)**.
- **Holdout Isolation**: **`ALOI-CONFIRM` (`100` objects, `7,200` PNGs) remains 100% SEALED (`0` opens)** — during live isolated tests (`T09`–`T11`), `supervisor_r47_confirm.py` physically overmounted even real `ALOI_CONFIRM` and `rounds/R28/manifests/` with `ro,size=1m` `tmpfs` inside `unshare -m -n`!
- **Qualification Verdict (Pending Independent `xhigh` Sign-Off)**: **`12 / 12` SYNTHETIC FIXTURE TESTS PASSED** in `1,023.11 s` (`0.0` GPU-min); live Priority-4 end-to-end supervised run + standalone disk replay achieved **`max_err = 0.000e+00 <= 1.0e-12`** across `8` ledger artifacts, `53` S5 raw archives, `1,110` beta fits, `5/5` seeds 100.00% wire-byte-to-Gate-C replay, `3` decomposition rows, and `270` two-axis rows!

---

## 1. Exact 1-to-1 Closure Matrix for All 16 `R46-AUDIT` §25 Patches

| Patch | `R46-AUDIT` §25 Requirement | Implementing Artifact(s) & Bound Function / Section | Live Verification Evidence |
|---|---|---|---|
| **Patch 1** | Governing doc hierarchy + exact SHA-256s + prospective engineering amendments + R26 admin disclosures + exact-M1 | `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §1 (`a36c35d8...`); `run_r47_confirm.py` (`exact_m1_diagnostic`, `r26_administrative_disclosures`) | Exact SHA-256s bound for `R28_adversarial_review.md`, `R28_S2_amendment_codex.md`, `R28_audit_C1_codex.md`, `R46_audit_codex.md`, `R46-C1 AUDIT_AMENDMENT.md`, and all 8 code/bundle files |
| **Patch 2** | Confirmation-specific deny-by-default firewall (`open_audit_confirm.c/.so`), mount receipts, hashed parameter-only transport bundle, exact 7,200 single-read PNG checks | `open_audit_confirm.c` (`b76c08de...`) / `.so` (`7de294d9...`), `supervisor_r47_confirm.py` (`mount_receipt.txt`, `unshare -m -n`, `evaluate_supervisor_verdict`), `calib_transport_bundle.json` (`d6e2f651...`), `run_r47_confirm.py` | **T08** (12/12 watchdog/mount/custody faults), **T09** (live `EACCES`/overmount block on `ALOI_CALIB` manifest/dir, real `ALOI_CONFIRM`, and `../../../../` relative `..` traversal), **T10** (`mount_receipt_valid=True`, `0 blocked`, `0 CALIB`, exact PNG count) |
| **Patch 3** | Frozen optical/inference pipeline, `+24/+24` pad, `128×128` bicubic, L2/L3/M1 tuples, RNG keys, 64 parity pairs, model/config/proc digests, FP32/TF32 flags, `0_D` & `wrong_pose` asserts, `>=0.995` hard abort | `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §3; `run_r47_confirm.py` (`EXPECTED_DINO*_SHA256`, `PARITY_64_PAIRS`, `runtime_and_model_digests`, `0_D` & `wrong_pose` checks) | **T10** (verified `0_D` idempotence `<= 1e-13`, `|kappa3-1| <= 1e-10`, `wrong_pose > 1e-3`), **T11** (live injected `0.9949 < 0.995` parity triggered hard child abort -> `INVALID_OR_KILL_STOP`) |
| **Patch 4** | Complete 6-rx × 2-beta × 3-spacing factorial, outer `gamma` convention, complete beta diagnostics, R28 `int32` bootstrap SHA-256, exact rational `Acc1` | `confirm_core.py` (`exact_fractional_acc1_from_scores`, `build_r28_bootstrap_matrix`, `fit_beta_bounded_cpu`), `run_r47_confirm.py` (`confirm_betas.csv`, `1,110` rows) | **T01** (exact `Fraction(5,12)` tie & inclusive bounds), **T02** (`5b8c6692...` bootstrap SHA-256 exact), **T10** (`1,110` beta rows + L2 base & alt-pooling refits `<= 1e-12`) |
| **Patch 5** | Explicit `6007/36000` ref, exact count, `OUT_OF_REGIME_INCONCLUSIVE` blocks T1 & T2 and cannot bypass custody/execution failure | `confirm_core.py` (`check_optical_eligibility`, `evaluate_master_decision`); `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §4.2 | **T01** (`3307/36000`, `8707/36000` inclusive; `3306`, `8708` fail), **T04** (Priorities `1 > 2 > 3 > 4` verified) |
| **Patch 6** | Exact `P_E/P_O`, `H=4,8,16` enumeration (`330/6435/245157`), Six-Stat, CondShuffle `Q`, `D`, `Rep-5`, pooled vs per-seed 5/5, zero-gain & uncapped shuffle handling | `confirm_core.py` (`build_horizon_tables`, `exact_policy_rates`, `evaluate_track1_gate_a`); `run_r47_confirm.py` (`horizon_scaling` H4/H8/H16) | **T02** (`330/6435/245157` histograms, `194,769` Six states, `289` Full LR states, `33` D states), **T10** (replay `0.000e+00`) |
| **Patch 7** | Exact signed `K,T,R,A,B,R',A',B',J`, both controls, mandatory reversed CIs, `u1 > 1e-12` guard, L3/M1 finite + null CIs + `max_nonpos_u1_boot`, L2 missing denom -> Priority 2 | `confirm_core.py` (`evaluate_track1_gate_b`); `run_r47_confirm.py` (`confirm_decomp.csv`, `L2_NONPOS_U1_BOOT`) | **T04**, **T05**, **T10** (all 3 decomp rows + ordered & reversed CIs replayed to `0.000e+00`) |
| **Patch 8** | Matched FP32-decision INT8 fidelity + INT8-calibrated `F-S` + `784 B` CRC32 packets + `1,536`-bit RS(3,1) reconciliation + **100% wire-to-Gate-C replay across all 5 seeds** | `confirm_core.py` (`serialize_int8_packets_wire`, `decode_int8_packets_wire`, `evaluate_track1_gate_c_codec`), `run_r47_confirm.py`, `replay_r47_confirm.py` | **T07** (clean decode + 1-bit flip CRC32 rejection), **T10** (**`wire_to_gatec_5seeds=EXACT`**, `frame_u` & 576k `lambda_lat*` replayed directly from `.wire.bin` + `_meta.bin` + `gal_clean_fp64.npy` to `0.000e+00`), **T12a** (tampered wire byte caught!) |
| **Patch 9** | Total 7-branch Track 1 decision table covering every valid `(Gate A, Gate B, Gate C codec)` combination | `confirm_core.py` (`classify_track1_total`); `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §6 | **T03** (all `12 / 12` combinations verified unambiguously!) |
| **Patch 10** | Track 2 `60°`, frozen `FFCFFCC` matching transport bundle bit-for-bit, immutable `calibration_policy_freeze_receipt.json` before eval scoring, non-gating auxiliaries | `calib_transport_bundle.json` (`d6e2f651...`), `run_r47_confirm.py`, `replay_r47_confirm.py` | **T10** (transport bundle SHA & bool8 asserted; freeze receipt written pre-eval and independently replayed to `0.000e+00`) |
| **Patch 11** | ALL SIX strict switching-interval inequalities (`wL`, `wH`, `w=0.20` containment), slope `> 1e-12`, finite/non-collapsed/in-domain rules, no pair substitution | `confirm_core.py` (`compute_switching_roots`, `evaluate_track2_all_gates`); `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §7 | **T05** (nonpos slope, `K=0` collapsed interval, exact equality ties all rejected!) |
| **Patch 12** | P2 thresholds + P3 `Delta_Full_Static > 1e-12` guard, null ratio on invalid denom, paired unfiltered linear NI | `confirm_core.py` (`evaluate_track2_all_gates`); `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §7 | **T05** (`Delta <= 1e-12 -> D_over_Full=None, passed=False`), **T06** (tolerance-aware `110 > 101 > 011` tie resolution eliminates `2.78e-17` flip!) |
| **Patch 13** | 5-level precedence `evaluate_master_decision`, intentional nulls vs `find_unexpected_nonfinite`, formalized tolerances, descriptive-only secondaries | `confirm_core.py` (`evaluate_master_decision`, `find_unexpected_nonfinite`); `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §8 | **T04** (`P1 > P2 > P3 > P4`, Track-1/Track-2 anti-rescue, `PENDING_INDEPENDENT_AUDIT` cap), **T10** (`0` unexpected non-finites) |
| **Patch 14** | Prospective Engineering Amendment superseding `720 s` cap -> `S1–S5: 360/660/1180/1320/1500 s`, live stage-cap & 30 s shutdown margin enforcement, immutable attempt dir, post-exposure non-auto-retry, prospective `QUEUE.json` authorization | `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §9; `supervisor_r47_confirm.py` (`STAGE_CAPS_S`, `SHUTDOWN_MARGIN_S`, `STAGE_*_COMPLETED` receipts); `QUEUE.json` (`R48-C1`) | **T08** (`stage_cap_breach=True` & `vram_breach=True` -> `INVALID_OR_KILL_STOP`), **T10** (immutable attempt dir + `STAGE_S1..S4_COMPLETED` receipts recorded!) |
| **Patch 15** | Lossless S5 raw archive (`53` files: `gal_clean_fp64.npy`, `45` base + `5` INT8 raw scores, bootstrap, 576k traces + `15` wire/meta files), standalone CLI `replay_r47_confirm.py <= 1e-12`, non-self-embedding SHA-256 ledger | `run_r47_confirm.py`, `replay_r47_confirm.py` (`10b9bd4a...`), `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` §10 | **T10** (`STANDALONE_REPLAY_PASS: max_err=0.000e+00 <= 1.0e-12 | ledger=8 | raw_files=53 | beta_rows=1110 | wire_to_gatec_5seeds=EXACT | twoaxis_rows=270`), **T12** (wire bit-flip, deleted CSV, forged-ledger `1e-11` float drift all rejected!) |
| **Patch 16** | Executable synthetic-fixture qualification exercising every fault class, boundary condition, firewall block, and replay check before any unsealing | `test_r47_synthetic_fixtures.py` (`f4452a27...`), `synthetic_qualification_results.json` | **`12 / 12` PASSED in `1,023.11 s` (`0.0` GPU-min, `ALOI-CONFIRM` 100% sealed!)** |

---

## 2. Live Synthetic Qualification Summary (`synthetic_qualification_results.json`)

| Test | Description | Result | Key Observed Evidence |
|---|---|---|---|
| **T01** | Exact Rational Optical Eligibility & Fractional Ties | **PASS** | Inclusive `[3307/36000, 8707/36000]` accept; `3306`/`8708` reject; exact `Fraction(5,12)` tie |
| **T02** | `H=4/8/16` Enumeration & R28 Bootstrap SHA-256 | **PASS** | `330 / 6,435 / 245,157` histograms; `194,769` Six states; `5b8c6692...` exact |
| **T03** | Total 7-Branch Track 1 Decision Table | **PASS** | All `12 / 12` `(Gate A × Gate B × Gate C)` combinations uniquely mapped |
| **T04** | Master Precedence & Anti-Rescue | **PASS** | `P1 > P2 > P3 > P4` & cross-track non-rescue strictly enforced |
| **T05** | Track 2 Equality, Collapsed & Denominator Guards | **PASS** | Nonpos slope, `K=0` collapse, `Delta <= 1e-12`, exact `0.0` CI ties rejected |
| **T06** | Tolerance-Aware Pair Tie Resolution | **PASS** | Eliminated `2.78e-17` reduction-order flip via `110 > 101 > 011` tie priority |
| **T07** | INT8 Framed Wire Round-Trip & CRC32 Corruption | **PASS** | `12 × 784 B` exact decode; 1-bit payload flip caught by CRC32 |
| **T08** | Supervisor Watchdog Fault Injection | **PASS** | All `12 / 12` monitor/stage/mount/custody faults -> `INVALID_OR_KILL_STOP` |
| **T09** | LIVE `unshare -m -n` + `open_audit_confirm.so` Firewall | **PASS** | Blocked `ALOI_CALIB` manifest/dir, real `ALOI_CONFIRM`, and `..` relative traversal (`EACCES`/overmount) -> `INVALID_OR_KILL_STOP` |
| **T10** | LIVE End-to-End Supervised Pipeline (Priority-4) + Wire-to-Gate-C Replay | **PASS** | Completed in `947.6 s`; `max_err = 0.000e+00 <= 1e-12`, `ledger = 8`, `raw_files = 53`, `beta_rows = 1,110`, `wire_to_gatec_5seeds = EXACT`, `twoaxis_rows = 270`, `mount_receipt_valid = True`, `0` blocked/CALIB |
| **T11** | LIVE Dual-Ref Parity Hard Abort Gate | **PASS** | Injected `0.9949 < 0.995` triggered hard child abort -> `INVALID_OR_KILL_STOP` |
| **T12** | Standalone Replay Tamper & Incomplete-Export Rejection | **PASS** | Wire bit-flip (`T12a`), deleted CSV (`T12b`), and forged-ledger `1e-11` float drift (`T12c`) all caught & rejected |

---

## 3. Exact Production Launch Command (LOCKED — Execute ONLY After Independent `xhigh` `R47-QUAL-AUDIT` Issues Explicit `GO`!)

```bash
R48_CONFIRM_AUTHORIZED_AFTER_XHIGH_GO=YES_CONFIRMED_GO \
<PY_RUNTIME>/envs/frozen_visual_py310/bin/python -B \
  experiments/R47-QUAL_aloi_confirm_preunseal/supervisor_r47_confirm.py \
  --out-root experiments/R48-C1_aloi_confirm_oneshot \
  --raw-root <PRIVATE_CACHE>/r48_c1_confirm_raw_s5 \
  --gpu-index <IDLE_GPU_IDX> \
  --expected-png-count 7200
```

All files in `experiments/R47-QUAL_aloi_confirm_preunseal/` are bound by the external non-self-embedding `sha256_ledger.json`.
