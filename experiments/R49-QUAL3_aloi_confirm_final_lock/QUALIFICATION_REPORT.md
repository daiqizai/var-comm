# `R49-QUAL3` Final Architectural Closure & Pre-Unseal Qualification Report (`P0-01` – `P0-19` Closed)

- **Package Directory**: `experiments/R49-QUAL3_aloi_confirm_final_lock/` (ZERO `__pycache__`!)
- **Governing Lock v4**: [`PREREGISTRATION_R49_ALOI_CONFIRM_v4.md`](PREREGISTRATION_R49_ALOI_CONFIRM_v4.md) (`SHA-256: 75b282cae2b4905c9862fea2a88b21dd7ab75340ee7880d02533ba6076662059`)
- **Prior Audited Packages Preserved 100% Unmodified**:
  - `R47-QUAL` ledger: `ea048474158d8901c0bb013aef161815fac5fb9b31b3631fbcf3e9238ad6d3fd` (intact)
  - `R48-QUAL2` ledger: `652a98c9ffffdac7db3e8851bde6f8a9a0849da1d3b3f324e10c88c7234c704d` (intact)
- **Holdout Isolation Status**: **`ALOI-CONFIRM` (`100` physical objects, `7,200` PNGs) remains 100% SEALED (`0` opens, `0 / 1` confirmation attempts consumed)**.
- **Qualification Cost**: **`0.0` GPU-min** (`CUDA_VISIBLE_DEVICES=""`, `1,677.99 s` total suite CPU wall; T09 supervised attempt **`702.59 s`**, separate external full-tree replay **`84.76 s`**, reported separately per P2 advisory!).
- **Retained Complete T09 Archive (69 raw+wire files + all custody receipts preserved intact on disk)**: `.semcom_lead_cache/r49_qual3_retained_receipts/20261229T144230Z-pid3380824/` (`t09_raw_archive_retained: true`, `FINAL_ADJUDICATION.json` SHA-256 `42424cbdc8a02e5a7c1b43a030cd24cdfbb2caca2cdef7c6cf8e2cf0ea1ea2e4`, `sha256_ledger.json` SHA-256 `a0d4ddaa176cf14088b8e297d68fbbaacdfd444f9fc5d5426e5b642daa43e23e`).
- **Rolling 6.00 GPU-h Quota**: `179.696 / 360.0` GPU-min used (`2.9949 / 6.00` A800 GPU-h; **`180.304` GPU-min remaining**; post-confirm `>= 155.304` GPU-min).

---

## 1. Complete Closure Matrix (`P0-01` – `P0-19` & `P1/P2` Advisories from `R48_qual2_audit_codex.md`)

| Item | Status in R48 | Architectural Closure in `R49-QUAL3` | Live Verified Evidence |
|---|---|---|---|
| `P0-01, P0-02, P0-05, P0-11` | Prior PASS | Preserved intact (canonical paths, HF runtime allowlist, real 64-img clean gallery parity + FP32 param check, direct complementary-mask slopes) | T02, T05, T09 PASS |
| **`P0-03`** | FAIL_BLOCKER | `open_audit_confirm_v3.c/.so`: fail-closed constructor `abort()` on missing/invalid audit FD, exact `(flags & O_TMPFILE) == O_TMPFILE` (RO `O_DIRECTORY` succeeds!), kernel-faithful `realpath()` before policy + executing syscall on verified canonical path, sibling `supervisor_custody/` hidden via `ro tmpfs` & outside child allowlist, exact-set `verify_open_audit_log()` rejecting forged PNGs, extra non-PNGs & duplicates even on early exec fail | **T02 PASS** (missing/bad FD `-6`, RO opendir OK, 11/11 blocks + `[TRUNCATED]`, exact-set verifier passed); **T09 PASS** (`0` blocked/unexpected, `8/8` exact PNGs) |
| **`P0-04`** | FAIL_BLOCKER | PRE-EXEC mount verification barrier BEFORE `LD_PRELOAD`/`exec`, enclosing `code_dir` bound RO strictly BEFORE nested `transport_bundle`, structural `mountinfo` parser enforcing `"ro" in m_opts` & nested `parent_id == mount_id` hierarchy, single-read `manifest_bytes` buffer & distinct `(st_dev, st_ino)` physical inode verification | **T09 PASS** (`PREEXEC_MOUNTS_VERIFIED` seq 2 before S1; `mount_receipt_valid: true, mount_errs: []`) |
| **`P0-06`** | FAIL_BLOCKER | Eliminated dual-solver drift permanently: SINGLE canonical CPU NumPy `fit_beta_bounded_brentq_cpu` (16-worker parallel in Phase A) executed identically in BOTH runner AND replayer | **T06 PASS**: ALL 4 auditor Brent counterexamples (`h=73,74,100 @ b*=70`, `h=73 @ b*=99.999999999`) exact **`0.000e+00`** drift & identical status |
| **`P0-07`** | FAIL_BLOCKER | Exact arbitrary-precision Python integer enumeration & `Fraction` cross-multiplication for `Full`, `Six` (`2,931` exact reduced buckets), `D`, `Q`, and `Rep-5(D)` (`Fraction(181, 3125)`) | **T03 PASS**: ZERO tie error on `D [-1,1]`, `D [-1,3]`, `D [-9,1]`, `Six [-9,1]`, and `Full [-1,33]`! |
| **`P0-08`** | FAIL_BLOCKER | `evaluate_track1_gate_a` propagates `max_seed_nonpos_u1_boot`; `0_D` `u1` division guarded; path-aware `find_unexpected_nonfinite` distinguishes valid auxiliary `L3/M1` invalid-denom nulls from primary `L2` failures | **T04 & T06 PASS**: per-seed negative `u1` boot draw propagated (`valid_denom=False`); aux M1 null pass; L2 null & object array fail |
| **`P0-09`** | FAIL_BLOCKER | `verify_all_24000_bursts_wire_schedule` verifies ALL **`24,000` bursts** (`576,000` slots, `552,000` frames, `72,000` flush pkts, `0` mismatches) from persisted wire bytes; replayer reconstructs BOTH `feature_avg` AND `common_pose` INT8 scores from wire bytes across all 5 seeds | **T07 & T09 PASS**: `24,000` bursts verified (`0` mismatches), 8/8 packet corruptions caught, INT8 FA+CP wire-to-score `0.000e+00` |
| **`P0-10`** | FAIL_BLOCKER | Moved `PARITY_64_DEGRADED_PAIRS` (`v ∈ {2,20,38,56}`) strictly into **Phase B AFTER** `CAL_POLICY_FREEZE_ATTESTED`; synthetic eval embeddings not even generated until Phase B; wrote `confirm_betas.csv` (`1,110` rows) AND complete freeze receipt (pooled, per-seed, H4/8/16, codec, Six bucket SHAs) atomically exact `0o444`; child validates exact `.cal_freeze_ack` digests; replayer verifies full tree + supervisor chain ordering | **T09 PASS**: `PREEXEC_MOUNTS < S1 < CAL_FREEZE(0o444) < S2 < S3 < S4`, full-tree freeze equality `0.000e+00` |
| **`P0-12`** | FAIL_BLOCKER | Supervisor adjudicates directly from **`supervisor_custody/replayed_scientific_objects.json`**; full-tree `assert_tree_equal` checks 100% of `provisional_scientific_results.json` (incl. `gates.gate_b.L2.classification`); in-process VRAM breach exits `RC_RESOURCE_FAIL = 11 -> Priority 1`; contextual path-aware null validator | **T04, T08, T10 PASS**: `RC=11` VRAM -> Priority 1; tampered `gates.gate_b.L2.classification` caught & rejected! |
| **`P0-13`** | FAIL_BLOCKER | `BOOT_T0` clock started BEFORE imports; global `try..finally` wraps entire lifecycle (guaranteed `FINAL_ADJUDICATION` & `compute_charge_receipt` on every exit); post-exit final stage check + mandatory `S1..S4` presence on `rc==0`; bounded replay timeout (`max(5, wall_cap - el - 10)`) | **T08 & T09 PASS**: live S1 kill, missing S4 reject, `S1..S4` all verified in 9-entry chain |
| **`P0-14`** | FAIL_BLOCKER | Explicit `AuthorizationError` (zero `assert`), bound `R49_qual3_audit_codex.md` (`Binding verdict — GO` check), live `QUEUE.json` `authorized_go`, exclusive A800 GPU UUID (`0` foreign PIDs, `>= 24 GiB`), **fixed global lock `.semcom_lead_cache/.r49_c1_global_oneshot_consumed.lock`**, `R49_SUPERVISOR_TOKEN`, tightened `S4=1,240 s` + measured **`84.76 s`** replay (`+175 s` worst-case headroom inside `1,500 s`) | **T08 & T09 PASS**: all prod overrides rejected `rc=2`; measured `84.76 s` replay fits cleanly inside `1,500 s` |
| **`P0-15`** | FAIL_BLOCKER | Exhaustive `assert_tree_equal` on 100% of freeze receipt, `g2/g3` (36 rows), `provisional_scientific_results.json`, all `3` decomp + `270` twoaxis CSV rows, `1,110` betas, `54` raw + `15` wire files, complete `supervisor_receipts.jsonl` hash chain, exact `18`-file ledger key set & mandatory `FINAL_ADJUDICATION.json`; complete T09 raw archive retained on disk | **T09 & T10 PASS**: **`max_err = 0.000e+00`** across 100% of fields; 6/6 hostile tamper attacks rejected |
| **`P0-16`** | FAIL_BLOCKER | `test_r49_qual3.py` checks exact 100 assigned rank IDs, exact 12/12 Track 1 strings, all 4 Brent fixtures, all 3 tie fixtures, 24k bursts, live S1/VRAM/parity/NaN/6-tamper checks, non-destructive timestamped retention, retains full 69-file T09 raw archive, zero protected-path resolution | **`ALL_10_OF_10_R49_QUAL3_TESTS_PASSED`** (`synthetic_qualification_results.json`) |
| **`P0-17`** | NEW BLOCKER | Restored historical R28 incremental `g2=(u2-u1)/u1, g3=(u3-u2)/u1, kappa3=1-2*g2+g3` in shared `compute_r28_g2_g3_k3` and verified all 36 rows in full-tree replay | **T01, T09 & T10 PASS**: exact R28 formula verified; tampered `g2` caught & rejected! |
| **`P0-18`** | NEW BLOCKER | Programmatically hashed ALL 9 governing docs + 8 executables directly from disk (`len == 64` asserted) into `PREREGISTRATION_R49_ALOI_CONFIRM_v4.md` | 100% exact 64-hex digests verified from disk |
| **`P0-19`** | NEW BLOCKER | Removed all module-level protected-path resolution; lazy `get_production_paths()` invoked ONLY after authorization passes in production mode; synthetic mode never touches/references protected paths | Verified cleanly across `supervisor_r49_confirm.py` & `test_r49_qual3.py` |
| `P1 / P2` | Advisories | Python `-I -B` + zero `__pycache__`; non-chained `select_cal_opt_pair_deterministic`; separate reporting of T09 supervised (`702.59 s`) vs external replay (`84.76 s`) wall times | **T05 & T09 PASS** |

---

## 2. Executable Qualification Summary (`10 / 10 PASS`, `0.0` GPU-min)

| Test | Scope | Result | Measured Evidence |
|---|---|---|---|
| `T01` | Exact Rational Gate, 100 Rank IDs & Restored R28 `g2/g3` | **PASS** | Boundaries, `5/12` tie, exact 100/100 rank IDs, 7,200 rel paths & R28 incremental `g2/g3` |
| `T02` | Live HF Imports + v3 Firewall (Fail-Closed FD, RO opendir, Exact-Set) | **PASS** | Missing/bad FD aborted (`-6`); HF + RO opendir OK; 11/11 blocks + `[TRUNCATED]` + exact-set verifier |
| `T03` | Exact Integer `H=4/8/16` & ALL Auditor Exact-Tie Counterexamples | **PASS** | Zero tie error on `D [-1,1]/[-1,3]/[-9,1]`, `Six [-9,1]`, `Full [-1,33]`; boot & trace SHAs exact |
| `T04` | Exact 12/12 Track 1 Strings, Gate C Margin & Path-Aware Nonfinite | **PASS** | All 12 exact verdict strings, `-0.005+STRICT_TOL`, L2/object-array reject & aux M1 null pass |
| `T05` | `P0-11` Slope Boundaries & Non-Chained Pair-Tie Selection | **PASS** | All slope/collapsed/domain boundaries rejected; non-chained `110>101>011` exact |
| `T06` | Single-Solver `brentq` (4 Auditor Fixtures = `0.0`) & Per-Seed Denom | **PASS** | All 4 auditor `brentq` fixtures `0.000e+00` + identical status; NaN/Inf & per-seed boot denom propagated |
| `T07` | ALL `24,000`-Burst Wire Schedule, `RS(3,1)` & 8 Packet Corruptions | **PASS** | `24,000` bursts (`576k` slots, `72k` flush, `0` mismatches), RS `18,432 b` & 8/8 corruptions caught |
| `T08` | Live Watchdog S1 Kill, `RC=11` VRAM->P1, Missing-Stage & Prod Guards | **PASS** | Live S1 kill & `RC=11` VRAM -> Priority 1 with `compute_charge_receipt`; missing S4 & all prod overrides rejected |
| `T09` | Live Relative-Path Priority-4 + Full-Tree Replay | **PASS** | Supervised=`702.59 s`, ExtReplay=`84.76 s`; **`max_err=0.000e+00`** (`54` raw, `1,110` betas, `24,000` bursts, `36` g2/g3, `270` twoaxis, 9-entry chain) |
| `T10` | Live Priority-2 Parity/NaN Aborts & 6 Hostile Full-Tree Tampers | **PASS** | Parity & NaN -> Priority 2; wire flip, missing FINAL, `w_hi 1e-11`, Gate B classification, `g2` & supervisor chain tamper all caught |

### Direct Read-Only Auditor Verification Command on Retained T09 Archive
```bash
CUDA_VISIBLE_DEVICES="" <FROZEN_PY310> -I -B experiments/R49-QUAL3_aloi_confirm_final_lock/replay_r49_confirm.py \
  --attempt-dir .semcom_lead_cache/r49_qual3_retained_receipts/20261229T144230Z-pid3380824/rel_out_t09/R49-SYNTH-20261229T144333Z-pid3384932 \
  --raw-dir .semcom_lead_cache/r49_qual3_retained_receipts/20261229T144230Z-pid3380824/rel_raw_t09/R49-SYNTH-20261229T144333Z-pid3384932
```
