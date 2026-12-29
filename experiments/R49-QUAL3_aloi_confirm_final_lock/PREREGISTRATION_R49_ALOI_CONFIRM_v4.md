# PREREGISTRATION LOCK v4 — Round 49 (`R49-C1`): One-Shot Irreversible External Confirmation on `ALOI-CONFIRM` (`N = 100` Sealed Physical Objects)

- **Document Status**: **`FROZEN_PRE_UNSEAL_SPECIFICATION_v4`** — **NOT YET EXECUTED**. `ALOI-CONFIRM` (`100` physical objects, `7,200` PNGs) remains **100% SEALED** (`0` opens, `0 / 1` confirmation attempts consumed). Production execution is hard-locked inside `supervisor_r49_confirm.py` via explicit non-`assert` `verify_production_authorization()` (requiring bound independent `R49_qual3_audit_codex.md` containing unambiguous `Binding verdict — GO`, matching `sha256_ledger.json` & `PREREGISTRATION_R49_ALOI_CONFIRM_v4.md` digests, live `QUEUE.json` `R49-C1` status `authorized_go`, rolling quota `>= 25.0` GPU-min, exclusive idle A800 GPU UUID with `0` foreign compute PIDs & `>= 24 GiB` free, and fixed experiment-wide atomic `O_CREAT|O_EXCL` mode-`0444` lock `.semcom_lead_cache/.r49_c1_global_oneshot_consumed.lock`).
- **Supersession Notice**: Completely supersedes denied `R46` draft (`96bf0aa1...`), denied `R47-QUAL` v2 (`a36c35d8...`, ledger `ea048474...` preserved unmodified), and denied `R48-QUAL2` v3 (`751c0c6a...`, ledger `652a98c9...` preserved unmodified). Preserves **100% of all registered R28/R46 scientific hypotheses, incremental `g2/g3` definitions, thresholds, tolerances, and verdict branches unchanged** while architecturally closing **ALL 19 P0 items (`P0-01` – `P0-19`) and P1/P2 advisories** from `R48_qual2_audit_codex.md`.

---

## 1. Hierarchy of Governing Documents & Programmatically Verified Digests (`P0-18` Closed)

Every SHA-256 below was computed directly from disk at generation time (`len == 64` verified; zero manual transcription):

| Tier | Governing Document / Artifact | Role in R49-C1 | Exact SHA-256 |
|---|---|---|---|
| **Tier 1 (Foundational Science)** | `rounds/R28/reviews/R28_adversarial_review.md` | Original R28-C1 Track 1 scientific hypotheses, 6-rx × 2-beta × 3-spacing factorial, incremental g2/g3, Gate A/B/C criteria, R26 administrative restrictions & exact-M1 diagnostic | `a94d92744abc02d55cb37e27ee564b8dc69c95b5266ad9ec9cc85e54eb85c949` |
| **Tier 1A (Operating-Point Lock)** | `rounds/R28/reviews/R28_S2_amendment_codex.md` | Binding S2/S3 optical eligibility amendment (a_ref=6007/36000, inclusive [3307/36000, 8707/36000], |a_confirm - a_calib| <= 0.10) | `0430bcf1b14b3229617ae27fc5458920e25451e21d17977334aab347150f0600` |
| **Tier 2 (Forensic Remediation)** | `rounds/R28/reviews/R28_audit_C1_codex.md` | R28 P0 defect remediation & historical aloi_confirm_manifest.json SHA-256 provenance (a63f0426..., line 42) | `cd464ff56589ceb203736968d737eb21ee7d35befee172eee319b2b1739dc463` |
| **Tier 2A (CALIB Lock & 16 Patches)** | `rounds/R46/reviews/R46_audit_codex.md` | Audited ALOI-CALIB remediation (PASS_WITH_AMENDMENTS) and all 16 pre-unseal patches (§25) | `5ae030946d638814225bd800a7e11256831f146e445ddee2a25a2d5b122856f0` |
| **Tier 3 (CALIB Amendments)** | `experiments/R46-C1_aloi_calib_remediation_lock/AUDIT_AMENDMENT.md` | Attributed closure of all 9 R46-C1 precision/scope items | `2b33685cb07604205f2fcab88ecfe731a0671bd205af2e94345c65421d6c4ec8` |
| **Tier 3A (R47 NO-GO Audit)** | `rounds/R47/reviews/R47_qual_audit_codex.md` | First xhigh pre-unseal audit NO-GO (3 PASS / 13 BLOCKER; P0-01..P0-16) | `c76e179e42c69c9ef669e4114d0a6464ef9ac63f4bbab81bf64f7814608b5bb2` |
| **Tier 3B (R47 Amendment)** | `experiments/R47-QUAL_aloi_confirm_preunseal/AUDIT_AMENDMENT.md` | Preservation of audited R47-QUAL ledger ea048474... unmodified | `6a2f4da3560ad623b9f4e330becde50da8a5c6906567fbd2369d5b751e8e6641` |
| **Tier 3C (R48 NO-GO Audit)** | `rounds/R48/reviews/R48_qual2_audit_codex.md` | Second xhigh pre-unseal audit NO-GO (4 PASS / 12 BLOCKER + 3 NEW P0-17..P0-19; 69/69 synthetic raw exact hashes) | `455810c7da3cdacb5aa2baa618baec03ad38d782bafa78bc53e2bab34ca08dc8` |
| **Tier 3D (R48 Amendment)** | `experiments/R48-QUAL2_aloi_confirm_remediation/AUDIT_AMENDMENT.md` | Preservation of audited R48-QUAL2 ledger 652a98c9... unmodified & 6 architectural simplifications | `9de8f4367f806b2f2eaf9cabc9d759375fe0f2c69b438022c1ddc49224926335` |
| **Tier 4 (This Lock v4 + Bound Code)** | `PREREGISTRATION_R49_ALOI_CONFIRM_v4.md` + `experiments/R49-QUAL3_aloi_confirm_final_lock/` | Binding two-track specification, conservative FP32 engineering amendment (Section 9) & hardened v3 custody/runner/replayer binaries | Bound in `experiments/R49-QUAL3_aloi_confirm_final_lock/sha256_ledger.json` |

### 1.1 Bound Executable Artifacts (Verified Live on Disk by `supervisor_r49_confirm.py` Before Launch)
| Artifact (`experiments/R49-QUAL3_aloi_confirm_final_lock/...`) | Exact SHA-256 |
|---|---|
| `open_audit_confirm_v3.c` | `41927df2a8f74a7737500b4e32be8feaafc08d0e90191db94d33a618891d9fc7` |
| `open_audit_confirm_v3.so` | `4daed4dc93552ac4dac403eb263233c7f5408fe03d87b9f66e88cd5195da8309` |
| `calib_transport_bundle.json` | `d6e2f65195ad30d46e2ec28dd0f50b00a44fac48430406d10af7ca977175c3dc` |
| `confirm_core_v3.py` | `fd3e4d2843a91b5a4cbc930105a64cb01ca399c93adc5406294563483c5163ae` |
| `supervisor_r49_confirm.py` | `a20a1f77d976a5bce9c1de45b22f0a64925cd5b0a84fe562cbecde6e1d784b1e` |
| `run_r49_confirm.py` | `7298cf91fe2657a6a2b98835e0700edfdafd336187d9b7e8bb27b4ea9c70bd33` |
| `replay_r49_confirm.py` | `c3c8a4a4f927f8f103a13a0694b9d0b3b50e276e8c6ef19ff2b9e7b2fd635bfd` |
| `test_r49_qual3.py` | `ff74d9f5991f1fdb21649da6470cc0c57cf8b9c69f075515f3f17a9c8ff9db99` |

### 1.2 Explicitly Preserved Scientific Definitions, R26 Restrictions & Non-Rescue Rule (`P0-17` Closed)
1. **Registered Historical R28 Incremental `g2, g3` Normalization (`P0-17`)**: Restored verbatim to `experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py:711–719` inside shared `confirm_core_v3.py::compute_r28_g2_g3_k3`:
   $$u_1 = \tfrac{1}{3}(u_{001}+u_{010}+u_{100}),\quad u_2 = \tfrac{1}{3}(u_{011}+u_{101}+u_{110}),\quad u_3 = u_{111},\quad g_2 = \frac{u_2 - u_1}{u_1},\quad g_3 = \frac{u_3 - u_2}{u_1},\quad \kappa_3 = 1 - 2g_2 + g_3.$$
   Verified across all `36` configurations in both `run_r49_confirm.py` and full-tree `replay_r49_confirm.py`.
2. **Cooperative `RS(3,1)` Restriction (P1-2 & P0-09)**: Strictly `ANALYTICAL_UPPER_BOUND_ONLY` excluding inter-camera payload exchange, synchronization, and latency; `768 dims × 2 bits = 1,536 bits/view × 3 views = 4,608 payload bits/block + 1,536 explicit zero-pad bits/block = 6,144 wire bits/block × 3 transmitted blocks = 18,432 total wire bits` (`13,824` payload + `4,608` zero-pad).
3. **Historical R25 Probe Disclosure (P2-2)**: R25's `83.83%` L1 probe receipt remains unavailable; R26's `84.54%` is a separately charged replacement measurement (`0.71 pp` discrepancy). Emitted verbatim in `provisional_summary.json`.
4. **Exact-M1 Zero-Tuning Diagnostic**: Full `M1` (`blur_sigma=2.00, cutout=48, noise_sigma=0.25`) Gate A and Gate B results exported in `provisional_scientific_results.json["exact_m1_diagnostic"]` and verified in full-tree replay.
5. **Non-Rescue Principle**: Track 1 and Track 2 are evaluated independently after Priority-1 custody/resource, Priority-2 execution/replay integrity, and Priority-3 optical eligibility. Neither track may rescue the other, and interleaver engineering cannot rescue a failed Gate A, Gate B, or Track 2 primary gate.

---

## 2. True Default-Deny Custody, Sibling Supervisor Isolation & Pre-Exec Mount Verification (`P0-01` – `P0-04`, `P0-19`)

1. **Zero Pre-Authorization Protected Path Resolution (`P0-19`)**: Module initialization NEVER evaluates `os.path.realpath()` on protected production paths. Protected paths live exclusively inside `supervisor_r49_confirm.py::get_production_paths()`, invoked ONLY in production mode AFTER `verify_production_authorization()` succeeds.
2. **Sibling `supervisor_custody/` Outside Child RW Grant (`P0-03`)**: Each immutable attempt directory splits into `<attempt>/child_artifacts/` (child's ONLY writable `R49_ALLOW_OUT_DIR`) and sibling `<attempt>/supervisor_custody/` (containing `supervisor_receipts.jsonl`, `mount_receipt.txt`, `external_open_audit.log`, `external_device_monitor.jsonl`, `child_stdout.log`, `child_stderr.log`, `replay_verification_receipt.json`, `replayed_scientific_objects.json`, `FINAL_ADJUDICATION.json`, `compute_charge_receipt.json`, `sha256_ledger.json`). Inside `unshare -m -n`, `supervisor_custody/` is physically overmounted with an empty `ro tmpfs` AND excluded from `open_audit_confirm_v3.so`'s allowlist.
3. **Hardened v3 Interposer (`open_audit_confirm_v3.c/.so`, `P0-02` & `P0-03`)**:
   - Compiled with `-O2 -Wall -Wextra -Werror`. Constructor (`__attribute__((constructor))`) immediately `abort()`s if `R49_OPEN_AUDIT_FD` is missing, non-numeric, negative, or invalid (`fcntl(fd, F_GETFD) < 0`); write error on audit FD immediately `abort()`s.
   - Exact Linux `O_TMPFILE` flag check `((flags & O_TMPFILE) == O_TMPFILE)` avoids colliding with `O_DIRECTORY` (`65536`), so legitimate RO directory reads succeed while RO writes return `EACCES`.
   - Filesystem-faithful canonicalization: resolves existing targets directly via `realpath()` BEFORE policy check (never collapsing `..` lexically before symlink resolution!), walks to nearest existing ancestor via `realpath()` for `O_CREAT` targets while rejecting `..` in the non-existent tail, and executes the real syscall on the verified canonical path.
   - True default-deny allowlist covering ONLY OS RO prefixes, 3 frozen runtime RO roots (`RT_ENVS`, `RT_ASSETS`, `RT_OVERLAY`), 5 RO experiment inputs, child's `child_artifacts/`, `raw_export`, and attempt-scoped `tmp_dir` (with `TMPDIR/HOME/XDG_CACHE_HOME/CUDA_CACHE_PATH/TORCH_HOME/HF_HOME` redirected inside `tmp_dir`).
   - Exact-set `verify_open_audit_log()` authenticates EVERY opened path under `confirm_dir` against the exact `7,200` canonical `ALOI_CONFIRM/{oid:04d}/{oid:04d}_r{5*vi:03d}.png` set, rejects any extra non-PNG under `confirm_dir`, and rejects duplicate PNG reads even on early execution failure (`RC_EXEC_FAIL`).
4. **Pre-Exec Mount Verification & Nested Hierarchy (`P0-04`)**:
   - Inside `unshare -m -n`, enclosing `code_dir` is bind-mounted `ro` STRICTLY BEFORE nested `transport_bundle` (and `rounds/R28/manifests` is overmounted `ro tmpfs` with ONLY `aloi_confirm_manifest.json` bound `ro` inside it).
   - Before enabling `LD_PRELOAD` or `exec`ing `run_r49_confirm.py`, the mount script exports `/proc/self/mountinfo` and blocks for `.mounts_verified_ack`. Supervisor copies it to `supervisor_custody/mount_receipt.txt`, enforces `"ro" in m_opts` (mount option itself!) on EVERY required `tmpfs` and ALL 5 RO binds plus exact nested `parent_id == mount_id` hierarchy (`transport_bundle -> code_dir`, `manifest -> man_dir`), logs `PREEXEC_MOUNTS_VERIFIED`, and only then releases `.mounts_verified_ack` (otherwise `SIGKILL`s child before a single Python instruction runs!).
5. **Single-Read Manifest & Physical Inode Uniqueness (`P0-04`)**: `run_r49_confirm.py` verifies `R49_SUPERVISOR_TOKEN`, reads `aloi_confirm_manifest.json` ONCE into `manifest_bytes`, hashes (`a63f04267abe5a1a099b292a9607e0c119c05d22983d8b659a11741a6edc512a`) and parses the exact same buffer, verifies ranks `101..200`, `class_idx`, `object_id_str`, strict `angle_deg == 5 * view_idx`, canonical filename, `PNG 192×144 RGB`, exact bytes & per-file SHA-256, AND `7,200` distinct physical `(st_dev, st_ino)` pairs on the single read FD. Python runs with `-I -B` (isolated mode + zero bytecode writes; zero `__pycache__` in package).

---

## 3. Frozen Optical, Preprocessing, True Two-Phase Freeze & Parity (`P0-05`, `P0-10`)

- **Checkpoints & Pure FP32**: `model.safetensors = 7a6f7b3b...`, `config.json = 6af60aa7...`, `preprocessor_config.json = 14e780d8...`; `allow_tf32 = False`, `highest` FP32 matmul, explicit `all(p.dtype == torch.float32 for p in dino.parameters())`, runtime module SHA-256s recorded.
- **Geometry & Partition**: `+24/+24` black pad `192×144 -> 192×192` -> `PIL.BICUBIC` `128×128`; disjoint `24/24/24` split (`0::3` clean gallery, `1::3` cal, `2::3` eval).
- **Strict Two-Phase Execution (`P0-10` Permanently Closed)**:
  - **Phase A (`S1` – `S2`)**: Extracts/scores ONLY `gal (0::3)` (live canonical `HF-FP32` + ACTUAL measured 64-image clean-gallery parity in `clean_gallery_parity_64.json`, zero fabricated unity!) and `cal (1::3)`. **`eval (2::3)` images undergo ZERO extraction or scoring in Phase A** (and in synthetic mode, eval embeddings are NOT even generated until Phase B!). Writes BOTH `confirm_betas.csv` (`1,110` rows) AND complete `calibration_policy_freeze_receipt.json` (pooled, per-seed, horizon `H=4/8/16`, Track 1, Track 2, Gate C FP32 & INT8 rates + full decision bitmaps + `Six` exact bucket SHA-256s + `confirm_betas_csv_sha256`) atomically (`O_CREAT|O_EXCL`, exact mode `0o444`). Supervisor verifies exact `st_mode == 0o444` and both digests, logs `CAL_POLICY_FREEZE_ATTESTED`, and returns both digests in `.cal_freeze_ack`; child validates exact digest match before entering Phase B!
  - **Phase B (`S3` – `S4`)**: Runs `PARITY_64_DEGRADED_PAIRS` (`v ∈ {2, 20, 38, 56}`, `L2/L3/M1/M1_r32` vs BOTH `HF-PIL-uint8` & `HF-Cont-FP32`; hard Priority-2 abort `RC_EXEC_FAIL = 10` if `< 0.995`) STRICTLY AFTER freeze attestation, then extracts/scores `eval (2::3)`!

---

## 4. Single Canonical `brentq` Solver, Exact-Integer Channel Policies & All-24k Wire Schedule (`P0-06` – `P0-09`)

1. **Single Canonical Beta Solver (`P0-06`)**: BOTH `run_r49_confirm.py` (16-worker parallel in Phase A, `~35 s` total) and `replay_r49_confirm.py` execute the **EXACT SAME** `confirm_core_v3.py::fit_beta_bounded_brentq_cpu` (`brentq(1e-4, 100.0, xtol=1e-13, rtol=1e-13)` in `float64`) -> mathematically **`0.000e+00`** discrepancy & 100% identical discrete status on every interior and boundary fixture! Strict NaN/Inf fail-fast (`FAILED_NONFINITE -> RC_EXEC_FAIL = 10`) across all `1,110` fits (base, alt-pool with 3-mask `(1,2,4)` fixed-gamma diagnostic, and `L2 INT8`).
2. **Exact Python-Integer / `Fraction` Channel Policies (`P0-07`)**: Exact arbitrary-precision integer enumeration of all `330 / 6,435 / 245,157` histograms (`den = 32**H`) for `Full`, `Six` (`2,931` exact reduced rational buckets at `H=16`), `D = N1 - N2`, conditional-mixture `Q`, and exact `Fraction(181, 3125)` `Rep-5(D)` posterior redecision -> **ZERO float tie flips** for ANY rational `dc` (`[-1,1], [-1,3], [-9,1], [-1,33]`, etc.).
3. **Complete Denominator Propagation & Path-Aware Nonfinite Schema (`P0-08`, `P0-12`)**: `evaluate_track1_gate_a` propagates `max_seed_nonpos_u1_boot` into `valid_denom` & `n_nonpos_u1_boot`; `0_D` `u1` division guarded; `find_unexpected_nonfinite` checks NumPy object arrays elementwise, forbids `None` on `F_minus_S` and primary `L2` CIs, and permits auxiliary `L3/M1` undefined nulls strictly under invalid-denominator parent context. Non-chained `select_cal_opt_pair_deterministic` compares all pairs against `max_v - TIE_TOL` in priority order `110 > 101 > 011`.
4. **Complete ALL `24,000`-Burst Wire Schedule & Full INT8 FA+CP Wire Replay (`P0-09`)**: Framed `784 B/pkt` INT8 wire streams (`10` `.wire.bin` + `5` `6,144 B` `meta.bin`) verified across ALL 5 seeds for BOTH `feature_avg` AND `common_pose` (`cal` + `eval`), plus `verify_all_24000_bursts_wire_schedule` verifying ALL **`24,000` bursts** (`576,000` slots, `552,000` completed frames, `72,000` `PKT_CODEC_FLUSH=0` slots, `451,584` wire bits/burst, `0` mask/payload mismatches) from persisted wire bytes!

---

## 5. Frozen Scientific Gates & Master 5-Level Adjudication (Unchanged Scientific Lock; `P0-11`, `P0-12`)

- **Exact Bootstrap & Rational Optical Eligibility**: `PCG64(20261229)` `int32` `(20000, 100)` (`SHA-256 5b8c6692...`); exact Python `Fraction` `Acc1` in `[3307/36000, 8707/36000]` inclusive AND `|a_confirm - 5972/36000| <= 1/10`.
- **Track 1 (`L2, 60°, feature_avg, subset_beta, pair=110, w=0.23, H=16`)**: Unchanged Gate A (6 criteria), Gate B (3-way decomposition + reversed controls + `0_D/0_I`), Gate C (`L95 > -0.005 + STRICT_TOL` & `L95(INT8 F-S) > STRICT_TOL`), Interleaver verdict, and exhaustive 7-branch (12-combination) decision table.
- **Track 2 (`L2, 60°, FFCFFCC, subset_beta, pair=110, w=0.20, H=16`)**: Unchanged `T2-P1` (direct complementary-mask slope + 6 strict inequalities), `T2-P2` (`Full-Static >= 0.0020`, `Full-Six >= 0.0010`, `5/5` seeds), `T2-P3` (`r_D >= 0.95` & `L95(NI95) > 1e-12`), `T2-P4` (8 criteria) -> `TRACK2_TWOAXIS_CONFIRMED` / `TRACK2_PARTIAL_POLICY_ONLY` / `TRACK2_PRIMARY_NOT_CONFIRMED`.
- **Single Final Adjudication From Replayed Scientific Objects (`P0-12`)**: In-process VRAM breach exits `RC_RESOURCE_FAIL = 11 -> Priority 1`; execution/parity/beta/denom failure exits `RC_EXEC_FAIL = 10 -> Priority 2`. On normal exit, `supervisor_r49_confirm.py` runs bounded-timeout `replay_r49_confirm.py --write-receipt` and adjudicates `FINAL_ADJUDICATION.json` directly from **`supervisor_custody/replayed_scientific_objects.json`**!

---

## 6. Conservative Grounded FP32 Engineering Caps, Global One-Shot Lock & Full-Tree Replay (`P0-13` – `P0-16`)

| Engineering Parameter | Binding Production Limit (`R49-C1`) | Measured Grounding |
|---|---|---|
| Cumulative Stage Caps (`S1–S5`, clock `BOOT_T0` before imports) | **`S1: 420 s`, `S2: 780 s`, `S3: 1,140 s`, `S4: 1,240 s`, `S5: 1,500 s`** | R46 FP32 `S1 ~218 s`, `S4 ~980 s` + measured T09 full-tree replay **`84.76 s`** -> forecast `~1,065 s` (`+435 s` headroom); worst-case `S4=1,240 s + 85 s = 1,325 s` (`+175 s` headroom inside `1,500 s`!) |
| Watchdog, Replay Timeout & Global Closure (`P0-13`) | Deadline-BEFORE-accept on `S1..S4` + post-exit final stage check + mandatory `S1..S4` presence on `rc==0`; bounded replay timeout `max(5, wall_cap - el - 10)`; ONE global `try..finally` guarantees `FINAL_ADJUDICATION.json`, `compute_charge_receipt.json` & `sha256_ledger.json` on EVERY exit path | Verified live in T08 (S1 kill, RC=11 VRAM->P1) & T09 (`702.59 s` supervised, `84.76 s` ext replay) |
| Exclusive GPU, Non-Assert Auth & Global One-Shot Lock (`P0-14`) | Explicit `AuthorizationError` (zero `assert`): bound `R49_qual3_audit_codex.md` (`Binding verdict — GO`), package ledger & prereg v4 digests, live `QUEUE.json` `authorized_go` + `>= 25.0` min quota, exclusive A800 GPU UUID (`0` foreign PIDs, `>= 24 GiB` free), **fixed global lock `.semcom_lead_cache/.r49_c1_global_oneshot_consumed.lock`** (`O_CREAT|O_EXCL`, `0o444`), and `R49_SUPERVISOR_TOKEN` | Rolling budget: `179.696 / 360.0` GPU-min used (`180.304` remaining; `>= 155.304` post-confirm) |
| 100%-Field Full-Tree Replay (`P0-15`) | Enforces exact `10`-file `child_artifacts/` set, exact `18`-file finalized `sha256_ledger.json` key set, exact `0o444` on freeze & `confirm_betas.csv`, `54` raw + `15` wire/meta files, `1,110` betas, `24,000` bursts, `36` R28 `g2/g3` rows, `3` decomp + `270` twoaxis CSV rows, `assert_tree_equal` on **100%** of `calibration_policy_freeze_receipt.json`, `s5_g2_g3_k3_diagnostics.json`, `provisional_scientific_results.json`, complete `supervisor_receipts.jsonl` hash chain & mandatory `FINAL_ADJUDICATION.json` | Verified live in T09 (`max_err = 0.000e+00`, `84.76 s`) & T10 (6/6 hostile tampers incl. Gate B classification, `g2` & supervisor chain caught!) |

**Binding Post-Exposure Non-Auto-Retry Rule**: Creation of `.r49_c1_global_oneshot_consumed.lock` or inspection of ANY `ALOI-CONFIRM` outcome/metric permanently consumes the single confirmatory attempt; every attempt is archived and charged in full to `QUEUE.json`.
