# PREREGISTRATION LOCK v3 — Round 48 (`R48-C1`): One-Shot Irreversible External Confirmation on `ALOI-CONFIRM` (`N = 100` Sealed Physical Objects)

- **Document Status**: **`FROZEN_PRE_UNSEAL_SPECIFICATION_v3`** — **NOT YET EXECUTED**. `ALOI-CONFIRM` (`100` physical objects, `7,200` PNGs) remains **100% SEALED** (`0` opens, `0 / 1` confirmation attempts consumed). Production execution is hard-locked inside `supervisor_r48_confirm.py` (`--auth-approval-json` signed GO + package ledger SHA-256 verification + live rolling quota `>= 25.0` GPU-min + live idle GPU `>= 24 GiB` + atomic `O_CREAT|O_EXCL` `.r48_c1_oneshot_consumed.lock`) and is strictly prohibited until an independent `--effort xhigh` `R48-QUAL2-AUDIT` inspects this exact specification, all bound v2 code/binary/bundle files, and the 10-test `R48-QUAL2` qualification receipt, and explicitly issues **`GO`** on this exact SHA-256!
- **Supersession Notice**: This specification **completely supersedes** both the rejected R46 draft (`PREREGISTRATION_R47_ALOI_CONFIRM.md`, SHA-256 `96bf0aa1...`) and the denied `R47-QUAL` v2 lock (`PREREGISTRATION_R48_ALOI_CONFIRM_v2.md`, SHA-256 `a36c35d8...`, preserved untouched with `AUDIT_AMENDMENT.md`). It preserves **100% of all scientific hypotheses, thresholds, tolerances, and verdict branches unchanged** while remediating **ALL 16 P0 release blockers (`P0-01` – `P0-16`)** identified by `rounds/R47/reviews/R47_qual_audit_codex.md`.

---

## 1. Hierarchy of Governing Documents & Bound Executable Artifacts

| Tier | Governing Document / Artifact | Role in R48-C1 | Exact SHA-256 |
|---|---|---|---|
| **Tier 1 (Foundational Science)** | `rounds/R28/reviews/R28_adversarial_review.md` | Original R28-C1 Track 1 scientific hypotheses, 6-rx × 2-beta × 3-spacing factorial, Gate A/B/C criteria, R26 administrative restrictions, and exact-M1 zero-tuning diagnostic | `a94d92744abc02d55cb37e27ee564b8dc69c95b5266ad9ec9cc85e54eb85c949` |
| **Tier 1A (Operating-Point Lock)** | `rounds/R28/reviews/R28_S2_amendment_codex.md` | Binding S2/S3 optical eligibility amendment ($a_{\mathrm{ref}}=6007/36000$, inclusive $[3307/36000, 8707/36000]$, $|a_{\mathrm{confirm}}-a_{\mathrm{calib}}|\le 0.10$) | `0430bcf1b14b3229617ae27fc5458920e25451e21d17977334aab347150f0600` |
| **Tier 2 (Forensic Remediation)** | `rounds/R28/reviews/R28_audit_C1_codex.md` | R28 P0 defect remediation & historical `aloi_confirm_manifest.json` SHA-256 provenance (`a63f0426...`, line 42) | `cd464ff56589ceb203736968d737eb21ee7d35befee172eee319b2b1739dc463` |
| **Tier 2A (CALIB Lock & 16 Patches)** | `rounds/R46/reviews/R46_audit_codex.md` | Audited `ALOI-CALIB` remediation (`PASS_WITH_AMENDMENTS`) and all 16 pre-unseal patches (§25) | `5ae030946d638814225bd800a7e11256831f146e445ddee2a25a2d5b122856f0` |
| **Tier 3 (CALIB Amendments)** | `experiments/R46-C1_aloi_calib_remediation_lock/AUDIT_AMENDMENT.md` | Attributed closure of all 9 R46-C1 precision/scope items | `2b33685cb07604205f2fcab88ecfe31a0671bd205af2e94345c65421d6c4ec8` |
| **Tier 3A (R47 NO-GO Audit & Amendment)** | `rounds/R47/reviews/R47_qual_audit_codex.md` & `experiments/R47-QUAL_aloi_confirm_preunseal/AUDIT_AMENDMENT.md` | Independent `--effort xhigh` `NO-GO` identifying `P0-01` – `P0-16` and preserving audited R47 package unmodified | `c76e179e42c69c9ef669e4114d0a6464ef9ac63f4bbab81bf64f7814608b5bb2` / `6a2f4da3560ad623b9f4e330becde50da8a5c6906567fbd2369d5b751e8e6641` |
| **Tier 4 (This Lock v3 + Bound Code)** | `PREREGISTRATION_R48_ALOI_CONFIRM_v3.md` + `experiments/R48-QUAL2_aloi_confirm_remediation/` | Binding two-track specification, conservative FP32 engineering amendment (Section 9), and hardened v2 custody/runner/replayer binaries | Bound in `experiments/R48-QUAL2_aloi_confirm_remediation/sha256_ledger.json` |

### 1.1 Bound Executable Artifacts (Verified Live by `supervisor_r48_confirm.py` Before Launch)
| Artifact (`experiments/R48-QUAL2_aloi_confirm_remediation/...`) | Exact SHA-256 |
|---|---|
| `open_audit_confirm_v2.c` | `bdcd4bc6da8fb0fb45948f6c8bcf51e041ebc7c0851de44d8aae72f3c0a383e9` |
| `open_audit_confirm_v2.so` | `eb2532ab85c76710a1e22b8cdb5ea798274f051ad2466283469f8ccfe35605d4` |
| `calib_transport_bundle.json` | `d6e2f65195ad30d46e2ec28dd0f50b00a44fac48430406d10af7ca977175c3dc` |
| `confirm_core_v2.py` | `ed8c008f1fe50780ab7f479df2444b5bfde2d333dd9cb8f0b72db1af2c95e956` |
| `supervisor_r48_confirm.py` | `99d16350a7063ca53e39ccf822821e309ca4d633738f46a66797d8a43fd3f336` |
| `run_r48_confirm.py` | `399225fe32e3b1f1fb7e3a9190afdc925164450c2b49a3a03526fe12de8fd22c` |
| `replay_r48_confirm.py` | `f43a7fca09dc6d553bafe5a37dc21ac9f2e4b4188f5ddc93eb836bad4258e6d6` |
| `test_r48_qual2.py` | `0b4b926a2d43cac39946b20a528468c58340e35cb8418e885faa00e22bc9177e` |

### 1.2 Explicitly Preserved R26 Administrative Restrictions, Exact-M1 Diagnostic & Non-Rescue Rule
1. **Cooperative `RS(3,1)` Restriction (P1-2 & P0-09)**: Cooperative `RS(3,1)` remains strictly `ANALYTICAL_UPPER_BOUND_ONLY` excluding inter-camera payload exchange, synchronization, and latency; no deployable matched-total-resource claim is permitted. Per-block bit accounting is reconciled explicitly in `confirm_core_v2.py::RS31_ANALYTICAL_SPEC`: `768 dims × 2 bits = 1,536 bits/view × 3 views = 4,608 payload bits/block + 1,536 explicit zero-pad bits/block = 6,144 total wire bits/block × 3 transmitted blocks = 18,432 total wire bits` (`13,824` payload + `4,608` zero-pad).
2. **Historical R25 Probe Disclosure (P2-2)**: R25's `83.83%` L1 probe receipt remains unavailable; R26's `84.54%` is a separately charged replacement measurement (`0.71 pp` discrepancy). Emitted verbatim in `provisional_summary.json`.
3. **Exact-M1 Zero-Tuning Diagnostic**: Full `M1` (`blur_sigma=2.00, cutout=48, noise_sigma=0.25`) Gate A and Gate B results are exported explicitly in `provisional_scientific_results.json["exact_m1_diagnostic"]` alongside the operating-point-matched `L2` primary and replayed in full by `replay_r48_confirm.py`.
4. **Non-Rescue Principle**: Track 1 and Track 2 are evaluated independently after Priority-1 custody, Priority-2 execution/replay integrity, and Priority-3 optical eligibility. **Neither track may rescue a failure on the other track**, and the interleaver engineering verdict cannot rescue a failed Gate A, Gate B, or Track 2 primary gate.

---

## 2. True Default-Deny Custody, Namespace Isolation & Manifest Binding (`P0-01` – `P0-04`)

1. **Immediate Canonical Path Resolution (`P0-01`)**: `supervisor_r48_confirm.py` canonicalizes `--out-root`, `--raw-root`, and all input paths immediately via `os.path.realpath(os.path.abspath(...))` before creating immutable attempt directories or writing the mount script (`cat /proc/self/mountinfo > <canonical_abs_mount_receipt_path>`), eliminating relative-path launch crashes.
2. **True Default-Deny Interposer (`open_audit_confirm_v2.c` / `.so`, `P0-02` & `P0-03`)**:
   - Compiled with `-O2 -Wall -Wextra -Werror`. Intercepts `open`, `open64`, `openat`, `openat64`, `fopen`, `fopen64`.
   - Resolves relative paths via `getcwd()` / `/proc/self/fd/<dirfd>`, applies lexical normalization, AND canonicalizes existing targets or nearest existing ancestors via `realpath()` (physically defeating symlink and `..` escapes).
   - **Allowlist ONLY (Default-Deny Everything Else with `EACCES`)**:
     - OS read-only prefixes (`/usr/`, `/lib/`, `/lib64/`, `/proc/`, `/etc/`, `/sys/`, `/run/`, `/var/run/`, `/dev/`; write flags permitted on `/dev/` and `/proc/self/` only, blocked on all other RO roots);
     - **All 3 exact frozen runtime RO roots**: `R48_ALLOW_RT_ENVS` (`var_comm_runtime_20261010/envs`), `R48_ALLOW_RT_ASSETS` (`var_comm_runtime_20261010/assets/frozen_namespace_v1`, fixing `P0-02` Hugging Face / `safetensors` imports), and `R48_ALLOW_RT_OVERLAY` (`py_overlay_r19`);
     - **7 supervisor-bound experiment roots**: `R48_ALLOW_CONFIRM_DIR` (RO), `R48_ALLOW_MANIFEST` (RO exact file), `R48_ALLOW_DINO_DIR` (RO), `R48_ALLOW_TRANSPORT_BUNDLE` (RO exact file, `d6e2f651...`), `R48_ALLOW_CODE_DIR` (RO), `R48_ALLOW_OUT_DIR` (RW immutable attempt dir), `R48_ALLOW_RAW_EXPORT_DIR` (RW immutable attempt raw dir);
     - **Attempt-scoped temporary/cache directory**: `R48_ALLOW_TMP_DIR` (RW `<out_dir>/.attempt_tmp`), with `TMPDIR`, `HOME`, `XDG_CACHE_HOME`, `CUDA_CACHE_PATH`, `TORCH_HOME`, and `HF_HOME` explicitly redirected inside `tmp_dir` so CUDA/PyTorch/HF runtime caches never escape the allowlist.
   - Any open outside this allowlist — or any write-intent flag (`O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND` / `w|a|+`) on a read-only root — immediately returns `EACCES` and logs `<syscall>\tBLOCKED_EACCES\t<path>`.
   - **Fail-Closed Audit Logging**: 4,096-byte line buffer with explicit `[TRUNCATED]` overflow marker, post-syscall `ALLOWED_OK` vs `ALLOWED_ERR` logging for experiment paths, and fail-closed `abort()` if `write()` to `R48_OPEN_AUDIT_FD` fails.
3. **Complete Physical Namespace Isolation & Structural `/proc/self/mountinfo` Verification (`P0-04`)**:
   - Launches child inside `unshare -m -n` (network disabled, private mount namespace, `mount --make-rprivate /`).
   - Overmounts `ALOI_CALIB`, `aloi_view`, `r32_c1_outputs`, `r46_c1_raw_scores`, `external_datasets`, `hf`, `models`, `public_vision_datasets`, all non-`r28` `datasets_r*`, and `rounds/R28/manifests/` with `ro` `tmpfs` (binding **only** `aloi_confirm_manifest.json` read-only inside `rounds/R28/manifests/`, then remounting `rounds/R28/manifests/` `ro`).
   - Binds ALL 5 read-only inputs (`confirm_dir`, `manifest`, `dino_dir`, `transport_bundle`, `code_dir`) with `mount --bind` + `mount -o remount,bind,ro`.
   - `verify_mount_receipt()` structurally parses `/proc/self/mountinfo` (taking the top-most mount per target) and fails custody if ANY required `ro tmpfs` overmount or ANY of the 5 RO bind mounts is missing or writable.
4. **Complete Historical Manifest Binding & Single-Read Verification (`P0-04`)**:
   - Verifies exact historical `aloi_confirm_manifest.json` `SHA-256 = a63f04267abe5a1a099b292a9607e0c119c05d22983d8b659a11741a6edc512a` (sourced from audited `R28_audit_C1_codex.md:42` without touching `aloi_confirm_manifest.json`).
   - Verifies `split_name == "ALOI-CONFIRM"`, `n_objects == 100`, `n_views_per_object == 72`, `n_images == 7200`, independently reconstructs exact ranks `101..200` of `R28-ALOI-v1/<4-digit-id>` (`confirm_core_v2.py::expected_aloi_confirm_object_ids()`), and validates every one of the `7,200` records for `class_idx`, `object_id_str`, strict `angle_deg == 5 * view_idx`, canonical `rel_path = ALOI_CONFIRM/{oid:04d}/{oid:04d}_r{5*vi:03d}.png`, `realpath` containment, exact byte size, exact per-file SHA-256, and `PNG 192×144 RGB` format via a single in-process `read_bytes()`.
5. **Post-Run Audit Log Verification**: Strict 3-tab line parser (`verify_open_audit_log`) requiring `0` malformed/truncated lines, `0` `BLOCKED_EACCES` lines, `0` `ALOI_CALIB` lines, `0` unexpected experiment paths, and exact `open_audit_confirm_png_ok_total == open_audit_confirm_png_ok_unique == 7200`.

---

## 3. Frozen Optical, Preprocessing, Parity & Runtime Provenance (`P0-05`)

| Parameter | Locked Specification |
|---|---|
| Checkpoint Digests (`dinov2_wreg_base`) | `model.safetensors = 7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362`; `config.json = 6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0`; `preprocessor_config.json = 14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828` |
| Precision & Runtime Digests (`P0-05`) | Pure `FP32` (`allow_tf32 = False` for matmul & cuDNN, `torch.set_float32_matmul_precision("highest")`, **explicit runtime check `all(p.dtype == torch.float32 for p in dino.parameters())`**, **ZERO `BF16`**); `float64` scoring/calibration; single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/BLIS = 1`); `HF_HUB_OFFLINE = TRANSFORMERS_OFFLINE = 1`; exact SHA-256 of Python executable and `numpy`/`scipy`/`PIL`/`torch`/`transformers`/`safetensors`/`huggingface_hub` `__init__` files recorded in `provisional_summary.json` |
| Geometry & View Partition | `+24` top / `+24` bottom black padding (`192×144 -> 192×192` uint8 RGB) -> `PIL.Image.Resampling.BICUBIC` resize to `128×128`; disjoint `24 / 24 / 24` split: clean gallery `0::3`, cal `1::3`, eval `2::3` |
| Live Clean Gallery & ACTUAL 64-Image Parity (`P0-05`) | Live canonical `HF AutoImageProcessor` FP32 (`extract_hf_fp32_pil`, `2,400` images) persisted as `gal_clean_fp64.npy`; **ACTUAL measured 64-image parity** (`PARITY_64_CLEAN_GAL_PAIRS`, `HF-FP32-PIL` vs `Torch-FP32` & `HF-Cont-FP32`) persisted in `clean_gallery_parity_64.json` (**ZERO fabricated unity!**) |
| Optical Degradation Ladder & RNG | `L2: (blur_sigma=1.40, cutout=32, noise_sigma=0.15, slot=2)` [LOCKED PRIMARY]; `L3: (1.70, 40, 0.20, slot=3)`; `M1: (2.00, 48, 0.25, slot=0)`. Split-specific CUDA `torch.Generator("cuda:0").manual_seed(seed * 100 + slot * 10 + s_id)` (`s_id=1` cal, `2` eval; `seed ∈ {2401..2405}`; `N_REAL=3`) |
| Dual-Ref Degraded Parity Gate | `64` stratified images `[(r, v) for v in (2, 20, 38, 56) for r in range(16)]` across `L2 (240102)`, `L3 (240103)`, `M1 (240100)`, `M1_r32 (240102)` vs BOTH `HF-PIL-uint8` and `HF-Cont-FP32`; hard Priority-2 abort (`RC_EXEC_FAIL = 10`) if **any** `min_cos < 0.995` |
| Geometric Spacings & Assertions | `60°`: `r=(0,1,2), p=(0,4,8)`; `0_D`: `r=(0,0,0), p=(0,0,0)`; `0_I`: `r=(0,1,2), p=(0,0,0)`; `wrong_pose` at `60°`: gallery shift `(0, 12, 6)`. Hard runtime assertions: `0_D` `feature_avg` `max_pred_diff == 0`, `max_score_diff <= 1e-13`, `|kappa3 - 1.0| <= 1e-10`; `60°` `wrong_pose` vs `common_pose` max diff `> 1e-3` |

---

## 4. Complete 6-Receiver Factorial, Canonical `brentq` Solver, Bootstrap & Exact Optical Eligibility (`P0-06`)

1. **Identical Canonical `brentq` Contract (`P0-06`)**: Both production GPU fitting (`run_r48_confirm.py`) and CPU replay (`confirm_core_v2.py::fit_beta_bounded_brentq_cpu`) minimize convex 1D NLL on `[1e-4, 100.0]` using exact `scipy.optimize.brentq(xtol=1e-13, rtol=1e-13)` in `float64` (live Torch vs NumPy agreement `0.00e+00 <= 1e-14`, eliminating `P0-06`'s `1.840e-12` Newton drift!). Any NaN/Inf in scores, gradients, NLL, or root immediately returns `FAILED_NONFINITE` and triggers fail-fast Priority-2 abort (`RC_EXEC_FAIL = 10`), including all `L2 INT8` beta fits.
2. **All `1,110` Beta Rows & Alt-Pooling 3-Mask Diagnostic (`P0-06`)**: Covers all `3 levels × 5 seeds × 3 spacings × 6 receivers × (1 fixed_beta1 + 3 subset_beta)` (`1,080` rows) + `5 seeds × 2 INT8 rx × 3 subset_beta` (`30` rows) = `1,110` rows. For `log_opinion_pool` and `late_probability` under `fixed_beta1`, fixed outer `gamma = 1.0` gradient and NLL are evaluated over **ALL 3 singleton masks `(1, 2, 4)`** matching `n_observations = 21,600`. Hard singleton invariants: `max|u_fixed[:,[1,2,4]] - u_subset[:,[1,2,4]]| <= 1e-12` and `max|acc_fixed - acc_subset| == 0.0`.
3. **Exact Bootstrap & Rational Optical Eligibility (Unchanged Scientific Lock)**:
   - Sampling unit = physical object (`N = 100`). Exact R28 `int32` matrix `(20000, 100)` (`PCG64(20261229)`, SHA-256 `5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba`), `np.quantile(..., [0.025, 0.975], method="linear")`.
   - Exact Python `Fraction` `Acc1` over `5 seeds × 3 singletons (1,2,4) × 7,200` `eval (2::3)` examples (`L2, 60°, feature_avg, subset_beta`):
     $$a_{\mathrm{ref}} = \frac{6007}{36000}, \quad a_{\mathrm{calib}} = \frac{5972}{36000}, \quad a_{\mathrm{confirm}} \in \left[\frac{3307}{36000},\; \frac{8707}{36000}\right] \;\text{(inclusive)} \quad\wedge\quad \left|a_{\mathrm{confirm}} - \frac{5972}{36000}\right| \le \frac{1}{10}.$$

---

## 5. Exact Integer Channel Operators, Two-Phase Freeze, Wire Codec & 24-Slot Schedule (`P0-07`, `P0-09`, `P0-10`)

1. **Exact Integer-Symmetrized `H = 4, 8, 16` Operators (`P0-07`)**: `Full` and `D = N1 - N2` state probabilities are computed via exact arbitrary-precision Python integer multinomial reduction (`confirm_core_v2.py::_exact_int_weight_tables`, exact denominator `32**H`), guaranteeing bit-for-bit exact symmetry $P(D=k\mid O) = P(D=-k\mid E)$ and $P(D=0\mid E) \equiv P(D=0\mid O)$ (`0.0` float difference, eliminating `P0-07`'s `0.0748` tie flip!). `Six` and conditional-mixture shuffle `Q` are cross-checked against `Full`/`D` (`<= 1e-13`). `Rep-5(D)` feedback overhead (`5` reverse-link bits per `H=16` block over BSC $\varepsilon = 0.20$, $p_{\mathrm{err}} = 0.05792$, zero forward payload reduction) is explicitly documented in `REP5_FEEDBACK_SPEC`.
2. **Strict Two-Phase Execution & Immutable Supervisor-Attested Calibration Freeze (`P0-10`)**:
   - **Phase A (`S1` – `S2`)**: Extracts and scores ONLY `gal (0::3)` and `cal (1::3)` views (`eval (2::3)` images remain untouched in uint8 RAM, **zero eval extraction or scoring!**). Computes and writes `calibration_policy_freeze_receipt.json` atomically (`O_CREAT|O_EXCL`, mode `0o444`) containing ALL pooled & per-seed `cal` policies, rates, and full state decision bitmaps for Track 1, Track 2, Gate C (FP32 & INT8), and `H = 4, 8, 16`.
   - **Live Supervisor Attestation**: Child signals `.cal_freeze_ready` and blocks until `supervisor_r48_confirm.py` verifies mode `0o444` & exact SHA-256, appends `CAL_POLICY_FREEZE_ATTESTED` into hash-chained `supervisor_receipts.jsonl`, and writes `.cal_freeze_ack`. Only THEN does **Phase B (`S3`)** extract and score `eval (2::3)` views!
3. **Framed INT8 Codec, 24-Slot 3-Flush Wire Schedule & Gate C (`P0-09`, `P0-12`)**:
   - Per-seed `(q0.001, q0.999)` fit strictly on `L2 cal (1::3)` FP32 features (`6,144 B` `meta.bin`), quantized to uint8, framed in `784 B/pkt` (`16 B` header `<4sBBHII` + `768 B` payload + CRC32) for ALL 5 seeds (`cal` + `eval` = `10` `.wire.bin` files).
   - **Complete 24-Slot Wire Schedule Verification (`P0-09`)**: Constructs real 72-packet uncoded (`72` data pkts) and `+1`-block interleaved (`69` `PKT_CODEC_INT8` + `3` explicit `PKT_CODEC_FLUSH=0` pkts at `(0,2,2), (23,0,69), (23,1,70)`) wire streams (`56,448 B = 451,584 wire bits/burst`), applies exact `PCG64(280401)` burst erasure masks (`SHA-256 = 6c707a1a...`), and verifies `0` effective mask mismatches and exact byte reconstruction across all `23` completed frames.
   - **Gate C Strict Margins (`P0-12`)**: Matched Fidelity requires `L95(U_INT8 - U_FP32) > -0.005 + STRICT_TOL` under identical FP32-derived Full decisions on common FP32 `u1`; Retained Advantage requires `L95(INT8 Full - Six) > STRICT_TOL` on common FP32 `u1`.
   - **Interleaver Verdict**: `576,000`-slot paired `PCG64(280401)` traces; `INTERLEAVING_SUPPORTED` iff $\lambda_{\mathrm{lat}}^* \ge 0.001 \wedge L_{95} > 10^{-12}$; `INTERLEAVING_HARMFUL` iff $U_{95} < -10^{-12}$; else `INTERLEAVING_UNRESOLVED`.

---

## 6. Track 1 — Original R28 Locked Confirmation & Total 7-Branch Table (`P0-08`)

- **Primary Configuration**: `L2`, `60°`, `feature_avg`, `subset_beta`, `pair = 110`, `w = 0.23`, `H = 16`, normalized `u / u1`.
- **Gate A (6 Conjunctive Criteria)**: `(c1) F-S >= 0.001`, `(c2) L95(F-S) > 1e-12`, `(c3) 5/5` per-seed cal-frozen `F-S > 1e-12`, `(c4) L95(F-Q) > 1e-12`, `(c5) not zero_gain & F-S > 0 & Q-S <= 0.10*(F-S)`, `(c6) L95(F-BestStatic) > 1e-12`. *(Transparent pre-unseal forecast from CALIB: if `w_hi < 0.23` persists on CONFIRM, Gate A fails and is NOT rescued by Track 2.)*
- **Gate B (Signed 3-Way Decomposition, Full-Schema Per-Quantity Denom Safety, `P0-08`)**:
  All ordered $(R, A, B)$, reversed $(R', A', B')$, total $T$, path interaction $J = B' - B$, absolute suppression $|K_{\mathrm{FA},1}| - |K_{C,1}|$, and controls $T_{60}-T_{0D}$, $T_{60}-T_{0I}$ exported with 95% CIs. Zero/nonpositive point or bootstrap `u1 <= 1e-12` at `L2` triggers Priority-2 `INVALID_EXECUTION_FAILURE`; on ineligible `L3/M1`, `evaluate_track1_gate_b` preserves full schema and per-quantity valid CIs (so an invalid `0_I` draw nulls only `T_0I` / `T_60-T_0I`, never unaffected `T/R/A/B/J`).
  - `GATE_B_FULL_MECHANISM_PASS` (all 9 pass) / `SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED` (suppression passes, any of `R/A/B/J` fails) / `GATE_B_FAILED`.
- **Total 7-Branch Track 1 Verdict Mapping** (unchanged exhaustive mapping over all 12 combinations):
  - `PASS + FULL + PASS` -> `TRACK1_FULL_R28_EXTERNAL_TRANSFER`
  - `PASS + FULL + FAIL` -> `TRACK1_POLICY_AND_MECHANISM_CODEC_FAIL`
  - `PASS + SUPPRESSION_ONLY + Either` -> `TRACK1_POLICY_AND_SUPPRESSION_MECHANISM_UNCONFIRMED`
  - `PASS + FAILED + Either` -> `TRACK1_POLICY_ONLY_TRANSFER`
  - `FAIL + FULL + Either` -> `TRACK1_MECHANISM_WITHOUT_FROZEN_W_POLICY`
  - `FAIL + SUPPRESSION_ONLY + Either` -> `TRACK1_SUPPRESSION_ONLY`
  - `FAIL + FAILED + Either` -> `TRACK1_PHASE_B_TRANSFER_FAILURE`

---

## 7. Track 2 — Prospective Two-Axis Geometric Law & 1D `D = N1 - N2` (`P0-11`)

- **Frozen Structural Transfer from CALIB**: `L2`, `60°`, `subset_beta`, hybrid route **`FFCFFCC`**, primary pair **`110`** (mandatory `101` sensitivity row never substitutes), primary weight **`w = 0.20`**, `H = 16`, `D = N1 - N2`. All betas & Bayes decisions re-estimated strictly on `ALOI-CONFIRM cal (1::3)` and frozen in Phase A before eval scoring. All secondary/auxiliary rows (`confirm_cal_refit_route_aux`, zero-shot CALIB parameter transport, `w ∈ {0.15, 0.16, 0.23, 0.25}`, `pair ∈ {101, 011}`, `L3/M1`, `Rep-5`, Track 2 INT8) are strictly descriptive-only.
- **Direct Complementary-Mask Slope (`P0-11`)**: Switching roots compute $\mathrm{num}_z = P_z^\top [u(m) - u(m \wedge p)]$ and $\mathrm{slope}_z = P_z^\top u(m \wedge \bar{p})$ **directly** (ZERO `f(0) - f(1)` subtraction cancellation!), requiring $\mathrm{slope}_z > 10^{-12}$, finite $w_z = \mathrm{num}_z / \mathrm{slope}_z$, $w_H - w_L > 10^{-12}$, and $10^{-12} < w_L < w_H < 1 - 10^{-12}$.
- **Four Conjunctive Primary Gates (`T2-P1` – `T2-P4`, unchanged)**:
  1. `T2-P1`: Valid slopes/roots + ALL SIX strict inequalities (`> 1e-12`): $w_L^{\mathrm{FA}} < w_L^{\mathrm{SR}} < w_L^{\mathrm{CP}}$, $w_H^{\mathrm{FA}} < w_H^{\mathrm{SR}} < w_H^{\mathrm{CP}}$, $w_L^{\mathrm{SR}} < 0.20 < w_H^{\mathrm{SR}}$.
  2. `T2-P2`: $\Delta_{\mathrm{Full-Static}} \ge 0.0020$, $L_{95}(\Delta_{\mathrm{Full-Static}}) > 10^{-12}$, $\Delta_{\mathrm{Full-Six}} \ge 0.0010$, $L_{95}(\Delta_{\mathrm{Full-Six}}) > 10^{-12}$, `5/5` per-seed cal-frozen $\Delta_{\mathrm{Full-Six}} > 10^{-12}$.
  3. `T2-P3`: $\Delta_{\mathrm{Full-Static}} > 10^{-12}$, uncapped $r_D \ge 0.95$, AND $L_{95}((U_D - U_{\mathrm{Static}}) - 0.95(U_{\mathrm{Full}} - U_{\mathrm{Static}})) > 10^{-12}$ across all `20,000` draws.
  4. `T2-P4`: Base-receiver `L2` suppression (`T >= 0.10 & L95 > 1e-12`, `A >= 0.05 & L95 > 1e-12`, `U95(J) < -1e-12`, `L95(T60-T0D) > 1e-12`, `L95(T60-T0I) > 1e-12`, telescoping `<= 1e-12`, singleton diff `<= 1e-12`, `max_nonpos_u1_boot == 0`).
- **Track 2 Verdicts**: `TRACK2_TWOAXIS_CONFIRMED` (all 4 pass) / `TRACK2_PARTIAL_POLICY_ONLY` (`P1 ∧ P2 ∧ (¬P3 ∨ ¬P4)`) / `TRACK2_PRIMARY_NOT_CONFIRMED` (`¬P1 ∨ ¬P2`).

---

## 8. Single Final Supervisor Master Adjudication (`P0-12`)

- `run_r48_confirm.py` emits ONLY **`provisional_scientific_results.json`** and **`provisional_summary.json`** and NEVER sets `custody_and_resource_ok=True` or writes `FINAL_ADJUDICATION.json` or `sha256_ledger.json`. Any Priority-2 execution/parity/beta/denom/invariant failure causes immediate exit with dedicated `RC_EXEC_FAIL = 10` + `execution_failure_receipt.json`.
- `supervisor_r48_confirm.py` runs standalone `replay_r48_confirm.py --write-receipt` outside the child's `LD_PRELOAD`, combines ACTUAL custody/watchdog/firewall/mount/VRAM/wall checks + ACTUAL execution/replay status + scientific gates via `confirm_core_v2.py::evaluate_master_decision`, writes the SINGLE authoritative **`FINAL_ADJUDICATION.json`** and **`compute_charge_receipt.json`**, and finalizes non-self-embedding **`sha256_ledger.json`** LAST.
- Strict 5-Level Precedence: **Priority 1** (`INVALID_OR_KILL_STOP`) > **Priority 2** (`INVALID_EXECUTION_FAILURE`) > **Priority 3** (`OUT_OF_REGIME_INCONCLUSIVE`) > **Priority 4** (`VALID_ELIGIBLE_EVALUATED`, capped at `PENDING_INDEPENDENT_AUDIT`) > **Priority 5** (independent `--effort xhigh` `R48-CONFIRM-AUDIT` certification).
- Schema-aware `find_unexpected_nonfinite` rejects any `NaN`/`Inf` in Python floats, NumPy scalars, OR NumPy arrays AND rejects any stray `None` outside `INTENTIONAL_NULL_KEYS` (plus `INELIGIBLE_CI_KEYS` only on ineligible `L3/M1`).

---

## 9. Prospective Engineering Amendment — Grounded FP32 Stage Caps, Watchdog & One-Shot Enforcement (`P0-13`, `P0-14`)

Supersedes legacy R28 BF16 `60/180/435/650/720 s` and R47's underestimated `95 s` S1 forecast using measured R46-C1 FP32 timings (`~93.6 s` model+handshake + `~70.8 s` 7,200 PNG single-read + `~53 s` live HF-FP32 2,400-image gallery + 64-image parity = `~218 s` S1):

| Engineering Parameter | Binding Production Limit (`R48-C1`) | Measured FP32 Forecast |
|---|---|---|
| Cumulative Stage Caps (`S1–S5`, incl. imports, standalone replay & teardown) | **`S1: 420 s`, `S2: 780 s`, `S3: 1,200 s`, `S4: 1,350 s`, `S5: 1,500 s`** | `S1 ~218 s`, `S2 ~480 s`, `S3 ~920 s`, `S4 ~980 s`, `S5 ~1,100 s` (`~18.3` GPU-min) |
| Watchdog Semantics (`P0-13`) | **Deadline-BEFORE-accept** (`el > cap` or `child_ts > cap` immediately triggers `SIGKILL` + `STAGE_*_CAP_BREACH`), `SIGTERM` at `1,470 s`, `SIGKILL` at `1,500 s`, bounded `proc.wait(timeout=15)`, guaranteed `try..finally` closure & `compute_charge_receipt.json` | Headroom `~400 s` (`+36%`) |
| GPU Worker, VRAM & Monitor Guards | **Exactly 1 owned idle A800 GPU** (`>= 24 GiB` free before launch); hard cap **`16,384.0 MiB` (`16.0 GiB`)** enforced externally AND in-process post-scoring (`synchronized` lifetime peaks); two-phase `+768/-768 MiB` handshake; `0.5 s` polling (`0 UNKNOWN`, `0 ZERO`, `max_gap <= 10.0 s`, `>= 100` positive samples); NaN/Inf telemetry hard-rejected | Peak `~5.88 GiB` (`< 37%` of cap) |
| Production Hard-Locks (`P0-14`) | Production mode **FORBIDS** `--extra-runner-arg`, `--wall-cap-s`, `--synth-stage-caps-json`; **REQUIRES** `--auth-approval-json` signed GO matching `sha256_ledger.json` & `PREREGISTRATION_R48_ALOI_CONFIRM_v3.md` SHA-256s, live `QUEUE.json` headroom `>= 25.0` GPU-min, and atomic `O_CREAT|O_EXCL` mode-`0444` `.r48_c1_oneshot_consumed.lock` | Physically blocks unapproved launches & post-exposure auto-retry |
| Rolling 6.00 GPU-h Quota | Remaining before `R48-C1`: `180.304` GPU-min (`3.0051` GPU-h, after charging `0.45` GPU-min live CUDA firewall preflight `task-7739` cleanly in `QUEUE.json`); max `R48-C1` charge `25.0` GPU-min -> `>= 155.304` GPU-min (`2.588` GPU-h) remaining | 100% within authorized quota |

**Binding Post-Exposure Non-Auto-Retry Rule**: Once `.r48_c1_oneshot_consumed.lock` is created or ANY `ALOI-CONFIRM` outcome/metric/diagnostic is written or inspected, a failed execution **CANNOT** automatically be retried under the same one-shot confirmatory claim; every failed attempt is permanently archived and charged in full to `QUEUE.json`.

---

## 10. Complete 54-File S5 Evidence Archive & Exhaustive 100%-Field Replay (`P0-15`, `P0-16`)

1. **Complete S5 Raw Archive (`--raw-dir`, 54 SHA-256-manifested raw files + 15 INT8 wire/meta files)**:
   - `gal_clean_fp64.npy` (`(100, 24, 768) float64`);
   - All `45` lossless deduplicated raw score files `raw_scores_{L2,L3,M1}_{60,0_D,0_I}_seed{2401..2405}.npz`;
   - All `5` `raw_scores_L2_INT8_60_seed{2401..2405}.npz`;
   - `bootstrap_indices_int32.npy` (`SHA-256 5b8c6692...`), `l2_int8_interleaver_traces.npz` (`frame_u` + `576,000`-slot `traces`, `SHA-256 6c707a1a...`), and **`s5_channel_operators_H4_H8_H16.npz`** (exact `Full/Q/D/Six` operator tables for `H ∈ {4, 8, 16}`);
   - All `10` INT8 framed wire streams `int8_l2_seed{2401..2405}_{cal,eval}.wire.bin` + `5` `6,144 B` `meta.bin` files.
2. **Public Artifacts (`--out-dir`)**: `calibration_policy_freeze_receipt.json` (mode `0444`), `clean_gallery_parity_64.json`, `confirm_spacing60_per_object.npz` (`< 2 MB`), `confirm_controls_0D_0I_per_object.npz` (`< 2 MB`), `confirm_betas.csv` (`1,110` rows), `confirm_twoaxis.csv` (`270` rows), `confirm_decomp.csv` (`3` rows), `s5_g2_g3_k3_diagnostics.json`, `provisional_scientific_results.json`, `provisional_summary.json`, `replay_verification_receipt.json`, `FINAL_ADJUDICATION.json`, `compute_charge_receipt.json`, `sha256_ledger.json`, plus custody receipts (`supervisor_receipts.jsonl`, `mount_receipt.txt`, `external_device_monitor.jsonl`, `external_open_audit.log`).
3. **Exhaustive Standalone Fresh-Disk Replay (`replay_r48_confirm.py`)**: Enforces exact 54-file S5 raw key-set equality, verifies `0444` freeze receipt & ledger digests, independently regenerates `576,000`-slot traces (`6c707a1a...`), verifies `H4/H8/H16` operators, replays **BOTH `cal` & `eval` INT8 wire streams across all 5 seeds** + 24-slot 3-flush wire schedule + Gate C + interleaver, refits & verifies **ALL `1,110` beta rows across ALL `45` raw score files + `5` INT8 files** (`<= 1e-12`), verifies exact rational `Acc1`, **EVERY column** of all `3` `confirm_decomp.csv` rows and all `270` `confirm_twoaxis.csv` rows, `H4/H8/H16` scaling, `exact_m1_diagnostic`, `aux_zeroshot_transport`, all freeze-receipt rates & decision bitmaps, and `FINAL_ADJUDICATION.json` (`<= 1e-12` and exact categorical/count equality).
