# PREREGISTRATION LOCK v2 — Round 48 (`R48-C1`): One-Shot Irreversible External Confirmation on `ALOI-CONFIRM` (`N = 100` Sealed Physical Objects)

- **Document Status**: **`FROZEN_PRE_UNSEAL_SPECIFICATION_v2`** — **NOT YET EXECUTED**. `ALOI-CONFIRM` (`100` physical objects, `7,200` PNGs) remains **100% SEALED** (`0` opens). Production execution is hard-locked by `supervisor_r47_confirm.py` (`R48_CONFIRM_AUTHORIZED_AFTER_XHIGH_GO=YES_CONFIRMED_GO`) and is strictly prohibited until an independent `--effort xhigh` `R47-QUAL-AUDIT` inspects this exact specification, all bound code/binary/bundle files, and the Patch 16 synthetic-fixture execution receipt, and explicitly issues **`GO`** on this exact SHA-256!
- **Supersession Notice**: This document **completely supersedes** the rejected R46 draft (`experiments/R46-C1_aloi_calib_remediation_lock/PREREGISTRATION_R47_ALOI_CONFIRM.md`, SHA-256 `96bf0aa1...2031880`) and implements **ALL 16 binding patches** required by `rounds/R46/reviews/R46_audit_codex.md` §25.

---

## 1. Hierarchy of Governing Documents, Prospective Engineering Amendments & Exact Digests (Patch 1)

This specification does **not** claim "verbatim" identity with legacy R28 engineering caps; instead, it binds an explicit **four-tier governing hierarchy**:

| Tier | Governing Document / Artifact | Role in R48-C1 | Exact SHA-256 |
|---|---|---|---|
| **Tier 1 (Foundational Science)** | `rounds/R28/reviews/R28_adversarial_review.md` | Original R28-C1 Track 1 scientific hypotheses, 6-rx × 2-beta × 3-spacing factorial, Gate A/B/C substantive criteria, R26 administrative restrictions, and exact-M1 zero-tuning diagnostic | `a94d92744abc02d55cb37e27ee564b8dc69c95b5266ad9ec9cc85e54eb85c949` |
| **Tier 1A (Operating-Point Lock)** | `rounds/R28/reviews/R28_S2_amendment_codex.md` | Binding S2/S3 optical eligibility amendment ($a_{\mathrm{ref}}=6007/36000$, inclusive $[3307/36000, 8707/36000]$, $|a_{\mathrm{confirm}}-a_{\mathrm{calib}}|\le 0.10$) | `0430bcf1b14b3229617ae27fc5458920e25451e21d17977334aab347150f0600` |
| **Tier 2 (Forensic Remediation)** | `rounds/R28/reviews/R28_audit_C1_codex.md` | R28 P0 defect & bounded-workload remediation requirements | `cd464ff56589ceb203736968d737eb21ee7d35befee172eee319b2b1739dc463` |
| **Tier 2A (CALIB Lock & 16 Patches)** | `rounds/R46/reviews/R46_audit_codex.md` | Audited `ALOI-CALIB` remediation (`PASS_WITH_AMENDMENTS`) and all 16 binding pre-unseal patches (§25) | `5ae030946d638814225bd800a7e11256831f146e445ddee2a25a2d5b122856f0` |
| **Tier 3 (CALIB Amendments)** | `experiments/R46-C1_aloi_calib_remediation_lock/AUDIT_AMENDMENT.md` | Attributed closure of all 9 R46-C1 precision/scope items | `2b33685cb07604205f2fcab88ecfe731a0671bd205af2e94345c65421d6c4ec8` |
| **Tier 4 (This Lock + Bound Code)** | `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` + `experiments/R47-QUAL_aloi_confirm_preunseal/` | Binding two-track specification, Prospective Engineering Amendment (Section 9), and executable custody/runner/replayer binaries listed below | Bound in `experiments/R47-QUAL_aloi_confirm_preunseal/sha256_ledger.json` |

### 1.1 Bound Executable Artifacts (Must Match Genesis Receipt Before Launch)
| Artifact (`experiments/R47-QUAL_aloi_confirm_preunseal/...`) | SHA-256 |
|---|---|
| `open_audit_confirm.c` | `b76c08ded937b2252149376d41f1eaabf2a155b70b97d26b937a1b5a25ce4aa9` |
| `open_audit_confirm.so` | `7de294d956fd26afd9b8e128df5133bce28615cc3225f570e2a1f1e99f36e296` |
| `calib_transport_bundle.json` | `d6e2f65195ad30d46e2ec28dd0f50b00a44fac48430406d10af7ca977175c3dc` |
| `confirm_core.py` | `1f0c2df81563c1594da58bc132c11e700ce9d22eb10d7a20abd477e613da01a3` |
| `supervisor_r47_confirm.py` | `00b6b7e9a727734829e9bfc6acfb2fedbf63ff783a01bf8534c4d47a39098889` |
| `run_r47_confirm.py` | `175cdb504dedd59a603dee830fdd087f6bef7fa7d953563e4dac1f47c011c134` |
| `replay_r47_confirm.py` | `10b9bd4a4e05da27be9cf350ec0762efce38c9376e5ddd41bda2a5a03f469d29` |
| `test_r47_synthetic_fixtures.py` | `f4452a27246c4bebb6e6e960756cc64f7cc01f3b18935ef0cc0c63f84f5878d7` |

### 1.2 Explicitly Preserved R26 Administrative Restrictions & Exact-M1 Diagnostic
1. **Cooperative `RS(3,1)` Restriction (P1-2)**: Cooperative `RS(3,1)` remains strictly an **analytical upper bound** excluding inter-camera payload exchange, synchronization, and latency; no deployable matched-total-resource claim is permitted. Inherited `RS(3,1)` padding is reconciled explicitly (`1,536` bits = `192` bytes).
2. **Historical R25 Probe Disclosure (P2-2)**: R25's `83.83%` L1 probe receipt remains unavailable; R26's `84.54%` is a separately charged replacement measurement (`0.71 pp` discrepancy). Both disclosures are emitted verbatim in `confirm_summary.json`.
3. **Exact-M1 Zero-Tuning Diagnostic**: Full `M1` (`blur_sigma=2.00, cutout=48, noise_sigma=0.25`) Gate A and Gate B results are exported explicitly in `confirm_gates_and_tracks.json["exact_m1_diagnostic"]` as the separate zero-tuning SNR-transfer result alongside the operating-point-matched `L2` primary.
4. **Non-Rescue Principle**: Track 1 and Track 2 are evaluated independently after valid execution and optical eligibility. **Neither track may rescue a failure on the other track**, and the interleaver engineering verdict cannot rescue a failed Gate A, Gate B, or Track 2 primary gate.

---

## 2. Confirmation-Specific Custody, Deny-by-Default Firewall & Data Verification (Patch 2)

1. **Dedicated Confirmation Interposer (`open_audit_confirm.c` / `.so`)**: Replaces historical `open_audit.so` (which blocked `CONFIRM`). Intercepts `open`, `open64`, `openat`, `openat64`, `fopen`, `fopen64`; resolves relative paths via `getcwd()` and `/proc/self/fd/<dirfd>`; rejects any `".."` parent traversal on monitored paths; anchors system/runtime exceptions strictly to exact leading prefixes (`/usr/`, `/lib/`, `/lib64/`, `/proc/`, `/dev/`, `/etc/`, `/sys/`, runtime conda env, `py_overlay_r19`).
2. **Deny-by-Default Policy**: Explicitly returns `EACCES` for `ALOI_CALIB`, `aloi_calib_manifest.json`, `aloi_red4_view.tar`, `aloi_view`, `COIL-100`, `COCO`, `LibriSpeech`, `iBims-1`, `MSNBC`, `StatsBomb`, `FEVER`, `MassBank`, `Fluvius`, `ETOPO`, `CORD-v2`, `PDEBench`, `r32_c1_outputs`, `r46_c1_raw_scores`, `external_datasets`, `public_vision_datasets`, and any `datasets_r*` outside `R47_ALLOW_CONFIRM_DIR`. Allows **ONLY** seven supervisor-bound paths:
   - `R47_ALLOW_CONFIRM_DIR` (`ALOI_CONFIRM` extracted PNG directory, RO)
   - `R47_ALLOW_MANIFEST` (`rounds/R28/manifests/aloi_confirm_manifest.json`, RO bind)
   - `R47_ALLOW_DINO_DIR` (frozen `dinov2_wreg_base`, RO)
   - `R47_ALLOW_TRANSPORT_BUNDLE` (hashed parameter-only `calib_transport_bundle.json`, `d6e2f651...`, `contains_images: false`, RO)
   - `R47_ALLOW_OUT_DIR` (immutable attempt-specific output dir)
   - `R47_ALLOW_RAW_EXPORT_DIR` (immutable attempt-specific S5 raw archive dir)
   - `R47_ALLOW_CODE_DIR` (`experiments/R47-QUAL_aloi_confirm_preunseal`, RO code imports)
3. **Physical Namespace Isolation & Mount Receipt**: `supervisor_r47_confirm.py` launches the child inside `unshare -m -n` (network-disabled, private mount namespace), overmounting `ALOI_CALIB`, `aloi_view`, `r32_c1_outputs`, `r46_c1_raw_scores`, `external_datasets`, `hf`, `models`, `public_vision_datasets`, all non-`r28` `datasets_r*`, and `rounds/R28/manifests/` with `ro,size=1m` `tmpfs` (binding **only** `aloi_confirm_manifest.json` read-only), and writes `/proc/self/mountinfo` to `<attempt_dir>/mount_receipt.txt` before `exec`.
4. **In-Process Single-Read Verification**: Reads each of the `7,200` `ALOI_CONFIRM` PNGs **exactly once** via `(confirm_dir / rel_sub).read_bytes()` -> `io.BytesIO`, verifying exact manifest rank `0..99`, `100` unique object IDs, `view_idx == vi`, `angle_deg == 5 * vi`, `rel_path` prefixed by `ALOI_CONFIRM/` with zero `".."`, `192 × 144` RGB dimensions, exact byte length, and exact per-file SHA-256.
5. **Post-Run Custody Acceptance**: Supervisor requires `open_audit_confirm_png_total == 7200`, `open_audit_confirm_png_unique == 7200`, `open_audit_blocked_lines == 0`, `open_audit_calib_lines == 0`, and valid `mount_receipt.txt`; any deviation triggers Priority 1 **`INVALID_OR_KILL_STOP`**.

---

## 3. Frozen Optical, Preprocessing & Inference Pipeline (Patch 3)

| Parameter | Locked Specification |
|---|---|
| Checkpoint Digests (`dinov2_wreg_base`) | `model.safetensors = 7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362`; `config.json = 6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0`; `preprocessor_config.json = 14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828` |
| Precision & Determinism | Pure `FP32` (`allow_tf32 = False` for matmul & cuDNN, `torch.set_float32_matmul_precision("highest")`, **ZERO `BF16`**); `float64` scoring/calibration; single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR = 1`); `HF_HUB_OFFLINE = TRANSFORMERS_OFFLINE = 1` |
| Geometry Preprocessing | `+24` top / `+24` bottom black padding (`192×144 -> 192×192` uint8 RGB) -> `PIL.Image.Resampling.BICUBIC` resize to canonical `128×128` |
| Viewpoint Partition | Disjoint `24 / 24 / 24`: clean gallery `0::3`, calibration `1::3`, evaluation `2::3` |
| Clean Gallery Extraction | Live canonical `HF AutoImageProcessor` FP32 (`extract_hf_fp32_pil`, `2,400` images), persisted as lossless `gal_clean_fp64.npy` (`14.7 MB`) |
| Optical Degradation Ladder | `L2: (blur_sigma=1.40, cutout=32, noise_sigma=0.15, slot=2)` [LOCKED PRIMARY]; `L3: (1.70, 40, 0.20, slot=3)`; `M1: (2.00, 48, 0.25, slot=0)` |
| Split-Specific RNG Keys | CUDA `torch.Generator("cuda:0").manual_seed(seed * 100 + slot * 10 + s_id)` with `s_id = 1` (cal), `2` (eval), `seed ∈ {2401..2405}`, `N_REAL = 3` sequential draws (separable reflect-padded Gaussian blur, `rad = ceil(3*sigma)`, cutout center `randint(16, 113)`, additive Gaussian noise clamped `[0, 1]`) |
| Dual-Ref Degraded Parity Gate | `64` stratified images `[(r, v) for v in (2, 20, 38, 56) for r in range(16)]` across `L2 (seed 240102)`, `L3 (240103)`, `M1 (240100)`, and `M1_r32 (240102)` compared against BOTH `HF-PIL-uint8` AND `HF-Continuous-FP32`; hard abort if **any** `min_cos < 0.995` |
| Geometric Spacings & Assertions | `60°`: `r=(0,1,2), p=(0,4,8)`; `0_D`: `r=(0,0,0), p=(0,0,0)`; `0_I`: `r=(0,1,2), p=(0,0,0)`; `wrong_pose` at `60°`: gallery shift `(0, 12, 6)`. Hard runtime assertions: `0_D` `feature_avg` `max_pred_diff == 0`, `max_score_diff <= 1e-13`, `|kappa3 - 1.0| <= 1e-10`; `60°` `wrong_pose` vs `common_pose` max diff `> 1e-3` |

---

## 4. Complete 6-Receiver Factorial, Calibration, Bootstrap & Exact Optical Eligibility (Patches 4–5)

### 4.1 Complete 6-Receiver × 2-Rule × 3-Spacing Factorial
All `6` receivers are evaluated across all `3` levels (`L2, L3, M1`), all `5` seeds (`2401..2405`), all `3` spacings (`60, 0_D, 0_I`), and both calibration modes (`fixed_beta1`, `subset_beta`):
1. Four base receivers: `feature_avg` (L2-normalized feature mean vs gallery mean prototypes), `common_pose` (`-min_g mean_j (1 - <q_j, g_{j}>)`), `wrong_pose` (misaligned gallery shift `(0,12,6)` at `60°`, equal to `common_pose` at `0_D/0_I`), `indep_pose` (`-mean_j min_g (1 - <q_j, g>)`).
   - `fixed_beta1 = {1: b1, 2: b1, 3: b1}` (singleton inverse temperature); `subset_beta = {1: b1, 2: b2, 3: b3}`. Hard invariants: `max|u_fixed[:, [1,2,4]] - u_subset[:, [1,2,4]]| <= 1e-12` and `max|acc_fixed - acc_subset| == 0.0`.
2. Two alternative pooling receivers built on calibrated `common_pose` singleton log-posteriors (`beta = b1_common_pose`): `log_opinion_pool` (average of active log-posteriors) and `late_probability` (`log mean exp` of active log-posteriors).
   - Outer temperature convention: `fixed_beta1` fixes outer `gamma = 1.0`; `subset_beta` fits outer `(g1, g2, g3)` on `1::3` cal views.
3. **Beta Optimization Contract**: Convex bounded 1D NLL minimization on `[1e-4, 100.0]` (`xtol = rtol = 1e-13`, `float64`), recording every fit in `confirm_betas.csv` (`1,110` rows: `scope, level, seed, spacing, receiver, cal_mode, subset_size, subset_masks, n_observations, beta, underlying_beta1, hit_lower_bound, hit_upper_bound, grad_at_beta, cal_nll, status`). Boundary optima (`BOUND_LOWER`, `BOUND_UPPER`) where gradient sign certifies a constrained optimum are valid; any non-finite root or interior `|grad_at_beta| > 1e-8` is marked `FAILED_CONVERGENCE` and triggers Priority 2 **`INVALID_EXECUTION_FAILURE`**.

### 4.2 Exact Bootstrap & Rational Optical Eligibility
- **Bootstrap Matrix**: Sampling unit = physical object (`N = 100`, manifest order `0..99`). Exact R28 `int32` index matrix of shape `(20000, 100)` from `np.random.default_rng(20261229).integers(0, 100, size=(20000, 100), dtype=np.int32)`, verified against `SHA-256 = 5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba` and exported as `bootstrap_indices_int32.npy`. Gallery, calibration betas, and frozen policies remain fixed throughout bootstrap resampling; nonlinear ratio/normalization statistics (`u/u1`, `kappa3`, `lambda_lat*`) recompute denominators per bootstrap draw using `np.quantile(..., [0.025, 0.975], method="linear")`.
- **Exact Rational Optical Eligibility (Patch 5)**: Compute $a_{\mathrm{confirm}}$ in exact Python `Fraction` arithmetic (fractional tie credit `1 / n_tied_max`) over all `5` seeds × `3` singletons (`1,2,4`) × `7,200` `eval (2::3)` examples (`108,000` single-view evaluations) of `L2`, `60°`, `feature_avg`, `subset_beta`:
  $$a_{\mathrm{ref}} = \frac{6007}{36000}, \quad a_{\mathrm{calib}} = \frac{5972}{36000}, \quad a_{\mathrm{confirm}} \in \left[\frac{3307}{36000},\; \frac{8707}{36000}\right] \;\text{(inclusive)} \quad\wedge\quad \left|a_{\mathrm{confirm}} - \frac{5972}{36000}\right| \le \frac{1}{10}.$$
  Failure sets **BOTH Track 1 and Track 2** to **`OUT_OF_REGIME_INCONCLUSIVE`** (retaining 3-level diagnostics) and **cannot** override Priority 1 custody/resource failures or Priority 2 execution failures.

---

## 5. Channel Law, Exact `H = 4, 8, 16` Bayes Operators, Codec & Interleaver Contract (Patches 6 & 8)

1. **Higher-Order Erasure Laws**: Mask ordering `000, 001, 010, 011, 100, 101, 110, 111` (indices `0..7`), equal prior `1/2`:
   $$P_E = \frac{1}{32}[11,1,1,3,1,3,3,9], \qquad P_O = \frac{1}{32}[9,3,3,1,3,1,1,11].$$
   Both laws have identical 1-packet marginals (`0.5`) and 2-packet marginals (`0.375`).
2. **Action Payoffs & Exact Enumeration**: For pair $p \in \{\texttt{110}, \texttt{101}, \texttt{011}\}$ and weight $w$, $u_{\mathrm{AAB}}(m) = u(m \wedge p) + w\,u(m \wedge \bar{p})$ and $f(m) = u(m) - u_{\mathrm{AAB}}(m)$. Exact multinomial enumeration over `H ∈ {4, 8, 16}` yields `330 / 6,435 / 245,157` histograms. Exact Bayes policies (`Full`, `Six` via exact multinomial aggregation over compatible 6-count histograms, `Q` exact mixture-conditional shuffle applying `Full` to conditional-mixture replacement histories, `D = N1 - N2` over `2H+1` count-difference states, `Rep-5(D)` sending 1-bit `D` action over BSC $\varepsilon = 0.20$ with exact majority error $p_{\mathrm{err}} = 0.05792$ and Bayesian redecision, `BestStatic`) use deterministic tie-break `expected_diff >= 0.0 -> AAA`.
3. **Policy Pooling vs Seed Checks**: Aggregate policy evaluation uses pooled 5-seed calibration utilities (`1::3`); the `5/5` seed positivity checks (`Gate A c3` and `T2-P2 c5`) use **per-seed calibration-frozen policies** evaluated on the matching seed's `eval (2::3)`. Zero-gain cases (`|F-S| <= 1e-14`) set `shuffle_removal_uncapped = null` explicitly. Evaluation labels/utilities/roots NEVER enter policy selection.
4. **Framed INT8 Codec & 100% Wire-to-Metric Replay (Patch 8)**:
   - Calibration bounds `(q0.001, q0.999)` fit per seed on `L2 cal (1::3)` FP32 features (`7,200 × 768`), serialized as `6,144 B` little-endian FP32 metadata (`int8_l2_seed{seed}_meta.bin`).
   - Uniform 8-bit quantization `clip(round((x - lo)/max(hi-lo, 1e-8) * 255), 0, 255)` packed into `784 B/pkt` framed wire streams (`16 B` little-endian header `<4sBBHII`: magic `R28I`, ver `1`, codec `1`, payload_len `768`, seq_id, CRC32 + `768 B` uint8 payload), persisted for ALL 5 seeds (`cal` + `eval` = 10 `.wire.bin` files).
   - **Gate C Matched Fidelity**: Compares INT8 vs FP32 under **identical FP32-derived Full-policy decisions** on common FP32 `u1` normalization (`L95(U_INT8 - U_FP32) > -0.005`).
   - **Gate C Retained Advantage**: Evaluates **INT8-calibrated Full minus Six** on common FP32 `u1` normalization (`L95(INT8 F - S) > 1e-12`).
   - **Reversible `+1`-Block Interleaver**: Deterministic channel traces `PCG64(280401)` of shape `(5, 3, 100, 16, 24) = 576,000` paired slots (`8` E + `8` O episodes per `(seed, real, obj)`, `24`-slot bursts, `23` completed frames + `3` flush packets = `72 × 784 × 8 = 451,584` wire bits/burst, causal mask $M'_t = (M_t \& 6)\mid(M_{t+1} \& 1)$ divided by `24`), normalized by INT8 `u1`. Engineering verdict: `INTERLEAVING_SUPPORTED` iff $\lambda_{\mathrm{lat}}^* \ge 0.001 \wedge L_{95} > 10^{-12}$; `INTERLEAVING_HARMFUL` iff $U_{95} < -10^{-12}$; else `INTERLEAVING_UNRESOLVED`.

---

## 6. Track 1 — Original R28 Locked Confirmation & Total 7-Branch Decision Table (Patches 7 & 9)

- **Primary Configuration**: `L2`, `60°`, `feature_avg`, `subset_beta`, `pair = 110`, `w = 0.23`, `H = 16`, normalized `u / u1`.
- **Gate A (6 Conjunctive Criteria)**: `(c1) F-S >= 0.001`, `(c2) L95(F-S) > 1e-12`, `(c3) 5/5` seeds `F-S > 1e-12`, `(c4) L95(F-Q) > 1e-12`, `(c5) not zero_gain & F-S > 0 & Q-S <= 0.10*(F-S)`, `(c6) L95(F-BestStatic) > 1e-12`. *(Pre-unseal transparent forecast: on CALIB L2, `FA 110` has `[0.1259, 0.2286]`, giving `F-S=0`; if `w_hi < 0.23` persists on CONFIRM, Gate A fails and is NOT rescued by Track 2.)*
- **Gate B (Signed 3-Way Decomposition & Reversed Controls, Patch 7)**:
  With $\kappa_3(r, b) = (u_{r,b} / u_{1,r,b}) \cdot \text{signs}$, define ordered $R = K_{I,0}-K_{W,0}$, $A = K_{W,0}-K_{C,0}$, $B = K_{C,0}-K_{C,1}$; reversed $R' = K_{I,1}-K_{W,1}$, $A' = K_{W,1}-K_{C,1}$, $B' = K_{I,0}-K_{I,1}$; total $T = K_{I,0}-K_{C,1}$; path interaction $J = B' - B = (R+A)-(R'+A')$ (strictly scoped as order-dependent path interaction, not exclusively alignment–recalibration); absolute suppression $|K_{\mathrm{FA},1}| - |K_{C,1}|$; and controls $T_{60}-T_{0D}$, $T_{60}-T_{0I}$. Export ALL ordered & reversed estimates and 95% CIs. Enforce `u1 > 1e-12` on every primary point & bootstrap draw (`max_nonpos_u1_boot > 0` at `L2` -> Priority 2 `INVALID_EXECUTION_FAILURE`; at ineligible `L3/M1`, retain finite point estimates, mark affected CIs `null`, and export exact `max_nonpos_u1_boot`).
  - `GATE_B_FULL_MECHANISM_PASS`: ALL 9 hold (`T>=0.10 & L95>1e-12`, `L95(R)>1e-12`, `L95(A)>1e-12`, `L95(B)>1e-12`, `U95(J)<-1e-12`, `abs_sup>=0.05 & L95>1e-12`, `L95(T60-T0D)>1e-12`, `L95(T60-T0I)>1e-12`, telescoping error `<=1e-12`).
  - `SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED`: Suppression criteria `(T, abs_sup, T60-T0D, T60-T0I, telescoping)` pass while any of `(R, A, B, J)` fails.
  - Otherwise `GATE_B_FAILED`.
- **Total 7-Branch Track 1 Verdict Mapping (Patch 9 — Exhaustive Over All 12 Combinations)**:

| Gate A | Gate B Classification | Gate C Codec | Binding Track 1 Verdict |
|---|---|---|---|
| `PASS` | `GATE_B_FULL_MECHANISM_PASS` | `PASS` | `TRACK1_FULL_R28_EXTERNAL_TRANSFER` |
| `PASS` | `GATE_B_FULL_MECHANISM_PASS` | `FAIL` | `TRACK1_POLICY_AND_MECHANISM_CODEC_FAIL` |
| `PASS` | `SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED` | Either | `TRACK1_POLICY_AND_SUPPRESSION_MECHANISM_UNCONFIRMED` |
| `PASS` | `GATE_B_FAILED` | Either | `TRACK1_POLICY_ONLY_TRANSFER` |
| `FAIL` | `GATE_B_FULL_MECHANISM_PASS` | Either | `TRACK1_MECHANISM_WITHOUT_FROZEN_W_POLICY` |
| `FAIL` | `SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED` | Either | `TRACK1_SUPPRESSION_ONLY` |
| `FAIL` | `GATE_B_FAILED` | Either | `TRACK1_PHASE_B_TRANSFER_FAILURE` |

---

## 7. Track 2 — Prospective Two-Axis Geometric Law & 1D `D = N1 - N2` Confirmation (Patches 10–12)

- **Structural Transfer vs Re-Estimation (Patch 10)**:
  - **Frozen from CALIB**: level `L2`, spacing **`60°`**, `subset_beta`, hybrid route **`FFCFFCC`** (`[False, False, False, True, False, False, True, True]` in mask order `000..111`, independent of CONFIRM-cal refit route), primary pair **`110`** (mandatory `101` sensitivity row never substitutes for `110`), primary weight **`w = 0.20`**, `H = 16`, `D = N1 - N2`.
  - **Re-estimated ONLY on `ALOI-CONFIRM 1::3` cal views**: subset betas `(b1, b2, b3)`, static action, Bayes thresholds, INT8 bounds. An immutable **`calibration_policy_freeze_receipt.json`** is written and hashed **BEFORE** any eval-side policy scoring and verified by `replay_r47_confirm.py`.
  - **Strictly Non-Gating Auxiliary Diagnostics**: (i) CONFIRM-cal refitted route (`confirm_cal_refit_route_aux`), (ii) zero-shot CALIB parameter transport from `calib_transport_bundle.json` (`d6e2f651...`), (iii) secondary `w ∈ {0.15, 0.25}` & supplementary `w ∈ {0.16, 0.23}`, `pair ∈ {101, 011}`, `L3/M1`, `Rep-5`, Track 2 `INT8`. **All secondary/auxiliary items are strictly descriptive-only (NO post hoc Holm promotion!).**

### Four Conjunctive Primary Gates (`T2-P1` – `T2-P4`, all at `L2`, `60°`, `eval 2::3`)
1. **`T2-P1` — ALL SIX Strict Switching-Interval Inequalities (`subset_beta`, fixed pair `110`, Patch 11)**:
   For each receiver $r \in \{\mathrm{FA}, \mathrm{SR}(\texttt{FFCFFCC}), \mathrm{CP}\}$ and $z \in \{E, O\}$, define
   $$\Delta_z(w) = P_z^\top [u(m) - u(m \wedge p)] - w\,P_z^\top u(m \wedge \bar{p}), \qquad w_z = \frac{P_z^\top [u(m) - u(m \wedge p)]}{P_z^\top u(m \wedge \bar{p})}, \qquad w_L = \min(w_E, w_O),\; w_H = \max(w_E, w_O).$$
   Require valid slopes $P_z^\top u(m \wedge \bar{p}) > 10^{-12}$, finite endpoints, non-collapsed interval $w_H - w_L > 10^{-12}$, operational domain $10^{-12} < w_L < w_H < 1 - 10^{-12}$, AND **ALL SIX** strict inequalities (margin `> 1e-12`):
   $$w_L^{\mathrm{FA}} < w_L^{\mathrm{SR}} < w_L^{\mathrm{CP}}, \qquad w_H^{\mathrm{FA}} < w_H^{\mathrm{SR}} < w_H^{\mathrm{CP}}, \qquad w_L^{\mathrm{SR}} < 0.20 < w_H^{\mathrm{SR}}.$$
2. **`T2-P2` — Positive Policy Gains (`subset_beta`, `FFCFFCC`, `110`, `w = 0.20`, raw nats, Patch 12)**:
   Require ALL FIVE: (i) $\Delta_{\mathrm{Full-Static}} \ge 0.0020$, (ii) $L_{95}(\Delta_{\mathrm{Full-Static}}) > 10^{-12}$, (iii) $\Delta_{\mathrm{Full-Six}} \ge 0.0010$, (iv) $L_{95}(\Delta_{\mathrm{Full-Six}}) > 10^{-12}$, (v) `5 / 5` per-seed cal-frozen $\Delta_{\mathrm{Full-Six}} > 10^{-12}$.
3. **`T2-P3` — 1D `D = N1 - N2` Linear Non-Inferiority (`subset_beta`, `FFCFFCC`, `110`, `w = 0.20`, Patch 12)**:
   Require $\Delta_{\mathrm{Full-Static}} > 10^{-12}$ (if $\le 10^{-12}$, set `D_over_Full = null`, retain gains & linear margin, and classify `T2-P3 = FAIL`). When valid, require uncapped $r_D = \Delta_{D-\mathrm{Static}} / \Delta_{\mathrm{Full-Static}} \ge 0.95$ AND $L_{95}((U_D - U_{\mathrm{Static}}) - 0.95(U_{\mathrm{Full}} - U_{\mathrm{Static}})) > 10^{-12}$ across all `20,000` unfiltered bootstrap replicates.
4. **`T2-P4` — Corrected `L2` Base-Receiver Suppression & Path Interaction (independent of `FFCFFCC` / pair `110`)**:
   Require ALL EIGHT: (i) $T \ge 0.10 \wedge L_{95}(T) > 10^{-12}$, (ii) $A \ge 0.05 \wedge L_{95}(A) > 10^{-12}$, (iii) $U_{95}(J) < -10^{-12}$, (iv) $L_{95}(T_{60}-T_{0D}) > 10^{-12}$, (v) $L_{95}(T_{60}-T_{0I}) > 10^{-12}$, (vi) telescoping error `<= 1e-12`, (vii) singleton diff `<= 1e-12`, (viii) `max_nonpos_u1_boot == 0` at `L2`. *(Does NOT substitute for Track 1 Gate B's full mechanism test requiring `L95(R) > 0` and `L95(B) > 0`.)*

- **Track 2 Verdicts**: `TRACK2_TWOAXIS_CONFIRMED` (all 4 pass); `TRACK2_PARTIAL_POLICY_ONLY` (`P1 ∧ P2 ∧ (¬P3 ∨ ¬P4)`); `TRACK2_PRIMARY_NOT_CONFIRMED` (`¬P1 ∨ ¬P2` — explicitly defined as failure of the registered confirmation criterion; CI crossing zero denotes imprecision rather than directional contradiction).

---

## 8. Single Precedence-Ordered Master Decision Function (Patch 13)

Implemented in `confirm_core.py::evaluate_master_decision` with strict unconditional precedence:
1. **Priority 1 — Custody / Firewall / Resource Breach**: `INVALID_OR_KILL_STOP` for ALL verdicts (takes absolute precedence over optical failure and scientific metrics).
2. **Priority 2 — Execution / Evidence Integrity Failure**: Missing required files, failed beta convergence, unexpected NaN/Inf (`find_unexpected_nonfinite`), parity `< 0.995`, singleton/0_D/wrong_pose invariant breach, `L2` nonpositive `u1` draw, or standalone replay drift `> 1e-12` -> `INVALID_EXECUTION_FAILURE` for ALL verdicts.
3. **Priority 3 — Optical Eligibility Failure**: Valid execution with failed `L2` exact rational Acc1 gate -> `OUT_OF_REGIME_INCONCLUSIVE` for BOTH Track 1 & Track 2 (`certification_status = PENDING_INDEPENDENT_AUDIT`).
4. **Priority 4 — Valid Eligible Execution**: Independently emit Track 1 (7-branch), Track 2 (3-branch), and Interleaver engineering verdicts; `certification_status` remains strictly capped at **`PENDING_INDEPENDENT_AUDIT`**.
5. **Priority 5 — Independent Audit Certification**: Final confirmatory status requires subsequent independent `--effort xhigh` `R48-AUDIT` acceptance from finalized disk exports.

**Intentional Null vs Unexpected Non-Finite**: Only three diagnostic fields may legitimately be `null`: (i) `D_over_Full` when `Full - Static <= 1e-12`, (ii) `shuffle_removal_uncapped` when `|F - S| <= 1e-14`, and (iii) normalized CIs on ineligible `L3/M1` when `max_nonpos_u1_boot > 0`. Any `NaN` or `Inf` anywhere in serialized outputs triggers Priority 2. Deterministic tolerances: `STRICT_TOL = 1e-12` (strict inequalities), exact unrounded (inclusive thresholds), `TIE_TOL = 1e-12` (`is_cal_opt_pair` priority `110 > 101 > 011`), `>= 0.0 -> AAA` (Bayes actions), exact `Fraction` (Acc1).

---

## 9. Prospective Engineering Amendment — Resource Regime, Runtime Forecast & Post-Exposure Non-Auto-Retry (Patch 14)

This section **prospectively and explicitly supersedes** the legacy R28 BF16 `60 / 180 / 435 / 650 / 720 s` cumulative stage caps to accommodate pure FP32 live canonical HF-FP32 gallery extraction (`2,400` images) and lossless 53-file S5 raw-score persistence:

| Engineering Parameter | Binding Limit (`R48-C1`) | Forecast (Measured from R46-C1 FP32) |
|---|---|---|
| Cumulative Stage Caps (`S1–S5`, incl. imports, replay & teardown) | **`S1: 360 s`, `S2: 660 s`, `S3: 1,180 s`, `S4: 1,320 s`, `S5: 1,500 s`** | `S1 ~95 s`, `S2 ~420 s`, `S3 ~880 s`, `S4 ~920 s`, `S5 ~980 s` (`~16.3` GPU-min) |
| Hard Wall Cap & Shutdown Margin | **`1,500.0 s` (`25.0` GPU-min)**; `SIGTERM` at `1,470.0 s` (`30 s` margin), `SIGKILL` at `1,500.0 s` | Headroom `~520 s` (`+53%`) |
| GPU Worker & VRAM Ceiling | **Exactly 1 owned A800 GPU worker**; hard ceiling **`16,384.0 MiB` (`16.0 GiB`)** enforced both in-process (`max_memory_allocated` & `max_memory_reserved` synchronized per seed) and externally | Peak `~5.88 GiB` (`< 37%` of cap) |
| External Host-PID Monitoring | Two-phase `+768 / -768 MiB` handshake; `0.5 s` polling (`8.0 s` timeout, `0 UNKNOWN`, `0 ZERO`, `max_gap <= 10.0 s`, `>= 100` positive samples); raw post-exit `snap_after_host_pids`; SHA-256 digests of `external_device_monitor.jsonl`, `external_open_audit.log`, `mount_receipt.txt` | Verified `1,397/1,397` positive in R46-C1 |
| Storage & Attempt Immutability | Immutable attempt-specific `out_dir` & `raw_dir` (`os.makedirs(..., exist_ok=False)`); `~10.5 GB` S5 raw archive (`~3.6 MB` public NPZs `< 2 MB` each) | `331 TB` free PFS (`0.003%`) |
| Rolling 6.00 GPU-h Quota | Remaining before R48: `180.7541` GPU-min (`3.0126` GPU-h); max R48 charge `25.0` GPU-min -> `>= 155.75` GPU-min (`2.596` GPU-h) remaining | 100% within authorized quota |

**Binding Post-Exposure Non-Auto-Retry Rule**: Every failed or aborted attempt is permanently archived in its immutable attempt directory and charged in full to `QUEUE.json`. **Once ANY `ALOI-CONFIRM` outcome, metric, or diagnostic has been written or inspected, a failed execution CANNOT automatically be retried under the same one-shot confirmatory claim**; all failure and exposure evidence must be preserved and externally adjudicated to determine whether any subsequent run can retain confirmatory status.

---

## 10. Dedicated S5 Evidence Archive & Standalone Fresh-Disk Replay Contract (Patch 15)

1. **Lossless S5 Raw Archive (`--raw-dir`, 53 files + 15 wire/meta files, all SHA-256 manifested)**:
   - `gal_clean_fp64.npy` (`(100, 24, 768) float64`, `14.7 MB`);
   - All `45` deduplicated lossless raw score files `raw_scores_{L2,L3,M1}_{60,0_D,0_I}_seed{2401..2405}.npz` (`cal` + `eval` `float64`; lossless deduplication: `wrong_pose/indep_pose` singletons equal `common_pose`, `0_D/0_I` `wrong_pose` equals `common_pose`, `0_D` `indep_pose` equals `common_pose`);
   - All `5` `raw_scores_L2_INT8_60_seed{2401..2405}.npz`;
   - All `10` persisted INT8 framed wire byte streams `int8_l2_seed{2401..2405}_{cal,eval}.wire.bin` + `5` `6,144 B` metadata files `int8_l2_seed{2401..2405}_meta.bin`;
   - `bootstrap_indices_int32.npy` (`(20000, 100) <i4`, SHA-256 `5b8c6692...`);
   - `l2_int8_interleaver_traces.npz` (`frame_u` + `576,000`-slot `traces`).
2. **Public Artifacts (`--out-dir`, external non-self-embedding `sha256_ledger.json`)**: `calibration_policy_freeze_receipt.json`, `confirm_spacing60_per_object.npz` (`< 2 MB`), `confirm_controls_0D_0I_per_object.npz` (`< 2 MB`), `confirm_betas.csv` (`1,110` rows), `confirm_twoaxis.csv` (`270` rows), `confirm_decomp.csv` (`3` rows), `confirm_gates_and_tracks.json`, `confirm_summary.json`, plus supervisor custody receipts (`supervisor_receipts.jsonl`, `mount_receipt.txt`, `external_device_monitor.jsonl`, `external_open_audit.log`).
3. **Standalone Fresh-Disk Replay (`replay_r47_confirm.py`)**: Independently verifies 100% of ledger & 53 S5 raw digests, bootstrap SHA-256, zero unexpected NaN/Inf, **100.00% wire-byte-to-final-metric INT8 replay** across all 5 seeds (`wire.bin` + `meta.bin` + `gal_clean_fp64.npy` -> CRC32 -> dequant -> `feature_avg` score -> INT8 beta refit -> NPZ & `frame_u` & Gate C & 576k interleaver), all `L2 60°` base + alt-pooling beta refits, `0_D/0_I` control lossless deduplication, exact rational Acc1, `calibration_policy_freeze_receipt.json`, `H=4,8,16` scaling, all `3` `confirm_decomp.csv` rows + CIs, all `270` `confirm_twoaxis.csv` rows + CIs + `is_cal_opt_pair`, and `master_decision` with $\max|\mathrm{replay} - \mathrm{reported}| \le 10^{-12}$ and exact categorical/count equality.
