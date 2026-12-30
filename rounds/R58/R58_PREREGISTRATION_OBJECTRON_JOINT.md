# Pre-Registered Joint Protocol: Non-Turntable Real Multi-View Transfer (R1) & Controlled Receiver Capability Matching (R2) on Google Objectron (`R58-PREREG-OBJECTRON-JOINT-v1.3`)

- **Protocol Version**: `R58_PREREG_OBJECTRON_JOINT_v1.3` (Stage-1 `.pbdata` keypoint-visibility schema amendment after Attempt-1 Stage-1 abort with ZERO blind videos/images/inferences; ZERO changes to any model, weight, beta, bitmap, hypothesis, or MME)
- **Date Locked (UTC / CST)**: `2026-12-30` (BEFORE any download of official Objectron `test` videos/images)
- **Task / Instance / Branch**: `semcom-research-lead` · Instance C · `explore/semcom-lead-20261227`
- **Blind Evaluation Cohort**: **`OBJECTRON-BLIND-EVAL`** (`N = 100` unseen real-world physical objects from official `Google Objectron` `test` split ONLY, `C-UDA-1.0` license, `https://storage.googleapis.com/objectron/`).
- **Physical Absence Guarantee Prior to GO**: Zero official `test` videos, JPEGs, embeddings, or inferences exist on disk prior to independent `xhigh` `GO` approval (`rounds/R58/reviews/R58_audit_go_v4_codex.json`) AND verified Plan-A remote push of this v1.3 amendment.

---

## 1. Scientific Questions, Data Choice, and Shared-Cohort Disclosure

This pre-registration locks **one single joint one-shot blind evaluation** answering the two core external critiques of our `ALOI-BIFURC-CONFIRM` (`R55`) study:

1. **Reinforcement 1 (Non-Turntable Real-Scene Transfer)**: When moving from studio turntable objects (`COIL-100`, `ALOI`) to real cluttered scenes with natural walk-around camera motion, parallax, occlusion, and background variation (`Google Objectron`, `C-UDA-1.0`), does the two-mechanism receiver bifurcation (`LearnedAttn` vs `QualityGate`) persist for in-domain trained heads, and what happens under **zero-shot** transfer of studio-trained (`COIL-100`) heads?
2. **Reinforcement 2 (Controlled Receiver Recognition-Capability Matching)**: In `R55`, `LearnedAttn_COIL` had higher blind 3-view recognition (`Acc3` and `u_3`) and `5.8×–6.2×` more parameters than `QualityGate_COIL`. When two receivers share the **exact same backbone, exact same input views, and exact same parameter count** (`1,052,930` on `VGGT-DINOv2-L`; `921,602` on `DINOv2-B`) and differ by single-view allocation (`2A: R2A_AllView_Matched` vs `R2A_MVOnly`, zero temperature trickery and zero synthetic feature noise), how much of the switching-band and `(Full - Six)` adaptation bifurcation persists? Complementarily, when single-view encoding and calibration are **bit-exact identical** (`2B: ΔAcc1 == 0.0`, `Δu1 == 0.0`), do multi-view-only heads obey Theorem 2's exact algebraic laws (`δK = -2δb + δc`, `δW_signed = δK/(8a)`, `δw_mid = (2δb + 5δc)/(8a)`)?

### Explicit Data-Boundary, Qualification, and Statistical-Dependence Disclosures
- **Dataset & License**: Official `Google Objectron` (`Ahmadyan et al., CVPR 2021`), licensed under `C-UDA-1.0`, streamed directly from `https://storage.googleapis.com/objectron/`. No known explicitly listed pretraining overlap with `DINOv2` or `VGGT-1B` (unlike `CO3Dv2`, `WildRGB-D`, and `GLDv2`).
- **Single-Camera Walk-Around Boundary**: Objectron captures single handheld camera walk-around videos around stationary physical objects with estimated ARKit/ARCore 6-DoF camera poses (not calibrated multi-camera rigs). We explicitly report this as a realistic *simulated distributed multi-view proxy* rather than a synchronized multi-camera hardware testbed.
- **Strict `.pbdata` Frame Qualification & Locked Zero-Substitution Transport Policy (Closing P0-1)**:
  - For each candidate sequence, we parse the first `Sequence.objects` entry with finite 3D `translation` and bind its integer `Object.id` (proto3 default `0`).
  - A frame is admitted ONLY if it has a finite 4×4 `ARCamera.transform`, a distinct `frame_id`, AND an explicit `ObjectAnnotation` whose `object_id == Object.id` with valid visibility `in [0.5, 1.0]` — read from explicit wire field `3` if present, OR computed directly as the in-frame fraction of its `>= 9` projected `AnnotatedKeyPoint.point_2d` coordinates satisfying `0 <= x <= 1`, `0 <= y <= 1`, and `depth > 0` (the exact convention used in real Google Objectron `.pbdata` files, where proto3 field `3` is omitted and visibility is defined from projected 3D box keypoints; unannotated frames and empty annotations without `>= 9` keypoints are strictly rejected!).
  - Over admitted frames, greedy farthest-angle selection requires `K = 9` frames, minimum pairwise 3D angle `>= 10.0°`, and total angular span `>= 50.0°` (`DEV` realized median `min_pair = 12.87° / 12.73°`, `max_span = 91.95° / 92.73°`), forming interleaved disjoint triplets `gal = [0, 3, 6]`, `cal = [1, 4, 7]`, `eval = [2, 5, 8]`.
  - **Strict Separation of Geometric Ineligibility vs. Transport Failure**: Candidate lists per category are ordered deterministically by `SHA-256("R59-OBJECTRON-BLIND-v1/" + seq_id)` after excluding all 200 DEV sequences (verified against frozen bundle hashes before lock acquisition) and the 4 `R57` qualification sequences. Both Stage-1 (`.pbdata`) and Stage-2 (`video.MOV`) retry transient network errors up to `5` attempts with exponential backoff (`--max-time 60s / 240s`). Persistent HTTP/transport or video-decode failure triggers an unconditional fatal `TRANSPORT_ABORT` rather than silently substituting later-ranked candidates — ensuring the selected `100`-object cohort (`11` × 8 categories + `12` `chair`) is **strictly invariant to download speed and file size**.
- **Shared-Cohort Statistical Dependence**: Reinforcements 1 and 2 share the **exact same `N = 100` blind physical objects** and frozen backbone forward pass in ONE joint locked run (zero peeking at R1 before designing R2). Because all four primary endpoints (`O1–O4`) share the same 100 objects across two backbones, they are statistically dependent: we **never** pool backbones into `200` independent samples, and we control family-wise error jointly using **`Holm-4` ($\alpha = 0.05$, one-sided)**.
- **Unmodified Historical Holdouts**: `ALOI-BIFURC-CONFIRM` (`1/1` consumed) is never re-opened; legacy `ALOI-CONFIRM` (`101..200`, `0/1`), `COCO` `128` (`0/128`), and `18/18` historical holdouts remain 100% sealed.

---

## 2. Primary vs. Secondary Regime Selection (Locked on DEV Before Any Test Access)

DEV experiments (`experiments/R58-M12_objectron_dev_lock/r58_objectron_dev_summary.json`) established a clear empirical regime separation:
- **Secondary Clean-Scene Diagnostic (`Objectron-Natural`, zero synthetic noise)**: Frozen `VGGT-DINOv2-L` and `DINOv2-B` already saturate on clean real-world Objectron objects (`Frozen_FA`: `Acc1 = 98.33% / 96.33%`, `Acc3 = 100.00% / 100.00%`, `u3 = 4.602 / 4.596 nat` vs `ln(100) = 4.6052`). In this saturated regime, training a residual head on 100 DEV objects degrades clean representations (`LearnedAttn_OBJ Acc3 = 85.0% / 97.0%`, `R2A_MVOnly Acc3 = 86.0% / 98.0%`). Accordingly, `Objectron-Natural` is pre-registered strictly as a **secondary clean-scene saturation diagnostic**, NOT the primary test of degraded-channel neural fusion bifurcation.
- **Primary Non-Saturated Regime (`Objectron-L2`)**: Applying the standardized `L2` visual degradation (`blur σ=1.40`, `cutout 32×32`, `AWGN σ=0.15`, evaluated across **4 deterministic seeds `2401..2404`** averaged within each object — compared with 2 base seeds in `R54/R55`) brings frozen backbones cleanly into the non-saturated operating band (`Frozen_FA`: `VGGT-L Acc1 = 35.67%, Acc3 = 38.50%`; `DINOv2-B Acc1 = 31.42%, Acc3 = 41.00%`), where multi-view fusion meaningfully lifts recognition (`51.8%–67.0%`). All four primary confirmatory endpoints (`O1–O4`) live strictly in **`Objectron-L2`**.

---

## 3. Frozen Models, Backbone Checkpoints, Policy Bitmaps, and Cost Accounting

All `32` head checkpoints (`4` R54 COIL zero-shot heads + `28` R58 Objectron DEV heads), all `5` external frozen backbone checkpoint/implementation artifacts (`dinov2_wreg_base/model.safetensors`, `config.json`, `preprocessor_config.json`, `vggt_1b/model.safetensors`, `vggt/models/aggregator.py`), all `120` interior calibration temperatures `(β_1, β_2, β_3)` (zero hits on `BETA_CAP = 5000.0`), and all `360` exact rational `H = 16` decision bitmaps (`w_mid_dev` + 8 common weights `w ∈ {0.10, 0.15, 0.18, 0.20, 0.25, 0.30, 0.34, 0.40}`) are frozen strictly on `OBJECTRON-DEV-CALIB` and cryptographically bound via SHA-256 in `experiments/R58-M12_objectron_dev_lock/frozen_objectron_public_manifest.json`.
- **Zero-Refitting Guarantee**: `eval_objectron_blind.py --mode blind_eval_test` cryptographically verifies all 32 head weights, all 5 backbone artifacts, the private bundle, the public manifest, DEV split-list hashes, this pre-registration file's SHA-256, the complete `R58-AUDIT-GO-v3` JSON schema, and the Git-and-remote-verified Plan-A publication receipt BEFORE acquiring the exclusive lock or downloading a single test byte. It directly consumes frozen bitmaps and DEV temperatures with ZERO refitting or re-solving on `OBJECTRON-BLIND-EVAL`.
- **Visible Information & Exact Parameter/Overhead Accounting**: Forward channel carries 3 packets per block (`AAA` vs `AAB` on view pair `110`, identical forward packet/symbol count across all adaptive and static policies). Reverse feedback overhead is explicitly separated: `Static_dev` (`0` bits), `1-bit action feedback` (requires receiver-side `w` & utility table), `6-bit D = N_1 - N_2` (33 states at `H=16`), `Six` (`194,769` states, 18 bits raw), and `Full (D, E)` (`289` exact sufficient states, 9 bits raw). Exact receiver head parameter counts: `Frozen_FA: 0`, `QualityGate: 180,994 / 148,226`, `LearnedAttn / R2A: 1,052,930 / 921,602`, `2B SingletonResidualEncoder f_1: 526,081 / 394,753` (on `VGGT-L D=1024 / DINOv2-B D=768`).

---

## 4. Pre-Registered Primary Confirmatory Family (`O1–O4`, Joint `Holm-4`, `α = 0.05`, One-Sided)

**Primary Metric**: Paired object-level log-utility adaptation contrast at `H = 16`, view pair `110`, with each receiver evaluated strictly at its own DEV-frozen switching midpoint `w_mid_dev`:
$$
\Delta_j(\mathrm{Full}-\mathrm{Six}) = \Bigl[\bar{U}_j(\mathrm{Full}; R_1, w_{\mathrm{mid},1}^{\mathrm{dev}}) - \bar{U}_j(\mathrm{Six}; R_1, w_{\mathrm{mid},1}^{\mathrm{dev}})\Bigr] - \Bigl[\bar{U}_j(\mathrm{Full}; R_2, w_{\mathrm{mid},2}^{\mathrm{dev}}) - \bar{U}_j(\mathrm{Six}; R_2, w_{\mathrm{mid},2}^{\mathrm{dev}})\Bigr],
$$
reported in **`mnat` (`10^-3 nat` — calibrated log-probability utility difference, NEVER accuracy percentage points)**. Inference uses exact dyadic-scaled integer paired object-level sign-flip permutation (`100,000` draws, seed `20261259`) and exact integer-multiplicity object-level bootstrap (`20,000` draws, seed `20261259`) over the `N = 100` unseen physical objects, with 100% exact rational `Holm-4` adjudication.

| Endpoint | Role & Backbone | Contrast (`R1 − R2`) | Regime | DEV Observed `Δ(Full−Six)` [Rehearsal 95% CI] | Pre-Registered `MME` | One-Sided Direction |
|---|---|---|---|---|---|---|
| **`O1`** | R1 Transfer (Primary: `VGGT-DINOv2-L`) | `LearnedAttn_OBJ − QualityGate_OBJ` | `Objectron-L2` | `+3.322 [+1.541, +5.191] mnat` | **`+1.00 mnat`** | `> 0` |
| **`O2`** | R1 Transfer (Replication: `DINOv2-B`) | `LearnedAttn_OBJ − QualityGate_OBJ` | `Objectron-L2` | `+1.952 [+0.445, +3.448] mnat` | **`+0.50 mnat`** | `> 0` |
| **`O3`** | R2A Matched-Param Sensitivity (Primary: `VGGT-DINOv2-L`) | `R2A_AllView_Matched − R2A_MVOnly` | `Objectron-L2` | `+8.070 [+4.836, +11.266] mnat` | **`+2.00 mnat`** | `> 0` |
| **`O4`** | R2A Matched-Param Sensitivity (Replication: `DINOv2-B`) | `R2A_AllView_Matched − R2A_MVOnly` | `Objectron-L2` | `+5.468 [+1.674, +9.260] mnat` | **`+1.50 mnat`** | `> 0` |

### Binding Adjudication Rules (`O1–O4`)
For each endpoint $k \in \{1,2,3,4\}$, exact rational adjudication assigns:
- **`CONFIRMED`**: `p_Holm4_1s <= 1/20` **AND** exact bootstrap 95% CI lower bound `> 0` **AND** exact dyadic mean `>= MME_k`.
- **`BELOW_MME_OR_UNDERPOWERED`**: Exact mean `> 0` but fails `p_Holm4_1s <= 1/20`, `CI_lo > 0`, or `< MME_k`.
- **`FALSIFIED_OR_REVERSED`**: Exact mean `<= 0`.
- **Separation of Endpoint Significance vs. Mechanism Attribution (`O3, O4`)**: Clearing `O3` / `O4` confirms that the frozen matched-parameter `R2A_AllView_Matched` checkpoint yields larger higher-order adaptation than `R2A_MVOnly` on unseen real-world objects, while causal/mechanism attribution remains strictly bounded by Section 5 below!

---

## 5. Strict Upholding of `R57-M2` `DEV_MATCH_TARGET_UNMET` Ceiling & Mutually Exclusive Out-of-Sample Diagnostics (Closing P0-3)

Per `experiments/R57-M2_capacity_match_design/CAPACITY_MATCH_DESIGN.md` Section 2.4, we transparently record the exact DEV selection outcome (`Objectron-L2`, `N = 100` `DEV-cal` objects):
- **`VGGT-DINOv2-L`**: Deterministically selected contrast-preserving checkpoint **`ep16_lam2.0_dp0.10`** (`1,052,930` params, identical to `R2A_MVOnly`):
  - `ΔAcc3_dev = -0.25 pp` (`57.00%` vs `57.25%`), observed paired bootstrap 95% CI `[-6.75, +6.00] pp`; `Δu3_dev = -0.0985 [-0.2221, +0.0225] nat` (exceeds `0.05 nat` utility-match benchmark); `ΔAcc1_dev = +10.08 [-0.67, +20.83] pp`.
- **`DINOv2-B`**: Deterministically selected contrast-preserving checkpoint **`ep18_lam2.0_dp0.10`** (`921,602` params, identical to `R2A_MVOnly`):
  - `ΔAcc3_dev = +0.00 pp` (`51.75%` vs `51.75%`), observed paired bootstrap 95% CI `[-5.50, +5.50] pp`; `Δu3_dev = +0.0174 [-0.1288, +0.1685] nat` (within `0.05 nat` point criterion); `ΔAcc1_dev = +6.00 [-2.42, +14.50] pp`.
- **Mandatory Attribution Ceiling (`UNMATCHED_SENSITIVITY_ARM`)**: Because `0/20` checkpoints satisfied the pre-registered `R57-M2` `[-4.0, +4.0] pp` DEV TOST CI bound on either backbone (observed paired bootstrap 95% CI half-widths `±5.5–6.4 pp`), **both `R2A_AllView_Matched` arms strictly retain the `R57-M2` designation `UNMATCHED_SENSITIVITY_ARM (DEV_MATCH_TARGET_UNMET)`**. We do NOT relax `R57-M2`'s TOST rule post-hoc, and we NEVER claim formal 3-view equivalence or unconditional causal isolation!
- **Mutually Exclusive Out-of-Sample Recognition-Balance Diagnostics (Exact Partition of $\mathbb{R}^2$ over `(ΔAcc3_eval, Δu3_eval)`)**:
  On `OBJECTRON-BLIND-EVAL`, independently of `O3/O4` significance, we classify the observed blind 3-view recognition balance into **three strictly mutually exclusive, exhaustive diagnostic cells**:
  1. **`DIAG_TIGHT_POINT_BALANCE`**: `|ΔAcc3_eval| <= 3.0 pp` **AND** `|Δu3_eval| <= 0.15 nat` (pointwise close 3-view accuracy and utility on unseen real scenes, with full paired 95% CIs disclosed; still explicitly labeled `UNMATCHED_SENSITIVITY_ARM`, NOT formal TOST equivalence).
  2. **`DIAG_CONSERVATIVE_MV_HIGHER`**: `(ΔAcc3_eval <= 0.0 pp AND Δu3_eval <= 0.0 nat)` **AND** `(ΔAcc3_eval < -3.0 pp OR Δu3_eval < -0.15 nat)` — strictly conservative against higher-`Acc3`/`u3` confounding because `R2A_AllView_Matched` is weakly/strictly *below* `R2A_MVOnly` on BOTH 3-view accuracy and calibrated 3-view log-utility simultaneously.
  3. **`DIAG_MIXED_OR_ALLVIEW_HIGHER`**: Complement of cells (1) and (2) — i.e., `ΔAcc3_eval > +3.0 pp`, OR `Δu3_eval > +0.15 nat`, OR conflicting signs where one metric exceeds `0` while the other falls below `-3.0 pp` / `-0.15 nat` (e.g., `(+4.0 pp, -0.16 nat)` and `(-4.0 pp, +0.16 nat)` BOTH map unconditionally to `DIAG_MIXED_OR_ALLVIEW_HIGHER`!).

---

## 6. Pre-Registered Secondary Families & Diagnostics (Separate Multiplicity)

1. **Zero-Shot Studio-to-Real Domain-Shift Reversal (`ZS1–ZS4`, one-sided `< 0`, exact rational `Holm-4`)**:
   - Predicting `LearnedAttn_COIL − QualityGate_COIL < 0` on `VGGT-L L2` (`ZS1`, DEV `-3.459 mnat`), `DINOv2-B L2` (`ZS2`, DEV `-1.728 mnat`), `VGGT-L Natural` (`ZS3`, DEV `-14.206 mnat`), and `DINOv2-B Natural` (`ZS4`, DEV `-0.877 mnat`).
2. **Mechanism Geometry & Negative-Curvature Root-Reversal Diagnostics (`Objectron-L2`)**:
   - Report paired object-level `ΔK`, bootstrap `ΔW`, bootstrap `Δw_mid`, and individual receiver `K`, `W`, `w_mid` on `OBJECTRON-BLIND-EVAL` for `O1–O4`.
   - Specifically test whether **`R2A_MVOnly` on `VGGT-L L2`** preserves **negative third-order finite difference ($K < 0$, reversed switching-root ordering $w_E > w_O$)** out-of-sample (`DEV: K = -0.2780`), explicitly noting that $K < 0$ establishes reversed root ordering and does NOT establish global supermodularity (indeed DEV `VGGT-L R2A_MVOnly` satisfies $u(3) = 3.2596 < u(1) + u(2) = 4.0931$).
3. **Common Operating-Weight Grid (`w ∈ {0.10, 0.15, 0.18, 0.20, 0.25, 0.30, 0.34, 0.40}`)**:
   - For `R1_NewDomain`, `R2A`, and `R1_ZeroShot`, report `Full−Six`, `Δ(Full−Six)` [95% CI], and `ΔU_Full` at every common weight, explicitly documenting any sign reversals or zero-crossings.
4. **Intervention `2B` (`Exact-Iso-1V`) Algebraic & Empirical Verification**:
   - Unconditionally enforce `max |ΔAcc1| == 0.0` and `max |Δu1| <= 1e-12` on `OBJECTRON-BLIND-EVAL` across `R2B_Fix1V_FA`, `R2B_Fix1V_QG`, and `R2B_Fix1V_Attn`, and verify exact Theorem 2 residuals (`delta_K_err`, `delta_W_signed_err`, `delta_wmid_err`) plus `Acc3`/`u3` differences.
5. **Policy Hierarchy (Including Persisted Oracle), 6-bit `D` Retention, Cross-Backbone Concordance & Clean-Scene `Objectron-Natural`**:
   - Persist `full`, `six`, `d`, `static`, and `oracle` per-object utilities in `per_object_utilities.npz` and `summary.json`, plus cross-backbone concordance on `O1/O2` and `O3/O4` and complete `Objectron-Natural` diagnostics.

---

## 7. Pre-Unseal Gate, Exact GPU Ledger, and Abort / Integrity Protocol

- **Required Pre-Unseal Gates (ALL Unconditionally Enforced Before Lock Acquisition)**:
  1. Cryptographic verification of private bundle, public manifest, all `32` head checkpoints, all `5` external backbone artifacts, DEV split-list hashes, and this pre-registration SHA-256 (`0` boundary-hit temperatures).
  2. Verified GPU rehearsal on `OBJECTRON-DEV-CALIB` (`max_abs_diff == 0.0`, v2 hardened script eval wall `41.75s = 0.6958 GPU-min`, full wall `75.65s = 1.2608 GPU-min`, peak VRAM `1.80 GiB <= 20.0 GiB`).
  3. All pure-CPU protocol, direct bitmap-bit tamper, `.pbdata` missing-annotation/mismatch rejection, malformed-GO rejection, mutually exclusive `R2A` partition, and `R49 Gate-C` immunity tests pass (`test_r58_protocol.py`).
  4. Independent read-only `xhigh` audit (`rounds/R58/reviews/R58_audit_go_v4_codex.json`) satisfies exact complete schema (`audit_id == "R58-AUDIT-GO-v4"`, `binding_verdict == "GO"`, `p0_blockers == []`, `p1_findings` list, `p2_notes` list, `blind_test_physically_absent == true`, `rehearsal_max_abs_diff == 0.0`, matching `preregistration_sha256`, `manifest_sha256`, `bundle_file_sha256`).
  5. Verified Plan-A publication receipt (`--publish-receipt-json`) validated unconditionally against Git (`refs/semcom_publish/c_head == published_sha`, exact blob SHA-256 match inside `<published_sha>` tree for this preregistration, `frozen_objectron_public_manifest.json`, and `eval_objectron_blind.py`, rejecting all-zero or historical SHAs) AND against remote `origin/explore/semcom-lead-20261227` via `git ls-remote` BEFORE running `--mode blind_eval_test`.
- **Exact GPU Budget & One-Shot Failure Policy**: Reconciled in `experiments/R58-M12_objectron_dev_lock/r58_gpu_ledger_receipt.json`: cumulative `C-R53-VERIFY-01` usage through R58 is **`27.7921 / 60.0000` GPU-min**, leaving **`32.2079` GPU-min (`53.68%`)** — `> 46×` the measured `0.6958` GPU-min rehearsal eval runtime.

---

## 8. Transparent Stage-1 `.pbdata` Schema Amendment & Preserved Attempt-1 Abort Record (`v1.3`)

During Attempt 1 (`2026-12-30T10:28:04Z`), `eval_objectron_blind.py` passed all cryptographic pre-lock gates, created `OBJECTRON_BLIND_EVAL_ATTEMPT_1_LOCK.json`, and aborted in Stage-1 `.pbdata` parsing (`RuntimeError: Insufficient geometrically qualified test objects for bike: 0/11`) before downloading a single `video.MOV` or running a single inference (`0` videos downloaded, `0` JPEGs decoded, `r59_objectron_blind_test/objects/` empty, `0.0` GPU-min, `0` evaluation metrics observed). Inspection strictly on official DEV `train` `.pbdata` files (`bike/batch-9/37`, `chair/batch-12/46`, `camera/batch-5/41`) proved that real Google Objectron `.pbdata` annotations omit wire field `3` (`0/339` frames) and encode visibility via 9 projected `AnnotatedKeyPoint.point_2d` coordinates (`339/339` frames). This `v1.3` amendment preserves `OBJECTRON_BLIND_EVAL_ATTEMPT_1_LOCK.json` untouched alongside permanent public record `experiments/R59-BLIND_objectron_joint_eval/ATTEMPT_1_ABORT_RECEIPT.json`, fixes ONLY `parse_pbdata_strict` (verified on both synthetic counterexamples and real DEV `bike/batch-9/37.pbdata`), leaves ALL 32 weights, 5 backbone hashes, 120 betas, 360 decision bitmaps (`bundle_file_sha256: 121e828062eb3bded9c2df4449a6f3e949ae03821f94f8138b7937abdcfa0402`), hypotheses, MMEs, and seeds 100% UNCHANGED, and authorizes the single recovered execution under `OBJECTRON_BLIND_EVAL_ATTEMPT_2_RECOVERED_LOCK.json` after independent `R58-AUDIT-GO-v4` certification and Plan-A sync.
