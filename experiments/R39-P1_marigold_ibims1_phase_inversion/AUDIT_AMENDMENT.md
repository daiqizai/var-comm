# R39-P1 Forensic Audit Amendment (`AUDIT_AMENDMENT.md`)

This independent amendment accompanies the untouched original experimental artifacts in `experiments/R39-P1_marigold_ibims1_phase_inversion/` following the independent read-only forensic audit [R39_audit_P1_codex.md](../../rounds/R39/reviews/R39_audit_P1_codex.md) (`gpt-6.3-astra --effort xhigh`, audited HEAD `897f90cf8708d6b44fb4c30df895c3f8eeca00b3`).

## 1. Binding Audit Verdict & Disposition

- **Forensic Audit Verdict**: **`INVALID_BUG_FOUND`** (numerical reproduction verified to `1.11e-16` max discrepancy across 292 reported statistics and 6/6 raw CSV SHA-256 checksums, 120/120 equal-byte codec packets independently replayed, and 3,072/3,072 physical facts independently reconstructed; however, the implementation deviated from the binding binary vote definition on individual predicted-depth ties and used factwise rather than whole-map phase-label permutations).
- **Scientific Disposition (Invariant Across Both Conventions)**: **`FAIL_PREREG_GATES (1/8 PASSED) -> ARCHIVE / DO NOT ADVANCE`**. Only `P6` passes; `P1–P5`, `P7`, and `P8` all fail under both the published implementation and the auditor's strict binding-rule reconstruction.
- **Holdout Isolation**: `PASS_ON_AVAILABLE_EVIDENCE` — `sealed59` (`59` qualifying scenes) has `0` files extracted to disk and `0` model evaluations; remains permanently sealed for `R39-P1`.

## 2. Strict Binding-Rule Sensitivity Analysis (Auditor From-Scratch Recomputation)

The binding specification (`R39_adversarial_review.md`, Section 3.3) defines individual votes as strict binary $A_{j,k} = \mathbf{1}[D_{j,k}(u) < D_{j,k}(v)]$, assigning `0` when $D_{j,k}(u) = D_{j,k}(v)$ (while assigning `0.5` error only to `4–4` ensemble ties). The recorded runner coded `69` individual JPEG ties in `eval16` (`61` in `cal8`) as `T` (`0.5` vote). Recomputing the entire pipeline (including calibration-only fitting/selection, shared `20,000`-rep scene-cluster bootstrap, and `10,000`-rep whole-map coherent phase-label permutation) under the strict binding rule yields:

| Gate / Quantity | Published Implementation | Strict Binary + Whole-Map Reconstruction | Binding Gate Verdict |
|---|---:|---:|:---:|
| **P1** mixed-outcome support | `0/16` scenes (`27` facts) | **`0/16` scenes (`26` facts)** | **FAIL** |
| **P2** concordance `C` (U95) | `0.474914` (`0.634524`) | **`0.545486` (`0.696337`)** | **FAIL** |
| **P3** recoverable HC rate / null | `0.390625%` / `0.022490%` (factwise) | `0.390625%` / **`0.028809%`** (whole-map) | **FAIL** |
| **P4** HCW reduction (abs / rel) | `0.079346 pp` / `7.2626%` | `0.097656 pp` / `8.7912%` | **FAIL** |
| **P5** 80%-cov gain vs `fixed_cal_margin` | `-0.801282 pp` | `-0.801282 pp` | **FAIL** |
| **P6** full-cov deterioration (U95) | `-0.051880 pp` (`+0.018311 pp`) | `-0.073242 pp` (`+0.003052 pp`) | **PASS** |
| **P7** `S_JPEG` | `+0.000415802` | `+0.000396729` | **FAIL** |
| **P8** cal8-selected multistep & gain | `ddim2s_cal_margin` (`-0.854701 pp`) | **`ddim4s_cal_margin` (`-0.702076 pp`)** | **FAIL** |

Crucially, under the strict binding definition, the weak point estimate of confidence concordance reverses direction from `0.4749` to `0.5455` (`> 0.50`), removing even the weak directional hint of inversion.

## 3. Mandatory Reporting, Provenance & Telemetry Qualifications

1. **Pre-execution Git provenance (`G01`)**: Original 6-file lock committed at `e73aa00bb` (`10:16:25 +08:00`) prior to `iBims-1` download (`10:16:51–10:17:24`). Three subsequent runner patches preceded real-scene execution (`eefb5dfbf` CUDA init, `7eee02d1b` official `MarigoldImageProcessor.preprocess` + Stage 0 tolerance increase `2e-3 -> 5e-3`, `897f90cf8` VAE call site). On the successful run, `stage0_equivalence_max_abs_diff = 0.0`. `env_lock.txt` retains the original `e73aa00bb` runner hash (`253c4744...`); final committed runner SHA-256 is `4936d61649206ce15190b319c7af5f33650415605fdb4d260b68dfb8354dc918`.
2. **Cosmetic & population-label corrections to immutable `REPORT.md`**:
   - Lines 16 & 19 display `+-0.80 pp` and `+-0.85 pp`; exact values are **`-0.80 pp`** and **`-0.85 pp`** (mixed-phase is worse than calibrated fixed-phase and calibrated multistep baselines).
   - Lines 25–27 display `all24` origin-zero useful-byte means (`12,056.2` JPEG, `12,264.2` JPEG2000, `12,085.1` WebP) under an `eval16` heading; exact `eval16` useful-byte means are **`12,078.0625 B` JPEG**, **`12,268.1875 B` JPEG2000**, and **`12,114.2500 B` WebP** (all `120/120` packets remain exact `12,288 B`).
   - `peak_vram_nvsmi_pid_mib = -1` in `compute_ledger.json` is a missing-measurement sentinel (`N/A`) rather than a valid MiB figure; verified in-process PyTorch peak memory is `7,387.55 MiB` allocated / `12,062.00 MiB` reserved.
3. **Compute & Stage 0 counter accounting (`G06`)**: Successful-run recorded GPU spans total `597.1923 s` (`9.9532` A800 GPU-min; `630.46 s` including `33.26 s` model loading; well within `1,800 s` cap). The official Stage 0 synthetic pipeline forward is timed in `stage0_equivalence_check` (`1.2751 s`) but omitted from `marigold_unet_evals` (`8,737` recorded vs `8,738` total including official Stage 0 call). Prior aborted pre-execution startup attempts are not aggregated into `compute_ledger.json`.
4. **Scientific mechanism boundary**: While frozen SD2.0 VAE pixel-L1 reconstruction exhibits measurable codec-origin sensitivity (`VAE_S = +1.7617` JPEG, `+0.8499` JPEG2000, `0.0` RGB under geometric boundary cancellation), the empirical fact-level correlation between JPEG `VAE_S` and downstream JPEG depth-ordering `d_0 d_8` is only **`0.01004`** (`0.00082` on JPEG2000). No confidence inversion, causal VAE mediation, Latin-square TTA novelty, or operational superiority is established.
5. **Intake wording (`G03`)**: `sealed59` was screened in memory for both deduplication and physical-fact eligibility (`0` scenes extracted to disk, `0` model evaluations); `DATASETS.csv` has been updated accordingly.
