# Round 12 — Cycle-3 Concentrated Challenge Dossier (`R12-REV`)

## Hostile Auditor Mandate

You are the **independent hostile auditor** for **Round 12 (Cycle 3, Round 4 — Concentrated Challenge of Cycle-3 Survivors)**, matching our strict Round-4 and Round-8 Cycle-end audit protocol.

### Cycle-3 Background (Honest Full Audit of R9–R11)
- **Round 9**: `2/7` candidates ran full Phase-4 DEV experiments and independent audit (`R9-AUDIT`):
  - **`R9-P1` (Executable Consequences as Semantic Redundancy)**: Killed on original `E > C` gate (`5/7` PASS), **YET discovered the strongest real-benchmark positive separation of the entire 11-round program**: in the sub-MDS regime (`4b < 8b`) on the 16-counter ring, `State-Blind P (GF(16) 63.47%) / S (Canonical Syntax 64.05%) / Best State-Blind Classical (65.25%)` **`<`** `Random Execution Hash E (93.13%, +29.65 pp)` **`<`** `Structured Execution-Aware C_active_rank (96.65%, +33.17 pp vs P, +3.52 pp vs E)`. On **REAL `BFCL-V3-MT-BASE-DEV120`** (27 `GorillaFileSystem` clusters, 524 erasure masks), `E` beat `S/P` by `+8.1–9.2 pp` (1-err 4/8b) and `+14.6–25.7 pp` (2-err 4/8b).
  - **`R9-P2` (Diffusion Probability-Flow Order Reversal)**: Killed on primacy-to-recency reversal (`6/8` PASS, full 16,384-source RK45 verified), **YET proved**: raw-state recency reversal is an evidence-unit confound (`6.25×` log-odds scaling), while calibrated equal-log-odds evidence undergoes reverse-ODE expansion $\ge \sigma_1/\sigma_2 = 2.5\times$, creating massive monotonic primacy (`+47.47 pp`, `-70.23 pp` rare-fact FNR swing) plus genuine 2D nonseparable interaction (`+5.475 pp`) absent from exact Bayesian fusion (`0/16,384`).
- **Round 10 (`0/7` Advance)** & **Round 11 (`0/7` Advance)**: Both rounds produced mathematically verified toy constructions whose practical claims were defeated by stronger equal-resource classical baselines (`R10`: 4-bit causal differential/Polar, same-ACK myopic DP uniform contraction $\le 0.9341$, classical MBO `0.023%` match, logistic compatibility identity `6.66e-16`, pairwise co-access absorption; `R11`: multi-vector block source coding `D=2.6766`, 5-bit COVQ cardinality collapse, W2-OT posterior-mean coupling, source-side function coding + MDS, fixed mixed-confidence reveal `AD`, and 3-note cross-note spread packed-repetition).
- **Locked Holdouts**: All **16** clean confirmation holdouts (including `BFCL-V3-MT-BASE-CONFIRM80`, 80 sessions / 75 clusters, 0 ID / 0 config / 0 ground-truth overlap with DEV120) remain **100% untouched (`0/16` opens)**!
- **Remaining Rolling GPU Budget**: `5.53` / `6.00` GPU-hours (`92.2%` unused); idle A800 GPUs (`GPU 1` & `GPU 3`, `60.5 GiB` VRAM each) + locally cached frozen `sd15_fp16` & `dinov2_wreg_base` available if genuinely justified!

### Your Decision Authority for Each of the 3 Cycle-3 Challenges (`R12-C1`, `R12-C2`, `R12-C3`)
For each challenge below, issue one explicit verdict:
- **`APPROVE_DEV_RUN`** (with exact, non-negotiable, quantitative **pre-registered PASS/KILL gates**, exact lethal baselines, exact independent units, exact statistical tests, and explicit compute budget), OR
- **`REVISE_GATES`** (specify exact mandatory revisions before running), OR
- **`KILL_NOW`** (if mathematically flawed, classically absorbed, or empirically uninformative before spending a single compute cycle!).

**Holdout Locking Rule**: Explicitly rule whether **ANY** candidate may enter a two-stage locked confirmation on its sealed holdout ONLY AFTER passing 100% of DEV gates + independent audit (`R12-AUDIT`), OR whether **ALL confirmation holdouts must remain strictly sealed (`0/16`)** pending DEV results!

**Python Check Requirement**: Verify any mathematical/baseline checks in memory using `$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python` (NEVER write to `/tmp`; root `/` is 100% full).

---

## Challenge `R12-C1` (from `R9-P1`): Sub-MDS Execution-Equivalence Coding Across Full Multi-API `BFCL-V3-MT-BASE-DEV120` — Direct State-Delta Compression, Stale-State Boundary, & Structured vs Random-Hash Hierarchy

### Reframed Scientific Question (Correcting R9-P1's Broken `E > C` Claim)
In real multi-turn executable tool-calling communication below the MDS syntax-recovery threshold (`b < b_MDS`):
1. Does **execution-aware sub-MDS coding** (both random execution-outcome hash `E` AND structured execution-aware equivalence-class/active-call coding `C_exec`) retain a large, statistically significant advantage over **ALL state-blind classical baselines** (`S` canonicalized syntax, `P` systematic GF($2^m$) parity, causal differential/nonlinear block coding) across **ALL executable API classes in `BFCL-V3-MT-BASE-DEV120`** (not only the 27 `GorillaFileSystem` clusters tested in R9-P1)?
2. **LETHAL NEW BASELINE — Direct Post-State Delta Compression (`Delta-State`)**: Since the sender ALREADY knows initial state $s$ and executes the tool sequence $T(s) \to s'$ locally, why transmit the tool-call sequence + execution redundancy at all instead of directly transmitting a **compressed post-execution state diff $\Delta s = \text{diff}(s, s')$** protected by standard MDS parity?!
   - Hypothesis to test empirically on real BFCL sessions: Does $\Delta s$ beat tool-call coding whenever state changes are small (e.g., boolean/scalar API fields in `VehicleControlAPI`/`MathAPI`/`TradingBot`), whereas tool-call + execution-equivalence coding wins when a compact command produces a large state delta (e.g., copying/creating/moving files or bulk operations in `GorillaFileSystem`) — OR does `Delta-State` crush tool-call coding across the board?!
3. **Stale/Uncertain Initial State Stress Test & Sync-Bit Cost**: In R9-P1 (`B1.5`), mismatched initial state $s_{\text{wrong}}$ hurt `E`. Measure the exact operational break-even state-mismatch rate $\delta^*$ where execution-aware coding loses to state-blind GF($2^m$) MDS, AND charge explicit state-sync hash bits when receiver state must be verified!
4. **Compute & Latency Accounting**: Measure exact sender sandbox execution time, receiver candidate-repair search time (exact candidate pool size vs bounded top-$M$ beam), and exact bit budgets including any headers.

### Proposed Data & Resource Plan
- **DEV Dataset**: Full physically isolated `BFCL-V3-MT-BASE-DEV120` (120 real multi-turn sessions / 115 clusters, Apache-2.0; inspect how many non-`GorillaFileSystem` executable Python API environments are actually present and runnable deterministically!).
- **Locked Holdout**: `BFCL-V3-MT-BASE-CONFIRM80` (80 sessions / 75 clusters, 0 ID / 0 config / 0 gt overlap) — **STRICTLY UNTOUCHED** during DEV via `sys.addaudithook`.
- **Compute**: CPU-only ($\le 20$ wall-min, `0.00` GPU-min).

### Hostile Questions for `R12-REV`
1. Is the **Direct Post-State Delta (`Delta-State`) baseline** a true existential killer of `R12-C1`, or does comparing `bit_len(Delta-State)` vs `bit_len(Tool-Calls + Exec-Tag)` across real BFCL APIs yield a crisp, publishable operational phase boundary?
2. Should `R12-C1` advance as **`APPROVE_DEV_RUN`**? If so, define the **exact non-negotiable pre-registered gates (`C1-G1..G7`)** including `Delta-State` comparison, structured `C_exec` vs random hash `E` vs best state-blind classical, stale-state break-even $\delta^*$, bounded-decoder compute parity, and multi-API cluster bootstrap!
3. If `R12-C1` passes 100% of DEV gates AND independent `R12-AUDIT`, should it be authorized for a **strictly locked one-shot confirmation on `BFCL-V3-MT-BASE-CONFIRM80`**, or should confirmation remain deferred?

---

## Challenge `R12-C2` (from `R9-P2`): Calibrated Early-vs-Late Evidence Primacy & ODE-Expansion Compensation in a Real Neural Conditional Diffusion Receiver

### Scientific Question
In `R9-P2`, on an exact 2D coupled Gaussian-mixture probability-flow ODE, calibrated equal-log-odds evidence exhibited massive early-arrival primacy (`+47.47 pp`, `-70.23 pp` rare-fact FNR swing) and genuine nonseparable cross-coordinate interaction (`+5.475 pp`), whereas exact Bayesian fusion had `0` order sensitivity.
Does this **calibrated equal-information early-vs-late packet arrival primacy law** actually transfer to a **real trained neural conditional diffusion/flow receiver** over a burst-order erasure channel (identical total bits, identical average reliability, changing ONLY whether clean semantic conditioning arrives early at high noise $\sigma_1$ vs late at low noise $\sigma_2$), AND does **exact ODE-expansion guidance compensation** (rescaling guidance weight by the predicted expansion ratio $\sigma_2/\sigma_1$) eliminate the order asymmetry — or does nonlinear neural score coupling leave an irreducible order-dependent factual gap?

### Critical Experimental Architecture Choice (Need Hostile Ruling!)
We have two candidate real-model testbeds (both using idle A800 GPU 1/3, $\le 15$ GPU-min total):
- **Option 1 — Frozen Pretrained `SD1.5` (`sd15_fp16`)**: Inject calibrated conditioning early vs late during DDIM denoising on clean verifiable prompts/scenes (using frozen `DINOv2` or object/color/spatial verifiers).
  - **Known Severe Risk (from `R1-P3`)**: Frozen `SD1.5` previously proved nearly blind (`-0.0174%`) to fine local conditioning cues, AND calibrating *exact equal log-odds* in `SD1.5`'s 768D CLIP cross-attention / 4×64×64 latent space is notoriously vulnerable to evidence-unit confounds (the exact confound `R9-P2` exposed!).
- **Option 2 — Freshly Trained Lightweight Neural Conditional Diffusion / Rectified-Flow Receiver on a Clean Verifiable Structured Dataset (e.g., Fresh External Writer-Grouped `FEMNIST` `flwrlabs/femnist` BSD-2-Clause OR Controlled Multi-Attribute Structured Binary/2D-Shape-Count Images)**:
  - Train a real neural U-Net / DiT-small conditional diffusion/flow model from scratch (~3–5 GPU-min on A800!) where we can (a) **calibrate exact equal single-step Fisher information / log-odds** via an audited calibration set (with exact likelihood verification!), (b) evaluate **objective verifiable ground truth** (exact held-out writer character class, exact hole/component count, exact spatial relation — ZERO CLIP/PSNR proxy!), and (c) directly compare against **exact ODE-expansion-compensated guidance** AND **exact static Bayesian classifier / posterior-mean predictor** on identical channel traces!

### Hostile Questions for `R12-REV`
1. Is **Option 1 (`SD1.5`)** fatally vulnerable to evidence-unit calibration confounds, making **Option 2 (fresh trained neural diffusion/flow on clean writer-grouped `FEMNIST` or verifiable multi-attribute images)** strictly superior — OR is `R12-C2` itself **classically trivial** because a receiver that *buffers* the late packet and restarts/conditions a fast flow model (or simply runs an equal-compute classifier + late conditioning) eliminates early-vs-late burst asymmetry completely?!
2. **LETHAL BASELINE CHECK**: In a streaming communication channel, why would a diffusion receiver *commit* to integrating from $\sigma_1$ before receiving the late packet instead of either (a) waiting for both packets before running 1-pass/few-step diffusion (charging the exact latency!), or (b) running **exact Bayesian fusion in conditioning space + unconditional/single-pass generation**?! Explicitly test whether `R12-C2` survives this causal-latency / compute-matched baseline — if NOT, **`KILL_NOW`**!

---

## Challenge `R12-C3` (from `R11-A1` + `R8-C3`): Real Foundation-Model (`DINOv2-wReg`) Empirical Audit of Single-Frame VQ Codebook Scaling on Verifiable Chart Ranking

### Scientific Question
In `R11-A1`, exact rational subset DP proved globally optimal 1-vector Euclidean VQ ($K=4\to 8$) can drop distortion `-73.8%` while worsening exact posterior winner Brier from `0 -> 0.25`. In `R11-REV`, multi-vector block coding pierced the 1-vector frontier (`D=2.6766, R=0`), and tiny 8×8 `sklearn` digits showed monotonic improvement (`K=4..128`), leaving open whether **real single-frame visual tokenizers over frozen foundation-model embeddings (`DINOv2-wReg-B`, 768D) on real verifiable chart-ranking datasets (`vikhyatk/figureqa` or `CHARTQA-TBL-DEV1056`)** ever exhibit non-monotonic relational semantic destruction as $K$ grows — OR whether natural foundation-model geometry eliminates the pathology monotonically (generalizing Cycle-2 Law 8 from linear PCA to nonlinear VQGAN/k-means tokenizers)!

### Critical Hostile Questions for `R12-REV`
1. Given that `R11-REV` ALREADY proved asymptotic block coding beats single-vector VQ (`2.6766` inside `+10%`) AND `R8-C3` already proved natural image PCA exhibits `0/128` reversals, does running a fast (~3 GPU-min + 5 CPU-min) empirical audit on real `DINOv2-wReg-B` embeddings of real charts (`vikhyatk/figureqa` fresh external DEV split) carry genuine high scientific value (discriminating real foundation-model VQ pathology vs universal natural-geometry monotonicity), OR is it low-value redundancy that should be **`KILL_NOW`** to focus 100% of Round 12 compute on `R12-C1` (and `R12-C2` if approved)?
2. If approved, specify exact pre-registered PASS/KILL gates (including k-means restart stability, nested RVQ, PCA whitening, low-margin vs high-nuisance stratification, and chart-clustered 95% CIs).
