# Round 8 — Cycle-2 (Rounds 5–7) Concentrated Hostile Challenge Audit Dossier (`R8-REV`)

You are an **independent, brutally honest hostile research auditor** conducting the **Round 8 (Cycle 2, Round 4) Concentrated Challenge Audit** on the **3 remaining unresolved Cycle-2 research fronts** from Rounds 5–7.

## Context of What Was ALREADY Killed in Cycle 2 (DO NOT resurrect killed mechanisms!)
Across Rounds 5–7 (6 independently audited dev experiments, `0/15` locked confirmation holdouts touched):
- **`R5-P1`** (Channel-Conditioned Visual Context Retrieval on `LEVIR-CD` & `OSCD`): **KILLED** (`2/5` gates — beat blind syndrome codes by `+41.6–43.7 pp`, but empirical conditional entropies `0.59–0.91` sat above `h=0.50`, building-change F1 stayed weak `0.094->0.102`, and shared ACK metadata dropped incremental feedback gain to `0.000 pp`).
- **`R5-P2`** (Abandoning Successive Refinement on `ChartQA` & `CelebA`): **KILLED as charged low-bit switching** (`3/6` gates — proved real-data non-refinability `+6.59/+11.44 pp` & exact law $G_{\text{switch}} = G_{\text{refine}} - \Delta_{\text{pred}} - \Delta_{\text{bit}}$, where `+1` forward bit overwhelmed charged switching at `2/4` bits; **HOWEVER, `R5-AUDIT` confirmed that FREE-ACK equal-rate switching survived graded continuous/ordinal losses**: `ChartQA Hamming +1.64 pp`, `Rank +1.02 pp`, `CelebA Hamming +3.03 pp`, all 95% LB > 0!).
- **`R6-P1`** (Stereo Phase Coherence in Frozen `SD1.5` KL-f8 VAE on `MIDD2014-Q-DEV8`): **KILLED** (`2/8` gates — anti-aliased stride-8 control kept `48.8%/149.7%` amplitude; RAFT held-out harmonic $R^2=-0.290$; equal-bit disparity-compensated predictive coding `D` crushed `P` by `-143%..-199%`).
- **`R6-P2`** (Receiver-Directed 6-DoF Pose Observability via Global Covariance Eigenvector on `TUM-RGBD-DEV5`): **KILLED** (`3/10` gates — all 18 directional feedback arms lost `-5.8%..-9.2%`; **`R6-AUDIT` proved even free `Oracle-FullRx` lost `-19.1% / -15.1%` at 256/512b even after exact layout matching & restoring erased tiles** because linearized high-leverage selection nearly doubled GT-aligned missing-map misses `8.07% vs 4.50%` and ICP failures `9.67% vs 4.33%`!).
- **`R7-P1`** (Failure Correlation Reverses Distributed Feature Factorization on `STEREO-R7-DEV14`): **KILLED** (`3/9` gates, `2/9` on M14-only — proved correlated-Gaussian boundary $\rho^*=0.111$ where only `2.44%` single-view leakage kills the low-$q$ reversal; real stereo had `14.3–16.3%` leakage so single-receipt states `10/01` drove `98.31%` of low-$q$ interaction advantage).
- **`R7-P2`** (Conditional Value of Age on 21-Participant `UCIHAR-DEV21`): **KILLED** (`2/7` gates — old beats fresh at $p=0.995$ only in a $\le 15^\circ$ alignment cone; on real data $C(0.995)=+0.000079$, uncompressed fresh beat 32b old on `21/21` participants, and full-history `Classical-CondGauss-RemoteRD` crushed adaptive by `-90.31%`).

---

## Your Hostile Audit Mandate for Round 8 (`R8-C1`, `R8-C2`, `R8-C3`)

Only **THREE** unresolved scientific hypotheses survived Cycle-2's empirical triage as genuinely untested open questions (one from R5+R6, one from R6-AUDIT, one from R7-REV's reserve theory). For EACH of `R8-C1`, `R8-C2`, `R8-C3`, you MUST:
1. **Audit data hygiene, hidden costs, and prior-art absorption** (check every bit, header, free ACK timing, frozen backbone leakage, and classical baseline!).
2. **Verify all analytical claims in Python** and flag any hidden flaw!
3. **Construct the SINGLE DEADLIEST equal-resource classical/adaptive baseline**!
4. **Render an explicit ruthless verdict for EACH candidate**:
   - **`KILL_NOW`** (if mathematically broken, trivially absorbed by classical baseline, or hopeless on real data — DO NOT spend compute!), OR
   - **`RUN_DEV_WITH_HARDENED_GATES`** (if and ONLY if a concrete, cheap, falsifiable real-data test can decisively resolve the open question — provide exact non-negotiable PASS/KILL gates using simultaneous 95% cluster-bootstrap CIs and strict zero-holdout-access rules! **Advance at most 2**!).

---

## Candidate `R8-C1`: Free-ACK High-Rate Continuous Multi-Task Non-Refinability vs Sample-Adaptive Classical Progressive RD
*(Origin: `R5-P2` audited positive free-ACK graded-loss survival + `R6-Blind-4` preserved theoretical fallback)*
- **Core Open Question**: Using **ONLY zero-extra-bit causal transport ACK history** (same free transport ACKs already visible to every protocol!) at realistic continuous neural bitrates (`128/256` and `256/512` bits) under **continuous MSE loss** with **IDENTICAL task weights across channel regimes**, can a **history-switched continuous neural/latent representation** beat NOT ONLY history-independent Matryoshka/progressive codecs (`2612.29112v1`) BUT ALSO a **strong classical conditional progressive transform codec (`DP-Progressive-RD`) that ALSO receives the exact same free ACK history**?!
- **Critical Mathematical & Baseline Tension (from `R6-REV`)**:
  - In `R6-REV`, `Blind-4` was rejected as originally proposed (`28/40`) specifically because on independent Gaussian tasks (`128/256` -> `-25.27%` envelope gap; `256/512` -> `-16.19%`), **ordinary history-conditioned linear PCA/progressive RD scheduling** already gets the entire history-switching gain!
  - **What remains UNTESTED**:
    1. Does real multi-task visual/tabular data (e.g., frozen `DINOv2` features predicting TWO real continuous dense targets — e.g., **real depth/disparity + continuous appearance/color** on `STEREO-R7-DEV14` or **continuous multi-attribute regression** on `CelebA`/`ChartQA`) actually exhibit **large free-ACK non-refinability** even under **moderate truncation-forecast separation** (`70%` vs `20%`, NOT `94%` vs `2%`!) and **modest task preference ratios** (`<= 4:1`, NOT `16:1`!), AND even when **both endpoints share identical task weighting** (isolating genuine multi-task non-refinability from trivial endpoint-preference switching)?!
    2. Even more decisively: Does **sample-dependent task-subspace overlap** (captured by a lightweight nonlinear/mixture encoder conditioned on free ACK history) beat the **deadliest classical competitor** — a **conditional progressive transform codec with per-sample DP rate-distortion scheduling** given the EXACT SAME free ACK history?!
- **Available Clean DEV Data & Hardware**: Frozen `DINOv2-wReg-B` + `STEREO-R7-DEV14` (14 physical scenes with exact ground-truth continuous disparity + RGB appearance!) and/or `UCIHAR-DEV21` (21 participants, multi-axis continuous kinematics vs spectral energy targets) and/or `CHARTQA-TBL-DEV1056`! Available idle GPU (only `0.47/6.00` GPU-hr used!) or fast CPU!

---

## Candidate `R8-C2`: Spatial-Visibility-Aware vs Global-Covariance Receiver Feedback in Real 6-DoF RGB-D Registration
*(Origin: Direct open boundary identified by `R6-AUDIT` Sec 5.4 & 7)*
- **Core Open Question**: `R6-AUDIT` proved that `R6-P2`'s global linearized covariance feedback (`v_min`, `u_t*`, AND `Oracle-FullRx`) failed on real `TUM-RGBD-DEV5` ICP (`-5.8%..-19.1%`) because high-leverage linearized points nearly doubled GT-aligned missing-map misses (`8.07% vs 4.50%`) and ICP failures (`9.67% vs 4.33%`). **HOWEVER**, `R6-AUDIT` explicitly cautioned: *"This does not establish a general impossibility theorem for receiver-private feedback."*
  What if the receiver instead uses those **exact same `6–12` charged feedback bits** (total `256 / 512 / 1,024` bits including all headers & reverse bits!) to transmit **receiver-private spatial visibility / map-occupancy information** (e.g., quantized 2D visibility-tile mask or visibility-gated observability direction telling the robot WHICH image regions actually exist in the receiver's private erased map so transmitted depth points don't land on missing map holes!)?
- **Critical Tension**:
  1. First, under 40% random tile erasures of `4` of `8` prior frames, how much **actual headroom** does a **Visibility-Aware Oracle** (sender knows exact receiver map occupancy mask `M_rx` AND covariance!) have over `ZeroFB-SourceOpt` (`4.034 / 3.732 / 3.548 cm`) on real `TUM-RGBD-DEV5`?! (Wait: in `R6-AUDIT` Sec 5.4, **restoring ALL erased tiles** only reduced `SourceOpt` RMSE from `4.034 -> 3.936 cm` (`-2.4%`) at 256b and `3.732 -> 3.753 cm` (`+0.6%`) at 512b!! WAIT A SECOND — CHECK THAT NUMBER CAREFULLY!! If eliminating 100% of tile erasures only changes `SourceOpt` by `2.4%` at 256b and `-0.6%` at 512b, is `R8-C2` ALREADY dead under 40% uniform tile erasures, OR only alive under **contiguous spatial occlusions / partial-FOV receiver maps** where large contiguous regions of the scene are missing from the receiver map?!)
  2. Audit ruthlessly whether `R8-C2` has genuine headroom under realistic partial-FOV / block-erasure maps vs whether `ZeroFB-SharedHist` or `ZeroFB-SourceOpt` already kills it!

---

## Candidate `R8-C3`: Does Ordinary Progressive Neural/PCA Compression Trigger the Non-CND Posterior Refinement Paradox on Real Natural Textures?
*(Origin: `R7-REV` reserve mathematical idea `R7-Blind-4`, 29/40 — "most elegant mathematical curiosity")*
- **Core Open Question**: `R7-REV` verified exact mathematics (`-66.61%` MSE accompanied by `+36.48%` structural antipodal Wasserstein axis distortion `D_axis = 2 - 2|cos(theta - theta_hat)|` under exact conditional posterior sampling; `8.77×` separation at identical MSE/rate/MI; exact theorem: $d$ fails CND $\iff \exists$ prior & refinement with increasing risk).
- **Critical Open Empirical Question (from `R7-REV`)**:
  `R7-REV` warned: **"KILL if the effect appears only when folded-angle bits are deliberately prioritized."**
  On **real natural directional textures** (e.g., clean unexposed `OI-R6-DEV128` 128 images and/or fresh `USC-SIPI` textures / `DTD` grouped by original texture, ZERO exposure to locked holdouts!), when an **ORDINARY training-selected progressive representation** (standard energy-ranked PCA, wavelet/steerable pyramid, or frozen `SD1.5` KL-f8 VAE / `DINOv2` progressive latent ordering — NEVER deliberately hand-folding `4theta` before `2theta`!) is decoded by a calibrated conditional posterior resampler (or frozen diffusion/VAE generative decoder!):
  1. Does ordinary MSE-ranked progressive refinement **naturally** trigger a statistically significant (`>= 10%`) increase in continuous non-CND structural error (`D_axis`) while MSE drops (`>= 20%`) and a matched CND control (`1 - cos 2Δ`) stays strictly monotone (`<= 1%` increase)?
  2. If YES, does a **CND-aware / structure-aware progressive ordering** remove `>= 80%` of the excess structural risk at matched MSE (`<= 2%`) and exact marginal realism, AND beat optimized classical ordering by `>= 5%`?
  3. If NO (ordinary codecs NEVER trigger non-CND reversals on natural images, proving the paradox is a pathological synthetic corner case!), that itself is a clean, decisive, cheap CPU+GPU falsification!

---

## Deliverable Structure
1. **Cross-Candidate Cost, Data Hygiene & Prior-Art Audit** (confirming all 15 locked holdouts stay sealed).
2. **Individual Hostile Verdict for `R8-C1`, `R8-C2`, `R8-C3`** (`KILL_NOW` vs `RUN_DEV_WITH_HARDENED_GATES`, independent Python checks, deadliest equal-resource baseline, exact simultaneous-95%-CI PASS/KILL gates).
3. **Final Round-8 Execution Recommendation** (advance **at most 2** — or **0** if all three fail scrutiny! — and identify what evidence Round 8 needs to finalize the **R5–R8 Advisor Comparative Report**).
