# Cycle 6 · Round 24 — Survivor & Top-Reserve Hostile Challenge Dossier

Cycle 6 (Rounds 21–23) produced:
- **R21 (`EnCodec-24kHz` Causal LSTM)**: `KILL_STOP at S3` (Law 21: `0 ms` phantom pitch; `93.3%` late plateau is unvoiced noise waveform decorrelation, `4.4%` 16-band spectral envelope error; zero-reset harms late real speech `3.06 -> 6.69 dB`). Closed cleanly.
- **R22 (`Blind-6` / `R22-C3` Higher-Order 3rd-Moment Outage Active Perception on `COIL-100`)**: **SOLE LITERAL `PASS` OF CYCLE 6 (`S1..S5 PASS`)**, establishing **Law 22** ($\kappa_3 = 1 - 2g_2 + g_3$, $G_{\text{full}-\text{six}}^{\text{mid}} \approx 0.003926\,|\kappa_3|$), held back from confirmation ONLY because clean `COIL-100` was `99.96%` 1-view saturated (`0°` exact repetition achieved `κ₃ = 1.000` vs `0.99871`), while `R22-AUDIT`'s exploratory in-memory stress test uncovered a striking **Complementarity–Redundancy Antagonism** (stronger multi-view fusion shrank $\kappa_3$ monotonically `1.000 → 0.816 → 0.629 → −0.0885` exploratory negative sign flip!).
- **R23 (`Blind-4` / `R23-C2` Weaker-Expert Routing on `PAMAP2`)**: `KILL_STOP-SCIENTIFIC at S2` (Law 23: cross-subject flip to synergy `d1/d0 = 1.238`, Fréchet impossibility $\Delta(q) \ge +0.191\text{ pp} > 0$, `0/18` 8-fold LOSO across 3 model families, `-0.315 pp` causal harm). Closed cleanly.

In Round 24 (the Cycle-6 Round-4 survivor challenge preceding the 6th 4-Round Advisor Report `ADVISOR_REPORT_R21_R24_zh.md`), we submit **3 concrete Cycle-6 challengers** (`R24-C1` sole survivor + `R24-C2` & `R24-C3` top-scoring Cycle-6 deferred reserves redesigned directly around `R22-REV`/`R23-REV`'s exact criticisms) for hostile review, data/cost auditing, and strict Stage-2 authorization (**at most 2** authorized; `0` or `1` allowed; **zero** locked holdout opens unless strictly warranted!).

---

## `R24-C1` (Sole Cycle-6 Literal Survivor — Layer 2 + Deep Vision Representation): Non-Saturated `DINOv2-wReg-B` & Multi-Seed Replicated Challenge of Law 22 (Higher-Order Outage Complementarity–Redundancy Antagonism)
- **Origin & Audited Baseline**: `R22-EXP-P1-PILOT` + `R22-AUDIT` (`COIL-100`, `100` physical objects × `72` poses, `33.54 s` pilot + `121.77 s` audit, `UPHOLD PASS`, `0/18` holdouts).
- **The Exact Unresolved Scientific Questions from `R22-AUDIT` Sec. 14.4**:
  1. **Does the Complementarity–Redundancy Antagonism (`κ₃ = 1 − 2g₂ + g₃`) AND the exploratory negative $\kappa_3$ sign flip (`< 0`, reversing optimal allocation direction to `L: AAA, H: AAB`!) hold on a REAL FROZEN PRETRAINED VISION FOUNDATION MODEL (`DINOv2-wReg-B`, `768`-dim embeddings, ALREADY LOCAL on A800 GPU!) — OR does `DINOv2`'s semantic invariance change $g_2, g_3$ fundamentally vs `16×16` raw pixels?**
  2. **Non-Saturated Real Multi-View Protocol (Zero `99.96%` Saturation Artifact!)**: Use unlocked `COIL-100` (`100` objects × `72` poses, mod-3 split) under **BOTH**:
     - **(i) Clean Wide-Baseline Sparse Gallery (`G2`: `2` opposite gallery poses `0°, 180°`; `G4`: `4` poses `0°, 90°, 180°, 270°`)** — ZERO synthetic noise, pure 3D viewpoint change!
     - **(ii) Real Image-Space Optical Degradation (Gaussian blur + occlusion cutout + sensor noise across `5` independent RNG seeds!)** feeding into frozen `DINOv2-wReg-B` (feature extraction on A800 GPU 1 takes `< 2` GPU-min total!) AND comparing against raw `16×16` pixels!
  3. **All Mandatory `R22-AUDIT` Sec. 14.4 Controls**:
     - **Exact `0°` Packet Repetition** (delivery redundancy anchor, $\kappa_3 \equiv 1.000$),
     - **Independent Same-Pose Recapture (`0° Indep.`)** (isolates sensor-noise averaging vs true angular diversity — remember `R22-AUDIT` showed `92.2%` of noisy `60°` gain came from noise averaging!),
     - **Two Receiver Families** (cosine/L2 common-pose prototype fusion vs calibrated late-probability averaging + log-opinion pool) with finite regularized calibration (no `β = +∞`!),
     - **Multi-seed + object-clustered bootstrap uncertainty**,
     - **Lethal Channel/Coding Baselines**: Empirical 6-count Bayesian controller (`78.17%`), Full 8-mask Bayesian (`90.73%`), conditional equivalence-class shuffle, AND **explicitly quantify the cost/breakeven of cross-block interleaving (latency penalty) and sensor-side sharing / RS(3,2) coding**!
- **Resource Estimate**: `<= 8.0` A800 GPU-min (one GPU 1 pass extracting `DINOv2-wReg-B` features across clean + degraded `COIL-100`, plus exact single-thread multinomial CPU evaluation), `0/18` locked holdouts.
- **Why Either Outcome Is Gold for the 6th Advisor Report**:
  - If `DINOv2-wReg-B` reproduces both the antagonism (`κ₃ = 1 − 2g₂ + g₃` dropping steeply as angular diversity rises) AND a multi-seed statistically significant negative $\kappa_3$ (or proves `|κ₃|` stays below the `0.224` robust-reversal barrier whenever `DINOv2` is genuinely non-saturated!), we turn Law 22 into a **rock-solid, foundation-model-verified Layer-2 law** showing EXACTLY when higher-order outage statistics help (redundant/weak fusion) vs vanish/invert (strong complementary neural fusion)!

---

## `R24-C2` (Top Cycle-6 Deferred 3D Reserve — Layer 1+2, `R22 Blind-7`, `30/40`): Pore-Throat Percolation vs Greedy Decoded-Map Marginal Connectivity on Real 3D `Moving AI Warframe` Maps
- **Origin & Exact `R22-REV` Criticism Addressed**: `R22-REV` scored `Blind-7` `30/40` (highest deferred candidate in R22!) and noted that $V_1 V_2 = \binom{V_1+V_2}{2} - \binom{V_1}{2} - \binom{V_2}{2}$ counts newly connected uniform pairs, demanding one exact lethal baseline before advancement: **Direct greedy marginal reachable-pair gain on the actual decoded conservative coarse map**!
- **Redesigned Decisive Test**:
  - Real public **Moving AI 3D Voxel Pathfinding Benchmark** (`warframe.zip` `41.8 MB`, HTTP 200 verified, 0 overlap with all R1–R23 datasets!), `8` distinct real 3D Warframe maps (`64³` or `96³` crops), conservative coarse octree + exact `4³` refinement blocks (`zlib`-serialized byte-equal budget, identical candidate blocks, joint equal-clearance plateau handling!).
  - Compare **FOUR** selectors at exact matched compressed byte budgets across `3` robot radii and `100` unseen post-transmission start-goal pairs per map (reporting **BOTH uniform AND region-balanced** endpoint sampling + exact collision-free 6-connected A* path length `<= 1.2 L*`!):
    1. Geometric occupancy-error refinement (`H0`),
    2. Local minimum-clearance refinement (`H2` local geometry control),
    3. **Percolation component-volume-weighted refinement** (`V_1 V_2` on original clearance filtration — fast single union-find pass!),
    4. **LETHAL BASELINE: Direct greedy marginal reachable-pair gain on the actual decoded conservative map** (re-evaluating actual decoded-map components per candidate block — measure BOTH navigation success AND exact encoder CPU wall time!).
- **Resource Estimate**: `<= 15.0` single-threaded CPU-min (`0.0` GPU-min), `0/18` locked holdouts.
- **Honest Risk**: Direct greedy decoded-map connectivity may beat percolation on accuracy, OR may cost `50×` more encoder CPU time while percolation achieves near-greedy navigation success (or fails because multiple constrictions must open simultaneously!). Either outcome is concrete and publishable on real 3D voxel maps.

---

## `R24-C3` (Top Cycle-6 Deferred Vision Reserve — Layer 1, `R23 Blind-1`, `31/40`): The Stationary Artifact Trap (`4`-Pair JPEG Grid Crossover on Frozen `RAFT-small`) with `R23-REV`'s Exact Deblocking & Lattice-Shift Controls
- **Origin & Exact `R23-REV` Criticism Addressed**: `R23-REV` scored `Blind-1` `31/40` (highest deferred candidate in R23!), praising the exact 4-pair crossover (`AA, BB` vs `AB, BA` holding single-frame PSNR/LPIPS/bytes 100% identical), while exposing a razor-sharp confounder: **JPEG and RAFT both have an `8`-pixel spatial stride!**
- **Redesigned Decisive Factorial Experiment (`R23-REV` exact prescription)**:
  - Frozen Torchvision `raft_small` (`4.0 MB`, HTTP 200), real optical-flow benchmark pairs (`KITTI 2015` / `MPI Sintel` — note `KITTI data_scene_flow.zip` is `1.68 GB` HTTP 200; verify fast download time vs lighter real flow pairs!).
  - Run ALL 5 factorial arms at JPEG Q8 and Q15:
    1. Balanced `AA/BB` vs `AB/BA` (4-px horizontal grid offset) across `S_0` (`u ≈ 0 mod 8`) vs `S_4` (`u ≈ 4 mod 8`),
    2. **LETHAL BASELINE: Fixed zero-bit decoder-side deblocking filter** applied to BOTH policies,
    3. **Lattice-shift control**: jointly translate BOTH reconstructed frames by `0, 2, 4, 6` pixels relative to RAFT's `8`-px encoder lattice, then undo shift,
    4. Identically padded lossless control,
    5. Non-half-period offset (`2`-px shift) control!
- **Resource Estimate**: `<= 12.0` A800 GPU-min (`+` download time for `1.68 GB` KITTI flow zip), `0/18` locked holdouts.
- **Honest Risk**: `1.68 GB` KITTI download could take several minutes over proxy, AND decoder-side deblocking or RAFT's `8`-px stride could immediately explain/kill the crossover (which would itself be a crisp Layer-1 law!).
