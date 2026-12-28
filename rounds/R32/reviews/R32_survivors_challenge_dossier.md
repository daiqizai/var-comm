# Round 32 — Cycle 8 Survivor Challenge Dossier (`R32-C1`, `R32-C2`, `R32-C3`)

- **Cycle / Round**: Cycle 8 · Round 4 (`R32`: Concentrated Challenge of R28–R31 Survivors, Boundary Auditing & Prerequisite for 8th Advisor Report `ADVISOR_REPORT_R29_R32_zh.md`)
- **Cumulative Settled GPU Budget (R1–R31)**: `1.7395 / 6.00` A800 GPU hours (`104.37 / 360` GPU-min; `71.0%` remaining).
- **Locked Holdouts**: `0 / 18` historical holdouts opened; `ALOI-CONFIRM` (`100` obj) remains presumptively unpeeked & SEALED; `FEVER dev/test` untouched; `PDEBench` trajectories `256..9999` unfetched.

---

## Challenge Target `R32-C1` — `DINOv2-wReg-B` Law 22/24A on `ALOI-VIEW`: Strictly `CALIB`-Only Diagnostic & P0-Defect Qualification (`0` `ALOI-CONFIRM` Access!)

### Background & Current Status
- **Standing Top-1 Track**: On `COIL-100` (`100` objects × `72` views, 5 seeds), `DINOv2-wReg-B` (`feature_avg` receiver) passed `5/5` seeds for Law 22/24A (`kappa_3 = +0.690`, `w = 0.23`, `Full - Six = +2.68e-3`; `PHASE_A_MIXED` because `common_pose` had `kappa_3 = +0.157`, `0/5`).
- **R28-C1 External Failure (`ALOI-VIEW`)**: Halted at `S1` with **`KILL_STOP_RESOURCE_BREACH`** (`85.08 s` in-process / `99.04 s` external > `60 s` S1 cap; `66.90 s` pre-verification startup) AND secondary `ValueError: Clean equiv failed: min cosine = 0.988095 < 0.995` on 8 `ALOI-CALIB` samples.
- **R28-AUDIT-C1 (`xhigh`) Findings**: Upheld resource kill, found `0` observed reads of `ALOI-CONFIRM` (presumptively unpeeked & sealed pending independent custody qualification), and exposed **7 latent P0 defects** (`post-deadline work`, `failure-path CUDA peak skip`, `post-exec receipt rewrite`, `set_stop S5 error swallow`, `float S2/S3 boundary underflow`, `Gate C policy freeze`, `incomplete INT8/S5 replay`) + 6 prerequisites for any fresh Phase-B authorization.

### Proposed Scoped Challenge (Strictly `ALOI-CALIB` ONLY — `ALOI-CONFIRM` stays 100% SEALED!)
Before EVER asking to unlock `ALOI-CONFIRM` or building a full Phase-B runner, run a tightly bounded **`CALIB`-only diagnostic & engineering qualification (`<= 5.0` GPU-min on 1 A800 GPU, `0` reads of `ALOI-CONFIRM`)** answering three decisive questions:
1. **2×2 Factorial Root-Cause Isolation of `0.9881 < 0.995` Equivalence Failure** on `ALOI-CALIB` (`64` deterministic `CALIB` views across `16` `CALIB` objects):
   - Factor 1 (Preprocessing): HF `AutoImageProcessor` (PIL bicubic) vs GPU Torch `bicubic(antialias=True)`
   - Factor 2 (Inference Precision): `FP32` vs `BF16` autocast
   - Also check exact `COIL-100` vs `ALOI-VIEW` pixel/aspect-ratio pipeline (`192×144` black-padded to `192×192` -> `128×128` -> `256` -> `224` crop vs native `AutoImageProcessor` shortest-edge `256`!).
2. **Instrument Exact Startup & Full `CALIB` (`7,200` views) Runtime Budget**: Separately time imports, CUDA init, checkpoint load, disk image decode, and `7,200`-view batched forward pass under an external supervisor that writes append-only immutable receipts (fixing the `R28` receipt/watchdog P0 defects on the spot!).
3. **Zero-`CONFIRM` `ALOI-CALIB` Domain-Transfer Feasibility (`S2` Pre-Check on `CALIB` Only)**: Compute exact rational `Acc1`, `Acc2`, `Acc3`, $\kappa_3 = (\text{Acc3}-2\text{Acc2}+\text{Acc1})$, and exact `Full` vs `Six-stat` Bayes accuracy on `ALOI-CALIB` (`100` objects × `72` views = `7,200`, `24` gallery / `48` query views using exact `COIL-100` split rule `mod 3`, `H=16, w=0.23`, frozen `feature_avg` + `common_pose` + `logit_avg` + `max_conf`)!
   - **Kill / Stop Rule**: If `ALOI-CALIB` itself fails `S2` eligibility (e.g., `feature_avg` does NOT exhibit strong positive $\kappa_3$ or clean `Acc1`/`Acc2`/`Acc3` collapses on dark-background ALOI objects) OR if `FP32` `AutoImageProcessor` runtime cannot fit inside a strict single-run budget, we cleanly falsify/narrow external `ALOI-VIEW` transfer WITHOUT ever touching `ALOI-CONFIRM`!

---

## Challenge Target `R32-C2` — `R30-P1` Signed Cancellation Boundary Stress Test: Longer Burgers Horizons & Global Spectral Operator (`0` GPU-min, Pure CPU)

### Background & Current Status
- In `R30-P1` (`VALID_WITH_MINOR_NOTES`, `384/384` trajectories reconstructed at `max_abs_diff = 0.0`, `43,008/43,008` XOR cases bit-exact), signed forecast-error cancellation achieved high unscaled $Q = +0.7389$ ($\nu=0.001$) and $Q = +0.9524$ ($\nu=0.1$) at invariant input MSE (`4.16e-17`), capturing `93.7%` of the pairing oracle (`+0.61%` vs `+0.65%`).
- Yet `R30-P1` failed BOTH `S2` (`+0.65% < 5.0%` oracle headroom) AND `S4` (`-20.60%`, `LB95 = -26.10%` vs causal `Adaptive omission + 64-bit XOR parity`).
- Audit revealed that over $\Delta T = 0.05$ (`t=20 -> 25`), spatially adjacent groups accounted for `99.598%` of $|d_i^\top d_j|$.

### Proposed Scoped Challenge (`0` GPU-min, Pure CPU `<= 15` core-min, `<= 15 MiB` extra bounded HTTP range reads on the SAME `0..255` trajectories; `256..9999` UNFETCHED!)
Directly test the **two physical escapes** from `R30-P1`'s `S2`/`S4` collapse to determine whether signed pairing is **universally dominated** by causal omission+XOR parity or has a genuine physical operating regime:
1. **Longer-Horizon Advective Coupling Sweep**: On the exact same `0..255` `PDEBench 1D Burgers` ($\nu=0.001$) trajectories, fetch ONLY `t ∈ {40, 70, 120}` (`\Delta T ∈ {0.20, 0.50, 1.00}`, `< 12 MiB` total bounded HTTP range reads; `64×4`, `64×10`, `64×20` Rusanov Euler substeps preserving `CFL <= 0.15`!) and measure:
   - Non-adjacent $|d_i^\top d_j|$ fraction (does longer wave propagation couple distant blocks?),
   - Unscaled $Q(\Delta T)$ (does nonlinear $h_{ij}$ destroy $Q$ BEFORE oracle headroom reaches `5%`?!),
   - Oracle pairing headroom $G_{\text{oracle}}(\Delta T)$, and
   - Whether `Signed` EVER survives `Adaptive omission + 64-bit XOR parity` (`S4`) at any horizon!
2. **Global Nonlocal Linear-Operator Control** (same `x_64` inputs, frozen FFT low-pass / Burgers-linearized nonlocal projection operator with zero spatial locality barrier): Measure exact $Q$, oracle headroom, and `Signed` vs `Adaptive omission + XOR parity` (`S4`) when $h_{ij} \equiv 0$ and ALL 28 pairs interact strongly!
   - **Scientific Payoff**: Either (a) identifies the exact horizon/nonlocality window where signed cancellation exceeds `5%` headroom and competes with parity, OR (b) proves an airtight **double-trap theorem** on real PDE dynamics: short horizons trap signed pairing below `1%` headroom (`S2`), longer nonlinear horizons degrade $Q$ via $h_{ij}$ while STILL losing by `> 10%` to causal adaptive omission + XOR parity (`S4`)!

---

## Challenge Target `R32-C3` — `R31-Blind-2` Training-Only Official `FEVER` Multi-Alternative Evidence Graph Census (`0` GPU-min, Pure CPU)

### Background & Current Status
- `R31-REV` deferred `Blind-2` (`21/40`, Shapley Importance Estimation Paradox: exact Shapley top-2 gets `0%` complete pairs while noisy 1-perm Shapley gets `32%` and Hub–Leaf diversification gets `50%`) with the explicit reopening condition:
  > "Establish training-only prevalence of the proof motifs, equalize graph information across selectors, and demonstrate an effect beyond exact-score diversification using independent factual verification."
- Official `FEVER train.jsonl` (`https://fever.ai/download/fever/train.jsonl`) is `33.0 MB`, `HTTP/2 200`, `145,449` labeled claims, strictly non-holdout (`dev`/`test` 100% untouched!).

### Proposed Scoped Challenge (`0` GPU-min, Pure CPU `<= 10` core-min, `33.0 MB` official download, `0` dev/test touch)
Run a pure-CPU zero-training **graph-structure census & exact selector comparison** strictly on `FEVER train.jsonl`:
1. Canonicalize `(wikipedia_url, sentence_id)` evidence sets for all `SUPPORTED` and `REFUTED` claims; deduplicate and strip strict supersets to obtain minimal proof sets per claim; cluster claims into connected components by shared Wikipedia evidence pages (`independent unit`).
2. Measure exact prevalence across all eligible claims:
   - Fraction with `>= 2` minimal evidence sets; fraction with `>= 2` minimal sets of size `>= 2`;
   - Exact count of disjoint multi-star / `Blind-2`-type incompatible-hub graphs (`exact Shapley top-k completes 0 proof sets` even though a complete proof of size `<= k` exists!).
3. On ALL eligible claims where a complete proof of size `<= k` exists (at fixed budget $k \in \{2, 3\}$), run exact Shapley vs Monte Carlo Shapley (`M ∈ {1, 2, 5, 10, 20}`) vs exact-score randomized diversification (`Hub-Leaf` / stratified top-level sampling) vs uniform random vs oracle shortest-proof lookup — all receiving identical graph access!
   - **Kill / Stop Rule**: If the incompatible-hub exact-Shapley failure occurs on `< 1.0%` of multi-alternative claims (or `< 0.1%` of all verifiable `FEVER` claims), OR if exact-score diversification dominates noisy MC Shapley everywhere, permanently close `Blind-2` on real-world empirical prevalence!

---

## Requested Hostile Decisions from `R32-REV`
For each of `R32-C1`, `R32-C2`, and `R32-C3`:
1. Audit data hygiene, hidden costs, confounds, and whether the experiment genuinely decides scientific fate (not busywork).
2. Issue binding verdict: **`AUTHORIZE`** (with exact binding stop gates `S1..S4`, exact resource ceilings, and exact controls), **`REVISE_CONSTRAINTS`**, or **`KILL_NOW`**.
3. Explicitly verify whether **`ALOI-CONFIRM` (`100` obj) MUST remain 100% SEALED** during Round 32 (confirming zero holdout opening).
