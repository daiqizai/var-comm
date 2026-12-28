# Round 16 (Cycle 4 Round 4) — Concentrated Hostile Challenge Dossier (`R16-C1`..`R16-C3`)

**Purpose:** Per the 4-round research cycle constitution, Round 16 conducts a concentrated hostile challenge of the three Cycle-4 empirical discoveries / near-survivors from Rounds 13–15, auditing data hygiene, hidden compute/tail/CSI costs, and lethal strong baselines **before** compiling the mandatory 4th 4-Round Advisor Comparison Report (`ADVISOR_REPORT_R13_R16_zh.md`). All **17 locked confirmation holdouts** remain strictly sealed (`0/17` opens authorized by this dossier).

---

## Candidate `R16-C1` — Zero-Lookahead Causal Stateful Execution-Aware VQ (`R14-P1` Auditor Discovery)

### Empirical Evidence from Round 14 (`R14-P1` + `R14-AUDIT-P1`)
- On `18` fresh `UCI-WISDM` subjects (`18,284,544` relay outputs, 2,048 bits/1,024-sample walk+jog run, `16` hysteresis relays), `VQ-Preisach` (`8.459%`) crushed all 7 deployable baselines (`VQ-ThresholdLocal = 11.344%`, `-25.43%`, `18/18` subjects; lossless `Direct-ExactRank-AC` & `Direct-RelayEquiv-AC` overflowed `7,534–10,093` bits and fell back to `14.117%`).
- Matched-stratum permutation killed the Preisach future-lookahead claim (`99.72%` retained, `8.467%`).
- **Auditor's Breakthrough Decomposition:** Stripping ALL future lookahead from `VQ-Preisach` left **`VQ-Stateful-ZeroSuffix` (`8.675%`)**, which independently recovered **`92.51%`** of the entire `-25.43%` win (`-23.53%` vs `VQ-ThresholdLocal`, `18/18` subjects) purely by conditioning the VQ distortion objective on the receiver's exact known binary relay state $s_{t-1}$!

### Core Scientific Question & Hostile Objections to Test
> When a receiver executes a deterministic stateful automaton (a 16-relay hysteresis bank) on a bit-budgeted physical waveform, does **zero-lookahead causal state-conditioned vector coding** genuinely outperform strong **state-aware classical & lossy-direct-relay coders** at the exact same 2,048-bit wire budget, and does it transfer out-of-domain to an independent sensor/sampling-rate dataset (`UCI-HAR-DEV21`, 50 Hz smartphone accel vs WISDM 20 Hz smartwatch)?

**Deadliest Newly Proposed Killers (NOT tested in R14!):**
1. **State-Aware Lossy Direct Relay Coding (`Direct-LossyRelay-RLE/AC` / `Subsampled-Relay-2048b`)**: R14's direct-relay baselines failed ONLY because they tried to code ALL 16 relays at full 1,024-sample resolution losslessly (`7,534–10,093` bits)! At `2,048` bits, what if a direct coder transmits:
   - (a) Downsampled binary relay bank (e.g. stride-4 or stride-8 exact relay outputs = `16 × 128 = 2,048` bits, held via ZOH or entropy-coded XOR transitions!), OR
   - (b) Rate-distortion prioritized sub-bank / event-coded relay flips strictly within `2,048` bits?!
2. **State-Conditioned Scalar / Deadzone / Closed-Loop DPCM (`SC-Deadzone-SQ`, `SC-ClosedLoop-DPCM`)**: R14's `VQ-ThresholdLocal` & `Scalar-SQ` were **state-blind**! What if a simple 2-bit/sample **state-conditioned scalar quantizer** (which knows $s_{t-1}$ and dynamically places its 4 levels near the active threshold $a_i$ when $s_{t-1}=0$ or $b_i$ when $s_{t-1}=1$ — zero VQ codebook needed!) captures most of the `-23.53%` gain?!
3. **State-Conditioned Joint-Search RVQ (`SC-JointRVQ`, cross-pollinated from R15-AUDIT)** vs `VQ-Stateful-ZeroSuffix` (exact 2,048 bits, zero lookahead).
4. **Compute & Bitstream Integrity**: Charge exact 2,048-bit payloads with bit-exact round-trip verification (`0.0` error) + report exact encoder latency/FLOPs per stream!
5. **Cross-Domain OOD Stress Test (`UCI-HAR-DEV21`, 21 human participants, 50 Hz body+total accel — keeping `UCIHAR-CONFIRM9` 100% SEALED!)**: Test whether the exact same causal state-conditioned advantage transfers with zero WISDM data overlap (different sensor, 2.5× higher sampling rate, different activities) AND test an exact **no-hysteresis memoryless comparator** ($a_i = b_i$, zero state dependence!) where the state-conditioned gain over state-blind coding MUST collapse to exactly `0.000%`!

**Proposed Budget:** `<= 4 GPU-min` (or `<= 120 CPU-s`), zero locked holdout opens.

---

## Candidate `R16-C2` — Execution-Multiplicity Joint-Search RVQ vs Range-Aligned Classical & Tree Coders (`R15-P1` Auditor Discovery)

### Empirical Evidence from Round 15 (`R15-P1` + `R15-AUDIT`)
- On `96` `SNAP Gowalla` DEV users (`792,576` SQLite intervals, 64 payload bits / 128 wire bits per 16-gap block), `C_0` failed `G3/G4/G6/G7`, YET:
  - Literal coordinatewise recon-vs-execution reversal passed `96/96` users (`G5 PASS`).
  - Block-memoryless `CartesianTree-64` (`D=0.003733`, `E=1.447`) beat `C_0` (`0.003986`).
  - **Auditor's Exploratory Discovery:** Replacing greedy RVQ search with **exact joint 65,536-pair search (`Joint-Search RVQ`)** on the exact same frozen `CAL32` codebooks and 64-bit budget slashed `DEV96` SQLite error to **`0.002303`** (`-42.23%` vs `C_0`, `72/96` users; `-85.69%` vs `SQ4-ReconOpt = 0.016091`)!

### Core Scientific Question & Hostile Objections to Test
> On a **brand-new, untouched prospective Gowalla split** (`GOWALLA-R16-PROSP96`: users `#256..#351` in SHA-256 order, strictly disjoint from `CAL32`, `DEV96`, AND sealed `LOCKED_CONFIRM128`!), does **block-memoryless execution-multiplicity-weighted Joint-Search RVQ** genuinely dominate when we eliminate BOTH confounders flagged by `R15-AUDIT`?

**Deadliest Confounders & Killers Flagged by `R15-AUDIT`:**
1. **Confounder A — Calibration Tail Saturation (`15/96` DEV96 users exceeded `C_0`'s `21.56` ceiling!)**:
   - `Joint-Search RVQ` won its 5 biggest cases (`-0.0106` to `-0.0285`) purely because `CAL32` maxed out at `21.93` while `DEV96` hit `23.54`, and additive RVQ residuals reached `23.73` while `C_0` / `CartesianTree-64` / `SQ4-MaxOpt` saturated at `21.56 / 21.93`!
   - **Lethal Fix Required:** Give ALL competitors (`SQ4-MaxOpt`, `C_0`, `Local-240`, `CartesianTree-64`, `TwoHalfMax-64`) a proper **full-range `[0, 32]` or tail-extrapolated upper grid** (chosen strictly on `CAL32`, e.g., reserving 1 top bin / log-tail ramp up to `25.8` or exact `T=32` physical range!) AND ALSO evaluate separately on **in-range users (`max_gap <= 21.5`)** vs **all users**!
2. **Confounder B — Asymmetric Encoder Compute (`65,536` pairs/subvector vs `240` candidates!)**:
   - Compare `Joint-Search RVQ` at matched compute budgets: beam-width `B in {1 (greedy), 4, 16, 64, 256 (exact)}` (recording exact CPU ms/user!) against **beam-matched / equally strong `CartesianTree-64-Opt`** (optimizing tree value bit allocation & range on `CAL32`!), **dynamic-programming exact optimal 64-bit block scalar allocation (`OptScalarAlloc-64`: spend exact 64 bits across the 16 gaps proportionally to each gap's within-block multiplicity!)**, and **causal/block-memoryless `C_0-FullTail`**!
3. **Confounder C — Post-Hoc Selection Bias on `DEV96`**:
   - Freeze EVERY hyperparameter, codebook, and range strictly on `CAL32` (or fresh `CAL64` from users `#352..#415`? Even cleaner: keep `CAL32` frozen OR test sensitivity to `CAL32` vs `CAL64`!) and run **ONE clean prospective evaluation on fresh `GOWALLA-R16-PROSP96`** (zero overlap with `DEV96` or `LOCKED_CONFIRM128`!), PLUS a **cross-domain OOD check on real `UCI-WISDM` timestamp/amplitude range-max queries** (different modality, same SQLite range-max operator)!

**Proposed Budget:** `<= 180 CPU-s`, `0.00 GPU-min`, zero locked holdout opens.

---

## Candidate `R16-C3` — 3-Way XOR Channel Deferral (`R14-P2`, `7/8 PASS` Near-Miss)

### Empirical Evidence from Round 14 (`R14-P2` + `R14-AUDIT-P2P3`)
- On `CLINC150-TR-CLEAN-V2` + `DEV-VAL` (universal modality-dropout distilled classifier, exact $3000^3$ expectation), `R14-P2` passed 7/8 gates (`+0.2128` threshold gap, `15.53%` A-reversals, `0/3,000` capacity-null reversals, `+0.01624` vs blind DP, positive across `c in {0.08, 0.10, 0.12}`), saving **`+0.004474`** (`95% intent-cluster CI [+0.000068, +0.009194] > 0`) vs `History-Blind-at-A DP` — missing ONLY `G4 >= 0.005` by `0.000526` because Jensen compression restricted decision flips to `7.77%` near the indifference boundary.

### Hostile Challenge Question: Should `R16-C3` Be `KILL_NOW` or Tested Under Zero-Pilot Sequential CSI?
1. **Lethal Recall from `R4-C1`**: In Round 4, giving **zero-pilot causal sequential Bayesian CSI** to the blind baseline (learning channel reliability online from existing traffic packets without pilots) collapsed free-CSI gains below `0.005`! `R14-P2` assumed **oracle channel history $H$** at Decision A (`p_H=0.80, p_L=0.20` given cleanly!), NOT causally estimated from finite bursts/packets!
2. **Jensen Compression Ceiling**: Even with **oracle $H$**, the saving on a real calibrated neural intent classifier was only **`0.004474`** (less than half a percentage point!). Any realistic estimation noise in $\hat P(H)$ or mismatch between CAL and DEV will compress that tiny `0.004474` margin even closer to zero — UNLESS a genuinely higher-margin real-world asymmetric cost or higher-entropy uncertainty regime exists.
3. **Adjudication Asked of `R16-REV`:** Should we **`KILL_NOW`** `R16-C3` (preserving its exact `+0.004474` R14-P2 finding as a clean **Jensen-compression negative boundary law** for the 4-Round Advisor Report alongside `R4-C1`!), OR is there a single decisive, cheap (`<= 30 CPU-s`) zero-pilot sequential CSI kill-test on the already-computed `R14-P2` probabilities that settles its fate conclusively?
