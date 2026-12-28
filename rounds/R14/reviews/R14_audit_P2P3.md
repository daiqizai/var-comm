# Independent forensic audit — R14-P2 & R14-P3

**Both KILL verdicts are UPHELD. No confirmation holdout unlock is authorized.**

I completed the independent recomputation using the specified frozen Python environment, entirely in memory and stdout. No files were written, no Git commands were executed, and no locked confirmation files were accessed.

## 1. Executive verdict

| Audit item | R14-P2 · Blind-2 | R14-P3 · Blind-7 |
|---|---:|---:|
| Registered gates passed | 7/8 | 3/8 |
| Failed gates | G4 | G2–G6 |
| Independent numerical reproduction | PASS | PASS |
| Source-code leakage identified | None | None |
| Confirmation access identified | None | None |
| Original verdict | KILL | KILL |
| **Independent verdict** | **UPHELD** | **UPHELD** |
| Confirmation unlock | **NO** | **NO** |

The reported numerical results are internally consistent to floating-point precision. The audit also uncovered an important mathematical limitation of the proposed coefficient-clamping remedy for P3.

---

# 2. R14-P2 — XOR channel deferral

## 2.1 Independent raw-CSV recomputation

I reconstructed the decision policies from the frozen calibration thresholds, independently propagated expected episode costs through the three requests, and checked every recorded primary A-action against the reconstructed decision.

All 9,000 recorded classification-error indicators agree with their corresponding predicted and true intent labels.

| Metric | Independent recomputation | Status |
|---|---:|---|
| Unique DEV utterances | 3,000 | PASS |
| Intent distribution | 150 × 20 | PASS |
| Same-state A reviews | 1,295 | PASS |
| Opposite-state A reviews | 829 | PASS |
| Blind-at-A reviews | 1,101 | PASS |
| A-action reversals | 466/3,000 | PASS |
| Reversal percentage | 15.533333% | PASS |
| Capacity-null reversals | 0/3,000 | PASS |
| CAL threshold separation | +0.226947254 | PASS |
| DEV threshold separation | +0.212766626 | PASS |
| Aware cost | 0.710396982 | PASS |
| Blind-at-A cost | 0.714871245 | PASS |
| Saving against Blind-at-A | **0.004474263** | PASS |
| Fully Blind cost | 0.726633587 | PASS |
| Saving against Fully Blind | **0.016236605** | PASS |

### Numerical agreement

| Comparison | `max_abs_diff` |
|---|---:|
| Primary requested costs and savings | 1.1324 × 10⁻¹⁴ |
| All policy costs, checks and thresholds across three costs | 4.6185 × 10⁻¹⁴ |
| Recorded primary A-actions | 0 |
| Classification-error indicators | 0 |
| Neural DEV calibration statistics | 4.8572 × 10⁻¹⁷ |

These differences are consistent with floating-point summation order.

## 2.2 Independent bootstrap verification

I regenerated both bootstrap distributions from the utterance CSV, using frozen policies and recomputing the empirical product distribution after each resampling.

The recomputation covered **480,000 saved numerical values** across 20,000 draws and 24 columns.

| Bootstrap | Primary saving 95% CI | `max_abs_diff` against saved draws |
|---|---|---:|
| Intent-cluster, saved CSV | [0.000067725, 0.009194234] | — |
| Intent-cluster, regenerated seed 14003 | [0.000067725, 0.009194234] | 2.1094 × 10⁻¹⁵ |
| Stratified, regenerated seed 14003 | [0.001328390, 0.007695696] | 3.3307 × 10⁻¹⁵ |
| Fresh intent-cluster, seed 14004 | [0.000004886, 0.009165581] | Independent draws |

The fresh resampling used 10,000 new draws with direct sampling of intent indices.

**Finding:** The registered lower endpoint is positive, but extremely close to zero. The independent fresh resampling reinforces the sensitivity of that endpoint to bootstrap Monte Carlo variation.

The practical G4 failure remains unambiguous.

\[
0.005-0.004474262620370428
=\boxed{0.000525737379630}
\]

The estimated saving reaches approximately 89.49% of the required practical threshold.

## 2.3 Exact reversal decomposition

The independent reconstruction confirms the two disjoint switch populations.

| Quantity | Same-state switch | Opposite-state switch |
|---|---:|---:|
| Changed decisions | 194 | 272 |
| Observed A errors | 113 | 189 |
| Conditional A error | 0.582474227 | 0.694852941 |
| A review benefit | 0.482474227 | 0.594852941 |
| B+C reservation benefit | 0.438121917 | 0.661916278 |
| Episode saving contribution | +0.001434058 | +0.003040205 |

The exact contribution calculation gives

\[
\begin{aligned}
\Delta_{\rm same}
&=\frac{194}{6000}(0.482474227-0.438121917),\\
\Delta_{\rm opp}
&=\frac{272}{6000}(0.661916278-0.594852941).
\end{aligned}
\]

Therefore,

\[
194+272=466
\]

and

\[
\boxed{0.001434058+0.003040205=0.004474263}.
\]

The decomposition accounts for the entire primary saving.

## 2.4 Source-code and leakage audit

I inspected [run_r14_p2.py](experiments/R14-P2_xor_channel_deferral/run_r14_p2.py) and reconciled its saved calibration snapshot against `summary_metrics.json`.

| Inspection | Finding |
|---|---|
| Audit hook | Present at line 25, before scientific imports |
| TRAIN/CAL separation | Deterministic per-intent split, lines 110–120 |
| Vocabulary fitting | TRAIN only |
| Classifier training | TRAIN only |
| Risk calibration | CAL only |
| Calibration selection | CAL pooled Brier score |
| Freeze before DEV | Persisted and synced before DEV access, lines 555–558 |
| DEV reopening protection | Present |
| Prefix construction | Independently truncated normalized strings |
| Prefix auxiliary inputs | Observed prefix length and availability only |
| Suffix leakage | None identified |
| DEV-label decision leakage | None identified |
| Calibration-on-DEV bug | None identified |

The CAL-selected vector calibrator had pooled Brier score `0.103420667`, compared with `0.104340916` for temperature calibration.

The frozen snapshot SHA-256 also matches the reported fingerprint.

The DEV Bellman recomputation is a diagnostic for G2. The deployed evaluation policies continue to use CAL-frozen thresholds.

## 2.5 Gate adjudication

| Gate | Independent evidence | Verdict |
|---|---|---|
| G1 | All 24 pairwise probability cells exactly ¼ | PASS |
| G2 | +0.212766626, consistent CAL sign | PASS |
| G3 | 15.533333% ≥ 10% | PASS |
| G4 | 0.004474263 < 0.005 | **FAIL** |
| G5 | +0.016236605 against best other blind policy | PASS |
| G6 | Zero null reversals | PASS |
| G7 | +0.004349118, +0.004474263, +0.004267075 | PASS |
| G8 | Within CPU budget, no prohibited access identified | PASS |

### Sharpest forensic insight — P2

**The 15.53% law-dependent reversal rate translates into only 7.77% changed decisions against the actual primary competitor.**

The blind-at-A policy already makes the same decision as the aware policy in one of the two equally probable relations for every reversal. The remaining conditional advantages are too small to produce the required average benefit.

The higher-order channel mechanism is empirically visible. Its incremental practical value fails the registered screen.

**R14-P2 KILL — UPHELD, 7/8.**

---

# 3. R14-P3 — Procrustes telemetry

## 3.1 Raw-result integrity and recomputation

I independently reconstructed the 256-mask erasure mixture, regime membership, participant averages, paired effects, LOSO estimates and bootstrap distributions.

I also verified the frozen calibration configuration, training-log consistency, source SHA-256, DEV21 manifest fingerprint, subject allocation, training normalization and selected DEV window identities.

| Artifact or population | Verified count |
|---|---:|
| Arms | 10 |
| DEV subjects | 6 |
| DEV windows | 384 |
| Windows per subject | 64 |
| Arm-window records | 3,840 |
| Arm-mask records | 2,560 |
| Arm-participant-regime records | 1,020 |
| Aggregate regime records | 170 |
| Distinct regimes | 17 |
| Primary masks | 182 |
| Contiguous burst masks | 15 |
| Complete-recovery masks | 37 |
| Severe-loss masks | 37 |

The independently computed primary mixture probability is `0.330032228203125`.

### Numerical agreement

| Comparison | `max_abs_diff` |
|---|---:|
| Mask weights and regime probability masses | 1.1102 × 10⁻¹⁶ |
| Primary windows → participant metrics | 2.2204 × 10⁻¹⁶ |
| Masks → aggregate regime metrics | 4.4409 × 10⁻¹⁶ |
| Participants → aggregate regime metrics | 2.2204 × 10⁻¹⁶ |
| Seed averages → primary metrics | 4.2744 × 10⁻¹⁵ |
| Relative gains, percentage points | 2.2737 × 10⁻¹³ |
| Individual subject effects, percentage points | 4.5475 × 10⁻¹³ |
| LOSO effects, percentage points | 4.5475 × 10⁻¹³ |
| Bootstrap CI endpoints, percentage points | 2.2737 × 10⁻¹³ |

**Overall reported-effect `max_abs_diff` = 4.5475 × 10⁻¹³ percentage points.**

The CSVs retain separate window-level primary losses, mask averages and participant-regime averages. They do not retain every neural window × mask × seed reconstruction. Consequently, the stored neural loss aggregation is reproducible, while a completely independent neural forward-pass reproduction would require the fitted weights or reconstruction tensors.

I additionally reconstructed the three classical receivers directly from the permitted DEV21 data and frozen codec parameters.

| Classical receiver | All 256 masks, maximum discrepancy | Primary window maximum discrepancy |
|---|---:|---:|
| POCS | 3.864 × 10⁻¹⁴ | 4.052 × 10⁻¹⁴ |
| MMSE | 7.772 × 10⁻¹⁶ | 4.330 × 10⁻¹⁵ |
| KLT | 4.441 × 10⁻¹⁶ | 4.441 × 10⁻¹⁵ |

## 3.2 All ten arms — independently recomputed MSE

Here Δ-MSE denotes first-difference MSE. Lower values are better.

| Arm | Primary MSE | Primary Δ-MSE | Full MSE | Full Δ-MSE | Burst MSE | Burst Δ-MSE |
|---|---:|---:|---:|---:|---:|---:|
| IN | 0.412658 | 0.302043 | 0.233680 | 0.173355 | 0.449487 | 0.328093 |
| OUT | 0.480513 | 0.141808 | 0.283652 | 0.092549 | 0.545699 | 0.157080 |
| OUT-efficient | 0.475871 | 0.237213 | 0.272849 | 0.130314 | 0.526497 | 0.266996 |
| SOFT | 0.402895 | 0.273980 | 0.224251 | 0.150767 | 0.440601 | 0.288884 |
| DescFree-UEP | 0.147934 | 0.049241 | 0.077222 | 0.026867 | 0.154745 | 0.052221 |
| DescFree-RS86 | 0.353398 | 0.054219 | 0.147614 | 0.028212 | 0.412410 | 0.056916 |
| **DescFree-RS83** | **0.039526** | **0.028261** | **0.053549** | 0.029248 | **0.039525** | **0.028258** |
| POCS | 0.280194 | 0.077296 | 0.128905 | 0.044989 | 0.330896 | 0.086519 |
| MMSE | 0.205328 | 0.066203 | 0.106400 | 0.045620 | 0.240863 | 0.071064 |
| KLT | 0.291648 | 0.069603 | 0.131155 | 0.042382 | 0.342225 | 0.075800 |

IN has **10.4402×** the primary waveform MSE, **4.3638×** the unconditional waveform MSE and **11.3723×** the burst waveform MSE of DescFree-RS83.

## 3.3 Participant-level verification

The six subjects match the prospective DEV registration exactly.

| Subject | IN | OUT-efficient | RS83 | G2 gain | G3 gain | G4 gain | G5 gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.603864 | 0.817779 | 0.066473 | +26.158% | −12.413% | −808.430% | −295.224% |
| 11 | 0.291501 | 0.240460 | 0.021368 | −21.226% | −99.404% | −1264.168% | −427.242% |
| 21 | 0.265478 | 0.241623 | 0.027042 | −9.873% | −42.969% | −881.730% | −282.893% |
| 22 | 0.374752 | 0.502580 | 0.037021 | +25.434% | −13.349% | −912.279% | −322.440% |
| 29 | 0.422179 | 0.453722 | 0.035091 | +6.952% | −16.518% | −1103.101% | −390.382% |
| 30 | 0.518176 | 0.599064 | 0.050160 | +13.502% | −33.303% | −933.038% | −349.968% |

- Primary waveform wins against OUT-efficient — **4/6**.
- First-difference wins against OUT-efficient — **0/6**.
- Primary waveform wins against RS83 — **0/6**.
- Joint wins required by G6 — **0/6**.

## 3.4 All six LOSO estimates

| Omitted subject | G2 | G3 | G4 | G5 |
|---|---:|---:|---:|---:|
| 8 | +8.116% | −33.027% | −996.826% | −351.323% |
| 11 | +16.457% | −21.094% | −912.316% | −326.560% |
| 21 | +15.424% | −25.800% | −952.036% | −343.926% |
| 22 | +10.688% | −30.070% | −949.891% | −339.013% |
| 29 | +14.480% | −29.735% | −916.393% | −326.760% |
| 30 | +13.226% | −25.752% | −946.965% | −332.931% |

Every LOSO estimate preserves the descriptor-free advantage and the adverse temporal-fidelity finding.

## 3.5 Independent participant-cluster bootstrap

I regenerated the 10,000 paired participant resamples using seed `14003`, computing ratios of participant-weighted mean losses through independently constructed multiplicity matrices.

| Gate | Comparator and outcome | Gain | Recomputed 95% CI |
|---|---|---:|---:|
| G2 | OUT-efficient, primary waveform | +13.283659% | [−1.852303%, +21.970827%] |
| G3 | OUT-efficient, primary differences | −27.329851% | [−49.516682%, −15.692934%] |
| G4 | RS83, primary waveform | −944.019218% | [−1074.827401%, −858.281073%] |
| G5 | RS83, unconditional waveform | −336.382974% | [−376.672124%, −305.235822%] |

G2 fails because its lower endpoint crosses zero despite the positive point estimate and six positive LOSO estimates. Repeated bootstrap sampling can concentrate weight on the two participants adversely affected by IN.

---

# 4. P3 forensic source inspection

## 4.1 Does DescFree-RS83 obey the 4,096-bit budget?

**YES. The packet accounting is legitimate.**

I inspected the packet encoder, receiver, GF(256) systematic code and neural input construction in [run_r14_p3.py](experiments/R14-P3_procrustes_telemetry/run_r14_p3.py), particularly lines 189–217 and 332–445.

| Allocation | IN | DescFree-RS83 |
|---|---:|---:|
| Header bytes per packet | 2 | 2 |
| Descriptor bytes per packet | 14 | 0 |
| Waveform bytes per packet | 48 | 62 |
| Total bytes per packet | 64 | 64 |
| Packet count | 8 | 8 |
| Total wire bytes | 512 | 512 |
| **Total wire bits** | **4,096** | **4,096** |
| Descriptor source bytes | 42 | 0 |
| Waveform source bytes | 288 | 186 |
| Waveform code | RS(8,6) | RS(8,3) |
| Guaranteed waveform erasure recovery | ≤2 | ≤5 |

Independent finite-field elimination confirmed full rank for every required generator subset.

- RS(8,3) — **56/56**.
- RS(8,6) — **28/28**.

The descriptor-free receiver obtains survivor identities from the transmitted packet headers. Its six DC coefficients occupy six of the 186 transmitted waveform coefficients. The frozen scales, transforms and index mappings are shared codec parameters.

I found no hidden per-window descriptor, clean-target input, or uncharged waveform payload.

**Parity fairness:** RS83 deliberately sacrifices waveform source capacity to purchase stronger protection. That is an explicitly registered allocation choice. All 182 primary masks retain at least three packets, so RS83 can recover its entire quantized source stream in every primary mask.

One qualification applies to the wider baseline suite. The classical receivers receive the available parity equations but do not exploit underdetermined parity equations in their reconstructions. The neural feature construction makes those equations available. This limits conclusions about the strongest achievable classical performance, without invalidating RS83's packet budget.

## 4.2 Why does IN fail even at 0–2 losses?

**The missing surviving-coefficient clamp is confirmed.**

The neural update at lines 547–557 performs an unconstrained residual update followed by the prescribed projections.

\[
Z_{t+1}=\Pi_{\tilde C}\bigl(Z_t+f_\theta(Z_t,\mathrm{RX},M,\ldots)\bigr).
\]

There is no subsequent assignment enforcing the received coefficient values.

POCS, by comparison, repeatedly applies the equivalent of

\[
Z_{t+1}=Z_{\rm received}+(1-M)\odot\Pi_{\tilde C}(Z_t).
\]

It then applies a terminal covariance projection.

| Complete-recovery regime | MSE |
|---|---:|
| IN | 0.120573653 |
| POCS | 0.026919563 |
| MMSE | 0.030298747 |
| KLT | 0.024572741 |
| DescFree-RS83 | 0.039538554 |

IN produces approximately **4.48×** the POCS error despite sharing the fully recovered quantized waveform information.

The source permits unnecessary modification of known coefficients. The unfavorable training-loss trajectory provides additional evidence of optimization difficulty. The available artifacts cannot uniquely attribute the entire error gap to the missing clamp.

## 4.3 Would clamping fix IN against RS83?

**No simple clamp establishes that conclusion. I found a direct mathematical obstruction.**

### A. Exact coefficient preservation can conflict with G1

For a completely decoded waveform, let \(Z_K\) contain the 48 known non-DC coefficients per channel and \(Z_U\) the remaining coefficients.

Exact covariance matching requires

\[
Z_KZ_K^\top+Z_UZ_U^\top=128\tilde C.
\]

Consequently, a necessary feasibility condition for simultaneous exact coefficient preservation and covariance matching is

\[
R=\tilde C-\frac{Z_KZ_K^\top}{128}\succeq0.
\]

I independently reconstructed the quantized descriptor and waveform coefficients using the permitted DEV21 training partition and the frozen codec configuration.

| Mathematical check | Result |
|---|---:|
| DEV windows examined | 384 |
| Windows with a negative eigenvalue of \(R\) | **355/384** |
| Windows where the minimum covariance discrepancy already exceeds \(10^{-4}\) | **353/384** |
| Median lower bound on relative Gram error | 0.013354 |
| Maximum lower bound | 0.230821 |

The lower bound uses the Frobenius norm of the negative spectral part of \(R\), divided by the target covariance norm.

Thus **91.93% of the complete-recovery windows cannot simultaneously preserve every decoded coefficient exactly and satisfy the deployment covariance tolerance.**

The independently quantized waveform and covariance descriptor can be mutually inconsistent.

I also checked partial recovery. A conservative diagonal-only feasibility bound already identifies 796 incompatible primary window-mask combinations across 139 of the 182 primary masks.

### B. Repairing complete recovery alone cannot rescue the screen

The complete-recovery regime carries 65.194862% of the mixture probability. Replacing IN's complete-recovery performance with POCS performance while keeping all other regimes unchanged gives

\[
\mathrm{MSE}_{\rm repaired}
=0.233679808
-0.651948620(0.120573653-0.026919563)
=\boxed{0.172622153}.
\]

RS83 achieves `0.053549250`.

Even granting IN **perfect zero MSE** at 0–2 losses leaves unconditional MSE of

\[
\boxed{0.155071981},
\]

assuming its other regimes remain unchanged.

Furthermore, G4 evaluates only 3–5 erasures. Passing it requires primary MSE at most

\[
0.98(0.039525917)=0.038735399.
\]

That requires a **90.61% reduction** from the observed IN primary error.

A different, jointly designed consistency-aware decoder could have different performance. The present evidence cannot establish its counterfactual accuracy, and no post-DEV redesign was trained during this audit.

---

# 5. P3 projection, latency and final gates

The recorded rank-test maximum was `2.5940 × 10⁻¹⁵`. My independent numerical reconstruction across ranks 0–6 also remained below `3 × 10⁻¹⁵`.

The saved worst deployment Gram error was `1.9067 × 10⁻⁶`, safely below the registered tolerance.

| Gate | Independent assessment | Verdict |
|---|---|---|
| G1 | FP64 and deployment Gram tolerances satisfied | PASS |
| G2 | +13.284%, lower endpoint −1.852% | **FAIL** |
| G3 | −27.330% temporal gain | **FAIL** |
| G4 | −944.019% against RS83 | **FAIL** |
| G5 | −336.383% unconditional gain | **FAIL** |
| G6 | 0/6 joint wins | **FAIL** |
| G7 | Recorded IN p99 3.246361 ms | PASS |
| G8 | Median difference −2.316%, 12.564 GPU-min, 12.189 CPU-min | PASS |

Latency and resource accounting were reconciled against the saved profiles and logs. No GPU benchmark or neural retraining was performed during the read-only audit.

### Sharpest forensic insight — P3

**The proposed hard coefficient clamp is mathematically incompatible with the registered covariance tolerance on 353 of 384 fully decoded DEV windows.**

This exposes a deeper issue than residual-network instability. Independent quantization of covariance and waveform information creates inconsistent reconstruction constraints, while RS83 avoids the descriptor allocation and fully recovers its waveform stream throughout the primary regime.

The projection implementation passes its numerical correctness gate. The registered communication and reconstruction design fails its practical screening gates.

**R14-P3 KILL — UPHELD, 3/8.**

---

# 6. Sixteen-holdout firewall verification

| Check | R14-P2 | R14-P3 |
|---|---|---|
| Early `sys.addaudithook` | Present | Present |
| Prohibited path filtering | Present | Present |
| Authorized dataset inputs | CLINC150 training pool and DEV-VAL | UCIHAR-DEV21 training partition |
| Explicit locked dataset input references | None found | None found |
| Recorded prohibited reads | 0 | 0 |
| Leakage into training or calibration identified | None | None |
| Holdout accessed during this audit | 0 | 0 |

P3's DEV21 manifest fingerprint matches the recorded run. Its 12 TRAIN, three CAL and six DEV participants are disjoint. The manifest records zero overlap with CONFIRM9, and the six loaded inertial-channel fingerprints match.

**Forensic qualification:** neither historical execution supplies an independent kernel-level file-access trace. P2 records its permitted reads and denied-open count. P3 assigns `forbidden_reads=0` after successful guarded execution at line 797. That field is a declaration, rather than an independently accumulated access counter.

The available code, manifests, logs and receipts support the recorded **0/16 holdout-opening status**. They cannot independently prove the absence of every possible historical filesystem access.

No evidence warrants reversing either isolation gate or authorizing confirmation access.

---

# 7. Final disposition

| Experiment | Final disposition | Confirmation authorization |
|---|---|---|
| **R14-P2 · Blind-2** | **KILL UPHELD — 7/8, G4 failed** | **NO** |
| **R14-P3 · Blind-7** | **KILL UPHELD — 3/8, G2–G6 failed** | **NO** |

**Authorized confirmation opens remain 0/16. All sixteen holdouts must remain sealed.**

Both experiments provide credible negative DEV screening evidence. Neither meets the conjunctive advancement requirements.

**Audit completed read-only. Zero files written. Zero Git operations. Zero confirmation accesses.**