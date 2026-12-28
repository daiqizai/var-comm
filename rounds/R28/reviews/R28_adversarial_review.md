# R28-REV — Hostile Cross-Model Survivor Challenge

**Cycle 7 · Round 4 | Independent adversarial adjudication**

## 1. Binding verdict

**Authorize ONE challenge, subject to the mandatory gates below.**

| Candidate | Scientific leverage /10 | Discriminating power /10 | Baseline toughness /10 | Feasibility & audit hygiene /10 | Total /40 | Decision |
|---|---:|---:|---:|---:|---:|---|
| R28-C1 — DINOv2 / ALOI-VIEW | 10 | 9 | 9 | 6 | **34** | **CONDITIONAL AUTHORIZE** |
| R28-C2 — VAR / Soft-input FEC | 9 | 8 | 5 | 4 | **26** | **DEFER — CODE QUALIFICATION REQUIRED** |
| R28-C3 — EnCodec / Perceptual search | 6 | 5 | 4 | 3 | **18** | **KILL THIS DESIGN** |

| Budget item | A800 GPU-hours |
|---|---:|
| Remaining before R28 | 4.5268 |
| Maximum authorized R28 charge | 0.2000 |
| Minimum remaining after compliant execution | **4.3268** |

The second GPU stays idle under this authorization. Available compute does not justify an inadequately controlled experiment.

This review uses exclusively the R28 dossier and the three permitted historical audits. All new numerical thresholds below are **proposed R28 preregistration requirements**. They must not be attributed retrospectively to earlier rounds.

---

# 2. R28-C1 — CONDITIONAL AUTHORIZE, 34/40

## 2.1 R26 residual audit conditions

The [R26 independent audit](../../R26/reviews/R26_audit_C1_P1FIX_codex.md) supports administrative closure of both outstanding conditions, provided the restrictions become binding parts of the registration and subsequent reporting.

| Condition | Adjudication |
|---|---|
| P1-2 — Cooperation overhead | **CLOSED BY RESTRICTED CLAIM.** Cooperative RS(3,1) remains an analytical upper bound excluding inter-camera payload exchange, synchronization and associated latency. No deployable matched-total-resource claim is permitted. |
| P2-2 — Missing historical probe | **CLOSED BY DISCLOSURE.** R25's 83.83% receipt remains unavailable. R26's 84.54% is a separately charged replacement measurement. The discrepancy is 0.71 percentage points. |

Retain `PHASE_A_MIXED`. Neither correction establishes historical reproducibility of the missing probe or measures cooperation bandwidth.

An additional reproducibility limitation survives. R26's original logits were unavailable for independent beta refitting, and its utility exports supported calibration reconciliation only to approximately \(9.1\times10^{-11}\). R28 must supersede that export standard.

## 2.2 The ALOI transfer experiment has three serious traps

**First, preprocessing changes object geometry.** A direct square center crop of 192×144 discards 25% of the horizontal field. An anisotropic resize changes object shape. Either can change viewpoint discrimination and the apparent value of pose alignment.

Freeze black padding of 24 pixels above and below the original image, producing 192×192. Antialias-resize to the canonical 128×128 COIL optical grid, apply the frozen optical operator there, then apply the registered DINOv2 preprocessing. No foreground crop, background normalization, object-dependent scaling or alternative preprocessing selected after inspection.

**Second, SNR transfer and recognition-regime transfer are different hypotheses.** COIL's M1 may produce nearly perfect or nearly random ALOI recognition. Both regimes can mechanically extinguish the interaction being tested.

I require **100 disjoint CALIB objects and 100 CONFIRM objects**, each forming its own 100-class recognition task. Use CALIB exclusively to select one primary optical level from the immutable `L2, L3, M1` ladder. Evaluate all three levels on CONFIRM with no subsequent selection.

The primary selection rule is specified in S2. This is operating-point-matched external validation. The exact-M1 result remains the separate zero-tuning transfer result.

**Third, 1,000 available objects do not constitute a 1,000-object experiment.** The confirmatory sample contains 100 objects. The experiment transfers across acquisition environments while holding class count fixed. The dossier's proposed optional 200-class expansion is rejected.

ALOI also supplies sequential turntable views. Any interpretation involving simultaneous distributed cameras requires separate validation.

## 2.3 The conditional-shuffle control is necessary but potentially misleading

Let \(N\) denote the eight-cell history histogram, \(S(N)\) its three singleton and three pairwise counts, and \(Z\) the underlying E/O regime.

Equal first- and second-order population probabilities do **not** imply that the six empirical counts carry zero regime information at finite \(H\). Their joint sampling distribution can remain informative.

Therefore, Six-Stat must implement the exact posterior obtained by summing multinomial likelihoods over **every** compatible histogram.

For the shuffle control, replace \(N\) by an independent draw from the frozen mixture distribution conditional on \(S(N)\). Apply the original Full policy to this replacement history while retaining the actual evaluation regime. Exact conditional averaging is preferable to sampled permutations.

A conditional shuffle can perform worse than optimal Six-Stat simply because it randomizes the Full decision. Consequently, R26's 128.91% minimum removal is compatible with a correctly implemented control. It does not independently establish the size of the physical mechanism.

The decisive comparison is held-out **Full versus exact Six-Stat**, with all policy construction and calibration frozen before evaluation.

## 2.4 The three-way decomposition must survive an order reversal

The R26 ordered decomposition gave 28.83% rigid constraint, 34.02% alignment and 37.15% recalibration. Reversing the order reduced recalibration's attribution to 4.87%.

That is substantial interaction dependence.

Write \(K_{r,b}=\kappa_3(r,b)\), with \(r\in\{I,W,C\}\) denoting `indep_pose`, `wrong_pose`, `common_pose`, and \(b=0,1\) denoting `fixed_beta1`, `subset_beta`.

Define positive contributions as reductions in signed \(\kappa_3\).

| Component | Ordered path | Reversed path |
|---|---|---|
| Rigid shared phase | \(R=K_{I,0}-K_{W,0}\) | \(R'=K_{I,1}-K_{W,1}\) |
| Alignment | \(A=K_{W,0}-K_{C,0}\) | \(A'=K_{W,1}-K_{C,1}\) |
| Recalibration | \(B=K_{C,0}-K_{C,1}\) | \(B'=K_{I,0}-K_{I,1}\) |

Require both telescoping identities and export

\[
T=R+A+B=R'+A'+B',\qquad
J=B'-B.
\]

The R26 interaction reference is \(J=-0.190793399\).

A signed reduction crossing zero can increase absolute sensitivity. Hence both signed and absolute suppression require explicit testing. Wrong-pose misalignment must change relative angles and cannot be a global phase permutation.

A replicated interaction would support order-dependent contributions. Fixed universal causal percentages would remain unjustified.

---

# 3. R28-C2 — DEFER, 26/40

## 3.1 The dossier overstates the historical result

The [R25 independent audit](../../R25/reviews/R25_audit_P1_codex.md) upheld `KILL_STOP-S2_SUBTHRESHOLD_MIXED`.

Law 25 concerns autoregressive trajectory sensitivity and source-relative distortion. The channel-decoding result was a separate exploratory diagnostic.

At 4.02 dB, preserving systematic information after RS failure removed **92.72%** of the nominal MMSE advantage. The residual LPIPS gain over SoftFallback was 0.005091. DINO and Qwen superiority remained unestablished.

This is exactly the setting where weak decoding implementations can manufacture another apparent semantic-communication victory.

## 3.2 Exact bit accounting and conditioning

The historical audit verifies a correctly available common scale-1-through-5 prefix and a 432-channel-bit charge for scale 6. It also describes generated fine-scale continuations beginning at scale 7.

The published audit does not separately certify every S4/S5 continuation input through a complete token trace. A new experiment must explicitly establish the following contract.

| Resource | Required treatment |
|---|---|
| Scales 1–5 | Identical clean prefix tokens, model context and prefix acquisition charge across arms |
| Scale 6 | Exactly 432 unit-energy BPSK uses for every arm |
| Scales 7–10 | Identical generation algorithm, zero transmitted fine-scale bits, no access to true fine tokens |
| Class conditioning | Shared null class, zero class bits |
| Randomness | Paired Gaussian vectors and paired continuation random draws, if stochastic |

The suffix **values** should be allowed to differ because different scale-6 estimates induce different continuations. Giving coded arms clean fine-scale information invalidates the comparison.

### Address accounting

A defensible design needs both of the following position policies.

- **Fixed spatial policy.** For 27 retained tokens, omit \((2i,2j)\) for \(i,j=0,1,2\). For 30 retained tokens, omit \((i,i)\) for \(i=0,\ldots,5\). Both require zero address bits.
- **Common-prefix entropy policy.** Retain the 27 or 30 highest-entropy positions using the shared prefix prior and deterministic raster-order tie-breaking. Verify identical TX/RX position hashes. This also requires zero address bits and preserves R25's stronger position-selection principle.

A freely adaptive source-dependent mask costs up to

\[
\left\lceil\log_2{36\choose9}\right\rceil=27,\qquad
\left\lceil\log_2{36\choose6}\right\rceil=21
\]

bits under fixed-length enumerative addressing. Those bits must come out of the 432-use budget whenever the receiver cannot reconstruct the mask independently.

## 3.3 The proposed coding baseline is presently unspecified

“LDPC or Polar or BCH” is a menu, not a qualified competitor.

One concrete resubmission could use full-rank, systematic, deterministic PEG-constructed LDPC matrices of dimensions \(108\times432\) and \(72\times432\), column weight three and respective row weights 12 and 18. Freeze the realized matrices and permutations by digest.

Require soft sum-product BP with a fixed iteration cap, syndrome checks, reliability-based Gaussian elimination and order-1 OSD. Evaluate the original BP candidate and all distinct OSD candidates using the actual AWGN likelihood. Order-1 reprocessing alone entails up to 325 or 361 test patterns per block.

A second independent family could use a shortened \(N=512\) polar construction with 80 verified shortened output symbols, a frozen reliability construction specific to shortening, and SCL width 32 or 64. Any CRC must fit inside the existing redundancy allowance.

Neither construction earns the label “strong baseline” through its name. Both need measurements.

### Binary-input finite-blocklength sanity check

I independently evaluated the binary-input AWGN second-order normal approximation in memory for \(n=432\). With unit-energy BPSK,

\[
i(Z)=1-\log_2\!\left(1+e^{-4\gamma-\sqrt{8\gamma}Z}\right),
\quad C=E[i],\quad V=\operatorname{Var}(i),
\]

\[
\epsilon_{\rm NA}\approx
Q\!\left(\frac{432C-k}{\sqrt{432V}}\right),
\qquad \gamma=10^{E_s/N_0({\rm dB})/10}.
\]

| \(E_s/N_0\) | Uncoded BER | Binary-input \(C\) | Approx. BLER, \(k=324\) | Approx. BLER, \(k=360\) |
|---:|---:|---:|---:|---:|
| 1 dB | 5.628% | 0.7951 | 0.0782 | 0.8855 |
| 2 dB | 3.751% | 0.8598 | 0.0000345 | 0.1687 |
| 3 dB | 2.288% | 0.9124 | <0.000001 | 0.000254 |
| 4 dB | 1.250% | 0.9510 | <0.000001 | <0.000001 |
| 5 dB | 0.595% | 0.9762 | <0.000001 | <0.000001 |

These are approximations, excluding the third-order term. They are neither measured code performance nor rigorous finite-length bounds. Extreme tails should not be interpreted literally.

The approximate 10% BLER crossings are **0.94 dB** and **2.14 dB**. The dossier's suggestion that protection is nearly error-free throughout the entire low-SNR range is unsupported.

Before resubmission, require at least 10,000 independent uniform-message trials per qualification point, measured BER/BLER curves, undetected failures, true-codeword list inclusion, decoder latency and memory. Require each selected rate to achieve a one-sided 95% BLER upper bound below 10% within 1.0 dB of its approximate crossing.

## 3.4 The minimum meaningful receiver comparison

1. Uncoded Hard-Channel.
2. Uncoded Joint-Bayes-MMSE.
3. Pure channel-likelihood soft FEC with frozen prefix-prior imputation at omitted positions.
4. The identical FEC list reranked using

\[
\log p(y\mid c)+\sum_{j\in\mathrm{kept}}\log p_{\rm VAR}(v_j\mid P).
\]

5. Channel-only and joint posterior list-mean embedding estimates, preventing a MAP-versus-MMSE estimator mismatch.
6. Noise-free full-token and noise-free omitted-token controls to isolate the irreducible omission penalty.

No whole-grid discard. No oracle decoder-success flags. No same-scale causal inpainting assumption unless the frozen model actually supports that conditioning.

A source-informed prior used to select a mask must be disclosed even for the channel-only decoding arm.

### Runtime objection

R25's audited S4/S5 increment was **233.1483 seconds**. Under three paired draws, its eight receivers and three SNRs imply 4,608 image-draw-arm evaluations.

The proposed five-SNR experiment with two code families, two rates, two decoding modes and two uncoded arms already implies 9,600 evaluations. A crude proportional projection gives approximately **486 seconds** before additional qualification work. Adding both mask policies raises that projection to approximately **874 seconds**.

These are workload estimates. Actual CPU OSD/SCL and batched GPU runtimes are **NOT_RUN**.

A 600-second authorization would invite post hoc removal of the strongest competitors or incomplete grounding evaluation. Return with measured code qualification and a complete dry-run timing receipt.

**Decision — DEFER. Zero R28 GPU authorization.**

---

# 4. R28-C3 — KILL THIS DESIGN, 18/40

The [R20 independent audit](../../R20/reviews/R20_independent_audit.md) established a genuine waveform result with a substantially weaker recognition result.

| Diagnostic | Audited finding |
|---|---:|
| P2 SI-SDR improvement | +0.39150 dB |
| P4 SI-SDR improvement | +0.37869 dB |
| P2 WER change | +0.4016 pp [−1.3508, +2.1435] |
| P4 WER change | −0.6474 pp [−1.4827, +0.1636] |
| J4 WER change | **−1.2581 pp [−2.3386, −0.3198]** |

The P2 result is inconclusive. Calling it a demonstrated null effect overstates the evidence. J4 also supplies an important existing recognition competitor omitted from the proposed challenge.

### The compute premise fails scrutiny

For four RVQ stages, the candidate-evaluation ratio of width-four beam search to greedy is approximately

\[
\frac{1+3(4)}4=3.25.
\]

That counts codebook candidate evaluations. R20's 12.25× figure at width 16 has the same limitation.

Perceptual search additionally requires decoder-state propagation, convolutional history, candidate waveform construction and spectral scoring. Exact causal scoring requires the correct LSTM state for every surviving trajectory. Resetting local windows introduces an uncontrolled objective approximation. A decoder Jacobian introduces its own computation, storage and linearization errors.

No evidence demonstrates compliance with the proposed 4× **end-to-end encoder** budget.

### The packet comparison is also incomplete

The dossier's R27 figures imply an 8.27-point WER gap between four and two codebooks. They establish a powerful rate-allocation threat, although they do not themselves measure RS protection.

An actual comparison needs native Greedy4, J4, P4, the strong R20 E control, perceptual search, and equal-wire-rate Greedy plus RS UEP. It must account for final partial packets, packet headers, byte alignment, parity, delay and paired burst-erasure traces. The R20 audit already identified a 58-byte discrepancy between contiguous and separately aligned packing.

A future proposal would need FIT-only evidence of faithful perceptual-ranking approximation against state-preserving full decoding, measured encoder compute, and a frozen packet protocol. WER must use paired speaker-cluster inference with identical ASR precision and decoding.

The current proposal combines an unvalidated search approximation, an unqualified compute claim and an unspecified protection baseline. A negative result would be difficult to interpret.

**Decision — KILL THIS DESIGN. Preserve the R20 exploratory waveform finding. Zero R28 GPU authorization.**

---

# 5. Binding hardened stage gates — R28-C1 ONLY

The following language is intended for direct preregistration.

## S1 — Freeze, physical separation and integrity

**Cumulative pilot wall cap 60.000 s. Peak allocated ≤16.000 GiB. Peak reserved ≤16.000 GiB.**

A separate CPU-only offline acquisition and physical-splitting operation is permitted before the pilot, capped at 1,800 seconds with zero GPU allocation. Record its complete wall charge separately.

1. Freeze the official archive URL, expected 1,913,379,328-byte length, acquired archive SHA-256, dataset provenance and applicable research-use terms. HTTP success alone is insufficient.
2. Before reading image payloads, rank canonical object numbers 0001–1000 lexicographically by SHA-256 of ASCII `R28-ALOI-v1/<four-digit-id>`, breaking ties by numeric ID.
3. Assign ranks 1–100 to `ALOI-CALIB`, 101–200 to `ALOI-CONFIRM`, and 201–1000 to `RESERVED`.
4. An isolated offline custodian may process archive headers and seek past unselected payloads. Extract exactly 7,200 CALIB images and 7,200 CONFIRM images. Reject duplicate members, traversal, links, missing angles and unexpected file types. Never extract or decode the 800 reserved objects.
5. The pilot receives neither archive access nor any reserved path or manifest. Mount CALIB alone initially. Keep CONFIRM inaccessible until S2 passes. Record independently enforced access boundaries and attempted-open logs.
6. Existing locked holdouts remain **0/18**, including metadata and filename inspection. No private credentials. No network access by the runner.
7. Freeze source and model digests, preprocessing, five seeds, optical parameters, E/O laws, regime prior, action space, \(w=0.23\), normalization of \(g_2,g_3\), beta optimization, tie rules, codec framing and interleaving schedule. Require demonstrable equivalence to the inherited R26 definitions. The four reviewed documents do not contain every executable definition.
8. Bind the two R26 administrative corrections into the signed registration.

**STOP** on any missing binding, physical separation failure, provenance mismatch or unauthorized open. No replacement objects.

## S2 — CALIB-only operating-point lock

**Cumulative pilot wall cap 180.000 s. Peak allocated ≤16.000 GiB. Peak reserved ≤16.000 GiB.**

Use only the 100 CALIB objects.

- View index \(j=0,\ldots,71\). Assign \(j\bmod3=0,1,2\) to gallery, calibration and evaluation respectively.
- Use the immutable three-level ladder `L2, L3, M1`.
- Determine five-seed mean single-view Acc1 for each level.
- Require a pre-existing, independently identifiable COIL M1 single-view Acc1 reference \(a_{\rm ref}\) under the same recognition definition. The R26 L1 replacement probe cannot substitute for M1.
- Eligible levels satisfy \(0.30\le Acc1\le0.85\) and \(|Acc1-a_{\rm ref}|\le0.075\).
- Choose the eligible level minimizing absolute reference discrepancy. Resolve exact ties in order `M1`, `L3`, `L2`.
- Freeze the selected level and all remaining settings before CONFIRM access. No optimization against fusion gain, suppression, shuffle removal or codec performance.
- Demonstrate a bounded execution forecast for the complete remaining matrix, including serialization, bootstrap, exports and self-replay.

**STOP `OPERATING_POINT_UNRESOLVED`** if the reference is unavailable, no level qualifies or the complete workload cannot fit. CONFIRM remains sealed.

## S3 — Frozen CONFIRM evaluation and controls

**Cumulative pilot wall cap 435.000 s. Peak allocated ≤16.000 GiB. Peak reserved ≤16.000 GiB.**

Release only the physically separated 100 CONFIRM objects.

Run the complete matrix of three levels, five seeds, six receiver definitions, both beta rules, registered \(60^\circ\) spacing and both \(0^\circ\) controls.

- Gallery, calibration and evaluation each contain 24 disjoint viewpoints per object using the S2 assignment.
- At \(60^\circ\), use the three angles indexed by \(j,j+12,j+24\bmod72\).
- `0° D` duplicates the same degraded observation exactly.
- `0° I` uses the same underlying azimuth with independently keyed optical perturbations.
- Verify `0° D` fixed-beta feature averaging preserves the singleton prediction for every nonempty subset.
- Preserve the original registered wrong-pose construction and verify that it is genuinely misaligned at \(60^\circ\).
- Fit subset betas exclusively on calibration viewpoints. No evaluation labels or evaluation-derived utility estimates may enter fitting or policy selection.
- Export every calibration fit, including failed fits, diagnostic fits, objectives and raw logits.
- Require CONFIRM primary single-view Acc1 within [0.30, 0.85] and within 0.10 of its CALIB estimate.

Failure of the last condition yields `OUT_OF_REGIME_INCONCLUSIVE`. No primary-level substitution is permitted.

## S4 — Exact Bayes, mechanism and serialized communication tests

**Cumulative pilot wall cap 650.000 s. Peak allocated ≤16.000 GiB. Peak reserved ≤16.000 GiB.**

Enumerate all multinomial histograms for \(H=4,8,16\). Verify normalization, equality of E/O population singleton and pairwise probabilities, and exact six-stat likelihood aggregation.

Use \(H=16,\ w=0.23\) at the locked primary optical level for the following conjunctive scientific gates.

Define \(F,S,Q\) as held-out expected accuracy-equivalent utilities under Full, exact Six-Stat and conditional shuffle. Use `feature_avg` with registered subset calibration as the primary receiver.

For all inference, resample 100 CONFIRM objects with replacement using 20,000 paired cluster draws, NumPy PCG64 seed `20261229`. Retain all views, seeds, erasure outcomes and arms within each sampled object. Recompute nonlinear quantities in each resample. Use fixed gallery and calibration fits. Report paired 95% percentile intervals with linear quantile interpolation.

Here \(L(X)\) and \(U(X)\) denote the lower and upper endpoints. The primary claim requires every applicable gate jointly. Any separately promoted secondary finding requires simultaneous multiplicity control.

### Gate A — Law 22 transfer

Require all of the following.

- \(F-S\ge0.001\) in normalized accuracy-equivalent utility.
- \(L(F-S)>0\).
- \(F-S>0\) in all five seeds.
- \(L(F-Q)>0\).
- \(Q-S\le0.10(F-S)\), equivalent to at least 90% removal relative to the Full–Six gap.
- Full exceeds the best calibration-selected history-independent action with a positive paired lower bound.

Export all zero-gain cases and uncapped shuffle-removal ratios. No qualifying-row filtering may determine the primary verdict.

### Gate B — Law 24A suppression and decomposition

Require all of the following.

- \(T\ge0.10\) and \(L(T)>0\).
- \(L(R)>0,\ L(A)>0,\ L(B)>0\).
- \(U(J)<0\).
- \(L(|K_{\mathrm{feature\_avg},1}|-|K_{C,1}|)>0\), with point difference at least 0.05.
- \(L(T_{60^\circ}-T_{0^\circ D})>0\) and \(L(T_{60^\circ}-T_{0^\circ I})>0\).
- Both decomposition identities reconcile to absolute error ≤\(10^{-12}\).

Report all reversed components and intervals regardless of sign. Do not require reproduction of COIL's component percentages. A reversed recalibration contribution compatible with zero must remain visible.

If suppression survives while the ordered components or interaction fail, classify the mechanism as `SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED`.

### Gate C — Real codec and latency

Serialize actual INT8 packets and decode exclusively from received bytes. Record every payload byte, scale, zero point, FP32 metadata field, header, padding bit and packet boundary. Reconcile the inherited 1,536 padding bits wherever the inherited framing applies.

Require exact encoder/decoder agreement on clean packet contents and equal counted wire bits across the uncoded and interleaved schedules.

- Require \(L(U_{\rm INT8}-U_{\rm FP32})>-0.005\) for the matched uncoded primary policy.
- Require the serialized INT8 Full–Six comparison to retain a positive lower bound.
- Evaluate a fixed, reversible \(+1\)-block interleaver against equal-wire-rate uncoded INT8 on paired channel sequences, including boundary and flush costs.
- No fresh independent channel realizations may be granted exclusively to the interleaver.

For a linear penalty per additional block, export

\[
\lambda_{\rm lat}^{*}
=U_{\rm interleaved}-U_{\rm uncoded}.
\]

Declare `INTERLEAVING_SUPPORTED` only if the point estimate is at least 0.001 and its paired lower bound exceeds zero. Declare `INTERLEAVING_HARMFUL` if the upper bound is below zero. Otherwise declare `INTERLEAVING_UNRESOLVED`.

The interleaving outcome is a separate engineering finding. It cannot rescue a failed mechanism gate.

**RS(3,1) is analytical only.** Charge its actual source dimension and three transmitted coded blocks. Do not grant recovery of three independent full-size camera payloads from one coded block. Explicitly exclude inter-camera cooperation and synchronization bandwidth from the analytical accounting in every relevant table and caption.

## S5 — Immutable exports, self-replay and independent certification

**Cumulative pilot wall cap 720.000 s, including teardown. Peak allocated ≤16.000 GiB. Peak reserved ≤16.000 GiB.**

Export lossless IEEE-754 binary64 records or round-trip-safe hexadecimal float64 representations for every numerical input needed to reproduce reported calculations.

Minimum mandatory contents:

- Object, view, seed, optical level, receiver, beta variant, subset and control identifiers.
- Raw calibration and evaluation logits, optimization inputs, fitted parameters and objective values.
- Per-object utilities, erasure-mask outcomes, histogram likelihoods, posterior decisions, action tables and shuffle weights.
- All \(g_2,g_3,\kappa_3\) inputs, ordered and reversed contrasts, zero denominators and failed cases.
- Actual serialized packets or losslessly reconstructible byte streams, framing ledgers and paired channel traces.
- Complete bootstrap index matrix, seeds, quantile convention and reduction order.
- Per-attempt timing, resource peaks, access receipts, configuration, source and model digests.

Preserve native inference precision honestly. Casting rounded aggregates to float64 does not repair missing raw information.

Require a fresh self-replay from sealed raw exports with

\[
\boxed{\max_{\text{all metrics, CI endpoints, ablations}}
|\mathrm{replay}-\mathrm{reported}|\le10^{-12}}.
\]

Counts, discrete decisions, packet lengths and bootstrap indices must match exactly.

Hash finalized artifacts using an external, non-self-embedding SHA-256 ledger. No subsequent mutation.

A separate independent Codex `--effort xhigh` CPU-only audit must reconstruct the calculations from the sealed unit records, independently implement the central Bayes and decomposition checks, and satisfy the identical tolerance. No new GPU allocation or locked-holdout access is authorized for that audit.

Until the independent audit passes, the highest permissible status is `PENDING_INDEPENDENT_AUDIT`.

---

# 6. Mandatory resource enforcement

| Stage | Cumulative pilot wall seconds | `peak_allocated_gib` | `peak_reserved_gib` |
|---|---:|---:|---:|
| S1 | 60.000 | ≤16.000 | ≤16.000 |
| S2 | 180.000 | ≤16.000 | ≤16.000 |
| S3 | 435.000 | ≤16.000 | ≤16.000 |
| S4 | 650.000 | ≤16.000 | ≤16.000 |
| S5 | 720.000 | ≤16.000 | ≤16.000 |

All limits are inclusive and cumulative across attempts.

- Use one A800 and one owned GPU worker. Start the external monotonic clock before pilot imports and model loading.
- Impose a conservative allocator ceiling below 16 GiB, bounded batches and explicit allocated/reserved peak assertions after synchronized work units. `expandable_segments:True` alone is insufficient.
- Preserve lifetime maxima across stages and attempts. No peak-counter reset may conceal earlier usage.
- An external supervisor must refuse work units that cannot finish inside the stage deadline with a termination margin. Reserve at least 15 seconds for shutdown and enforce an independent process-group watchdog.
- Include failures, warm-up, compilation, retries, serialization, bootstrap, self-replay and cleanup in the charge. Record offline custody and independent CPU audit time separately.
- No post-kill diagnostic continuation, second allocation, retrospective cap adjustment or uncharged retry.

Any actual resource breach yields `KILL_STOP_RESOURCE_BREACH`, even if the scientific estimates look favorable.

# 7. Advisor-report decision rules

| Observed outcome | Permitted conclusion |
|---|---|
| Gates A, B and C codec fidelity pass, independent audit passes | `PASS_PHASE_B_EXTERNAL_TRANSFER` within the registered recognition regime |
| A passes, B fails | Higher-order adaptive utility transfers. Three-way common-pose mechanism remains unconfirmed. |
| B passes, A fails | Pose suppression transfers without demonstrated frozen-weight adaptive utility. |
| Valid operating point, material transfer thresholds fail | `FAIL_PHASE_B_TRANSFER` under this protocol. Report intervals and distinguish imprecision from directional contradiction. |
| Optical eligibility fails | `OUT_OF_REGIME_INCONCLUSIVE` |
| Audit, firewall or resource violation | `INVALID_OR_KILL_STOP` |
| C2 | `DEFERRED_SOFT_FEC_NOT_RUN` |
| C3 | `KILLED_DESIGN_PERCEPTUAL_SEARCH_NOT_RUN` |

**Final recommendation for the seventh advisor report:** concentrate R28 on the external falsification of the strongest surviving physical mechanism. Preserve R25's conditional Bayesian observation and R20's waveform improvement at their audited evidentiary levels.

The most valuable R28 outcome may be a clean external failure. Preserve it without changing the optical level, receiver, weight or success threshold.

---

**Review compliance:** Four permitted documents inspected. Zero Git commands. Zero file writes. Zero locked holdouts accessed. Zero reserved manifests inspected. Zero GPU allocations. No dataset download or experimental execution. All proposed implementation and performance checks remain `NOT_RUN` pending authorized execution.