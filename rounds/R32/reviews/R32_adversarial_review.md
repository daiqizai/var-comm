# R32-REV — Independent hostile survivor-challenge audit

**Binding disposition — two narrowly scoped authorizations, one immediate kill. No holdout release.**

| Target | Binding verdict | Authorized scope | Maximum GPU-min |
|---|---|---|---:|
| R32-C1 | **`AUTHORIZE`** | CALIB-only preprocessing qualification and measured reference throughput | 5.0 |
| R32-C2 | **`KILL_NOW`** | None | 0 |
| R32-C3 | **`AUTHORIZE`** | FEVER training-graph census and conditional structural controls | 0 |

The authorizations below replace the corresponding dossier proposals. Their broader scientific claims remain unauthorized.

**`ALOI-CONFIRM` MUST remain 100% SEALED throughout Round 32.** This includes its manifest, images and derived representations. FEVER dev/test remain untouched, PDEBench trajectories 256–9999 remain unfetched, and historical holdout access remains **0/18**.

I conducted this review strictly read-only. No Git commands, file modifications, dataset downloads, experimental executions, GPU allocations or holdout inspections occurred.

---

# 1. R32-C1 — DINOv2 preprocessing and transfer qualification

## Binding verdict — `AUTHORIZE` with restricted scope

There is a legitimate unresolved engineering question here. The R28 diagnostic failed before identifying which preprocessing or inference operation caused the measured discrepancy.

The proposed scientific feasibility test, however, contains three fundamental errors.

## 1.1 Critical findings

### P0 — The proposed κ₃ is the wrong scientific endpoint

The dossier proposes

\[
\kappa_3^{\mathrm{proposal}}
=\mathrm{Acc}_3-2\mathrm{Acc}_2+\mathrm{Acc}_1.
\]

The inherited implementation uses the normalized third-order interaction of **logarithmic utility**, with zero utility for the empty mask.

Writing \(u_j\) for the mean utility of size-\(j\) subsets, the registered quantity is

\[
\boxed{\kappa_3=\frac{u_3-3u_2+3u_1}{u_1}}.
\]

These quantities can disagree in magnitude and sign. Even replacing logarithmic utility with accuracy would leave the proposed finite difference incorrect for the third-order interaction.

The existing S2 selection procedure explicitly excludes fusion gains, κ₃ and decomposition from eligibility.

Evidence — [R28 runner, lines 678–739](experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py#L678), [lines 1168–1228](experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py#L1168).

**Binding ruling:** The dossier's κ₃ endpoint is rejected.

### P0 — The proposed domain-transfer precheck changes the registered experiment

The inherited split and workload are as follows.

| Parameter | Registered R28 procedure |
|---|---|
| Gallery | View index mod 3 = 0 |
| Calibration | View index mod 3 = 1 |
| Evaluation | View index mod 3 = 2 |
| Optical levels | L2, L3, M1 |
| Seeds | 2401–2405 |
| Realizations | 3 |
| Eligibility | Single-view `feature_avg` Acc1 only |
| Inclusive band | \([3307/36000,8707/36000]\) |
| Selection | Minimum exact distance to \(6007/36000\) |
| Tie priority | M1, L3, L2 |

The proposed merged 48-query split destroys the calibration/evaluation distinction.

Moreover, the actual S2 extraction workload is

\[
2400+3\times5\times3\times4800
=\boxed{218,400\text{ image forwards}}.
\]

That is **30.33 times** the proposed 7,200-image benchmark, before calibration fitting and downstream scoring.

Completing extraction alone in 300 seconds would require 728 images/s even with zero startup overhead.

A successful clean benchmark cannot certify full Phase-B runtime. A clean-accuracy collapse cannot establish failure under the registered degraded operating conditions.

### P0 — Full/Six regime accuracy is being confused with empirical utility

The R28 audit already independently reconstructed the exact \(H=16\) channel quantities.

| Quantity | Value |
|---|---:|
| Full regime accuracy | 0.907321394 |
| Six-stat regime accuracy | 0.781696528 |
| Histograms | 245,157 |
| Six-stat equivalence classes | 194,769 |

These follow from the channel construction. They provide no new ALOI evidence.

The scientific Full–Six result requires calibration-frozen action policies and independently evaluated receiver utility. The dossier also substitutes receiver names that do not reproduce the registered six-receiver matrix.

Evidence — [R28 audit, lines 161–173](rounds/R28/reviews/R28_audit_C1_codex.md#L161), [R28 runner, lines 1869–1937](experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py#L1869).

## 1.2 Mandatory execution contract

### Data and custody

Allow only the frozen local model, registered processor/configuration, and the existing 100-object, 7,200-image `ALOI-CALIB` extraction.

- Verify the CALIB manifest and checkpoint SHA-256 identities against R28.
- Independently restrict accessible mounts and disable network access.
- Record attempted file opens externally.
- Exclude the archive, CONFIRM manifest and directory, reserved objects, COIL images, and every historical holdout.
- Record source, environment, library, processor-class and configuration identities before inference.
- No changes to the original R28 runner or receipts.

The original COIL pipeline may be described from registered specifications only. No fresh COIL comparison is authorized.

### Hard resource contract

| Resource | Binding maximum |
|---|---:|
| GPU | 1 A800 |
| GPU allocation charge | **5.000 GPU-min** |
| CPU | 10 core-min aggregate |
| Concurrent CPU cores | 2 |
| External transfer | **0 MiB** |
| Host RAM | 12 GiB |
| GPU allocated/reserved memory | 16 GiB each |
| Total supervised wall time | **300.000 s** |
| Attempts | **1** |
| Retries following breach | **0** |

All startup, imports, loading, inference, failure handling, shutdown and receipt completion count toward the charge.

### S1 — Startup, custody and accounting qualification

**Cumulative external deadline — 120 seconds.**

The new supervisor must start before importing any numerical or model libraries.

Required separate timing receipts cover:

1. Interpreter and imports, with individual heavy-library timings.
2. Thread and environment qualification.
3. CUDA initialization.
4. Checkpoint verification and model loading.
5. Processor loading and source/configuration verification.

The previous 66.898-second startup interval included several operations. Cold filesystem latency has never been isolated as its sole cause.

**Mandatory resource safeguards**

- An independent supervisor enforces every cumulative stage deadline.
- Reserve the final 15 seconds of each deadline for cancellation and receipt completion.
- Refuse new work that cannot conservatively finish within the remaining allowance.
- No uncharged warm-up, preloaded model or retrospective deadline adjustment.
- Stop the owned process group on deadline. Never permit a timed-out import to proceed into verification or inference.

**CUDA failure-path correction**

Every measured GPU unit must use exception-safe finalization that attempts event completion, synchronization, and both lifetime peak-memory measurements. Preserve the original exception.

An independent device monitor must record process memory throughout execution. Missing measurements following a crash or forced termination are `UNKNOWN`, never zero. Incomplete accounting disqualifies resource certification.

**Receipt immutability correction**

Use a fresh exclusive attempt identity and independently controlled append-only receipts with sequence numbers, monotonic timestamps and chained digests. Persist the supervisor's start, stage transitions, child exit, actual elapsed time, termination reason and final charge.

No log truncation, replacement of raw receipts or reconstructed execution summaries. Subsequent corrections require separately attributed amendments preserving the original bytes.

Resource failure takes precedence over implementation failure. Both must be retained. No later tentative verdict may suppress a failure.

**S1 stop:** Any custody violation, identity mismatch, missing mandatory monitoring, or deadline/resource breach terminates the entire attempt.

### S2 — Controlled factorial isolation

**Cumulative external deadline — 165 seconds.**

Select exactly CALIB ranks 1–16 and view indices \(\{2,20,38,56\}\). Process index 2 first, in rank order, with batches of eight. This includes the original eight-image diagnostic stratum.

Freeze the original geometry:

\[
192\times144
\rightarrow192\times192\text{ black padding}
\rightarrow128\times128\text{ PIL bicubic}.
\]

Use identical inputs in the four cells.

| Cell | Downstream processing | Model inference |
|---|---|---|
| A | Registered HF processor | FP32 |
| B | Registered HF processor | BF16 autocast |
| C | Torch antialiased bicubic | FP32 |
| D | Torch antialiased bicubic | BF16 autocast |

Disable TF32 for the qualified FP32 reference and record the resulting execution configuration.

The Torch branch must retain FP32 resize to 256, clamping, center crop `[16:240]`, and frozen normalization.

Repeat on matched M1-degraded inputs using the original optical operator and generator seed 240102. Separately test the original float-input and rounded-PIL degraded reference paths. Keep the GPU 192→128 variant as an isolated auxiliary control.

For each image, retain processed-tensor differences, normalized CLS vectors, all pairwise cosines and failure indicators.

**Registered contrasts**

- A–B isolates model precision.
- A–C isolates downstream preprocessing.
- A–D reproduces the combined candidate discrepancy.
- The difference of precision effects across processors measures interaction.

Report minimum, median, fifth percentile and failure count. For mean contrast uncertainty, use 20,000 paired object-cluster bootstrap draws, PCG64 seed 3201, linear 2.5th and 97.5th percentiles. Preserve all four views and processing cells of each resampled object.

Thresholds apply to observed minima, independently of bootstrap results.

| Qualification | Required minimum cosine |
|---|---:|
| Clean candidate vs HF reference | 0.995 |
| GPU-origin 128-grid candidate vs HF | 0.995 |
| PIL-origin vs GPU-origin candidate | 0.998 |
| M1 candidate vs each registered reference | 0.995 |

**S2 stop:** A failing candidate is permanently disqualified from this attempt. No threshold relaxation, alternate interpolation search or replacement sample. An intact HF reference may continue to the preauthorized S3 benchmark. Invalid reference results, nonfinite values or resource failures terminate the attempt.

### S3 — Full CALIB reference throughput

**Cumulative external deadline — 270 seconds.**

Run one clean, canonical HF-FP32 extraction of all 7,200 CALIB images, batch size 64, after verifying every image digest.

Record separately:

- Image reading and digest verification.
- Decode, padding and resizing.
- HF processing and transfers.
- Synchronized model inference.
- Output serialization and complete end-to-end elapsed time.

No accuracy scoring, optical-level selection, receiver comparisons, utility fitting or policy optimization.

**S3 stop:** Before each remaining batch, apply a conservative measured runtime bound using the slowest completed full batch. If completion cannot fit, terminate and report `REFERENCE_RUNTIME_UNQUALIFIED`. No smaller-batch rescue or second attempt.

### S4 — Independent diagnostic replay

**Cumulative external deadline — 300 seconds.**

A separate CPU implementation must reconstruct the diagnostic statistics from serialized vectors, check complete sample coverage, verify all discrete decisions exactly, and reproduce FP64 summary calculations within \(10^{-12}\).

Require complete resource and custody receipts.

**S4 stop:** Missing records, replay disagreement, incomplete accounting or deadline violation yield `INVALID_OR_KILL_STOP`.

Permitted successful outcomes are restricted to preprocessing qualification or rejection, attribution of the observed discrepancy to measured contrasts, and measured clean-reference runtime.

**No Law 22/24A transfer verdict is authorized.** The remaining R28 policy-freezing, codec, replay, exact eligibility and custody requirements remain outstanding.

---

# 2. R32-C2 — Longer-horizon Burgers and global spectral escape

## Binding verdict — `KILL_NOW`

The proposed sweep cannot distinguish the scientific mechanism from the numerical behavior of the chosen solver. The linear control also contains an analytically predictable result.

### 2.1 CFL stability does not establish physical fidelity

Using the R30-audited discretization,

\[
\Delta x=\frac1{64},\qquad
\Delta t=\frac1{1280},\qquad
D=\frac{0.001}{\pi}=0.00031831.
\]

For characteristic speed \(a\), the proposed total CFL condition is approximately

\[
C_{\rm total}
=\frac{|a|\Delta t}{\Delta x}
+\frac{2D\Delta t}{\Delta x^2}
=0.05|a|+0.002037.
\]

Consequently, \(C_{\rm total}\le0.15\) requires \(|a|\lesssim2.9593\).

R30 recorded a maximum primary CFL of 0.141894. This supports the plausibility of the proposed timestep. It cannot certify all longer rollouts and perturbed forecast inputs.

The more serious problem is numerical viscosity.

For locally constant positive characteristic speed, the first-order Rusanov–Euler modified equation gives a leading artificial diffusion of approximately

\[
D_{\rm num}
\simeq\frac{|a|\Delta x}{2}
\left(1-\frac{|a|\Delta t}{\Delta x}\right).
\]

At \(|a|=1\),

\[
D_{\rm num}=0.007421875
\approx\boxed{23.3D}.
\]

| Quantity at \(\Delta T=1\) | Physical diffusion | Numerical diffusion estimate |
|---|---:|---:|
| Diffusion coefficient | 0.0003183 | 0.0074219 |
| RMS diffusion length in grid cells | 1.61 | 7.80 |

These are local linearized estimates. The actual nonlinear solution has varying wave speeds and discontinuities.

Nevertheless, the estimated artificial spreading reaches approximately one eight-cell group. That is precisely the spatial scale whose interaction the proposed experiment intends to interpret.

**Verdict on \(t=120\):** Numerical stability is plausible. Physical attribution of the resulting cancellation behavior is unqualified. The dossier supplies no mesh-convergence, solver-discrepancy or independent high-resolution propagation control.

### 2.2 The global linear control is largely predetermined

For a frozen linear operator \(L\),

\[
L(x+e_i+e_j)-L(x+e_i)-L(x+e_j)+L(x)=0.
\]

Thus \(h_{ij}=0\) identically. The interaction expansion becomes exact and the registered unscaled \(Q\) should equal one whenever its denominator is positive.

This is a useful implementation assertion. It cannot establish a newly discovered physical operating regime.

Furthermore,

\[
\langle Le_i,Le_j\rangle=e_i^\top L^\top L e_j.
\]

Global spatial support does not guarantee strong pairwise interactions. A dense orthogonal transform preserves orthogonality. A low-pass projection can eliminate much of the Haar-detail energy.

The proposed operator, cutoff and target are insufficiently specified to establish a unique experiment.

### 2.3 The parity baseline remains structurally stronger

For a common base representation, let \(L_{ij}\) denote the actual loss following the omission of pair \((i,j)\).

A perfect matching incurs mean loss over its four constituent omissions. Therefore,

\[
\min_{i<j}L_{ij}
\le
\min_M\frac14\sum_{(i,j)\in M}L_{ij}.
\]

The best individual omission has an oracle advantage over the best matching. Causal selection uncertainty determines whether the operational parity selector realizes that advantage.

This inequality alone cannot prove universal dominance of causal parity, since the causal transmitter lacks access to future targets.

R30 already established the relevant empirical failure.

| Registered primary result | Value |
|---|---:|
| Unscaled Q | +0.738921 |
| Oracle headroom | +0.649612% |
| S3 joint lower bound | +0.421319% |
| S4 joint point | −20.595974% |
| S4 joint lower bound | −26.095485% |

Source — [R30 independent audit, lines 118–136](rounds/R30/reviews/R30_audit_P1_codex.md#L118).

### 2.4 Additional fatal limitations

- The same evaluation trajectories have already influenced the choice of horizons and operators.
- Selecting the best of three horizons introduces multiplicity and exploratory selection.
- A short list of failed horizons cannot prove an airtight double-trap theorem.
- The previous custodian did not comprehensively validate range responses or charge failed acquisition attempts.
- A naive implementation of the proposed sweep entails approximately 4.06 billion cell updates across the three bases and 38 forecast inputs, before selector analysis.

**Binding closure:** Zero transfer, zero GPU-min and zero experimental CPU-min. Preserve the R30 mechanism finding and engineering failure.

A future proposal would require independently demonstrated numerical convergence and a specific falsifiable physical mechanism before reconsideration. This round authorizes neither.

---

# 3. R32-C3 — FEVER proof-graph prevalence

## Binding verdict — `AUTHORIZE` for structural census only

A real unresolved question survives R31. The canonical incompatible-hub construction may be exceedingly rare in annotated evidence graphs. Establishing its actual training prevalence is worthwhile.

The claim that inaccurate Shapley estimation provides an independent advantage is already substantially undermined by an exact analytical control.

## 3.1 Independent correction to R31

I independently enumerated the six-vertex pivotal-count distribution using two integer-arithmetic calculations.

The published R31 \(M=20\) entry is incorrect.

| Permutations | Independently verified expected completion |
|---:|---:|
| 1 | 32.000000% |
| 2 | 32.000000% |
| 5 | 29.955200% |
| 10 | 24.6431792% |
| 20 | **15.1845660%** |
| 21 | 14.4184315% |
| Exact Shapley | 0% |

The reported 14.4184% corresponds to 21 permutations. The principal conclusion survives.

The 50% hub–leaf control remains superior.

Evidence — [R31 review, lines 129–204](rounds/R31/reviews/R31_adversarial_review.md#L129).

## 3.2 An exact control eliminates the proposed estimator advantage

For the monotone binary proof game, each permutation has exactly one pivotal sentence.

If \(\phi_i\) is its exact Shapley value, then the vector of pivotal counts from \(M\) independent permutations satisfies

\[
(C_1,\ldots,C_n)\sim
\operatorname{Multinomial}(M;\phi_1,\ldots,\phi_n).
\]

An exact-score policy can draw directly from this distribution and apply identical top-\(k\) tie-breaking.

It reproduces the Monte Carlo selector's entire output distribution for **every claim, every \(M\), and every slot budget**.

Hence noisy Shapley cannot have a strictly positive expected advantage over this matched exact-score randomized control.

This closes the unique estimation-noise explanation. The remaining authorized question concerns prevalence and the performance of constrained coalition selection.

## 3.3 Mandatory execution contract

### Hard resources and data firewall

| Resource | Binding maximum |
|---|---:|
| GPU | **0 GPU-min** |
| CPU | **10 core-min total** |
| Concurrent CPU cores | 1 |
| Network transfer | **33 MiB total** |
| Host RAM | **2 GiB** |
| External wall-clock watchdog | **600 seconds** |
| Acquisition attempts | 1 |
| Resource-breach retries | **0** |

The transfer allowance includes failed response bytes and response headers. The dossier's rounded file size is a prospective estimate. I did not independently fetch or verify it.

Authorize only one supervised acquisition of the official `train.jsonl` identified in the dossier. No alternate mirrors, Wikipedia dump, sentence-text retrieval, dev/test access or model inference.

The custodian and analysis process share the stated CPU, RAM and wall limits. Apply the same independent accounting, append-only receipt and terminal-failure requirements as C1.

### S1 — Acquisition and schema integrity

**Cumulative deadline — 120 seconds.**

Require:

- Validated official source identity and expected response type.
- Streaming byte-limit enforcement.
- Complete SHA-256 and byte-count receipt.
- Exactly 145,449 training claims, with unique claim IDs.
- Recognized labels `SUPPORTS`, `REFUTES`, and `NOT ENOUGH INFO`.
- Explicit validation of the evidence-tuple schema.

Exclude NEI claims from the verifiable denominator. Preserve their count.

Invalid evidence tuples must never be silently removed from a proof to create a shorter proof. Quarantine affected claims, retain them in the verifiable denominator, and report worst-case prevalence bounds. If schema integrity or denominator reconstruction fails, stop as `INVALID_DATA`.

### S2 — Canonical structural census

**Cumulative deadline — 240 seconds.**

For each verifiable claim:

1. Represent a sentence by the literal JSON-decoded Wikipedia page identifier and nonnegative integer sentence index.
2. Ignore annotation and evidence-record IDs.
3. Treat each annotated evidence list as one conjunction.
4. Collapse repeated sentences within that conjunction.
5. Deduplicate identical conjunctions.
6. Remove every strict superset of another valid conjunction.

The resulting antichain is \(\mathcal P\). Define

\[
N=\bigcup_{P\in\mathcal P}P,\qquad
v(S)=\mathbf1\{\exists P\in\mathcal P:P\subseteq S\}.
\]

These are **minimal annotated evidence sets**. Logical minimality and completeness of the underlying factual evidence remain unknown.

Do not merge titles by case-folding, redirects, fuzzy matching or entity similarity.

**Mandatory denominators**

| Symbol | Definition |
|---|---|
| \(V\) | All verifiable training claims |
| \(A\) | Claims with at least two minimal sets |
| \(B\) | Claims with at least two minimal sets of size ≥2 |
| \(E_k\) | Claims with a minimal set of size ≤\(k\) |
| \(T\) | Exact six-vertex, two-disjoint-\(K_{1,2}\) motif |
| \(I_2\) | Registered incompatible multi-star family |

The primary \(I_2\) family requires that every minimal proof is a pair and that the resulting simple graph is a disjoint union of at least two stars, each with exactly one center and at least two leaves. No extra components or edges.

The exact R31 motif \(T\) must be reported separately.

This family has a useful exact property. Every center has strictly greater pivotal probability than every leaf, including for unequal star sizes. Consequently exact top-two always selects two centers and completes zero proofs.

The family can therefore be counted exactly without enumerating exponentially many coalitions.

**Binding prevalence stop**

Close the registered FEVER multi-star hypothesis if either

\[
100|I_2|<|A|
\qquad\text{or}\qquad
1000|I_2|<|V|.
\]

Equality passes. Use integer comparisons.

Where quarantined claims exist, apply the most favorable admissible prevalence bound before declaring rarity. If unresolved claims can reverse the decision, return `INCONCLUSIVE_DATA`.

A prevalence failure stops S3 and permits only final accounting and census reporting.

### S3 — Conditional exact selector challenge

**Cumulative deadline — 480 seconds.**

Proceed only if S2 passes.

Evaluate the full eligible \(E_2\) and \(E_3\) populations. Keep the primary multi-star family and broader top-\(k\) failures separate.

#### Exact Shapley tractability

A blanket \(n\le15\) exclusion is prohibited. Vertex count and minimal-proof count are different sources of complexity.

Use the exact inclusion–exclusion identity

\[
\phi_i=
\sum_{\varnothing\ne J\subseteq\mathcal P}
(-1)^{|J|+1}
\frac{\mathbf1\{i\in U_J\}}{|U_J|},
\qquad U_J=\bigcup_{P\in J}P.
\]

Merge identical unions with signed integer coefficients. Permit direct coalition enumeration for \(n\le15\), with exact cross-checks against the union implementation.

Handle singleton-proof symmetry analytically. For \(s\) singleton proofs, the nonsingleton contribution associated with union size \(r\) receives the factor

\[
\int_0^1 t^{r-1}(1-t)^s\,dt
=\frac{(r-1)!s!}{(r+s)!}.
\]

Require exact rational normalization, nonnegative values and \(\sum_i\phi_i=1\).

Hard computational bounds are 65,536 live union states per claim and 10 million aggregate union transitions. Exceeding either produces `INCOMPLETE_EXACT_CENSUS`. Never substitute approximate scores or quietly drop difficult claims.

#### Tie-breaking

Let \(k'=\min(k,|N|)\), \(\tau\) be the \(k'\)-th largest exact score, and define

\[
H=\{i:\phi_i>\tau\},\qquad
T_\tau=\{i:\phi_i=\tau\}.
\]

Retain all of \(H\) and uniformly sample exactly \(k'-|H|\) members of \(T_\tau\) without replacement.

A **tie-robust failure** requires that no allowed resolution completes a proof. Equivalently, no minimal proof satisfies both

\[
P\subseteq H\cup T_\tau,\qquad
|P\cap T_\tau|\le k'-|H|.
\]

Report tie-robust failures separately from failures caused by particular tie resolutions.

#### Mandatory controls

Every graph-aware policy receives the same minimal-proof hypergraph and candidate set.

| Policy | Exact definition |
|---|---|
| Exact Shapley | Top-\(k\) with uniform cutoff ties |
| Uniform | Uniform \(k'\)-subset of all candidates |
| Score diversification | One uniformly selected remaining sentence per distinct score level, descending, cycling until full |
| Exact randomized | One Shapley-proportional draw, then uniform completion without replacement |
| Matched noisy control | Multinomial pivotal counts using exact scores, \(M=1,2,5,10,20\) |
| Oracle | Shortest proof, breaking ties by canonical sorted sentence tuples |

For the oracle, fill unused slots in canonical order. Completion must equal 100% on \(E_k\).

Use the corrected six-vertex probabilities as mandatory implementation fixtures. The matched noisy-control equivalence is analytical. A redundant empirical competition between identical distributions is prohibited.

No tuning of \(k\), \(M\), score strata or graph definitions after inspecting frequencies.

**S3 stop:** Any oracle failure, exact-arithmetic mismatch, asymmetric graph access, unresolved computation cap or incorrect fixture invalidates the corresponding selector comparison.

### S4 — Component dependence and final decision

**Cumulative deadline — 600 seconds.**

Construct connected components using a claim–page bipartite graph across both verifiable labels, including all valid annotated pages **before** strict-superset pruning.

Claims sharing a canonical page are connected transitively. A claim containing several pages joins their components.

Report component counts, size distribution, largest component, number of motif-bearing components, concentration of positives and leave-largest-component-out results.

The training census is a finite-population measurement. Its exact counts are primary.

For dependence sensitivity:

- 2,000 paired component-bootstrap replicates.
- PCG64 seed 3203.
- Components ordered by smallest claim ID.
- Sample the original number of components with replacement.
- Preserve every claim and selector result in sampled components.
- Recompute claim-weighted ratios from replicate totals.
- Use linear percentile interpolation.

Require both primary prevalence ratios to retain their thresholds at their respective 2.5th-percentile lower bounds for a positive robustness designation.

A zero denominator or insufficient component support yields `INCONCLUSIVE_DEPENDENCE`. Report the underlying census regardless.

**Permitted final outcomes**

- `CLOSED_FEVER_MOTIF_RARE`
- `STRUCTURAL_PREVALENCE_SUPPORTED`
- `INCONCLUSIVE_DATA`
- `INCONCLUSIVE_DEPENDENCE`
- `INCOMPLETE_EXACT_CENSUS`
- `INVALID_OR_KILL_STOP`

Even a robust positive census leaves `Blind-2` deferred for engineering purposes. Missing alternative annotations can manufacture apparent incompatibility, and annotated proof completion does not establish factual accuracy. The R31 independent-verifier requirement remains outstanding.

---

# 4. Binding Round-32 disposition

| Scientific claim | Final disposition |
|---|---|
| DINOv2 preprocessing discrepancy | Legitimate unresolved engineering question |
| ALOI Law 22/24A external transfer | `NOT_RUN` — remains unverified |
| Signed cancellation mechanism | Preserve R30 finding |
| Signed pairing engineering superiority | R30 failure upheld |
| Burgers universal double-trap theorem | Rejected |
| FEVER incompatible-proof prevalence | Authorized training-only census |
| Unique benefit of noisy Shapley estimation | Analytically defeated by matched randomization |
| Factual-verification improvement | `NOT_RUN` |

If both authorized attempts consume their full ceilings, cumulative GPU expenditure reaches **109.37 / 360 GPU-min**, approximately **30.38%** of the total budget.

**Final holdout ruling — `ALOI-CONFIRM` remains 100% SEALED. Historical holdouts remain 0/18. No result from either authorized diagnostic automatically permits a holdout release, additional pilot, retry, or scientific promotion.**

The R28 historical physical-isolation limitation remains unresolved. This audit establishes zero new holdout access during my review and preserves the existing qualified custody finding.