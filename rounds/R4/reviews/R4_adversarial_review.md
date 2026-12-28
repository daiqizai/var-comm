# Round 4 — Independent Hostile Adversarial Review

**Decision: ZERO locked-holdout authorizations.** Two candidates justify revised development challenges. One has a structural feasibility problem that invalidates its proposed experiment.

I inspected the previous experiment implementations, independent audits, development predictions, calibration distributions, dataset manifests, and A800 timing records. I also conducted additional numerical attacks using the existing development artifacts.

**No locked holdout, confirmation seed, or held-out speech recording was accessed. No GPU experiment was launched.**

## 1. Executive verdict

| Candidate | Verdict | Most damaging finding | Holdout |
|---|---|---|---|
| **R4-C1** | **REVISE_GATES** | A causal, zero-pilot receiver destroys the original 0.005 CSI advantage. V2 also retains an internal calibration contamination problem. | **BLOCKED** |
| **R4-C2** | **KILL_NOW** | Exact joint-TV preservation is mathematically infeasible under the proposed independent rendering errors and mutually exclusive attributes. | **BLOCKED** |
| **R4-C3** | **REVISE_GATES** | Every proposed finite curvature value misses the 5 pp gate in my replay. Just 4 ms of additional common overhead destroys the threshold result. | **BLOCKED** |

My recommended priority is **C1 → C3 → C2**, with C2 receiving only mathematical feasibility work unless redesigned.

The following distinguishes my new numerical checks from previously reported evidence and proposed acceptance thresholds.

---

# 2. R4-C1 — Credible Disagreement

## Verdict — `REVISE_GATES`

The underlying verification phenomenon remains interesting. The claimed communication-state advantage is substantially more vulnerable than the dossier suggests.

### 2.1 New lethal attack — Pilot-free sequential Bayesian CSI

The Round-3 State-Blind baseline marginalizes over seven channel states independently for each utterance.

Once Round 4 introduces block fading, this baseline becomes artificially weak. A receiver can learn the channel state from previous received codewords without knowing any transmitted label.

For an \(n\)-bit repetition code, define the observable indicator

\[
Z_t=\mathbf 1\{R_t=0^n\ \text{or}\ R_t=1^n\}.
\]

Its probability is

\[
u_n(p)=(1-p)^n+p^n.
\]

Crucially, this probability is independent of the transmitted decision, semantic label, and classifier accuracy.

After observing \(k\) unanimous words among \(t\) previous transmissions, the receiver can maintain

\[
P(p_j\mid k,t)
\propto
\pi_j u_n(p_j)^k[1-u_n(p_j)]^{t-k}.
\]

It then integrates this posterior into the existing Bayesian deferral decision.

This attack requires:

- Zero pilot bits.
- Zero feedback.
- Zero future utterances.
- Zero ground-truth labels.
- A seven-state posterior and two counters.

### Independent numerical result

I computed the expected risk exactly over the binomial history distribution using the archived Round-3 balanced calibration likelihoods and 3,000 development observations. I averaged over each utterance position within a fading block.

The table reports the remaining risk advantage of exact CSI over this receiver.

| Receiver baseline | 3-bit advantage | 5-bit advantage |
|---|---:|---:|
| Original memoryless State-Blind | 0.005007 | 0.005172 |
| Causal history, L=10 | 0.003829 | 0.003257 |
| Causal history, L=50 | 0.002661 | 0.002154 |
| Causal history, L=200 | 0.001750 | 0.001204 |
| Required G4 | **0.005000** | **0.005000** |

**Every block-fading configuration fails the original G4 threshold, even with perfect free CSI.**

I additionally compared a receiver using 16 pilots plus the same causal history against the zero-pilot history receiver at \(L=50\).

| Code | Incremental risk benefit | Pilot overhead |
|---|---:|---:|
| 3-bit | 0.000780 | 0.32 bits/utterance |
| 5-bit | 0.000625 | 0.32 bits/utterance |

These benefits already fall far below G4 before charging pilot resources.

This is a development counterexample using the original repetition architecture. The result does not establish impossibility for newly optimized soft encoders.

**Mandatory baseline upgrade:** Include this causal posterior receiver and a stronger version using the complete received-word likelihood, local confidence, previous observable decisions, and any legitimately available verifier outcomes.

### 2.2 Data hygiene — V2 remains vulnerable

I independently checked the permitted training and development JSON files.

| Check | Result |
|---|---:|
| V2 training rows | 15,044 |
| Development rows | 3,100 |
| Normalized train/dev intersection | 0 |
| Excess normalized duplicate training rows | **50** |
| Training/calibration overlapping normalized keys under original seed-42 split | **30** |
| OOS calibration examples under that split | **30** |
| Adjacent dev rows sharing an intent | **95.16%** |

The external train/dev cleaning succeeded. Reusing the previous row-wise stratified split would still contaminate calibration.

The ordering finding is particularly dangerous for block-CSI estimation. Consecutive utterances are strongly label-clustered. A disagreement-based estimator can learn changes in intent composition, classifier difficulty, or the ID/OOS boundary and misinterpret them as channel variation.

**Required corrections**

1. Group all training and calibration partitions by normalized text.
2. Fit every vocabulary, classifier, temperature, likelihood table, and quantizer exclusively within its permitted partition.
3. Generate block assignments independently of labels with frozen random permutations.
4. Include a separate clustered-traffic stress condition.
5. Never estimate channel state from clean \(X\), unavailable verification outcomes, or future packets.
6. Require a signed overlap manifest for the sealed V2 holdout. Its zero-overlap claim remains manifest evidence in this review.

### 2.3 The proposed soft encoder attack is insufficient

A scalar quantizer optimized for classification can be beaten by a decision-aware source-channel encoder optimized for verification risk.

The strongest practical attack should optimize

\[
\min_{f,g}
\mathbb E\left[
\ell(Y,\widehat Y)+cA
\right],
\]

where \(f\) maps remote features into transmitted codewords and \(g\) chooses prediction or verification using all legally available receiver information.

Include the following competitors at both budgets.

| Baseline | Required capability |
|---|---|
| Confidence-aware local deferral | Continuous local margin and a calibrated estimate of conditional verifier benefit |
| Soft scalar coding | Optimized thresholds, bit labeling, unequal error protection and full-word decoding |
| Decision-aware JSCC | Direct optimization of encoder partitions and receiver actions for final risk |
| Causal Bayesian blind receiver | Sequential latent-channel inference |
| Pilot-assisted Bayesian receiver | Integration over CSI uncertainty |
| Blind resource-reallocation policy | Uses saved pilot resources for confidence refinement or additional redundancy |

A learned JSCC result should be described as the best achieved solution unless global optimality is independently established.

The local classifier deserves particular scrutiny. Round 3 deliberately restricted its feature budget to a 128-bin character representation. A stronger local classifier might remove the entire need for the communication protocol at comparable computation cost.

### 2.4 Hidden-cost accounting

Pilot overhead spans a much wider range than the proposal implies.

| Pilots | L=10 | L=50 | L=200 |
|---|---:|---:|---:|
| 8 | 0.80 | 0.16 | 0.04 |
| 16 | 1.60 | 0.32 | 0.08 |
| 32 | 3.20 | 0.64 | 0.16 |

Units are additional channel uses per utterance.

At \(n=3,M=32,L=10\), the pilot overhead exceeds the entire original payload budget.

Every comparison must enforce the same total block resource:

\[
N_{\mathrm{total}}=nL+M.
\]

The blind competitor receives all \(N_{\mathrm{total}}\) uses. Alternatively, enforce \(nL\) total uses and deduct pilots from the aware payload.

Also charge:

- Codebook selection and CSI metadata.
- Synchronization and block-boundary information.
- Verifier request, execution, response, and waiting costs.
- Encoder and receiver inference time.
- Any feedback or retransmission.
- AWGN energy, channel uses, peak power, and noise estimation.

For AWGN, raw continuous channel observations must be available to all applicable competitors.

### 2.5 Exact non-negotiable development gates

I recommend freezing the following gates before running the new experiment.

| Gate | PASS requirement |
|---|---|
| C1-G0 — Integrity | Zero normalized overlap across fitting/calibration/dev partitions. No hidden receiver information. Complete resource ledger. |
| C1-G1 — Theory | Reproduce original exact tables within \(10^{-12}\). Independently validate new Bayesian and soft-code calculations. |
| C1-G2 — Hump | Both budgets exhibit an interior verification rate ≥10 pp above each endpoint, with simultaneous 95% lower bounds above zero. |
| C1-G3 — Zero immediate value | Separately calibration-selected \(p_3^*,p_5^*\). Each passes TOST with its 90% CI strictly inside ±0.5 pp and achieves local risk reduction ≥0.010 with positive 95% lower bound. |
| C1-G4 — Communication value | Mixture risk improvement ≥0.005 over the strongest feasible blind competitor at equal total resources and matched verification volume, with positive simultaneous 95% lower bounds. |
| C1-G5 — CSI realism | C1-G4 survives a preselected charged CSI configuration. Report all nine pilot/block combinations. No selection of the best dev cell. |
| C1-G6 — Soft coding | C1-G2 through G4 survive the optimized soft, decision-aware forward interface at both budgets. |
| C1-G7 — Speech | Nested leave-one-speaker-out evaluation. ≥10 pp hump and positive local and blind-baseline gains at both budgets, with favorable blind-baseline gains on at least three of four speakers and no speaker losing more than 0.005. |
| C1-G8 — OOS | Under both registered priors, verification rate strictly between 0% and 100%, positive cost-adjusted improvement over the best nonverifying policy, and no deterioration in OOS false acceptance relative to that comparator. |

For OOS, use fixed losses of 1 and 0.1 or equivalently 10 and 1. Register verification costs in the corresponding units. Evaluate predeclared prior reweighting and a fixed-policy prior-mismatch stress test. Thirty calibration OOS examples cannot support an elaborate confidence model without substantial uncertainty.

A verifier reaching 95% average speech accuracy does not independently satisfy G7. Its conditional performance on the actual deferred population determines its value.

### Release decision

**Keep both CLINC150-CONFIRM-TEST-V2 and FSDD-HOLD-2SPK sealed.**

The original mechanism and the incremental value of CSI should be treated as separate hypotheses. If the hump and equivalence survive but G4 fails, retain the verification observation as a narrower scientific result and reject the channel-adaptation claim.

---

# 3. R4-C2 — Equal-MI Hard-Erasure versus Soft-Evidence

## Verdict — `KILL_NOW`

The proposed real-distribution experiment contains a mathematical incompatibility. Resolve it before allocating large LP sweeps.

### 3.1 Fatal flaw — Exact TV with noisy rendering

The proposed CLINC attributes are mutually exclusive. Their joint target support is

\[
\mathcal S=\{0000,1000,0100,0010,0001\}.
\]

The remaining eleven vectors have zero probability.

Let the decoder request a vector according to distribution \(q\), and let \(R\) be its rendering confusion matrix.

The actual rendered distribution is

\[
P_{\mathrm{rendered}}=qR.
\]

Under independent bit flips with any \(0<e<1\), every matrix entry is positive.

Therefore,

\[
(qR)(y)>0
\quad\text{for every }y\notin\mathcal S,
\]

and consequently

\[
\operatorname{TV}(qR,P_{\mathrm{source}})>0.
\]

**The proposed \(\delta=0\) endpoint is infeasible regardless of encoder, channel, decoder, or sample size.**

### Independent numerical feasibility check

I solved the relaxed LP

\[
\delta_{\min}
=
\min_{q\in\Delta^{15}}
\operatorname{TV}(qR,P_{\mathrm{source}}),
\]

allowing the decoder to choose any distribution over all sixteen requested vectors. This relaxation removes channel limitations entirely.

| CLINC group construction | 1% error | 3% error | 5% error |
|---|---:|---:|---:|
| OOS + three 5-intent groups | 0.003308 | 0.006516 | 0.056461 |
| OOS + three 8-intent groups | 0.005068 | 0.011903 | 0.024798 |

Every minimum exceeds zero.

An implementation that reports a feasible zero-TV noisy-renderer solution under these assumptions has almost certainly constrained the requested distribution instead of the rendered distribution, silently altered the support, or relaxed its constraints.

A categorical renderer restricted to valid states could resolve part of this problem. Its feasibility would still require explicitly testing whether \(P_{\mathrm{source}}\) belongs to the convex hull of its rendering rows.

### 3.2 The rare-attribute premise overstates the earlier evidence

The original analytical crossover for the one-symbol actual-MI experiment was approximately

\[
p^*=0.0398023.
\]

A substantial fraction of the proposed prevalence range lies above that value.

The proposed four-dimensional mutually exclusive distribution also differs fundamentally from the earlier positively correlated synthetic sources. Rarity alone cannot establish that it belongs to the desired reversal region.

There is another selection issue. The CLINC dev set contains exactly 20 examples per ID intent. Selecting five intents deterministically creates 100 positives, and selecting eight creates 160. Much of the resulting distribution is imposed by benchmark construction.

The 3,100 rows do not constitute 3,100 independent observations of an organically sampled intent prevalence.

A document bootstrap that resamples intent-balanced rows without addressing the sampling design may give misleading population-level uncertainty.

### 3.3 An even stronger attack — Exhaustive encoder comparison

The proposed mutually exclusive semantics offer an unexpected advantage for hostile auditing.

There are only five positive-mass source states.

For deterministic four-bit encoders, the raw number of relevant maps is

\[
16^5=1,048,576.
\]

For valid channel symmetries, fixing the most probable source state to \(0000\) reduces this immediately to

\[
16^4=65,536.
\]

That is sufficiently small to pursue exhaustive enumeration, symmetry reduction, and certified pruning.

**I reject a heuristic four-bit encoder pool as the primary evidence for this particular CLINC construction.**

The original Round-2 report explicitly acknowledged search sensitivity. Its two-symbol reversal counts also varied strongly with the matching convention.

| Matching convention | Prior reversal count |
|---|---:|
| Capacity | 6/15 |
| Map-specific actual MI | 9/15 |
| Same-map MI | 8/15 |
| Maximum MI budget | 8/15 |
| Maximum-MI-attaining maps | **1/15** |

This makes the matching definition a central experimental variable.

### 3.4 Equal MI and charged tags require a joint channel model

A reliability tag shared across eight payload symbols changes the joint channel law.

For a shared hidden state \(S\),

\[
P(r^8\mid x^8)
=
\sum_s P(s)\prod_{i=1}^{8}P(r_i\mid x_i,s).
\]

This generally differs from multiplying eight independently state-marginalized one-symbol channels.

The study must jointly model:

- The common reliability state and its coherence length.
- The actual transmitted tag and its corruption probability.
- The source dependence across the tag-sharing block.
- Payload opportunities sacrificed to carry the tag.
- Additional information available from erasure patterns.
- Any coding or synchronization protecting the tag.

An \(n=4\) experiment cannot automatically amortize one tag over eight symbols without specifying how two records share the channel state and what the decoder may infer across those records.

The actual delivered information must be calculated on the resulting complete observation:

\[
I(X_{\mathrm{block}};R_{\mathrm{block}},T_{\mathrm{observed}}).
\]

Equal MI should additionally be accompanied by an equal physical-resource comparison. Matching delivered MI alone can conceal expensive channel tuning.

### 3.5 The empirical renderer is underspecified

A classifier's ordinary confusion matrix estimates an observation mechanism. It does not automatically estimate the probability that a generator correctly implements a requested semantic vector.

A valid rendering experiment requires:

1. Actual requested attributes.
2. Actual generated outputs.
3. Independently established realized attributes.
4. Enough observations per supported request.
5. Separation of rendering errors from measurement errors.

Otherwise describe the result as a simulated noisy-decoder sensitivity study.

### 3.6 Exact revival gates

The current experiment is killed. A redesigned candidate may return only under the following conditions.

| Gate | PASS requirement |
|---|---|
| C2-R0 — Feasibility | Independently solve minimum achievable rendered TV for every renderer and source. No infeasible registered endpoint. |
| C2-R1 — Source | Freeze semantic flags before outcome analysis. Establish genuine source relevance and declare the sampling estimand. |
| C2-R2 — Optimization | Exhaust all relevant deterministic CLINC maps or certify a worst-case optimality gap ≤\(10^{-6}\) distortion. Give both interfaces equivalent search access. |
| C2-R3 — Accounting | Total physical resources equal. Actual delivered block-MI mismatch ≤\(10^{-9}\) bits. Explicitly model shared-state tags and their errors. |
| C2-R4 — Endpoint reversal | At the preregistered feasible low-TV endpoint, \(\Delta=D_H-D_S\ge0.005\). At \(\delta=1\), \(\Delta\le-0.005\). Simultaneous 95% CIs must exclude zero in the required directions. |
| C2-R5 — Rendering | R4 survives the genuine empirical renderer and a preregistered 3% rendering-error stress condition. Report 1% and 5% sensitivity. |
| C2-R6 — Robustness | Reversal survives \(B=8\), a common fixed-channel control, and a prespecified alternative attribute suite. Report \(B=4\) separately. |
| C2-R7 — Transfer | Frozen deployment maps and decoders retain the reversal under predeclared prevalence shifts. Separately report distribution-reoptimized theoretical results. |

The 0.005 magnitude requirements are my proposed R4 practical-effect thresholds. They were not original Round-2 requirements.

If zero TV remains essential to the hypothesis, R0 must require \(\delta_{\min}\le10^{-9}\). If a positive floor is substituted, the resulting experiment addresses a revised hypothesis.

### Release decision

**Do not open CLINC150-CONFIRM-TEST-V2 or CORD-V2-TEST100.**

CORD should additionally require its own prospective power analysis. Its earlier optimized endpoint uncertainty was already considerably larger than the observed Hard advantage.

---

# 4. R4-C3 — Reward-Curvature Law

## Verdict — `REVISE_GATES`

This candidate contains a meaningful scheduling effect, but the current evidence supports threshold-sensitive scheduling under a specific service model. It does not yet establish a general reward-curvature law.

### 4.1 New numerical attack — The proposed curvature sweep

I replayed the archived 48 development episodes using the existing scheduler, four-fold calibration, cached DINO fidelity records, measured median batch costs, and \(q=0.85\).

I applied the power transformation to individual episode fidelity scores before fitting the fold-specific utility curves.

The following entries are Adaptive-DP minus reoptimized Best-Static-Anytime, in percentage points.

| \(\gamma\) | Uniform action prior | Skewed action prior |
|---:|---:|---:|
| 0.5 | −0.0047 | +0.0192 |
| 1 | −0.0581 | +0.0283 |
| 2 | −0.0985 | +0.0996 |
| 4 | +0.0187 | +0.0487 |
| 8 | +0.4417 | +0.0755 |
| 16 | +0.4028 | +1.6904 |
| Exact completion | **+8.7500** | **+6.6250** |

**All six proposed finite powers fail the 5 pp requirement.**

I extended the exploratory calculation to determine whether the finite-power mechanism was entirely absent.

| Additional exploratory \(\gamma\) | Uniform | Skewed |
|---:|---:|---:|
| 32 | +3.6751 | +3.5044 |
| 64 | +6.5070 | +3.6712 |
| 128 | +7.3391 | +4.3396 |
| 256 | +8.4488 | +4.0217 |
| 512 | +8.7171 | +4.0567 |
| 1024 | +8.7485 | +5.8663 |

Two consequences follow.

First, the original grid is inadequate for locating the proposed critical value.

Second, the benefit is nonmonotonic over finite powers. At the uniform prior it falls from \(\gamma=8\) to 16. Under the skewed prior it declines between 128 and 256.

A single exact universal \(\gamma^\star\) therefore lacks justification.

Because these additional values have now been examined on dev, they are exploratory findings. They cannot retrospectively become independent validation evidence.

### 4.2 Hidden cost — A 4 ms perturbation destroys the threshold effect

The original deadline was 351.4812365 ms.

It included only 0.0635865 ms of explicit re-noising headroom beyond the nominal setup, twelve single-step equivalents, and decoding.

I reoptimized both completion DPs after reducing their common available execution time while preserving the archived packet arrival times.

| Additional common overhead | Uniform gain | Skewed gain |
|---|---:|---:|
| 0 ms | +8.7500 pp | +6.6250 pp |
| 1 ms | +8.7500 pp | +6.6250 pp |
| 2 ms | +8.7500 pp | +6.6250 pp |
| 3 ms | +8.7500 pp | +6.6250 pp |
| **4 ms** | **+3.4375 pp** | **+2.3750 pp** |
| 5 ms | +3.4375 pp | +2.3750 pp |
| 10 ms | +3.4375 pp | +2.3750 pp |

Four milliseconds represent approximately 1.14% of the original deadline.

This is a deterministic overhead sensitivity calculation. It is not a live jitter measurement.

The experiment sits close to a discrete feasibility boundary. A dispatch cost, forecast delay, or short queueing event can change which paths complete.

### 4.3 New numerical attack — Prior imbalance

I also recomputed the completion DP using the correct Bayesian forecast posterior under unequal regime priors and symmetric forecast reliability.

| Early regime probability | Forecast accuracy | Uniform gain | Skewed gain |
|---:|---:|---:|---:|
| 0.50 | 0.65 | 3.750 pp | 2.125 pp |
| 0.50 | 0.75 | 6.250 pp | 4.375 pp |
| 0.50 | 0.85 | 8.750 pp | 6.625 pp |
| 0.30 | 0.85 | 3.750 pp | 2.475 pp |
| 0.20 | 0.85 | 1.250 pp | 0.400 pp |
| 0.70 | 0.85 | 3.750 pp | 4.275 pp |
| 0.80 | 0.85 | 1.250 pp | 1.850 pp |

Even with correct model specification, every proposed imbalanced-prior condition misses 5 pp.

A 20/80 regime distribution also makes an 80%-accurate constant regime prediction possible. Forecast accuracy alone is an inadequate measure of forecast value. Report the confusion matrix, calibration, incremental information, and decision benefit.

### 4.4 The deadliest equal-resource scheduling baseline

The original static DP already updates after nonarrival. Preserve that capability.

The stronger baseline must be a **forecast-blind stochastic scheduler** that observes:

- Actual elapsed wall time.
- Completed batch sizes and measured durations.
- Current branch depths.
- Available memory.
- Packet absence and arrival history.
- The calibrated distribution of remaining service times.

It should jointly optimize batching, waiting, branch allocation, rollback, repair, and stopping.

The adaptive policy receives the identical action space plus its charged forecast.

Also include:

1. A rolling-horizon stochastic optimizer.
2. A mixed tree-and-repair policy capable of repairing any cached branch.
3. Deadline-aware early stopping with the best legally available preview.
4. A learned or table-driven forecast-blind policy optimized directly for deadline utility.
5. A clairvoyant scheduler as an explicitly ineligible upper bound.

The original comparison against a restricted single-path correction policy does not establish superiority over this combined scheduler.

### 4.5 Jitter, measurement and computational-budget defects

The old hardware profile contains 100 synchronized measurements per operation. These are useful empirical marginal service-time distributions.

They do not establish the joint timing law of successive heterogeneous operations within a live episode.

Independent resampling can erase queueing bursts, thermal correlations, allocation stalls, and timing dependencies between consecutive launches.

The profile also records:

- B=1 maximum step latency of approximately **31.67 ms**.
- B=1 median latency of **25.85 ms**.
- Previous GPU measurement duration of **758.295 seconds**.

The last number exceeds the proposed 12-minute confirmation budget of 720 seconds. Even subtracting the recorded 28.687-second profiling stage leaves approximately 729.6 seconds in that prior implementation.

A confirmation path must therefore demonstrate that it fits the budget before opening the seeds.

Additional mandatory accounting includes forecast acquisition, CPU scheduling, CUDA launch and synchronization, branch copying, prompt preparation, memory movement, VAE decoding, and any online scoring.

### 4.6 The 48-seed confirmation problem

Exact completion in the original simulator depends primarily on branch depths, service costs, prompt identity, and packet arrival.

Under deterministic replay, changing the diffusion-noise seed does not independently change whether a scheduled eight-step branch completes.

Consequently, 48 new SD seeds provide meaningful replication of image utility. They provide little independent evidence for deterministic completion probabilities.

A live timing claim requires independent timing sessions and episode-level timing observations.

A symbolic threshold claim requires independently held-out symbolic instances. The proposed SD1.5 confirmation seeds cannot validate that separate task.

### 4.7 Exact non-negotiable development gates

| Gate | PASS requirement |
|---|---|
| C3-G0 — Correctness | Toy DP and independent schedule replay agree within \(10^{-9}\). Causal policy execution verified. |
| C3-G1 — Forecast fidelity | Frozen forecast mechanism available before speculation. Measured acquisition and computation costs included. Synthetic forecasts explicitly identified. |
| C3-G2 — Timing | At least 1,000 complete timing episodes across at least five separated profiling sessions, including heterogeneous batch transitions. Report p50/p90/p95/p99 and deadline misses. |
| C3-G3 — Low-curvature regime | At \(\gamma=1\), the simultaneous 95% upper bound on adaptive gain is below 0.5 pp under both action priors. |
| C3-G4 — High-curvature regime | One prespecified **finite** utility transformation achieves ≥5 pp over the strongest forecast-blind scheduler and ≥3 pp over each repair baseline, with simultaneous positive 95% lower bounds under both action priors at \(q=.85\). |
| C3-G5 — Genuine threshold task | Independently verifiable sequential task achieves ≥5 pp against the strongest forecast-blind scheduler and ≥3 pp against correction policies. |
| C3-G6 — Deadline stability | Primary advantage survives measured jitter and remains ≥3 pp at both \(D-1\%\) and \(D+1\%\). Report the complete ±5% sweep without selecting a favorable deadline. |
| C3-G7 — Forecast degradation | Positive gains at \(q=.75\) and both 30/70 regime orientations. At \(q=.65\) and both 20/80 orientations, permit fallback to the blind policy with degradation ≤0.5 pp. |
| C3-G8 — Execution feasibility | A complete dev rehearsal of the frozen confirmation workflow within 720 GPU-seconds, including all registered confirmation computation. |

For C3-G4, extremely large power transformations need a defensible application-level interpretation. A constructed utility with \(\gamma=1024\) cannot by itself establish practical relevance.

The proposed symbolic task should define a genuinely ordered computation, an independently verified answer, real dependencies between stages, and zero or explicitly defined utility for incomplete results. It must prevent shortcuts through cached answers, parallel solution generation, or uncharged verification.

### Release decision

**Keep `R2-P3 confirm_seeds 10000..10047` sealed.**

The strongest defensible reformulation is a conditional result about the interaction of utility shape, deadline slack, batching efficiency, and forecast information. A universal reward-curvature law remains unsupported.

---

# 5. Mandatory common `R4-AUDIT` protocol

These requirements apply before any candidate receives confirmation authorization.

## 5.1 Statistical lock

- Predeclare every primary estimand, direction, threshold, tie tolerance and aggregation weight.
- Use simultaneous 95% inference or a prespecified familywise correction within each candidate's primary comparisons.
- Preserve the distinction between equivalence testing and failure to reject a difference.
- Use paired uncertainty calculations and at least 10,000 resamples where bootstrap inference is appropriate.
- Resample the correct independent units, including fading blocks, speaker clusters, timing sessions and episodes.
- Do not count repeated channel states, policy evaluations, prompt alternatives, or LP solves as independent observations.
- Establish prospective confirmation power of at least 80% for a documented scientifically relevant alternative, using a variance estimate fixed on development data.

Four speech development speakers and two confirmation speakers cannot sustain strong population-level speaker generalization claims. Report speaker-specific results.

## 5.2 Frozen execution

Before authorization, hash and archive:

1. Dataset identities and permitted split manifests.
2. Complete source and dependency versions.
3. Models, feature extractors and calibration tables.
4. Encoders, candidate pools, policies and renderer estimates.
5. Costs, resource budgets, traffic distributions and deadlines.
6. Random seeds and evaluation scenarios.
7. Statistical analysis code and the automatic pass/kill decision function.
8. A successful development-only rehearsal.

An independent auditor must reconstruct the primary outputs from per-unit records and raw timing or optimization evidence.

Missing primary results, unexplained resource differences, infeasible LP cells, or unregistered selection cause an automatic block.

## 5.3 Shared CLINC holdout lock

C1 and C2 both request `CLINC150-CONFIRM-TEST-V2`.

This creates a cross-candidate contamination risk.

Before either experiment opens the shared holdout, every surviving CLINC candidate must complete registration. If both survive, execute them under a coordinated sealed evaluation with no intermediate result disclosure.

A failed candidate cannot use information from the other candidate's confirmation to redesign and reclaim the same holdout.

## 5.4 Single-shot enforcement

The sealed evaluator should:

- Require an explicit authorization artifact.
- Reject mismatching hashes.
- Prevent calibration or model fitting on confirmation observations.
- Write immutable per-unit results and an access record.
- Produce all registered comparisons automatically.
- Consume the confirmation authorization once.
- Prohibit selective reruns, replacement seeds and favorable subgroup recovery.

An inconclusive primary result counts as failure to confirm.

---

# 6. Final authorization matrix

| Locked resource | Authorization | Release prerequisite |
|---|---|---|
| CLINC150-CONFIRM-TEST-V2 | **DENIED** | C1 cleared under causal blind competition, or a fully redesigned C2 cleared, with coordinated registration |
| FSDD-HOLD-2SPK | **DENIED** | C1 clears genuine speaker-independent verification gates |
| CORD-V2-TEST100 | **DENIED** | C2 resolves renderer feasibility, accounting, optimization and power |
| R2-P3 confirm_seeds 10000..10047 | **DENIED** | C3 clears stochastic scheduling, finite utility, genuine threshold and runtime gates |

## Bottom line

- **C1** has the strongest surviving scientific observation. Its original CSI advantage collapses against a simple causal receiver. Fund the redesigned challenge.
- **C2** contains an infeasible primary endpoint under the proposed independent rendering errors. Kill the current design.
- **C3** has a genuine threshold scheduling effect under the archived timing assumptions, but its practical magnitude is fragile to overhead, regime priors and the reward definition. Fund a tightly bounded development challenge.

**Round 4 should spend zero confirmation samples at this stage.**