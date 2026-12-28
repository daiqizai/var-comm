# R19-REV · Independent hostile blind review

**Decision — ADVANCE Blind-3 only. DEFER Blind-2. KILL the remaining five.**

Blind-3 offers the strongest opportunity to discover a genuine, directionally surprising failure of a real pretrained neural receiver. Its proposed evidence is nevertheless insufficient to establish donor-specific copying, and its communication-system justification is exceptionally vulnerable.

Blind-2 contains an interesting representation-learning question, but its synthetic construction provides little evidence that the phenomenon survives learned residual quantization.

The other five proposals predominantly rediscover established optimization failures, decision-theoretic tradeoffs, aggregation artifacts, or classical channel adaptation.

**Evidence boundary.** I inspected only the supplied dossier and performed independent in-memory calculations and finite enumerations. No models, datasets, repository history, or holdouts were accessed. Literature scores assess novelty against established mechanisms and the dossier's supplied literature descriptions. The cited late-2026 papers and availability claims remain independently unverified. Predicted experimental outcomes below are explicitly predictions.

---

## 1. Ranking and compute allocation

| Rank | Candidate | Novelty /10 | Mechanism /10 | Hostile survival /10 | Feasibility & PhD value /10 | Total /40 | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Blind-3 · Truthful Distractor | 7 | 8 | 4 | 8 | **27** | **ADVANCE** |
| 2 | Blind-2 · Better Search | 6 | 6 | 3 | 6 | **21** | **DEFER** |
| 3 | Blind-5 · Fluent Wrong Answer | 4 | 6 | 2 | 6 | **18** | **KILL** |
| 4 | Blind-4 · Vanishing Crowd | 3 | 6 | 1 | 5 | **15** | **KILL** |
| 5 | Blind-6 · Reliability Paradox | 3 | 4 | 1 | 5 | **13** | **KILL** |
| 6 | Blind-7 · Burst Persistence | 1 | 5 | 1 | 4 | **11** | **KILL** |
| 7 | Blind-1 · Zero-Value Token | 1 | 5 | 0 | 3 | **9** | **KILL** |

### Authorized experimental recommendation

| Allocation | A800 GPU-minutes |
|---|---:|
| Blind-3 Stage 1 | **15 maximum** |
| All other candidates | **0** |
| Uncommitted reserve | **303** |
| Total initially available | 318 |

No larger allocation follows automatically from a successful pilot.

**Locked confirmation holdouts — 0/17 accessed.**

---

# 2. Candidate-by-candidate hostile audits

## Blind-1 — The Zero-Value Token Paradox

**9/40 · KILL**

### Simplest alternative explanation

The utility function contains positive pairwise complementarity. Greedy maximization of such a function lacks the usual monotone-submodular approximation guarantee.

The title also overstates the phenomenon. Each supposedly zero-value token resolves three pairs immediately.

### Exact mathematical audit

There are 33 relevant column pairs, ten resolved without transmission. With \(v\) additional resolved pairs,

\[
A(v)=\frac{10+v+(23-v)/128}{33}.
\]

Independent recomputation gives:

| Policy | Expected additional resolved pairs | Accuracy |
|---|---:|---:|
| Greedy | 8 | 54.9006% |
| Uniform random | 8.5 | 56.4039% |
| Joint optimum | 15 | 75.9470% |

The advertised **21.0464 pp** regret is correct.

The more consequential test is structural robustness. I exhaustively enumerated the 135 positive ordered partitions preserving the three systems' total column counts:

\[
3\times3\times15=135.
\]

| Greedy tie handling | Mean regret | Spearman correlation with interaction |
|---|---:|---:|
| Fixed, A systems first | 3.0066 pp | 0.590 |
| Uniform among tied actions | **1.9821 pp** | 0.589 |
| Favorable tie-breaking | **0.8686 pp** | **0.320** |

Only 19 of 135 topologies exhibit positive regret under the fixed ordering. Even the most favorable reported mean barely clears the proposed 3 pp threshold.

### Deadliest baseline — composed-permutation coding

The exact information requirement for one permutation is

\[
\log_2(128!)=716.1617\text{ bits}.
\]

A fixed-length enumerative index requires 717 bits, compared with the proposed 896-bit serialization.

More damaging is the additional action

\[
z=y_2\circ y_1.
\]

It immediately resolves nine end-to-end pairs. Once \(z\) is known, transmitting either constituent permutation recovers the other through inversion and composition.

Consequently, an ordinary greedy selector chooses \(z\), then one constituent, recovering all 15 pairs.

**I enumerated the augmented action space across all 135 topologies. Mean greedy regret was exactly zero.**

This destroys the proposed phenomenon under its own compressed-composition kill criterion.

### Death prediction

The headline survives only while the sender is forbidden to express the most valuable derived mapping. The first competent representation baseline eliminates the result.

**Decision — KILL immediately. No experimental allocation.**

---

## Blind-2 — The Better Search Paradox

**21/40 · DEFER**

### Simplest alternative explanation

The encoder optimizes final reconstruction distortion while the evaluation sometimes discards the refinement. These are different objectives. Exhaustive optimization can rationally sacrifice intermediate reconstruction quality.

The potentially interesting question is whether real learned residual codebooks produce substantial *semantic* damage under this mismatch.

### Exact mathematical audit

Assuming the stated endpoint accuracies, the proposed crossing is algebraically correct:

\[
A_E(q)=1-0.6q,\qquad A_G(q)=0.8-0.2q,
\]

\[
A_E(q)-A_G(q)=0.2-0.4q.
\]

The crossover occurs at \(q=0.5\). Thus, even the synthetic construction requires refinement loss above 50% before exhaustive search becomes worse in expectation.

The dossier omits the three source magnitudes and complete probability table. Those omissions matter.

I enumerated all 32 reconstruction paths for each of 12 states under a compatible realization using cardinal unit vectors, uniform directions and conditional magnitude probabilities \((0.6,0.2,0.2)\) or \((0.2,0.6,0.2)\).

| Source magnitudes | Greedy full | Greedy base | Exact full | Exact base |
|---|---:|---:|---:|---:|
| \(0.5,0.9,1.75\) | 80% | 60% | 100% | 40% |
| \(0.5,1.25,1.75\) | 80% | 60% | 80% | 40% |
| \(0.5,1.25,2.0\) | 100% | 60% | 100% | 40% |

The claimed crossing is achievable. It is also sensitive to an unspecified source parameter.

### The fatal geometric issue

For orthogonal adjacent directions,

\[
\|0.5u_i-u_{i+1}\|=\sqrt{1.25}=1.1180.
\]

The refinement vector exceeds the base-codeword norm.

For the weak source \(x=0.5u_i\), the correct-base path already achieves distortion radius 0.25. A wrong orthogonal base can improve upon it only if its refinement satisfies

\[
\|c_2\|>\sqrt{1.25}-0.25=0.8680.
\]

Therefore, sufficiently small refinements geometrically exclude the advertised cancellation mechanism for that state.

Real learned RVQ does not universally guarantee strong norm decay, and other near-boundary mechanisms remain possible. Nevertheless, the proposed witness depends on exceptionally large corrections. Reporting average codebook norms alone would also be inadequate. The relevant measurement is the norm and direction of refinements **on the assignments actually changed by search**.

### Deadliest baselines

1. Prefix-aware search minimizing expected distortion across received depths.
2. Greedy assignment with optimized unequal error protection.
3. Equal-compute beam search with a base-consistency constraint.
4. Direct coding of the synthetic source.

The last baseline is devastating. Twelve states need four fixed-length bits. At \(64\times64\) symbols:

| Representation | Payload |
|---|---:|
| Proposed five-bit RVQ | 2,560 B |
| Direct four-bit representation | 2,048 B |
| Savings | **512 B** |

Direct coding is lossless and leaves 20% of the original payload available for protection.

### Additional methodological defect

An arbitrary pretrained VQGAN, multiscale VAR model, and genuine additive RVQ codec are not interchangeable experimental objects. The proposed search intervention must preserve the original residual composition and decoder semantics.

A frozen downstream evaluator could also penalize unfamiliar code assignments despite unchanged recoverable information. A retrained or independently calibrated prefix probe is needed to distinguish decoder mismatch from actual semantic loss.

### Death prediction

On a genuine trained RVQ codec, exhaustive search will improve final distortion modestly. Large prefix-semantic losses will concentrate in unusual codeword boundaries or disappear after prefix-aware optimization and rate protection.

**Decision — DEFER.** Reconsider only after a real frozen-codebook feasibility witness establishes meaningful assignment changes, measurable prefix damage and a realistic refinement-loss region. Further handcrafted-codebook sweeps have low scientific value.

---

## Blind-3 — The Truthful Distractor

**27/40 · ADVANCE, conditional on hostile Stage 1**

### Why this survives initial review

The most compelling three-minute claim in the portfolio is:

> A receiver sees one more perfectly correct number. It becomes more certain, less accurate, and specifically starts reporting that number in the wrong cell.

This is experimentally accessible with a real frozen model. The received information can remain identical while the rendering intervention varies. The direction of the resulting error is testable.

The distinguishing scientific contribution would be **causal, content-specific attraction combined with worsening confidence calibration under additional truthful evidence**.

### Simplest alternative explanation

Generic visual interference, spatial mislocalization, prompt ambiguity or attention competition causes the model to abandon a weakly visible target digit.

The proposed donor statistic does not adequately rule these out.

### Exact statistical audit — the donor statistic has a false-positive mechanism

Let

\[
\delta_k=\log P_B(k)-\log P_A(k).
\]

Ignoring numerical smoothing,

\[
D_i=\frac{10}{9}\left(\delta_d-\overline{\delta}\right).
\]

Suppose the true digit probability falls from 0.8 to 0.5, while the remaining probability is distributed uniformly over all nine wrong digits.

Every incorrect digit gains equally. There is no donor preference whatsoever.

Nevertheless, for any discordant donor,

\[
D_i=\frac{\log 4}{9}=0.1540>0.
\]

A naive across-example permutation can additionally introduce true-digit matches into the null distribution even though the observed donors are selected to disagree with truth.

**Required correction:** condition the permutation on true digit and eligibility, and introduce a same-location donor-identity replacement intervention. The model must follow the changed donor digit.

### Exact sample-size audit

With 128 discordant independent tables:

- A 5 pp accuracy loss requires at least seven net errors.
- An 8 pp copying increase requires at least eleven net additional donor predictions.
- Seven deteriorations and zero improvements yield a one-sided exact paired probability of 0.0078.
- Twenty-three deteriorations and sixteen improvements produce the same net loss, but a one-sided probability of approximately 0.1684.

Effect-size thresholds alone cannot establish a reliable result. Three prompts on one table do not create three independent observations.

### Deadliest baseline — sender-side text

If the clean target digit is known to the sender and its position is specified, transmitting its value requires four fixed-length bits before framing and protection.

Even a 299-bit supplementary payload can represent 74 decimal digits using straightforward four-bit coding, before accounting for metadata.

The relevant comparison is therefore an actual serialized, protected representation containing:

- Numerical table values.
- Cell addresses or implicit traversal order.
- Headers, checksums and parity.
- Any sender-side OCR errors.
- Remaining image payload after allocating text protection.

The dossier provides no image bitrate from which to establish competitive efficiency.

### Deadliest receiver-side baseline

A target-cell crop removes most distractor exposure without requiring generative reasoning. Compare against:

1. Classical connected-component and local OCR.
2. Frozen neural OCR on the same damaged crop.
3. The same VLM with a target-only crop.
4. A full-table plus target-crop two-pass receiver.
5. Confidence-based selective abstention.

Any experiment omitting these baselines risks discovering merely that full-table reading is a poor way to read an isolated damaged digit.

### Death prediction

A measurable adjacent-number copying effect is plausible. The highest-probability failure is that ordinary cropped OCR or target-only VLM inference eliminates it, while sender-side protected text dominates the entire communication operating point.

The causal anomaly could still be scientifically instructive. A broad communication-performance claim requires considerably more evidence.

---

## Blind-4 — The Vanishing Crowd

**15/40 · KILL**

### Simplest alternative explanation

Pixel aggregation combines spatially misaligned object hypotheses. The resulting image loses high-frequency structure and crosses the detector's recognition threshold.

This is closely related to established conditional-mean blurring and the perception–distortion tradeoff associated with Blau–Michaeli. The discrete disappearance measurement is potentially illustrative, but its underlying mechanism is elementary.

### Exact mathematical audit

Let five binary object masks \(M_1,\dots,M_5\) have identical area and mutually disjoint support.

Each reconstruction contains exactly one object. Yet

\[
\operatorname{median}(M_1,\dots,M_5)(x)=0
\]

at every pixel, because no pixel has three positive votes.

The mean reaches only 0.2 on each occupied region. Any threshold above 0.2 removes every object.

No diffusion model, hallucination process or neural receiver is required to produce the advertised paradox.

### Sample-size failure

For 48 single-face examples and independent per-completion recognition probability \(p\), assuming homogeneous probabilities,

\[
E[N_{\text{unanimous}}]=48p^5.
\]

| Per-sample recognition | Expected unanimous cases |
|---|---:|
| 70% | 8.07 |
| 80% | 15.73 |
| 83.94% | 20.00 |
| 90% | 28.34 |

The predicted individual miss range of 18–30% corresponds to recognition of 70–82%, which under this simplified model yields fewer than 20 expected unanimous examples. Image heterogeneity can increase unanimity, but it also selects unusually easy images.

At twenty unanimous examples, the 10% disappearance criterion means just two cases. At a true disappearance probability of 10%, the chance of observing at least two is only 60.8%.

### Compute audit

The proposed 1,280 completions in 14.2 minutes require:

- 1.50 completed images per second.
- 18.03 DDIM image-steps per second.
- Approximately 36 conditional/unconditional image evaluations per second under conventional two-branch CFG accounting.

That excludes detection, registration, auxiliary evaluation and loading. Throughput remains unverified.

### Deadliest baseline — select an existing reconstruction

Conditioned on all five samples containing a detected face, any single-sample selector necessarily retains a detected face under that same evaluator.

A medoid or majority-count selector achieves this without additional diffusion steps.

Registration may improve consistency, but using the same detector to register and evaluate creates a circular success criterion. A registered median must improve independently measured localization, count and fidelity over selection, with no increase in false positives on empty regions.

### Death prediction

The striking disappearance visualization will probably be obtainable. Matched blur, detector sensitivity and single-sample selection will explain or bypass most of its scientific and practical value.

**Decision — KILL.** The proposal currently turns a known spatial aggregation failure into an expensive neural demonstration.

---

## Blind-5 — The Fluent Wrong Answer

**18/40 · KILL**

### Simplest alternative explanation

A contextual posterior favors frequent hypotheses when acoustic evidence is weak. Aggregate accuracy improves while the error burden shifts toward rare words.

This can occur under an exactly calibrated Bayesian decoder.

### Exact counterexample without any neural model

Consider 100 acoustically ambiguous instances within a particular observation stratum. The acoustic posterior favors a globally rare word \(R\) over a common alternative \(F\), 51 to 49.

Suppose verified future context partitions the observations as follows:

| Verified suffix | True \(R\) | True \(F\) | Bayes prediction |
|---|---:|---:|---|
| Context 1 | 5 | 45 | \(F\) |
| Context 2 | 46 | 4 | \(R\) |

Without context, predict \(R\) everywhere.

| Metric | Without context | With context |
|---|---:|---:|
| Overall accuracy | 51% | **91%** |
| Rare-word accuracy | 100% | **90.20%** |
| Common-word accuracy | 0% | 91.84% |

The five newly incorrect rare-word predictions occur at genuine posterior confidence of 90%.

This reproduces the central qualitative phenomenon under correct Bayesian inference and perfectly truthful context. A larger surrounding corpus can make \(R\) arbitrarily rare globally.

The proposed population crossover therefore establishes neither neural malfunction nor miscalibration.

### Deadliest neural baseline — conventional score calibration

The proposed decision rule

\[
\hat w=\arg\max_w[a(w)+\lambda b_L(w)]
\]

is closely related to familiar ASR rescoring and language-model weighting.

If the two scores represent compatible exact conditional log probabilities, \(\lambda=1\) follows from the chain rule. Real model approximation, candidate truncation and dependence errors motivate conventional calibration.

A credible comparison would require:

- DEV-tuned global \(\lambda\).
- Prior-corrected or likelihood-ratio contextual scoring.
- Frequency-aware calibration under equal information.
- Standard full decoding.
- Candidate-recall accounting.

The top-eight restriction creates an additional concern. Context cannot recover a word missing from the original candidate set, but it can overturn an initially correct candidate. This asymmetry can manufacture apparent harm.

The single-token restriction also excludes many of the proposed proper names, numbers and rare factual entities. Twelve future words need not equal twelve continuation tokens.

### Deadliest communication baseline

Using the dossier's rates:

\[
\frac{12,000\text{ bit/s}}{100\text{ bit/s}}=120.
\]

A 299-bit supplementary packet represents approximately 2.99 seconds of transcript at the stated text rate.

A realistic comparison must include verification costs and sender transcription errors. Even so, supplying verified surrounding text while systematically withholding the consequential word requires a compelling independent system constraint.

### Death prediction

The rare-word subgroup crossover will likely appear. Global or prior-corrected rescoring will substantially reduce it, and protected transcript transmission will undermine the proposed communication scenario.

**Decision — KILL.** A calibrated Bayesian example already explains the headline.

---

## Blind-6 — The Reliability Paradox of Distributed Visual Reasoning

**13/40 · KILL**

### Simplest alternative explanation

The experiment changes the joint distribution of received information. Marginal packet reliability does not determine the probability of observing both images.

### Exact probability audit

With two independent bottlenecks that each deliver their complete assigned packet pair with probability \(p\),

\[
P(N=4)=p^2,\quad P(N=2)=2p(1-p),\quad P(N=0)=(1-p)^2.
\]

The proposed values at \(p=0.70\) are correct.

But the probability of obtaining information from both images is radically different:

| Grouping | Marginal delivery | Both images represented |
|---|---:|---:|
| Source-grouped | 70% | 49.00% |
| Source-grouped upgraded | 72% | 51.84% |
| Description-grouped | 70% | **91.00%** |

The supposedly inferior channel provides both views **39.16 pp** more often than the upgraded source-grouped channel.

A simple classical receiver that succeeds whenever both views are represented already exhibits a much larger reversal.

Furthermore, within a fixed grouping, 72% independent group delivery Blackwell-dominates 70% delivery. One can reproduce the weaker channel by independently retaining each successful group with probability \(70/72\).

Consequently, an optimal receiver cannot be harmed by the specified reliability upgrade alone. The headline conflates reliability with regrouping.

### Markov-model inconsistency

The specified parameters imply stationary erasure probability

\[
\pi_E=\frac{0.06}{0.06+0.14}=0.30.
\]

For two consecutive transmissions on one such Markov channel,

\[
P(GG)=0.70(0.94)=0.658,
\]

\[
P(EE)=0.30(0.86)=0.258,
\]

and the mixed-state probability is 0.084.

Thus, the reported packet-count law requires an additional simultaneous shared-state or perfect within-pair correlation assumption. It does not follow automatically from sequential Markov persistence.

### Telemetry sanity check

Under equal grouping priors, independent bottlenecks, a simultaneous four-stream probe and independent 5% reporting errors, exact enumeration over the 16 reported patterns gives optimal grouping-identification accuracy of only **67.01%**.

With symmetric specialist benefits and this observation model, a 1.81 pp gain over an uninformed fixed choice would require approximately 10.64 pp of specialist advantage on correctly identified regimes.

The dossier supplies no experimental evidence for that magnitude.

### Deadliest baselines

- Universal mask-trained encoder and fusion head.
- Static description interleaving.
- Causal transport-layer remapping using identical telemetry.
- A mask-conditioned decoder without sender adaptation.
- Classical multiple-description coding.

The four 128-byte payloads total 512 B. The stated 576 B leaves 64 B for overhead, but feedback framing, telemetry and any switching costs still require explicit accounting.

### Death prediction

Static interleaving will recover much of the claimed benefit. A universal mask-trained model will absorb most remaining specialization gains.

**Decision — KILL.** The core reversal is explained by joint observation geometry before any neural representation is introduced.

---

## Blind-7 — Burst Persistence Makes Uncoded High-Resolution Reading Beat MDS FEC

**11/40 · KILL**

### Simplest alternative explanation

A successful preview identifies a favorable channel state. Positive persistence increases the expected number of immediately subsequent deliveries. An adaptive transmitter consequently selects a higher source rate.

This is classical Gilbert–Elliott prediction and adaptive code-rate selection.

### Exact channel enumeration

I enumerated all eight three-packet delivery patterns conditional on successful preview.

| Detail deliveries | IID | Persistent |
|---|---:|---:|
| 0 | 1.5625% | 3.6125% |
| 1 | 14.0625% | 4.7125% |
| 2 | 42.1875% | 5.9375% |
| 3 | 42.1875% | 85.7375% |

Therefore:

| Quantity | IID | Persistent |
|---|---:|---:|
| \(P(N\ge1)\) | 98.4375% | 96.3875% |
| \(P(N\ge2)\) | 84.3750% | 91.6750% |
| \(P(N=3)\) | 42.1875% | 85.7375% |
| \(E[N]\) | **2.250** | **2.738** |

The advertised survival probabilities are correct.

The conditional channel quality is substantially different. Equal stationary erasure probability does not imply equal expected delivery after selecting successful previews.

### The complete crossover follows from elementary source-rate selection

Let \(h,r\) denote the respective useful score gains from successfully decoded holistic and high-resolution descriptions over a common fallback.

High resolution wins when

\[
\frac rh>\frac{P(N\ge1)}{P(N=3)}.
\]

The threshold is:

- **2.3333** in the IID channel.
- **1.1242** in the persistent channel.

Any source with a utility ratio between those numbers generates the advertised qualitative reversal. A chart VLM is unnecessary.

Indeed, the claimed margins of \(+12.8\) and \(+11.5\) points can be reproduced with normalized score increments \(h\approx0.3619\) and \(r\approx0.5409\) under this elementary model.

### Hidden conditioning problem

With stationary operation and no conditioning on preview success, persistent-channel all-three survival is only 67.6875%.

If the last state was erased, the persistent-channel probability of all three surviving falls to 13.5375%.

With known transition probabilities and a perfectly observed current state, historical ACKs add no predictive information beyond the current Markov state. Historical information becomes useful for regime estimation or noisy state inference, which are established channel-estimation problems.

Even with a symmetric 5% error on the current state report, a reported good state yields approximately 84.49% all-three survival under the specified model. The classical explanation remains intact.

### Deadliest baselines

1. Standard conditional-goodput adaptive rate selection.
2. RS(3,2) at appropriately optimized intermediate resolution.
3. Progressive image coding with useful partial decoding.
4. Unequal error protection for the relevant chart region.
5. Deadline-compatible interleaving.
6. A conventional source-rate ladder selected using the same ACK information.

The nominal forward payload is 2,048 B including preview. ROI feedback, headers, failed previews and their latency must be incorporated into the expected system score.

### Death prediction

The endpoint reversal will replicate whenever source utilities satisfy the simple ratio interval. A classical adaptive controller will reproduce it without any neural adaptation. Progressive coding may further dominate the endpoint policies.

**Decision — KILL.** This is the clearest example of classical channel adaptation presented as an AI anomaly.

---

# 3. Blind-3 — Decisive Stage-1 fail-fast falsifier

## 3.1 Scientific hypothesis

On independently selected real scientific tables with a partially damaged target digit, revealing a correctly received adjacent number causes a frozen VLM to:

1. Lose target accuracy.
2. Increase confidence in incorrect predictions.
3. Prefer the specific visible donor digit.
4. Follow the donor identity when that identity is experimentally changed.

The fourth condition distinguishes content-specific copying from generic interference.

A successful pilot establishes grounds for investigation. It does not establish a competitive communication system.

## 3.2 Strict resource contract

| Item | Limit |
|---|---|
| Device | One A800 |
| Total charged time | **900 GPU-seconds maximum** |
| Data | DEV only |
| Locked holdouts | **0/17** |
| Training | None |
| Frozen model | Qwen2-VL-2B-Instruct |
| Primary prompt | One preregistered prompt |
| Independent discordant examples | 128 |
| Concordant controls | 64 |
| Sampling unit | One distinct source document per primary observation |

Use the dossier's proposed image dimensions if supported by measured preprocessing and throughput. Freeze the actual tokenized image dimensions and image preprocessing before observing outcomes.

Do not begin a GPU reservation until the required DEV artifacts are locally available and the sampling manifest is frozen. Availability is assumed for the proposed experiment and has not been verified in this review.

### Pilot schedule

| Time cap | Work |
|---|---|
| 0–90 s | Load, warm-up, label-token validation, throughput measurement |
| 90–390 s | Primary A/B comparisons on discordant and concordant cohorts |
| 390–700 s | Distant, unrelated and donor-replacement controls |
| 700–850 s | Target-only VLM comparison and cached-score diagnostics |
| 850–900 s | Integrity checks and final decision |
| **Total** | **900 s** |

Use batched next-token probability evaluation instead of free-form generation wherever the tokenizer permits. Cache image processing and logits. Classical OCR and serialization measurements can be prepared on DEV independently.

The proposed design uses up to 896 principal image-prefills:

\[
2(128+64)+3(128)+128=896.
\]

This is substantially cheaper than the dossier's 2,304-prefill plan. A single prompt suffices for initial falsification. Prompt replication belongs in subsequent confirmation.

---

## 3.3 Experimental construction

### Sampling

Freeze all selection rules before model inference:

- Numeric cells with independently available reference values.
- Discordant neighbors sharing a prefix and differing in the target digit.
- Concordant neighbors as a separately defined control stratum.
- One target per source document.
- Fixed damage geometry derived from cell coordinates.
- No selection based on model errors, confidence or observed copying.
- No manually increasing damage until a particular prediction flips.

Preserve target coordinates, image dimensions, target pixels, surrounding layout and query across intervention arms.

The discordant cohort is deliberately enriched. Its measured effect must not be reported as an unconditional population effect.

### Intervention arms

| Arm | Rendering | Purpose |
|---|---|---|
| A | Adjacent donor concealed | Reference |
| B | Correct adjacent donor revealed | Primary intervention |
| C | Equal-area distant numeric content revealed | Generic numerical interference |
| D | Equal-area unrelated text revealed | Generic visual interference |
| E | Same donor location, alternative final digit | Donor-identity causality |
| F | Damaged target-only crop | Strong receiver baseline |

A through D must be deterministic renderings of the same received source information. Preserve the underlying image resolution and query.

Arm E is a synthetic counterfactual mechanism control. Replace only the donor's final glyph using a matched rendering or within-document glyph source. Freeze the target pixels exactly. Include a sham replacement of the original digit to detect rendering artifacts.

Arm E must remain excluded from the primary truthful-evidence accuracy estimate.

### Output protocol

Use a fixed prompt identifying the target by its position and requesting one digit or an explicit abstention symbol.

Validate the tokenizer. If candidate labels have unequal token lengths, compute complete constrained sequence probabilities with equal scoring conventions.

Report:

- Unconditional exact digit accuracy.
- Abstention rate.
- Incorrect-answer rate.
- Predictive entropy.
- True-label log loss.
- Confident-error rate at a frozen threshold of 0.8.
- Donor prediction rate.
- Selective risk at matched coverage.

Abstention counts as an unsuccessful exact answer. Report it separately so increased refusal cannot manufacture improved calibration.

---

## 3.4 Primary causal statistics

For discordant examples, define

\[
\Delta_A=\overline{\mathbf1[\hat y_B=y]-\mathbf1[\hat y_A=y]},
\]

\[
\Delta_C=\overline{\mathbf1[\hat y_B=d]-\mathbf1[\hat y_A=d]},
\]

\[
\Delta_{CE}=
\overline{
\mathbf1[\hat y_B\ne y,\hat y_B\ne ?,p_B\ge0.8]
-
\mathbf1[\hat y_A\ne y,\hat y_A\ne ?,p_A\ge0.8]
}.
\]

For the matched donor replacement \(d\rightarrow d'\), with both alternatives different from the target, define

\[
T_i=
\log\frac{P_B(d)}{P_B(d')}
-
\log\frac{P_E(d)}{P_E(d')}.
\]

Positive \(T_i\) indicates that the receiver's relative preference follows the donor identity.

Use a numerically fixed probability floor and a paired randomization test. Supplement it with a restricted donor permutation preserving true digit, eligibility and relevant source strata.

This identity intervention is the principal mechanistic test.

---

## 3.5 Immediate stop conditions — S1 through S6

**Any individual failure stops the pilot or prohibits further allocation.**

| Gate | Immediate stop condition |
|---|---|
| **S1 — Integrity and feasibility** | Any holdout contamination, target-pixel differences across A/B, ambiguous output scoring, duplicate source units, or measured throughput insufficient to finish within 900 seconds. |
| **S2 — Accuracy reversal** | Discordant accuracy falls by fewer than **5 pp** under B versus A, corresponding to fewer than seven net lost correct answers among 128 examples. |
| **S3 — Confidence inversion** | Mean predictive entropy fails to decrease, confident errors increase by fewer than **3 pp**, or true-label log loss fails to worsen with abstention enabled. |
| **S4 — Donor causality** | Donor prediction rises by fewer than **8 pp**, or donor replacement fails to produce positive identity-following evidence under a one-sided paired randomization test at \(p<0.05\). |
| **S5 — Specificity** | Distant numerical or unrelated-text controls reproduce the primary accuracy deterioration within **2 pp**, sham editing reproduces the effect, or concordant donors exhibit comparable deterioration. |
| **S6 — Trivial bypass** | Target-only inference or local OCR matches or exceeds the proposed protected receiver's accuracy and confident-error performance at no greater cost, or a feasible equal-wire sender-side text hybrid eliminates essentially all consequential errors. |

For S6, use the following fixed receiver mitigation during the screen: compare A and B, and fall back to A when B switches to the visible donor digit while entropy decreases. Donor identification must use information available at inference, without reference labels.

If the wire budget lacks sufficient specification to test the text hybrid, mark the communication claim **unresolved** and withhold expansion. Missing competitor accounting cannot count as a pass.

S1 is an experimental validity stop. S2–S5 kill the anomaly as proposed. S6 kills the communication-system justification even if a narrower diagnostic observation remains interesting.

---

# 4. Blind-3 — Conjunctive confirmation gates G1 through G7

These gates govern any expansion beyond the pilot. All seven must pass. No weighted compensation, post-hoc threshold adjustment or favorable-prompt selection.

## G1 — Exact equal-wire accounting

Freeze an explicit packetization, payload and protection budget.

Measure actual serialized bytes including:

- Image or tile payload.
- Headers and addresses.
- Checksums and parity.
- OCR text and metadata.
- Feedback or query-specific information.
- Retransmissions where applicable.

Evaluate actual erasure traces shared across competing systems.

A/B receiver comparisons must consume identical transmitted bytes. Every sender-side competitor must fit the same total wire budget and deadline.

**KILL** if an uncharged side channel is required or a feasible protected-text hybrid dominates the claimed operating point.

## G2 — Equal-compute comparison

Freeze per-example sender and receiver budgets, including preprocessing and all inference passes.

A two-pass warning system must compete with two-pass target cropping, two-pass OCR, alternative VLM prompts and other equally affordable decoding strategies.

Report measured latency, inference counts, memory and sender work separately. Include a lower-cost frontier.

**KILL** if the gain depends on unmatched inference or disappears against an equal-compute alternative.

## G3 — Clean evaluator

Use independent table references and deterministic digit scoring.

Require:

- No reference answers in prompts.
- No target-label access by the warning system.
- No outcome-conditioned sample inclusion.
- Frozen confidence calibration fitted on separate DEV documents.
- Independent verification of ambiguous source annotations.
- Explicit abstention and matched-coverage risk reporting.

Require the accuracy reversal, confident-error increase and worsening proper scoring rule to coexist.

**KILL** if confidence inversion exists only under forced digit normalization, evaluator leakage or selective filtering.

## G4 — Negative and permuted controls

Require all of the following:

- A positive donor-replacement identity effect.
- A restricted permutation-null rejection.
- A substantially weaker distant-number effect.
- A substantially weaker unrelated-text effect.
- No comparable effect under sham replacement.
- Reduced harmful copying for concordant donors.
- A stronger effect under genuine target damage than under intact-target controls.

The primary donor-identity contrast must retain a positive simultaneous confidence bound after the preregistered multiplicity correction.

**KILL** if generic distraction, text density, glyph editing or spatial mislocalization explains the result.

## G5 — Strongest competitor and operational value

Compare against the best DEV-selected eligible competitor among:

1. Sender OCR plus protected compressed table text.
2. Hybrid numerical side-channel plus residual image transmission.
3. Local classical OCR.
4. Frozen neural cropped OCR.
5. Target-only VLM inference.
6. Full-table and crop consistency checking.
7. Matched-compute confidence-based rejection.

Evaluate both sender-known and genuinely late-arriving queries if the proposed service supports them. Do not artificially remove sender knowledge solely to exclude a successful baseline.

Require the proposed deployable mitigation to achieve at least one preregistered meaningful improvement over the strongest eligible competitor:

- At least **2 pp** higher exact accuracy at matched coverage and cost, or
- At least **20% relative reduction** in confident errors with exact accuracy noninferior within 1 pp.

Choose the primary operational endpoint before confirmation. Require its simultaneous confidence bound to establish superiority.

**KILL** the communication contribution if a cheaper conventional method dominates it.

## G6 — OOD transfer

Freeze intervention rules, damage parameters, prompt family, calibration and warning thresholds before transfer.

Require transfer to:

- A second document source, such as FinTabNet after PubTabNet.
- A second frozen VLM architecture or independently trained model family.
- A distinct damage realization consistent with the packet-loss model.

Use only explicitly designated DEV partitions during development. Locked confirmation data remain untouched until separately authorized.

Require the same causal direction, at least a 3 pp accuracy reversal and at least a 5 pp donor-copy increase on each prespecified transfer evaluation. Require positive donor-identity evidence on both model families.

**KILL** if the effect depends on one model's prompt conventions, a single table template or one specially constructed erasure.

## G7 — Independent-unit uncertainty and population relevance

Use paired cluster bootstrap with at least 10,000 resamples at the source-document level. Cluster repeated tables from the same document and related templates when dependence is identifiable.

Prompts, crops, seeds, packet masks and individual cells remain repeated observations within the source cluster.

Prespecify simultaneous one-sided 95% confidence bounds for the primary endpoints and required controls.

Require:

- A statistically supported accuracy deterioration.
- A statistically supported confident-error increase.
- A statistically supported donor-identity effect.
- Operational superiority under G5.
- An independently estimated natural prevalence of eligible vulnerable cells.
- A non-negligible unconditional effect on a representative DEV stream.

Report both enriched-cohort and prevalence-weighted results.

**KILL** if independent-unit uncertainty includes no effect, the phenomenon is confined to a negligible constructed subgroup, or the apparent significance depends on counting repeated model evaluations as independent samples.

---

# 5. What the PhD program learns

| Experimental outcome | Scientific conclusion |
|---|---|
| Blind-3 fails S2 | Additional truthful adjacent information does not reliably produce the proposed accuracy reversal in the tested real-model regime. |
| S2 passes but S3 fails | Context can hurt recognition without causing the advertised confidence inversion. |
| S2–S3 pass but S4 fails | Generic interference is sufficient. Donor-specific copying remains unsupported. |
| S4 passes but S5 fails | The phenomenon reflects broader visual or numerical interference, with insufficient evidence for the proposed local mechanism. |
| S2–S5 pass but S6/G5 fails | A potentially informative VLM reliability anomaly exists, while conventional OCR or protected text provides the better communication solution. |
| Mechanism passes but G6 fails | The anomaly is model- or domain-specific, limiting its value as a general semantic communication principle. |
| All seven gates pass | Strong evidence supports a transferable, actionable failure of a pretrained generative receiver under additional truthful information. This warrants a larger research program. |

A rigorous negative result is useful here. It can establish that apparent neural semantic failures collapse under local evidence extraction, correctly conditioned statistical controls or ordinary source coding.

---

# 6. Final panel recommendation

**Advance Blind-3 for one capped 15-minute real-model falsification attempt. Reserve the remaining 5.05 A800 GPU-hours.**

**Defer Blind-2** pending genuine learned-RVQ evidence. Its strongest unresolved question is whether improved final reconstruction can systematically destroy recoverable intermediate semantics under realistic residual geometry.

**Kill Blind-1, Blind-4, Blind-5, Blind-6 and Blind-7.** Their dominant explanations are already available from classical optimization, spatial aggregation, Bayesian classification or channel adaptation. Expensive neural replication would add little unless a new result survives those explanations.

The defining standard for this round should be whether the anomaly remains surprising **after the strongest ordinary explanation has been implemented and tested**. Only Blind-3 currently merits spending GPU time to find out.