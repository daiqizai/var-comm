| Rank | Candidate | Mechanism /10 | Baseline immunity /10 | Two-sided discrimination /10 | Pilot & data /10 | Total /40 | Binding verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | **Blind-5** | 9 | 6 | 9 | 7 | **31** | **ADVANCE_TO_PILOT** |
| 2 | **Blind-3** | 8 | 4 | 9 | 7 | **28** | **ADVANCE_TO_PILOT** |
| 3 | Blind-6 | 5 | 3 | 7 | 6 | **21** | DEFER_NEEDS_REDESIGN |
| 4 | Blind-2 | 4 | 3 | 6 | 7 | **20** | DEFER_NEEDS_REDESIGN |
| 5 | Blind-4 | 5 | 3 | 6 | 5 | **19** | DEFER_NEEDS_REDESIGN |
| 6 | Blind-1 | 3 | 1 | 4 | 5 | **13** | KILL |
| 7 | Blind-7 | 3 | 1 | 4 | 4 | **12** | KILL |

**Decision — advance two candidates.** Blind-5 offers a genuinely discriminating causal intervention. Blind-3 contains an interesting exact decision boundary, although independent enumeration substantially weakens its feedback-semantics claim.

I independently checked the mathematical witnesses, enumerated Blind-3's Boolean protocols in memory, and checked relevant public dataset and model documentation. No neural inference, dataset experiments, file modifications or git commands were performed. Pilot thresholds below are proposed acceptance criteria, not measured results.

---

## Blind-1 — KILL · 13/40

**Simpler explanation.** Ordinary mismatch between joint MAP and marginal MAP under different loss functions. The witness is correct, but particularly weak because the refinement bit carries **zero mutual information about the fact**.

\[
P(A\mid B=0)=P(A\mid B=1)=0.6.
\]

The entire degradation comes from partitioning nuisance configurations. Replace the two masses \(0.15,0.15\) with \(0.29,0.01\), preserving the fact posterior and scene support. The factual degradation disappears.

More generally, extracted-fact accuracy equals optimal marginal accuracy minus the regret from choosing the fact associated with the highest-probability scene. Refinement can increase that regret. This follows directly from the decision rule.

**Lethal baseline.** Exact posterior marginalization using precisely the same posterior and transmitted bits. In an enumerable model, accumulate probabilities by fact during the existing scene traversal.

**Cheapest killing experiment.** Enumerate the witness while continuously redistributing the \(0.30\) nuisance mass. Verify that the sign changes without changing factual information. This already establishes the artifact.

**Dataset audit.** [CLEVR and CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/) are synthetic compositional benchmarks. Grouping by scene prevents question-level leakage but does little to establish that the phenomenon matters under realistic source distributions. A neural decoder would introduce precisely the approximation confound the witness avoids.

**Judgment.** Correct counterexample. Insufficient research problem. Spend zero GPU time.

---

## Blind-2 — DEFER_NEEDS_REDESIGN · 20/40

**Simpler explanation.** A two-action expected-utility comparison. Assuming delivery is conditionally independent of prediction correctness, the symmetric channels imply

\[
p_{\rm later}^{+}=0.66,\qquad p_{\rm later}^{-}=0.34.
\]

Consequently, a strict reversal requires

\[
\boxed{\frac{17}{35}
<\frac{a_{\rm now}}{\mathbb E[a_{\rm later}]}
<\frac{33}{35}}.
\]

The dossier's inequality characterizes waiting within one regime. It does not independently characterize reversal across regimes.

For calibrated binary Bayes classification, \(a_{\rm now}\ge0.5\), making waiting under the anti-persistent channel impossible. Much of the apparent effect can therefore be manufactured by the channel parameters.

**Lethal baseline.** Cross-fitted optimal stopping conditioned on current calibrated posterior vector, predicted class, entropy, margin, confidence trajectory, remaining horizon and channel law. Match source features, decision time, one transmission and predictor compute. Current scalar confidence is an inadequate opponent.

Non-myopic prediction of future classification gains is already central to [early time-series classification](https://arxiv.org/abs/2005.09945).

**Cheapest killing experiment.** Replay cached real prefix predictions. Estimate the incremental value of additional source features \(X\) over baseline information \(Z\), where \(D\) is the realized reward difference between waiting and transmitting.

\[
V=\mathbb E[(\mathbb E[D\mid X,Z])_+]
-\mathbb E[(\mathbb E[D\mid Z])_+].
\]

Use held-out sessions and paired outcomes. If additional information never changes the optimal action within baseline strata, its decision value is zero, regardless of predictive correlation with future accuracy.

**Dataset audit.** [EPIC-KITCHENS-100](https://epic-kitchens.github.io/2020-100.html) has repeated participants, kitchens and temporally adjacent actions. Hold out participant–kitchen groups, prohibit future-containing features and annotation-derived remaining durations, and distinguish action anticipation from early recognition. [Pre-extracted features](https://github.com/epic-kitchens/C3-Action-Anticipation) make a CPU screen feasible.

**Judgment.** Redesign around incremental conditional decision value. The proposed reversal alone is elementary.

---

## Blind-3 — ADVANCE_TO_PILOT · 28/40

### Independent exact audit

The dossier omits the source prior. I assumed independent fair binary \(C,A,B\), uniform independent \(J\), weighted Hamming loss, source-independent erasures, and a receiver that does not observe reverse-link delivery.

I enumerated arbitrary Boolean first messages, feedback mappings over the six receiver observations, and final Boolean encoders conditional on feedback or its erasure, with optimal fieldwise decoding.

| Minimum expected loss | \(r=0.50\) | \(r=0.90\) |
|---|---:|---:|
| Unrestricted protocol | **0.3750** | **0.3000** |
| Common-first | 0.4375 | **0.3000** |
| Best explicit ACK/NACK | 0.3750 | 0.3750 |
| Best constant feedback bit | 0.3750 | 0.3750 |
| Feedback always means \(J\) | **0.3750** | **0.3000** |

**Fatal qualification.** The ordering reversal survives. A reversal in feedback-bit meaning is unnecessary.

A simple protocol attains the optimum throughout the entire dependence range:

\[
\boxed{L^*(r)=\min\{3/8,\;3/4-r/2\}}.
\]

- Below \(r=0.75\), send a fixed detail, then \(C\). Ignore feedback.
- Above \(r=0.75\), send \(C\), then the requested detail on feedback arrival and \(C\) otherwise.
- Always encode \(J\) in the reverse bit.

I additionally checked the lower bound by granting the receiver knowledge of reverse delivery and enumerating the relaxed problem at \(r=0,0.75,1\). The optimum is concave in \(r\), since it is the lower envelope of affine protocol losses. These three points certify the stated boundary against the achievable upper bound.

**Sensitivity check.** With \(P(J=A)=0.8\), sending \(A\) first and \(C\) last achieves \(0.300\) in both regimes. Enumeration confirms optimality at both endpoints. The strict reversal disappears.

**Lethal baseline.** The above closed-form switch with permanently fixed intent feedback. No learned protocol deserves credit for reproducing it.

**Cheapest remaining killing experiment.** Exact enumeration under empirical, nonuniform field priors. The only credible remaining opportunity is discovering when real source dependence breaks the simple protocol's optimality.

**Dataset audit.** [CORD-v2](https://github.com/clovaai/cord) supplies receipt fields but no natural private-intent distribution or forward–reverse channel traces. Store information was removed from published target classes. Template independence must be reconstructed and audited. Donut would add unnecessary OCR error to an information-theoretic experiment.

### Mandatory pilot contract

Use gold receipt fields. Predeclare \(C\) as a total exceeding a fixed monetary threshold, \(A\) as presence of tax and \(B\) as presence of change. Report field prevalences and joint support. Evaluate uniform and both orientations of 65/35 intent priors. Include 80/20 as a negative control.

**Matched budget.** Exactly one attempted forward bit, one attempted reverse bit and one reliable final forward bit. Identical slot energy, erasure realizations, publicly known channel law and offline codebook access. No packet-type tags, hidden ACK, silence signaling or auxiliary intent information.

Compare unrestricted enumeration, optimized ACK/NACK, arrival-only, fixed-\(J\), best fixed first message, best shared feedback mapping across regimes and the analytical switch.

**Mandatory stop conditions**

- **S1 — Data integrity.** Stop if fewer than 30 independent held-out template clusters remain, missing annotations masquerade as negative fields, or source priors are fitted on evaluation receipts.
- **S2 — Ordering.** Stop if the preferred first-message ordering fails to reverse with at least **0.020 absolute weighted-loss advantage** in each regime under uniform intent.
- **S3 — Intent value.** Stop if high-dependence feedback containing intent gains less than **0.020** against the best protocol forbidden access to \(J\), or if the gain increases by less than 0.020 across regimes.
- **S4 — Static domination.** Terminate the adaptive-feedback claim if unrestricted coding improves average loss by less than **0.005** over the strongest shared-feedback or analytical-switch baseline. Retain only the ordering theorem if S2–S3 survive.

Require positive lower bounds from paired template-cluster 95% intervals for empirical advantages.

**Compute cap — 60 CPU-core-minutes, zero GPU minutes.** No training. Failure to complete within budget is a stop.

---

## Blind-4 — DEFER_NEEDS_REDESIGN · 19/40

**Simpler explanation.** High-confidence errors are valuable when the sender already possesses evidence that they are errors. That observation does not establish linguistic-prior override. With exact HR truth and unrestricted choice of one substitution, every correctly identified erroneous character has identical character-error reduction.

A word-level advantage can arise entirely from concentrating repairs on words containing exactly one error.

**Lethal baseline.** A calibrated sender choosing the edit with maximal expected improvement in exact-word accuracy, using HR/LR disagreement, alignment, visual confidence and estimated remaining errors.

There is an even cheaper engineering challenge. If context-free recognition fixes the disputed words, transmit an **eight-bit per-word AR/NAR selection mask**. The receiver already has both outputs. This fits within 12 bits and can repair multiple words. Evaluate it separately from the restricted single-substitution contract.

**Cheapest killing experiment.** On frozen paired predictions, enumerate every admissible edit and measure the residual predictive value of the alleged prior-override indicator after controlling for HR disagreement, edit type, error count and calibration. If the residual disappears, the mechanism collapses.

**Dataset audit.** [TextZoom](https://github.com/WenjiaWang0312/TextZoom) provides original-image-associated crops and documents increasing misalignment across difficulty levels. Require original-photograph grouping, cross-focal-length deduplication, genuine eight-word groups and a prespecified normalization policy. Insertions and deletions cannot silently become free substitutions.

[PARSeq](https://arxiv.org/abs/2207.06966) supports context-free and contextual decoding, but AR versus NAR also changes decoding history and error propagation. It does not isolate linguistic knowledge by itself.

**Judgment.** Potentially useful correction protocol. The causal attribution and operational advantage remain unresolved.

---

## Blind-5 — ADVANCE_TO_PILOT · 31/40

**Simpler explanation.** Encoder contamination, delayed emission, alignment drift and ordinary autoregressive error propagation can all produce post-outage WER increases. Artificially injecting wrong words demonstrates susceptibility to prefixes, which is insufficient evidence that actual channel outages cause meaningful persistent errors.

**Lethal baseline.** Zero-bit predictor-state reset at the known erasure boundary, plus CTC decoding on the identical acoustic encoder.

A particularly strong implementation is the frozen [NVIDIA streaming hybrid FastConformer](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi), which provides transducer and CTC heads and configurable streaming lookahead. This removes the separate-encoder confound. Its transducer predictor state is the relevant intervention target.

**Cheapest killing experiment.** First establish naturally occurring erroneous gap completions. Replay identical erased-stream encoder outputs with the erroneous history replaced by the corresponding clean history. Measure excess substitutions 2–4 seconds after recovery.

If the downstream effect survives correction of the predictor history, the proposed linguistic mediation is weakened substantially.

**Dataset audit.** [LibriSpeech](https://www.openslr.org/12/) is segmented read audiobook speech. It cannot establish conversational realism. Hold out speaker–book groups, avoid reusing development examples, and disclose possible pretrained-model exposure. Synthetic packet loss must preserve the original clock. Concatenating unrelated utterances creates artificial context boundaries.

### Mandatory pilot contract

**Sample.** Up to 240 previously unused evaluation utterances across at least 30 speakers, one internal 400 ms outage per utterance, with at least four seconds of subsequent clean speech. Select gaps before observing recognition errors.

**Matched budget.** Identical 16 kHz mono audio, 20 ms packetization, twenty consecutively erased packets, fixed erasure indication, identical acoustic states across history interventions, fixed streaming lookahead, greedy decoding, no external language model and identical output deadlines. Apply the same inference-compute ceiling to deployable controls and report actual runtime.

Run these paired conditions:

1. Clean stream with natural history.
2. Erased stream with natural history.
3. Erased stream with corrected gap history.
4. Erased stream with predictor reset or gap-history omission.
5. Two plausible, distinct, token-length-matched wrong histories.
6. CTC on the same clean and erased acoustic streams.

Reference-history interventions are diagnostic oracles. They cannot count as deployable improvements.

**Primary endpoint.** Absolute downstream substitution-rate increase in the 2–4 second recovery window. Use time-aligned content words and separately report insertions, deletions and whole-utterance WER.

**Mandatory stop conditions**

- **S1 — Identifiability.** Stop if acoustic-state replay differs across history interventions, alignment changes, or fewer than 30 isolated naturally induced gap substitutions occur across at least 15 speakers. Insufficient events constitute an inconclusive pilot.
- **S2 — Natural persistence.** Stop if natural late substitution excess is below **1.0 percentage point**, or corrective history removes less than **0.5 percentage points** and less than half of the excess.
- **S3 — Semantic direction.** Stop the semantic-persistence claim unless matched wrong histories shift later errors toward their respective meanings by at least **10 percentage points** in a blinded paired assessment. Predefine semantic alternatives, exclude literal repetitions and count ties.
- **S4 — Engineering relevance.** Stop further mitigation development if reset or matched CTC reduces residual late excess below **0.5 percentage points** while remaining within 0.5 points of baseline whole-utterance WER. A successful reset can still support the causal mechanism.

Require paired speaker-cluster 95% intervals excluding zero for positive causal claims. Wide intervals mean inconclusive evidence.

**Compute cap — 90 CPU-core-minutes and at most 15 GPU-minutes total.** Frozen checkpoint only. Cache encoder outputs and terminate immediately when S1 or S2 fails.

---

## Blind-6 — DEFER_NEEDS_REDESIGN · 21/40

**Simpler explanation.** The claimed arithmetic reversal is the covariance identity itself. Its interesting component is prediction of an unknown workload before encoding.

Let \(q\) denote the conditional probability of a difference query for a particular pair and \(c=\mathrm{Cov}(e_i,e_j)\). Expected squared error is

\[
R=\sigma_i^2+\sigma_j^2+2(1-2q)c.
\]

At \(q=0.5\), coupling has exactly zero expected advantage. At a globally imbalanced \(q\), a fixed coupling may already recover the gain without using document semantics.

There is also a feasibility problem. Three half-grid values cannot simultaneously have perfectly antithetic errors for every pair. Pairwise optimal couplings need not define a realizable joint encoder.

**Lethal baseline.** Workload-optimized dependent rounding with identical cell marginals, alongside deterministic nearest rounding, delta coding, sum–difference transforms and scaled-integer entropy coding under a common complete bitstream budget.

Charge scales, offsets, seeds, coupling descriptions and escape codes. If unbiased stochastic rounding is essential, establish why the application requires it.

**Cheapest killing experiment.** Extract genuine single-operation addition/subtraction programs from issuer-held-out FinQA. Compute the oracle attainable covariance gain, then compare heading-conditioned sign prediction with global, row/column and operand-location priors. Enforce joint feasibility on small blocks by exact enumeration. No neural model is required.

**Dataset audit.** The [FinQA paper](https://aclanthology.org/2021.emnlp-main.300v2.pdf) reports that division represents 45.29% of operations. Binary sums and differences form a selected workload. Never expose gold operands, questions or retrieval annotations to the encoder.

[PhysioNet Gait](https://physionet.org/content/gaitpdb/1.0.0/) includes the two derived foot-total signals alongside its sixteen sensors. Those totals constitute direct leakage for sum queries unless removed. The corpus also supplies no natural future-query distribution.

**Judgment.** A credible workload-aware quantization question may remain. The current evaluation risks assuming the workload structure that it claims to discover.

---

## Blind-7 — KILL · 12/40

**Simpler explanation.** A fractured read across two versions of a record. The phenomenon is established in transactional consistency research, including [RAMP transactions](https://www.bailis.org/papers/ramp-tods2016.pdf).

For delivery indicators \(D_1,D_2\) with equal marginal delivery \(p\),

\[
P(\text{specified phantom})
=p-P(D_1=1,D_2=1).
\]

Independent erasures give \(p(1-p)\). Perfectly correlated delivery eliminates the phantom mechanically.

The claimed age matching is especially vulnerable. Matching packet reception age does not match the age of the state actually exposed to downstream decisions after withholding updates.

**Lethal baseline.** Synchronized slot identity and atomic snapshot buffering, potentially requiring zero additional bits. Otherwise use minimally sufficient version identifiers with wraparound protection. Also test direct transmission of the predicate result when the sender knows the trigger.

**Cheapest killing experiment.** Exhaustively enumerate two versions, two fields, four delivery outcomes and all deterministic publish/buffer decisions. Match delivered bits, published-state age, missed-trigger rate and detection latency. Compare the entire false-trigger versus delay frontier.

If ordinary atomic publication achieves the same frontier, the semantic grouping contribution vanishes.

**Dataset audit.** [SentinelBench](https://arxiv.org/abs/2606.05342) contains scripted events across ten synthetic web environments. Application holdout does not create independent real transaction traces or justify a particular cross-field erasure model.

**Judgment.** A valid systems concern already addressed by elementary consistency machinery. The dossier supplies no compelling reason that ordinary atomic visibility is insufficient.

---

## Binding resource allocation

| Candidate | Authorized scope | CPU cap | GPU cap |
|---|---|---:|---:|
| Blind-3 | Exact protocol enumeration and empirical-prior stress test | 60 core-min | 0 |
| Blind-5 | Frozen streaming causal intervention | 90 core-min | 15 min |
| Remaining five | No pilot authorization | 0 | 0 |

**Final recommendation.** Prioritize Blind-5. Retain Blind-3 as an inexpensive analytical investigation with a sharply narrowed claim. Its original feedback-meaning reversal has already failed the fair-bit audit. Do not expand either pilot until its mandatory gates pass.