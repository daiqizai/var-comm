# Independent blind adversarial review

## Executive verdict

**None of the seven candidates currently establishes a defensible 1–2 year research program.** One deserves immediate experimentation, three deserve tightly bounded falsification tests, and three should be killed in their current form.

The recurring weakness is that a mathematically correct decision rule is being mistaken for a scientific discovery about AI-based communication.

| Candidate | Verdict | Main threat | AI/source-side fit |
|---|---|---|---|
| Cand-1 | KILL | Classical hash multiplicity | Low |
| Cand-2 | NARROW_AND_TEST | Generic Bayesian value of information | Medium–high |
| Cand-3 | KEEP_FOR_EXP | Multiple-description coding and decoder geometry | High |
| Cand-4 | NARROW_AND_TEST | Established constrained optimal transport | High |
| Cand-5 | KILL | Sending task intent with decoder side information | Medium–low |
| Cand-6 | NARROW_AND_TEST | Non-identifiability and sigmoid saturation | High |
| Cand-7 | KILL | Classical hidden-state channel inference | Low |

I have followed the prompt-only restriction. I have not independently verified the supplied recent papers, identifiers, dataset licenses, or lab results. The novelty assessments below therefore concern the underlying scientific mechanisms.

All numerical experimental gates below are **proposed go/no-go criteria**, not reported empirical results.

---

## Cand-1 — Verification tags and generative search

### 1. Simpler alternative explanation

The central result is classical multiple testing with random fingerprints.

The claimed formula is also incomplete. Let \(M\) denote the number of **distinct incorrect canonical records tested before the correct record or exhaustion**. Under independent random fingerprints, absent deterministic aliasing,

\[
P_{\mathrm{FA}}=\mathbb E[1-(1-2^{-b})^M].
\]

Generally, \(M\neq K\). Generators repeat outputs, produce canonical duplicates, and terminate early upon acceptance.

An incorrect record sharing the correct canonical representation creates a deterministic collision. This is a specification failure in the verification target.

Neither phenomenon requires a generative model.

### 2. Most lethal baseline

**Calibrated list decoding with the same \(b\)-bit fingerprint and an abstention option.**

Use identical candidates, posterior scores, transmitter information, and verification bits. Select the highest-posterior compatible record, accounting for posterior mass outside the list.

Also compare against spending those \(b\) bits directly on protected, high-risk structured fields.

### 3. Cheapest falsification experiment

Cache 64 distinct candidate records per document. Perform all verification experiments offline.

For 64 distinct wrong records, ideal independent fingerprints predict approximately:

| Tag length | Collision probability |
|---|---:|
| 8 bits | 22.16% |
| 12 bits | 1.55% |
| 16 bits | 0.098% |
| 20 bits | 0.0061% |

- **H1:** Curves collapse when plotted against effective distinct wrong-candidate count and tag length.
- **H2:** A measurable floor persists at large \(b\), disappears under structured canonicalization, and is predictable from exact canonical equivalence classes.
- **Kill criterion:** These two mechanisms explain essentially all observed failures, with no additional generator-dependent phenomenon.

Exact enumeration of canonical aliases is cheaper than estimating tiny collision probabilities empirically.

### 4. Dataset and loader-lock-in audit

**Low natural-image lock-in risk.** CORD is genuinely relevant. FUNSD is weaker for detailed row-price correspondence.

Synthetic invoice generation must include repeated prices, duplicated item names, discounts, taxes, and deliberately permuted bindings. Ordinary OCR accuracy is insufficient.

### 5. Verdict — `KILL`

A potentially useful engineering audit, but the proposed scientific core is exhausted by elementary fingerprint analysis and record-schema design, leaving little defensible depth for 1–2 years.

---

## Cand-2 — Channel-dependent active semantic verification

### 1. Simpler alternative explanation

The threshold is manufactured by the chosen utility functions.

For a binary fact with posterior error \(r\), symmetric query noise \(e\), and 0–1 loss, the expected improvement is simply

\[
(r-e)_+.
\]

Multiplying one fact's improvement by 2.6 creates the crossing. The real question is whether **learned semantic dependencies produce sufficiently large, reliable, heterogeneous query-value curves**.

The factor 2.6 is the entire scientific burden.

### 2. Most lethal baseline

**Exact one-step Bayesian value of information computed from the same learned joint posterior.**

For query \(i\),

\[
V_i(e)=
\mathbb E_Z\left[\max_a\mathbb E[U(a,X)\mid Z,i,e]\right]
-\max_a\mathbb E[U(a,X)].
\]

Compare with:

- Maximum marginal uncertainty.
- Best channel-independent query policy with channel-aware answer decoding.
- A one-bit posterior-partition query, where permitted by the same query alphabet and signaling budget.

Charge feedback index bits, query synchronization, and transmitter-side fact extraction errors.

### 3. Cheapest falsification experiment

Use approximately 1,000 annotated documents with 5–15 coupled fields. Cache joint posterior samples from one frozen AI receiver. Enumerate both possible answers to each query and integrate over \(e\) analytically.

The proposed toy predicts:

| \(e\) | Hub value | Isolated value | Winner |
|---:|---:|---:|---|
| 0 | 0.65 | 0.45 | Hub |
| 0.125 | 0.325 | 0.325 | Tie |
| 0.20 | 0.13 | 0.25 | Isolated |

**Proposed pass gates**

- At least 15% of held-out cases exhibit a statistically meaningful query-ranking reversal across \(e\in[0,0.25]\).
- Channel-dependent selection reduces residual factual errors by at least 5% relative to the best channel-independent selector.
- Breaking genuine field dependencies substantially reduces the hub advantage.

If model-predicted hub benefits disappear when evaluated against ground truth, the apparent value was hallucinated correlation.

### 4. Dataset and loader-lock-in audit

**Medium–high risk.** Generic compositional images make it easy to invent convenient dependencies.

Prefer real structured arithmetic dependencies, independently annotated field relationships, and counterfactual violations. Separate genuine redundancy from correlations learned through dataset shortcuts.

A COCO object co-occurrence graph would be particularly weak evidence.

### 5. Verdict — `NARROW_AND_TEST`

A viable longer-term direction exists if real generative receivers exhibit consequential channel-dependent query reversals, but reproducing the analytical threshold would establish almost nothing.

---

## Cand-3 — Correlated erasures and semantic co-survival

### 1. Simpler alternative explanation

This is the strongest candidate, but its claimed theorem is overstated.

For two tokens with fixed marginal survival probabilities, the interaction derivative is correct. For four tokens with competing survival patterns, **one positive pairwise interaction does not establish an optimal ordering reversal**.

Under the stated symmetric row/column construction, writing \(U_{ij}\) for utility when positions \(i,j\) survive,

\[
\mathbb E_A[U]-\mathbb E_B[U]
=0.4(U_{12}+U_{34}-U_{13}-U_{24}).
\]

The sign depends on the entire contrast.

Decoder geometry, spatial locality, concealment capability, and unequal token importance can all generate the same empirical preference.

### 2. Most lethal baseline

**Equal-rate multiple-description coding with an erasure-protected semantic base layer.**

At exactly two surviving packets out of four, a \((4,2)\) MDS code can guarantee recovery of a half-payload representation. For the restricted row/column patterns, even diagonal duplication can recover two protected descriptions.

Compare against:

- Optimized fixed interleaving across all feasible permutations.
- Channel-aware importance protection.
- An AI-generated, half-rate semantic representation protected by MDS.
- Direct task-relevant semantic coding where the transmitter knows the downstream task.

Equalize transmitted bits, latency, encoder knowledge, decoder capacity, and metadata.

### 3. Cheapest falsification experiment

Freeze an existing AI tokenizer and masked decoder. Use 500–1,000 annotated real examples.

Cache all six two-packet survival subsets. Evaluate channel distributions and ordering alternatives entirely offline.

Measure

\[
D=U_{12}+U_{34}-U_{13}-U_{24}.
\]

Then change the downstream relationship being evaluated while holding source, masks and decoded outputs fixed.

**Proposed pass gates**

- Relation reassignment reverses the sign of \(D\) on a substantial fraction of held-out examples, provisionally at least 25%.
- A grouping policy using information available before transmission improves relational accuracy by at least 5 percentage points over the best fixed ordering.
- At least 3 points survive comparison with the strongest equal-rate protected representation.
- Geometry-matched random relationship assignments eliminate most of the advantage.

If only the mask geometry predicts performance, H2 wins. If complementary relationships predict ordering preferences across different geometries, H1 gains credibility.

Crucially, avoid defining utility as an artificial AND of two independently decoded labels. That would manufacture supermodularity.

### 4. Dataset and loader-lock-in audit

**Medium risk, manageable.**

CORD row-item binding is promising. FUNSD provides useful relationship annotations but requires careful validation of what constitutes a semantic pair.

Require:

- Multiple plausible distractors.
- Genuine binding ambiguity.
- Annotated relations spanning different spatial distances.
- Counterfactual pair swaps that preserve local appearance.
- Packetization through actual learned features.

Four colored quadrants and ordinary COCO reconstruction would be inadequate.

### 5. Verdict — `KEEP_FOR_EXP`

This offers the clearest route to a 1–2 year AI/source-side program because learned semantic interactions, packetization and channel correlation can be experimentally separated, provided the advantage survives strong protected-coding baselines.

---

## Cand-4 — Generative perception–factuality allocation

### 1. Simpler alternative explanation

The binary example is a standard constrained ranking problem.

Given

\[
\max_{0\leq q\leq1}\mathbb E[\eta q],
\qquad \mathbb E[q]=\pi,
\]

the solution assigns positive reconstructions to the highest posterior scores, with randomization at ties.

The serious weakness is that **matching one rare-event prevalence does not establish perceptual equivalence**.

A decoder could preserve global prevalence while systematically hallucinating rare objects in particular contexts. Matching increasingly fine contextual marginals may progressively remove the available improvement.

At the extreme, enforcing

\[
\mathbb E[q(Y)\mid Y]=\eta(Y)
\]

forces posterior sampling itself.

### 2. Most lethal baseline

**Context-stratified posterior ranking with simple prevalence quotas.**

Use the same encoder, posterior scores, rate, output generator, inference budget and permitted context information.

Also compare against standard constrained optimal transport over generated candidates, using the same factual and perceptual costs.

If elementary ranking achieves the entire effect, a newly learned allocation mechanism needs a substantially stronger justification.

### 3. Cheapest falsification experiment

Cache posterior scores and paired positive/negative conditional reconstructions for a frozen generative receiver.

Progressively enforce:

1. Global prevalence.
2. Context-specific prevalence.
3. Joint attribute-context distributions.
4. Realistic conditional image distributions and non-target fidelity.

Plot the remaining factual improvement against constraint strength.

**Proposed pass gates**

- At least 20% relative reduction in factual error under meaningful contextual constraints.
- Improvement reproduced across at least three rare attributes.
- No material deterioration in independently evaluated realism or unrelated factual accuracy.
- A measurable advantage beyond simple context-stratified ranking, or a new characterization of when that baseline becomes insufficient.

**Kill criterion:** The advertised 47% improvement collapses below approximately 5% after realistic context constraints, or survives only through obvious context redistribution.

Count insertion and deletion errors separately. At matched prevalence, they are equal in expectation, which makes aggregate reporting especially uninformative.

### 4. Dataset and loader-lock-in audit

**Very high risk. This is the candidate most vulnerable to natural-image loader lock-in.**

A nominally rare COCO class with incomplete negative annotations would be inadequate. Image-level distribution metrics can also conceal severe subgroup distortions.

Require verified negatives, contextual strata, sufficient rare positives, and independently audited attribute combinations. Industrial defect imagery or exhaustively annotated attribute datasets may be more suitable.

### 5. Verdict — `NARROW_AND_TEST`

Potentially deep generative research if factual improvement survives meaningful conditional distribution constraints, but the current binary allocation result is too close to established constrained optimization to sustain a thesis.

---

## Cand-5 — Behavioral rules before outage

### 1. Simpler alternative explanation

In the XOR example,

\[
A^\star=M\oplus U,
\]

the sender is communicating a one-bit task intent. The receiver already possesses the conditional policy.

Calling the bit a behavioral rule exaggerates what is actually transmitted.

The outage threshold follows directly from comparing two expected utilities. The cue-shuffle ablation demonstrates that receiver side information matters, which is already built into the construction.

### 2. Most lethal baseline

**Transmit a compact goal or intent identifier to a locally trained policy.**

Give both systems identical:

- Shared task vocabulary.
- Local observations.
- Pretraining and policy capacity.
- Message budget.
- Outage forecasts.
- Opportunity to transmit immediate control corrections.

Include a learned communication bottleneck with unrestricted message semantics.

If an ordinary task identifier reproduces the result, the claimed behavioral-rule mechanism disappears.

### 3. Cheapest falsification experiment

Construct held-out tasks with four or eight possible future observations and independently varying action mappings.

Compare:

- Early open-loop actions.
- Goal identifiers.
- Explicit rule descriptions.
- Unrestricted learned messages.

Sweep \(p\) and cue reliability, including \( \epsilon=0.5 \).

The proposed mechanism predicts that doubling the usable cue advantage \(1/2-\epsilon\) halves the threshold, all else equal.

**Rescue criterion:** Explicit contingent representations improve held-out task success by at least 5 percentage points over compact goal coding and learned bottleneck communication, at identical total cost.

If gains occur exclusively for previously shared mappings, the receiver is executing a stored policy.

### 4. Dataset and loader-lock-in audit

**Low image-loader risk, extreme toy-environment risk.**

Grid-world results would be highly sensitive to hand-crafted reward scales, policy vocabularies and fork timing.

Credible validation requires uncertain future observations, novel task compositions, partial observability and imperfect local perception.

### 5. Verdict — `KILL`

A sophisticated embodied communication project could emerge after substantial reformulation, but the current XOR construction provides insufficient scientific separation from ordinary goal transmission and local control for a 1–2 year investment.

---

## Cand-6 — Prior amplification versus evidence attenuation

### 1. Simpler alternative explanation

The inverted-U is a direct consequence of subtracting two shifted sigmoids.

More damagingly, it depends on the utility definition. For the true positive class, log-loss improvement is

\[
V_{\log}(s)=
\log\sigma(\lambda-s)-\log\sigma(-s),
\]

which increases monotonically with \(s\) for \(\lambda>0\).

Under deterministic MAP decisions, the corresponding improvement is essentially a threshold window.

Thus, the proposed sender-value phenomenon may be a scoring-rule artifact.

The identification claim is also fragile. Symmetric evidence identifies

\[
\frac{\ell(+t)+\ell(-t)}2=\alpha a,
\qquad
\frac{\ell(+t)-\ell(-t)}{2t}=\beta.
\]

Recovering \(\alpha\) separately requires independently known \(a\). Interpreting \(\beta\) requires calibrated evidence units. Neither is automatic in a real generative receiver.

### 2. Most lethal baseline

**A calibrated receiver with a single global temperature, followed by empirical marginal-gain allocation.**

Compare against:

- Prior-only and evidence-only logistic calibration.
- Joint temperature scaling.
- A cross-fitted nonlinear predictor of sender benefit from initial confidence and evidence strength.
- Direct protected fact transmission at identical cost.

A generic confidence calibration model could explain both apparent prior amplification and evidence attenuation.

### 3. Cheapest falsification experiment

Use counterfactual text, sign or receipt fields with controlled context and independently randomized evidence quality.

Freeze the actual AI receiver. Use teacher-forced likelihoods where available to avoid expensive sampling.

Run evidence strengths approximately equivalent to \(\lambda=2,4,6\) calibrated log-odds units.

The proposed model predicts peaks at \(s=1,2,3\), respectively.

**Proposed pass gates**

- Separate prior and evidence coefficients improve held-out NLL by at least 5% over temperature scaling.
- Strong prior distortion and weak evidence sensitivity remain distinguishable under independent interventions.
- The estimated sender-value peak moves predictably with evidence strength.
- A resulting allocation policy improves real factual recovery by at least 5% relative to confidence-based allocation at equal rate.

If the peak exists only for sampled binary correctness and disappears for actual communication decisions, discard the inverted-U claim.

### 4. Dataset and loader-lock-in audit

**High risk unless counterfactual construction is treated as core research infrastructure.**

Natural-image class frequencies do not establish the receiver's internal prior.

Use matched examples with unchanged context and conflicting factual evidence, independently manipulated context, verified ground truth, and naturally occurring conflicts for external validation.

The previous VAR and text-poisoning pilots are particularly important here. A new experiment must establish something that those pilots could not distinguish.

### 5. Verdict — `NARROW_AND_TEST`

The prior-versus-evidence identification problem could sustain a serious generative communication program, provided identification survives real-model controls and the sender policy delivers gains beyond calibration.

---

## Cand-7 — Shared channel uncertainty and contextual trust

### 1. Simpler alternative explanation

This is classical inference over a shared latent channel state.

With hidden regime \(S\),

\[
p(X\mid Y,C)
\propto p(X)\sum_s p(Y\mid X,s)p(s\mid C),
\]

under the stated independence assumptions.

Neighbors provide evidence about the noise state. Shared states reduce the effective independence of repeated observations.

The dramatic posterior changes are plausible consequences of the model specification. They do not establish a new semantic phenomenon.

Moreover, \(I(X;C\mid Y)>0\) establishes potential informational value, without guaranteeing a decision reversal or improved selective accuracy.

### 2. Most lethal baseline

**Blind block-level reliability estimation followed by ordinary calibrated decoding.**

Estimate the state posterior from neighboring received symbols using likelihoods, residual energy, or a small learned estimator. Feed the estimated reliability to an otherwise unchanged AI decoder.

Compare with a standard neural decoder trained on the exact block-mixture distribution, given the same sharing flag.

Charge pilots or interleaving overhead wherever applicable. Never provide the hidden realized regime to an ordinary competitor.

### 3. Cheapest falsification experiment

Use frozen learned latents from existing JSCC models. Generate matched independent and shared noise mixtures.

Compare:

1. Exact marginal likelihood.
2. Blind block-state estimation.
3. Ordinary neural block decoder.
4. Explicit joint semantic reliability model.
5. Joint-Bayes oracle where tractable.

Measure NLL and false assertions at fixed coverage.

Define the fraction of oracle improvement recovered by the ordinary estimator:

\[
F=\frac{L_{\rm marginal}-L_{\rm simple}}
{L_{\rm marginal}-L_{\rm oracle}}.
\]

**Kill criterion:** A simple block estimator or ordinary trained decoder recovers at least 90% of the oracle improvement.

A possible rescue would require substantial residual gains tied specifically to learned source structure after accounting for channel-state inference.

### 4. Dataset and loader-lock-in audit

**High risk.**

Existing SwinJSCC image loaders make it very tempting to demonstrate another PSNR gain under burst noise and append a small selective-risk experiment.

The proposed rare-event claim requires independently annotated rare facts, calibrated abstention, controlled semantic independence, and explicit separation of source context from channel context.

### 5. Verdict — `KILL`

The dominant mechanism belongs to classical channel inference, and a 1–2 year continuation would carry an unusually high risk of repeating the lab's previous PHY-controller and channel-estimation dead ends.

---

# Ruthless selection summary

## Ranked experimental shortlist

| Rank | Candidate | Layer | Decisive scientific question | Initial compute |
|---:|---|---|---|---|
| **1** | **Cand-3** | L2 | Do real learned semantic interactions change optimal packetization under correlated survival? | Very low after caching |
| **2** | **Cand-6** | L1 | Can prior distortion and evidence sensitivity actually be identified separately in AI receivers? | Low–medium |
| **3** | **Cand-2** | L2 | Do real semantic dependencies produce consequential channel-dependent query reversals? | Low after posterior extraction |
| **4** | **Cand-4** | L1 | How much factual improvement survives meaningful conditional realism constraints? | Medium |

These four investigate distinct objects: packet co-survival, receiver evidence processing, interactive query selection, and generative distribution allocation.

### Recommended execution order

| Stage | Experiment | Stop immediately if… |
|---|---|---|
| 1 | Cand-3 cached six-mask evaluation | Geometry explains the effect or protected coding dominates. |
| 2 | Cand-6 controlled evidence intervention | Temperature scaling explains the effect or prior identification fails. |
| 3 | Cand-2 offline query replay | Ranking reversals are rare or materially worthless. |
| 4 | Cand-4 progressively constrained allocation | The gain disappears under contextual realism. |

Use paired, source-level bootstrap confidence intervals, held-out task families, and locked baseline selection throughout. Repeated channel draws from one source should not be treated as independent source examples.

## Non-negotiable research gates

Before committing any candidate to a substantial training campaign, require all four:

1. **A real AI phenomenon.** The effect survives a frozen, substantive learned receiver.
2. **A mechanism-discriminating intervention.** Changing the proposed cause changes the outcome while controlling the strongest alternative explanation.
3. **An equal-budget competitor.** Include classical coding, direct semantic transmission, calibration and implicit neural inference where relevant.
4. **Claim-matched annotations.** Existing image loaders may support engineering checks. They cannot establish claims concerning relational binding, rare-fact factuality or counterfactual evidence processing without the requisite annotations.

**My strongest recommendation is Cand-3 as the primary channel-adaptive investigation and Cand-6 as the independent source-side investigation.** Cand-2 and Cand-4 are reserve experiments. Kill Cand-1, Cand-5 and Cand-7 now.

If Cand-3 loses to protected multiple-description coding and Cand-6 loses to ordinary calibration, I would reopen ideation rather than automatically promote the remaining candidates.