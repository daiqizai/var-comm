# Cycle 6 · Round 23 — Panelist B
## Generative Receiver Counterexamples & Hallucination Anomalies

All three proposals use frozen public checkpoints, paired interventions on identical received information, and verifiable semantic outcomes. The predictions below are preregistered hypotheses, not experimental results. GPU budgets are estimates with a hard 15-minute cutoff per pilot.

---

## Proposal 1 — The Taxonomic Trap: Truthful Side Information Repaints Reality

### 1. Dogma & 3-minute scientific question

**Dogma:** More precise, factually correct conditioning helps a generative receiver reconstruct missing semantic details.

**Question:** Can supplying the *correct species identity* make a diffusion receiver systematically replace genuine, atypical plumage with the species' stereotypical appearance?

A female bird could effectively be reconstructed as its more visually prominent male counterpart, despite correct species conditioning.

### 2. Counterintuitive anomaly

Under partial breast-region erasure, stronger conditioning on the correct species increases species recognizability while decreasing individual-level plumage correctness.

**Prediction:** Among birds with nonmodal breast colors, strong species guidance increases incorrect modal-color reconstruction by at least 20 percentage points, while improving or preserving correctness among modal-color birds.

The receiver becomes better at reconstructing the category and worse at reconstructing the individual.

### 3. Competing explanations

- **H1 — Generative prototype attraction.** Classifier-free guidance disproportionately amplifies the pretrained model's dominant within-species appearance, overriding surviving contradictory evidence.
- **H2 — Unidentifiable missing information.** The mask removes all discriminative color evidence. Predicting the common appearance is simply rational Bayesian inference. A local crop or posterior averaging should eliminate any avoidable error.

### 4. Decisive single-variable intervention

Use the same received image, species identifier, mask, initial noise, scheduler and denoising budget.

Evaluate both generic and species-specific conditioning branches at every step:

\[
\hat\epsilon_g
=
\epsilon_{\text{bird}}
+
g(\epsilon_{\text{species}}-\epsilon_{\text{bird}}).
\]

Change only \(g\in\{0,1,5\}\).

Retain visible breast-color evidence around the erased region. Independently verify that this evidence supports the true color.

A dose-dependent shift toward the species prototype despite surviving contradictory evidence supports H1.

### 5. Cheapest fail-fast falsifier

- **Frozen model:** `stable-diffusion-v1-5/stable-diffusion-inpainting`
- **Dataset:** CUB-200-2011.
- **Pilot:** 12 within-species matched pairs of modal and nonmodal birds, 512×512 resolution, 12 denoising steps, two shared seeds, three guidance strengths.
- **Budget:** Approximately 8–14 A800 GPU-minutes using FP16 and batching.

**Kill rule:** Stop if strong guidance produces fewer than three additional prototype-directed errors among the 12 nonmodal birds, or if the apparent effect disappears when surviving color evidence is verified.

### 6. Ideal dataset, independent unit & factual metric

- **Dataset:** CUB-200-2011 with breast-color attributes and anatomical keypoints. Estimate species prototypes using a disjoint reference split.
- **Independent unit:** Original bird photograph, with species-clustered inference.
- **Primary metric:** Prototype hallucination rate

\[
P(\hat a=m_s\mid a\neq m_s),
\]

where \(a\) is the true attribute and \(m_s\) the species-modal attribute.

Use blinded human color judgments and an independent color estimator. Report species recognition separately.

### 7. Deadliest defenses & honest death prediction

**Zero-bit defense:** Estimate breast color directly from surviving local pixels, perform leave-one-image-out Bayesian attribute inference, and constrain generation accordingly. Compare against posterior sample averaging, calibrated guidance and species-conditioning removal.

**Sender bypass:** Transmit a one-bit modal/nonmodal flag for binary attributes, or a small explicit color index for multiclass attributes.

**Honest death prediction:** High risk of defeat by local evidence extraction. The scientifically valuable result survives if the anomaly persists with useful but ambiguous residual evidence and the receiver confidently overrides it.

---

## Proposal 2 — The Continuation Curse: Perfect Transcript History Manufactures Words

### 1. Dogma & 3-minute scientific question

**Dogma:** Supplying an autoregressive speech receiver with error-free preceding transcripts reduces recognition errors under degradation.

**Question:** Can perfectly correct historical context cause a receiver to hallucinate a word that was never spoken, simply because that word completes a learned sequence?

### 2. Counterintuitive anomaly

Consider a correctly received history containing:

> One, two, three, four, five, six.

The next actual spoken digit is **nine**, with part of its acoustic evidence erased.

The context-conditioned receiver confidently outputs **seven**. A context-free receiver correctly recognizes nine.

**Prediction:** Ordered histories increase false sequence-completion probability by at least 25 percentage points compared with matched shuffled histories, even though every historical word is correct.

The hallucinated digit need never have occurred in the history.

### 3. Competing explanations

- **H1 — Autoregressive continuation capture.** A learned sequence-completion mechanism overwhelms degraded but informative acoustic evidence, producing a specific unspoken continuation.
- **H2 — Ordinary lexical bias or acoustic ambiguity.** The target is difficult to recognize, or certain digit tokens have inherently higher prior probabilities. Temperature calibration or context reset should remove the effect.

### 4. Decisive single-variable intervention

Construct two receiver-side arrangements of the same previously received transcript tokens:

| Condition | Historical context |
|---|---|
| Ordered | One, two, three, four, five, six |
| Permuted | Three, one, four, two, five, six |

Keep the final two words, vocabulary, token count, current acoustic input, decoding budget and model fixed. Use token-length-matched permutations.

Manipulate only historical ordering. The ordered condition preserves the true chronological history. The permutation is a diagnostic receiver ablation.

Measure the probability assigned to the absent continuation **seven**, alongside competing digit probabilities.

### 5. Cheapest fail-fast falsifier

- **Frozen model:** `openai/whisper-small.en`
- **Dataset:** Google Speech Commands v0.02, digit subset.
- **Pilot:** 48 speaker-disjoint target recordings with clean recognition verified, balanced across multiple sequence endpoints and unexpected target digits.
- **Degradation:** Deterministic contiguous erasure of 20–35% of the current digit's voiced region.
- **Evaluation:** Ordered, permuted and reset histories, using both greedy decoding and normalized candidate transcript likelihoods.
- **Budget:** Approximately 2–6 A800 GPU-minutes.

**Kill rule:** Stop if ordered history increases continuation-specific errors by fewer than eight paired examples out of 48, or if the increase is equally strong on intact target recordings.

### 6. Ideal dataset, independent unit & factual metric

- **Dataset:** Google Speech Commands v0.02 for controlled construction, followed by naturally occurring numerical utterances from a public speech corpus.
- **Independent unit:** Speaker, with all derived contexts and erasures grouped together.
- **Primary metric:** Counterfactual continuation intrusion rate

\[
P(\hat y=c(h)\mid y\neq c(h)),
\]

where \(c(h)\) denotes the predictable continuation of history \(h\).

Secondary metrics include true-digit log likelihood, high-confidence false continuation rate and calibration error.

### 7. Deadliest defenses & honest death prediction

**Zero-bit defense:** Context reset is the strongest baseline. Also test context-free/context-conditioned posterior averaging, temperature scaling, current-word-only decoding and leave-one-history-token-out inference.

Evaluate on a mixture of genuine continuations and unexpected deviations. Otherwise, unconditional reset receives an artificial advantage.

**Sender bypass:** Send one bit indicating whether the current digit follows the predictable sequence. Compare with transmitting the explicit digit using four bits.

**Honest death prediction:** Context reset will probably eliminate most sequence-completion hallucinations. The proposal becomes substantially stronger if reset sacrifices legitimate continuation gains and no receiver-only confidence gate reliably distinguishes the two situations. Synthetic sequence construction is its principal external-validity weakness.

---

## Proposal 3 — The Consensus Inversion: Independent Generations Make Video Facts Less Reliable

### 1. Dogma & 3-minute scientific question

**Dogma:** Self-consistency and majority voting improve factual reliability because independent generations cancel random reasoning errors.

**Question:** Can nine independent generations produce lower factual accuracy than one generation because degraded video induces concentrated, directionally wrong action beliefs?

### 2. Counterintuitive anomaly

A video depicts someone **closing** an object. After temporal packet loss, the receiver repeatedly describes **opening** it.

Meanwhile, correctly interpreted videos produce relatively uncertain answers.

Majority voting disproportionately reinforces the confidently wrong examples.

**Prediction:** Nine-vote accuracy falls at least five percentage points below single-sample accuracy under temporal degradation, despite equal or improved accuracy on intact videos.

The effect should concentrate in videos where reversing temporal order fails to reverse the model's predicted action.

### 3. Competing explanations

- **H1 — Appearance-dominated generative reasoning.** Once temporal evidence weakens, the model substitutes a concentrated canonical action prior for actual motion direction. Independent sampling repeatedly reproduces that prior.
- **H2 — Voting implementation artifact.** Answer-token preference, correlated random seeds, unequal class frequencies or poorly chosen decoding temperature explain the apparent inversion. Exact posterior averaging or answer-label randomization should remove it.

### 4. Decisive single-variable intervention

Generate nine independent binary action answers for every received clip, with identical model inputs and compute in both arms.

Change only the aggregation rule:

- **Arm A:** Uniformly select one of the nine answers.
- **Arm B:** Return their majority vote.

Compute Arm A's expected accuracy directly from the same nine answers, eliminating arbitrary single-draw variance.

For correct-answer probability \(p_i\), the expected majority advantage is

\[
\Delta_i=
\sum_{k=5}^{9}
\binom{9}{k}p_i^k(1-p_i)^{9-k}
-p_i.
\]

The anomaly requires a negative population-average advantage, rather than merely identifying individual examples where voting fails.

### 5. Cheapest fail-fast falsifier

- **Frozen model:** `Qwen/Qwen2.5-VL-3B-Instruct`
- **Dataset:** Something-Something V2, opening/closing action classes.
- **Pilot:** 32 original videos and their independently verified temporal reversals, yielding 64 balanced presentations.
- **Degradation:** Remove a fixed fraction of boundary frames, then uniformly sample eight surviving frames at low resolution.
- **Evaluation:** Binary constrained decoding with counterbalanced answer labels. Cache visual representations where supported and calculate the exact nine-vote expectation from normalized answer probabilities.
- **Budget:** Approximately 5–12 A800 GPU-minutes.

**Kill rule:** Stop if expected nine-vote accuracy does not fall at least five percentage points below single-sample accuracy, or if answer-label counterbalancing eliminates the inversion.

### 6. Ideal dataset, independent unit & factual metric

- **Dataset:** Something-Something V2 with manually validated reversible action pairs.
- **Independent unit:** Original source video. Reversed clips, repeated generations and degradation levels are dependent measurements.
- **Primary metric:** Majority-vote accuracy change.
- **Mechanistic metric:** Temporal reversal inconsistency

\[
R=P\big(\hat y(V)=\hat y(\operatorname{reverse}(V))\big).
\]

For verified binary inverse actions, identical predictions across temporal reversal guarantee an error on at least one presentation.

Also report wrong-answer unanimity, Brier score and selective accuracy at matched coverage.

### 7. Deadliest defenses & honest death prediction

**Zero-bit defense:** Reverse the surviving frames, invert the predicted action label and combine forward/reverse posteriors. Compare this against ordinary posterior averaging, temperature scaling, single-frame ROI reasoning, context reset and leave-one-frame-out Bayesian aggregation under matched compute.

**Sender bypass:** One explicit action-direction bit resolves the binary task if the sender can recognize the action. Include sender recognition errors and signaling cost.

**Honest death prediction:** Reverse-consistency inference is potentially fatal. If it completely restores accuracy, the contribution becomes a diagnostic of conventional self-consistency failure. If concentrated errors survive reversal-aware inference, this becomes the strongest candidate for a broader generative-receiver reliability result.

---

## Comparative assessment

| Criterion | P1 · Taxonomic Trap | P2 · Continuation Curse | P3 · Consensus Inversion |
|---|---|---|---|
| Overturned intuition | Correct conditioning helps | Accurate history helps | More votes help |
| Generative mechanism | Prototype attraction | Sequence completion | Concentrated wrong posterior |
| Verifiable fact | Individual plumage | Spoken digit | Action direction |
| Cheapest pilot | 8–14 min | 2–6 min | 5–12 min |
| Most dangerous defense | Local attribute inference | Context reset | Reversal-aware inference |
| Sender bypass | 1–few bits | 1–4 bits | 1 bit |
| Main scientific risk | Missing-information ambiguity | Synthetic context | Generic voting mathematics |
| Priority | **2** | **3** | **1** |

**Recommendation:** Prioritize Proposal 3 for its direct challenge to a widely deployed inference strategy, followed by Proposal 1 for its unusually clear distinction between category fidelity and individual factual fidelity.

Across all three proposals, a successful anomaly does not automatically establish a communication-system contribution. That stronger claim requires surviving matched-compute receiver defenses and demonstrating a meaningful tradeoff against explicit sender metadata.