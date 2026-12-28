# Cycle 6 · Round 21 — Panelist B
## Generative Receiver Priors, Distortion & Confidence · Layer 1

I propose four independent research directions, each targeting a different location where a generative receiver can introduce factual errors.

| Proposal | Scientific mechanism | Frozen receiver | Central observable |
|---|---|---|---|
| **B1. Symmetry Capture** | Diffusion prior overrides asymmetric evidence | DDPM | False bilateral symmetry |
| **B2. Phantom Continuation** | Neural decoder memory propagates obsolete information | EnCodec | Post-erasure factual recovery time |
| **B3. Autoregressive Contamination** | An uncertain decoded fact corrupts subsequent intact facts | Whisper | Downstream error amplification |
| **B4. Counterfactual Confidence** | Receiver probabilities violate consistency under missing information | Qwen2.5-VL | Ground-truth-free probability inconsistency |

My strongest scientific bets are **B4 for conceptual depth** and **B1 for generative semantic communication relevance**.

All experiments below are prospective. GPU budgets are estimates for cached checkpoints on one A800, with a hard 15-GPU-minute cutoff per pilot. No experiments were executed, and no local files, datasets, or repository history were inspected.

---

# B1. Symmetry Capture — When diffusion invents agreement between objects

### 1. Title & 3-minute scientific question

**Can a diffusion receiver turn correctly transmitted asymmetric facts into symmetric hallucinations because related observations arrive at different stages of generation?**

Imagine transmitting a photograph of someone winking. One eye is available at high resolution, while the other retains only coarse information. A generative receiver may reconstruct two open eyes because its learned facial prior favors symmetry.

The scientific question is whether **the timing of evidence incorporation determines which facts survive generation**, even when the final reconstruction satisfies exactly the same received measurements.

### 2. Concrete phenomenon or falsifiable prediction

For asymmetric faces, early incorporation of the clearly visible eye will increase the probability that the uncertain eye adopts the same state.

For genuinely symmetric faces, the same mechanism should improve accuracy.

Define the symmetry capture effect as

\[
S =
P(\hat Y_T=Y_R\mid Y_T\neq Y_R,\text{early})
-
P(\hat Y_T=Y_R\mid Y_T\neq Y_R,\text{late}),
\]

where \(T\) is the degraded target eye and \(R\) is the reference eye.

**Prediction:** \(S>0\), despite identical final measurement consistency.

A receiver-side warning signal is disagreement between target-eye states reconstructed under different evidence schedules.

### 3. Two competing explanations

- **H1 — Prior-induced commitment.** Early reference-eye evidence establishes a global facial configuration that subsequent observations struggle to correct.
- **H2 — Ordinary information loss.** The target eye was simply insufficiently observed. Once measurement strength and computation are controlled, evidence timing has no systematic directional effect.

### 4. One decisive single-variable intervention

Randomize **when the reference-eye measurements enter diffusion**.

| Controlled quantity | Both arms |
|---|---|
| Received measurements | Identical |
| Initial noise | Identical |
| Denoising steps | 20 |
| Reference-eye projections | Identical count and strength |
| Target-eye projection schedule | Identical |
| Final measurement projection | Identical |

Only the reference-eye projection window moves from early to late reverse diffusion.

Use a [DDNM-style measurement projection](https://arxiv.org/abs/2212.00490). Compare asymmetric and symmetric cases through a difference-in-differences test. Include a spatially matched cheek-region timing control to exclude generic scheduling effects.

### 5. Cheapest counterexample / fail-fast falsifier

**Frozen model:** [google/ddpm-celebahq-256](https://huggingface.co/google/ddpm-celebahq-256).

- Eight identities with four paired eye configurations each.
- Generate controlled eye configurations from consented photographs.
- Preserve one eye, transmit block averages of the other.
- Two schedules, one common seed, 20 DDIM steps.
- Approximately 1,280 denoiser evaluations.

**Estimated budget:** 5–12 A800 GPU-min.

**Kill condition:** Stop if early conditioning produces no directional increase in symmetry capture, or if the effect is equally strong for the unrelated cheek control. Also stop if the model cannot reconstruct the eye states reliably under full observations.

### 6. Ideal dataset, independent unit & verifiable metric

- **Dataset:** Synchronized high-resolution facial recordings containing unilateral blinks, bilateral blinks and asymmetric expressions, followed by experiments on paired lights, indicators and independently moving articulated objects.
- **Independent unit:** Identity or physical scene, with all configurations and random seeds clustered together.
- **Primary metrics:** Eye-state error, asymmetric-to-symmetric conversion rate and factual error conditional on measurement consistency.
- **Verification:** Recorded eyelid state and blinded human adjudication of reconstructed images. An independently validated landmark detector can scale evaluation.

### 7. Strongest killer baselines and honest failure prediction

**Receiver baselines**

- Direct classification from the degraded target crop.
- Posterior mean and MAP restoration.
- Standard data-consistency and guidance tuning.
- Single-sample reconstruction and matched-budget posterior voting.
- Explicit independent-eye reconstruction followed by compositing.

**Sender bypass:** Transmit two eye-state bits, sparse landmarks or a higher-quality eye crop at matched total rate.

**Honest failure prediction:** Explicit eye-state transmission will dominate when blinking is the only task. This becomes PhD-scale only if the same evidence-timing phenomenon transfers across multiple previously unspecified relationships and object classes.

**Scientific payoff:** A characterization of when learned structural dependencies help reconstruction and when they systematically erase exceptional but genuine facts.

---

# B2. Phantom Continuation — Can a neural codec remember an event that has already ended?

### 1. Title & 3-minute scientific question

**After a lost packet, how long can obsolete decoder memory corrupt correctly received future audio?**

Consider a low-pitch sound followed by a high-pitch sound. A packet disappears near the transition. The receiver conceals the gap using the previous sound.

When valid packets resume, the reconstructed signal may continue exhibiting the old pitch, voicing or sound identity.

The research question concerns **factual distortion outside the erased interval**. A receiver can receive the correct future information and still reconstruct the wrong temporal event.

### 2. Concrete phenomenon or falsifiable prediction

Let \(t_r\) denote the first valid frame following an erasure.

Define a post-recovery persistence curve

\[
G(k)=
P\!\left(
\hat Y_{t_r+k}=Y_{\mathrm{old}}
\mid Y_{t_r+k}=Y_{\mathrm{new}}
\right).
\]

Compare this with the corresponding no-loss decoding curve.

**Prediction:** The excess persistence remains positive after valid packets resume, particularly across abrupt pitch and voicing transitions.

A ground-truth-free warning signal is the disagreement between two receiver states initialized from the same received packet history but using different gap-handling rules.

### 3. Two competing explanations

- **H1 — Decoder memory contamination.** The learned recurrent state preserves obsolete acoustic content and actively conflicts with newly received codec tokens.
- **H2 — Local waveform continuity.** Apparent persistence comes from convolutional overlap, ordinary smoothing or the intrinsic temporal resolution of the transmitted representation.

### 4. One decisive single-variable intervention

During a packet erasure, compute the usual repeated-latent concealment sequence.

At the first valid frame, choose between two recurrent states.

- **Arm A:** The LSTM state updated throughout concealment.
- **Arm B:** The LSTM state retained immediately before the gap.

Both arms execute the same recurrent operations during concealment. Arm B discards the resulting updates.

Keep convolutional caches, concealed waveform history, future codec tokens, weights and operation counts identical.

**Only the recurrent state at recovery changes.**

Immediately measure whether the residual old event disappears, persists or becomes worse.

### 5. Cheapest counterexample / fail-fast falsifier

**Frozen model:** [facebook/encodec_24khz](https://huggingface.co/facebook/encodec_24khz), using the 3 kbps configuration. Its causal architecture and recurrent components make state-level intervention feasible. See [EnCodec architecture documentation](https://huggingface.co/docs/transformers/v4.45.1/en/model_doc/encodec).

- Generate 64 short synthetic voiced signals with controlled fundamental-frequency transitions.
- Include different phases, amplitudes and transition directions.
- Erase 60–120 ms around each transition.
- Compare both recurrent-state conditions against clean decoding.
- Measure the first 200 ms following packet recovery.

**Estimated budget:** 1–4 A800 GPU-min.

**Kill condition:** Abandon the recurrent-memory hypothesis if excess old-pitch persistence is under 20 ms in nearly all cases, or if exchanging recurrent states changes recovery time by less than 10 ms without a consistent direction.

### 6. Ideal dataset, independent unit & verifiable metric

- **Dataset:** Controlled voiced signals, independently annotated phonetic transitions, speaker changes, overlapping speech and discrete environmental sound events.
- **Independent unit:** Speaker or independently generated acoustic event sequence.
- **Primary metrics:** Excess recovery time, false event duration, voicing-state error and phoneme-boundary displacement.
- **Verification:** Exact signal-generation parameters, synchronized recordings and independently annotated event boundaries.

An additional scientific outcome would be a receiver-only estimate of the time after which decoded audio becomes trustworthy again.

### 7. Strongest killer baselines and honest failure prediction

**Receiver baselines**

- Zero-fill, waveform repetition and crossfading.
- Conventional packet-loss concealment.
- Immediate recurrent-state reset.
- Short-history decoder replay.
- Conditional mean or MAP estimation of missing latent frames.

**Sender bypass:** Conventional speech codecs with established concealment, redundant pitch/voicing metadata or selectively protected transition frames.

**Honest failure prediction:** A simple state reset or short replay may eliminate most of the phenomenon. If that intervention works universally without introducing new artifacts, the problem is likely too small for a standalone PhD.

**Scientific payoff:** Establish whether neural source decoders possess a measurable temporal error footprint extending beyond physically missing information, and whether that footprint generalizes across recurrent codecs and causal generative audio models.

---

# B3. Autoregressive Contamination — When one uncertain word corrupts the next correct word

### 1. Title & 3-minute scientific question

**Can a generative speech receiver propagate an earlier semantic mistake into a later word whose acoustic information arrived intact?**

Suppose a receiver hears a partially erased phrase followed by a clearly transmitted word. The earlier phrase activates a familiar linguistic continuation. An autoregressive decoder might output the expected continuation even when the later audio says something different.

The central question is whether **hard decisions about uncertain past facts create additional semantic errors in independently recoverable future facts**.

### 2. Concrete phenomenon or falsifiable prediction

Construct crossed phrases such as these.

| Previous phrase | Actual continuation |
|---|---|
| Salt and | Pepper |
| Salt and | Chips |
| Fish and | Chips |
| Fish and | Pepper |

Degrade only the previous phrase. Preserve the continuation acoustic samples exactly, including across crossed examples.

Define downstream amplification as

\[
A=P(\hat Y_2\neq Y_2\mid \text{wrong prefix})
-P(\hat Y_2\neq Y_2\mid \text{correct prefix}).
\]

**Prediction:** The increase concentrates on linguistically expected but acoustically incorrect continuations.

A receiver-only confidence signal is the divergence between continuation distributions conditioned on alternative plausible previous words.

### 3. Two competing explanations

- **H1 — Autoregressive semantic contamination.** The decoder treats its uncertain previous textual decision as reliable context, overpowering independently recoverable acoustic evidence.
- **H2 — Acoustic ambiguity.** Errors arise because the second word is itself difficult to distinguish. Previous-token manipulation has little effect once the acoustic encoding is fixed.

### 4. One decisive single-variable intervention

Freeze the complete audio encoder output.

Evaluate the same continuation under two alternative decoder prefixes that are both plausible given the degraded earlier audio.

- Prefix A favors one continuation.
- Prefix B favors the competing continuation.

Use matched token lengths and the same decoder evaluation count. Score the identical candidate continuations under both conditions.

**The only manipulated variable is the previous decoded textual hypothesis.**

Use ground truth solely to evaluate the resulting predictions. The eventual operational receiver must obtain alternative prefixes from its own hypotheses.

### 5. Cheapest counterexample / fail-fast falsifier

**Frozen model:** [openai/whisper-small.en](https://huggingface.co/openai/whisper-small.en).

- Construct 24 crossed phrase sets from short recorded speech segments.
- Reuse identical continuation waveforms.
- Partially erase or heavily quantize the preceding phrase.
- Retain examples where the continuation alone achieves at least 90% recognition accuracy.
- Compare forced alternative prefixes and ordinary free decoding.

**Estimated budget:** 2–6 A800 GPU-min.

**Kill condition:** Stop if alternative prefixes change continuation accuracy by fewer than five percentage points, or if the effect appears only under artificial forced prefixes that the normal receiver never considers plausible.

### 6. Ideal dataset, independent unit & verifiable metric

- **Dataset:** Controlled spoken collocations, unconventional combinations, serial numbers, addresses, inventory codes and negated instructions. Include natural uninterrupted recordings to validate the spliced-speech results.
- **Independent unit:** Speaker–utterance family, with all crossed versions grouped together. Hold out entire phrase families.
- **Primary metrics:** Intact-suffix word error rate, exact factual-field accuracy, expected-continuation substitution rate and downstream errors per initial decoding error.
- **Verification:** Original scripts, recorded word boundaries and exact transmitted packet positions.

For selective prediction, measure error at fixed coverage using prefix-conditioned disagreement.

### 7. Strongest killer baselines and honest failure prediction

**Receiver baselines**

- Independently decode the intact suffix.
- Increase beam width or tune decoding temperature.
- Marginalize over competing prefix hypotheses using calibrated Bayesian weights.
- Compare against CTC or another non-autoregressive acoustic recognizer.
- Use ordinary token entropy and beam disagreement for rejection.

**Sender bypass:** Transmit recognized text directly, protect factual fields separately or use conventional audio coding with equivalent payload.

**Honest failure prediction:** Bayesian prefix marginalization is a formidable baseline. If two-hypothesis marginalization removes virtually all downstream errors at negligible cost, the proposed mitigation has limited novelty.

The scientific opportunity remains if propagation severity depends systematically on semantic surprise, temporal separation and degradation, and conventional marginalization becomes ineffective for long dependent sequences.

**Scientific payoff:** A measurable distinction between information lost in transmission and semantic errors created by committing prematurely to the receiver's own predictions.

---

# B4. Counterfactual Confidence — Can a receiver detect its own hallucinations without knowing the answer?

### 1. Title & 3-minute scientific question

**Can the receiver identify unreliable factual predictions by checking whether its own probabilities obey the law of total probability over missing packet contents?**

Imagine an image containing four independently transmitted object tiles. All tile contents arrive, but one binary packet specifying the ordering of two tiles is erased.

The receiver must answer a spatial question. It can evaluate the incomplete layout and also enumerate both possible completed layouts.

A coherent Bayesian receiver should produce compatible probabilities across those three representations.

This offers a way to detect suspicious confidence **without access to the original image or the correct answer at inference time**.

### 2. Concrete phenomenon or falsifiable prediction

Let \(r\) represent the received information and \(b\) an erased, independently randomized ordering bit.

For a binary factual question \(Y\), define

\[
p_0=P_\theta(Y=1\mid r),
\]

\[
p_+=P_\theta(Y=1\mid r,b=1),
\qquad
p_-=P_\theta(Y=1\mid r,b=0).
\]

For a known equiprobable missing bit, define the inconsistency score

\[
\boxed{C=\left|p_0-\frac{p_++p_-}{2}\right|}.
\]

For example, the incomplete input might yield 97% confidence in an answer, while the two possible completions yield 12% and 18%.

That produces \(C=0.82\).

**Prediction:** High inconsistency identifies confidently incorrect answers even after controlling for token entropy, completion disagreement and missing-information severity.

There is also a useful theoretical property. If \(q\) denotes the true conditional probabilities, then

\[
C\leq |p_0-q_0|
+\frac{|p_+-q_+|+|p_--q_-|}{2}.
\]

A large inconsistency certifies that at least one of these probability estimates is inaccurate. It does **not** establish that the original prediction specifically is wrong. That distinction makes the empirical question genuinely falsifiable.

### 3. Two competing explanations

- **H1 — Prior-driven overconfidence.** The receiver produces an unjustifiably confident answer when information is missing, and feasible completions expose that inconsistency.
- **H2 — Generic representation sensitivity.** Inconsistency measures prompt formatting, perceptual instability or difficulty. It provides no additional indication of factual failure once conventional uncertainty signals are available.

### 4. One decisive single-variable intervention

Use two equal-compute confidence estimators.

| | Experimental | Control |
|---|---|---|
| Original incomplete-input pass | Same | Same |
| Additional VLM calls | Two | Two |
| Input resolution and token budget | Same | Same |
| Prediction being evaluated | Same | Same |
| Variable manipulated | Enumerate missing order bit | Vary an irrelevant rendering attribute |

The control changes a nuisance presentation variable independent of the answer, such as the framing color of the tiles.

Both methods score the original answer. Only the relevance of the counterfactual variation changes.

A subsequent experiment should compare exact completion averaging against the inconsistency detector itself.

### 5. Cheapest counterexample / fail-fast falsifier

**Frozen model:** [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).

- Construct 64 four-tile boards using programmatically generated objects or readily available object photographs.
- Independently randomize one tile-order bit with probability \(1/2\).
- Erase that bit.
- Ask binary spatial questions, balanced between questions affected and unaffected by the missing assignment.
- Evaluate the original, two feasible completions and two nuisance variants.
- Use normalized next-token probabilities for fixed answer options.

Approximately 320 short VLM scoring passes at low image resolution.

**Estimated budget:** 4–12 A800 GPU-min.

**Kill condition:** Abandon the confidence hypothesis if \(C\) fails to outperform the matched nuisance score and adds less than 0.03 error-detection AUROC beyond entropy and completion disagreement. Treat the pilot as inconclusive if too few factual errors occur.

### 6. Ideal dataset, independent unit & verifiable metric

- **Dataset:** Controlled packetized scenes with known object layouts, followed by natural multi-view imagery, progressive image representations and discrete visual-token refinements.
- **Independent unit:** Original scene, grouping all masks, questions and feasible completions.
- **Ground truth:** Programmatically recorded scene graphs and independently annotated natural-image relations.
- **Primary metrics:** Area under the risk–coverage curve, factual risk at 80% coverage, false acceptance among predictions above 95% confidence, Brier score and error-detection AUROC.

The main scientific challenge is extending the principle to unequal and uncertain completion probabilities:

\[
C_w=
\left|
P_\theta(Y\mid r)
-\sum_b w_bP_\theta(Y\mid r,b)
\right|.
\]

For natural bitstreams, the weights must be justified by the source distribution. Uniform weighting without justification would undermine the experiment.

### 7. Strongest killer baselines and honest failure prediction

**Receiver baselines**

- Temperature-scaled confidence.
- Calibrated posterior entropy.
- Completion disagreement and majority voting.
- Direct Bayesian averaging of completion probabilities.
- Matched-compute image augmentations and repeated sampling.
- Object detection followed by an explicit spatial-relation solver.

**Sender bypass:** Protect the ordering bit, transmit object coordinates, send a scene graph or directly encode the answer if the question is known beforehand.

**Honest failure prediction:** Exact Bayesian averaging will likely outperform the original receiver when completions are enumerable and reliable. The inconsistency score must demonstrate additional selective-prediction value when the completion models themselves are imperfect or the number of possible completions grows.

Related work already investigates [probabilistic consistency in language models](https://arxiv.org/abs/2412.18544) and [the law of total probability](https://arxiv.org/abs/2610.31833). The prospective contribution is exploiting the **known structure of erased source information** to construct physically feasible confidence tests for multimodal receivers.

**Scientific payoff:** A receiver-side reliability principle grounded in probability theory, with an inference-time diagnostic requiring no original source and no additional transmitted bits.

---

# Cross-proposal assessment

| Criterion | B1 Symmetry | B2 Continuation | B3 Contamination | B4 Confidence |
|---|---|---|---|---|
| Fundamental scientific depth | High | Medium–High | High | Very high |
| Direct generative receiver relevance | Very high | High | High | Very high |
| Ground-truth verifiability | High | Very high | Very high | Very high |
| Cheap pilot feasibility | High | Very high | Very high | High |
| Vulnerability to simple receiver baseline | Medium | High | High | Medium–High |
| Vulnerability to sender bypass | High | Medium | High | Medium–High |
| Potential for 1–2 year research program | High | Conditional | High | Very high |

## Recommended divergence ranking

1. **B4 — Counterfactual Confidence.** Strongest theoretical foundation and greatest potential for transfer across generative modalities. The decisive obstacle is demonstrating incremental value beyond calibrated Bayesian completion averaging.
2. **B1 — Symmetry Capture.** Strongest fit for diffusion-based semantic communication. The compelling result would be a reproducible directional factual error despite identical final measurement consistency.
3. **B3 — Autoregressive Contamination.** Clean causal identification and exceptionally accessible factual evaluation. Its viability depends on demonstrating propagation beyond ordinary language-model contextual bias.
4. **B2 — Phantom Continuation.** Cheapest and most physically measurable experiment. Pursue further only if simple decoder-state management fails to eliminate the effect.

**Panel recommendation:** Advance B1 and B4 independently. Run B2 and B3 as inexpensive falsification experiments. Preserve the distinction between understanding how a generative receiver creates factual errors and developing a receiver that can recognize when its own reconstruction is unreliable.