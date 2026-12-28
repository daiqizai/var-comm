# R6-D — Cross-domain mechanisms for asymmetric multimodal semantic communication

I recommend three research directions that target different decisions in the semantic communication pipeline.

| Rank | Proposal | Outside-domain mechanism | AI decision that changes | Main scientific payoff |
|---|---|---|---|---|
| **1** | When Redundancy Beats Synergy | Partial Information Decomposition | Which modality receives the reliable channel and what it encodes | An exactly demonstrable representation reversal at constant total capacity |
| **2** | The Wrong Object Gets the Right Attribute | Cognitive multisensory causal inference | Whether received semantic evidence should bind to a particular entity | Communication-induced factual overwriting despite calibrated confidence |
| **3** | Predict the Gesture, Not Just the Frame | Anticipatory coarticulation in speech production | Whether to transmit instantaneous appearance or predictive motion | A latency-induced reversal in the value of visual representations |

**Proposal 1 has an additional advantage.** I constructed and exhaustively evaluated a small mathematical instance during this investigation. It exhibits the desired reversal even against optimal finite-block classical encoding within the specified distributed observation model. The other two proposals contain quantitative, falsifiable predictions that remain experimentally unverified.

---

# Proposal 1 — When Redundancy Beats Synergy

### 1. Title and scientific question

**When Redundancy Beats Synergy: Interaction-Aware Semantic Representation over Asymmetric Multimodal Channels**

> Can making an already reliable channel even more reliable, while holding total capacity constant, cause the optimal system to abandon cross-modal reasoning and reverse which modality deserves that channel?

### 2. Outside-communication mechanism and decision structure

Transfer **Partial Information Decomposition (PID)** from computational neuroscience and multimodal learning.

PID distinguishes task-relevant information that is redundant, unique to one source, or obtainable only through joint observation. Its use for analyzing multimodal learning is established in [Liang et al., Quantifying & Modeling Multimodal Interactions](https://arxiv.org/abs/2302.12247).

The proposed contribution is to investigate how these interaction types change the optimal representation under an asymmetric, finite communication budget.

Consider a distributed chart-and-table monitoring system.

- The visual encoder observes a chart.
- The numerical encoder observes a complementary table.
- Neither encoder observes the other modality.
- Both know channel statistics and the distribution of future questions.
- The receiver learns the specific question **after transmission**.
- The receiver incurs a proper probabilistic prediction loss.

The delayed question is important. It prevents a transmitter from simply calculating and transmitting the requested answer.

The AI decision is which semantic factors to preserve, duplicate, jointly support or sacrifice.

### 3. Core phenomenon and quantitative prediction

#### An exact witness of the reversal

Consider four independent, uniformly distributed binary source factors \(A,C,R,D\).

| Source | Observable factors |
|---|---|
| Visual chart | \(A,R\) |
| Numerical table | \(C,D,R\) |

The receiver will encounter one of four questions.

| Question | Probability | Interaction type |
|---|---:|---|
| What is the chart-specific trend \(A\)? | 7.5% | Visual unique |
| What is the table-specific trend \(C\)? | 27.5% | Table unique |
| What is the shared trend \(R\)? | 20% | Redundant |
| Do trends \(A\) and \(D\) disagree? | 45% | Pure synergy, \(A\oplus D\) |

The comparison question is genuinely multimodal. Either source alone provides zero information about its answer.

Transmit exactly three binary symbols through two lanes.

- Reliable lane receives one symbol with success probability \(h\).
- Other lane receives two independently erased symbols, each with success probability \(l\).
- Hold \(h+2l=1.9\).

Both configurations therefore have identical transmitted bits and aggregate binary-erasure-channel capacity.

Use the exact Bayesian posterior and normalized Brier skill

\[
U=1-4\,\mathbb E[(Y-\hat p)^2].
\]

Random guessing scores zero. Perfect prediction scores one.

#### Exhaustive results

I enumerated **1,266,976 encoder configurations**, including arbitrary nonlinear Boolean encoders, repetitions, parity codes, alternative modality allocations and unimodal solutions, after removing equivalent output complements and interchangeable lower-reliability slots.

| Channel configuration | Best utility with visual owning reliable lane | Best utility with table owning reliable lane | Optimal owner |
|---|---:|---:|---|
| \(h=.80,\ l=.550\) | **0.409250** | 0.397375 | Visual |
| \(h=.90,\ l=.500\) | **0.407500** | 0.399375 | Visual |
| \(h=.99,\ l=.455\) | 0.402078 | **0.412918** | Table |

The optimal representations change dramatically.

| | Moderate asymmetry | Extreme asymmetry |
|---|---|---|
| Reliable symbol | \(A\) | \(C\) |
| Other two symbols | \(C,D\) | \(R,C\oplus R\) |
| Synergistic question recovery probability | 44% | 0% |
| Redundant question recovery probability | 0% | 70.05% |

The two winning policies cross at approximately

\[
\boxed{h=0.9415,\qquad l=0.47925.}
\]

At extreme asymmetry, the optimal encoder abandons the most frequently requested question, despite its 45% probability.

The explanation becomes visible in the expected utilities.

For the synergy-preserving policy,

\[
U_S=.075h+.275l+.45hl.
\]

For the redundancy-and-parity policy,

\[
U_R=.275[h+(1-h)l^2]
+.20[l+(1-l)hl].
\]

Synergy depends on successfully acquiring complementary evidence. Redundant information can benefit from multiple recovery paths.

**The scientifically interesting result is that aggregate utility increases while cross-modal reasoning capability collapses.**

This is a finite-block policy transition. It does not establish a universal asymptotic information-theoretic phase transition. The source probabilities were deliberately selected to expose a reversal, so sensitivity to the workload distribution must be studied.

### 4. Two competing explanations

**H1 — Interaction structure determines optimal representation.**

The value of protecting a modality depends on the complementary information that survives in the other modality. A channel-quality change can alter which semantic factors should exist in the transmitted representation.

**H2 — Ordinary unequal protection explains everything.**

Optimal classical allocation, source compression, repetition, parity protection and calibrated decoding recover the same behavior. A learned PID-aware representation contributes nothing beyond conventional coding.

The small example establishes that the reversal itself survives optimal classical encoding. It does **not** establish that a neural implementation outperforms classical coding.

The larger-scale research challenge is predicting and exploiting the reversal from high-dimensional source observations without access to oracle semantic factors.

### 5. Decisive mechanistic intervention

Hold fixed:

- Source examples and question probabilities.
- Total transmitted bits.
- Aggregate channel capacity.
- Receiver calibration.
- Encoder observation constraints.

Vary only \(h\), setting

\[
l=(1.9-h)/2.
\]

Measure the optimal reliable-lane owner, semantic-factor retention and question-specific Brier skill.

Then replace comparison questions with matched direct-retrieval questions. Test whether the observed transition moves or disappears as synergy is removed.

This establishes whether interaction structure contributes explanatory power beyond ordinary fidelity and marginal modality importance.

### 6. Cheapest falsification experiment

**Stage 0 — Already completed at the mathematical level.**

The exhaustive example above supplies an initial existence result.

**Stage 1 — Frozen-source evaluation.**

Construct 10,000 chart/table episodes using:

- Frozen visual encoder features or deterministic chart extraction.
- Numerical table embeddings.
- Small PCA-VQ codebooks.
- A calibrated table/visual retrieval decoder.

Compare against:

1. Exhaustive static bit allocation at each channel profile.
2. PCA-VQ with optimized unequal error protection.
3. Systematic parity, repetition and short-block erasure coding.
4. Oracle semantic-factor extraction followed by classical coding.
5. Interaction-aware selection of semantic factors.

Evaluate held-out workload distributions, including nearly additive and heavily synergistic workloads.

**Kill criterion:** If the transition occurs only for narrowly engineered XOR tasks and disappears for independently constructed numerical comparison tasks, reject the broader AI representation claim.

### 7. Dataset and independently verifiable evaluation

**Dataset:** [IBM Granite ChartNet — `core_permissive`](https://huggingface.co/datasets/ibm-granite/ChartNet)

**License:** Community Data License Agreement – Permissive 2.0.

The verified release contains 2.5 million training examples with chart images, plotting code, underlying CSV tables, summaries, chart types and plotting libraries.

Use the permissive subset specifically. The original ChartNet release has different usage conditions.

Construct partially overlapping views by retaining selected chart series and complementary table columns. Produce questions programmatically from the underlying numerical data.

Examples include:

- Whether a visually displayed series exceeds a table-only threshold.
- Whether changes in two separately observed series have opposite signs.
- Whether a shared trend remains recoverable after either modality is degraded.

These are derived benchmark episodes, with the source CSV providing exact ground truth.

**Independent unit:** Original chart/table source, grouped by underlying data and generation template where possible.

**Primary metrics:**

- Brier skill and negative log-likelihood.
- Exact numerical-comparison accuracy.
- Mean absolute numerical error.
- Cross-modal comparison recovery probability.
- Regret relative to the best allocation per channel profile.
- Transition location and bootstrap confidence interval.

**Research value:** Highest theoretical defensibility of the three proposals.

---

# Proposal 2 — The Wrong Object Gets the Right Attribute

### 1. Title and scientific question

**Communication-Induced Cross-Modal Misbinding: When Reliable Language Overwrites Recoverable Visual Facts**

> Can a completely truthful textual description cause a multimodal receiver to assign its attributes to the wrong visual entity as channel asymmetry increases?

### 2. Outside-communication mechanism and decision structure

Transfer **Bayesian causal inference in multisensory perception**.

Human perception must infer whether sensory observations originate from a common cause before combining them. This explains nonlinear cue integration and perceptual illusions in [Körding et al., Causal Inference in Multisensory Perception](https://pubmed.ncbi.nlm.nih.gov/17895984/).

The key distinction for semantic communication is between:

- Reliability of a received observation.
- Probability that the observation belongs to the entity currently being inferred.

A clean message can be perfectly reliable while describing a different object.

Consider the transmitted scene and instruction:

| Modality | Information |
|---|---|
| Image | A blue sphere with a red cube immediately to its right |
| Text | “What color is the object immediately to the right of the blue sphere?” |
| Correct answer | Red |
| Misbinding answer | Blue |

The textual attribute is true and helps identify the anchor. It becomes harmful when transferred to the target.

The visual transmitter observes the image. The language transmitter observes the referring instruction. The receiver must identify the anchor, resolve a spatial relationship, locate the target and infer its attribute.

The proposed AI decision is an explicit intermediate inference over entity correspondence before feature fusion.

\[
p(y\mid z_v,z_t)
=
\sum_b
p(y\mid z_v,z_t,b)
p(b\mid z_v,z_t),
\]

where \(b\) represents candidate bindings between language mentions and visual entities.

### 3. Core phenomenon and quantitative prediction

Define the **counterfactual attribute-transfer effect** using paired receiver evaluations.

For an anchor color \(c_a\), compare a full instruction to an equivalent instruction where an unnecessary anchor-color modifier is masked.

\[
T=
\mathbb E[
p_{\mathrm{full}}(c_a)
-
p_{\mathrm{masked}}(c_a)
].
\]

Use scenes in which the remaining referring expression uniquely identifies the anchor and the target has a different color.

Both conditions operate on exactly the same received bits. The intervention is performed internally at the receiver.

To establish active overwriting, additionally require that the image evidence can support the correct answer under an independently evaluated target localization.

**Preregistered predictions:**

| Asymmetry regime | Predicted behavior |
|---|---|
| Both modalities reliable | Little attribute transfer |
| Text reliable, image moderately degraded | Strong increase in probability assigned to the anchor's color |
| Image severely degraded | Generic uncertainty increasingly replaces identifiable misbinding |
| Image reliable, text degraded | Different errors dominated by reference resolution |

The strongest prediction is an **intermediate-degradation peak**.

Proposed minimum effect sizes for continuing development:

- At least 0.10 increase in anchor-color probability in the intermediate regime.
- At least five percentage points of additional target-color errors attributable to the modifier.
- Positive effects among correctly localized targets with independently recoverable visual color evidence.

These are prospective thresholds, not observed findings.

Recent research already explains portions of VLM conflict behavior through biased Bayesian cue combination, including [Vision-Language Models Integrate Conflicting Evidence Like Biased Bayesian Observers](https://arxiv.org/abs/2610.19407). Consequently, merely showing that cleaner text dominates a noisy image would be insufficient.

The distinctive claim here concerns **incorrect entity correspondence under truthful, mutually consistent evidence**.

### 4. Two competing explanations

**H1 — Channel degradation induces semantic misbinding.**

The receiver retains evidence of the target's attribute but assigns excessive influence to a reliable attribute concerning the anchor.

Explicitly separating entity correspondence and attribute inference reduces this error.

**H2 — Visual information loss or confidence miscalibration explains the result.**

The image codec destroys the relevant feature. Better visual bit allocation, conventional FEC, calibrated visual confidence or ordinary reliability-weighted fusion removes the apparent hallucination.

Give H2 exceptionally strong controls:

- True channel parameters.
- Calibrated continuous unimodal and fused probabilities.
- Optimal static modality allocation.
- Oracle target localization as a diagnostic.
- A calibrated visual attribute probe evaluated on the identical received representation.
- A flexible learned late-fusion baseline.

A fully specified Bayes-optimal receiver with correct entity correspondence should have no systematic excess misbinding. The hypothesis concerns structured inference failures in practical AI receivers.

### 5. Decisive mechanistic intervention

Use the same received visual and textual information in both conditions.

**Intervene only on the route through which the anchor's color token can affect the target's attribute prediction.**

- In the ordinary condition, allow unrestricted fusion.
- In the intervention condition, preserve the anchor's color information for reference resolution and prevent its direct use in target-attribute decoding.

For the diagnostic experiment, hold the selected anchor and target fixed across the two conditions.

Measure whether target-color Brier loss improves while anchor localization remains unchanged.

Include a placebo intervention blocking a similarly positioned, irrelevant language token.

A selective recovery of the correct visual attribute provides stronger mechanistic evidence than a general improvement from reducing language attention.

### 6. Cheapest falsification experiment

Use a frozen open-weight VLM with accessible token logits and attention activations.

Start with approximately 2,000 controlled image/question instances.

1. Generate paired referring expressions from scene graphs.
2. Compress visual inputs using a conventional image codec or frozen VQ representation.
3. Apply independent channel degradation to the two streams.
4. Evaluate constrained probabilities over the eight valid CLEVR colors.
5. Fit post-hoc confidence calibration on separate examples.
6. Test the paired modifier intervention.

Include both experimentally useful subsets:

- **Unique-anchor subset**, which isolates attribute leakage.
- **Ambiguous-anchor subset**, where the color modifier is necessary for correct multimodal grounding.

The second subset prevents a trivial solution that simply ignores color-bearing language.

**Kill criterion:** Abandon the mechanism if attribute transfer disappears after conditioning on correct localization and recoverable target-color evidence, or if ordinary calibrated fusion eliminates it without entity binding.

### 7. Dataset and independently verifiable evaluation

**Dataset:** [CLEVR v1.0 and CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/)

**License:** CC BY 4.0.

CLEVR provides scene graphs, object attributes, positions, relationships and machine-executable question programs. Its validation set contains 15,000 images and 149,991 questions.

CoGenT provides an additional intervention involving previously unseen shape-color combinations.

Generate controlled referring expressions from the published scene graphs and verify every answer programmatically.

**Independent unit:** Original scene, with all derived questions and channel realizations grouped together.

**Primary metrics:**

| Metric | What it establishes |
|---|---|
| Exact target-color accuracy | Factual correctness |
| Target-color Brier score | Graded probabilistic correctness |
| Anchor-color probability increase | Directional attribute transfer |
| Exact target object ID | Correct entity resolution |
| Target-center localization error | Continuous grounding quality |
| Paired counterfactual loss difference | Causal sensitivity to the language attribute |

**Research value:** Strongest candidate for a visually compelling multimodal hallucination paper, with relatively low initial implementation cost.

---

# Proposal 3 — Predict the Gesture, Not Just the Frame

### 1. Title and scientific question

**Anticipatory Semantic Coding for Asynchronous Audio-Visual Communication**

> When visual packets arrive too late to describe the current speech sound, can transmitting earlier articulatory motion provide more useful evidence than transmitting a higher-fidelity image of the mouth?

### 2. Outside-communication mechanism and decision structure

Transfer **anticipatory coarticulation** from speech production and psycholinguistics.

Speech articulation contains predictive structure. Lip rounding and other gestures can begin before the corresponding acoustic event. This phenomenon is documented in [anticipatory lip-rounding research](https://pubmed.ncbi.nlm.nih.gov/458048/) and experiments on [visual speech and auditory processing](https://pubmed.ncbi.nlm.nih.gov/23942046/).

A static mouth appearance can correspond to several articulatory trajectories. Mouth movement direction may distinguish them.

The proposed communication mechanism exploits this predictive information at the source.

The camera encoder chooses between equal-rate representations:

- **Appearance representation:** Quantized instantaneous mouth appearance or shape.
- **Motion representation:** Quantized causal articulatory trajectory, including velocity and recent deformation.
- **Hybrid representation:** A rate-controlled combination of appearance and motion.

The audio encoder transmits causal acoustic features.

The receiver has a fixed decision deadline, exact packet timestamps and knowledge of channel delay statistics.

It must commit to a spoken command before late information becomes available.

Wrong decisions incur transcription and command-execution losses.

### 3. Core phenomenon and quantitative prediction

Let \(d_v\) and \(d_a\) denote visual and acoustic delays.

Define

\[
\Delta=d_v-d_a,
\qquad
d_v+d_a=200\text{ ms}.
\]

Sweep \(\Delta\) while holding total transmitted bits and mean delay constant.

The relevant value of the visual representation is the additional information it supplies about upcoming speech given the acoustic evidence already available.

\[
G_j(\Delta)=
H(Y\mid A_{\mathrm{arrived}})
-
H(Y\mid A_{\mathrm{arrived}},V_j).
\]

Estimate this quantity through held-out log-loss reduction using calibrated predictors.

The prediction is that

\[
G_{\mathrm{appearance}}(0)>
G_{\mathrm{motion}}(0)
\]

can reverse under positive visual delay,

\[
G_{\mathrm{motion}}(\Delta)>
G_{\mathrm{appearance}}(\Delta).
\]

| Visual minus acoustic delay | Expected preferred representation |
|---|---|
| −160 ms | Current appearance or hybrid |
| 0 ms | Appearance-rich representation |
| +80 ms | Hybrid |
| +160 ms | Predictive motion-rich representation |
| Very large visual delay | Audio-dominant decoding |

The exact crossover is an empirical question.

Suggested continuation criteria are a 0.03-nat reduction in target-word log loss and a three-percentage-point improvement in command recognition at a positive-delay operating point, without additional visual bits.

The most interesting result would be motion representations producing worse visual reconstruction quality but better next-word transcription.

### 4. Two competing explanations

**H1 — Predictive articulatory information changes the optimal source representation.**

Anticipatory movement supplies information about upcoming acoustic events even when the current visual frame is unavailable.

The value of encoding trajectories increases as the remaining visual evidence moves further into the past.

**H2 — Standard temporal alignment and conventional coding are sufficient.**

The observed effect results from synchronization error, packet loss, ordinary temporal compression or inaccurate visual confidence.

Give H2:

- Exact capture and arrival timestamps.
- Perfect knowledge of injected delay.
- Causal dynamic alignment and attention.
- Optimized static audio/video bit allocation.
- Temporal PCA-VQ and conventional predictive video compression.
- Equal-bit packet repetition and erasure protection.
- A calibrated acoustic-only decoder.
- A causal decoder consuming the full history of received appearance features.

The final baseline is particularly important. A capable receiver may already infer motion from previously received appearance tokens.

Streaming AVSR and alignment regularization have already been investigated in [Ma et al.](https://arxiv.org/abs/2211.02133), and [SyncSC](https://arxiv.org/abs/2408.04535) already studies synchronization and packet-level protection in semantic communication.

The proposed contribution must therefore demonstrate a **deadline-dependent change in what the source should encode**, beyond improved synchronization.

### 5. Decisive mechanistic intervention

Hold constant the received audio, visual endpoint, timestamps, packet budget and deadline.

Replace the preceding visual trajectory with one matched for:

- Speaker.
- Current mouth configuration.
- Motion magnitude.
- Available history length.

Choose the replacement trajectory to have a different motion direction or upcoming articulation.

This destroys the relationship between prior movement and future speech while preserving much of the instantaneous visual evidence.

Evaluate

\[
I_{\mathrm{motion}}(\Delta)
=
L_{\mathrm{trajectory\ swapped}}(\Delta)
-
L_{\mathrm{original}}(\Delta).
\]

H1 predicts that this intervention disproportionately damages performance under positive visual delay.

Perform the intervention in landmark or latent-feature space with matched controls to reduce artifacts from unrealistic video editing.

### 6. Cheapest falsification experiment

Begin without training an end-to-end communication model.

Use:

- Frozen causal acoustic features or log-Mel features.
- Mouth landmarks or frozen visual features.
- Framewise PCA-VQ.
- Causal differences and short-history trajectory features.
- Small calibrated k-nearest-neighbor or linear classification probes.

Sweep visual/acoustic delay combinations at a simulated 25-frame-per-second visual sampling rate.

First evaluate whether pre-onset mouth trajectories improve upcoming digit or letter prediction conditional on the available audio.

Then impose equal-rate quantization on appearance and motion representations.

All features must be computed from samples available by the decision deadline. Ground-truth word boundaries may define evaluation windows but must not leak upcoming information into the deployed encoder.

**Kill criterion:** Stop if motion supplies no incremental predictive benefit over a matched-history appearance representation, or if the advantage disappears under equal-bit temporal coding and timestamp-aware alignment.

### 7. Dataset and independently verifiable evaluation

**Dataset:** [GRID Audio-Visual Speech Corpus, Zenodo](https://zenodo.org/records/3625687)

**License:** CC BY 4.0.

GRID contains 34,000 spoken sentences from 34 speakers, with synchronized facial recordings, separate audio and word-level alignments. Video for speaker 21 is missing from the released collection.

Its structured command grammar provides exact word and sentence targets, such as a command containing a color, letter and digit.

One important confound is that GRID has documented recording-level synchronization issues, discussed in [On the Audio-visual Synchronization for Lip-to-Speech Synthesis](https://arxiv.org/abs/2303.00502). Estimate and correct native offsets before injecting experimental channel delays.

**Independent unit:** Held-out speaker, with utterances nested within speakers.

**Primary metrics:**

- Exact digit and letter recognition.
- Word error rate.
- Full-command exact-match accuracy.
- Target-token negative log-likelihood.
- Conditional visual log-loss improvement over audio alone.
- Area under the accuracy-versus-deadline curve.
- Representation crossover delay.

**Research value:** Strongest opportunity for a source-side predictive representation paper grounded in a real physical phenomenon.

---

# Common experimental contract

All three proposals should use the following adversarial evaluation protocol.

| Stress test | Required implementation |
|---|---|
| Equal communication resources | Count actual transmitted payload, headers, routing metadata, redundancy and parity |
| Classical source coding | Conventional codecs and direct PCA-VQ, with rate optimized independently |
| Classical protection | Repetition, FEC and applicable MDS erasure codes |
| Static allocation | Optimize modality bit split separately for each channel profile |
| Receiver uncertainty | Supply true channel parameters and calibrated continuous confidence |
| Fusion | Compare against learned late fusion, reliability weighting and a strong joint decoder |
| Multimodal necessity | Report each unimodal system and explicitly test complementary-information subsets |
| Objective evaluation | Exact answers plus proper continuous scoring rules |
| Statistical validity | Paired channel realizations and bootstrap intervals clustered by independent source unit |
| Causality | Prevent future observations, unavailable transmitter-side modalities and ground-truth labels from leaking into decisions |

A particularly important distinction is between two scientific contributions:

1. Demonstrating that the proposed phenomenon exists.
2. Demonstrating that a new AI representation exploits it better than optimized conventional alternatives.

A paper can establish the first even when classical coding explains the optimal solution. Claims about neural coding superiority require the second.

# Final selection

| Criterion | PID allocation | Entity misbinding | Predictive motion |
|---|---|---|---|
| Mechanistic distinctiveness | Very high | High | High |
| Exact analytical foothold | **Very high** | Medium | Medium |
| Resistance to confidence calibration objection | **Very high** | Medium | High |
| Cheapest experimental entry | **Very low cost** | Low cost | Low–medium cost |
| Genuine multimodal dependence | Strong | Strong | Strong |
| Main danger | Artificial workload dependence | Ordinary visual degradation | Existing temporal encoders capture the same information |

**My recommendation is to prioritize Proposal 1**, followed by Proposal 2.

Proposal 1 already has an exact example demonstrating the central counterintuitive result. Proposal 2 offers the more immediately recognizable generative-AI phenomenon.

The strongest overarching research question emerging from this round is:

> **At fixed communication resources, can increasing channel asymmetry improve aggregate semantic performance while destroying the receiver's ability to perform genuinely multimodal reasoning?**

That question is measurable, mechanistically meaningful and directly challenges the common practice of evaluating multimodal semantic communication solely through average task accuracy.