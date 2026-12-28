# Independent Ideation D — Cross-domain mechanism transfer

I propose four research questions organized around a common scientific theme: **What information becomes disproportionately valuable when a generative receiver can infer much of the source, but cannot reliably infer its meaning?**

These are mechanism-level research hypotheses developed from first principles. Novelty relative to published work remains to be established through a separate literature review.

| ID | Object | Imported mechanism | Layer | Central question |
|---|---|---|---|---|
| D1 | Documents and structured records | Sequential hypothesis testing and database verification | L1 | Can additional generative decoding compute increase factual risk? |
| D2 | Conversational speech | Pragmatics and contrastive reference | L1 | Can one transmitted bit preserve the intended meaning of six different utterances? |
| D3 | Multi-object video | Retrospective inference and trajectory smoothing | L2 | When is identifying an object in the past more valuable than identifying it now? |
| D4 | Embodied interaction | Contingent planning and behavioral policies | L2 | When should a transmitter communicate a decision rule before the channel deteriorates? |

---

# D1. The verification budget of generative document communication

**Origin:** Sequential hypothesis testing, database verification, speculative decoding.  
**Layer:** L1 — Generative compression, factual reliability, rate–compute tradeoffs.

### 1. Core research question

Can a generative document receiver safely compensate for a lower transmission rate by spending more inference compute?

Consider transmitting an invoice through a highly compressed visual representation. A generative receiver proposes alternative reconstructions of its table, including different quantities, decimal positions and row associations.

The transmitter additionally sends a short verification tag computed from the original structured record. The receiver searches its candidate list until a candidate agrees with that tag.

The proposed transfer is to treat generative reconstruction as **sequential testing of factual hypotheses under a finite verification budget**.

### 2. Core phenomenon or counterintuitive prediction

Increasing decoder compute can simultaneously:

- Increase the probability of recovering the correct record.
- Increase the probability of confidently accepting an incorrect record.
- Reduce the frequency of abstention.

A decoder that searches sufficiently many plausible records may eventually find an incorrect record agreeing with the transmitted evidence.

Consequently, the optimal inference budget may depend on the number of transmitted verification bits. A semantic codec could require an explicit stopping policy jointly determined by rate and factual risk.

### 3. Competing mechanistic explanations

**H1 — Multiplicity-induced false acceptance.**  
The dominant failure arises from testing too many distinct factual hypotheses against insufficient independent evidence. Additional verification bits should produce a predictable exponential reduction in accidental acceptance.

**H2 — Semantic representation aliasing.**  
The dominant failure arises because the verification representation itself discards important distinctions. For example, two invoices contain identical numbers but associate them with different products. Increasing tag length cannot recover distinctions already removed by canonicalization.

These explanations lead to different research directions. H1 motivates adaptive compute allocation. H2 motivates learning better structured representations.

### 4. Discriminating intervention and minimal math

**Single intervention:** Vary verification length \(b\), holding the ordered candidate list, canonicalization procedure and search depth fixed.

Let \(z^\star\) denote the true structured record and \(z_1,\ldots,z_K\) the receiver's proposed records. Use a shared random assignment of canonical records to \(2^b\) bins.

If the true record occurs at rank \(r\leq K\), and all preceding candidates have distinct, incorrect canonical representations, then

\[
P(\text{correct first acceptance}\mid r)
=(1-2^{-b})^{r-1}.
\]

If the true record is absent and the receiver tests \(K\) distinct incorrect representations,

\[
P(\text{false acceptance})
=1-(1-2^{-b})^K.
\]

For small collision probabilities, controlling false acceptance below \(\alpha\) suggests

\[
b\gtrsim \log_2 K+\log_2(1/\alpha).
\]

H1 predicts approximately one additional verification bit per doubling of search depth at fixed risk. H2 predicts an irreducible error floor.

This calculation assumes independent random bin assignments and candidate generation independent of the verification tag. Learned adaptive search must be evaluated separately.

### 5. Cheapest falsification probe

Generate 500 synthetic invoices with controlled ambiguities:

- Decimal shifts.
- Swapped table rows.
- Repeated monetary values.
- Missing negative signs.
- Identical token multisets with different relational structures.

Construct candidate lists through deterministic perturbations of the ground truth. No generative model training is needed.

Compare two verification representations:

- Unordered OCR token collections.
- Structured field–value–row relations.

Sweep \(b\) and measure the first accepted candidate.

**Kill criterion:** If realistic errors overwhelmingly arise from missing ground-truth candidates, and verification plus abstention provides little advantage over transmitting selected fields directly at equal rate, the proposed codec mechanism has limited practical value.

### 6. Ideal dataset, independent unit and metrics

| Component | Experimental design |
|---|---|
| Samples | 10,000 rendered invoices, receipts, purchase orders and financial tables across multiple layouts |
| Independent unit | Entire document, with disjoint template families and issuing organizations across splits |
| Ground truth | Character strings, field types, row identities, entity relationships, arithmetic dependencies |
| Communication conditions | Low-resolution base representation plus a variable-length verification message |
| Primary metrics | Incorrect accepted records, selective risk, coverage, exact record accuracy |
| Secondary metrics | Numerical error magnitude, row-binding accuracy, monetary consistency, bits and decoder compute |

A visually convincing invoice can contain a single incorrect digit that changes its total by an order of magnitude. PSNR and LPIPS provide little information about this failure.

An essential baseline is direct transmission of candidate indices whenever both parties can reproduce the same candidate list. The proposed mechanism is especially interesting when the receiver has private context or a different generative model.

### 7. AI/source-side scope check

The research concerns structured latent representations, generative candidate distributions, inference stopping and factual reliability. A noiseless bit budget suffices for the initial investigation.

**Deeper scientific opportunity:** Establish a three-way relationship between communication rate, generative inference compute and accepted factual risk.

---

# D2. Communicating contrastive meaning through conversational speech

**Origin:** Human pragmatics, contrastive focus, common-ground reasoning and confusability graphs.  
**Layer:** L1 — Speech semantics, multimodality, contextual compression.

### 1. Core research question

How many bits are needed to preserve what a speaker is correcting when the words themselves are already known?

Consider the sentence:

> Maya mailed Theo two blue mugs.

Different emphasis patterns communicate different corrections.

- **MAYA** mailed Theo two blue mugs.
- Maya **MAILED** Theo two blue mugs.
- Maya mailed Theo **TWO** blue mugs.
- Maya mailed Theo two **BLUE** mugs.

The transcript is identical. The intended update to the listener's beliefs differs.

The proposed mechanism is to encode prosodic meaning according to the alternative interpretations available in a conversation.

### 2. Core phenomenon or counterintuitive prediction

Six possible focus positions might appear to require three bits for error-free identification.

However, if conversational context restricts which interpretations can plausibly compete, a single bit may suffice.

More surprisingly, two populations of conversations with identical vocabulary, identical speech recordings, identical focus frequencies and identical numbers of plausible interpretations may require different semantic rates.

The difference lies in **which interpretations are confusable with each other**.

### 3. Competing mechanistic explanations

**H1 — Pragmatic confusability governs rate.**  
The communication requirement depends on the structure of competing interpretations available to the listener. An encoder can reuse the same codeword for meanings that never compete in context.

**H2 — Acoustic identifiability governs rate.**  
Natural speech does not reliably reveal the intended focus category to an encoder. Speaker variability, emphasis realization and ambiguity dominate the error. The theoretical benefit of contextual code reuse may disappear with real speech.

### 4. Discriminating intervention and minimal math

**Single intervention:** Change the connectivity of the conversational confusability graph while holding focus frequencies and the number of contextual alternatives fixed.

Let \(F\in\{1,\ldots,6\}\) denote the intended focus. The receiver privately observes a context \(C\) containing two possible focus positions. The transmitter knows \(F\) and the context distribution, but does not observe the particular pair.

Construct two conditions:

- **Condition A:** The six focus positions form a cycle of length six.
- **Condition B:** They form two disconnected triangles.

Each focus position occurs equally often and competes with exactly two others in both conditions.

The encoder sends one bit \(m=f(F)\). Error-free decoding requires

\[
f(i)\neq f(j)
\quad\text{for every competing pair }(i,j).
\]

The six-cycle admits a two-color assignment. The two triangles do not.

With uniform edges and equally likely endpoints, the optimal one-bit error rates are

\[
P_e^{A}=0,\qquad P_e^{B}=\frac16.
\]

These are single-utterance, fixed-length results with perfectly identifiable focus.

H1 predicts that a substantial portion of this gap survives natural speech. H2 predicts that acoustic extraction errors overwhelm it.

### 5. Cheapest falsification probe

Record or synthesize six emphasis variants of 30 sentences. Construct short dialogue histories that restrict the plausible correction to a pair of positions.

Run three increasingly realistic experiments:

1. Oracle focus labels.
2. Focus estimates from frozen speech representations.
3. Human listeners interpreting reconstructed speech.

Use the same recordings across both graph conditions and randomize position assignments to control for intrinsic word difficulty.

**Kill criterion:** If humans cannot reliably identify the intended correction from high-quality speech and the supplied conversational context, the proposed focus variable is insufficient as a semantic target. If oracle coding succeeds but learned focus extraction consistently fails, the immediate research problem becomes representation learning.

### 6. Ideal dataset, independent unit and metrics

| Component | Experimental design |
|---|---|
| Samples | 200 sentence templates × six focus positions × 20 speakers, producing 24,000 utterances |
| Independent unit | Speaker–dialogue episode, with held-out speakers and sentence templates |
| Ground truth | Intended correction, original false belief, corrected belief, focus span, dialogue context |
| Additional annotation | Human judgments of naturalness, perceived emphasis and plausible alternatives |
| Primary metrics | Correct belief update, focus identification, semantic error per transmitted bit |
| Secondary metrics | Speech naturalness, intelligibility, word error rate, contextual generalization |

A reconstructed sentence can achieve zero word error rate while correcting the wrong belief. Acoustic fidelity and perceptual quality cannot establish whether the listener understood the intended correction.

### 7. AI/source-side scope check

The work centers on speech representations, prosody disentanglement, contextual inference and semantic code learning. The graph argument supplies a controlled scientific experiment.

Graph coloring itself is established theory. The proposed research contribution is testing whether conversational contrast structure constitutes a learnable and transferable rate-limiting variable in generative speech communication.

**Deeper scientific opportunity:** Develop a semantic rate theory based on how messages change a listener's beliefs.

---

# D3. Retrospective identity repair in lossy video communication

**Origin:** Multi-object tracking, retrospective Bayesian smoothing, delayed evidence in world models.  
**Layer:** L2 — Packet erasures, delayed feedback, adaptive video representation.

### 1. Core research question

When a communication opportunity becomes available after several packet losses, should a video transmitter describe the current scene or resolve an identity ambiguity from several seconds earlier?

Consider two visually similar people crossing behind an obstruction. The receiver reconstructs plausible motion and appearance, but loses the packet identifying which person emerged on which side.

Every subsequent frame may look realistic while being assigned to the wrong individual.

The proposed mechanism allows the transmitter to send a retrospective identity observation that revises the receiver's buffered trajectory history.

### 2. Core phenomenon or counterintuitive prediction

A single identity bit referring to an old frame can correct hundreds of subsequent object associations.

Its value may exceed that of a high-quality current keyframe, especially when the current scene is independently unambiguous.

| L2 requirement | Specification |
|---|---|
| Who observes what? | The transmitter observes source video and estimates source identities. The receiver observes delivered packets and maintains uncertain trajectories. |
| When is it known? | The receiver detects erasures immediately. The transmitter receives delayed packet acknowledgments before its next repair decision. |
| Which AI decision changes? | Selection of the object and historical time at which to transmit an identity anchor, versus spending the same budget on current information. |
| Cost of a wrong decision | Persistent identity switches, incorrect action attribution, wrong trajectory histories and delayed downstream decisions. |

The central prediction is that repair value scales with the number of unresolved temporal associations that a message can correct.

### 3. Competing mechanistic explanations

**H1 — Persistent permutation uncertainty.**  
A lost association creates a shared latent identity ambiguity across an entire temporal interval. One informative observation can resolve the interval through retrospective inference.

**H2 — Local appearance degradation.**  
Tracking errors arise primarily from independent local appearance failures and model drift. A historical anchor provides only a short-lived benefit because the intervening associations are unreliable.

H1 supports adaptive identity repair. H2 favors conventional appearance refresh and more frequent observations.

### 4. Discriminating intervention and minimal math

**Single intervention:** Vary the temporal separation between two erased association packets while fixing the video, number of losses, repair bits and overall packet loss rate.

For two objects, represent the assignment permutation at time \(t\) by

\[
S_t\in\{0,1\}.
\]

An association observation describes

\[
D_t=S_t\oplus S_{t-1}.
\]

If two boundary observations are erased, an intermediate segment of length \(L\) can become disconnected from known identities. Assume the remaining associations are correct and both identity assignments are equally likely.

Before repair, expected identity errors within the segment are

\[
\mathbb E[E_{\mathrm{before}}]=\frac{L}{2}.
\]

A correct absolute identity anchor anywhere inside that segment resolves its entire assignment.

If the repair packet succeeds with probability \(q\), its expected gain is

\[
G_{\mathrm{repair}}=\frac{qL}{2}.
\]

For multiple unresolved segments, a simple adaptive decision is

\[
j^\star=\arg\max_j q_j w_j L_j,
\]

where \(w_j\) represents task relevance or the remaining usefulness of historical corrections.

H1 predicts approximately linear gain with segment length in the controlled setting. H2 predicts saturation as temporal distance increases.

### 5. Cheapest falsification probe

Generate synthetic videos containing two or three moving objects with controlled crossings, temporary occlusions and deliberately similar appearances.

Initially use perfect detections and known motion associations. Introduce packet erasures only into identity messages.

Compare equal-cost policies:

- Always refresh the newest frame.
- Repair the oldest uncertainty.
- Repair the longest unresolved segment.
- Select the segment with the highest predicted task improvement.

Then replace oracle associations with a frozen tracker and visual encoder.

**Kill criterion:** If small amounts of realistic association noise eliminate the relationship between unresolved duration and repair gain, or if the receiver already resolves ambiguities from appearance, the proposed mechanism has a narrow operating regime.

### 6. Ideal dataset, independent unit and metrics

| Component | Experimental design |
|---|---|
| Samples | 1,000 videos of 10–30 seconds, including crossings, re-entry, occlusions, sports interactions and similar-looking objects |
| Independent unit | Complete scene or continuous recording session, with no overlapping clips across splits |
| Ground truth | Persistent object identities, masks, trajectories, visibility, interactions and action ownership |
| Channel conditions | Independent and burst packet erasures, delayed acknowledgments, finite decoder buffers |
| Primary metrics | Identity F1, identity switches, trajectory assignment accuracy, action–actor binding accuracy |
| Temporal metrics | Time to identity recovery, accumulated incorrect identity frames, retrospective correction gain per bit |

The experiment should distinguish applications permitting buffered correction from strictly real-time applications. Historical repair cannot undo already executed physical actions.

PSNR and LPIPS can remain nearly unchanged when two visually identical objects exchange semantic identities.

### 7. AI/source-side scope check

The channel is a packet-delivery process. The research concerns latent object permanence, uncertainty propagation, temporal generative representations and repair scheduling.

**Deeper scientific opportunity:** Develop a semantic video codec that estimates which historical uncertainties continue to influence future interpretation.

---

# D4. Communicating contingent behavior before a channel outage

**Origin:** Robotics, contingent planning, behavioral programming and interactive decision theory.  
**Layer:** L2 — Channel prediction, embodied intelligence, adaptive semantic messaging.

### 1. Core research question

When future communication is unreliable, should an intelligent transmitter send instructions for actions or compact rules describing how the receiver should react to future observations?

Consider a remote robot approaching a fork. The remote controller knows a task-specific mapping between an environmental cue and the correct direction. The robot will observe the cue only after reaching the fork.

The controller can communicate either:

- A refinement that improves the current action.
- A compact conditional rule enabling the robot to make a future decision autonomously.

The second message has value because the receiver will acquire information that neither party currently possesses.

### 2. Core phenomenon or counterintuitive prediction

As outage probability increases, an optimal communication policy may transition from transmitting immediate action details to transmitting conditional behavior.

The best message before an outage might describe an action that the receiver will never actually execute.

| L2 requirement | Specification |
|---|---|
| Who observes what? | The remote controller observes task intent and scene context. The robot observes its local sensors. Both share a pretrained behavioral model. |
| When is it known? | Before the fork, the controller observes a coarse channel state predicting future delivery probability. The robot observes the decisive environmental cue only at the fork. |
| Which AI decision changes? | Whether to transmit current-action refinement, a future action sequence or a conditional behavioral rule. |
| Cost of a wrong decision | Immediate tracking degradation, wrong branch selection, unnecessary stopping or irreversible task failure. |

### 3. Competing mechanistic explanations

**H1 — Future private observation creates the benefit.**  
Conditional communication succeeds because the receiver combines transmitted task information with locally acquired future evidence. The message conveys a reusable decision relationship.

**H2 — Temporal redundancy creates the benefit.**  
Conditional messages appear successful simply because they communicate future information earlier. An equal-rate open-loop action chunk or repeated action message should provide similar robustness.

The distinction matters because H1 justifies learning communicable behavioral representations. H2 favors simpler predictive redundancy.

### 4. Discriminating intervention and minimal math

**Single intervention:** Vary the reliability of the receiver's future local cue while holding message rate, channel distribution, task distribution and decision horizon fixed.

Construct a binary decision problem.

- \(M\in\{0,1\}\) is a task-specific mapping known by the controller.
- \(U\in\{0,1\}\) is a uniform future environmental cue.
- The correct action is \(A^\star=M\oplus U\).
- The robot observes \(\hat U\), with error probability \(\epsilon\).
- A future direct action message is erased with probability \(p\).

The controller has one spare bit now. It can transmit \(M\), enabling contingent execution, or use that bit for an immediate refinement worth \(g\) expected utility.

Assume a successful future message supplies the correct action. During an outage, an open-loop guess succeeds with probability \(1/2\), while the conditional rule succeeds with probability \(1-\epsilon\).

If the cost of a wrong future decision is \(C\), the expected benefit of communicating the rule is

\[
G_{\mathrm{rule}}=pC\left(\frac12-\epsilon\right).
\]

The preferred message switches when

\[
p>\frac{g}{C(1/2-\epsilon)}.
\]

For example, if \(g=0.1C\) and \(\epsilon=0.1\), the predicted switching point is \(p=0.25\).

H1 predicts disappearance of the conditional advantage as \(\epsilon\rightarrow 1/2\). H2 predicts that much of the advantage should survive removal of the cue's information.

### 5. Cheapest falsification probe

Build a small grid-world with forks, colored markers and randomized task mappings. No physical robot, visual training or large dataset is required.

Evaluate:

1. Immediate action transmission.
2. Repeated action transmission.
3. Open-loop action chunks.
4. Conditional rule transmission.
5. Adaptive switching based on predicted erasure probability.

Randomly shuffle the receiver's future observations while preserving their marginal distribution.

**Kill criterion:** If conditional policies do not beat equal-rate open-loop strategies when future cues are informative, or retain the same advantage after cue shuffling, their apparent benefit is unlikely to arise from the proposed mechanism.

The binary example establishes the principle. The substantive research challenge is discovering compact conditional representations in tasks where the relevant branching structure is unknown.

### 6. Ideal dataset, independent unit and metrics

| Component | Experimental design |
|---|---|
| Samples | 20,000 simulated navigation, manipulation and sorting episodes with delayed environmental observations |
| Independent unit | Complete task episode, with held-out layouts, object combinations and task mappings |
| Ground truth | Goal, latent task mapping, observations, feasible branches, optimal actions and counterfactual action outcomes |
| Channel conditions | Two-state burst erasure channel, imperfect outage forecasts, limited acknowledgment feedback |
| Primary metrics | Success rate, cumulative regret, failure probability, communication bits per successful task |
| Behavioral metrics | Autonomous survival duration, unnecessary stops, incorrect commitments, recovery time |
| Generalization metrics | Performance under unseen branch structures, sensor reliability and channel distributions |

A robot can receive a visually excellent scene reconstruction while lacking the single task-specific rule needed to act correctly. Pixel-level metrics cannot quantify this distinction.

### 7. AI/source-side scope check

The communication channel only controls availability and timing. The core work is learning compact policies, conditional latent programs, receiver-side reasoning and adaptive message selection.

Possible implementations include a discrete behavioral vocabulary, a generative action model conditioned on transmitted intent, or a small transformer selecting among learned conditional skills.

**Deeper scientific opportunity:** Determine when communication should transfer information about actions, goals or behavioral policies.

---

# Comparative assessment

These ratings are judgments about research potential and execution risk, pending literature review and pilot experiments.

| Criterion | D1 Documents | D2 Speech | D3 Video | D4 Embodied |
|---|---|---|---|---|
| Mechanistic originality potential | High | Very high | High | Very high |
| Channel-adaptation relevance | Medium | Medium | Very high | Very high |
| Clean mathematical starting point | Excellent | Excellent | Excellent | Excellent |
| Cost of first falsification | Very low | Low | Very low | Very low |
| Fit with generative AI expertise | Very high | High | Very high | High |
| Difficulty of realistic validation | Medium | High | Medium | High |
| Potential for a 1–2 year program | High | High | Very high | Very high |

## Recommended research priorities

### First choice — D3: Retrospective identity repair

The strongest balance of advisor alignment, existing researcher expertise and scientific tractability.

It provides a natural progression:

1. Establish how packet losses produce temporally correlated semantic errors.
2. Learn an object-centric generative video representation that explicitly maintains identity uncertainty.
3. Develop channel-adaptive retrospective repair under delayed feedback and finite latency.

The central question is particularly easy to explain:

> When one lost message corrupts the interpretation of many future frames, which information should the transmitter send next?

### Second choice — D4: Contingent behavior communication

The most ambitious option. It expands semantic communication into interactive intelligence while retaining a simple channel model.

Its distinguishing scientific variable is the value of information that the receiver will acquire **after** transmission. This creates a reason to communicate conditional knowledge that cannot be captured by ordinary action reconstruction alone.

### Third choice — D1: Generative verification budgets

The most immediately accessible option for a researcher experienced with VQGAN, diffusion, flow matching and autoregressive generation.

It also offers a relatively inexpensive route to discovering whether a proposed rate–compute–reliability relationship survives realistic generative errors.

### High-risk exploratory direction — D2: Pragmatic speech compression

The most conceptually distinctive candidate. Its main uncertainty concerns whether naturally occurring conversational alternatives possess sufficiently stable structure to exploit.

A small human-listening pilot should precede substantial model development.

---

## Unifying research direction

A possible overarching program is:

**Channel-adaptive semantic communication through the transmission of ambiguity-resolving information.**

Each candidate instantiates a different kind of unresolved ambiguity.

| Research direction | What the receiver cannot reliably infer | What the transmitter communicates |
|---|---|---|
| D1 | Which generated factual record is correct | Verification evidence |
| D2 | Which conversational belief should change | Contrastive meaning |
| D3 | Which trajectory belongs to which object | Historical identity evidence |
| D4 | Which future action depends on which observation | Conditional behavior |

A common mathematical starting point is the expected reduction in downstream decision loss obtained from a message \(m\):

\[
V(m)=
\mathbb E\!\left[
\ell(Y,\hat Y_{\mathrm{before}})
-
\ell(Y,\hat Y_{\mathrm{after}\ m})
\right].
\]

For a simple erasure channel with observable state \(h\), a first adaptive policy is

\[
m^\star(h)=
\arg\max_m
\left[
q(m\mid h)V(m)-\lambda R(m)
\right],
\]

where \(q(m\mid h)\) is delivery probability and \(R(m)\) is communication cost. More complex sequential interactions would require accounting for future decisions and observations.

The deeper research challenge is learning how to estimate \(V(m)\) from imperfect generative models and incomplete knowledge of receiver uncertainty.

**My recommendation is to pursue D3 as the primary channel-adaptive project, D1 as a parallel low-cost investigation, and D4 as the longer-term extension into interactive semantic communication.**