# Researcher C — Channel-Adaptive AI Decisions

I would pursue three distinct questions, each challenging a different assumption about channel adaptation.

| Question | What remains identical? | What changes? | Optimal AI decision |
|---|---|---|---|
| **1. Semantic co-survival** | Packet delivery rate and exact number of received packets | Which packets survive together | Semantic token ordering |
| **2. Contextual trust** | Average SNR and complete single-symbol noise distribution | Dependence between noise magnitudes | Generative prior weighting |
| **3. Selective feedback** | Forward erasures, reverse erasures and feedback budget | Dependence between receiver uncertainty and feedback delivery | Which semantic uncertainty to query |

The common scientific objective is to identify **which channel statistics are sufficient for an AI decision**, and establish when conventional average-reliability conditioning necessarily loses information.

All three proposals below are first-principles research hypotheses with analytically constructed examples. The numerical examples are theoretical predictions, not experimental results.

---

# 1. Should complementary semantic tokens survive together or separately? — L2

### 1. Equal-mean-reliability scenario and decision structure

Consider four equal-length semantic packets transmitted in a \(2\times2\) logical arrangement.

The channel delivers exactly two packets per transmission.

| Channel structure | Probability of receiving a complete row | Probability of receiving a complete column |
|---|---:|---:|
| Channel A | 0.9 | 0.1 |
| Channel B | 0.1 | 0.9 |

Within either orientation, the surviving row or column is selected uniformly.

Both channels have:

- Exactly 50% packet erasure rate.
- Exactly two surviving packets per realization.
- Identical marginal reliability for every packet.
- Identical entropy of the erasure-pattern distribution.

Only the **joint survival structure** differs.

| Decision element | Specification |
|---|---|
| Sender observes | Source tokens, their semantic relationships and the channel's long-term survival distribution |
| Receiver observes | Surviving tokens and their exact positions |
| Timing | Sender knows the distribution before serialization, but never the realized mask |
| AI decision | Place complementary tokens in positions likely to survive together, or distribute them across independently surviving groups |
| Wrong-decision cost | The receiver obtains individually useful evidence while losing the ability to establish relationships between objects |

For example, recognizing whether two objects have matching identities may require both corresponding tokens. Recovering the identity of either object independently may still leave the relational task unresolved.

**Research question:** Can the encoder predict which semantic relationships require joint survival and adapt token ordering to the channel's erasure geometry?

### 2. Competing mechanistic explanations

**H1 — Semantic complementarity**

The utility of receiving two tokens depends on their joint semantic information. Some pairs become substantially more valuable when received together.

A base token and its refinement, two observations needed for comparison, or two fragments of a structured document may exhibit this property.

**H2 — Spatial reconstruction geometry**

The apparent ordering benefit comes from the generative decoder's preference for particular missing-region geometries. Spatially dispersed observations may support better inpainting, regardless of the downstream semantic relationships.

These mechanisms can recommend opposite orderings.

### 3. Discriminating intervention and minimal math

**Single-variable intervention:** Change only the downstream relationship being evaluated.

Use the same images, tokens, channel realizations and decoder outputs. Alternate between evaluating horizontal relationships and vertical relationships.

Let four independent binary attributes be

\[
X_{11},X_{12},X_{21},X_{22}.
\]

For the horizontal task, predict

\[
Y_1=X_{11}\oplus X_{12},
\qquad
Y_2=X_{21}\oplus X_{22}.
\]

If both members of a pair survive, its relationship is recovered perfectly. Otherwise, the optimal error probability is \(1/2\).

Let \(q\) denote the probability of receiving a complete channel row.

For the natural serialization,

\[
R_{\mathrm{natural}}=1-\frac q2.
\]

For a transposed serialization,

\[
R_{\mathrm{transpose}}=1-\frac{1-q}{2}.
\]

Here, risk is the expected number of incorrect relationships out of two.

| Channel | Natural ordering | Transposed ordering | Optimal choice |
|---|---:|---:|---|
| \(q=0.9\) | 0.55 | 0.95 | Natural |
| \(q=0.1\) | 0.95 | 0.55 | Transposed |

The optimal ordering reverses despite identical packet reliability. Switching to vertical relationship labels reverses the preference again.

**Discriminating prediction**

- H1 predicts a task-dependent reversal.
- H2 predicts an orientation preference that persists when only relationship labels change.

A generalizable quantity is the pairwise semantic interaction

\[
\Delta_{ij}
=
U(\{i,j\})-U(\{i\})-U(\{j\})+U(\varnothing),
\]

where \(U\) measures task utility.

Positive interaction favors joint survival. Negative interaction favors spreading redundant evidence. The interesting AI research problem is estimating these interactions from source representations.

### 4. Cheapest counterexample or falsification probe

Replace relational labels with independent per-object classification labels and use additive classification loss.

Each ordering delivers exactly two independent attributes, so both achieve identical expected performance.

A stronger challenge is to permit the encoder to transmit the relationship labels directly. If this eliminates the advantage, the proposed ordering law is valuable primarily for reusable representations serving multiple downstream tasks.

This distinction should be tested early.

### 5. Ideal dataset, independent unit and evaluation

**Initial dataset**

Generate 40,000 independent four-region scenes containing:

- Four independently identifiable objects.
- Controlled attributes such as color, shape, identity and orientation.
- Horizontal, vertical and diagonal relationships.
- Background textures with controllable directional continuity.

Record object masks, attributes, relationship labels and clean images.

**Natural extension**

Multi-object scene comparison, document field consistency, paired medical observations in synthetic scenes, or multi-view object matching.

**Independent experimental unit**

One independently generated source scene. Repeated erasure masks on the same scene are paired measurements.

**Primary metrics**

- Relationship classification error.
- Joint attribute recovery probability.
- Task-conditioned ordering regret.
- Estimated semantic interaction versus measured interaction.
- Performance under unseen erasure-pattern distributions.

PSNR and LPIPS may reward plausible reconstruction of individual objects while overlooking an incorrect relationship between them.

### 6. AI/source-side scope check

The contribution is a learned model of semantic interactions combined with adaptive packet serialization.

A small permutation library, learned ranking network or structured token grouping policy is sufficient. The physical channel remains a four-packet erasure simulator.

**Scientific potential:** High. This question challenges the widespread assumption that each semantic token possesses a standalone importance score.

---

# 2. When should a generative decoder distrust apparently strong evidence? — L2

### 1. Equal-mean-reliability scenario and decision structure

Consider transmitted latent symbols

\[
Y_i=X_i+N_i.
\]

Each symbol experiences one of two noise regimes:

\[
N_i\mid S_i
\sim
\begin{cases}
\mathcal N(0,0.25^2), & S_i=L,\\
\mathcal N(0,2^2), & S_i=H,
\end{cases}
\]

with

\[
P(S_i=H)=0.1.
\]

Compare two channels.

- **Channel A — Independent impulsive noise.** Each latent independently selects its noise regime.
- **Channel B — Block-impulsive noise.** All latents in a block share one noise regime, with conditionally independent noise samples.

Both channels have exactly the same marginal noise distribution and variance:

\[
\mathbb E[N_i^2]
=
0.9(0.25^2)+0.1(2^2)
=
0.45625.
\]

At unit symbol power, both have the same average SNR of approximately 3.41 dB.

Even a perfect single-symbol noise histogram cannot distinguish them.

| Decision element | Specification |
|---|---|
| Sender observes | Source and long-term channel law |
| Receiver observes | Corrupted target latent and neighboring corrupted latents |
| Timing | The receiver knows the dependence structure before decoding and observes the block before choosing its reconstruction trajectory |
| Hidden information | The realized noise regime |
| AI decision | Trust the received target evidence, increase generative prior influence, or abstain |
| Wrong-decision cost | Suppression of a genuine rare attribute or hallucination of an unsupported rare attribute |

**Research question:** When does evidence elsewhere in a received latent block change whether the decoder should believe a particular semantic observation?

### 2. Competing mechanistic explanations

**H1 — Contextual reliability inference**

Neighboring observations reveal whether the entire block is experiencing an impulsive event. The decoder should dynamically adjust its confidence in the target observation.

**H2 — Marginal robust decoding**

The main benefit comes from learning the heavy-tailed single-symbol likelihood. A robust nonlinear decoder can suppress outliers using the target observation alone, making contextual channel adaptation largely unnecessary.

Both mechanisms can explain improvements over Gaussian-trained DeepJSCC.

### 3. Discriminating intervention and minimal math

**Single-variable intervention:** Change only the dependence between the target's noise regime and its neighbors' noise regimes.

Keep the clean source, target observation, channel marginal distribution and noise power fixed. Resample the neighboring noise regimes independently or condition them on the target regime.

Use a rare binary semantic attribute

\[
X\in\{-1,+1\},
\qquad
P(X=+1)=0.1.
\]

For a known Gaussian noise regime, the posterior log odds are

\[
\Lambda(y,\sigma)
=
\log\frac{0.1}{0.9}
+
\frac{2y}{\sigma^2}.
\]

The optimal equal-cost decision predicts the rare attribute when \(\Lambda>0\).

At exactly the same received value \(y=1\),

\[
\Lambda(1,0.25)\approx29.8,
\]

whereas

\[
\Lambda(1,2)\approx-1.70.
\]

The optimal semantic interpretation reverses.

With an unknown regime, let \(C\) contain the neighboring observations. The correct likelihood becomes

\[
p(y\mid x,C)
=
\sum_s p(y\mid x,s)P(s\mid C).
\]

For independent noise regimes, semantically independent neighbors provide no information about the target regime. For shared regimes, they can substantially change the posterior.

The central theoretical quantity is

\[
I(X;C\mid Y).
\]

Under logarithmic loss, this equals the expected improvement achievable by incorporating context.

**Discriminating prediction**

- H1 predicts increasing contextual benefit as noise-regime dependence increases.
- H2 predicts that a sufficiently accurate marginal-likelihood decoder captures most of the benefit across both channels.

The initial experiment should use independent semantic attributes so that contextual improvements cannot be attributed to ordinary scene understanding.

### 4. Cheapest counterexample or falsification probe

Implement the exact marginal Bayesian decoder for the Gaussian mixture.

If contextual adaptation fails to outperform this decoder even when the noise states are shared, the proposed mechanism is weak for that source distribution.

Additional informative failure cases include:

- Both noise regimes have nearly equal variance.
- Blocks contain too few observations to identify the regime.
- Semantic decisions are sufficiently easy that posterior changes rarely cross a decision threshold.

Context can improve probability calibration without changing classification decisions. Both outcomes should be measured separately.

### 5. Ideal dataset, independent unit and evaluation

**Initial dataset**

Generate 100,000 independent latent blocks, each containing:

- One target binary attribute with controllable prevalence.
- 8–64 independent nuisance attributes.
- Known transmitted symbols.
- Ground-truth noise regimes and realizations.

The receiver should never receive the ground-truth regimes as input, except in an oracle baseline.

**Visual extension**

Generate scenes with controlled rare attributes, such as:

- An unusual symbol on a sign.
- A small defect on an otherwise normal product.
- A missing component in a structured assembly.
- An unexpected object in a familiar scene.

Record exact attribute identity, location, source prevalence and clean image.

**Independent experimental unit**

One independently sampled source block or scene. When multiple blocks originate from the same scene, statistical uncertainty should also be evaluated at scene level.

**Primary metrics**

- Rare-attribute precision and recall.
- False semantic insertion and deletion rates.
- Negative log likelihood and calibration error.
- Selective risk versus coverage.
- Performance gap to an oracle regime-aware decoder.
- Semantic consistency across generative samples.

PSNR and LPIPS can remain favorable when a generative model removes a tiny, improbable but genuine attribute. They also provide little information about whether the decoder's confidence is justified.

### 6. AI/source-side scope check

The AI contribution is a **context-dependent evidence-weighting law** for generative reconstruction.

Potential implementations include:

- Spatially varying diffusion guidance.
- Flow-matching trajectories conditioned on posterior uncertainty.
- Adaptive VQ token replacement.
- Confidence-dependent VAR resampling.
- Selective reconstruction or abstention.

There is no need for pilot design or specialized physical channel estimation. Ordinary source-bearing symbols provide the context, and the research target is the resulting semantic decision.

**Scientific potential:** Very high. This connects channel adaptation with generative hallucination, Bayesian evidence weighting and trustworthy reconstruction.

---

# 3. Which question should a receiver answer when feedback itself is unreliable? — L2

### 1. Equal-mean-reliability scenario and decision structure

Consider a two-round semantic communication system.

The initial transmission conveys two semantic groups, \(A\) and \(B\). Each group has two possible details requiring refinement.

For each group, exactly one of its two detail packets is erased. The receiver therefore knows two binary refinement requirements:

\[
D_A,D_B\in\{0,1\}.
\]

Assume they are independent and uniformly distributed.

The sender can request one feedback bit specifying which detail is needed in one group. It then transmits one refinement for each group, guessing any unresolved choice.

The reverse channel either delivers the feedback bit or erases it.

Consider two channel structures.

| Reverse delivery probability | Channel A | Channel B |
|---|---:|---:|
| Depends on | \(D_A\) | \(D_B\) |
| If relevant requirement is 0 | 0.9 | 0.9 |
| If relevant requirement is 1 | 0.1 | 0.1 |

Both channels have:

- Identical forward erasure distributions.
- Exactly 50% average reverse-channel erasure rate.
- One feedback bit.
- Identical refinement budgets.
- An identical, reliable final transmission.

The difference is which component of the initial erasure pattern predicts feedback delivery. This can arise from shared forward/reverse channel states with different temporal associations.

| Decision element | Specification |
|---|---|
| Sender observes | Source, long-term joint channel law and eventual feedback delivery or silence |
| Receiver observes | Its realized initial erasure mask and requested query |
| Timing | Query type is established before feedback transmission. The sender selects final refinements after observing the feedback outcome |
| AI decision | Ask about uncertainty in group A or group B, and choose refinements when feedback is missing |
| Wrong-decision cost | The delivered feedback redundantly describes a relatively predictable requirement, leaving a more uncertain requirement unresolved |

**Research question:** Should a semantic feedback system query the most uncertain source feature, or the feature expected to remain most uncertain conditional on feedback successfully arriving?

### 2. Competing mechanistic explanations

**H1 — Conditional value of feedback**

A query is valuable when its answer resolves uncertainty in the subset of situations where the feedback channel succeeds.

The optimal query may concern a different semantic component from the one most strongly associated with channel failure.

**H2 — Informative silence**

The main adaptation benefit comes from exploiting missing feedback as implicit information about receiver state. Once the sender has a good fallback policy for silence, changing the query itself may contribute little.

Both mechanisms exploit forward/reverse dependence, but operate at different stages.

### 3. Discriminating intervention and minimal math

Let \(F=1\) denote successful feedback delivery.

Under Channel A,

\[
P(D_A=0\mid F=1)=0.9,
\]

while

\[
P(D_B=0\mid F=1)=0.5.
\]

Therefore, conditional on successful feedback, group A already has a low prediction error of 0.1. Group B has prediction error 0.5.

Asking about B resolves more uncertainty.

Under Channel B, the situation reverses.

Using the expected number of incorrectly selected refinements as the loss, the optimal fallback following silence has error

\[
0.1+0.5=0.6
\]

under either channel.

The complete expected risks are:

| Query | Channel A | Channel B |
|---|---:|---:|
| Ask about A | 0.55 | **0.35** |
| Ask about B | **0.35** | 0.55 |

The wrong query produces approximately 57% more refinement errors relative to the optimal query.

The relevant query criterion is

\[
V(q)=P(F=1)
\left[
R^\star(D\mid F=1)
-
R^\star(D\mid F=1,Q_q)
\right],
\]

where \(R^\star\) denotes minimum expected downstream loss and \(Q_q\) is the received answer.

This expression assumes that the query selection does not change feedback delivery probability or the silent-event information.

**Single-variable intervention:** Freeze the sender's behavior following feedback erasure to an identical, channel-independent fallback policy.

- H1 predicts that the query preference reversal and the 0.20 risk difference persist.
- H2 predicts that most of the measured adaptation advantage disappears.

This isolates query selection from exploitation of informative silence.

### 4. Cheapest counterexample or falsification probe

Make feedback delivery independent of both receiver requirements while maintaining the 50% reverse erasure rate.

Both queries then achieve identical expected performance.

A more demanding baseline is a learned, channel-independent one-bit summary of the entire receiver state. For the four-state example, all deterministic one-bit mappings can be enumerated exactly.

If a single feedback representation performs nearly optimally across both channel structures, the case for adaptive query selection becomes substantially weaker.

### 5. Ideal dataset, independent unit and evaluation

**Initial dataset**

Generate independent source examples containing four equally important semantic details arranged into two groups.

One concrete construction is a synthetic document with:

- Two records.
- Two independently sampled fields per record.
- A coarse representation identifying each record.
- Four detailed field packets.
- Exactly one missing field per record.

Ground truth includes every field value, the actual missing fields, feedback success and the semantic gain from each candidate refinement.

**Multimodal extension**

Use synchronized image and text descriptions with independently controllable ambiguities, or audio and visual observations containing complementary event details.

The receiver can report which visual region, textual ambiguity or audio event requires additional information.

**Independent experimental unit**

One independently sampled document or multimodal episode, including its complete communication exchange.

**Primary metrics**

- Correct refinement selection rate.
- Final field-level accuracy.
- Downstream semantic utility per feedback bit.
- Conditional value of delivered feedback.
- Risk following feedback silence.
- Regret relative to an oracle receiver-state-aware sender.

PSNR and LPIPS cannot establish whether feedback was spent on the correct uncertainty. A visually polished document containing one incorrect identifier may be completely unusable.

### 6. AI/source-side scope check

The research contribution is a semantic feedback policy that learns which uncertainty is worth communicating under a limited interaction budget.

The initial four-state problem admits exact enumeration. Larger versions can use a small query classifier, learned uncertainty representation or discrete feedback codebook.

The communication simulator needs only missing packets and a binary feedback-erasure indicator.

**Scientific potential:** High, particularly for interactive semantic communication. The central challenge is translating the clean decision-theoretic example into realistic receiver uncertainties produced by neural decoders.

---

# Cross-scenario scientific synthesis

The three scenarios expose different mathematical reasons why average channel reliability can be insufficient.

| Scientific property | Q1. Semantic co-survival | Q2. Contextual trust | Q3. Selective feedback |
|---|---|---|---|
| Missing channel information | Joint packet survival | Noise-state dependence | Forward/reverse dependence |
| Relevant source property | Semantic complementarity | Prior probability and uncertainty | Residual refinement value |
| Adaptation location | Encoder | Decoder | Interactive policy |
| Fundamental mathematical concept | Non-additive utility | Conditional information | Value of information |
| AI implementation | Token grouping and ordering | Generative conditioning | Learned query selection |
| Simplest exact model | Four packets | Binary Gaussian mixture | Four receiver states |
| Main failure mode | Broken semantic relationships | Hallucination or deletion | Wasted interaction budget |

## A shared theoretical foundation

Let \(\theta\) represent channel structure, \(\mu(\theta)\) represent average reliability, and \(a\) represent an AI decision.

Define the optimal structure-aware risk as

\[
R^\star(\theta)=\min_a R(a,\theta).
\]

For a family of channels sharing the same average reliability, the value of knowing channel structure is

\[
\boxed{
\mathcal V
=
\min_a\mathbb E_\theta[R(a,\theta)]
-
\mathbb E_\theta\left[\min_a R(a,\theta)\right]
}
\]

with

\[
\mathcal V\geq0.
\]

For a fair comparison, \(a\) can represent an entire decision policy using all observations available at its decision time. The additional information available to the structure-aware policy must be explicitly identified.

The important experimental target is a materially positive \(\mathcal V\).

This formulation also clarifies when average channel reliability is sufficient. If the same policy minimizes risk throughout the equal-mean channel family, structural adaptation has no additional decision value.

## Recommended research priority

| Rank | Direction | Main reason | Main research risk |
|---|---|---|---|
| **1** | Contextual trust | Strong alignment with diffusion, flow matching, generative semantic communication and semantic reliability | A sufficiently capable universal decoder may infer channel structure implicitly |
| **2** | Semantic co-survival | Cleanest analytical foundation and easiest controlled experiments | Flexible source recoding may eliminate ordering benefits |
| **3** | Selective feedback | Distinct interactive research direction with exact decision-theoretic foundations | Benefits may depend heavily on the realism of forward/reverse dependence |

### My recommendation for a 1–2 year program

I would organize the program around the following overarching question:

> **Which statistical properties of a communication channel determine how an AI system should organize, trust and request semantic evidence?**

Begin with **Q1** to establish a rigorous, inexpensive demonstration of decision reversal under identical reliability. Develop **Q2** as the principal research direction, where the researcher's generative-model expertise provides the greatest opportunity for depth. Retain **Q3** as a possible expansion into interactive communication.

The strongest contribution across these directions would be a set of experimentally validated conditions identifying **when channel structure changes the optimal AI decision, why it changes, and when adaptation provides no benefit**.