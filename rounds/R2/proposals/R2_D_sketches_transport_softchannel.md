# R2-D — Three cross-domain research proposals

I would prioritize **a channel-dependent reversal of the optimal generative decoding policy**, followed by two independent research directions imported from randomized streaming algorithms and causal representation learning.

| Priority | Research question | Imported mechanism | Layer | Main scientific opportunity |
|---|---|---|---|---|
| **1** | When should a generative receiver prefer hard erasures over soft evidence at equal capacity? | Statistical experiments, posterior geometry | L2 | An analytically tractable reversal of the factual–perceptual frontier |
| **2** | Can a transmitter help verify generative repairs that it cannot predict? | Streaming inner-product sketches, adaptive data analysis | L2 | A communication law for receiver-generated hypotheses |
| **3** | Which information must survive compression to preserve relationships between counterfactual images? | Causal coupling, potential outcomes, representation learning | L1 | A fundamental separation between single-image realism and counterfactual fidelity |

The first proposal extends R1-P1 directly. The other two originate from independent mechanisms.

All three are first-principles proposals. The toy results below are analytical derivations. The proposed neural-model effects and research novelty remain to be established experimentally and through subsequent literature review.

---

# Proposal 1 — The posterior-interface phase transition

## 1. Title, imported mechanism and layer

**When Should Generative Receivers Forget Their Soft Evidence? A Capacity-Matched Phase Transition in Factual–Perceptual Decoding**

- **Imported mechanism:** Blackwell comparison of statistical experiments, constrained Bayesian decision theory, posterior quantile allocation.
- **Layer:** L2.
- **Direct connection to R1-P1:** Yes. This is the only proposal that builds directly upon it.

### Three-minute pitch

A receiver can expose channel information to its generative decoder through two fundamentally different interfaces.

- A hard interface provides some perfectly reliable facts and completely erases the rest.
- A soft interface provides uncertain evidence about many facts.

Which interface produces more factually accurate realistic images?

Surprisingly, even at identical channel capacity and transmission rate, **the answer can reverse with the prevalence of the fact being reconstructed and the strength of the perceptual constraint**.

This suggests that a generative codec should select its evidence interface according to source semantics, channel conditions and perceptual requirements.

---

## 2. Core phenomenon and counterintuitive prediction

R1-P1 discovered that the room for improving posterior sampling depends on the geometry of the posterior distribution.

The next question is more consequential:

> Does that geometry determine which communication interface should be selected in the first place?

The distinction matters because a larger improvement over posterior sampling does not necessarily imply a superior absolute factual–perceptual frontier.

I predict three regimes.

| Regime | Predicted preferred interface | Reason |
|---|---|---|
| Rare facts, stringent realism | Hard erasure | Perfect observations supply highly reliable positive examples |
| Moderately frequent facts, stringent realism | Soft evidence | Graded uncertainty permits efficient redistribution of generated positives |
| Moderately frequent facts, relaxed realism | Potential reversal to hard erasure | The receiver can safely abandon uncertain positive cases |

The third regime produces an especially interesting result. **Changing the perceptual tolerance alone can reverse the preferred channel interface while holding the source and physical information budget fixed.**

### L2 observability table

| Stage | Transmitter observes | Receiver observes | AI decision | Cost of wrong decision |
|---|---|---|---|---|
| Before transmission | Source \(X\), shared context \(C\), known channel law | Shared context \(C\), known channel law | Select a permitted interface or codec mode using shared context | An inferior posterior experiment for the current source distribution |
| Transmission | Encoded factual or latent symbols | Erasure indicators or noisy observations with reliability flags | Construct a calibrated posterior over source facts | Overconfidence or unnecessary uncertainty |
| Generative inference | No subsequent receiver realization | Posterior, context, perceptual tolerance | Decide which uncertain facts to instantiate in the generated image | Hallucinated facts, omissions, or distributional mismatch |
| Evaluation | Ground truth available offline | Generated image and measured channel outcome | Estimate policy performance by context and channel state | Incorrect policy selection on future blocks |

The interface decision must precede the observation it selects. Any mode choice unavailable from shared context must be explicitly signaled and charged.

No transmitter knowledge of instantaneous receiver noise is assumed.

---

## 3. Two competing mechanistic explanations

### H1 — Posterior geometry governs the frontier

The shape of the posterior distribution interacts with the decoder's requirement to reproduce the correct factual distribution.

The optimal interface therefore changes with:

- conditional fact prevalence;
- perceptual tolerance;
- posterior reliability distribution;
- the number of correlated facts jointly reconstructed.

Capacity alone cannot predict the preferred interface.

### H2 — The apparent effect is ordinary reliability or decoder miscalibration

The observed gain comes from differences in effective source information, inferior threshold selection, or a poorly calibrated generative model.

Once the experiment matches source-specific information and independently optimizes the decoder for each interface, conventional coding and posterior inference explain the result.

**The discriminating observation is an ordering reversal of the optimized frontiers**, rather than an improvement over one particular sampling rule.

---

## 4. Discriminating intervention and minimal math

### 4.1 A capacity-matched experiment

Let the factual variable satisfy

\[
F\sim\mathrm{Bernoulli}(p),
\qquad p\leq \frac12.
\]

Let \(Z\) denote the receiver's channel observation and define

\[
\eta(Z)=P(F=1\mid Z).
\]

The generative receiver outputs a positive fact with probability \(q(Z)\).

Consider the factual distortion

\[
D(q)=\mathbb E[\eta+q-2\eta q]
\]

under the perceptual constraint

\[
|\mathbb E[q]-p|\leq\delta.
\]

Here \(\delta=0\) corresponds to exact factual prevalence matching. For a binary factual variable, the constraint is precisely a total-variation constraint on its marginal distribution.

The optimal policy allocates positive outputs to the largest posterior probabilities first.

Compare two binary-input channel experiments, both using one channel use per fact.

**Hard interface**

A binary erasure channel with erasure probability \(\epsilon\).

**Soft interface**

A reliability-tagged binary observation. With equal probability, the receiver experiences crossover probability

\[
e_1=0.05,\qquad e_2=0.15,
\]

and observes which reliability state occurred.

Its capacity is

\[
C_S=
1-\frac{h_2(0.05)+h_2(0.15)}2.
\]

Choose

\[
\epsilon=
\frac{h_2(0.05)+h_2(0.15)}2
\approx0.44812.
\]

Thus

\[
C_H=C_S\approx0.55188
\]

bits per channel use.

The soft channel has genuinely different posterior reliability levels. This avoids treating a single fixed crossover probability as a complete model of soft information.

### 4.2 Prediction A — A source-prevalence crossover

Under exact realism, the hard interface achieves

\[
D_H^*(p,0)=2\epsilon p(1-p).
\]

For the soft channel, define

\[
M_i=e_i+(1-2e_i)p.
\]

When the most reliable positive-observation group contains less mass than the required output prevalence, the optimal allocation uses all of this group and part of the second group.

In this regime,

\[
D_S^*(p,0)
=
2p(1-p)\frac{0.10}{0.15+0.70p}.
\]

The two frontiers intersect at

\[
p^*
=
\frac{0.10/\epsilon-0.15}{0.70}
\approx 0.1045.
\]

For this particular pair of channels, the hard interface wins for sufficiently rare facts, and the soft interface wins for more frequent facts.

| Fact prevalence \(p\) | Hard factual error | Soft factual error | Winner |
|---:|---:|---:|---|
| 0.02 | 0.0176 | 0.0288 | Hard |
| 0.10 | 0.0807 | 0.0818 | Hard |
| 0.20 | 0.1434 | 0.1103 | Soft |
| 0.50 | 0.2241 | 0.1000 | Soft |

The first row uses the corresponding highest-posterior-only allocation.

This result already goes beyond the R1-P1 improvement ratio. It compares **absolute optimal errors**.

### 4.3 Prediction B — A perceptual-tolerance crossover

Now fix \(p=0.20\).

The hard interface has frontier

\[
D_H^*(0.2,\delta)
=
0.14340-0.6\min(\delta,0.08962).
\]

The soft interface has frontier

\[
D_S^*(0.2,\delta)
=
0.11034-0.17241\min(\delta,0.09).
\]

Consequently,

\[
\boxed{\delta^*\approx0.0773}
\]

is the perceptual-tolerance crossover.

| Allowed prevalence deviation | Hard error | Soft error | Preferred interface |
|---:|---:|---:|---|
| 0 | 0.1434 | 0.1103 | Soft |
| 0.04 | 0.1194 | 0.1034 | Soft |
| 0.08 | 0.0954 | 0.0966 | Hard |
| 0.10 | 0.0896 | 0.1000 | Hard |

**The same source, channel-use budget and capacity produce opposite interface preferences at different perceptual tolerances.**

This is the central theoretical seed I would investigate.

### 4.4 Essential fairness controls

There is an important distinction between capacity-matched experiments and receiver processing on an identical physical observation.

If a receiver possesses the complete soft observation and can reproduce the hard interface through deterministic processing, an optimal soft receiver can always emulate the hard receiver. A strict fundamental advantage for discarding information is then impossible.

Therefore, the research must distinguish three experiments.

| Experiment | Scientific purpose |
|---|---|
| Equal-capacity, equal-use channel experiments | Establish whether capacity alone determines the generative frontier |
| Equal \(I(F;Z\mid C)\) experiments | Remove differences in source-specific delivered information |
| Identical raw physical observation | Determine whether hard processing helps a constrained neural decoder through calibration, computation or robustness |

A useful physical implementation would compare transmission modes or separately budgeted receiver representations, such as packet protection versus graded-confidence latent transmission.

It must account for reliability metadata, interface bandwidth and any extra channel uses.

### 4.5 Confronting direct coding, MDS and forward FEC

The binary example admits a particularly clean control. With one binary fact and one binary channel input, informative deterministic encoders reduce to the identity or its complement. Constant encoders convey no factual information.

For larger sources, the mandatory competitors are:

- equal-bit direct factual coding;
- optimized unequal error protection;
- MDS protection over erasure channels;
- short-block forward FEC with soft decoding;
- posterior sampling and calibrated MAP;
- independently optimized constrained generative decoding for every channel.

The multi-symbol experiment should sweep block length.

If strong channel coding removes the crossover at realistic latency, the result becomes a finite-blocklength interface phenomenon. That limitation would still be scientifically meaningful, provided the surviving operating regime is substantial.

---

## 5. Cheapest counterexample and falsification probe

### Dataset

**CelebA-HQ**, initially using visible eyeglasses as the binary fact.

### Frozen models

- Stable Diffusion or SDXL inpainting.
- A frozen attribute classifier.
- Independent human verification on a small stratified subset.

### Experiment

1. Mask the eye region while preserving a common contextual observation.
2. Construct context-matched evaluation strata with different eyeglasses prevalence.
3. Transmit the binary fact through the capacity-matched interfaces.
4. Compute exact or empirically calibrated posterior probabilities.
5. Use the optimal stochastic allocation to condition the same frozen inpainting model.
6. Measure the factual attribute of the rendered output.
7. Sweep \(\delta\), prevalence and channel reliability.

Estimate the generator's factual confusion matrix separately. A prompt requesting eyeglasses cannot automatically be counted as successful generation.

### Immediate falsifiers

- The crossover disappears after matching conditional mutual information.
- The crossover disappears under independently optimized decoding.
- It exists only under global prevalence matching and collapses after conditioning on meaningful visual context.
- Joint realism constraints over correlated attributes eliminate the practical advantage.
- Short-block FEC dominates the useful operating region.

The last two checks directly incorporate the R1 falsification lessons.

---

## 6. Ideal dataset, independent unit and metrics

| Component | Recommendation |
|---|---|
| Ideal dataset | Controlled multi-attribute photographic dataset with repeated or matched contexts, supplemented by CUB-200-2011 and CelebA-HQ |
| Independent unit | Person, object identity or independently sampled scene |
| Primary metric | Minimum factual error at fixed conditional perceptual tolerance |
| Secondary metrics | Conditional log-loss, Brier score, false insertion and omission rates, joint attribute divergence |
| Communication metrics | Channel uses, information rate, source-specific mutual information, feedback and metadata cost |
| Generative metrics | Human factual judgments, conditional distribution fidelity, contextual consistency |
| Main scientific output | Empirical phase diagram over prevalence, reliability, block length and perceptual tolerance |

Repeated channel realizations and generation seeds should be nested within the independent source unit.

---

## 7. AI/source-side scope check

The primary work involves:

- conditional posterior estimation;
- neural generative decoder conditioning;
- factual calibration;
- stochastic latent generation;
- source-dependent interface selection.

The channel can remain a binary erasure channel, reliability-tagged binary channel or scalar AWGN model.

**Scope verdict: Excellent fit.**

**Research risk:** The capacity-matched theoretical effect is clean. Its survival under realistic joint perceptual constraints and strong short-block coding is the main uncertainty.

---

# Proposal 2 — Sketch-certified generative repair

## 1. Title, imported mechanism and layer

**Can a Transmitter Verify a Generative Repair It Has Never Seen? Streaming Sketches for Receiver-Side Semantic Correction**

- **Imported mechanism:** Alon–Matias–Szegedy-style inner-product estimation, CountSketch, independent validation sketches and adaptive data analysis.
- **Layer:** L2.
- **Relationship to R1-P1:** Independent.

### Three-minute pitch

Suppose the receiver has reconstructed a video frame using previous frames and a generative model.

It suspects that a small region is wrong and proposes a repair.

The transmitter knows the original frame. However, it does not know:

- which earlier packets reached the receiver;
- the receiver's reconstructed reference frame;
- which hallucination the generator produced;
- which candidate repair the receiver will propose.

Can the transmitter send a small, general-purpose mathematical summary that lets the receiver determine whether its own proposed correction moves toward the truth?

Streaming algorithms suggest a mechanism for doing exactly this.

The scientific question concerns **how much communication is necessary to validate an adaptively generated correction**.

---

## 2. Core phenomenon and counterintuitive prediction

### Imported insight

Streaming algorithms allow a compact randomized summary of a large vector to preserve quantities needed by future queries.

For generative communication, the future query is particularly interesting.

It is created by the receiver after the channel has already realized its noise or erasures.

A sketch of source features may allow the receiver to assess its own proposed edits without reconstructing all missing source features.

### Counterintuitive prediction

**A stronger generative model that proposes more candidate repairs can become less factually reliable at a fixed verification rate.**

The reason is selection bias.

If the receiver evaluates hundreds of generated repairs using the same noisy compact sketch, it may select a repair that happens to agree with sketch noise.

The generator can effectively overfit the transmitted evidence.

This predicts a new interaction among:

- channel quality;
- verification bits;
- number of generative samples;
- candidate diversity;
- decoder adaptivity.

The required verification budget should depend on the complexity of the receiver's candidate family.

### L2 observability table

| Stage | Transmitter observes | Receiver observes | AI decision | Cost of wrong decision |
|---|---|---|---|---|
| Source acquisition | Current source \(X\), shared feature encoder and sketch seeds | Private reconstructed reference, previously received data | Transmitter computes a source sketch | Poorly chosen sketch loses factual sensitivity |
| Channel realization | No receiver-specific outage history required | Surviving base packets and sketch rows | Construct an initial reconstruction | Missing regions or corrupted details |
| Candidate generation | Does not observe candidate repairs | Initial reconstruction, private reference, generator outputs | Generate candidate local corrections | Hallucinated objects, identities, textures or text |
| Candidate verification | No additional observation | Received sketches, proposed edits, received-row count | Accept, reject or defer a repair | False acceptance introduces factual errors, false rejection loses valid improvements |
| Final synthesis | No feedback required | Accepted repairs and uncertainty estimates | Select generation strength or retain conservative reconstruction | Unnecessary distortion or perceptual degradation |

A particularly attractive setting is predictive video communication with receiver-specific reference drift. The sender cannot cheaply reproduce every possible decoder state.

---

## 3. Two competing mechanistic explanations

### H1 — Future-query verification has a distinct communication advantage

The receiver's generative model supplies a small family of plausible repairs.

A compact sketch enables accurate evaluation of that family at a lower communication cost than explicitly specifying the correct high-dimensional features.

Performance depends principally on the effective candidate complexity and edit margin.

### H2 — The sketch is an inefficient form of conventional source redundancy

Any observed gain is explained by extra source information.

Equal-bit direct residual coding, protected semantic tokens, random projections, learned Wyner–Ziv coding or forward FEC deliver the same or better performance.

The apparent candidate-selection phenomenon disappears when the receiver uses all available evidence through a properly trained posterior model.

The experiment should allow H2 to win.

---

## 4. Discriminating intervention and minimal math

### 4.1 Turn factual repair into an inner-product query

Let

\[
x=\phi(X)\in\mathbb R^d
\]

be the original source's frozen feature representation.

Let

\[
b=\phi(\hat X_0)
\]

be the receiver's initial reconstruction.

A generated candidate proposes the feature-space correction

\[
e=\phi(\hat X_{\text{candidate}})-b.
\]

The true improvement in squared feature distortion is

\[
\begin{aligned}
\Delta(e)
&=\|x-b\|^2-\|x-b-e\|^2\\
&=2\langle x-b,e\rangle-\|e\|^2.
\end{aligned}
\]

The receiver already knows \(b\) and \(e\).

The unknown quantity is the inner product between the source residual and its proposed edit.

Suppose the transmitter sends randomized measurements

\[
s_j=\langle a_j,x\rangle,
\]

where each \(a_j\) is a shared random sign vector.

The receiver computes

\[
\widehat{\Delta}(e)
=
\frac{2}{m}
\sum_{j=1}^{m}
\left(s_j-\langle a_j,b\rangle\right)
\langle a_j,e\rangle
-\|e\|^2.
\]

For a fixed edit independent of these measurements,

\[
\mathbb E[\widehat{\Delta}(e)]=\Delta(e).
\]

Writing \(r=x-b\), the unquantized estimator satisfies

\[
\operatorname{Var}[\widehat{\Delta}(e)]
\leq
\frac{8}{m}\|r\|^2\|e\|^2.
\]

This immediately predicts a difficulty.

A small, localized correction may be difficult to verify when unrelated residual errors elsewhere in the image dominate the residual energy.

That motivates CountSketch-style feature grouping, robust estimation and multiscale sketches.

The sender remains ignorant of the actual correction at encoding time.

### 4.2 A candidate-complexity law

Define the normalized edit margin

\[
\gamma(e)=
\frac{|\Delta(e)|}{2\|r\|\|e\|}.
\]

For a finite family of \(K\) fixed candidate corrections, robust independent sketch estimators suggest a sufficient measurement scaling of the form

\[
m=
O\left(
\frac{\log(K/\alpha)}{\gamma_{\min}^2}
\right)
\]

to classify all edit signs correctly with probability at least \(1-\alpha\), under the usual independence and bounded-error assumptions.

This is an upper-bound target for the measurement count. It is not yet a universal rate theorem.

A real codec pays

\[
B=m\,b_s+B_{\text{metadata}}
\]

bits, where \(b_s\) accounts for finite-precision sketch quantization.

Quantization noise, clipping, lost rows and synchronization must appear in the experimental budget.

### 4.3 The genuinely surprising part — adaptive candidate overfitting

Consider a source residual

\[
r=R\,u_0
\]

and \(K\) proposed corrections

\[
e_j=a\,u_j,\qquad j=1,\ldots,K,
\]

where the \(u_j\) are distinct coordinate directions orthogonal to \(u_0\).

All proposed edits are harmful:

\[
\Delta(e_j)=-a^2.
\]

Yet the estimated improvements fluctuate because the random sketch creates spurious inner products.

For independent random sign rows, the probability that at least one candidate falsely appears beneficial is

\[
P_{\mathrm{false}}
=
1-(1-\pi_m)^K,
\]

where

\[
\pi_m=
P\left(
\frac1m\sum_{\ell=1}^m \sigma_\ell
>
\frac{a}{2R}
\right)
\]

and the \(\sigma_\ell\) are independent random signs.

Thus a receiver can become increasingly confident in a harmful correction as it generates more candidates.

A more powerful generator may require more verification information to safely realize its apparent improvements.

### 4.4 The intervention

Compare four policies using identical transmitted sketch budgets.

| Policy | Mechanism |
|---|---|
| Reuse | Generate and choose candidates using all received sketches |
| Multiplicity-aware reuse | Use all sketches with a candidate-count-adjusted acceptance threshold |
| Independent verification | Use one subset for candidate selection and a held-out subset to validate the selected correction |
| Conservative fallback | Accept edits only when estimated improvement exceeds a reliability-dependent margin |

The receiver knows its surviving sketch count \(m_{\rm rx}\).

It can adapt its generation budget according to a rule of the approximate form

\[
\log K_{\max}
\propto
m_{\rm rx}\gamma^2.
\]

This is an actual channel-dependent AI decision. Poor channel conditions may justify reducing sample search, restricting edit complexity or abstaining from uncertain corrections.

A held-out sketch is not guaranteed to dominate multiplicity-aware reuse. The comparison between those policies is part of the research.

### 4.5 Confronting direct coding, MDS and forward FEC

The strongest baseline suite should include:

1. All redundant bits allocated to forward FEC.
2. MDS-protected base-layer packets.
3. Direct quantized feature refinement.
4. Learned residual coding.
5. Equal-bit random linear measurements with a conventional reconstruction decoder.
6. Decoder-side-information compression, including syndrome-based alternatives.
7. Generative posterior inference using all received measurements.

The strongest negative control is a synchronized receiver whose reconstruction the transmitter can reproduce exactly.

In that case, the transmitter may directly encode the important residuals. The sketch's principal motivation weakens considerably.

The mechanism earns its place only if it demonstrates a measurable advantage when the receiver possesses **genuinely private, useful side information** or generates queries that the transmitter cannot cheaply anticipate.

---

## 5. Cheapest counterexample and falsification probe

### Dataset

**DAVIS** video sequences.

### Frozen models

- DINOv2 for spatial feature extraction.
- RAFT for reference-frame propagation.
- LaMa or a frozen diffusion inpainting model for repairs.

### Minimal experiment

1. Encode a current frame into spatial feature packets.
2. Independently erase selected packets.
3. Give the receiver a previously decoded frame unavailable in its exact reconstructed form to the current encoder.
4. Produce an initial reconstruction through reference propagation.
5. Generate \(K\in\{1,4,16,64\}\) candidate regional repairs.
6. Evaluate them using quantized randomized sketches.
7. Compare estimated improvements against actual source-feature improvement.
8. Repeat using an independent factual metric.

The first experiment can operate entirely on cached features and candidate images.

No generative model training is required.

### Immediate falsifiers

- Candidate overfitting exists only in synthetic orthogonal examples.
- Frozen generative candidates have insufficient diversity to exhibit the predicted effect.
- Increasing \(K\) always improves factual quality under calibrated inference.
- Quantization destroys the verification advantage.
- Direct refinement or forward FEC dominates at all useful rates.
- A simple learned confidence predictor matches sketch-based verification without additional transmitted bits.

Any of the last three would substantially weaken the communication proposal.

---

## 6. Ideal dataset, independent unit and metrics

| Component | Recommendation |
|---|---|
| Ideal dataset | DAVIS, KITTI-360 or BDD100K with object tracks and receiver-reference uncertainty |
| Independent unit | Video sequence or independently captured scene |
| Primary metric | True factual improvement per transmitted verification bit |
| Mechanistic metrics | False acceptance rate, false rejection rate, candidate-selection regret, sign-estimation accuracy |
| Generative metrics | Object disappearance, identity changes, temporal inconsistency, perceptual quality |
| Communication metrics | Total transmitted bits, received rows, packet-loss rate, latency |
| Main scientific output | Verification-rate scaling against candidate complexity, residual energy and channel reliability |

An especially important metric is the **selection regret**

\[
\mathcal R_K
=
\max_{e\in\mathcal E_K\cup\{0\}}\Delta(e)
-
\Delta(\hat e).
\]

Including the zero correction lets the model retain its initial reconstruction whenever all generated alternatives are harmful.

---

## 7. AI/source-side scope check

The main research involves:

- frozen and learned semantic feature representations;
- generative candidate search;
- uncertainty calibration;
- selective image repair;
- randomized feature measurements;
- channel-adaptive inference budgets.

The communication layer consists of ordinary packet erasures and finite-precision symbol transmission.

There is no need for sophisticated physical-layer design.

**Scope verdict: Very strong fit.**

**Research risk:** Random projections and distributed source coding already provide powerful competing explanations. The most defensible contribution would be the effect of adaptive generative search on the amount of reliable source evidence required.

---

# Proposal 3 — Counterfactual coupling compression

## 1. Title, imported mechanism and layer

**What Must a Generative Codec Remember About an Object to Preserve Its Behavior Under Future Interventions?**

- **Imported mechanism:** Causal potential outcomes, cross-world coupling, invariant prediction and sufficient representation learning.
- **Layer:** L1.
- **Relationship to R1-P1:** Independent.

### Three-minute pitch

Imagine compressing a photograph of an object.

A generative decoder can reproduce a plausible appearance and generate convincing images of the object under different lighting conditions.

However, the generated object might respond incorrectly to changes in illumination.

Its highlights may move in an impossible direction. Its shadows may imply a different geometry. Two generated views might each appear realistic while depicting incompatible underlying objects.

The research question is:

> Which source information is necessary to preserve the relationships among multiple future generated images?

A codec optimized for realistic individual images may discard precisely the information needed to preserve the behavior of the original object.

---

## 2. Core phenomenon and counterintuitive prediction

There are three different notions of preservation.

1. **Appearance preservation:** Does the reconstructed image resemble the observed source?
2. **Intervention-specific preservation:** Does each generated image look plausible under its requested action?
3. **Counterfactual coupling preservation:** Do different generated outcomes behave as outcomes of the same underlying source?

The third property is generally invisible to the first two objectives.

### Counterintuitive prediction

**Two compressed representations can achieve identical reconstruction quality, identical conditional generative distributions and identical individual-action log-loss, while differing dramatically in their ability to preserve relationships between future generated outcomes.**

An additional surprise concerns invariant representations.

Some of the most important information to preserve may describe how an object *changes* its appearance.

A representation trained to discard variation across lighting or viewpoint could inadvertently remove information about reflectance, geometry or response mechanisms.

The useful invariant may be the underlying response rule.

### Why L1 is appropriate

The unresolved question is what information deserves transmission.

It can be investigated with an ordinary noiseless bit budget before introducing channel adaptation.

A later extension could prioritize representations of source response under poor channel conditions, but that extension is unnecessary to establish the central discovery.

---

## 3. Two competing mechanistic explanations

### H1 — Counterfactual coupling requires a distinct source representation

The relationships between potential outcomes contain source-specific information absent from individual-image distortion objectives.

Paired intervention supervision should identify and preserve that information more efficiently.

### H2 — Ordinary source sufficiency explains the effect

Standard multi-view reconstruction, conventional geometry estimation, a sufficiently rich VAE or generic multi-task learning already preserve the required source information.

Any advantage from paired intervention training is explained by additional labels, training data, model capacity or a convenient evaluation metric.

The critical experiment must keep individual-action training distributions identical while varying only the availability of correct cross-action correspondences.

---

## 4. Discriminating intervention and minimal math

### 4.1 A one-bit coupling separation

Let the source be

\[
X=(U,V),
\]

with \(U,V\) independent fair binary variables.

Suppose a receiver may later request two interventions, \(a\) and \(b\).

Let \(N\) be an independent fair latent variable.

Consider two possible source mechanisms.

**Mechanism A**

\[
Y_a=N,\qquad Y_b=N\oplus U.
\]

**Mechanism B**

\[
Y_a=N,\qquad Y_b=N\oplus V.
\]

Here \(N\) represents a common unobserved nuisance shared between the two outcomes.

For both mechanisms, every individual-action conditional distribution is identical:

\[
P(Y_a=1\mid X)
=
P(Y_b=1\mid X)
=
\frac12.
\]

Even perfect single-action predictive modeling cannot distinguish the two mechanisms from unpaired intervention data.

However, their cross-action relationships differ:

\[
Y_a\oplus Y_b=
\begin{cases}
U,&\text{Mechanism A},\\
V,&\text{Mechanism B}.
\end{cases}
\]

Under a one-bit representation budget, the optimal transmitted fact depends entirely on the mechanism.

- Under Mechanism A, encode \(U\).
- Under Mechanism B, encode \(V\).

The receiver generates a shared random seed \(N'\) and constructs the corresponding output pair.

Both individual outputs have exactly correct conditional marginal distributions.

The correct code achieves zero relational error.

The wrong code gives relational error \(1/2\).

### 4.2 Why ordinary generative evaluation misses the failure

| Evaluation property | Correct one-bit code | Wrong one-bit code |
|---|---:|---:|
| Individual-action distribution matching | Exact | Exact |
| Individual-action conditional log-loss | 1 bit | 1 bit |
| Unconditional pair distribution | Exact | Exact |
| Expected source Hamming distortion under optimal reconstruction | 0.5 | 0.5 |
| Source-specific cross-action relational error | **0** | **0.5** |

This separation survives log-loss when the evaluation asks the appropriate relational question.

It does not rely on a fragile 0–1 classification effect.

### 4.3 A representation lower bound

Suppose an encoder must produce a representation \(M\) satisfying

\[
H(M)\leq1
\]

without knowing which mechanism governs future queries.

Then

\[
H(U,V\mid M)\geq1.
\]

Using conditional subadditivity,

\[
H(U\mid M)+H(V\mid M)\geq1.
\]

Consequently, even if the decoder is subsequently told which mechanism applies, its average optimal relational log-loss is at least

\[
\boxed{
\frac12
\left[
H(U\mid M)+H(V\mid M)
\right]\geq0.5\text{ bits}.
}
\]

A mechanism-aware one-bit encoder attains zero.

This gives a clean source-coding statement about the value of identifying the correct intervention coupling.

It also shows why an unrestricted universal representation can require additional rate.

### 4.4 A practical generative codec formulation

Let \(A\) denote a future action, such as illumination direction or camera viewpoint.

The encoder produces a quantized representation

\[
M=Q(E(X)).
\]

The decoder generates

\[
\hat Y_a=G(M,a,\xi),
\]

where the same latent seed \(\xi\) is shared across an intervention panel when appropriate.

Define a relational statistic

\[
T(Y_a,Y_b).
\]

Examples include:

- changes in relative shading between two surface regions;
- displacement of a specular highlight;
- visibility changes under rotation;
- relative motion of corresponding landmarks;
- identity-specific geometric relationships across views.

The representation objective can be written as

\[
\mathcal L
=
\mathcal L_{\mathrm{single}}
+
\lambda\mathcal L_{\mathrm{relation}}
+
\beta R(M).
\]

The important experimental manipulation is the construction of the training data.

### 4.5 The decisive pairing intervention

Construct two training conditions.

**Correctly paired interventions**

The decoder sees paired outcomes generated by the same underlying object and shared nuisance realization.

**Conditionally shuffled interventions**

Preserve the individual outcomes, action labels and source identities, while breaking their original shared-nuisance pairing.

Where the dataset permits repeated nuisance realizations within a source and action, this preserves the empirical individual-action distribution exactly.

A model trained using individual-action losses alone sees equivalent marginal information.

A model using relational supervision sees different information.

If compression performance diverges primarily on relational recovery while individual-action realism stays comparable, that supports H1.

### 4.6 Confronting equal-bit direct coding and standard generative decoding

The mandatory competitors are:

- direct coding of geometry, normals, depth or material descriptors;
- standard quantized VAE or VQ representations;
- reconstruction-optimized learned compression;
- multi-view predictive coding;
- shared-seed generative decoding;
- conventional invariant representation learning;
- direct coding of the chosen relational statistic itself.

The last baseline is particularly important.

If the future relationship is known in advance and can be encoded in a few bits, direct coding may be optimal.

The interesting regime contains a family of future queries selected after transmission, including held-out intervention pairs.

The learned representation must generalize across those queries.

MDS protection and forward FEC play no role in the primary noiseless experiment. In a subsequent channel experiment, every competing representation must receive the same opportunity to use protection.

---

## 5. Cheapest counterexample and falsification probe

### Dataset

**MIT Multi-Illumination Dataset**, supplemented if necessary by a controlled collection of repeated lighting configurations.

### Frozen models

- DINOv2 for feature extraction.
- A frozen depth or surface-normal estimator.
- A pretrained image autoencoder.
- A frozen relighting model for downstream evaluation, where compatible.

### Minimal experiment

1. Treat one reference illumination as the available source image.
2. Define future queries using pairs of alternative illumination conditions.
3. Extract relational targets such as the sign and magnitude of relative regional shading changes.
4. Train small equal-rate bottleneck models using frozen source features.
5. Compare reconstruction supervision, individual-light supervision and paired-response supervision.
6. Evaluate on held-out objects and unseen illumination pairs.
7. Introduce conditionally shuffled pair supervision wherever the capture structure supports the required control.

The first probe does not need a diffusion decoder. It asks whether frozen source features compressed to a small number of bits retain the information necessary to predict intervention relationships.

Only after establishing that separation should the experiment introduce full generative synthesis.

### Immediate falsifiers

- Existing low-rate normal or depth maps dominate the learned representation.
- Independent multi-view prediction achieves equivalent relational accuracy.
- The advantage disappears with correctly matched training data and capacity.
- The learned representation memorizes specific intervention pairs.
- Useful relational information is fundamentally unpredictable from the available source.
- The purported pairing intervention changes single-action statistics and therefore fails to isolate coupling.

The final two failures are especially important. Counterfactual behavior cannot be inferred automatically from observational images.

---

## 6. Ideal dataset, independent unit and metrics

| Component | Recommendation |
|---|---|
| Ideal dataset | Repeated real-object captures with controlled viewpoint, illumination, material response and shared nuisance variations |
| Initial datasets | MIT Multi-Illumination, COIL-100, controlled multi-view object collections |
| Independent unit | Physical object or independently captured scene |
| Primary metric | Rate–relational-distortion frontier |
| Probabilistic metric | Conditional relational log-loss |
| Generative metrics | Single-action realism, identity consistency and cross-view geometric consistency |
| Generalization metrics | Unseen objects, unseen action pairs, unseen combinations of interventions |
| Main scientific output | Information-rate separation between individual-action sufficiency and joint-response sufficiency |

A useful operational quantity would be

\[
R_{\mathrm{coupling}}(D)
=
\inf_{E,G}
R(M)
\]

subject to a specified source-specific relational distortion \(D\) and individual-action realism constraints.

The additional communication cost of preserving coupling can then be compared with the rate required for ordinary generative reconstruction.

---

## 7. AI/source-side scope check

This direction centers on:

- representation learning;
- quantized latent bottlenecks;
- causal supervision;
- multi-view generative modeling;
- shared latent randomness;
- source-side rate–distortion analysis.

It is particularly compatible with VQGAN, diffusion, flow matching and autoregressive visual token models.

No physical-layer engineering is required.

**Scope verdict: Excellent source-side fit.**

**Research risk:** The toy separation establishes an identifiability problem. Demonstrating a useful rate advantage on real images requires carefully controlled intervention data and strong direct geometry-coding baselines.

---

# Comparative assessment

## Which questions deserve 1–2 years?

The following ratings are my research judgments, not empirical results or claims of literature novelty.

| Criterion | Proposal 1 — Interface | Proposal 2 — Sketch | Proposal 3 — Coupling |
|---|---|---|---|
| Three-minute explainability | Excellent | Excellent | Excellent |
| Advisor's channel-adaptation preference | Excellent | Excellent | Moderate |
| Fit to generative AI strengths | Excellent | Very good | Excellent |
| Independence from R1 | Direct extension | Fully independent | Fully independent |
| Analytical starting point | Strong | Strong | Strong |
| Vulnerability to conventional FEC | Moderate–high | High | Low in L1 |
| Vulnerability to equal-bit direct coding | Moderate | High | Moderate–high |
| Cheapest credible falsification | Very cheap | Cheap | Cheap–moderate |
| Potential for a distinctive scientific law | Very high | High | Very high |

## Recommended first experiments

| Order | Experiment | Continue if |
|---|---|---|
| **1** | Reproduce the capacity-matched crossover and repeat with matched source mutual information | The optimized frontier reversal survives meaningful fairness controls |
| **2** | Cache frozen generative video repairs and vary candidate count against sketch budget | Candidate-selection regret exhibits a reproducible dependence on transmitted evidence |
| **3** | Compress frozen multi-illumination features with paired and individual-action supervision | Paired supervision produces a held-out relational rate advantage over direct geometry coding |

# Final recommendation

I would nominate **Proposal 1 as the primary advisor-facing direction**, with Proposal 3 as the highest-upside independent source-side alternative.

Proposal 1 already has a precise result suitable for a first research discussion:

> At an identical capacity of approximately 0.552 bits per channel use, a source with 20% factual prevalence favors soft evidence under exact perceptual matching, but favors hard erasures once approximately 7.73 percentage points of prevalence deviation are permitted.

The ambitious research question is whether this crossover survives efficient channel coding and real generative decoding.

Proposal 2 offers the most direct transfer from randomized algorithms. Its distinctive prediction is that **increasing generative inference computation may demand additional communication evidence to prevent factual overfitting**.

Proposal 3 offers the deepest source-modeling question. **What does it mean to preserve an object when a receiver may later ask the generative model to change how that object is observed?**

Each proposal has an inexpensive experiment capable of killing its central hypothesis before committing to a long research program.