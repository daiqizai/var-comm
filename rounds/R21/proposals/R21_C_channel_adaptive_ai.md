# Panelist C · Cycle 6 · Round 21
## Equal-average-reliability AI decision reversals

I propose three directions, each driven by a different mathematical mechanism.

| Direction | What remains identical | What changes | AI decision that reverses |
|---|---|---|---|
| **C1. Semantic partitioning** | Every packet’s erasure probability | Erasure dependence | Encode coarse complementary facts or jointly recoverable fine facts |
| **C2. Evidence subtraction** | Every received feature’s SNR | Noise correlation | Treat neighboring evidence as supporting or contradictory |
| **C3. Speculative inference** | Every packet’s latency distribution | Arrival-time dependence | Which semantic task to execute before refinement arrives |

All three have explicit analytical counterexamples. The numerical results below are calculated from the specified toy models. They are **not claimed experimental results**.

### Common experimental discipline

- Two channel regimes occur with equal probability, independently of source content.
- A causal binary regime indicator identifies the current statistical profile. It reveals no future noise realization, erasure mask, or arrival outcome.
- The **static baseline** optimizes expected performance over the regime mixture and retains all ordinary decoder observations.
- The **shuffled control** independently permutes regime indicators across matched trials, preserving indicator frequency, architecture, computation and communication costs.
- The shuffled figures below evaluate the aligned policy with shuffled indicators. A policy retrained on shuffled indicators should also be evaluated, since it can learn to ignore them and recover static performance.

---

# C1. When should a semantic encoder deliberately sacrifice standalone decodability?

**Representation learning × multiple-description coding**

### 1. Scientific question and decision contract

Suppose a visual encoder must describe an object using two packets. It can make each packet independently informative about a coarse attribute, or use both packets to distinguish fine-grained identities.

At exactly the same packet loss probability, can burst persistence reverse which semantic distinctions deserve representation capacity?

The PhD-scale question is whether a learned source encoder should change the **partition of semantic space** induced by its discrete codebook according to packet dependence.

| Decision contract | Specification |
|---|---|
| **Who observes what?** | Receiver knows a calibrated path-profile identifier describing independent or persistent losses. Sender receives its binary label. Neither knows the upcoming mask. |
| **When?** | One feedback bit before encoding, using the previous RTT. Assume a 10 ms RTT and a profile stable across the decision interval. Reject stale indications in subsequent robustness tests. |
| **Which AI decision?** | Select the semantic partition used by a VQ/RVQ encoder. One partition favors standalone coarse discrimination. The other allocates both descriptions to fine identity. |
| **Cost of choosing wrong** | In the exact example below, adaptation gains **0.875 percentage points** of weighted factual accuracy over the globally optimal static encoder and **0.9375 points** over shuffled alignment. |

**Accounting.** For the eventual packet experiment, use two 256-byte payloads with 48-byte headers each, plus a dedicated 64-byte reverse control packet containing the single informative feedback bit. Total traffic is 672 bytes per decision for every policy. The decoder already knows the indicated profile. No additional mode header is needed. Use one shared encoder with conditional codebook selection and equal inference FLOPs.

### 2. Concrete equal-average phenomenon

Let each packet have erasure probability \(p=0.30\).

Compare independent loss with a stationary Markov channel having

\[
P(E_t\mid E_{t-1})=0.80.
\]

Stationarity requires

\[
P(E_t\mid G_{t-1})=\frac{0.30(1-0.80)}{0.70}
=0.085714.
\]

Both individual packets have exactly 70% delivery probability.

| Delivery outcome | Independent | Persistent |
|---|---:|---:|
| Both received | 0.49 | 0.64 |
| Only first received | 0.21 | 0.06 |
| Only second received | 0.21 | 0.06 |
| Neither received | 0.09 | 0.24 |
| Expected delivered packets | **1.40** | **1.40** |

Persistence simultaneously increases complete reception and complete failure. It removes much of the value of standalone descriptions.

#### Exact finite-source counterexample

Let the source contain two independent, uniformly distributed attributes.

- \(A\) is a binary coarse attribute.
- \(B\) is a four-class fine identity.

The receiver earns factual utility

\[
U=0.4\,\mathbf{1}(\hat A=A)+0.6\,\mathbf{1}(\hat B=B).
\]

The encoder transmits exactly two binary descriptions.

Consider two policies.

**Coarse-sensitive partition \(C\)**

| Fine identity | \(A=0\) | \(A=1\) |
|---|---|---|
| 0 | 11 | 11 |
| 1 | 10 | 01 |
| 2 | 10 | 01 |
| 3 | 00 | 00 |

**Fine-identity partition \(F\)**

Transmit the two-bit binary representation of \(B\), regardless of \(A\).

With optimal posterior decoding, their utilities are

| Encoder | Neither | One received | Both received |
|---|---:|---:|---:|
| \(C\) | 0.35 | 0.60 | 0.75 |
| \(F\) | 0.35 | 0.50 | 0.80 |

Consequently,

| Encoder | Independent | Persistent |
|---|---:|---:|
| Coarse-sensitive \(C\) | **0.6510** | 0.6360 |
| Fine-identity \(F\) | 0.6335 | **0.6560** |

**The globally optimal semantic partition flips.**

I checked this through exhaustive in-memory enumeration of binary encoder mappings with optimal posterior decoding, removing equivalent output complements and packet permutations.

| Policy | Mean factual utility |
|---|---:|
| Best static encoder | 0.644750 |
| Shuffled adaptive encoder | 0.644125 |
| Correctly aligned encoder | **0.653500** |

The best static result includes arbitrary deterministic two-description encoders. Randomization cannot improve this finite-source optimum.

This establishes a genuine source-coding reversal beyond a handpicked pair of weak neural architectures.

### 3. Competing explanations

**H1 — Semantic partition hypothesis.** Packet dependence changes the optimal geometry of the source quantizer. At high persistence, highly complementary descriptions become preferable because singleton decoding is rarely exercised.

**H2 — Universal description hypothesis.** With realistic latent dimensionality, a fixed expressive multiple-description encoder can represent coarse and fine facts simultaneously. The finite-source reversal disappears after efficient codebook learning and redundancy allocation.

### 4. Decisive single-variable intervention

Train one conditional two-description encoder and freeze it.

For each source image and realized packet mask, evaluate twice.

- Supply the correct causal profile.
- Supply a profile shuffled across trials.

Keep the source, realized mask, packet lengths, decoder, feedback traffic and inference budget identical. Independently train the strongest static encoder on the mixed distribution.

Inspect which semantic attributes are actually recoverable from each individual description and from their combination.

The key evidence is a **crossover in semantic recoverability**, accompanied by an aligned-policy advantage.

### 5. Cheapest falsifier

**Budget — 15 CPU-minutes.**

Enumerate the eight-state example, then extend to larger synthetic alphabets using alternating optimization of encoder partitions and exact posterior decoding.

Sweep:

- Attribute weights.
- Source imbalance.
- Correlation between coarse and fine labels.
- Two-to-four-bit description capacities.
- Persistence from 0.50 to 0.95 at fixed marginal loss.

**Kill condition:** If the crossover survives only in the smallest alphabet or disappears under modest capacity increases, terminate the neural project. Require at least a 0.5-point adaptive advantage across a meaningful region of the larger-source sweep before committing GPU training.

### 6. Dataset, independent unit and metric

- **Ideal dataset:** CUB-200-2011 with bird species and annotated visual attributes, followed by a visually distinct hierarchical dataset.
- **Independent unit:** Original image or individual object, with channel replays nested within it.
- **Primary metric:** Prespecified weighted attribute and species accuracy.
- **Diagnostic:** Singleton versus joint recoverability of each factual variable.
- **Statistical test:** Paired image-level bootstrap with channel realizations nested inside each image.

### 7. Deadliest baseline

**Jointly optimized, channel-independent multiple-description semantic coding with UEP.**

Include:

- Equal-wire Reed–Solomon protection over source subshards.
- Progressive RVQ with duplicated base information.
- Optimized semantic bit allocation.
- Universal mask-trained encoders and decoders.
- Packet interleaving across every frame allowed by the latency budget.
- A conditional classical multiple-description optimizer receiving the same profile bit.

If feasible interleaving removes the crossover, explicitly restrict the scientific claim to short-deadline, small-description-count communication.

**Research assessment:** The strongest theoretical starting point of the three. The principal danger is that realistic source capacity eliminates the representation conflict.

---

# C2. When should the receiver subtract apparently corroborating semantic evidence?

**Channel-conditioned posterior inference × generative restoration**

### 1. Scientific question and decision contract

Two visual latent features normally support one another because their underlying semantic content is positively correlated.

But what if their transmission errors are even more positively correlated?

Can an optimal receiver switch from **adding neighboring evidence to subtracting it**, despite identical marginal SNR and unchanged source statistics?

The broader question is whether neural semantic receivers should learn to distinguish source-induced agreement from channel-induced agreement before performing reconstruction or factual inference.

| Decision contract | Specification |
|---|---|
| **Who observes what?** | Receiver observes two noisy latent coordinates and a local binary profile identifying independent or correlated additive disturbances. Sender has no channel information. |
| **When?** | The profile is available before decoding through a locally known receiver operating mode. No future samples are used. |
| **Which AI decision?** | Change the sign and strength of cross-feature evidence in a posterior network, attention module or generative conditioning mechanism. |
| **Cost of choosing wrong** | The analytical model gives **1.042 percentage points** less factual error than the optimal regime-blind nonlinear receiver and **2.004 points** less than shuffled conditioning. |

**Accounting.** Two fixed-power real channel uses per latent pair, identical source mapping, zero feedback bits, zero extra headers and zero additional pilot symbols. The profile must come from existing local operating-state information. A learned decoder receives one local conditioning bit with matched inference FLOPs. Any implementation that requires additional observations to infer the profile must charge those separately.

### 2. Concrete equal-average phenomenon

Consider correlated source features

\[
X\sim\mathcal N\left(
0,
\begin{bmatrix}
1&0.45\\
0.45&1
\end{bmatrix}
\right).
\]

The receiver observes

\[
Y=X+N,
\qquad
N\sim\mathcal N\left(
0,
\begin{bmatrix}
1&\rho\\
\rho&1
\end{bmatrix}
\right).
\]

Compare two additive-noise profiles:

- Independent disturbances, \(\rho=0\).
- Shared additive disturbances, \(\rho=0.90\).

Both coordinates have exactly the same marginal noise distribution and **0 dB SNR** in both regimes.

The receiver must answer the binary factual question

\[
T=\mathbf 1(X_1>0).
\]

Gaussian posterior inference gives

\[
\hat T=\mathbf 1(Y_1+k_\rho Y_2>0),
\]

where

\[
k_\rho=
\frac{0.45-\rho}
{2-0.45(0.45+\rho)}.
\]

| Noise profile | Optimal \(k_\rho\) | Receiver behavior |
|---|---:|---|
| Independent | **+0.2503** | Reinforce with neighboring evidence |
| Correlated | **−0.3232** | Subtract neighboring evidence |

The sign changes precisely when noise correlation exceeds source correlation.

For example, with the identical received observation \(Y=(0.1,1)\), the optimal factual answers disagree.

#### Exact classification-error comparison

| Receiver policy | Independent noise | Correlated noise |
|---|---:|---:|
| Positive fusion | **24.151%** | 26.852% |
| Negative fusion | 28.832% | **23.518%** |

The stronger comparison allows the static receiver to use **any nonlinear function of both observations** and implicitly infer the noise regime.

I numerically integrated that receiver’s mixture-posterior Bayes error.

| Receiver | Mean factual error |
|---|---:|
| Incorrectly shuffled conditioning | 25.838% |
| Optimal static nonlinear receiver | 24.876% |
| Correctly conditioned receiver | **23.834%** |

Thus even an optimal universal receiver cannot extract all available regime information from these two received values.

### 3. Competing explanations

**H1 — Evidence attribution hypothesis.** A receiver must explicitly separate semantic correlation from common transmission corruption. Knowing the disturbance structure changes the direction of optimal evidence transfer.

**H2 — Implicit inference hypothesis.** In a high-dimensional visual latent space, the received tensor itself reveals enough noise statistics for a universal decoder to infer the regime. Explicit conditioning eventually becomes redundant.

### 4. Decisive single-variable intervention

Freeze the visual encoder and all transmitted coordinates.

For every stored source and additive-noise realization, decode the exact same received tensor with either its correct profile or a shuffled profile.

Measure both factual accuracy and the sign of the receiver's cross-feature sensitivity:

\[
J_{ij}=
\frac{\partial \operatorname{logit}(\hat T_i)}
{\partial Y_j}.
\]

A successful result requires predictable sensitivity reversals for relevant feature pairs and an improvement in factual correctness.

Also compare against an unconditional decoder trained on precisely the same noise mixture.

### 5. Cheapest falsifier

**Budget — 15 CPU-minutes.**

Generate Gaussian feature blocks of dimensions \(2,8,32,128\), with independent source groups and controlled shared disturbance components.

Compare:

1. Regime-aware Gaussian posterior inference.
2. Exact or approximate mixture-posterior inference.
3. A blind receiver estimating covariance from its received block.
4. Shuffled regime conditioning.

Maintain equal marginal SNR throughout.

**Kill condition:** If the best blind receiver closes more than 90% of the conditioning advantage by the smallest realistic latent-block dimension, abandon explicit regime-conditioned decoding for that operating scenario.

This is particularly important because increasing observation dimensionality may make the regime trivially identifiable.

### 6. Dataset, independent unit and metric

- **Ideal dataset:** CLEVR for exact relational and attribute labels, followed by a natural-image benchmark with localized visual annotations.
- **Independent unit:** Scene, with all questions and channel realizations grouped beneath it.
- **Primary metric:** Attribute and relational factual error.
- **Secondary metrics:** False-assertion rate, Brier score and selective risk at fixed coverage.
- **Mechanistic metric:** Fraction of semantically relevant neighboring features exhibiting the predicted sensitivity reversal.

An eventual generative experiment could replace direct classification with a diffusion or flow-matching receiver, while retaining externally verifiable factual labels.

### 7. Deadliest baseline

**Covariance-aware classical Bayesian inference followed by a universal semantic decoder.**

Include:

- LMMSE and whitening-based preprocessing.
- Blind covariance estimation from the received latent tensor.
- A universal noise-augmented neural receiver.
- A learned fixed latent decorrelation transform.
- Interleaving and feature permutation over the available transmission block.
- An equal-resource digital source/channel coding alternative.

Classical posterior inference already solves the Gaussian example exactly. A neural contribution must demonstrate additional value on non-Gaussian semantic structure, uncertain profile knowledge or generative factual restoration.

**Research assessment:** The clearest decision reversal and easiest three-minute explanation. The principal danger is that a simple classical preprocessing stage captures the entire useful effect.

---

# C3. Which semantic inference should run before the missing evidence arrives?

**Deadline-aware generation × speculative computation**

### 1. Scientific question and decision contract

An edge receiver has two pending visual inference tasks, cached previews and one accelerator. Both tasks may receive useful refinement packets before the deadline.

The accelerator can complete only two inference calls.

If refinement packets arrive independently, it may be sensible to execute the easier task immediately. If they arrive together, it may become preferable to execute the harder task first, reserving the final compute slot for whichever refinement is most valuable.

Can equal marginal packet latency reverse the optimal **ordering of irreversible AI computation**?

| Decision contract | Specification |
|---|---|
| **Who observes what?** | Receiver knows the two cached previews, calibrated task utilities and the current local jitter-profile label. It observes actual packet arrivals only when they occur. |
| **When?** | At \(t=0\), select the first inference. At \(t=10\) ms, observe arrivals and select the final inference. Deadline is \(t=20\) ms. |
| **Which AI decision?** | Select which preview to process speculatively, whether to revise an existing answer, and which task gets the final generation call. |
| **Cost of choosing wrong** | The exact scheduling example gains **1.00 percentage point per query** over the optimal static first decision and **1.125 points** over shuffled conditioning. |

**Accounting.** Two cached previews, two fixed-size refinement packets and two ten-millisecond inference slots per paired task. With 256-byte refinement payloads and 48-byte headers, incremental wire cost is 608 bytes. Preview acquisition and transmission must be included identically in the full end-to-end benchmark. Local profile observation requires zero feedback bits and zero pilot symbols. Scheduling computation counts against the deadline.

### 2. Concrete equal-average phenomenon

Each refinement independently has the following marginal latency distribution in both regimes:

\[
P(L=10\text{ ms})=0.5,\qquad
P(L=30\text{ ms})=0.5.
\]

The second outcome misses the 20 ms deadline.

Only the dependence between the two refinement latencies changes.

| Arrival outcome at 10 ms | Independent jitter | Shared jitter |
|---|---:|---:|
| Both early | 0.250 | 0.475 |
| Only \(A\) early | 0.250 | 0.025 |
| Only \(B\) early | 0.250 | 0.025 |
| Neither early | 0.250 | 0.475 |
| Expected early packets | **1.0** | **1.0** |

Every individual packet has identical mean latency, deadline success probability and full marginal latency distribution.

Assume calibrated expected factual utilities per inference call.

| Task | Preview-only inference | Refined inference | Refinement gain |
|---|---:|---:|---:|
| \(A\) | 0.42 | 0.97 | 0.55 |
| \(B\) | 0.12 | 0.52 | 0.40 |

An unanswered task receives zero utility. Revising a previous answer replaces its earlier utility.

The first call finishes before the receiver observes whether refinements arrived. The second call can use all evidence available at that point.

#### Exact optimal continuation

Let \(A\)-first and \(B\)-first denote the initial speculative inference choice.

| Arrival outcome | \(A\)-first optimal total | \(B\)-first optimal total |
|---|---:|---:|
| Neither early | 0.54 | 0.54 |
| Only \(A\) early | 0.97 | 1.09 |
| Only \(B\) early | 0.94 | 0.54 |
| Both early | 0.97 | 1.09 |

For example, after processing \(A\) first, an early refinement for \(A\) makes revising it more valuable than processing even a refined \(B\).

Let \(r=P(\text{only }B\text{ early})\). With the marginals held fixed,

\[
V(A\text{-first})=0.755+0.40r,
\]

\[
V(B\text{-first})=0.815.
\]

The optimal ordering flips at \(r=0.15\).

| First inference | Independent jitter | Shared jitter |
|---|---:|---:|
| \(A\)-first | **0.855** | 0.765 |
| \(B\)-first | 0.815 | **0.815** |

The static scheduler is allowed optimal arrival-dependent decisions in its second slot.

| Policy | Expected correct answers per pair |
|---|---:|
| Shuffled profile | 0.8125 |
| Best static first decision | 0.8150 |
| Correctly aligned scheduler | **0.8350** |

The adaptive scheduler gains 0.020 expected correct answers per pair without transmitting an additional byte or executing another inference.

### 3. Competing explanations

**H1 — Computational option-value hypothesis.** Arrival dependence changes the value of preserving future compute flexibility. The optimal early semantic action depends on whether useful future evidence tends to arrive separately or together.

**H2 — Anytime inference hypothesis.** A sufficiently flexible progressive model can reuse partial computation, batch both requests or cheaply revise previous outputs. These capabilities erase the irreversibility needed for an ordering crossover.

### 4. Decisive single-variable intervention

Replay the same paired tasks, cached previews, actual packet timestamps and compute budgets.

Randomize only whether the scheduler receives the correct jitter-profile label or a shuffled label at the first decision.

The second-stage scheduler always receives the true arrival mask and operates under identical compute limits.

This isolates the causal value of predicting **joint arrivals before committing computation**.

### 5. Cheapest falsifier

**Budget — 15 CPU-minutes.**

Implement a small exact finite-horizon dynamic program over:

- Preview and refined accuracies.
- Arrival dependence.
- Revision costs.
- Partial computation reuse.
- Optional batch inference.
- Task-specific abstention penalties.

Enumerate all feasible actions, including waiting and abandoning a task.

**Kill condition:** If the adaptive advantage falls below 0.5 factual points per query under realistic revision reuse or modest batching, terminate the indivisible-compute version of the project.

Also reject the direction if the scheduler benefits only from accurately knowing future arrivals, which violates causality.

### 6. Dataset, independent unit and metric

- **Ideal dataset:** TextVQA or ST-VQA, where low-resolution previews and high-resolution refinements produce heterogeneous evidence gains.
- **Independent unit:** Paired tasks drawn from different original images, with no image reused across independent test pairs.
- **Primary metric:** Correct answers delivered before the deadline per submitted query, counting missed answers as failures.
- **Secondary metrics:** Harmful revisions, abstentions, tail completion latency and accelerator time per correct answer.
- **Deployment measurement:** Profile actual synchronized inference runtimes, including scheduling overhead, batching and cache reuse.

### 7. Deadliest baseline

**A compute-aware stochastic scheduler combined with an anytime neural receiver.**

Include:

- Optimal static first-stage policy with exact second-stage recourse.
- Earliest-deadline-first and highest-expected-gain scheduling.
- Joint microbatch inference.
- Shared visual backbone and reusable intermediate features.
- Speculative decoding with verification.
- Equal-wire RS/UEP and packet interleaving before scheduling.
- A universal policy using the entire causal arrival history to infer the current regime.

The strongest competitor is likely a model that can advance both tasks partially and postpone committing its expensive computation.

**Research assessment:** The broadest systems opportunity. It naturally connects generative semantic communication, inference scheduling and actual service deadlines.

---

# Cross-proposal comparison

| Criterion | C1. Semantic partitioning | C2. Evidence subtraction | C3. Speculative inference |
|---|---|---|---|
| Scientific mechanism | Source quantization geometry | Bayesian evidence attribution | Value of future compute |
| Channel variation | Erasure persistence | Additive-noise dependence | Joint jitter |
| Full marginal equality | Yes | Yes | Yes |
| Decision location | Sender | Receiver | Receiver |
| Informative feedback | 1 charged bit | None | None |
| Exact toy reversal | Yes | Yes | Yes |
| Strong static comparator | Exhaustive encoder optimum | Nonlinear Bayes optimum | Optimal dynamic continuation |
| Gain over best static | 0.875 pp | 1.042 pp | 1.000 pp |
| Gain over shuffled | 0.938 pp | 2.004 pp | 1.125 pp |
| Main existential threat | Efficient universal descriptions | Blind covariance inference | Partial compute reuse |
| Researcher fit | VQGAN/RVQ, DeepJSCC | Diffusion, flow matching | VAR, multimodal inference |

## Panel recommendation

### First choice — C1. Channel-dependent semantic partitioning

The cleanest fit with the researcher's source-modeling strengths and the advisor's channel-adaptive AI requirement.

The central thesis is unusually precise:

> Even when every packet has identical delivery probability, channel memory can change which semantic distinctions an optimal encoder should preserve.

It has an exact finite-source foundation, a natural learned implementation and an identifiable theoretical question about when universal representations become insufficient.

### Second choice — C3. Channel-dependent speculative inference

The most promising direction for expanding semantic communication into generative AI systems. Its distinctive contribution would be demonstrating that communication statistics change the optimal allocation of limited inference computation.

### Third choice — C2. Channel-dependent evidence attribution

The best low-cost scientific probe. The sign reversal is compelling, but it should graduate into a full PhD direction only if the effect survives blind high-dimensional inference and classical covariance-aware preprocessing.

**My recommended first experiment is the capacity-scaling falsifier for C1.** It directly tests whether the proved semantic decision reversal remains scientifically interesting beyond a minimal finite alphabet.

All three proposals were developed without accessing repository files, datasets or history. The examples establish mathematical possibility. Their persistence under realistic neural architectures, interleaving, classical protection and measured computational costs remains the research question.