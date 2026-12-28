# Round 11 — Panel B

I found three finite counterexamples where channel structure reverses an optimal AI-side decision. All numerical results below were computed in Python entirely in memory, using exhaustive enumeration or exact finite-state optimization.

| Proposal | Matched channel property | Counterintuitive optimal decision | Verification |
|---|---|---|---|
| **1. Bursts reward finer representations** | Identical 50% delivery probability and erasure-channel capacity | Increase semantic codebook cardinality from 4 to 6 as burstiness increases | Exhaustive encoder search |
| **2. Delay correlation changes neural computation** | Identical per-packet delay distribution and deadline reliability | Replace a broad four-feature computation with a narrow two-feature computation | Exhaustive Boolean functions and causal DP |
| **3. Erasures reward extreme generation** | Identical capacity of 0.25 bits/use | Generate extreme semantic attributes exclusively on successful deliveries | Exhaustive encoder–generator optimization |

All three use **zero feedback, zero pilots, fixed transmission budgets, known channel laws, and bounded losses**. None requires estimating an unknown channel parameter.

The results establish mathematical counterexamples. The proposed dataset experiments remain to be conducted.

---

# Proposal 1 — Bursts reward finer semantic representations

## 1. Overturned intuition and causal contract

**Intuition overturned:** Increasing burstiness should encourage more redundancy, coarser quantization and fewer semantic codewords.

**Prediction:** Sufficiently strong burstiness makes an injective semantic representation optimal, even though an optimal representation for independent erasures deliberately merges source classes.

### Causal contract

- A sender observes a semantic scalar \(X\), uniformly distributed over \(\{0,1,2,3,4,5\}\).
- Before transmission, it chooses a representation \(f:X\rightarrow\{0,1\}^3\).
- The three bits occupy three consecutive channel uses.
- The sender receives no delivery information.
- The receiver observes each surviving bit and the erasure positions. After the third use, it outputs the exact posterior mean.
- The AI decision is whether to preserve individual semantic levels or merge them into robust clusters.

The task loss is

\[
L(X,\hat X)=\frac{(X-\hat X)^2}{25}\in[0,1].
\]

An error of one semantic level costs \(0.04\), while confusing the two endpoints costs \(1\).

### Channels

Let \(S_t=1\) denote successful delivery, with stationary probability \(1/2\).

\[
P(S_{t+1}=S_t)=\frac{1+\rho}{2}.
\]

| Property | Independent channel | Bursty channel |
|---|---:|---:|
| \(\rho\) | 0 | 0.9 |
| Marginal delivery probability | 0.5 | 0.5 |
| Capacity, bits/use | 0.5 | 0.5 |
| Expected delivered bits | 1.5 | 1.5 |
| Probability all three arrive | 0.125 | 0.45125 |
| Probability none arrive | 0.125 | 0.45125 |

The erasure process is independent of the transmitted content.

**Accounting:** Three transmitted bits, zero headers, zero pilots, zero feedback bits. Slot identity is fixed by the protocol. Both receivers use the same posterior lookup and arithmetic budget.

## 2. Quantitative phenomenon and Python-verified prediction

I exhaustively searched all deterministic three-bit semantic encoders. Fixing the first codeword to `000` removes a global XOR symmetry, leaving

\[
8^5=32,768
\]

encoders.

For each encoder, I evaluated all eight delivery masks and computed the Bayes-optimal reconstruction.

### Global optimum by representation cardinality

Lower is better.

| Distinct codewords | Independent loss | Bursty loss |
|---:|---:|---:|
| 2 | 0.037917 | 0.067279 |
| 3 | 0.035417 | 0.059467 |
| 4 | **0.033333** | 0.057349 |
| 5 | 0.039028 | 0.056125 |
| 6 | 0.045000 | **0.055703** |

**Every independent-channel optimum uses four codewords. Every bursty-channel optimum uses six.**

Two representative globally optimal encoders are:

| \(X\) | Independent-optimal \(A\) | Burst-optimal \(B\) |
|---:|:---:|:---:|
| 0 | 000 | 000 |
| 1 | 000 | 010 |
| 2 | 001 | 011 |
| 3 | 101 | 110 |
| 4 | 111 | 111 |
| 5 | 111 | 101 |

Their cross-evaluated losses exhibit a strict reversal.

| Encoder | Independent | Bursty |
|---|---:|---:|
| \(A\), four semantic levels | **0.033333** | 0.057858 |
| \(B\), six semantic levels | 0.045278 | **0.055703** |

Using the wrong representation costs an additional **0.011944** under independent erasures and **0.002156** under bursty erasures.

With both regimes equally likely:

- Best fixed encoder loss: **0.045596**
- Channel-specific encoder loss: **0.044518**

### Why the reversal occurs

When every bit is erased, all representations incur the same Bayes risk. Additional redundancy cannot improve that event.

When every bit arrives, a six-codeword representation reconstructs perfectly. A four-codeword representation retains irreversible quantization error.

Burstiness transfers probability toward precisely these two events.

## 3. Two competing explanations

**H1 — Temporal placement hypothesis.**  
The gain arises because the burst-optimal encoder places its important information in carefully selected temporal positions.

**H2 — Irrecoverable quantization hypothesis.**  
The gain arises because burstiness increases the frequency of complete delivery and complete loss. Eliminating meaningful partial-delivery events reduces the benefit of semantic redundancy.

## 4. Decisive discriminating intervention

Randomly permute the three positions within each recorded burst-channel delivery mask, preserving its number of surviving bits. Reoptimize the encoder under this symmetrized distribution.

This preserves:

- All delivery-count probabilities.
- Marginal reliability.
- Transmission budget.
- Receiver computation.
- Complete-delivery and complete-erasure probabilities.

It removes privileged temporal positions.

**Python result:**

| Codebook cardinality | Symmetrized burst loss |
|---:|---:|
| 4 | 0.057983 |
| 5 | 0.057274 |
| 6 | **0.056600** |

The injective representation remains optimal. This supports **H2**, while showing that temporal placement contributes an additional smaller gain.

## 5. Killer classical baseline and kill criterion

The most dangerous baseline is exhaustive short-block joint source–channel coding.

| Classical baseline | Independent | Bursty |
|---|---:|---:|
| Natural binary representation | 0.065000 | 0.059000 |
| Binary-to-Gray differential mapping | 0.047778 | 0.057378 |
| Best affine binary mapping | 0.036667 | 0.055800 |
| Best unrestricted encoder | **0.033333** | **0.055703** |

The unrestricted search includes every feasible deterministic three-use FEC construction, rate-one differential mapping, bit permutation, nonlinear codebook and shortened Polar-style mapping.

The sender receives no ACKs. A scheduling DP without feedback reduces to choosing an open-loop encoding, already covered by the search.

I also independently implemented causal zero-pilot posterior updates and recovered the same risks as the full-mask calculation.

**Kill criterion:** Reject the phenomenon if an equal-budget fixed representation achieves both channel-specific minima, or if the optimal cardinality reversal disappears after symmetrizing delivery positions.

Neither occurred.

**Research limitation:** Classical joint source–channel coding already explains the optimum. The AI research opportunity is discovering whether learned semantic quantizers exhibit this reversal at realistic source dimensions.

## 6. Dataset and metric

**Dataset:** [DeepMind dSprites — official repository](https://github.com/google-deepmind/dsprites-dataset). It provides six ground-truth scale levels with independently varied nuisance factors.

- **Semantic target:** Sprite scale index.
- **Independent unit:** A held-out configuration of shape, orientation and spatial location, grouping its six scales together.
- **Primary metric:** Normalized scale MSE.
- **Secondary metric:** Effective number of occupied encoder codewords and within-codeword scale variance.

The most informative experiment would train an image encoder under each erasure law, then measure whether burst training increases the number of distinguishable scale levels.

---

# Proposal 2 — Delay correlation changes which neural computation should run first

## 1. Overturned intuition and causal contract

**Intuition overturned:** If every packet has the same deadline reliability, and the receiver can adapt after arrivals, the optimal early neural computation should remain unchanged.

**Prediction:** Changing only the correlation between packet delays forces the optimal first computation to switch from a broad semantic parity to a narrow, importance-weighted parity.

### Causal contract

There are four independent binary semantic attributes:

\[
X=(X_1,X_2,X_3,X_4),\qquad X_i\sim\operatorname{Bernoulli}(1/2).
\]

Four separate sources each observe only their own attribute and transmit one bit.

The receiver also has a private local observation accessible through a computation-limited feature extractor. In the idealized experiment, each invocation can return any one Boolean function of the underlying attributes.

This is an intentionally generous abstraction of a one-bit neural feature bottleneck.

| Time | Receiver action |
|---|---|
| \(t=0\) | Compute one binary local feature \(f(X)\), before any packet arrives |
| \(t=1\) | Observe the available packets, their identities and values |
| \(t=1\) to deadline | Choose one adaptive second local feature \(g(X)\) |
| Deadline | Produce posterior-mean predictions for all four attributes |
| After deadline | Remaining packets arrive too late to affect the decision |

The receiver cannot inspect the underlying local observation through any other path.

The bounded graded task loss is

\[
L=\frac{4(X_1-\hat X_1)^2+
3(X_2-\hat X_2)^2+
2(X_3-\hat X_3)^2+
(X_4-\hat X_4)^2}{10}.
\]

A confidently wrong prediction for attribute 1 costs \(0.4\), whereas the same error for attribute 4 costs \(0.1\).

### Matched delay channels

Define \(\lambda\) as the fraction of blocks experiencing synchronized delays.

- With probability \(\lambda/2\), all four packets arrive early.
- With probability \(\lambda/2\), all four arrive late.
- Otherwise, exactly two arrive early, chosen uniformly among the six pairs.

| Property | Dispersed delays | Correlated delays |
|---|---:|---:|
| \(\lambda\) | 0.02 | 0.50 |
| Each packet's early probability | 0.5 | 0.5 |
| Mean early packet count | 2 | 2 |
| Eventual delivery | 100% | 100% |
| Probability exactly two arrive early | 0.98 | 0.50 |

**Accounting:** Four transmitted bits across four fixed source slots, zero headers, zero pilots, zero feedback. Each policy receives exactly two one-bit local feature evaluations. All feature functions can be implemented as equal-size Boolean lookup tables in the finite model.

## 2. Quantitative phenomenon and Python-verified prediction

Consider two candidate first computations:

\[
f_{\text{broad}}=X_1\oplus X_2\oplus X_3\oplus X_4,
\]

\[
f_{\text{narrow}}=X_1\oplus X_2.
\]

After observing the arrivals, the second feature is always optimized.

### Exact causal optimization

I searched all \(2^{16}/2=32,768\) Boolean first features, removing output-complement symmetry.

For every resulting posterior support \(S\), the optimal second computation was obtained by enumerating every binary partition:

\[
V(S)=\min_{A\subseteq S}
\left[C(A)+C(S\setminus A)\right],
\]

where \(C\) is the unnormalized posterior squared-error cost.

The dynamic program evaluated all **65,536 possible posterior supports**.

### Results

| First computation | Dispersed delays | Correlated delays |
|---|---:|---:|
| Read highest-priority attribute \(X_1\) | 0.017083 | 0.027083 |
| Narrow parity \(X_1\oplus X_2\) | 0.004833 | **0.020833** |
| Broad four-attribute parity | **0.001500** | 0.037500 |
| Global causal optimum | **0.001500** | **0.020833** |

The dispersed regime has five optimal first computations, corresponding to the four possible three-attribute parities and the four-attribute parity.

The correlated regime has a unique optimum up to complementation, \(X_1\oplus X_2\).

The optimal sets are disjoint.

### Exact crossover

The two candidate risks simplify to

\[
R_{\text{broad}}(\lambda)=0.075\lambda,
\]

\[
R_{\text{narrow}}(\lambda)
=0.0375\lambda+\frac{1-\lambda}{240}.
\]

They cross at

\[
\boxed{\lambda^\star=0.10}.
\]

This crossover was also verified against the unrestricted Boolean search.

The broad computation is useful when exactly two packets are missing. Reading either missing attribute through the second feature then resolves both.

When nothing arrives, broad parity leaves the receiver unable to recover both important attributes using one additional query. Narrow parity can recover both.

## 3. Two competing explanations

**H1 — Attribute-importance hypothesis.**  
The receiver should always precompute information about its most valuable attributes. Apparent gains from broader features arise from an inadequate importance-aware baseline.

**H2 — Future-complementarity hypothesis.**  
The value of the first computation depends on which collection of missing attributes the second computation will need to resolve.

## 4. Decisive discriminating intervention

Keep the attribute weights and packet marginals fixed. Sweep \(\lambda\), modifying only simultaneous lateness.

| \(\lambda\) | Broad parity | Narrow parity | Winner |
|---:|---:|---:|---|
| 0 | 0 | 0.004167 | Broad |
| 0.02 | 0.001500 | 0.004833 | Broad |
| 0.10 | 0.007500 | 0.007500 | Tie |
| 0.50 | 0.037500 | 0.020833 | Narrow |
| 1 | 0.075000 | 0.037500 | Narrow |

A second diagnostic makes the arrival mask available before choosing either feature, retaining exactly two feature computations.

The resulting oracle losses are **0.000750** and **0.018750**. In both cases the receiver can select the best feature pair for the realized mask.

This establishes that the original decision reversal depends on the receiver having to commit computation before observing the packet set.

## 5. Killer classical baseline and kill criterion

### Static and adaptive baselines

With equal probability of the two channel regimes:

- Best fixed first feature, with fully adaptive second feature: **0.012833**
- Channel-specific first feature, with fully adaptive second feature: **0.011167**

The receiver already uses exact finite-horizon DP. There is no ACK channel or sender scheduling decision.

### A genuine counterexample that kills the centralized version

Suppose a centralized transmitter can observe all four attributes and apply the rate-one Polar transform

\[
\begin{aligned}
Y_1&=X_1\oplus X_2\oplus X_3\oplus X_4,\\
Y_2&=X_2\oplus X_4,\\
Y_3&=X_3\oplus X_4,\\
Y_4&=X_4.
\end{aligned}
\]

I explicitly tested this baseline in Python.

A fixed first local feature \(f=X_1\) then achieves:

| Channel | Centralized Polar baseline |
|---|---:|
| Dispersed | **0.000750** |
| Correlated | **0.018750** |

It eliminates the need to switch the first neural feature.

**This proposal therefore requires genuinely distributed senders.** Each source knows only its own attribute. Under that contract, its informative binary encoding options are identity and complement, both equivalent to directly transmitting its attribute.

Cross-source differential and Polar transforms require information unavailable to the individual senders. No unknown channel state or pilot-based estimator is involved.

**Kill criterion:** Reject the proposal if joint source-side mixing is available, if a single permitted feature matches both distributed optima, or if unrestricted access to the local observation bypasses the computation bottleneck.

This is the most architecture-dependent of the three proposals.

## 6. Dataset and metric

**Dataset:** [Fashion-MNIST — official repository](https://github.com/zalandoresearch/fashion-mnist).

Construct four-tile scenes, independently sampling each tile from two balanced clothing categories. Give each remote source access to one tile and provide the receiver with a local composite view.

- **Independent unit:** A non-overlapping four-image scene, with source images assigned to the data splits before scene assembly.
- **AI implementation:** Two sequential binary neural feature heads with equal computational budgets.
- **Primary metric:** Weighted attribute Brier score using weights \(4,3,2,1\).
- **Secondary metric:** Dependence of the first feature on individual attributes and their parity functions.

The finite oracle gives an upper benchmark for feature extraction. A learned network must demonstrate that the effect survives imperfect perception and equal measured inference compute.

---

# Proposal 3 — An erasure channel should trigger more extreme generation than an equally capacious flip channel

## 1. Overturned intuition and causal contract

**Intuition overturned:** A channel-adaptive generator should sample semantic attributes from its calibrated conditional posterior. Matching channel capacity should leave little reason to restructure the generator's output policy.

**Prediction:** Under a joint reconstruction and distribution-fidelity objective, the optimal generator reserves all extreme outputs for successful transmissions on an erasure channel. On an equally capacious binary symmetric channel, it generates predominantly moderate outputs.

### Causal contract

The source semantic attribute has four possible values:

\[
X\in\{-1,-0.5,0.5,1\},
\]

with probabilities

\[
P_X=(1/8,3/8,3/8,1/8).
\]

A sender observes \(X\) and sends exactly one binary symbol.

The receiver observes either a binary channel output or an erasure symbol. It then generates one semantic output \(Y\) from the same four-level alphabet.

The AI-side decision is the distribution from which the generator draws its semantic conditioning attribute.

The objective combines graded instance distortion with population-level distribution fidelity:

\[
D=\mathbb E\left[\frac{(X-Y)^2}{4}\right],
\]

\[
J=\frac{D+2\,\mathrm{TV}(P_Y,P_X)}{3}.
\]

Both terms are bounded, and \(J\in[0,1]\).

An endpoint inversion incurs instance distortion \(1\). Generating the correct sign but confusing an extreme with a moderate value incurs \(0.0625\).

The histogram penalty is evaluated over the population, without giving the receiver access to the current ground-truth sample.

### Exactly capacity-matched channels

| Property | BSC | Erasure channel |
|---|---:|---:|
| Crossover probability | 0.21450174486 | — |
| Erasure probability | — | 0.75 |
| Capacity, bits/use | 0.25 | 0.25 |
| Transmitted bits | 1 | 1 |

The BSC crossover probability was solved numerically from

\[
1-h_2(p)=0.25.
\]

These channels have identical capacity and different reliability structures.

**Accounting:** One transmitted bit, zero headers, zero pilots, zero feedback, one generator invocation and one categorical sample. Randomness is local and free of source information. The erasure symbol belongs to the channel output alphabet.

## 2. Quantitative phenomenon and Python-verified prediction

For both channels, an optimal sender transmits the sign of \(X\).

The generator policies differ sharply.

### Policy M — Moderate generation

Upon receiving a positive bit:

\[
P(Y=0.5)=0.75,\qquad P(Y=1)=0.25.
\]

Mirror these probabilities for a negative bit. Upon erasure, sample the original source distribution.

### Policy E — Extreme generation

Upon receiving a positive bit, generate \(Y=1\) with probability one.

Upon receiving a negative bit, generate \(Y=-1\) with probability one.

Upon erasure, generate either moderate value with equal probability.

### Cross-evaluated objective

| Generator | BSC | Erasure channel |
|---|---:|---:|
| Moderate policy M | **0.035742** | 0.056641 |
| Extreme policy E | 0.560313 | **0.046875** |
| Exact posterior sampling | 0.051690 | 0.056641 |

Both channel-specific optima reproduce the complete source histogram exactly.

The matched-capacity switch changes the conditional extreme-generation rate from **25% to 100%** for an observed binary symbol.

The BSC's wrong-policy cost is particularly large because applying the extreme policy to every received symbol destroys the output histogram.

### Verification beyond the two candidate policies

I enumerated all 16 deterministic binary encoders and all 64 deterministic three-output generator mappings, producing 1,024 encoder–generator combinations per channel.

I then checked the bounds that extend the optimization to randomized mixtures.

Let

\[
\tau=P(|Y|=1),\qquad b=1-2p.
\]

The enumeration verifies

\[
\mathbb E[XY]_{\rm BSC}
\leq \frac{5b}{16}(1+\tau),
\]

\[
\mathbb E[XY]_{\rm BEC}\leq\frac{5}{32}.
\]

The maximum numerical violation was zero for both inequalities. Linearity extends these bounds to randomized policies.

Together with

\[
\mathrm{TV}(P_Y,P_X)\geq|\tau-0.25|,
\]

they establish the optimality of the displayed policies under the bounded objective.

### Why the reversal occurs

A successful erasure-channel output identifies the source sign perfectly, but occurs only one quarter of the time.

Extreme source attributes also have total probability one quarter.

The optimal generator assigns its entire population budget of extreme outputs to those highly informative events. It assigns moderate outputs to the uninformative erasure events.

The BSC provides uncertain evidence on every use. Its optimal policy spreads the extreme outputs across those observations.

## 3. Two competing explanations

**H1 — Posterior calibration hypothesis.**  
A well-calibrated generative receiver should sample exactly from \(P(X\mid\text{channel output})\). Stronger conditional generation indicates overconfidence or an incorrectly estimated likelihood.

**H2 — Distribution allocation hypothesis.**  
Under a reconstruction–distribution tradeoff, the generator should allocate rare outputs to observations where they improve reconstruction most, even when this produces conditional distributions different from the true posterior.

The posterior-sampling baseline is already strictly suboptimal under the specified objective.

## 4. Decisive discriminating intervention

Keep both channels, source prior, transmission rate, generator architecture and sampling budget unchanged.

Remove the distribution penalty and optimize only \(D\).

**Python-verified distortion-only optima:**

| Channel | Minimum \(D\) | Optimal output on a received sign |
|---|---:|---|
| BSC | 0.082657 | Moderate |
| Erasure channel | 0.132813 | Moderate |

Under distortion alone, both channels favor moderate outputs.

The extreme-generation reversal disappears when the population-fidelity requirement is removed. This isolates the mechanism predicted by **H2**.

## 5. Killer classical baseline and kill criterion

The critical baseline is an exact distribution-preserving stochastic decoder with an unrestricted one-bit encoder.

For a fixed encoder and generator shared across both channels, the source–output cross moments obey

\[
\mathbb E[XY]_{\rm BEC}
=\frac{0.25}{1-2p}\mathbb E[XY]_{\rm BSC}.
\]

This relationship limits what a single channel-independent generator can achieve.

With equal probabilities for the two channel regimes:

| Strategy | Average objective |
|---|---:|
| Best common encoder and generator | 0.046192 |
| Channel-specific generators | **0.041309** |

The common-policy bound allows the generator to recognize the erasure symbol.

There is only one channel use per independent decision. Rate-one binary differential and Polar transforms reduce to relabeling, and the unrestricted binary encoder enumeration includes every such alternative. No ACK or sequential pilot estimator can provide additional information before the deadline.

**Kill criterion:** Reject the proposal if posterior sampling matches the optimum, if a shared stochastic generator attains both channel-specific minima, or if the reversal survives unchanged after removing the distribution-fidelity requirement.

The calculations reject all three possibilities.

**Research limitation:** The result concerns a distribution-preserving generative objective. It does not justify generating extreme observations in ordinary estimation tasks where calibrated conditional uncertainty is the objective.

## 6. Dataset and metric

**Dataset:** [DeepMind 3D Shapes — official repository](https://github.com/google-deepmind/3d-shapes). The dataset provides ground-truth orientation and independently controlled scene factors.

- **Semantic target:** Four selected orientation levels, using indices \(1,4,10,13\), normalized to \(-1,-0.5,0.5,1\).
- **Source prior:** Resample these levels according to \(1:3:3:1\).
- **Independent unit:** A held-out configuration of object shape, scale and scene colors, grouping all its orientations.
- **Primary metric:** The explicit bounded objective \(J\).
- **Secondary metrics:** Conditional extreme-output probability, normalized orientation MSE and output-histogram total variation.

The generator should render an image conditioned on the selected orientation, with the evaluation also checking whether the rendered object actually exhibits that orientation.

---

# Comparative assessment

| Criterion | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Channel structure | Erasure memory | Joint delay distribution | Erasure versus flips |
| AI decision | Representation cardinality | Neural computation trajectory | Generative conditioning |
| Matched quantity | Reliability and capacity | Entire marginal delay law | Capacity |
| Feedback bits | 0 | 0 | 0 |
| Pilot bits | 0 | 0 | 0 |
| Exact unrestricted finite search | Yes | Yes, under local query contract | Yes, with randomized-policy bounds |
| Strongest classical threat | Joint source–channel coding | Centralized Polar transform | Distribution-preserving decoding |
| Main experimental risk | Small absolute adaptation gain | Architectural assumptions | Dependence on distribution objective |

## Recommended priority

**First — Proposal 1.** The cleanest counterexample. The cardinality reversal survives exhaustive coding optimization, requires no special receiver architecture and has a direct visual representation-learning experiment.

**Second — Proposal 3.** The strongest generative-AI research direction. It produces a substantial conditioning-policy reversal at exactly matched capacity and explicitly defeats posterior sampling under its stated objective.

**Third — Proposal 2.** The most interesting causal computation problem, with a particularly useful negative result. Its centralized Polar counterexample precisely identifies when the research claim ceases to hold.

The central finding across all three proposals is that **average channel quality is insufficient to select the optimal semantic decision, even when transmission rate, feedback, receiver resources and task loss are tightly controlled.**