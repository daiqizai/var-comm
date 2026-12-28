# R25-C — Channel-Adaptive AI Decisions Under Equal Average Reliability

Four independent research proposals, developed from first principles without accessing files, running Git commands, or assuming any existing dataset, checkpoint, or experimental result.

The common scientific criterion is **decision reversal under matched average reliability**. For channel conditions \(c_1,c_2\), seek AI policies satisfying

\[
\bar R(c_1)=\bar R(c_2),
\qquad
a^*(c_1)\neq a^*(c_2),
\]

with measurable excess loss from applying the wrong policy. Each proposal includes a baseline capable of falsifying its central claim.

---

## R25-C1 — When Should Neural Descriptions Duplicate Information?

**Research question.** Should a neural image encoder produce individually useful descriptions or jointly efficient complementary descriptions when packet survival becomes correlated?

### 1. Core phenomenon or prediction + 4-part contract

Transmit two equal-sized neural descriptions per image.

| Channel | Both arrive | Exactly one arrives | Neither arrives |
|---|---:|---:|---:|
| Joint survival | 50% | 0% | 50% |
| Alternating survival | 0% | 100% | 0% |

Every packet has identical marginal erasure probability \(0.5\). Both channels deliver exactly one packet on average.

**Prediction.** Joint survival favors complementary representations with minimal redundancy. Alternating survival favors independently decodable descriptions that duplicate essential semantic information.

A minimal analytical example uses two independent bits \(A,B\) with unequal distortion weights \(w_A>w_B\). Sending \((A,B)\) is optimal under joint survival, while sending \((A,A)\) is optimal under alternating survival.

| Contract | Specification |
|---|---|
| Who observes what | Encoder and decoder observe historical packet ACK patterns. |
| When | Before encoding the current image, using completed previous transmissions within a persistent channel regime. |
| AI decision | Allocate RVQ tokens or learned latent dimensions between shared semantic content and complementary detail. |
| Wrong-decision cost | Unnecessary redundancy reduces joint reconstruction quality, while excessive complementarity destroys single-packet semantic usability. |

### 2. Two competing explanations

- **H1 — Representation geometry matters.** Survival dependence changes the optimal redundancy structure inside the learned representation.
- **H2 — Conventional protection suffices.** A fixed scalable representation combined with packet rearrangement or erasure coding achieves equivalent performance.

### 3. Decisive discriminating intervention

Train a conditional multiple-description codec across a continuum of packet-survival correlations while holding marginal erasure probability, transmitted bytes and decoding capacity constant.

Compare:

- Correctly conditioned adaptive encoder.
- Best fixed redundancy allocation selected on balanced development channels.
- Shuffled historical channel conditions.
- Fixed representation with adaptive packet protection.

Evaluate the **crossed-policy matrix** by deploying each channel-specialized encoder on both channel distributions.

The decisive evidence is a reversal in the preferred representation, followed by residual adaptive gains after conventional protection is optimized.

### 4. Cheapest lethal counterexample / strong baseline

Use a fixed progressive neural codec with exhaustive small-block repetition and MDS protection allocations under identical byte budgets.

Additionally test cross-image interleaving under the same latency allowance. If it removes the correlation advantage, the phenomenon requires a genuinely short decoding deadline.

### 5. Ideal data and evaluation

- **Dataset:** DIV2K for reconstruction and MS COCO for semantic preservation.
- **Metrics:** Expected LPIPS, PSNR, downstream detection mAP and single-description reconstruction loss.
- **Independent units:** Original source images, with repeated channel realizations nested within each image.

**PhD-scale extension.** Establish how learned description redundancy should vary with source complexity, survival correlation, decoding deadline and semantic importance.

---

## R25-C2 — Should a Generative Receiver Trust Apparent Visual Changes?

**Research question.** Can identical average SNR require opposite decisions about whether an observed visual difference represents genuine scene change or channel corruption?

### 1. Core phenomenon or prediction + 4-part contract

Transmit aligned latent representations of two observations of the same scene:

\[
y_1=z_1+n_1,\qquad y_2=z_2+n_2,
\]

where

\[
\operatorname{Var}(n_1)=\operatorname{Var}(n_2)=\sigma^2,
\qquad
\operatorname{Corr}(n_1,n_2)=\rho.
\]

Compare \(\rho=+0.8\) and \(\rho=-0.8\).

Both channels have identical per-symbol SNR and identical noise covariance eigenvalues. However,

\[
\operatorname{Var}(n_2-n_1)=2\sigma^2(1-\rho).
\]

The difference observation is **nine times noisier** under negative correlation.

**Prediction.** A generative receiver should preserve subtle observed changes under positive correlation and demand stronger evidence before reconstructing those changes under negative correlation.

| Contract | Specification |
|---|---|
| Who observes what | Receiver observes paired noisy latents and estimates correlation from previously completed known-symbol observations. |
| When | Correlation estimate is available before decoding the current pair. No clean current latent is available. |
| AI decision | Adjust temporal consistency, change-sensitive attention or conditional flow-matching guidance. |
| Wrong-decision cost | Suppressing genuine changes produces false negatives. Trusting corrupted differences produces hallucinated changes and false alarms. |

### 2. Two competing explanations

- **H1 — Generative inference must adapt.** Channel covariance changes how the learned visual prior should interact with observation evidence.
- **H2 — Linear preprocessing suffices.** Covariance-aware whitening or conventional joint denoising followed by a fixed visual model captures the entire benefit.

### 3. Decisive discriminating intervention

Use identical source pairs and matched noise-energy distributions under opposite correlations.

Compare:

- Correlation-conditioned generative decoder.
- Best fixed temporal-consistency strength selected on development data.
- Shuffled correlation conditioning.
- Covariance-aware linear preprocessing followed by the same fixed decoder.
- A fixed decoder receiving both observations without explicit correlation information.

Construct a controlled subset containing subtle genuine changes and visually similar unchanged regions.

Measure whether the same observed difference magnitude should trigger different change decisions under the two channel conditions.

### 4. Cheapest lethal counterexample / strong baseline

Transform observations into sum and difference components:

\[
y_+=\frac{y_1+y_2}{\sqrt2},
\qquad
y_-=\frac{y_2-y_1}{\sqrt2}.
\]

Apply independent variance-aware denoising to each component before a frozen change detector.

If this matches the learned adaptive decoder, the proposed generative-model contribution is weak.

### 5. Ideal data and evaluation

- **Dataset:** LEVIR-CD for bitemporal building-change detection.
- **Metrics:** Change-class F1, false-positive rate, missed-change rate, calibrated change probability and reconstruction error within changed regions.
- **Independent units:** Geographically separated original scene pairs, grouping overlapping crops together.

**PhD-scale extension.** Develop channel-conditioned generative inference that distinguishes observation uncertainty from genuine semantic novelty, with explicit hallucination control.

---

## R25-C3 — What Should One Feedback Bit Mean?

**Research question.** When the receiver privately knows its downstream task, should the meaning of a single feedback bit depend on which semantic information the forward channel tends to preserve?

### 1. Core phenomenon or prediction + 4-part contract

Consider three independently packetized semantic streams \(A,B,C\). Exactly one initial packet survives. The receiver privately selects a uniformly distributed query requesting one of the three streams.

The receiver can send **one reliable feedback bit**, after which the transmitter sends one reliable repair packet.

| Channel regime | \(P(A\text{ survives})\) | \(P(B\text{ survives})\) | \(P(C\text{ survives})\) |
|---|---:|---:|---:|
| \(c_A\) | 0.90 | 0.05 | 0.05 |
| \(c_B\) | 0.05 | 0.90 | 0.05 |
| \(c_C\) | 0.05 | 0.05 | 0.90 |

Every regime has identical initial erasure rate \(2/3\), identical realized throughput and identical feedback and repair budgets.

**Prediction.** In \(c_A\), the feedback vocabulary should primarily distinguish requests for \(B\) versus \(C\). In \(c_B\), it should distinguish \(A\) versus \(C\). The semantic meaning of the feedback alphabet changes.

| Contract | Specification |
|---|---|
| Who observes what | Receiver knows its private query and actual surviving packet. Transmitter knows all source streams and historical survival frequencies. |
| When | Historical conditions are known before transmission. The receiver chooses its bit after initial reception. The transmitter chooses repair content after receiving that bit. |
| AI decision | Jointly adapt the receiver's binary request quantizer and transmitter's conditional semantic repair generator. |
| Wrong-decision cost | The feedback bit distinguishes irrelevant requests while merging queries requiring incompatible repairs. |

The transmitter never receives the current erasure mask through an additional acknowledgment.

### 2. Two competing explanations

- **H1 — Feedback semantics must adapt.** The optimal partition of receiver-private information changes with the distribution of available side information.
- **H2 — Universal repair coding suffices.** A fixed pair of repair functions, combined with a receiver that chooses between them intelligently, eliminates the need for channel-conditioned feedback semantics.

### 3. Decisive discriminating intervention

Begin with three independent binary attributes and enumerate deterministic feedback and repair functions.

Compare:

- Channel-conditioned feedback and repair functions.
- Best fixed pair of repair functions selected on development regimes, allowing the receiver to exploit its actual side information.
- Shuffled historical channel conditions.
- Adaptive repair with fixed feedback semantics.
- Adaptive feedback with fixed repair functions.

Then replace binary attributes with learned semantic embeddings and limited-size repair packets.

The key experiment isolates how much gain comes from changing the feedback vocabulary itself.

### 4. Cheapest lethal counterexample / strong baseline

Exhaustively enumerate Boolean repair functions, including XOR combinations and nonlinear alternatives.

Also test simple channel-dependent relabeling of fixed semantic streams. If permutation alone achieves the learned system's performance, a sophisticated neural feedback mechanism is unnecessary for that setting.

### 5. Ideal data and evaluation

- **Dataset:** Fashion-MNIST triplets with independently sampled images and balanced binary attribute queries, followed by CelebA for correlated semantic attributes.
- **Metrics:** Requested-attribute accuracy, conditional query error, worst-query accuracy and regret relative to a full-feedback oracle.
- **Independent units:** Disjoint source triplets for the controlled experiment and held-out identities for CelebA.

**PhD-scale extension.** Investigate task-aware feedback quantization under correlated semantics, uncertain channel persistence and increasingly constrained interactive communication.

---

## R25-C4 — When Should an AI Receiver Stop Waiting?

**Research question.** Should two receivers with identical current prediction confidence and identical average packet reliability make opposite decisions about whether to wait for additional evidence?

### 1. Core phenomenon or prediction + 4-part contract

Consider streaming video recognition over a symmetric two-state packet channel.

| Channel | \(P(\text{loss}_{t+1}\mid\text{loss}_t)\) | Stationary loss rate |
|---|---:|---:|
| Persistent outages | 0.9 | 0.5 |
| Alternating reception | 0.1 | 0.5 |

Suppose the current packet is lost. The next packet succeeds with probability \(0.1\) or \(0.9\), respectively.

Let receiving the next packet reduce expected task loss by \(\Delta\), with waiting cost \(\lambda\). In a one-step decision,

\[
\text{Wait iff}\quad
P(\text{success}_{t+1}\mid h_t)\Delta>\lambda.
\]

For \(\Delta=0.2\) and \(\lambda=0.05\):

- Persistent outages favor **immediate prediction**.
- Alternating reception favors **waiting**.

The current semantic confidence and average channel reliability are identical.

| Contract | Specification |
|---|---|
| Who observes what | Receiver observes arrived video features, current predictive uncertainty and historical arrival indicators. |
| When | Immediately after processing slot \(t\), before observing any future transmission outcome. |
| AI decision | Commit to a classification or continue collecting semantic evidence. |
| Wrong-decision cost | Premature commitment increases classification errors. Excessive waiting incurs latency without useful evidence. |

### 2. Two competing explanations

- **H1 — Channel-aware value of information matters.** Optimal stopping depends jointly on semantic uncertainty, expected future evidence and channel persistence.
- **H2 — Prediction confidence is sufficient.** A calibrated confidence threshold or simple timeout captures nearly all achievable utility.

### 3. Decisive discriminating intervention

Replay identical video prefixes and identical current reception outcomes under matched-average channel regimes, varying only the historical evidence about future packet availability.

Compare:

- Learned causal channel-aware stopping.
- Best fixed confidence threshold and timeout selected on development data.
- Shuffled channel histories across matched semantic states.
- A causal empirical Markov estimator combined with a one-step expected-gain rule.
- Full-horizon dynamic programming on a discretized small-scale problem.

Hold the offered transmission schedule fixed across policies so stopping does not silently change the available channel budget.

### 4. Cheapest lethal counterexample / strong baseline

Estimate transition probabilities directly from previously observed packet arrivals and combine them with a calibrated prediction of next-frame utility.

If this simple causal rule matches learned sequential stopping, the neural policy needs stronger justification through multi-step dependencies or source-dependent evidence acquisition.

### 5. Ideal data and evaluation

- **Dataset:** EPIC-KITCHENS-100 for streaming egocentric action recognition, with UCF101 as a cheaper initial experiment.
- **Metrics:** Expected classification loss plus latency cost, accuracy–latency Pareto frontier, deadline violation rate and stopping regret.
- **Independent units:** Held-out participants or original video groups, keeping overlapping temporal windows together.

**PhD-scale extension.** Develop sequential semantic decision policies that jointly model future evidence quality, channel memory and irreversible decision costs.

---

## Comparative assessment

| Candidate | Adaptive AI decision | Equalized quantity | Main scientific risk |
|---|---|---|---|
| **R25-C1** | Representation redundancy | Marginal erasure rate and expected bytes | Classical erasure coding absorbs the gain |
| **R25-C2** | Generative evidence weighting | SNR and covariance spectrum | Linear covariance processing suffices |
| **R25-C3** | Feedback vocabulary and semantic repair | Exact delivered bytes and feedback budget | Universal repair coding or relabeling suffices |
| **R25-C4** | Sequential stopping | Stationary packet loss rate | Simple empirical stopping rule suffices |

### Recommended research priority

1. **R25-C2 — Strongest generative AI opportunity.** A transparent mathematical mechanism connects channel statistics directly to hallucination and semantic evidence.
2. **R25-C3 — Most distinctive scientific question.** The meaning of limited feedback becomes an adaptive AI decision, with a small analytical experiment available before training.
3. **R25-C1 — Strongest direct DeepJSCC/RVQ fit.** Clear representation-level adaptation with readily interpretable competing baselines.
4. **R25-C4 — Cleanest decision-theoretic foundation.** Particularly attractive if downstream semantic decisions are within the advisor's preferred scope.

These rankings are prospective judgments. The analytical examples establish mechanisms for decision reversal. Whether learned adaptation provides a substantial advantage over the strongest conventional alternatives remains an open experimental question in every candidate.