# Round 6 — Track B: When should the channel change what AI represents?

My strongest recommendation is **Proposal 3, followed by Proposal 1**. Both admit continuous, finite-bit counterexamples with substantial mathematical separation from channel-independent representations. Proposal 2 has an elegant mechanism but faces a particularly strong classical coding competitor.

| Rank | Scientific question | What the channel changes | Controlled mathematical result |
|---|---|---|---|
| **1** | **The cost of being wrong about the next update** | Whether to encode present appearance or predictive dynamics | ≥7.6% reduction in cumulative MSE at 480 total bits |
| **2** | **When the first 128 bits become a liability** | Which task receives the first representation | ≥19.7% reduction in weighted MSE at 128–256 bits |
| **3** | **When two descriptions should agree or disagree** | Whether two latent streams are independently meaningful or complementary | ≥0.8% reduction in unconditional MSE at 512 bits, with a much larger change in decomposition |

These are **analytical results I derived and numerically checked for the controlled source models below**. They are existence results, not measured neural-network improvements.

## One important scientific boundary

An unrestricted progressive encoder that receives the same channel history and can change every transmitted bit can implement any proposed switching encoder. Strictly outperforming that entire class is mathematically impossible.

The meaningful research objective is therefore to establish two separate results:

1. **Representation necessity.** Prove that even an optimal channel-independent representation incurs unavoidable regret, while granting its decoder complete causal history and allowing arbitrary nonlinear coding.
2. **Neural advantage.** Establish experimentally whether learning the representation provides additional value over equally informed classical adaptive coding, including adaptive PCA-VQ, scalable coding, MDS and multiple-description coding.

The first result establishes the phenomenon. The second determines whether it deserves a channel-adaptive AI thesis.

All three proposals use packet-level channels, existing transport ACKs, fixed-length payloads and identical transmission schedules. Each transmitted bit occupies one binary-input channel use at fixed energy. No representation receives extra feedback, pilots, retransmission opportunities or uncharged mode headers.

---

# Proposal 1 — When the first 128 bits become a liability

## 1. Title and scientific question

**Channel-predictive non-refinability of continuous multi-task representations**

*When a communication session may terminate early, can predicting its duration make the optimal first 128 bits fundamentally incompatible with the representation needed when 256 bits arrive?*

### Three-minute explanation

Imagine a robot sending visual information to a remote AI system.

If communication stops early, the receiver must perform an immediate fallback task, such as estimating nearby geometry. If communication continues, it primarily needs detailed semantic understanding.

A progressive representation assumes that the information useful at low rate remains a good foundation at high rate.

But what happens when the additional bits change **which task matters**, and the first 128 bits have already consumed most of the available budget encoding information for the wrong task?

The research question is whether the sender should predict the likely communication horizon and change what it encodes first.

## 2. Information and decision structure

| Component | Specification |
|---|---|
| Source | Continuous visual representation containing geometry-sensitive and semantic-sensitive information |
| Sender observes | Current image, both task requirements, previous transport ACK sequence |
| Receiver observes | Received packets, erasure/truncation events and identical transport history |
| Channel | First 128 bits arrive, second 128 bits may be truncated or erased |
| AI decision | Select the first-packet latent subspace and its quantization allocation |
| Wrong decision | Irrecoverable expenditure of first-packet capacity on the less valuable task |

Let \(H\) denote a predictor derived deterministically from existing ACK history.

Consider two history classes:

| History | Probability | Probability of early termination |
|---|---:|---:|
| Fragile \(H_F\) | 0.25 | 0.94 |
| Stable \(H_S\) | 0.75 | 0.02 |

The marginal early-termination probability is exactly 0.25.

Compare this with a channel where those same history classes exist but each has termination probability 0.25.

Both channels have:

- 256 attempted bits.
- 224 expected received bits.
- The same distribution of received lengths.
- The same ACK overhead.

Only the predictive value of history changes.

The receiver can know the exact remaining channel outcome once decoding occurs. It cannot recover unused source information from the first packet.

## 3. Core phenomenon and quantitative prediction

### A continuous Gaussian counterexample

Let

\[
A,B\overset{\mathrm{ind}}{\sim}\mathcal N(0,I_n),
\qquad n=128.
\]

Define normalized reconstruction errors

\[
D_A=\frac1n\mathbb E\|A-\hat A\|^2,
\qquad
D_B=\frac1n\mathbb E\|B-\hat B\|^2.
\]

Both tasks always have positive importance:

\[
L_{\text{short}}=D_A+\frac1{16}D_B,
\]

\[
L_{\text{long}}=D_B+\frac1{16}D_A.
\]

This represents a predetermined fallback-versus-completion utility. The utility functions remain identical across all channel experiments.

### Why arbitrary progressive coding encounters a limit

Let \(M_1\) be any history-independent first packet and define

\[
a=\frac{I(A;M_1)}n.
\]

The Gaussian rate-distortion bound and independence give

\[
L_{\text{short}}\geq
4^{-a}+\frac1{16}4^{-(1-a)}.
\]

After receiving both packets, the information already allocated to \(A\) cannot be removed from the joint message. Consequently,

\[
L_{\text{long}}\geq
4^{-(2-a)}+\frac1{16}4^{-a}.
\]

Optimizing the weighted sum over every possible first-packet allocation gives

\[
\boxed{L_{\text{fixed}}\geq0.245566.}
\]

This bound applies to arbitrary nonlinear, stochastic, jointly optimized progressive representations, including idealized Matryoshka encoders whose first message is independent of the history.

A history-conditioned encoder can instead:

- In fragile history, encode \(A\) first and \(B\) second.
- In stable history, use both packets to encode \(B\).

Using finite-dimensional spherical vector-quantization bounds gives the following results.

| First / total bits | Fixed-prefix lower bound | Switching achievable upper bound | Guaranteed relative improvement |
|---|---:|---:|---:|
| 32 / 64 | 0.24557 | 0.22879 | 6.8% |
| 64 / 128 | 0.24557 | 0.20776 | 15.3% |
| **128 / 256** | **0.24557** | **0.19700** | **19.7%** |
| 256 / 512 | 0.24557 | 0.19141 | 22.0% |

The separation survives increasing total bitrate while holding bits per effective source dimension constant.

**The interesting neural prediction:** representation-switching gains should depend jointly on the predictability of the horizon and the misalignment between the two tasks' informative subspaces.

The classical foundation is successive refinement and its rate-distortion compatibility condition. Vector sources with individual distortion criteria are already known to exhibit failures of refinability. The opportunity is to understand their consequences for predictive neural transmission at finite rates. [Equitz and Cover](https://isl.stanford.edu/~cover/papers/paper94.pdf) · [Vector successive refinement](https://iris.unimore.it/handle/11380/1202698) · [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147)

## 4. Two competing explanations

### H1 — History-dependent representation switching is necessary

Different tasks require sufficiently incompatible source information. The sender should select different compression directions before transmitting the first packet.

A neural encoder may exploit sample-dependent task overlap. For instance, geometry and semantics may share information in structured indoor scenes while requiring distinct features around ambiguous object boundaries.

### H2 — Adaptive progressive coding captures everything

An equally informed system using:

- A history-conditioned Matryoshka encoder.
- Learned feature reordering.
- Task-weighted PCA followed by optimized VQ.
- Jointly optimized progressive residual quantization.
- Equal-resource unequal error protection.

achieves the same performance.

If this happens, the Gaussian result remains meaningful, but the case for a new neural architecture weakens substantially.

## 5. Decisive mechanistic intervention

**Randomly permute the association between historical ACK sequences and future session lengths.**

Keep every source, ACK sequence, realized truncation, packet budget and task requirement.

The sender loses predictive information while all other distributions remain unchanged.

Measure

\[
G_{\text{history}}
=
L_{\text{shuffled history}}
-
L_{\text{correct history}}.
\]

Then repeat on increasingly aligned task pairs.

H1 predicts:

- Large gains for predictable horizons and incompatible tasks.
- Vanishing gains as historical predictability disappears.
- Vanishing gains as the two tasks become identical.

That final negative control is particularly important. A model that still benefits substantially when both tasks are identical may simply have a weaker progressive baseline.

## 6. Cheapest falsification experiment

**No neural codec training initially.**

1. Extract frozen DINOv2 or Swin features.
2. Fit two linear task heads for depth and semantic segmentation.
3. Measure the overlap between their predictive subspaces.
4. Quantize at 32, 64, 128, 256 and 512 bits using product quantization.
5. Compare a globally optimized prefix against history-conditioned projections and bit allocations.
6. Include two separately optimized per-history progressive codecs as the strongest practical baseline.

For an initial go/no-go decision, I would require a reproducible improvement of at least **5% in normalized weighted loss** over the best fixed progressive representation and a measurable remaining gap over adaptive linear coding.

If only the first condition holds, investigate the information-theoretic phenomenon before investing in neural training.

## 7. Dataset and independently verifiable evaluation

**[NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)** provides 1,449 densely labeled RGB-depth pairs from 464 indoor scenes, with semantic annotations and measured depth.

| Evaluation component | Specification |
|---|---|
| Independent source unit | Physical scene |
| Input | RGB image |
| Geometry ground truth | Raw valid projected depth measurements |
| Semantic ground truth | Human-annotated semantic labels |
| Geometry metric | MSE in metres squared and RMSE |
| Semantic metric | Pixel cross-entropy and mIoU |
| Statistical testing | Paired scene-level bootstrap |

Normalize both losses using constants established on the training split. Report each component separately alongside the weighted aggregate.

### Principal risk

The analytical example relies on substantial task-priority differences between short and long sessions. If the intended application has identical terminal utility regardless of received length, this example alone does not establish non-refinability.

That is precisely why Proposal 3 is my preferred thesis direction.

---

# Proposal 2 — When two descriptions should agree or disagree

## 1. Title and scientific question

**Channel-coupling-dependent decomposition of neural representations**

*When two unequal transmission links have unchanged individual reliability, can changing only their joint failure pattern force a neural encoder to switch between independently meaningful descriptions and mutually dependent latent components?*

### Three-minute explanation

Suppose a source can transmit information over two links.

Sometimes exactly one link usually survives. Then each transmitted description should independently convey a coherent representation.

Sometimes the links succeed together. Then encoding the same information twice wastes capacity. One link should establish a representation and the other should encode complementary detail.

Crucially, both links can have exactly the same individual reliability in these two situations.

The AI problem is deciding **which information should be shared, which should be independently recoverable, and which should be interpretable only through another latent**.

## 2. Information and decision structure

| Component | Specification |
|---|---|
| Source | Continuous visual or multimodal latent |
| Link 1 | 224 bits, success probability 0.6 |
| Link 2 | 288 bits, success probability 0.4 |
| Sender observes | Source and previous paired transport outcomes |
| Receiver observes | Actual arrival pattern and shared transport history |
| AI decision | Degree of redundancy, latent overlap and conditional dependence |
| Wrong decision | Duplicating scarce information or producing an unusable conditional residual |

Let \(q=P(S_1=1,S_2=1)\).

| Outcome | Complementary failures \(q=0\) | Coupled failures \(q=0.4\) |
|---|---:|---:|
| Only link 1 arrives | 0.6 | 0.2 |
| Only link 2 arrives | 0.4 | 0 |
| Both arrive | 0 | 0.4 |
| Neither arrives | 0 | 0.4 |

In both cases,

\[
\mathbb E[R_{\text{received}}]
=0.6(224)+0.4(288)
=249.6\text{ bits}.
\]

Both links transmit simultaneously. No current-packet ACK is available before the two representations are chosen.

Past paired ACKs identify or predict the operating regime. The analytical endpoint initially assumes accurate regime identification, followed by experiments with imperfect predictions.

## 3. Core phenomenon and quantitative prediction

Consider a standard Gaussian source of dimension 256 and normalized MSE.

The per-dimension rates are

\[
R_1=0.875,\qquad R_2=1.125.
\]

The point-to-point Gaussian distortion limits are

\[
D_1^*=0.29730,\qquad
D_2^*=0.21022.
\]

The joint distortion limit is

\[
D_{12}^*=0.0625.
\]

### Regime A — Exactly one link survives

Both descriptions should independently approach their respective point-to-point optima.

For Gaussian multiple-description coding, simultaneously optimizing both side descriptions constrains how good their joint reconstruction can become.

### Regime B — Link 2 never survives alone

The second link should instead act as a refinement of the first.

In the ideal Gaussian rate-distortion limit, the encoder can simultaneously attain

\[
D_1=0.29730,\qquad D_{12}=0.0625.
\]

The wide link no longer needs a good standalone reconstruction.

This establishes a qualitative flip in the optimal decomposition despite identical marginal reliability.

The underlying tradeoff is classical Gaussian multiple-description coding. Deep multiple-description image coders already exist, so a thesis must investigate conditional representation structure beyond simply learning two encoders. [Goyal's multiple-description survey](https://vivekgoyal.org/documents/Goyal_SigProcMag2001_MD.pdf) · [Ozarow-type outer bounds](https://people.lids.mit.edu/yp/homepage/data/isit18_ozarow.pdf) · [Deep multiple-description coding](https://arxiv.org/abs/1811.01504)

### Finite-bit check

For equal occurrence of the two regimes, I obtain the following conservative bounds using Gaussian multiple-description converses and finite spherical quantization.

| Encoder | Unconditional normalized MSE |
|---|---:|
| Any fixed pair of descriptions | ≥0.38619 |
| Regime-conditioned pair | ≤0.38304 |

This gives a guaranteed finite-dimensional separation of approximately **0.8%**.

The unconditional figure includes complete outages. The modest size matters. It suggests that Gaussian redundancy adaptation alone may offer insufficient practical benefit for a thesis.

### The deeper AI hypothesis

Real neural latents have conditional dependencies that are poorly represented by global Gaussian descriptors.

For example, one description could represent object pose and geometry, while another represents texture in a pose-normalized coordinate system. If the geometry description disappears, the texture residual may become ambiguous even if many bits arrive.

The prediction is that **the usefulness of independent versus conditional representations will vary substantially by source instance**, creating an advantage over globally optimized statistical multiple-description coding.

## 4. Two competing explanations

### H1 — Channel dependence changes the best latent factorization

Joint failure structure determines whether meaningful source information should be independently encoded or represented through conditional generation.

A neural encoder should condition the latent dependency structure on both the channel regime and source content.

### H2 — Classical multiple-description coding is sufficient

An equally informed combination of:

- Optimized Gaussian or transform multiple-description coding.
- Multiple-description lattice VQ.
- Adaptive shared-base and private-refinement coding.
- MDS or replication with unequal error protection.
- A learned multiple-description codec conditioned on the same ACK statistics.

captures essentially all available improvement.

This is the strongest threat to Proposal 2.

**A general neural multiple-description codec already includes the proposed switching mechanism.** The scientific contribution must therefore identify when a particular source-dependent factorization is necessary or more efficient.

## 5. Decisive mechanistic intervention

**Change only the pairing of successful transmissions across the two links.**

Generate two fixed binary success sequences with marginal success counts of 60% and 40%.

Permute their alignment to sweep

\[
q\in\{0,0.05,0.10,\ldots,0.40\}.
\]

Keep the transmitted bits, energies, marginal delivery statistics and source examples identical.

For every codec, measure

\[
D_1,\quad D_2,\quad D_{12},\quad D_{\varnothing}.
\]

Also measure each latent's ability to predict pose, shape and appearance independently using frozen probes.

The decisive signature is a **systematic deterioration in standalone link-2 reconstruction accompanied by improved joint reconstruction and lower expected loss** as \(q\) increases.

That identifies an actual change in decomposition.

## 6. Cheapest falsification experiment

Use frozen DINOv2 features and four small coding families.

1. Independently optimized quantizers.
2. Orthogonally split PCA features.
3. Base-plus-residual quantization.
4. Correlated multiple-description quantization with optimized redundancy.

Enumerate the entire redundancy allocation for each \(q\).

Then test whether conditioning the allocation on simple source properties, such as pose uncertainty or feature anisotropy, improves performance over the best global allocation.

Only after this test would I introduce learned conditional generators or a small flow-matching decoder.

**Stop rule:** If adaptive classical multiple-description coding explains virtually the entire improvement, discontinue the neural decomposition direction. The analytical existence result by itself is insufficient.

## 7. Dataset and independently verifiable evaluation

**[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)** is unusually suitable because its 11,788 images include annotations for 15 part locations, 312 attributes and object bounding boxes, with segmentation masks also available.

| Evaluation component | Specification |
|---|---|
| Independent source unit | Distinct photograph, with near-duplicates grouped |
| Geometry | Visible-part coordinate MSE normalized by bounding-box diagonal squared |
| Shape | Mask IoU and pixelwise Brier score |
| Appearance | Mean attribute log-loss |
| Joint quality | Predeclared weighted normalized loss |
| Generalization | Additional species-disjoint evaluation |

Use ground-truth annotations for scoring. Frozen neural embeddings can supply training features and diagnostic probes, but should not be the sole evaluation target.

### Principal risk

This proposal is close to established multiple-description coding. Its best research opportunity is **content-dependent conditional representation under changing channel coupling**, especially when the latent variables have meaningful geometric dependencies.

---

# Proposal 3 — The cost of being wrong about the next update

## 1. Title and scientific question

**Predictive representation hedging against abrupt communication blackouts**

*When two channels deliver exactly the same number of packets and have identical reliability at every future time, can their different blackout structure force an AI encoder to switch from describing the present to representing future dynamics?*

### Three-minute explanation

A remote robot transmits a representation of a moving object.

If another update is likely to arrive soon, accurately describing the object's current position is valuable.

If a long communication blackout may begin immediately, the receiver needs enough information to predict the object's future trajectory. Velocity, acceleration and interaction cues become more valuable.

Now make the comparison unusually strict.

Both channels deliver the same total number of packets. Every individual future transmission has the same success probability under both channels.

The only difference is whether losses cluster.

Can the sender use existing ACK history to recognize this danger and encode a different predictive representation **before** the blackout begins?

## 2. Information and decision structure

At \(t=0\), the sender has observed the source's past trajectory and current state. A 32-bit packet is successfully delivered.

There are 14 subsequent transmission opportunities.

Each packet contains 32 bits, giving

\[
15\times32=\boxed{480\text{ attempted bits}}.
\]

Consider two channel regimes.

| Regime | Possible future success sequences |
|---|---|
| Distributed losses | `10101010101010` or `01010101010101` |
| Abrupt blackout | `11111110000000` or `00000001111111` |

The two phases within each regime are equiprobable.

Both regimes have:

- Exactly seven successful future transmissions.
- Exactly eight successful packets including \(t=0\).
- Exactly 256 delivered bits.
- Success probability \(1/2\) at every future time.
- Identical attempted energy and latency horizon.

The sender observes previous transport history, giving an imperfect prediction of the upcoming regime. It never observes the future phase.

For a concrete controlled experiment:

| ACK-derived history | Frequency | Conditional blackout-regime probability |
|---|---:|---:|
| Low risk | 0.95 | 0.002 |
| High risk | 0.05 | 0.962 |

The overall blackout-regime probability is exactly 0.05.

The receiver receives the same history and immediately knows whether each packet has arrived. It may use an optimal causal Bayesian estimator.

**The AI decision:** how much of the current packet should encode current-state accuracy versus information valuable for future prediction?

**The wrong-decision cost:** errors in predictive variables compound during missing updates.

## 3. Core phenomenon and quantitative prediction

### An exact continuous source model

Consider one spatial coordinate of a moving object,

\[
X_t=U+tV,
\]

where \(U,V\) are independent continuous uniform variables on \([-\sqrt3,\sqrt3]\), each with variance one.

Use cumulative squared trajectory error,

\[
J=\mathbb E\sum_{t=0}^{14}(X_t-\hat X_t)^2.
\]

The distortion function is identical in both channel regimes. There are no task switches or exact-match events.

Let \(T\) be the time of the next successful update.

Before that update, the cost of encoding errors in position and velocity is determined by

\[
Q_H=
\mathbb E\left[
\sum_{t=0}^{T-1}
\begin{pmatrix}
1&t\\
t&t^2
\end{pmatrix}
\middle|H
\right].
\]

For the two pure regimes,

\[
Q_{\text{distributed}}=
\begin{pmatrix}
1.5&0.5\\
0.5&0.5
\end{pmatrix},
\]

\[
Q_{\text{blackout}}=
\begin{pmatrix}
4.5&14\\
14&70
\end{pmatrix}.
\]

The importance of velocity error changes by a factor of

\[
\boxed{70/0.5=140.}
\]

The mean channel reliability has not changed at all.

Even more interestingly, the cross-term changes. The optimal representation should encode different combinations of position and velocity.

### Finite-bit result

Use two independent spatial coordinates, with 16 bits allocated to each coordinate's position-velocity pair per transmission.

A history-independent initial packet has an entropy-based lower bound. A history-conditioned scalar quantizer can change both its allocation and its predictive coordinate transformation.

The result, including conservative bounds on all subsequent reconstruction errors, is:

| Strategy | Cumulative MSE per spatial coordinate, multiplied by \(2^{16}\) |
|---|---:|
| Any history-independent first packet | ≥3.19759 |
| History-conditioned first packet with subsequent refinements | ≤2.95350 |

Therefore,

\[
\boxed{\text{Guaranteed reduction}\geq7.6\%.}
\]

The comparison gives the fixed-first-packet baseline arbitrary subsequent coding and decoding, including full causal adaptation.

The adaptive construction requires only simple scalar quantization and a history-dependent linear transformation.

### Why this is scientifically interesting

Classical sequential coding has already established strong optimality results for homogeneous Gauss–Markov sources under certain packet-erasure conditions, including cases where greedy current-state compression is optimal. [Khina et al., sequential coding with feedback](https://authors.library.caltech.edu/records/5d8b1-t5m45)

The proposed phenomenon arises through a different mechanism. Distinct latent variables have different predictive persistence, and the exchange rate between their present and future value depends on the distribution of the next successful update.

**The neural question is whether an encoder can discover those predictive variables and their channel-dependent value in nonlinear, interacting scenes.**

## 4. Two competing explanations

### H1 — Channel risk changes the sufficient predictive representation

The representation that minimizes present reconstruction error discards variables that become important during long communication gaps.

A learned encoder should transmit different information about:

- Motion direction and acceleration.
- Interaction with nearby agents.
- Occlusion and object permanence.
- Scene constraints.
- Uncertainty about future trajectories.

The value of these variables depends on the entire distribution of update delays.

### H2 — Standard predictive coding and adaptive redundancy suffice

The strongest alternatives are:

- Optimal causal Bayesian filtering.
- Kalman prediction and innovation coding.
- History-conditioned position/velocity bit allocation.
- Adaptive predictive PCA-VQ.
- Reference switching and intra-refresh.
- Streaming FEC, MDS and retransmission.
- A learned progressive predictive encoder with identical ACK access.

A genuinely strong experiment must allow all these baselines to exploit the same future-risk estimate.

The thesis survives if a learned representation captures predictive information missing from optimized classical state-space coding.

## 5. Decisive mechanistic intervention

**Rearrange the timing of losses while preserving the exact number of successes and every individual future success probability.**

Use the two sequence families above.

Then construct matched experiments in which:

- The receiver always receives the complete causal arrival history.
- The sender's association between past ACK history and future regime is shuffled.
- The original future packet traces and source trajectories are preserved.

Measure the first packet's recoverability of position, velocity and longer-term motion using fixed probes.

H1 predicts a shift toward predictive features before high-risk periods, accompanied by substantially lower error during long gaps.

### The essential impossibility control

If an abrupt channel change is genuinely unpredictable from any causal sender observation, no encoder can know it is about to happen.

The optimal policy in that case is a common risk-aware hedge.

The experiment should explicitly measure the transition from that static hedge to history-conditioned switching as predictive information increases.

This avoids attributing gains to impossible advance knowledge of abrupt jumps.

## 6. Cheapest falsification experiment

### Stage A — Exact continuous verification

The uniform-motion construction above requires only elementary probability, scalar quantization and matrix arithmetic.

I have already checked the numerical bounds for this stage.

### Stage B — Real trajectories without neural training

Use observed positions and timestamps to construct:

- Current position.
- Estimated velocity.
- Estimated acceleration.
- Turning rate.
- Relative position to neighboring agents.

Compare:

1. Current-state optimized PCA-VQ.
2. Fixed predictive PCA-VQ.
3. History-conditioned predictive PCA-VQ.
4. Kalman innovation coding with optimized allocation.
5. Equal-resource streaming redundancy.
6. Frozen trajectory embeddings with history-dependent projection.

Use packet budgets of 32, 64, 128 and 256 bits.

Evaluate the full cumulative MSE and the first seven missing-update errors separately.

### Stage C — Only if the classical test succeeds

Train a lightweight neural encoder whose latent selection is conditioned on an estimated distribution

\[
P(T=k\mid H),
\]

where \(T\) is the next successful update time.

The encoder could use a learned trajectory representation or a compact predictive world model. A flow-matching decoder becomes scientifically useful if it improves calibrated predictive distributions under long gaps.

**Stop rule:** If history-conditioned Kalman or predictive PCA-VQ achieves the same results as the learned representation, narrow the project to the discovered analytical mechanism or abandon the neural component.

## 7. Dataset and independently verifiable evaluation

**[Argoverse 2 Motion Forecasting](https://argoverse.github.io/user-guide/tasks/motion_forecasting.html)** provides 250,000 scenarios, each 11 seconds long, with agent positions, headings, velocities and surrounding tracks.

It offers a particularly clean distinction between what the sender has observed and what the receiver must predict.

| Evaluation component | Specification |
|---|---|
| Independent source unit | Scenario, grouped by underlying log where identifiable |
| Sender input | Causal observed trajectory history and available scene context |
| Ground truth | Recorded future agent coordinates |
| Primary metric | Cumulative squared displacement in metres squared |
| Secondary metrics | Average displacement error, final displacement error, maximum gap-conditioned MSE |
| Probabilistic evaluation | Energy score or calibrated predictive log-likelihood |
| Confidence intervals | Paired scenario-level bootstrap |

The receiver should have access to identical static map context under every method. No future trajectory labels may enter the encoder.

A second-stage extension could move from trajectories to compressed visual world-model representations while retaining externally measured motion as the evaluation target.

---

# Technical verification of the finite-rate claims

These calculations are included to distinguish the mathematical witnesses from proposed empirical improvements.

## A. Proposals 1 and 2 — Finite spherical quantization

For a standard Gaussian vector of dimension \(n\), construct a random spherical codebook with \(2^R\) directions.

For a threshold \(t\), a lower bound on the spherical-cap probability is

\[
p_n(t)\geq
\frac{\Gamma(n/2)}
{\sqrt{\pi}\Gamma((n-1)/2)}
\frac{(1-t^2)^{(n-1)/2}}{n-1}.
\]

Consequently, a fixed-radius nearest-direction quantizer exists with normalized distortion bounded by

\[
D(n,R)\leq
1-
\frac{(\mathbb E\|X\|)^2}{n}
\left[
t-(1+t)e^{-2^Rp_n(t)}
\right]_+^2.
\]

A one-dimensional numerical search gives

| Dimension | Bits | Achievable normalized distortion bound |
|---:|---:|---:|
| 128 | 128 | 0.273058 |
| 128 | 256 | 0.070630 |
| 256 | 224 | 0.311579 |
| 256 | 288 | 0.220672 |

For Proposal 1, substituting the first two numbers into the history-conditioned strategy gives the reported bound of approximately 0.19700.

For Proposal 2, let

\[
a=4^{-224/256},\quad b=4^{-288/256},
\quad \delta=ab.
\]

An Ozarow-type Gaussian auxiliary-noise converse gives, for \(s>0\),

\[
D_{12}\geq
\frac{\delta s(1+s)}
{(D_1+s)(D_2+s)-\delta(1+s)}.
\]

Using \(s=0.1\), \(D_1\geq a\) and \(D_2\geq b\), the fixed-pair expected loss satisfies

\[
0.2+0.4D_1+0.2D_2+0.2D_{12}
\geq0.38619.
\]

A spherical base quantizer followed by a spherical residual quantizer gives joint distortion at most approximately 0.07134. Here the residual norm has variance at most one by Gaussian concentration, since distance to a fixed codebook is 1-Lipschitz. [Gaussian Poincaré inequality](https://math.hse.ru/data/2016/11/24/1113029206/Concentration%20inequalities.pdf)

Combining the two regime-specific encoders gives approximately 0.38304.

These random-codebook constructions establish existence. Their exponential codebook sizes make them unsuitable as practical implementations.

## B. Proposal 3 — Finite scalar quantization

For a history-independent initial message, the unconditional pre-update distortion matrix is

\[
\bar Q=
\begin{pmatrix}
1.65&1.175\\
1.175&3.975
\end{pmatrix}.
\]

The Shannon lower bound for the two-dimensional uniform source under quadratic distortion gives

\[
2^{16}J_{\text{fixed}}
\geq
\frac{12}{\pi e}\sqrt{\det\bar Q}
=3.1975928.
\]

For a given history, write its distortion matrix as

\[
Q_H=
\begin{pmatrix}
a&b\\b&c
\end{pmatrix}.
\]

Completing the square reveals the useful predictive coordinate:

\[
a e_U^2+2b e_Ue_V+c e_V^2
=
\left(a-\frac{b^2}{c}\right)e_U^2
+c\left(e_V+\frac bc e_U\right)^2.
\]

Quantize \(U\) first, then quantize

\[
V+\frac bc (U-\hat U).
\]

Use the following allocation.

| History | Position levels | Predictive-coordinate levels | Transformation coefficient \(b/c\) |
|---|---:|---:|---:|
| Low risk | 256 | 256 | 0.82473 |
| High risk | 128 | 512 | 0.20023 |

Both allocations use exactly 16 bits per coordinate pair.

Reserve two levels for coordinate-boundary coverage and refine each quantization cell with another eight bits per variable at the first subsequent success. A conservative bound on remaining errors gives:

| History | Scaled pre-update MSE | Scaled subsequent MSE upper bound |
|---|---:|---:|
| Low risk | 1.72048 | 0.13910 |
| High risk | 23.71432 | 0.02379 |

Thus,

\[
2^{16}J_{\text{adaptive}}
\leq
0.95(1.85958)+0.05(23.73811)
\approx2.95350.
\]

This construction uses continuous source variables, finite scalar quantizers and an imperfect channel predictor. It requires no asymptotically large source block.

---

# Final assessment against the four stress tests

| Stress test | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Immune to zero-pilot receiver CSI | Strong | Strong | **Very strong** |
| Survives continuous graded losses | Proven example | Proven example | Proven example |
| Separation from arbitrary fixed representation | ≥19.7% | ≥0.8% | ≥7.6% |
| Same mean received capacity | Yes | Yes | Yes |
| Identical per-time marginal reliability | Horizon distribution matched | Individual links matched | **Exactly matched** |
| Fixed task objective across decoding outcomes | No | Yes | **Yes** |
| Main lethal baseline | Adaptive progressive VQ | Adaptive multiple-description coding | Adaptive predictive coding |
| Neural advantage demonstrated | Pending | Pending | Pending |
| PhD research potential | High | Moderate | **Highest** |

## My recommendation

I would lead the advisor discussion with **Proposal 3**.

Its central scientific statement is unusually clean:

> Two channels can deliver exactly the same number of bits, with identical reliability at every future transmission, yet require different AI representations of the same source because the temporal arrangement of failures changes the value of predictive information.

It naturally supports a 1–2 year progression.

| Period | Research objective |
|---|---|
| Months 1–3 | Characterize the optimal predictive representation for finite-rate continuous dynamical sources |
| Months 4–6 | Establish the effect on real trajectories against optimized classical predictors |
| Months 7–12 | Learn history-conditioned representations of nonlinear motion and interacting agents |
| Months 13–18 | Extend to visual predictive latents, generative decoding and imperfect regime forecasting |
| Months 19–24 | Characterize when adaptive representation learning provides value beyond adaptive conventional coding |

A strong working thesis title would be:

**Channel-Adaptive Predictive Representations for AI Systems under Temporally Correlated Communication Failures**

The central research object is the information an AI system should preserve when it does not know how long that information must remain useful. That gives the channel a direct influence on source representation learning while keeping the entire project within manageable communication models.