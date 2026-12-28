# Round 5 — Track C | Temporal Semantic Communication

I would pursue three questions at three different points in a streaming communication system.

| Proposal | Scientific object | What burstiness changes | Research priority |
|---|---|---|---|
| **C1. The Ghost After Recovery** | Generative receiver memory | Which memories should survive recovery | **Highest AI research upside** |
| **C2. The Meaning of Silence** | Event-driven source coding | Which information resolves missed events | **Strongest analytical starting point** |
| **C3. Encoding the Future** | Predictive semantic representation | Which components of motion deserve bits | **Strongest source-modeling opportunity** |

The distinction is fundamental. C1 studies **corruption of internal memory**. C2 studies **ambiguity about whether information existed**. C3 studies **the lifetime of transmitted information**.

I performed two small exact mathematical experiments for C2 and C3. I distinguish those results below from the proposed empirical predictions, which remain untested.

---

# C1. The Ghost After Recovery

### 1. Scientific question

**When does an autoregressive semantic video receiver become trapped in a self-reinforcing hallucination that persists after reliable communication resumes, and can identifying the origin of its memories prevent that failure?**

Imagine two similar-looking cars passing through an intersection. During a communication outage, the generative receiver predicts their trajectories. It accidentally swaps their identities. When packets return, the visual evidence is compatible with both interpretations, so the receiver continues tracking the wrong car with high confidence.

The outage lasted four frames. The semantic error lasted forty.

That separation between **channel recovery time and semantic recovery time** is the central research opportunity.

### 2. Information and decision structure

**Layer 1+2 — Generative state reconstruction and receiver memory management.**

| Component | Available information |
|---|---|
| Sender | Current and previous original frames, causal visual features, object motion |
| Channel | Packet erasures with identical marginal loss rates and different temporal correlation |
| Receiver | Successfully received semantic tokens, previous generated tokens, internal tracking memory, causal channel observations |
| AI decision | Which object memories to preserve, suppress, reconstruct or replace when new evidence arrives |
| Wrong-decision cost | Persistent identity switches, phantom objects, failure to reacquire real objects |

Maintain information about the origin of each memory entry.

- Directly observed semantic evidence.
- Generated predictions during missing observations.
- Later representations conditioned on those predictions.

The third category is particularly important. A newly generated representation may appear reliable while remaining dependent on a previously hallucinated object.

The proposed receiver estimates this dependence and selectively removes contaminated object memories when sufficient new evidence arrives.

This goes beyond existing work on video coding resilience such as [GRACE](https://arxiv.org/abs/2305.12333), and must compete directly with sophisticated memory management approaches such as [SAMURAI](https://arxiv.org/abs/2411.11922) and [SAM2Long](https://arxiv.org/abs/2410.16268).

### 3. Core phenomenon and quantitative prediction

Define the **post-recovery semantic error** following an outage ending at time \(r\).

\[
G_H=\sum_{k=1}^{H}
\mathbf{1}\{\hat I_{r+k}\neq I_{r+k}^{*}\}
\]

Here, \(I^*\) is the correct object identity and \(H\) is a subsequent observation horizon.

Measure this specifically during a controlled interval in which all subsequent packets arrive successfully.

**Predictions to preregister**

At 20% mean erasure probability, comparing dispersed losses against four-to-eight-frame bursts:

- Median identity recovery time increases by at least \(2\times\) under bursts.
- Some incorrect identities remain above 90% predicted confidence.
- Selective memory replacement reduces post-recovery identity error by at least 25% against the strongest equal-bit baseline.
- The improvement concentrates around crossings, occlusion and reappearance.

The deeper prediction is a nonlinear relationship between outage duration and semantic recovery time. Beyond some duration, the receiver's own predictions become sufficiently influential to prevent ordinary observations from correcting its state.

### 4. Two competing explanations

**H1 — Generative memory creates path-dependent errors.**

Two receivers with identical incoming packets and similar confidence can recover differently because their internal histories contain different generated evidence.

**H2 — Ordinary prediction drift and insufficient refresh information explain everything.**

A conventional system can eliminate the problem using:

- H.265 low-delay coding with optimized GOP and inter-frame FEC.
- Independently decodable visual anchors.
- Periodic object-state refresh.
- Calibrated continuous-confidence memory weighting.
- Motion-aware tracking, multiple hypotheses and causal re-identification.

H2 is particularly dangerous because memory filtering is already an established research area.

The proposal survives only if **the causal origin of memory provides useful information beyond confidence, age, motion consistency and alternative tracking hypotheses**.

### 5. Decisive mechanistic intervention

**Change only the receiver's memory write policy during erased frames.**

Run four copies of the same frozen receiver on identical video, packet masks, transmitted representations and recovery observations.

| Receiver | Memory policy |
|---|---|
| A | Write all generated predictions |
| B | Freeze memory during erasures |
| C | Continuously weight writes using calibrated confidence and observation age |
| D | Track dependence on generated predictions and selectively replace affected memories |

Use a separate diagnostic replay in which the memory accumulated during the outage is replaced with the corresponding clean-run memory.

That last intervention is an oracle experiment for establishing causality. It is excluded from deployable performance comparisons.

If replacing memory eliminates the persistent error while the received evidence remains unchanged, memory contamination has a measurable causal effect.

### 6. Cheapest falsification test

**Estimated effort — 3–7 days.**

1. Use a frozen SAM 2-style tracker and pretrained visual encoder.
2. Conceal missing frames with optical-flow extrapolation or a frozen video predictor.
3. Inject controlled outages around object interactions.
4. Replay the different memory write policies.
5. Measure recovery after identical clean observations resume.

Initially use an inexpensive receiver-only experiment. Introduce a real compressed semantic bitstream only if the effect survives.

**Kill the project if** confidence-weighted memory, freezing, or a simple clean-anchor reset removes nearly all the excess recovery error. Also abandon the mechanism if persistent failures are explained predominantly by genuinely ambiguous incoming observations.

### 7. Public dataset and ground truth

**[KITTI Multi-Object Tracking Benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)**

- **License** — [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/index.php).
- **Data** — 21 publicly labeled training sequences and 29 benchmark test sequences, including object tracklets, occlusion and truncation annotations.
- **Independent unit** — Original driving sequence, grouping any sequences from the same underlying drive together.
- **Primary metric** — Post-recovery incorrect identity frames per sequence.
- **Secondary metrics** — HOTA association accuracy, IDF1, identity recovery latency, false-track persistence and confidence calibration.

KITTI is relatively small. Use paired sequence-level statistics and report uncertainty explicitly. A larger replication dataset would be necessary before claiming generality.

**PhD contribution:** A theory and practical architecture for deciding when generative video memory becomes harmful in communication systems, including the conditions under which spending additional bits on anchors is preferable to changing receiver memory.

---

# C2. The Meaning of Silence

### 1. Scientific question

**When a sensor transmits only upon detecting an event, how should it encode a tiny amount of additional information to distinguish a genuinely quiet source from an erased event sequence?**

Consider a wearable sensor that sends a short notification whenever it detects a heartbeat.

The receiver observes silence for two seconds. Several explanations are possible.

- No event occurred.
- One event occurred and its notification was erased.
- Several notifications disappeared during a burst.

Even an exceptionally well-calibrated receiver cannot determine which occurred from silence alone.

The sender has additional knowledge of the event history. What is the most useful compressed description of that knowledge?

### 2. Information and decision structure

**Layer 1+2 — Event-conditioned source representation and causal inference.**

| Component | Available information |
|---|---|
| Sender | Local sensor history, detected event times, event confidence |
| Receiver | Successfully received event notifications, scheduled summary packets, causal timing history |
| Hidden variables | Actual missed events and channel state |
| AI decision | How to summarize recent event history using a fixed number of additional bits |
| Wrong-decision cost | Missed events, invented events, incorrect event timing and persistent state errors |

The sender has no feedback indicating which notifications succeeded.

Every \(K\) event opportunities, it sends a small summary. Candidate representations include event counts, parity, elapsed time since the last event, or a learned representation of the recent event sequence.

The scientific problem is to learn **which event histories need to be distinguishable given the receiver's incomplete observations**.

The ambiguity itself is established in [event-based estimation under packet loss](https://www.sciencedirect.com/science/article/pii/S2405896317301386). The proposed contribution concerns optimal finite-rate descriptions of history under different loss correlation structures.

### 3. Core phenomenon and quantitative prediction

I ran an exact finite-state experiment to check whether the proposed representational effect actually exists.

#### Exact preliminary experiment

Consider four binary event opportunities followed by one mandatory one-bit summary.

The synthetic event process satisfies

\[
P(X_t=1\mid X_{t-1}=0)=0.9
\]

\[
P(X_t=1\mid X_{t-1}=1)=0.
\]

This creates approximately alternating events with occasional omissions. It is an illustrative renewal-like source.

Compare two channel ensembles:

- Exactly four randomly scattered erasures among 20 slots.
- Exactly four consecutive erasures among 20 slots, with a uniformly random cyclic starting position.

Both have exactly 20% loss. The receiver knows the source and channel laws and performs exact Bayesian inference.

I exhaustively enumerated all **128 distinct binary partitions** of the eight feasible event histories, accounting for equivalent bit complements.

The objective is residual conditional entropy of the four-event history.

| One-bit summary | Dispersed loss | Burst loss |
|---|---:|---:|
| Best linear parity over any subset | 0.16886 | 0.18406 |
| Optimal summary for dispersed loss | **0.14995** | 0.19682 |
| Optimal summary for burst loss | 0.25661 | **0.17505** |

Lower is better, in bits per four-event history.

**The optimal semantic description changes with temporal correlation.**

Using the dispersed-loss optimum under burst loss increases residual uncertainty by **12.4%** relative to the burst-optimal description. Applying the burst-optimal summary under dispersed loss increases uncertainty by **71.1%**.

These are exact toy-model calculations, independently checked with a second enumeration. They establish the existence of a representation crossover in this restricted protocol. They do not establish superiority over unrestricted classical coding or real sensor data.

**Real-data prediction:** A learned history summary should achieve at least 10% lower deadline-constrained missed-event error than the strongest classical alternative during bursts, with a smaller advantage under dispersed loss.

### 4. Two competing explanations

**H1 — The optimal summary depends jointly on source dynamics and the temporal channel law.**

A nonlinear history representation can distinguish precisely those source histories that the receiver is most likely to confuse.

**H2 — Classical redundancy and Bayesian event inference are sufficient.**

The lethal baseline includes:

- Optimized parity and interleaved FEC.
- Cumulative event counters with modulo wraparound.
- Delta timestamps and periodic absolute timestamps.
- Repeated event notifications.
- Periodic sampling with no event-triggered transmission.
- Exact hidden Markov or renewal-process filtering over source and channel state.
- A classical entropy-coded event log with bounded decoding delay.

All schemes receive the same transmission opportunities and source information.

A learned summary must also establish an advantage over a classical optimized lookup table wherever exhaustive enumeration remains tractable.

### 5. Decisive mechanistic intervention

**Change only the mapping from recent event history to the summary bits.**

Fix:

- Event detector and event notification schedule.
- Summary transmission times and size.
- Channel realization.
- Receiver inference algorithm and decoding deadline.

Evaluate the summary learned for dispersed loss and the summary learned for burst loss under both conditions.

| Training condition | Test dispersed | Test burst |
|---|---|---|
| Dispersed | Expected optimum | Expected degradation |
| Burst | Expected degradation | Expected optimum |

A meaningful crossover demonstrates a representation-level effect.

For the strongest test, provide the receiver with the true channel transition probabilities. If the gain survives, it cannot be attributed to better channel-state estimation.

### 6. Cheapest falsification test

**Estimated effort — 2–5 days.**

Start with an exact streaming experiment using annotated event times.

1. Quantize time into short intervals.
2. Model event histories with an empirical renewal process.
3. Enumerate small summary codebooks.
4. Run exact Bayesian inference accounting for silent and erased notifications.
5. Compare against optimized event counts, parity and timestamp codes.

Then replace annotation-derived events with a causal frozen detector to measure robustness to detector errors.

The analytical example above has already passed the first existence test.

**Kill the project if** realistic event statistics remove the crossover, modulo event counters achieve equivalent performance, or a periodic classical event code dominates at equal latency and total bits.

### 7. Public dataset and ground truth

**[MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/)**

- **License** — Open Data Commons Attribution License v1.0.
- **Data** — 48 approximately half-hour two-channel recordings from 47 participants, with approximately 110,000 expert-reviewed beat annotations.
- **Independent unit** — Participant. Records 201 and 202 must remain together because they originate from the same participant.
- **Primary metric** — Participant-level event F1 with a predefined timing tolerance and communication deadline.
- **Secondary metrics** — Missed-event run length, false event rate, inter-event interval reconstruction error, posterior log loss and event recovery delay.

Use this as an event-communication benchmark. No clinical performance claims are needed.

**PhD contribution:** A finite-rate theory of resolving event-history ambiguity, scalable learned history encoders and an empirical demonstration of when nonlinear semantic summaries outperform classical redundancy.

---

# C3. Encoding the Future

### 1. Scientific question

**At a fixed communication rate, should a tracking system spend its bits describing an object's current state accurately or describing how that object is likely to evolve before the next successful update?**

A vehicle approaches an intersection.

One packet can communicate its current position extremely precisely. Alternatively, the same bits could describe its position less precisely while also conveying evidence that it is about to turn.

If the next packet arrives immediately, precise position may be most valuable. If four consecutive updates disappear, impending turning behavior may be much more valuable.

The key scientific question is whether **the optimal semantic representation depends on the distribution of time until future information arrives**.

### 2. Information and decision structure

**Layer 1 — Predictive source representation for remote state tracking.**

| Component | Available information |
|---|---|
| Sender | Causal trajectory history, nearby objects, local interaction evidence and map context |
| Receiver | Received motion tokens, previously reconstructed states and the same static map |
| Channel | Identical mean loss rate with different loss-run distributions |
| AI decision | How to divide available bits between current-state precision and predictable future motion |
| Wrong-decision cost | Accumulated position error, wrong maneuver hypotheses and incorrect future occupancy |

The sender produces a compact representation

\[
z_t=Q_\theta(x_{\leq t},c_{\leq t}),
\qquad |z_t|\leq B.
\]

The receiver decodes a distribution over future states from each received representation.

Candidate semantic components include:

- Absolute position.
- Velocity and acceleration.
- Road-relative motion.
- Maneuver probability.
- Interaction-dependent motion.
- Quantized multimodal future trajectories.

The sender never observes actual future ground truth during operation.

Forecast sharing already appears in [collaborative trajectory prediction](https://arxiv.org/abs/2604.22973). The research contribution must concern the optimal finite-rate representation for different stochastic information lifetimes.

### 3. Core phenomenon and quantitative prediction

A simple analytical calculation establishes why equal mean loss is insufficient.

Let \(A\) be the number of consecutive missing updates since the last successful reception. Assume independently quantized position and velocity errors, with a constant-velocity predictor.

\[
D(A)=\sigma_p^2+(A\Delta t)^2\sigma_v^2
\]

Therefore,

\[
\mathbb{E}[D]
=\sigma_p^2+
\Delta t^2\mathbb{E}[A^2]\sigma_v^2.
\]

The value of velocity precision depends on the **second moment of information age**.

I calculated the exact age moments for the same two cyclic 20-slot loss ensembles used in C2.

| Channel ensemble | Loss rate | \(\mathbb{E}[A]\) | \(\mathbb{E}[A^2]\) | \(\mathbb{E}[A^4]\) |
|---|---:|---:|---:|---:|
| Four dispersed erasures | 20% | 0.235 | 0.314 | 0.938 |
| Four consecutive erasures | 20% | 0.500 | 1.500 | 17.700 |

The relative importance of velocity precision increases by **4.78×**.

Under an analogous independent acceleration-error model, the acceleration contribution scales with the fourth moment, which increases by approximately **18.9×**.

This establishes a classical reason to change the representation.

The deeper AI question is whether multimodal, interaction-dependent motion has a similar but richer allocation principle that cannot be captured by derivative quantization.

**Empirical predictions**

At 20% loss, with identical total bits:

- Representations optimized for bursts allocate fewer bits to instantaneous position precision.
- They improve accumulated tracking error during four-to-eight-update outages by at least 15% against optimized classical predictors.
- Their largest advantage arises during turning, yielding, merging and interaction-dependent braking.
- Their advantage decreases or reverses on straight, constant-speed trajectories.

### 4. Two competing explanations

**H1 — Nonlinear future motion contains compressible predictive information unavailable from ordinary kinematic states.**

The sender can communicate evidence of future trajectory branches more efficiently than the receiver can infer them from past quantized states.

**H2 — Classical age-weighted predictive coding is sufficient.**

The strongest alternative should include:

- Optimally bit-allocated position, velocity and acceleration.
- Kalman and interacting multiple-model filters.
- Map-constrained motion propagation.
- PCA or DCT compression of predicted trajectories.
- Vector quantization of polynomial or spline coefficients.
- Periodic absolute states, differential updates and inter-packet FEC.
- A pretrained trajectory predictor at the receiver using continuously calibrated uncertainty.

Crucially, the classical predictive codec receives the same causal sender-side forecast information as the learned codec.

If the proposed method only discovers that velocity becomes more important during long outages, the analytical baseline has already explained the result.

### 5. Decisive mechanistic intervention

**Change only the horizon weighting used to construct the motion codebook.**

Use one frozen causal trajectory forecaster and identical codebook sizes.

Train or construct alternative representations using

\[
\mathcal L(Q)=
\sum_{a=0}^{H}
w_a\,
\mathbb E\left[
d(x_{t+a},\hat x_{t+a}(Q))
\right].
\]

Choose the weights \(w_a\) from:

1. Current-state reconstruction only.
2. Dispersed-loss information-age distribution.
3. Burst-loss information-age distribution.

Keep the model architecture, bit count, observations and decoder capacity fixed.

Evaluate the resulting representations across both channel conditions.

The most convincing result would be a codebook crossover accompanied by an interpretable shift from coordinate precision toward maneuver-dependent future motion.

A further control should match the age distributions while rearranging outage order. This separates effects explained by information age from effects requiring longer receiver history.

### 6. Cheapest falsification test

**Estimated effort — 4–10 days.**

Heavy video training is unnecessary initially.

1. Extract annotated vehicle trajectories and nearby-agent histories.
2. Fit a constant-velocity, constant-acceleration and map-aware trajectory predictor.
3. Obtain causal forecasts from an existing frozen trajectory model.
4. Quantize the forecasts using PCA, k-means and horizon-weighted vector quantization.
5. Replay identical loss traces with 16-, 32- and 64-bit per-object update budgets.

Use annotated tracks as an initial controlled input, then introduce noisy perception or detector outputs.

**Kill the project if** optimized kinematic coding explains nearly all the gain, fixed forecast compression matches learned representations, or the sender's private observations provide negligible predictive advantage over a calibrated receiver.

### 7. Public dataset and ground truth

**[nuScenes v1.0 trainval](https://www.nuscenes.org/data-format)**

- **License** — CC BY-NC-SA 4.0 with additional [nuScenes dataset terms](https://www.nuscenes.org/terms-of-use), restricted to non-commercial use.
- **Data** — 850 training and validation scenes from the larger 1,000-scene dataset, approximately 20 seconds per scene with annotated 2 Hz keyframes.
- **Independent unit** — Original acquisition log, identified by `log_token`. Multiple scenes from the same log must remain together, as documented in the [official dataset schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md).
- **Primary metric** — Integrated causal position error over complete trajectories, aggregated by acquisition log.
- **Secondary metrics** — Outage-conditioned displacement error, maneuver classification, occupancy probability calibration, road-boundary violations and post-outage recovery time.

Avoid best-of-\(K\) trajectory metrics as the sole endpoint. They allow a model to generate many hypotheses without correctly identifying the likely outcome.

**PhD contribution:** Predictive rate-distortion modeling for streaming semantic communication, followed by learned motion representations whose content changes according to future information availability.

---

# Common experimental protocol

All three proposals should use the same experimental discipline.

### Channel controls

| Experiment | Purpose |
|---|---|
| Uniformly selected fixed-count erasures | Dispersed-loss reference |
| Fixed-length burst with random starting position | Exact equal-loss causal comparison |
| Gilbert–Elliott channel | Different correlation lengths at identical stationary loss |
| Unseen burst-length distributions | Generalization |
| Identical clean recovery suffix | Isolate persistent semantic errors |

Fixed-count dispersed losses are a conditioned approximation to i.i.d. losses. Also evaluate genuine Bernoulli erasures separately.

### Fairness requirements

- Count actual transmitted payloads, headers, anchor bits, metadata and parity.
- Equalize transmission opportunities, latency and decoding deadlines.
- Account for information conveyed by transmission timing and silence.
- Give classical and learned approaches identical source-side observations.
- Include both zero-pilot causal channel inference and an oracle statistical channel-law baseline.
- Tune every competing method on development sequences independently.
- Use paired loss realizations across methods.
- Compute confidence intervals by resampling independent sequences, participants or acquisition logs.

The principal statistical test should examine the **interaction between representation and loss correlation**, rather than simply showing that burst loss damages performance.

---

# Final recommendation

| Criterion | C1 — Generative memory | C2 — Silent events | C3 — Predictive representation |
|---|---|---|---|
| AI modeling depth | Very high | Medium–high | Very high |
| Analytical foundation | Medium | Very high | High |
| Initial experiment cost | Low | Very low | Low |
| Classical baseline threat | High | High | Very high |
| Distinctive temporal mechanism | Very high | Very high | High |
| Fit to generative SemCom strengths | Excellent | Good | Excellent |
| Preliminary evidence | Hypothesis | Exact toy crossover | Exact age-moment effect |

**I would select C1 as the primary PhD direction and C2 as the first experiment to execute.**

C1 has the strongest opportunity to uncover a phenomenon specific to modern generative receivers. A receiver that becomes confidently wrong because it repeatedly consumes its own hallucinations presents a compelling scientific problem.

C2 already has an exact, reproducible existence result within a restricted coding protocol. It offers the fastest route to determining whether a deeper information-theoretic contribution is feasible.

C3 is particularly attractive for source-side modeling, but it faces the most demanding classical explanation. Its success depends on demonstrating that learned predictive semantics add value beyond optimally quantized kinematics and conventional forecast compression.

The unifying research direction is **how temporal dependence changes what information should be transmitted, retained and trusted, even when average communication quality remains identical**.