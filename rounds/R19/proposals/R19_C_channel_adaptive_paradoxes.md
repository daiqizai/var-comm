# Round 19 · Panel C — Three Counterintuitive Research Proposals

| Rank | Proposed anomaly | AI decision that reverses | Channel mechanism |
|---|---|---|---|
| **1** | A more reliable network makes visual reasoning worse | Independent semantic descriptions vs complementary visual representations | Correlated failures across distributed observations |
| **2** | A burstier channel makes uncoded neural transmission preferable to strong FEC | High-resolution relational reading vs compressed holistic reading | Feedback-conditioned persistence and interactive deadlines |
| **3** | Removing network jitter makes real-time AI worse | Independent visual experts vs anchor-conditioned joint fusion | Arrival-time geometry and irreversible neural compute allocation |

**Evidence convention.** The numerical examples below are constructive counterexamples with explicit channel calculations. Neural accuracy tables are proposed empirical witnesses, not measured results. Each proposal includes a cheap experiment designed to reject its central hypothesis before investing in a larger research program.

---

# Proposal 1 — The Reliability Paradox of Distributed Visual Reasoning

## 1. Common intuition being refuted

> Increasing the delivery probability of every visual stream should improve the performance of a distributed visual reasoning system.

This intuition overlooks whether the surviving information contains **different observations of the same reasoning problem**.

Consider a question that requires comparing objects across two images. Receiving partial information about both images can be substantially more valuable than receiving one image perfectly.

A network upgrade can increase the expected number of delivered packets while systematically destroying that complementarity.

**Three-minute research question**

> Can a network become more reliable for every individual visual source while becoming less informative for a neural reasoning system, even after optimizing its representation strategy?

The scientific opportunity is to characterize which neural representations benefit from correlated delivery and which benefit from independent delivery.

## 2. Four-part channel-adaptive decision contract

### ① Who observes what?

Two distributed visual encoders observe images \(I_L,I_R\). Both receive the same textual question \(Q\).

Each encoder produces two equally sized neural feature packets.

The controller observes:

- Historical delivery indicators for all four streams.
- Packet identities and timestamps.
- The current question.
- A noisy estimate of which streams currently share a network bottleneck.

It cannot observe the upcoming erasure mask.

### ② When do they know it?

| Time | Operation |
|---|---|
| \(t=-40\) to \(-10\) ms | Passive delivery telemetry from preceding transmissions |
| \(t=-10\) ms | Latest completed four-stream probe |
| \(t=-6\) ms | Probe feedback reaches controller |
| \(t=-4\) ms | Controller distributes a one-bit representation decision |
| \(t=0\) ms | Both visual encoders transmit their feature packets |
| \(t=10\) ms | Receiver performs reasoning using available packets |

The feedback RTT is 4 ms. The channel prediction horizon is one 10-ms channel interval.

### ③ Which real AI decision changes?

The controller chooses between two separately trained neural representation strategies.

**Expert S — Self-contained visual descriptions**

- Produces image-level semantic representations.
- Preserves object identities, attributes and scene context within each source.
- Uses a missing-view-aware reasoning decoder.
- Optimized for situations in which an entire image may disappear.

**Expert C — Complementary relational descriptions**

- Produces independently useful query-conditioned object tokens.
- Selects features that facilitate cross-image correspondence and comparison.
- Uses cross-attention between the surviving visual descriptions.
- Optimized for situations in which both images are partially available.

Both experts have the same total transmitted feature dimension and inference budget.

The important decision is how the neural encoder spends its representation capacity on standalone understanding versus relational understanding.

### ④ What creates the asymmetric wrong-decision cost?

A self-contained representation can waste capacity encoding redundant scene information when both sources survive.

A relational representation can become almost useless when its corresponding visual evidence disappears.

For example, a statement about whether the two images contain equal numbers of red objects requires different distributed evidence from a statement about whether either image contains a red object.

The consequences depend on question semantics, object localization, surviving feature identities and learned cross-attention behavior.

---

## 3. Counterexample and equal-average-reliability contrast

### Channel construction

Four logical packets are transmitted.

\[
X=(L_1,L_2,R_1,R_2).
\]

Two independently evolving network bottlenecks each have stationary erasure probability \(p=0.30\).

Their Markov transition probabilities are

\[
P(E_{t+1}\mid E_t)=0.86,
\qquad
P(E_{t+1}\mid G_t)=0.06.
\]

These parameters produce positive persistence and an average erasure burst of approximately 7.1 transmission intervals.

Consider two routing configurations.

| Configuration | Bottleneck A | Bottleneck B |
|---|---|---|
| **Source-grouped** | \(L_1,L_2\) | \(R_1,R_2\) |
| **Description-grouped** | \(L_1,R_1\) | \(L_2,R_2\) |

Such configurations can arise from changing gateway associations, tunnel aggregation or multipath routing.

Both configurations have exactly the same:

- Marginal packet delivery probability of 70%.
- Expected delivered packet count of 2.8.
- Distribution of delivered packet counts.
- Individual stream persistence.
- Transmission duration.

Their common packet-count distribution is

\[
P(N=4)=0.49,\quad
P(N=2)=0.42,\quad
P(N=0)=0.09.
\]

The difference is the identity of the two surviving packets.

### Neural witness

Suppose an initial neural experiment produces the following conditional accuracies.

| Surviving evidence | Expert S | Expert C |
|---|---:|---:|
| No visual evidence | 50% | 50% |
| One complete image | **66%** | 53% |
| Partial evidence from both images | 63% | **76%** |
| Both complete images | 82% | 82% |

Then the expected accuracies are:

| Channel | Expert S | Expert C | Optimal decision |
|---|---:|---:|---|
| Source-grouped | **72.40%** | 66.94% | S |
| Description-grouped | 70.14% | **75.60%** | C |

The optimal neural representation reverses despite identical packet-count statistics.

### Stronger anomaly — Every stream becomes more reliable

Now upgrade the source-grouped configuration from 70% to 72% delivery probability.

The best listed strategy obtains

\[
0.72^2(0.82)
+2(0.72)(0.28)(0.66)
+0.28^2(0.50)
=\boxed{73.04\%}.
\]

The original description-grouped configuration achieves

\[
\boxed{75.60\%}.
\]

**Every individual stream becomes more reliable, yet the best of the two neural strategies loses 2.56 percentage points.**

The upgrade changes both marginal reliability and joint failure structure. This distinction is essential. A genuinely dominant channel that permits simulation of the original observations cannot hurt an unrestricted optimal decision-maker.

### Does noisy causal CSI retain value?

Assume the routing configuration remains stable over a short transmission session.

When exactly one bottleneck delivered its previous transmission, the preceding four-stream delivery pattern reveals its grouping.

The probability of exactly one bottleneck surviving both the preceding and current intervals is

\[
0.42
\left(
0.86\cdot0.94+0.14\cdot0.06
\right)
=0.3431.
\]

Suppose each reported delivery indicator has an independent 5% error probability.

Use the preceding pattern when it uniquely identifies a configuration. Otherwise use an unbiased fallback.

A conservative difference between correct and incorrect identification probabilities is

\[
0.95^4-0.05^2(0.95)^2
\approx0.812.
\]

For an equal mixture of configurations, the resulting gain over the better fixed specialist is approximately

\[
\frac12(0.3431)(0.812)(0.13)
=\boxed{1.81\text{ percentage points}}.
\]

This calculation uses one historical observation. Longer historical windows may improve identification.

The neural witness remains the main empirical uncertainty.

---

## 4. Competing explanations and decisive causal intervention

### H1 — Neural complementarity determines the value of channel dependence

The optimal representation depends on whether the channel preserves the combinations of features needed for relational reasoning.

### H2 — Ordinary missing-data robustness explains everything

An adequately trained universal visual encoder can produce representations that perform equally well under both groupings.

### Decisive intervention

Replay identical visual examples under paired channel traces.

| Experimental arm | Purpose |
|---|---|
| Best fixed DEV-selected expert | Establish static baseline |
| Best fixed mixture of experts | Eliminate trivial randomization benefit |
| Causal CSI selector | Measure achievable adaptive gain |
| Shuffled CSI selector | Remove predictive information while preserving action frequency |
| Universal mask-trained encoder | Test whether joint training eliminates specialization |
| Packet-identity permutation at fixed packet count | Isolate the effect of observation identity |
| Cross-attention removal | Test the proposed relational mechanism |
| Question-type stratification | Separate relational questions from single-image-solvable questions |

The strongest intervention holds the delivered packet count fixed and exchanges complete-image masks with cross-image masks.

H1 predicts a reversal concentrated on relational questions, with a substantial reduction after cross-attention removal.

---

## 5. Cheapest decisive falsifier

**Target budget: ≤15 A800 GPU-minutes.**

Use one frozen pretrained visual-language backbone. Cache patch-level image features and question embeddings for approximately 2,000–4,000 examples.

Train only lightweight projection and fusion heads.

| Resource | Expert S | Expert C |
|---|---:|---:|
| Source packets | 4 | 4 |
| Payload per packet | 128 bytes | 128 bytes |
| Total payload | 512 bytes | 512 bytes |
| Packet headers | 4 × 16 bytes | 4 × 16 bytes |
| Forward wire cost | 576 bytes | 576 bytes |
| Feedback | 8 bytes | 8 bytes |
| Visual backbone calls | 2 | 2 |
| Learned feature queries | 4 | 4 |
| Fusion transformer layers | 2 | 2 |

Use matched-width transformers with identical token counts, including missing-token placeholders. Match projection MACs explicitly.

Suggested time allocation:

- 6 minutes for frozen-feature extraction.
- 5 minutes for representation-head training.
- 2 minutes for exhaustive mask evaluation.
- 2 minutes for channel replay and paired bootstrap.

Reduce the number of examples if necessary to preserve the time cap.

**Immediate falsifier:** Reject the proposal if a universal representation, trained across both mask families, eliminates the crossover or leaves less than one percentage point of causal-CSI gain on held-out examples.

---

## 6. Ideal public dataset and evaluation

**Primary dataset — NLVR2**

Its paired-image reasoning structure makes the identity of surviving visual evidence directly relevant.

**Secondary dataset — MaRVL**

Use this to test whether the representation reversal generalizes across visual domains and languages.

Primary metrics:

- Reasoning accuracy.
- Causal adaptation gain over the strongest fixed representation.
- Accuracy conditioned on identical received packet counts.
- Accuracy on relational versus independently answerable questions.
- Calibration under partial observation.
- Performance degradation as marginal reliability increases while grouping changes.

---

## 7. Self-hostile kill check

### Stronger RS coding

A centralized \(\mathrm{RS}(4,2)\) encoder jointly coding both images could eliminate the two-packet identity problem at reduced source rate.

Test it explicitly.

Also test distributed per-image repetition and independent multiple-description coding, which remain feasible when the encoders cannot exchange raw observations.

If centralized coding is available within the actual latency and source-sharing constraints, it belongs in the baseline.

### Interleaving

If logical packets can be freely remapped to physical bottlenecks using causal routing knowledge, optimized interleaving may preserve complementarity without neural adaptation.

Kill the neural contribution if interleaving alone captures nearly all the gain.

### Exact small-table Bayes

A two-action lookup table can optimize the illustrative witness.

The PhD-scale claim requires demonstrating that the preferred representation changes within a channel state according to query semantics and visual evidence.

Compare against a tabular controller conditioned on channel grouping, packet count and question category.

### Most dangerous failure

A single universal encoder learns both standalone and relationally useful descriptions.

**Research verdict:** Highest priority. The matched packet-count intervention creates an unusually clean scientific test of whether neural information complementarity matters beyond conventional reliability statistics.

---

# Proposal 2 — Burst Persistence Can Make Uncoded Neural Reading Beat Strong MDS Protection

## 1. Common intuition being refuted

> A burstier channel requires stronger error correction and a lower source rate.

In an interactive inference system, successful early delivery provides information about the future channel.

A successful preview can indicate that an ongoing transmission opportunity is unusually favorable.

Under positive persistence, the rational response may be to spend every remaining bit on high-resolution neural evidence.

**Three-minute research question**

> Can a successful interaction reverse the preferred source–channel tradeoff, making a bursty channel favor uncoded high-resolution reasoning while an equally reliable i.i.d. channel favors strong FEC?

---

## 2. Four-part channel-adaptive decision contract

### ① Who observes what?

A low-power visual sender observes a document or chart.

A remote model observes the user's question and receives a low-resolution preview.

The remote model identifies the visual regions necessary to answer the question.

The sender observes:

- The returned region coordinates.
- Historical noisy ACKs.
- Whether the preview generated a valid reply.
- Remaining transmission slots.

The sender does not observe future channel outcomes.

### ② When do they know it?

Four forward transmission slots are available.

| Time | Event |
|---|---|
| \(t=-60\) to \(-12\) ms | Five preceding noisy ACK observations |
| \(t=0\) ms | Send preview |
| \(t=1\) ms | Preview delivery determined |
| \(t=1\)–\(4\) ms | Remote neural region proposal |
| \(t=8\) ms | Coordinate feedback reaches sender |
| \(t=12\) ms | First detail packet |
| \(t=24\) ms | Second detail packet |
| \(t=36\) ms | Third detail packet |
| \(t=48\) ms | Answer deadline |

The interaction has an 8-ms response time.

If the preview or feedback fails, all strategies use the same generic fallback transmission.

### ③ Which real AI decision changes?

The sender selects the visual reasoning representation for the remaining three packets.

**Expert H — Holistic compressed reader**

- Compresses the selected chart or document region into one packet.
- Preserves layout and coarse visual context.
- Uses a holistic OCR/VQA decoder.
- Protects the representation with \(\mathrm{RS}(3,1)\).

**Expert M — Intermediate reader**

- Allocates two packets to a higher-resolution representation.
- Uses \(\mathrm{RS}(3,2)\).
- Employs a two-scale neural reader.

**Expert R — Relational high-resolution reader**

- Sends three distinct high-resolution visual descriptions.
- Separately preserves evidence such as column headings, row labels and numerical entries.
- Uses a relational transformer to combine the evidence.
- Employs no redundancy, equivalent to \(\mathrm{RS}(3,3)\).

The central AI decision is how much spatial and relational evidence the visual model attempts to preserve.

### ④ What creates the asymmetric wrong-decision cost?

Strong FEC protects information that may already have been destroyed by source compression.

A small printed digit, decimal point or axis label can disappear during aggressive downsampling. Perfect packet recovery cannot reconstruct it reliably.

Conversely, the relational reader can observe individual highly legible fragments but fail to associate a value with the correct row or column.

The two error mechanisms produce different wrong answers.

---

## 3. Counterexample and equal-average-reliability contrast

### Two channels with identical stationary reliability

Both channels have 25% stationary erasure probability.

| Parameter | i.i.d. | Persistent Markov |
|---|---:|---:|
| \(P(E)\) | 0.25 | 0.25 |
| \(P(E_{t+1}\mid E_t)\) | 0.25 | 0.85 |
| \(P(E_{t+1}\mid G_t)\) | 0.25 | 0.05 |
| Mean erasure burst length | 1.33 | 6.67 |

Condition on a successful preview.

This event is observable because a valid coordinate response returns.

The probability that all three subsequent detail packets arrive becomes

\[
P(111\mid G_0)=
\begin{cases}
0.75^3=0.421875,&\text{i.i.d.}\\
0.95^3=0.857375,&\text{persistent}.
\end{cases}
\]

The probability of complete high-resolution evidence more than doubles.

Meanwhile, the probability of receiving at least one detail packet is

\[
P(N\ge1\mid G_0)=
\begin{cases}
0.984375,&\text{i.i.d.}\\
0.963875,&\text{persistent}.
\end{cases}
\]

Thus the persistent channel makes the strongest FEC strategy slightly less dependable while dramatically increasing the feasibility of uncoded relational reading.

### Exact mask geometry

| Detail packets received | i.i.d. | Persistent Markov |
|---|---:|---:|
| 3 | 0.421875 | 0.857375 |
| 2 | 0.421875 | 0.059375 |
| 1 | 0.140625 | 0.047125 |
| 0 | 0.015625 | 0.036125 |

### Neural witness

Suppose normalized answer scores have the following structure.

| Received mask | Holistic H | Intermediate M | Relational R |
|---|---:|---:|---:|
| 111 | 0.64 | 0.68 | **0.84** |
| 110 | 0.64 | **0.68** | 0.30 |
| 101 | 0.64 | **0.68** | 0.24 |
| 011 | 0.64 | **0.68** | 0.36 |
| 100, 010, 001 | **0.64** | 0.15 | 0.15 |
| 000 | 0.10 | 0.10 | 0.10 |

The resulting expected scores conditioned on a valid preview are:

| Channel | Strong H | Intermediate M | Uncoded R |
|---|---:|---:|---:|
| i.i.d. | **0.6316** | 0.5964 | 0.5036 |
| Persistent | 0.6205 | 0.6341 | **0.7487** |

**The strongest protection wins by 12.8 points in the i.i.d. channel. Uncoded relational reading wins by 11.5 points over its strongest listed competitor in the persistent channel.**

### Where exactly does MDS protection lose?

For a simplified mask utility with a common two-packet score \(u_2\), define

\[
a=P(G_{t+1}\mid G_t),\qquad
b=P(G_{t+1}\mid E_t).
\]

Conditioned on preview success,

\[
P_3=a^3,
\]

\[
P_{\ge2}=a^2+2a(1-a)b,
\]

\[
P_0=(1-a)(1-b)^2.
\]

The uncoded reader wins when

\[
u_3P_3+
u_2(P_{\ge2}-P_3)+
u_1(1-P_0-P_{\ge2})+
u_0P_0
>
h(1-P_0)+u_0P_0.
\]

The phase boundary depends jointly on:

- Conditional channel persistence.
- Neural performance after source compression.
- Partial-evidence reasoning ability.
- The identity of surviving visual fragments.

With the witness values and fixed stationary loss of 25%, the simplified H-versus-R crossover occurs around an erasure persistence of approximately \(r=0.61\).

The full experiment should use the eight individual mask utilities and derive the three-way boundary including Expert M.

### Does noisy causal CSI retain value?

Assume sessions are equally likely to be i.i.d. or persistent.

The transmitter receives five previous ACK indicators, each independently corrupted with probability 5%.

Use the following intentionally simple controller after successful preview feedback.

- If all five historical ACK reports indicate success, select R.
- Otherwise select H.

For the persistent channel, a conservative lower bound on selecting R is

\[
P(\widehat R\mid\text{persistent},G_0)
\ge
0.95^5\cdot0.95^5
=0.5987.
\]

For the i.i.d. channel,

\[
P(\widehat R\mid\text{i.i.d.},G_0)
=(0.75\cdot0.95+0.25\cdot0.05)^5
\approx0.2003.
\]

Suppose the coordinate feedback independently fails with probability 5%.

The expected gain over the best fixed H/R decision is conservatively approximately

\[
\boxed{1.8\text{ normalized score points}}
\]

across all sessions, including preview and feedback failures.

The intermediate strategy must also be included in the fixed-policy comparison. Under this witness, its average conditional score is lower than that of the best fixed extreme.

This construction requires neither perfect regime identification nor future channel knowledge.

---

## 4. Competing explanations and decisive causal intervention

### H1 — Interaction creates a channel-conditioned opportunity for neural resolution

The successful preview changes the posterior distribution of future evidence. The high-resolution reader exploits this opportunity when the task contains fine-grained relational information.

### H2 — The result comes entirely from conventional conditional packet success

A fixed scalable representation or conventional adaptive coding policy captures the entire gain.

### Decisive intervention

| Experimental arm | Purpose |
|---|---|
| Best fixed H/M/R and fixed mixtures | Establish strong static performance |
| Causal noisy-ACK controller | Test achievable adaptation |
| Shuffled historical ACKs | Destroy persistence information |
| Real ACKs with randomized ROI feedback | Remove semantic interaction |
| Same received masks with shuffled region identities | Remove relational evidence structure |
| Full-image scalable coding | Test whether progressive descriptions dominate |
| Unlimited-resolution source oracle | Separate source bottlenecks from channel recovery |
| Delayed-feedback intervention | Locate the interaction deadline boundary |

An especially decisive intervention changes the feedback arrival time from 8 ms to 16 ms.

At 16 ms, the first detail slot has already occurred. Only two newly selected region packets can be transmitted before the deadline.

The original three-region representation becomes causally infeasible unless regions were predicted before feedback.

H1 predicts a sharp contraction of the uncoded reader's advantage.

---

## 5. Cheapest decisive falsifier

**Target budget: ≤15 A800 GPU-minutes.**

Use a frozen chart or document understanding model. Cache visual features at three spatial resolutions.

Construct regions using either public annotations for diagnostic evaluation or a frozen preview-only region proposer for the actual causal evaluation.

| Resource | H | M | R |
|---|---:|---:|---:|
| Preview | 1 packet | 1 packet | 1 packet |
| Detail source packets | 1 | 2 | 3 |
| Detail transmitted packets | 3 | 3 | 3 |
| Payload per packet | 512 B | 512 B | 512 B |
| Total forward payload | 2,048 B | 2,048 B | 2,048 B |
| Header overhead | 64 B | 64 B | 64 B |
| Reverse feedback | 24 B | 24 B | 24 B |
| Visual evidence token budget | 96 | 96 | 96 |
| Reasoning decoder layers | 2 | 2 | 2 |

Use identical backbone execution budgets and equal-width decoder heads. The three strategies distribute their evidence tokens across different spatial regions.

Use cached features to exhaustively evaluate all eight suffix masks on 500–1,000 examples.

Estimate channel performance analytically from those measured utilities.

**Immediate falsifier:** Reject if \(\mathrm{RS}(3,2)\), a scalable representation, or adaptive unequal-error protection lies on the upper envelope across the entire realistic persistence range.

A second rejection criterion is failure to maintain at least a two-point crossover between extreme channel regimes after replacing diagnostic ROI selection with genuinely causal preview-based region selection.

---

## 6. Ideal public dataset and evaluation

**Primary dataset — ChartQA**

Suitable questions include:

- Value retrieval requiring correct association with an axis.
- Comparison between categories.
- Questions involving small labels and numerical distinctions.

**Secondary datasets — DocVQA and InfographicVQA**

Evaluate whether the mechanism survives changes in document structure.

Primary metrics:

- Relaxed numerical answer accuracy.
- ANLS where appropriate.
- Error decomposition into OCR, localization and association failures.
- Accuracy versus estimated channel persistence.
- Accuracy versus feedback delay.
- Source-rate/FEC decision boundaries.
- Regret relative to perfect channel-regime knowledge.

---

## 7. Self-hostile kill check

### Strongest causal MDS competitor

Include:

- Systematic \(\mathrm{RS}(4,2)\) over the complete transmission.
- Preview plus \(\mathrm{RS}(3,1)\).
- Preview plus \(\mathrm{RS}(3,2)\).
- Progressive descriptions with parity.
- Feedback-adaptive source coding.
- Optimized unequal-error protection.

A global MDS scheme can encode preview information and subsequently generated information when their release times permit it.

It cannot transmit parity depending on a region that has yet to be selected.

The experiment must distinguish this causal constraint from an artificially weakened coding implementation.

### Interleaving

Interleaving may substantially reduce the observed burst effect.

Sweep every feasible detail-packet permutation and allowable transmission spacing under the same 48-ms deadline.

Reject the proposal if deadline-feasible interleaving removes the crossover.

### Exact Bayes

A channel-only lookup table may select among H, M and R successfully.

The deeper research question survives if the boundary changes with:

- Character size.
- Semantic dependence between regions.
- Preview localization uncertainty.
- Neural confidence in local versus relational reading.

Test a channel-only controller against a joint document-and-channel controller.

### Most dangerous failure

The intermediate-resolution representation retains nearly all of the useful fine detail while surviving two-packet events.

**Research verdict:** Highest potential for a direct semantic communication contribution involving FEC. It also has the strongest conventional coding competitors and deserves an aggressive early rejection test.

---

# Proposal 3 — Smoother Networks Can Make Real-Time Neural Fusion Worse

## 1. Common intuition being refuted

> Reducing network delay jitter should improve real-time multimodal AI.

A receiver with limited GPU capacity may benefit from staggered arrivals.

Staggered observations allow the GPU to process one remote observation while another remains in transit. Synchronized arrivals can create a computational bottleneck even when every packet arrives before its network deadline.

**Three-minute research question**

> Can removing network jitter reverse the optimal neural fusion architecture and reduce end-to-end accuracy, even when there are zero packet losses and the average network delay remains unchanged?

This proposal investigates how the temporal structure of information availability changes the preferred neural computation graph.

---

## 2. Four-part channel-adaptive decision contract

### ① Who observes what?

A receiver has:

- A local camera stream available immediately.
- Two remote camera observations.
- One inference accelerator.
- Historical remote arrival timestamps.
- No knowledge of the current remote arrival times.

The current local visual observation is available to the neural decision controller.

### ② When do they know it?

The action-recognition deadline is 30 ms after capture.

| Time | Event |
|---|---|
| \(t=-40\) ms | Previous inference cycle begins |
| \(t=-20\) ms | Previous remote arrivals become observable |
| \(t=0\) ms | Current local frame becomes available |
| \(t=0\)–\(4\) ms | Latest feasible architecture commitment |
| \(t=5\)–\(17\) ms | Remote observations arrive |
| \(t=30\) ms | Final inference deadline |

The receiver makes the decision locally.

**Feedback RTT is zero for the decision.** No remote control message is required.

Both candidate computation graphs require 26 ms of accelerator work. Consequently, waiting beyond 4 ms makes full execution infeasible.

The earliest informative current arrival occurs after that commitment point.

### ③ Which real AI decision changes?

The receiver chooses one of two neural fusion architectures.

**Expert A — Independent remote visual experts**

- Lightweight local feature extraction.
- Two computationally expensive remote encoders.
- Late fusion across three independently encoded observations.

**Expert B — Anchor-conditioned joint fusion**

- Expensive local representation extraction.
- One joint remote attention module conditioned on the local representation.
- Early fusion of remote visual evidence.

| Neural operation | Expert A | Expert B |
|---|---:|---:|
| Local visual encoder | 4 ms | 10 ms |
| Remote encoder 1 | 10 ms | — |
| Remote encoder 2 | 10 ms | — |
| Joint remote fusion | — | 14 ms |
| Final classifier | 2 ms | 2 ms |
| **Total accelerator demand** | **26 ms** | **26 ms** |

Expert A can process remote observations independently.

Expert B requires both observations before executing its joint remote module, with a trained missing-view fallback when necessary.

### ④ What creates the asymmetric wrong-decision cost?

Expert A may recognize actions from fine-grained motion or posture visible in only one remote camera.

Expert B may use the local camera to orient attention and exploit correspondence between views.

Choosing A under synchronized arrivals can leave one remote observation unprocessed.

Choosing B under staggered arrivals can leave its joint attention module without the second observation at its latest feasible start time.

The lost evidence depends on viewpoint, occlusion, motion and neural feature interaction.

---

## 3. Counterexample and equal-average-reliability contrast

### Two lossless channels

Consider two remote network arrival patterns.

| Channel | Remote arrival times | Mean remote delay | Packet delivery |
|---|---|---:|---:|
| **Staggered** | 5 ms and 17 ms, randomly assigned | 11 ms | 100% |
| **Synchronized** | 11 ms and 11 ms | 11 ms | 100% |

Each remote stream has the same expected delay under both configurations.

The staggered pattern can arise from separate access schedules or independently serviced queues. The synchronized pattern can arise from traffic aggregation and shared release scheduling.

Small continuous timing perturbations can be added to avoid deterministic timing artifacts.

### Exact scheduling witness

#### Staggered channel

```text
Time       0    4 5         15 17        27 29 30
           |----|-|----------|--|----------|--|--|

Expert A   LOCAL  REMOTE 1      REMOTE 2   CLS    ✓

Expert B   LOCAL------       WAIT
                              17  JOINT----------31 CLS
                                                    ✗
```

Expert A finishes at 29 ms.

Expert B would finish at 33 ms if it waited for both remote observations.

#### Synchronized channel

```text
Time       0    4      10 11         21       30 31 33
           |----|-------|-|-----------|--------|-|--|

Expert A   LOCAL  WAIT    REMOTE 1     REMOTE 2   CLS ✗

Expert B   LOCAL--------  JOINT-------------25 CLS     ✓
```

Expert B finishes at 27 ms.

Expert A would finish at 33 ms.

**The optimal neural computation graph reverses despite identical mean network delay and perfect packet delivery.**

### Exact phase boundary

Let \(d_1\le d_2\) denote the sorted remote arrival times.

Expert A completes at

\[
T_A=
\max\left\{
\max(4,d_1)+10,\ d_2
\right\}+12.
\]

Expert B completes at

\[
T_B=\max(10,d_2)+16.
\]

For the 30-ms deadline, Expert A requires

\[
d_1\le8,\qquad d_2\le18.
\]

Expert B requires

\[
d_2\le14.
\]

This creates three distinct regions.

| Arrival geometry | Feasible full-evidence architecture |
|---|---|
| \(d_1\le8,\ d_2\le14\) | Both |
| \(d_1\le8,\ 14<d_2\le18\) | A only |
| \(8<d_1\le d_2\le14\) | B only |

A scalar average delay cannot distinguish these regions.

### Neural witness

Suppose trained fallback-capable models exhibit the following action-recognition accuracies.

| Channel | Expert A | Expert B |
|---|---:|---:|
| Staggered | **84%** | 68% |
| Synchronized | 67% | **80%** |

The best architecture on the staggered channel achieves 84%.

The best architecture on the smoother channel achieves 80%.

The network's jitter reduction lowers the best listed end-to-end accuracy by **four percentage points**.

An even stronger example replaces synchronized arrivals of \((11,11)\) with \((10,10)\).

Mean delay improves by approximately 9%, yet the same architecture reversal persists.

### Does noisy causal CSI retain value?

Let the queue configuration follow a two-state Markov process.

\[
P(Z_t=Z_{t-1})=0.88.
\]

Suppose historical timestamp classification has a 10% error probability.

Selecting the architecture associated with the most recent estimated configuration has accuracy

\[
P(\widehat Z_t=Z_t)
=
0.88(0.90)+0.12(0.10)
=0.804.
\]

For equally common configurations:

\[
U_{\mathrm{fixed},A}
=\frac{0.84+0.67}{2}
=0.755,
\]

\[
U_{\mathrm{fixed},B}
=\frac{0.68+0.80}{2}
=0.740.
\]

The causal selector obtains

\[
\begin{aligned}
U_{\mathrm{causal}}
=&\frac12[
0.804(0.84)+0.196(0.68)]\\
&+\frac12[
0.804(0.80)+0.196(0.67)]\\
=&0.79158.
\end{aligned}
\]

Therefore,

\[
\boxed{
U_{\mathrm{causal}}-U_{\mathrm{best\ fixed}}
=3.66\text{ percentage points}
}
\]

under noisy historical timing information.

---

## 4. Competing explanations and decisive causal intervention

### H1 — The geometry of information arrival changes the optimal neural computation graph

Sequential availability favors independent visual experts. Simultaneous availability favors architectures that amortize computation through joint attention.

### H2 — This is a scheduling artifact

A sufficiently flexible fixed neural architecture with a competent online accelerator scheduler can exploit both arrival patterns.

### Decisive intervention

| Experimental arm | Purpose |
|---|---|
| Best fixed architecture with optimal online scheduling | Strongest static baseline |
| Causal timestamp-based architecture selector | Measure achievable adaptation |
| Shuffled timestamp selector | Eliminate predictive queue information |
| Universal anytime multi-view transformer | Test architectural flexibility |
| Arrival-order permutation at fixed mean delay | Isolate timing geometry |
| Unlimited accelerator concurrency | Remove serial compute contention |
| Relaxed inference deadline | Remove irreversible computation pressure |
| Shared-backbone architecture | Test whether commitment can be postponed |

The strongest causal test is to provide enough accelerator concurrency to process both independent remote encoders simultaneously.

If H1 is correct, the predicted channel-dependent crossover should shrink dramatically as accelerator contention disappears.

---

## 5. Cheapest decisive falsifier

**Target budget: ≤15 A800 GPU-minutes.**

Use frozen visual features from synchronized three-camera action examples.

Train lightweight neural heads representing:

- Independent per-view processing.
- Local-anchor-conditioned joint attention.
- Missing-view fallbacks.
- A universal anytime fusion baseline.

Measure conditional recognition performance for every available-view combination.

Run a discrete-event simulator over all feasible arrival times using the measured utility tables.

| Resource | Expert A | Expert B |
|---|---:|---:|
| Remote observations | 2 | 2 |
| Payload per observation | 4,096 B | 4,096 B |
| Total forward payload | 8,192 B | 8,192 B |
| Packet header budget | 32 B | 32 B |
| Additional CSI communication | 0 B | 0 B |
| Accelerator budget | 26 normalized units | 26 normalized units |
| Deadline | 30 ms | 30 ms |

The initial experiment can use matched normalized compute units.

A subsequent hardware experiment must calibrate actual latency, peak memory and available concurrency. The proposed millisecond allocations are a scheduling witness pending hardware profiling.

Suggested budget:

- 6 minutes for feature extraction.
- 5 minutes for fusion-head training.
- 2 minutes for missing-view evaluation.
- 2 minutes for scheduling enumeration.

**Immediate falsifier:** Reject if a fixed anytime architecture with optimized scheduling matches the adaptive architecture selector within one percentage point.

Also reject if the measured neural architectures cannot achieve the required compute redistribution at comparable total accelerator cost.

---

## 6. Ideal public dataset and evaluation

**Primary dataset — NTU RGB+D**

Use synchronized camera observations of the same action. Assign one camera as the local anchor and two as remote sources.

Rotate the local-camera assignment to test sensitivity to camera quality.

**Secondary dataset — Ego-Exo4D**

Investigate more challenging cross-view associations, occlusion and asymmetric viewpoints.

Primary metrics:

- Deadline-constrained action recognition accuracy.
- Accuracy conditioned on identical mean arrival delay.
- Architecture regret under imperfect queue-state prediction.
- Performance versus arrival-time spread.
- GPU utilization and idle intervals.
- Accuracy versus accelerator concurrency.
- Robustness to timing perturbations and actual queue traces.

---

## 7. Self-hostile kill check

### Stronger FEC

The primary counterexample is lossless.

Perfect packet recovery therefore already holds. Conventional erasure coding cannot directly eliminate accelerator serialization.

Nevertheless, compare streaming partial-feature delivery and progressive coding that permit computation to begin before a complete remote observation arrives.

### Interleaving and intentional staggering

A traffic controller may deliberately stagger remote transmissions to reproduce the favorable arrival geometry.

Test whether transmitter-side pacing dominates neural adaptation under equal completion deadlines.

If pacing is feasible, the result may motivate joint network and AI scheduling.

### Exact scheduling and Bayes

Enumerate all feasible partial executions, fallback branches and architecture choices in the small computation graph.

Include policies that:

- Begin shared local computation.
- Delay irreversible branching.
- Preempt partial visual encoders.
- Batch remote observations.
- Reallocate unused computation to the surviving view.

Reject the architectural claim if an exact online scheduler over a single universal model recovers the same performance.

### Most dangerous failure

Modern accelerators can batch the independent remote encoders efficiently enough that synchronized arrivals become preferable.

That possibility is scientifically productive because it identifies accelerator parallelism as a candidate phase-transition parameter.

**Research verdict:** Cleanest lossless anomaly and easiest to explain. Its publication positioning should emphasize channel-adaptive neural architecture and deadline-constrained inference, with scheduling treated as a competing explanation.

---

# Panel C — Comparative Recommendation

| Criterion | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Counterintuitive reversal | Very strong | Very strong | Very strong |
| AI modeling depth | **Very high** | High | High |
| Channel-specific scientific mechanism | Joint failure topology | Conditional persistence | Arrival geometry |
| Exact equal-average contrast | Yes | Yes | Yes |
| Strong MDS confrontation | Distributed coding | **Direct** | Lossless control |
| Illustrative noisy-CSI gain | 1.81 pp | 1.8 points | 3.66 pp |
| Main existential threat | Universal representations | Progressive coding | Universal scheduling |
| Cheapest initial test | Mask replay | Eight-mask replay | Timing replay |
| Recommended priority | **1** | **2** | **3** |

## The most promising overarching PhD question

> **When does a change in channel dependence reverse the optimal neural representation or computation strategy, even when conventional measures of channel quality improve?**

The three proposals investigate complementary dimensions of this question.

- **Spatial dependence** determines which combinations of semantic evidence survive.
- **Temporal dependence** determines whether interactive inference should pursue resolution or redundancy.
- **Arrival-time dependence** determines which neural computations can exploit the available evidence.

The strongest starting point is **Proposal 1**, because it permits a particularly rigorous intervention. The experiment can hold marginal delivery probability, delivered packet counts, wire cost, feedback cost and compute constant while changing only which observations disappear together.

If that intervention produces a reproducible neural representation reversal that survives universal-model training, optimized coding and noisy causal CSI, it establishes a compelling scientific foundation for channel-adaptive AI.