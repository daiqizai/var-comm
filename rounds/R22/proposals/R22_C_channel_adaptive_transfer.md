# Panelist C · Layer 2 · Cycle 6 · Round 22

## Proposal 1 — When Should a Generative Receiver Give Up Waiting?

**Source discipline:** Optimal stopping and real-time systems scheduling.

### 1. Scientific question and decision contract

Can a receiver improve deadline-constrained recognition by deciding whether to initiate expensive generative inference immediately or wait for additional semantic evidence, even when every packet has exactly the same marginal probability of timely arrival?

Migrate the **latest-start-time rule** from real-time scheduling into a learned semantic decoder. Starting a long inference job consumes the opportunity to incorporate subsequent evidence.

| Contract component | Specification |
|---|---|
| Who observes what? | Receiver observes the coarse latent, its predictive uncertainty, and recent packet arrival timestamps. |
| When? | At the latest feasible start time of the slow decoder, before either refinement packet arrives. |
| Which AI decision changes? | Commit to an eight-millisecond generative reconstruction and classification job, or wait six milliseconds and execute a four-millisecond evidence-fusion classifier. |
| Wrong-decision cost | Waiting risks insufficient evidence. Starting early sacrifices useful refinements that subsequently arrive. Deadline misses receive zero recognition utility. |

The receiver has a ten-millisecond deadline and one shared accelerator. The scheduling policy estimates the continuation value conditional on source difficulty and arrival history.

### 2. Concrete equal-average-reliability reversal

Two refinement packets each have probability \(0.6\) of arriving before the fast decoder's latest start time. Let \(E\) denote a late arrival.

| Arrival process | \(P(E)\) | \(P(E_2\mid E_1)\) | Neither refinement timely | At least one timely |
|---|---:|---:|---:|---:|
| Independent jitter | 0.40 | 0.40 | 0.16 | 0.84 |
| Persistent jitter | 0.40 | 0.85 | 0.34 | 0.66 |

Consider an illustrative source-difficulty stratum with the following accuracies:

- Slow inference from the coarse latent achieves 81%.
- Fast inference with any refinement achieves 90%.
- Fast inference without refinements achieves 50%.

The resulting expected accuracies are

\[
V_{\mathrm{wait}}^{\mathrm{iid}}
=0.84(0.90)+0.16(0.50)=0.836,
\]

\[
V_{\mathrm{wait}}^{\mathrm{burst}}
=0.66(0.90)+0.34(0.50)=0.764.
\]

**Predicted reversal:** Wait under independent jitter but start generative inference immediately under persistent jitter.

The research target is the learned, source-dependent stopping boundary. The numerical example establishes a possible crossing, with actual branch accuracies measured experimentally.

### 3. Competing explanations

- **H1 — Irreversible inference scheduling.** Arrival dependence changes the option value of waiting. The improvement concentrates on samples near the learned stopping boundary.
- **H2 — Generic decoder robustness.** A sufficiently strong mask-trained, anytime decoder can begin processing immediately and incorporate later packets, eliminating the scheduling advantage.

### 4. Decisive single-variable intervention

Randomly permute the **pre-decision arrival-history vectors** across episodes matched for source difficulty and marginal timely-arrival probability.

Keep the source, realized packet timestamps, decoder weights, transmission schedule and compute budget identical. Preserve the actual masks available after the stopping decision.

The causal prediction is that the advantage disappears when historical timing information loses its alignment with future arrivals.

### 5. Cheapest fail-fast falsifier

**Budget:** At most 12 A800 GPU-minutes.

Use frozen classifiers on CIFAR-10 with a coarse image representation and two complementary refinement representations. Cache the correctness of every inference branch under every arrival mask. Replay timing traces entirely from the cache.

**Kill rule:** Reject if either condition holds.

- No source-difficulty stratum covering at least 10% of examples exhibits opposite optimal stopping decisions.
- Even an oracle that knows the arrival regime gains less than 0.5 percentage points over the best source-adaptive, channel-blind stopping policy.

### 6. Ideal dataset, independent unit and metric

- **Dataset:** ImageNet-1K validation images, with learned coarse and refinement latents.
- **Independent unit:** Original image, with repeated channel realizations nested within image.
- **Primary metric:** Deadline-valid top-1 accuracy.
- **Mechanistic metric:** Conditional stopping regret relative to the best feasible branch given the source and arrival distribution.

### 7. Deadliest baseline and accounting

The strongest baseline is a **universal mask-trained anytime decoder with speculative execution, cancellation and late-feature fusion**. Also optimize static stopping times, RS/UEP allocation and refinement interleaving within the deadline.

Charge the coarse packet, both refinement packets, all headers, timestamp processing, history prediction, cancelled computation and decoder execution. Receiver-local timing observations require zero feedback bits. Enforce identical accelerator availability and average compute or energy budgets.

**Novelty criterion:** The stopping policy must retain an advantage after the anytime decoder receives every feasible opportunity to reuse early computation.

---

## Proposal 2 — Channel-Dependent Meaning of a One-Bit Semantic Question

**Source discipline:** Clinical triage, Bayesian experimental design and optimal questionnaire construction.

### 1. Scientific question and decision contract

Can channel dependence change **which receiver requests should be grouped together in a one-bit feedback alphabet**, even when the probability of successful delivery of each forward packet remains unchanged?

Clinical triage constructs questions by grouping patients who would benefit from the same downstream intervention. Migrate this mechanism into semantic feedback. Learn the partition of receiver intentions according to the downstream actions that the channel can support.

| Contract component | Specification |
|---|---|
| Who observes what? | Receiver privately knows its requested semantic task and recent channel outcomes. Sender possesses the source and the agreed feedback codebooks. |
| When? | Before two forward semantic packets are constructed. |
| Which AI decision changes? | Receiver selects a learned partition of semantic requests and transmits its binary answer. Sender activates the corresponding feature-extraction head. |
| Wrong-decision cost | An inappropriate grouping forces the sender to serve incompatible requests with the same representation, wasting the scarce feedback opportunity. |

Use three charged feedback bits during the decisive experiment: one causal regime indicator, one partition identifier and one binary answer. The separate fields allow the feedback partition to be manipulated while preserving the sender's channel information.

### 2. Concrete equal-average-reliability reversal

Consider three private receiver requests.

| Request | Probability | Required representation |
|---|---:|---|
| \(A\) | 0.38 | One semantic token |
| \(B\) | 0.25 | One different semantic token |
| \(C\) | 0.37 | Two complementary semantic tokens |

The sender has two equal-sized forward packets. Each packet succeeds with probability \(0.5\).

| Channel | \(P(E_2\mid E_1)\) | At least one succeeds | Both succeed |
|---|---:|---:|---:|
| Independent | 0.50 | 0.75 | 0.25 |
| Persistent | 0.90 | 0.55 | 0.45 |

For a transparent witness, use independent full-capacity tokens and reward guaranteed completion of the requested token set.

**Partition I:** Separate \(A\) from \(\{B,C\}\). Under independent losses, use repetition to serve \(A\) and \(B\).

\[
V_{\mathrm I}^{\mathrm{iid}}=(0.38+0.25)0.75=0.4725.
\]

**Partition II:** Separate \(C\) from \(\{A,B\}\). Send both complementary tokens for \(C\), or one token for each of \(A,B\).

\[
V_{\mathrm{II}}^{\mathrm{iid}}
=0.37(0.25)+(0.38+0.25)0.5=0.4075.
\]

Under persistent losses, reoptimizing sender actions within each partition gives

\[
V_{\mathrm I}^{\mathrm{burst}}
=0.38(0.55)+\max\{0.25(0.55),0.37(0.45)\}
=0.3755,
\]

\[
V_{\mathrm{II}}^{\mathrm{burst}}
=0.37(0.45)+0.63(0.5)=0.4815.
\]

**Predicted reversal:** Independent losses favor distinguishing the two single-token requests. Persistent losses favor explicitly identifying the complementary two-token request.

For an equally weighted regime mixture, adaptive partitioning reaches 47.7% completion in this witness. The best fixed binary partition reaches 44.45%, even with regime-aware sender actions.

The substantive research problem is whether this feedback-alphabet reversal survives learned semantic compression and approximate task completion.

### 3. Competing explanations

- **H1 — Decision-dependent feedback semantics.** The best partition of receiver intentions changes because channel dependence changes which requests can efficiently share a downstream representation.
- **H2 — Ordinary forward protection.** A fixed feedback alphabet combined with sufficiently intelligent coding, unequal protection and learned feature sharing captures the entire gain.

### 4. Decisive single-variable intervention

Shuffle **only the receiver's partition-selection cue** across matched episodes.

The sender continues receiving the correct causal regime indicator, the actual selected partition identifier and the correct binary answer under that partition. Forward masks, source, receiver request and wire budget remain identical.

This intervention isolates the value of adapting the question itself while preserving ordinary channel-adaptive forward coding.

### 5. Cheapest fail-fast falsifier

**Budget:** At most 10 CPU-minutes.

Enumerate all binary partitions of the three requests and all feasible two-packet repetition, uncoded, XOR and systematic erasure-coding actions. Then repeat the optimization with small correlated token alphabets and exact posterior decoding.

**Kill rule:** Reject if either condition holds.

- One fixed feedback partition is optimal in both regimes after reoptimizing the forward encoder.
- Adaptive partitioning gains less than one percentage point over the best fixed partition across a predeclared neighborhood of request probabilities and persistence levels.

### 6. Ideal dataset, independent unit and metric

- **Dataset:** MS COCO, using frozen visual tokens from different object regions.
- **Tasks:** Retrieve one object's representation, another object's representation, or the complementary representations required for a two-object relation.
- **Independent unit:** Original image, with all private requests and channel repetitions clustered together.
- **Primary metric:** Request-weighted exact semantic-token completion.
- **Secondary metric:** Downstream object and relation recognition accuracy.

Use simulated private requests with declared sampling probabilities, so that intention frequencies can be independently controlled.

### 7. Deadliest baseline and accounting

The strongest baseline is an **exhaustively optimized fixed feedback partition with a channel-conditioned universal forward encoder and mask-trained decoder**. Include joint learned token compression, nonlinear feature sharing, parity coding, RS/UEP, and all deadline-feasible packet permutations.

Charge all three feedback bits, their framing and protection, forward packet headers, token identifiers, feature extraction and partition selection. Every baseline receives the same reverse-link budget, including the opportunity to repurpose its bits.

**Novelty criterion:** If a conventional three-bit feedback scheme can communicate the complete private request and erase the advantage, the proposal fails at that feedback budget. The publication-scale experiment should therefore use substantially more private intentions than available feedback messages, such as 32 or 64 object-region queries.

---

## Proposal 3 — A Third View or a New Object? Active Perception Under Higher-Order Outages

**Source discipline:** Robotic active perception, ecological foraging and Bayesian experimental design.

### 1. Scientific question and decision contract

Can a distributed perception system reverse its decision between revisiting an uncertain object and exploring another object when two channels have identical marginal reliability **and identical pairwise erasure statistics**?

Robotic exploration allocates sensing effort according to the diminishing informational return of repeated observations. Migrate that mechanism into distributed semantic acquisition, where the number of observations ultimately available to the fusion model is uncertain.

| Contract component | Specification |
|---|---|
| Who observes what? | A sensing coordinator observes source-side uncertainty estimates and a causal history of completed delivery blocks. Three distributed sensors each have access to one selectable view. |
| When? | Before the sensors acquire their views and before the current delivery outcomes are known. |
| Which AI decision changes? | Allocate the third perception operation to another viewpoint of high-priority object \(A\), or acquire a first viewpoint of lower-priority object \(B\). |
| Wrong-decision cost | Excessive revisiting wastes semantic coverage. Excessive exploration leaves the important object insufficiently observed when deliveries fail together. |

Each sensor can acquire one view, run one backbone evaluation and transmit one fixed-size representation. The views are selected before the expensive observations exist.

### 2. Concrete equal-average-reliability reversal

Use a simple block-erasure channel. At the beginning of each block, draw a success probability \(s\). The three packets succeed independently conditional on \(s\).

| Block environment | Distribution of \(s\) | \(P(S_i)\) | \(P(S_iS_j)\) | \(P(S_1S_2S_3)\) |
|---|---|---:|---:|---:|
| Environment L | \(0\) with probability \(1/3\), \(0.75\) otherwise | 0.50 | 0.375 | 0.28125 |
| Environment H | \(0.25\) with probability \(2/3\), \(1\) otherwise | 0.50 | 0.375 | 0.34375 |

Both environments have

\[
P(E_i)=0.5,\qquad P(E_j\mid E_i)=0.75.
\]

Their first two reliability moments are identical. Their three-packet delivery probabilities differ.

For an analytical witness, suppose each acquired view independently resolves its target's uncertainty with probability \(r=0.8\), conditional on successful delivery. Resolving \(A\) has utility one and resolving \(B\) has utility \(0.2\).

After allocating two views to \(A\), the marginal value of another \(A\) view is

\[
\Delta_A
=r\left[P(S_3)-2rP(S_1S_3)+r^2P(S_1S_2S_3)\right].
\]

Consequently,

\[
\Delta_A^{L}=0.064,\qquad
\Delta_A^{H}=0.096.
\]

The marginal value of observing \(B\) is constant:

\[
\Delta_B=0.2(0.8)(0.5)=0.080.
\]

| Environment | Third \(A\) view | First \(B\) view | Optimal allocation |
|---|---:|---:|---|
| L | 0.064 | **0.080** | \(A,A,B\) |
| H | **0.096** | 0.080 | \(A,A,A\) |

**Predicted reversal:** Explore a new object in Environment L and revisit the important object in Environment H.

An adaptation rule that observes only average reliability and pairwise persistence cannot distinguish these environments.

### 3. Competing explanations

- **H1 — Higher-order acquisition value.** Three-way delivery dependence changes the marginal information gained from an additional observation, reversing the optimal sensing decision.
- **H2 — Redundant representation artifact.** The apparent benefit disappears when viewpoint selection, cross-view fusion, coding and interleaving are jointly optimized.

### 4. Decisive single-variable intervention

Shuffle **only the historical block-level cue used by the acquisition coordinator** across episodes matched for source uncertainty, marginal reliability and pairwise persistence.

Keep the complete candidate-view set, actual three-packet masks, downstream decoder and computation budget fixed. The candidate views can be cached offline for paired counterfactual evaluation, although the deployed policy receives access only to the selected views.

Generate temporally persistent environment regimes so preceding blocks provide causal predictive information. Measure an oracle-regime upper bound separately.

The distinguishing prediction is that even a perfectly calibrated first- and second-moment controller cannot reproduce the gain.

### 5. Cheapest fail-fast falsifier

**Budget:** At most 15 CPU-minutes.

Simulate discrete multi-view recognition using cached or synthetic calibrated classifier confusion matrices. Enumerate all eight delivery masks and every three-view allocation over two targets. Optimize a Bayes fusion decoder for each mask.

Sweep view informativeness, inter-view error correlation and relative object importance.

**Kill rule:** Reject if any of the following occurs.

- The analytical reversal cannot be reproduced.
- The winning allocation becomes identical across environments throughout the realistic recognition-error range.
- A causal history-based controller recovers less than 25% of the oracle allocation gain under persistent environment regimes.

### 6. Ideal dataset, independent unit and metric

- **Dataset:** Washington RGB-D Object Dataset, using multiple real viewpoints of physical objects.
- **Independent unit:** Disjoint physical object pairs, with viewpoints and channel trials nested within each pair.
- **Primary metric:** Importance-weighted reduction in classification log loss.
- **Secondary metrics:** Joint object recognition accuracy and acquisition regret.
- **Mechanistic check:** Estimated interaction between the third-order delivery probability and the value of reassessing object \(A\).

### 7. Deadliest baseline and accounting

The strongest baseline jointly optimizes a **channel-blind acquisition allocation, universal subset-trained fusion transformer, and channel-aware packet protection**.

Include optimized viewpoint diversity, learned feature selection, local RS/UEP, packet fragmentation and deadline-feasible interleaving across independent fading blocks whenever available. If the sensors can exchange features before transmission, explicitly charge that exchange and evaluate joint coding as an additional baseline.

Charge three acquisition operations, three backbone evaluations, three equal-size packets, headers, history processing and a charged two-bit acquisition command. No pilot-based channel estimation is required.

**Novelty criterion:** The acquisition reversal must persist after matching both marginal and pairwise reliability and allowing the strongest feasible downstream coding and fusion methods.

---

## Panelist C — Comparative Recommendation

| Criterion | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Imported mechanism | Optimal stopping | Bayesian questionnaire design | Active perception |
| AI decision | When to infer | What feedback should mean | What evidence to acquire |
| Matched channel statistics | Marginal timeliness | Marginal delivery | Marginal and pairwise delivery |
| Irreversible resource | Inference time | Feedback alphabet | Sensing opportunity |
| Primary scientific threat | Anytime decoding | Full-intention feedback | Cross-view redundancy |
| Initial falsification cost | 12 GPU-min | 10 CPU-min | 15 CPU-min |
| Priority | 2 | 3 | **1** |

**Lead recommendation — Proposal 3.** Its strongest scientific property is an explicit decision reversal under identical marginal reliability and identical pairwise persistence. This creates a particularly sharp test of whether higher-order channel statistics have genuine value for AI acquisition decisions. The mechanism also places adaptation upstream of representation creation, where downstream erasure coding has limited ability to recover evidence that was never acquired.

All numerical reversals above are analytical witnesses and proposed experimental predictions. None are reported empirical results.