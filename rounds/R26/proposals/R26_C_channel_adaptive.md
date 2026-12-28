# R26-C — Cross-Domain Mechanism Transfer

Four independent proposals developed from first principles. All numerical examples are analytical constructions, with no assumed datasets, checkpoints, or experimental results.

## Common experimental discipline

- **Equal reliability.** Construct paired channel conditions with identical marginal packet delivery probabilities, transmission budgets, and deadlines. Match stronger statistics wherever possible.
- **Strict causality.** Deployable policies infer channel conditions exclusively from completed historical observations. Oracle condition labels establish upper bounds.
- **Fair competition.** Include equal-byte RS/MDS coding, interleaving, the best pooled development-set policy, and a causal empirical plug-in estimator.
- **Shuffled control.** Permute historical condition information across matched evaluation episodes while preserving source inputs and realized channel outcomes.
- **Statistical independence.** Split and bootstrap by independent source units. Repeated channel realizations provide paired measurements, not additional independent samples.

---

# R26-C1 — Option Value of AI Deferral Under Higher-Order Outage Dependence

### 1. Source discipline principle + four-part contract

**Source principle — Real options and clinical selective prediction.** The value of postponing an irreversible decision depends on the probability of obtaining useful future information.

Consider three transmission opportunities, with `1` denoting successful delivery.

| Condition | Equiprobable delivery patterns | Marginal reliability | At least one success |
|---|---|---:|---:|
| E | 000, 011, 101, 110 | 0.50 | 0.75 |
| O | 111, 100, 010, 001 | 0.50 | 1.00 |

Both conditions have identical individual and pairwise delivery statistics. Only third-order dependence changes.

- **Who observes what:** An industrial inspection controller observes a lightweight classifier's calibrated confidence and historical delivery masks. A remote specialist supplies a more accurate prediction.
- **When:** Before the three future delivery opportunities, the controller must commit to immediate classification or divert the item for delayed inspection.
- **AI decision flip:** Immediately classify under E, defer under O.
- **Wrong-decision cost:** Avoidable classification errors or unnecessary production delays.

**Analytical witness.** Let immediate error risk be \(0.25\), diversion cost \(0.21\), and specialist error zero for the illustrative construction. Failed delivery triggers the original prediction.

\[
R_{\mathrm{defer}}=0.21+0.25P(000).
\]

| Condition | Immediate risk | Deferral risk | Optimum |
|---|---:|---:|---|
| E | 0.250 | 0.2725 | Immediate |
| O | 0.250 | 0.2100 | Defer |

The decision reverses despite identical first- and second-order reliability statistics.

### 2. Two competing explanations

- **H1:** Higher-order outage dependence changes the economically optimal AI rejection boundary.
- **H2:** Mean reliability, conventional burst statistics, and ordinary confidence calibration sufficiently explain deferral performance.

### 3. Decisive discriminating intervention

Generate paired parity-constrained channel blocks with identical source examples and pairwise statistics. Train a causal estimator of complete-window failure from previous blocks.

Compare confidence-only rejection, mean-aware rejection, pairwise-aware rejection, and higher-order-aware rejection.

Shuffle the historical condition estimates between episodes. H1 predicts that the additional benefit disappears under shuffling.

### 4. Cheapest lethal counterexample / strong baseline

Transmit the complete specialist decision three times. For a sufficiently small prediction, repetition already achieves the maximum possible recovery probability whenever any packet survives.

Also test RS/MDS coding, deadline-compatible interleaving, the best fixed rejection threshold, and a rolling empirical estimate of \(P(000)\).

**Kill criterion:** A fixed rejection policy or feasible interleaver eliminates the adaptive advantage across realistic specialist accuracies and delay costs. If the empirical plug-in matches learned adaptation, retain the decision-theoretic contribution and discard claims of learned-policy superiority.

### 5. Ideal public data & task-faithful evaluation

**Data:** MVTec AD, using lightweight and high-capacity visual inspection models.

**Independent units:** Distinct physical inspection examples, grouped by specimen where identifiers permit.

**Primary metric:** Expected misclassification-plus-diversion cost per item.

**Secondary metrics:** Deferral rate, defect escape rate, deadline failures, and regret against the condition-aware oracle.

---

# R26-C2 — Feedback-Coupled Bayesian Active Learning

### 1. Source discipline principle + four-part contract

**Source principle — Sequential experimental design.** The best initial experiment depends on whether its result can inform the next experiment.

An edge learner selects two annotation requests. The first uplink succeeds with probability \(0.5\), the first return opportunity succeeds with probability \(0.5\), and the second uplink is reliable. A fixed-size null response occupies the return opportunity when the first request fails.

| Condition | First uplink reliability | Return reliability | Timely feedback given first delivery |
|---|---:|---:|---:|
| Coupled | 0.50 | 0.50 | 0.90 |
| Anticoupled | 0.50 | 0.50 | 0.10 |

- **Who observes what:** The edge learner observes its unlabeled candidate pool and historical request-response outcomes. A remote annotator observes successfully delivered requests.
- **When:** The learner selects the first example before either channel outcome. It selects the second using only feedback already received. The remote learner ultimately uses all acquired labels.
- **AI decision flip:** Select a balanced, branching query under coupling and an immediately valuable extreme query under anticoupling.
- **Wrong-decision cost:** Waste a scarce annotation opportunity and increase downstream prediction error.

**Analytical witness.** Let a latent ordinal preference \(Z\) be uniform over four ordered hypotheses. Available queries are

\[
T_i=\mathbf 1[Z\geq i],\qquad i\in\{1,2,3\}.
\]

Give the three downstream binary predictions error weights \((0.45,0.10,0.45)\).

Conditional on first-request delivery, optimal residual weighted risks are

\[
R_{\mathrm{middle}}=0.1125(1-q),
\qquad
R_{\mathrm{extreme}}=0.025,
\]

where \(q\) is timely feedback probability conditional on first delivery. A lost first request contributes the same optimal single-query risk to both strategies.

| Condition | Full middle-first risk | Full extreme-first risk | Optimum |
|---|---:|---:|---|
| Coupled | 0.074375 | 0.081250 | Middle |
| Anticoupled | 0.119375 | 0.081250 | Extreme |

### 2. Two competing explanations

- **H1:** Forward-return dependence changes the value of adaptive experimentation and therefore the optimal first training example.
- **H2:** The number of delivered annotations and marginal feedback reliability fully determine learning performance.

### 3. Decisive discriminating intervention

Hold annotation budgets, individual link reliabilities, source pools, and expected acquired-label counts fixed. Change only the coupling between request delivery and timely response.

Compare a branching acquisition policy against nonadaptive batch selection, ordinary uncertainty sampling, and expected information gain calculated using marginal reliability alone.

Shuffle historical request-response coupling estimates across episodes while preserving realized communication traces.

### 4. Cheapest lethal counterexample / strong baseline

Test equal-byte RS/MDS protection, interleaving within annotation deadlines, the best fixed query pair, and a causal empirical conditional-feedback estimator.

The strongest architectural counterexample is transmitting a compact contingent query tree so the remote annotator can choose the second request locally.

**Kill criterion:** Remote delegation or equal-budget contingent instructions remove the need for channel-adaptive acquisition. The proposal is strongest where candidate data remain exclusively at the edge.

### 5. Ideal public data & task-faithful evaluation

**Data:** MovieLens ratings for simulated new-user preference elicitation, with the ordinal construction serving as a controlled preliminary benchmark.

**Independent units:** Held-out users, with temporally separated elicitation and evaluation items.

**Primary metric:** Held-out preference prediction regret after exactly two annotation opportunities.

**Secondary metrics:** NDCG@10, relevant-item recall, acquired-label count, and first-query decision accuracy.

---

# R26-C3 — Bayesian Team Games for Distributed AI Specialization

### 1. Source discipline principle + four-part contract

**Source principle — Bayesian team theory and algorithmic game theory.** A specialist's marginal contribution depends on which other specialists are likely to participate successfully.

Four distributed AI workers receive the same observation. Each can execute one of two specialist models, A or B, within its compute budget. Exactly two workers receive the observation successfully.

Define three possible reception-pair matchings.

\[
M_1=\{12,34\},\quad M_2=\{13,24\},\quad M_3=\{14,23\}.
\]

Select a matching according to the following probabilities, then uniformly select one of its two pairs.

| Condition | \(P(M_1)\) | \(P(M_2)\) | \(P(M_3)\) |
|---|---:|---:|---:|
| X | 0.10 | 0.45 | 0.45 |
| Y | 0.45 | 0.10 | 0.45 |

Every worker has reliability \(0.5\). Every observation reaches exactly two workers.

- **Who observes what:** A coordinator observes historical joint reception masks and available specialist models. Individual workers know their assignments and their own reception outcomes.
- **When:** Assignments occur before current reception outcomes. Workers cannot coordinate again before inference.
- **AI decision flip:** Assign AABB under X and ABAB under Y, fixing worker 1 to specialist A.
- **Wrong-decision cost:** Both successful workers execute the same specialist, leaving the required expertise unavailable.

**Analytical witness.** Assume equally likely A-type and B-type tasks and perfect specialist performance within each domain.

| Assignment | Accuracy under X | Accuracy under Y |
|---|---:|---:|
| AABB | 95.0% | 77.5% |
| ABAB | 77.5% | 95.0% |
| ABBA | 77.5% | 77.5% |

With equally frequent conditions, optimal adaptation achieves 95% accuracy against 86.25% for the best fixed assignment.

### 2. Two competing explanations

- **H1:** Joint participation structure determines the optimal distribution of AI expertise.
- **H2:** Individual worker reliability, total successful workers, or ordinary ensemble diversity sufficiently determine performance.

### 3. Decisive discriminating intervention

Rewire reception-pair probabilities while preserving every worker's marginal reliability, the exact successful-worker count, source observations, and aggregate compute.

Compare adaptive specialist assignment, fixed balanced assignment, randomized assignment, and reliability-weighted assignment.

Shuffle the estimated reception graph between conditions. Also randomly permute worker identities to exclude hardware-specific advantages.

### 4. Cheapest lethal counterexample / strong baseline

Test equal-byte RS/MDS multicast, deadline-compatible temporal interleaving, exhaustive optimization over all 16 fixed binary assignments, and empirical pair-frequency optimization.

Two particularly strong competitors are a compute-matched universal model and a compact mixture-of-experts model executing at every worker.

**Kill criterion:** Universal inference or post-reception coordination achieves equivalent task performance within the same compute, communication, and latency budgets.

### 5. Ideal public data & task-faithful evaluation

**Data:** MS COCO, partitioning object categories into complementary specialist groups and subsequently testing naturally co-occurring categories.

**Independent units:** Distinct source images, keeping all crops and augmentations within their originating split.

**Primary metric:** End-to-end object detection mAP under fixed aggregate inference FLOPs and transmitted bytes.

**Secondary metrics:** Class-balanced recall, missed-category rate, duplicate computation, and assignment regret.

---

# R26-C4 — Informative Missingness as a Channel-Adaptive Bayesian Classifier

### 1. Source discipline principle + four-part contract

**Source principle — Missing-not-at-random inference from biostatistics.** The observation process can contain predictive information when missingness depends on a latent physical state.

Consider wearable activity classification. A hidden motion state influences both the target activity and the temporal structure of packet losses.

Define two families of four-packet delivery masks.

\[
B=\{1100,0011\},\qquad
A=\{1010,0101\}.
\]

Within each family, choose uniformly.

| Condition | \(P(B\mid\text{moving})\) | \(P(B\mid\text{stationary})\) |
|---|---:|---:|
| Positive coupling | 0.80 | 0.20 |
| Reversed coupling | 0.20 | 0.80 |

Assume balanced activities for the analytical construction. Every packet has reliability \(0.5\), even conditional on activity. Every window delivers exactly two packets. The unconditional mask distribution is identical across conditions.

- **Who observes what:** A receiver observes surviving source features, the completed current delivery mask, and historical labeled calibration windows.
- **When:** Classification occurs immediately after the current four-packet window. The coupling estimator uses exclusively earlier audited labels.
- **AI decision flip:** For ambiguous received content and a B-family mask, predict moving under positive coupling and stationary under reversed coupling.
- **Wrong-decision cost:** Systematic activity misclassification caused by applying the wrong missingness likelihood.

**Analytical witness.** For uninformative surviving content,

\[
P(\mathrm{moving}\mid B)=
\begin{cases}
0.8 & \text{positive coupling},\\
0.2 & \text{reversed coupling}.
\end{cases}
\]

A correctly adapted classifier achieves 80% accuracy in this ambiguous stratum. A classifier applying the opposite condition achieves 20%. A pooled mask-only classifier achieves 50%.

### 2. Two competing explanations

- **H1:** The temporal missingness mechanism provides condition-dependent Bayesian evidence beyond surviving source content.
- **H2:** Apparent gains arise from synthetic label leakage, dataset bias, or an inadequate feature reconstruction baseline.

### 3. Decisive discriminating intervention

Use a three-stage experiment.

1. Establish the analytical construction.
2. Generate channel dependence from a continuous physical motion proxy withheld from the decoder, avoiding direct label-conditioned simulation.
3. Validate the proposed association using synchronized real motion and packet-delivery measurements if available.

Independently shuffle masks across examples while preserving their complete empirical distribution. Separately shuffle historical coupling estimates across conditions.

H1 predicts that breaking either relationship reduces performance.

### 4. Cheapest lethal counterexample / strong baseline

Use equal-byte RS/MDS reconstruction, temporal interleaving, the best pooled mask-aware classifier, and a causal empirical missingness-likelihood estimator.

The strongest counterexample is allocating one protected source bit to communicate motion intensity directly.

**Kill criterion:** A protected motion indicator or ordinary reconstruction eliminates the improvement, or the proposed coupling cannot be demonstrated independently of synthetic label conditioning.

### 5. Ideal public data & task-faithful evaluation

**Data:** UCI HAR or PAMAP2 for controlled activity-recognition experiments. Physical validation requires an additional synchronized delivery-trace collection.

**Independent units:** Held-out participants, with nonoverlapping evaluation windows.

**Primary metric:** Participant-macro F1 under identical transmitted-byte budgets.

**Secondary metrics:** Negative log-likelihood, calibration error, ambiguous-window accuracy, and degradation following coupling reversal.

---

## Comparative assessment

| Candidate | Imported mechanism | Reliability statistics matched | AI decision | Main scientific vulnerability |
|---|---|---|---|---|
| **R26-C1** | Real options | Marginals and all pairwise statistics | Classify or defer | Practical outage dependence may be insufficient |
| **R26-C2** | Sequential experimental design | Forward and feedback marginals | Which example to acquire | Contingent query delegation |
| **R26-C3** | Bayesian team games | Every worker marginal and exact reception count | Specialist placement | Compute-matched universal model |
| **R26-C4** | Informative missingness | Conditional marginals, reception count, unconditional mask distribution | Bayesian class prediction | Physical coupling validity |

## Recommended prioritization

1. **R26-C3 — Strongest overall.** Exact reception-count matching, an explicit 8.75-percentage-point analytical adaptive advantage, and a direct AI specialization decision.
2. **R26-C1 — Cleanest theoretical result.** The decision reversal survives matching every pairwise delivery statistic. Particularly suitable for an initial falsification study.
3. **R26-C2 — Strongest learning-centric direction.** Channel dependence changes the training data acquisition strategy itself.
4. **R26-C4 — Highest-risk exploratory direction.** Scientifically distinctive, but its credibility depends on demonstrating a genuine physical missingness mechanism.

**Recommended first experiment:** Run C3 and C1 as independent analytical and simulation studies before investing in learned channel-conditioned policies. Require both to outperform their strongest feasible fixed and coding-based competitors, and explicitly measure whether a simple causal empirical estimator already captures the entire adaptive gain.