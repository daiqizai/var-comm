# Clean-Room Independent Divergence — R25-A

Four independent research hypotheses, each targeting a different mechanism of sender-side semantic value. All budgets are proposed experimental constraints. No existing checkpoints, local datasets, or experimental results are assumed.

| Candidate | Scientific question | Fundamental mechanism | Initial budget |
|---|---|---|---:|
| R25-A1 | Can deliberate omission communicate information? | Informative selection | 96 bits/image |
| R25-A2 | Should two cameras make the same compression mistake? | Correlated quantization errors | 288 bits/pose |
| R25-A3 | Why is a plausible wrong token worse than a missing token? | Generative error amplification | 552 bits/image |
| R25-A4 | Can two individually worthless packets become indispensable together? | Non-additive semantic utility | 18 bits/map update |

---

## R25-A1 — Can deliberate omission communicate information?

### 1. Core Phenomenon or Prediction

Consider transmitting a crowd-density map divided into 64 spatial cells. The sender can transmit only eight cells, each using a 6-bit address and a 6-bit quantized count.

**Prediction:** A sender that deliberately varies its selection thresholds according to a shared random schedule can outperform conventional top-K transmission, even when it occasionally sacrifices more informative individual measurements.

The receiver can infer something about every omitted cell from the threshold it failed to cross.

The scientific question is whether a learned semantic encoder should optimize what the receiver can infer from its omissions alongside the information contained in transmitted values.

### 2. Two Competing Explanations

- **H1 — Informative omission.** Selection decisions establish useful, source-dependent constraints on untransmitted content. The receiver exploits these constraints to reconstruct missing information.
- **H2 — Representative sampling.** Improvements arise because randomized selection provides better spatial coverage and reduces sampling bias. Knowing the precise selection thresholds contributes negligibly.

### 3. Decisive Discriminating Intervention

Apply a randomized offset to each cell's estimated density score before top-K selection. Generate offsets from a source-independent shared seed.

Decode the **exact same transmitted packets** under two conditions:

- The receiver knows the realized selection offsets.
- The receiver knows their distribution but marginalizes over their unknown realizations.

Train equally capable receivers for both conditions. Provide both with identical transmitted values, addresses and selection cutoff information.

A substantial reconstruction advantage specifically on omitted cells supports **H1**. Equivalent performance despite adequate decoder capacity supports **H2**.

The transmitted observations remain identical throughout the intervention.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Compare against:

- Deterministic top-K with a selection-aware Bayesian decoder.
- Uniform coarse quantization of the entire density map.
- Classical sparse transform coding with explicitly charged coefficient addresses.

If deterministic selection or ordinary transform coding matches the proposed method at 96 bits, the case for deliberately engineered omission substantially weakens.

### 5. Ideal Data & Evaluation Metric

**Dataset:** [UCF-QNRF](https://www.crcv.ucf.edu/research/data-sets/ucf-qnrf/), containing diverse crowd photographs with individual head-point annotations.

- **Annotations:** Aggregate annotated head coordinates into an 8×8 count grid.
- **Independent source unit:** One original photograph. Keep crops from the same photograph together.
- **Sender input:** RGB image processed by a learned density estimator. Ground-truth counts are reserved for supervision and evaluation.
- **Primary metric:** Mean absolute count error over omitted cells.
- **Secondary metrics:** Multiscale grid count error, total-count MAE, omitted-cell uncertainty calibration and performance across budgets.

**PhD-scale contribution:** Establish when source-dependent missingness becomes a useful communication mechanism, and develop encoders that jointly optimize transmitted measurements and the evidential meaning of their absence.

---

## R25-A2 — Should two cameras make the same compression mistake?

### 1. Core Phenomenon or Prediction

Two synchronized cameras independently estimate corresponding human joint coordinates. Each transmits 12 joints using 6 bits per coordinate, giving a combined budget of 288 bits per pose.

Conventional independent quantization introduces separate localization errors.

**Prediction:** Deliberately correlating the two cameras' quantization errors can improve reconstructed 3D pose while leaving each camera's individual 2D reconstruction quality unchanged.

For rectified stereo geometry, depth depends on disparity. Common horizontal errors can cancel when the receiver computes the difference between views.

This raises a broader question about whether semantic encoders should coordinate what they discard.

### 2. Two Competing Explanations

- **H1 — Geometric cancellation.** Downstream accuracy depends predominantly on error components that disturb cross-view geometric relationships. Positively correlated horizontal errors preserve disparity.
- **H2 — Independent evidence accumulation.** Downstream accuracy depends predominantly on combining complementary noisy observations. Independent or negatively correlated errors improve the fused estimate.

### 3. Decisive Discriminating Intervention

Use unbiased stochastic rounding with identical quantization intervals and marginal rounding probabilities in both cameras.

Change only the coupling of the random numbers used for horizontal-coordinate rounding:

| Condition | Camera 1 | Camera 2 |
|---|---|---|
| Positive coupling | \(u\) | \(u\) |
| Independent coupling | \(u\) | \(v\) |
| Negative coupling | \(u\) | \(1-u\) |

Here \(u,v\) are independent uniform random variables generated from predetermined schedules.

Keep vertical quantization, cameras, source frames and receiver fixed.

Positive coupling producing the lowest depth error supports **H1**. Independent or negative coupling producing superior 3D recovery supports **H2**.

The intervention preserves each individual encoder's expected distortion and bit consumption.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Use conventional stereo rectification followed by:

- Independent scalar quantization and triangulation.
- Geometry-aware coordinate normalization.
- Direct disparity quantization as a centralized benchmark when both views are available at one sender.

If elementary geometry-aware quantization captures essentially all achievable benefit, a learned cooperative representation has little justification.

### 5. Ideal Data & Evaluation Metric

**Dataset:** [CMU Panoptic Studio](https://domedb.perception.cs.cmu.edu/), providing synchronized multiview recordings, camera calibration and reconstructed 3D skeleton annotations.

- **Annotations:** Calibrated camera matrices, corresponding 3D joints, joint confidence scores and synchronized RGB frames. Select 12 consistently available joints.
- **Independent source unit:** Complete recording session, with subject-disjoint evaluation where identities permit.
- **Controlled study:** Project annotated 3D joints into calibrated cameras to isolate quantization effects.
- **Realistic study:** Replace projected coordinates with independently estimated 2D poses.
- **Primary metric:** Absolute 3D mean per-joint position error, without alignment that removes global depth errors.
- **Secondary metrics:** Depth MAE, 95th-percentile joint error, per-view 2D error and sensitivity to camera separation.

**PhD-scale contribution:** Develop a theory and learned implementation of task-dependent cross-sender error correlation, extending from explicit coordinates to distributed visual features and spatial representations.

---

## R25-A3 — Why is a plausible wrong visual token worse than a missing token?

### 1. Core Phenomenon or Prediction

A visual autoregressive communication system transmits 64 coarse visual tokens from a 256-entry codebook. The receiver generates omitted fine-scale content.

The initial budget is 512 payload bits plus 40 protection bits, sufficient to identify and checksum four selected tokens using 6-bit addresses and 4-bit checksums.

**Prediction:** Some apparently harmless substitutions cause disproportionately severe semantic failures because the generative receiver constructs subsequent details consistent with the incorrect token.

A visually similar replacement can therefore be more damaging than an explicit erasure.

The sender should potentially prioritize protection according to the expected consequences of accepting a wrong token.

### 2. Two Competing Explanations

- **H1 — Generative amplification.** A corrupted token changes the conditional distribution of subsequently generated content. The receiver propagates the initial mistake into a coherent but incorrect scene.
- **H2 — Intrinsic semantic importance.** Damage primarily reflects information directly represented by the corrupted token. Subsequent generation contributes comparatively little additional harm.

### 3. Decisive Discriminating Intervention

For each clean image, cache the fine-scale tokens generated from its correct coarse representation.

Introduce the same controlled coarse-token substitution in two decoding conditions:

- **Free generation:** Regenerate all fine-scale descendants conditioned on the corrupted representation.
- **Clamped generation:** Replay the cached clean fine-scale tokens while retaining the corrupted coarse token.

Run the corresponding erasure controls under both conditions.

Measure how much of the substitution-versus-erasure performance gap survives clamping.

If the gap largely disappears, **H1** is supported. If it persists, **H2** is supported.

Clamping is exclusively a causal diagnostic. It receives no credit as a deployable communication method.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Compare the learned protection policy against:

- Uniform checksum allocation.
- Conventional block-level error detection with erasure recovery.
- Protection ranked by token frequency, reconstruction sensitivity or codebook distance.

Evaluate all methods at the same total bit budget and injected corruption distribution, charging every protection flag and address.

If a conventional checksum scheme or simple sensitivity ranking removes the catastrophic failures equally well, learned amplification-aware protection loses its practical justification.

### 5. Ideal Data & Evaluation Metric

**Dataset:** [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/), with rendered scenes, object attributes, spatial relationships, question-answer pairs and executable functional programs.

- **Annotations:** Object color, shape, size, material, location, relationships and question programs.
- **Independent source unit:** One underlying scene. Keep every question and corruption realization associated with that scene in the same split.
- **Sender input:** Image only. Individual evaluation questions remain unavailable during encoding.
- **Primary metric:** Excess question-answer error caused by substitution relative to erasure.
- **Secondary metrics:** Object-attribute corruption, relational reasoning failures, number of unrelated objects changed and worst-5% semantic loss.
- **Critical control:** Validate the visual evaluator against clean reconstructions and manually audit a subset of attributed failures.

**PhD-scale contribution:** Establish a causal measure of generative error propagation and use it to design asymmetric source-token protection, corruption detection and selective omission policies.

---

## R25-A4 — Can two individually worthless packets become indispensable together?

### 1. Core Phenomenon or Prediction

A receiver possesses an incomplete road graph. A sender observes higher-resolution satellite imagery and can update only two out of 256 predefined candidate road segments.

Each update requires an 8-bit segment address and a 1-bit existence decision, giving an 18-bit budget.

Suppose a useful route contains two missing consecutive road segments. Transmitting either segment individually may provide zero routing improvement. Transmitting both can restore connectivity across an entire neighborhood.

**Prediction:** Independently ranking packets by their marginal task value can systematically discard the most valuable packet combinations.

The central question is whether semantic importance is fundamentally a property of sets of transmitted facts.

### 2. Two Competing Explanations

- **H1 — Structural complementarity.** Packet value depends on whether multiple updates jointly complete a downstream operation, such as establishing a connected route.
- **H2 — Shared uncertainty.** Apparent packet synergy primarily arises because nearby road segments share visual evidence, prediction errors and environmental conditions. A sufficiently accurate uncertainty model can recover their value without explicitly modeling downstream connectivity.

### 3. Decisive Discriminating Intervention

Hold the satellite image, sender predictions, candidate segment pair and local road geometry fixed.

Modify only distant connections in the receiver's shared graph, creating two controlled versions:

- Both proposed segments are required to complete a useful route.
- A distant bypass makes the same two segments collectively redundant.

For each version, evaluate the four possible update sets and compute the interaction:

\[
I(i,j)=U(\{i,j\})-U(\{i\})-U(\{j\})+U(\varnothing),
\]

where \(U\) measures routing utility.

A large change in interaction caused solely by distant connectivity supports **H1**. Interaction remaining predominantly associated with the unchanged visual uncertainty supports **H2**.

Evaluate whether a sender can predict this interaction before receiving ground-truth segment labels.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Use the shared graph and ordinary calibrated segment probabilities to implement:

- Shortest-path completion heuristics.
- Bridge and bottleneck detection.
- Exhaustive two-packet expected-utility selection.

With 256 candidates, there are only 32,640 unordered pairs, making exhaustive comparison a particularly strong initial baseline.

If elementary graph algorithms achieve the same routing utility, a learned combinatorial selector requires further justification.

### 5. Ideal Data & Evaluation Metric

**Dataset:** [SpaceNet 3 Road Network Detection](https://www.spacenet.ai/spacenet-roads-dataset/), providing satellite imagery and road-centerline annotations across four cities.

- **Annotations:** Georeferenced road centerlines, intersection geometry and road categories.
- **Constructed experimental inputs:** Incomplete receiver graphs, candidate segments, controlled missing links, distant bypass conditions and origin-destination queries.
- **Independent source unit:** Geographically separated road-network regions. Hold out entire cities for generalization testing.
- **Primary metric:** Average Path Length Similarity (APLS).
- **Secondary metrics:** Reachable origin-destination fraction, route-length regret, false-connectivity rate and utility gap relative to the oracle packet pair.
- **Critical control:** Generate candidate addresses from information already shared by both endpoints, preventing ground-truth graph leakage.

**PhD-scale contribution:** Develop semantic coding methods that recognize complementary and substitutable information under strict budgets, including cases where individual packet importance gives the wrong transmission decision.

---

## Comparative research judgment

| Candidate | Central intellectual opportunity | Main scientific risk |
|---|---|---|
| **R25-A1** | Learning to communicate through selective absence | Classical selection-aware inference may suffice |
| **R25-A2** | Designing the joint structure of distributed representation errors | Elementary stereo geometry may explain most gains |
| **R25-A3** | Separating direct semantic damage from generative amplification | Findings may depend strongly on the generative architecture |
| **R25-A4** | Establishing when semantic value is intrinsically non-additive | Classical graph optimization may dominate learned selection |

**My recommendation is R25-A3 as the strongest initial PhD direction**, particularly given the stated expertise in discrete visual representations and generative semantic communication. It offers a direct causal experiment, a meaningful asymmetric error-cost problem and a natural progression toward sender-side representation design.

**R25-A1 is the highest-risk conceptual alternative.** Its most interesting possibility is that the optimal sender learns to design the meaning of missing information itself.

These are prospective research hypotheses. The dataset descriptions were checked against public sources, but experimental novelty and empirical effects remain unverified. No local files were inspected, and no Git commands were run.