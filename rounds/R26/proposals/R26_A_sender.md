# R26-A — Cross-Domain Mechanism Transfer · Sender Side

All four proposals are independent, untested hypotheses. They assume no existing datasets, checkpoints, or experimental results. Each budget includes serialization overhead, and each candidate has an explicit rejection criterion.

## R26-A1 — Proof-Carrying Semantic Transmission

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

**Formal verification — counterexample-guided abstraction refinement (CEGAR).** A partially reconstructed source can already establish a downstream proposition if every compatible completion produces the same answer.

Transmit a binary road-traversability map for connectivity queries revealed after transmission. The sender prioritizes tiles that eliminate alternative completions producing incorrect connectivity answers.

- Source: 256 × 256 binary map, partitioned into 1,024 tiles of 8 × 8 pixels.
- Budget: 32 packets × 32 bytes = **8,192 bits**.
- Each packet reserves two bytes for framing. Nine packets encode ternary tile states using two bits per tile. The remaining 23 packets carry up to 69 exact tiles, each requiring a 10-bit address and 64-bit payload.

The receiver computes connectivity under pessimistic and optimistic completions. Agreement certifies an answer.

**Prediction:** Certificate-directed refinement increases the fraction of provably answerable queries at fixed rate, especially where small unresolved regions determine global connectivity.

**2. Two Competing Explanations**

- **H1 — Logical complementarity:** Particular collections of tiles jointly establish a path or separating cut. Their value cannot be recovered from independent importance scores.
- **H2 — Ordinary structural salience:** Junction density, boundary complexity and graph centrality already identify the useful tiles.

**3. Decisive Discriminating Intervention**

Construct paired road configurations with matched local tile statistics and candidate-tile centrality. Manipulate distant connections so that the same candidate tiles form either a necessary series of refinements or redundant alternatives.

Compare certificate-directed selection against fixed independent rankings. H1 predicts a selection reversal and a corresponding certification advantage when logical dependencies change. Persistence of the original ranking without measurable loss supports H2.

**4. Cheapest Lethal Counterexample / Strong Baseline**

Run-length-coded masks, compressed skeleton graphs, connected-component labels and greedy shortest-path refinement, all charged at actual serialized length.

Include previously unseen rectangular road closures in the query distribution to test whether a compact graph representation remains sufficient. If conventional graph serialization dominates, reject the proposed mechanism.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Data:** SpaceNet road annotations rasterized under an explicitly defined traversability convention.
- **Independent units:** Geographically disjoint scenes, with held-out cities where feasible.
- **Primary metric:** Certified query coverage at zero incorrect certificates.
- **Secondary metrics:** False connectivity, false disconnection, abstention rate and coverage-versus-rate curves.

---

## R26-A2 — Collision-Sensitive Semantic Precision Allocation

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

**Numerical analysis — saltation matrices in hybrid dynamical systems.** Small state errors can change the timing of a discrete event, redirecting subsequent dynamics. Ordinary smooth-state sensitivities can miss this amplification.

A sender compresses a multi-object physical scene for receiver-side simulation. It allocates refinement bits according to predicted downstream error propagated through collision-time sensitivities.

- Source: 32 moving rigid spheres, each with three position and three velocity components.
- Shared conventions: object geometry, masses, integration rules and component ranges.
- Budget: 10 packets × 32 bytes = **2,560 bits**, including two framing bytes per packet.
- Eight packets encode all 192 components at 10 bits each.
- Two packets encode 30 refinements, each containing an 8-bit component address and eight additional precision bits.

**Prediction:** Event-aware allocation preferentially protects apparently insignificant state components that determine subsequent collision cascades.

**2. Two Competing Explanations**

- **H1 — Event-time amplification:** Precision matters disproportionately along state directions that perturb impact times and subsequent contact sequences.
- **H2 — Ordinary dynamical sensitivity:** Velocity magnitude, smooth trajectory gradients and proximity to contact explain the benefit.

**3. Decisive Discriminating Intervention**

Evaluate identical initial states under two simulator variants.

- Natural dynamics recompute collision times following compression.
- Controlled dynamics impose the uncompressed reference collision schedule while retaining state-dependent collision responses.

The reference schedule is used exclusively for the diagnostic intervention.

H1 predicts that the incremental advantage of saltation-aware allocation largely disappears under the controlled schedule. A persistent advantage of comparable magnitude favors H2.

**4. Cheapest Lethal Counterexample / Strong Baseline**

Uniform 12-bit state quantization, velocity-weighted precision, smooth-adjoint allocation and greedy single-component refinement evaluated through actual forward simulation.

The strongest inexpensive challenge is finite-difference refinement with a matched computation budget. Reject the mechanism if these alternatives match its accuracy and robustness.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Data:** Publicly reproducible CLEVRER-inspired rigid-body scenes, generated with continuous collision detection and released initial conditions.
- **Independent units:** Independently initialized scenes, with separate interaction configurations for testing.
- **Primary metrics:** Collision-pair F1, first-impact timing error and collision-order edit distance.
- **Secondary metrics:** Final-position error and accuracy on held-out counterfactual impulse queries.

---

## R26-A3 — Productive Omission Through Perceptual Crowding

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

**Visual psychophysics — peripheral crowding and feature misbinding.** A neighboring object can interfere with recognition of an otherwise visible target. Transmitting additional accurate content may therefore reduce downstream human performance.

A sender uses predicted interference between neighboring objects to decide which visual regions to omit when transmitting a briefly displayed peripheral scene.

- Source: 12 object slots containing previously unseen natural-image exemplars.
- Four slots have higher query probability. The actual recognition target is revealed after exposure.
- Budget: eight packets × 128 bytes = **8,192 bits**.
- Each packet contains four bytes of slot identification and framing plus 124 bytes of independently decodable visual content.
- Omitted slots receive a standardized neutral background.

**Prediction:** Under appropriate viewing conditions, suppressing particular neighboring objects improves expected recognition even when their own transmission would be visually accurate.

**2. Two Competing Explanations**

- **H1 — Feature misbinding:** Interference depends on target–flanker similarity, retinal eccentricity, relative orientation and spacing.
- **H2 — Generic clutter reduction:** Any comparable reduction in displayed content produces the same improvement.

**3. Decisive Discriminating Intervention**

Keep target bytes, object identities, packet count and target-query probabilities fixed. Manipulate flanker spacing, radial versus tangential arrangement, and target–flanker similarity while controlling isolated-object visibility.

Compare interference-directed omission against matched random and distance-based omission.

H1 predicts a geometry- and similarity-dependent advantage accompanied by fewer flanker-substitution errors. A uniform benefit across configurations supports H2.

Include a direct diagnostic condition that adds a previously omitted flanker without changing target bytes, testing whether additional information can actively worsen recognition.

**4. Cheapest Lethal Counterexample / Strong Baseline**

Nearest-neighbor suppression, bounding-box nonmaximum suppression, fixed geometric exclusion zones and independent query-probability allocation.

A simple geometric rule matching the full interference model would eliminate the need for the proposed learned sender. Category-label transmission is an additional lethal baseline for tasks permitting category-only answers.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Data:** COCO or LVIS instance crops composed into controlled peripheral displays.
- **Independent units:** Disjoint source photographs and object exemplars, with participant-level replication.
- **Primary metric:** Query-probability-weighted forced-choice exemplar recognition accuracy.
- **Secondary metrics:** Target–flanker substitution rate, response time and accuracy conditional on target transmission.
- **Essential validation:** Human observers under controlled fixation and exposure duration.

---

## R26-A4 — Collective Ambiguity Pinning for Identity Transmission

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

**Statistical physics — susceptibility and pinning in correlated systems.** Observing one variable can collapse uncertainty across an entire correlated region. A locally uncertain variable may consequently be less valuable than a moderately uncertain variable coupled to many others.

Consider transmitting curated object identities to a receiver that already possesses the same video and anonymous detection boxes. A frozen receiver generates a distribution over feasible tracking assignments.

The sender selects identity anchors according to their expected reduction in uncertainty across the full assignment distribution.

- Source: 64-frame clips containing up to 32 identities and 32 detections per frame.
- Shared conventions: deterministic detection ordering and identity naming.
- Budget: eight packets × eight bytes = **512 bits**.
- Each packet contains two framing bytes and three 16-bit anchors.
- Each anchor contains a 6-bit frame index, 5-bit detection index and 5-bit identity.

**Prediction:** Twenty-four strategically selected anchors resolve extended identity ambiguities more effectively than anchors selected by local entropy, especially through repeated occlusions.

**2. Two Competing Explanations**

- **H1 — Collective ambiguity:** A small number of anchors resolve correlated alternative identity assignments spanning many frames.
- **H2 — Exposure-weighted uncertainty:** Local ambiguity, track duration and proximity to occlusion sufficiently predict anchor utility.

**3. Decisive Discriminating Intervention**

Construct a controlled version of the receiver's assignment distribution by independently resampling its temporal blocks across selected occlusion boundaries, preserving framewise identity marginals while removing cross-boundary dependence.

Evaluate both distributions using matched posterior-generated ground truth, followed by validation on real annotations.

H1 predicts that the advantage of collective pinning contracts when long-range dependence is removed, despite unchanged framewise uncertainty. An unchanged advantage supports H2.

**4. Cheapest Lethal Counterexample / Strong Baseline**

Transmit identities immediately after occlusions, select maximum-entropy detections, rank entropy multiplied by remaining track length, and directly encode tracklet permutations or identity runs.

Charge permutation and run-length methods their actual bit costs. If conventional tracklet coding resolves the same ambiguity within 512 bits, reject the pinning approach.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Data:** DanceTrack and MOT17 annotations with identities stripped from the receiver's shared detections.
- **Independent units:** Entire video sequences, with no overlapping-window leakage.
- **Primary metrics:** Identity-switch count and identity assignment error over untransmitted detections.
- **Secondary metrics:** IDF1, association accuracy, posterior Brier score and degradation following one randomly erased packet.

---

## Comparative Research Prioritization

| Candidate | Imported mechanism | Distinct sender-side decision | Principal falsification risk |
|---|---|---|---|
| R26-A1 | Formal verification | Which refinements establish a proof? | Compact graph coding |
| R26-A2 | Hybrid dynamical systems | Which precision prevents event cascades? | Greedy forward simulation |
| R26-A3 | Visual psychophysics | Which accurate content should be withheld? | Simple geometric suppression |
| R26-A4 | Statistical physics | Which observations resolve collective uncertainty? | Tracklet permutation coding |

**Recommended first investigation: R26-A1.** It offers an exact correctness criterion, inexpensive deterministic experiments and a direct test of non-additive information value.

**Highest conceptual upside: R26-A3.** Its central prediction challenges the assumption that additional correctly decoded information necessarily improves semantic utility. Its principal cost is the need for controlled human evaluation.