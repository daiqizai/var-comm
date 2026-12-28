# Panelist A · Cycle 6 · Round 21
## Sender-side semantic value — Layer 1

I would pursue three independent hypotheses about **why the semantic value of a source bit can differ radically from its reconstruction value**.

| Proposal | Underlying mechanism | What the sender should recognize |
|---|---|---|
| 1. Semantic Memory Poisoning | Persistent neural receiver state | A locally insignificant error that survives into future predictions |
| 2. Phase Ambiguity Anchors | Collective inference under physical constraints | A single observation that resolves many unobserved variables |
| 3. Complementary Geometry | Combinatorial task feasibility | Multiple individually worthless corrections that become valuable together |

All numerical thresholds below are proposed experimental decision criteria, not established results.

---

## Proposal 1 — Semantic Memory Poisoning in Stateful Video Communication

### 1. Title & 3-minute scientific question

**Which video corrections deserve transmission because the receiver will remember them?**

Consider collaborative video annotation or remote video editing. Both endpoints possess the video. The sender has authoritative temporally consistent object masks, while the receiver uses a frozen **SAM 2.1** model to propagate sparse transmitted annotations.

A visibly inaccurate mask on an isolated frame might disappear naturally in the next prediction. Conversely, a nearly correct mask during an object crossing might allow the receiver to associate the wrong appearance with an object identity for hundreds of subsequent frames.

Can the sender predict which corrections prevent persistent semantic errors, independently of their immediate reconstruction benefit?

### 2. Concrete phenomenon

At matched instantaneous mask distortion and packet length, I predict at least a **5× difference in cumulative future identity error** between corrections around ambiguous object interactions and ordinary corrections.

| Information class | Example |
|---|---|
| Worth transmitting | A small identity-disambiguating correction immediately before objects separate |
| Safe to omit | Large but transient boundary errors that resolve automatically |
| Catastrophic | A valid-looking correction associating the distractor with the target's persistent identity |

### 3. Competing explanations

- **H1 — Memory-mediated amplification.** Receiver memory makes certain source errors causally responsible for prolonged downstream failures.
- **H2 — Persistent visual difficulty.** Difficult frames simply occur in difficult sequences. The apparent long-term value of a correction comes from correlations in scene difficulty.

### 4. Decisive single-variable intervention

Transmit exactly the same corrective mask and display exactly the same corrected output at frame \(t\).

Change only **which mask enters the receiver's memory encoder**.

- **Arm A:** Encode the corrected mask into memory.
- **Arm B:** Encode the original predicted mask into memory.

Keep the memory schedule, image features, subsequent inputs, other state variables at the intervention, and computation identical.

Measure identity divergence over the following 100 frames.

A large difference isolates the causal contribution of the stored mask. The immediate visual improvement is identical.

### 5. Cheapest fail-fast falsifier

- **Frozen model:** `sam2.1_hiera_tiny.pt`.
- **Experiment:** Approximately 50 annotated object crossings or disappearances, with matched ordinary-frame controls.
- **Kill condition:** Correcting the memory produces less than 10% relative reduction in subsequent identity-error frames, or immediate mask IoU predicts future correction value as effectively as a memory-aware predictor.

No model training is necessary for this first experiment.

### 6. Dataset, independent unit & metrics

- **Dataset:** MOSE and YouTube-VOS, emphasizing repeated appearances, occlusions and visually similar instances.
- **Independent unit:** Original video sequence.
- **Metrics:** Identity-switch count, wrong-instance frames, time until identity recovery, cumulative identity-conditioned mask IoU, and annotation bits per correctly tracked object-minute.

### 7. Strongest killer baseline

**Motion-compensated binary-mask coding with entropy-coded residuals, sparse corrective clicks, explicit track IDs, adaptive keyframes and periodic memory resets.**

A particularly dangerous bypass is transmitting a few object-disambiguating clicks whenever tracking confidence drops.

The proposal survives only if the sender can forecast consequential memory contamination **before ordinary confidence or residual-based triggers identify it**, or distinguish between corrections that should be displayed and corrections that should also be remembered.

**PhD-scale contribution:** A theory and practical estimator of the future causal value of source observations in stateful neural decoders.

---

## Proposal 2 — One Phase Bit Can Resolve an Entire Audio Region

### 1. Title & 3-minute scientific question

**Can a sender compress editable audio by communicating the right ambiguity-resolving observations?**

Consider remote music remixing. The receiver already possesses a mono mixture \(M=X+Y\). The sender possesses the isolated vocal and accompaniment stems and wants to enable arbitrary independent remixing.

For each nonzero complex STFT mixture coefficient, write

\[
X=e^{j\angle M}(a+jsh),\qquad
Y=M-X,
\]

where \(a\in\mathbb R\), \(h\geq0\), and \(s\in\{-1,+1\}\).

Even after communicating quantized \(a\) and \(h\), a binary reflection ambiguity remains. However, overlapping STFT coefficients must collectively represent realizable waveforms.

**Could a small number of strategically transmitted phase signs determine many otherwise ambiguous coefficients through waveform consistency?**

### 2. Concrete phenomenon

I predict a regime in which transmitting **5% of ambiguous phase signs** recovers more than **50% of the achievable phase-related reconstruction gain**.

The gain should depend strongly on which signs are transmitted.

| Information class | Example |
|---|---|
| Worth transmitting | Phase signs that constrain several overlapping time-frequency neighborhoods |
| Safe to omit | Signs already determined by waveform consistency or reliable local harmonic structure |
| Catastrophic | An incorrect anchor that induces coherent phase errors across a connected region |

The scientific target is collective inference of missing information, beyond conventional energy-based bit allocation.

### 3. Competing explanations

- **H1 — Collective ambiguity.** Conditional uncertainty concentrates into coupled groups of phase choices. Sparse observations can resolve entire groups.
- **H2 — Local uncertainty.** Remaining phase errors are essentially independent, or consistency already determines most of them without transmitted anchors.

### 4. Decisive single-variable intervention

Hold fixed the quantized coefficient representation, number of sign bits, decoder initialization and number of consistency-projection iterations.

Change only **the positions of the transmitted signs**.

- **Arm A:** Sender-selected signs with high predicted nonlocal influence.
- **Arm B:** Signs matched for magnitude, local uncertainty and existing reconstruction error, with low predicted influence.

Measure improvement exclusively on **untransmitted** coefficients, excluding the anchor positions themselves.

This removes the direct advantage of accurately transmitting important local coefficients. Both arms pay for their position information.

### 5. Cheapest fail-fast falsifier

Use an exact mathematical front end with no learned model.

- Two-source mixtures from real isolated music stems.
- 1,024-sample Hann STFT, 256-sample hop.
- Fixed quantization of \(a\) and \(h\).
- Alternating STFT-consistency projection and nearest permitted phase-branch selection.
- Test individual correct, omitted and deliberately inverted anchors.

**Kill condition:** At relevant operating rates, selected anchors produce less than 0.5 dB improvement over energy- and uncertainty-matched anchors on untransmitted coefficients, or ordinary consistency projection eliminates nearly all useful ambiguity before any anchors are sent.

### 6. Dataset, independent unit & metrics

- **Dataset:** MUSDB18-HQ for real recordings and Slakh2100 for controlled instrumentation with aligned symbolic ground truth.
- **Independent unit:** Song, with artist-disjoint evaluation where possible.
- **Metrics:** Stem SI-SDR, residual interference after removing a requested instrument, energy-weighted phase-branch correctness on omitted bins, and instrument-attributed note-event F1.

Test arbitrary remix gains selected after encoding.

### 7. Strongest killer baseline

**Direct Opus coding of one isolated stem with subtraction from the shared mixture**, alongside entropy-coded complex ratio masks, conventional phase prediction and consistency reconstruction.

This baseline is especially dangerous because only one independent stem needs to be communicated.

The proposal survives if collective ambiguity provides substantial savings **after** charging for coefficient magnitudes, anchor locations, quantization and protection. It fails if transmitting ordinary waveform residuals is cheaper.

**PhD-scale contribution:** Develop a learned conditional audio codec that identifies sparse observations capable of resolving coupled physical ambiguities, with explicit protection against erroneous anchors.

---

## Proposal 3 — When Two Worthless Geometry Packets Become Invaluable Together

### 1. Title & 3-minute scientific question

**Is semantic source coding fundamentally non-additive when downstream tasks require geometric feasibility?**

Consider transmitting a high-resolution indoor 3D environment to a receiver that must subsequently answer arbitrary navigation queries for agents of different sizes.

The receiver first reconstructs a coarse occupancy or signed-distance representation.

Suppose a valid corridor contains two narrow passages that coarse quantization mistakenly closes. Correcting either passage individually produces zero improvement in end-to-end connectivity. Correcting both restores an entire family of routes.

Can this phenomenon be sufficiently prevalent in real environments to invalidate conventional greedy semantic importance allocation?

### 2. Concrete phenomenon

Define \(U(S)\) as the fraction of successful, geometrically valid navigation queries after transmitting refinement set \(S\).

For two packets \(i,j\), define their interaction value

\[
\Gamma_{ij}
=
U(\{i,j\})-U(\{i\})-U(\{j\})+U(\varnothing).
\]

I predict that at intermediate compression rates, a substantial fraction of achievable navigation improvement will come from packet groups satisfying

\[
U(\{i\})\approx U(\{j\})\approx U(\varnothing),
\qquad
\Gamma_{ij}>0.
\]

| Information class | Example |
|---|---|
| Worth transmitting | A complete group of clearance corrections along a feasible corridor |
| Safe to omit | Large surface refinements that affect neither clearance nor route quality |
| Catastrophic | A false opening that creates a geometrically impossible shortcut |

### 3. Competing explanations

- **H1 — Structural complementarity.** Navigation utility contains substantial positive interactions between spatially separated source refinements.
- **H2 — Independent bottlenecks.** Most measurable gain comes from individually important doorways, obstacle boundaries and narrow passages. A good scalar importance map is sufficient.

### 4. Decisive single-variable intervention

Construct two environments from the same real indoor geometry, preserving the two candidate refinement regions and their local reconstruction errors.

Change only **the availability of a remote alternative route**.

- **Arm A:** Both candidate passages are required in series.
- **Arm B:** An alternative route makes one passage unnecessary.

Transmit the same paired refinements at identical cost. Calculate the full two-packet factorial interaction in both environments using matched budget padding.

H1 predicts a sharp change in the interaction term despite unchanged local geometry. H2 predicts that local importance explains most practical refinement gains.

Use this controlled experiment to establish the mechanism, then measure its prevalence on untouched environments.

### 5. Cheapest fail-fast falsifier

No neural training is required.

1. Rasterize real indoor mesh floor plans at 2 cm resolution.
2. Create coarse representations at 10–20 cm resolution.
3. Generate fixed-cost local occupancy refinement packets.
4. Estimate singleton and pairwise utility using ordinary graph search across held-out start–goal pairs and agent radii.

**Kill condition:** On untouched buildings, an oracle pair-aware allocator improves valid-route success by less than three percentage points over an oracle singleton-greedy allocator throughout the meaningful rate range.

If even oracle knowledge provides little advantage, learning packet complementarities is unlikely to justify a PhD.

### 6. Dataset, independent unit & metrics

- **Dataset:** HM3D or real building scans with reference meshes.
- **Independent unit:** Building.
- **Metrics:** Collision-free route success verified against the original mesh, false-reachability rate, missed-reachability rate, valid-path length stretch and bits per environment.

Start–goal locations and agent dimensions are revealed after transmission.

### 7. Strongest killer baseline

**A compressed navigation mesh or clearance-annotated medial-axis graph**, augmented with entropy-coded local geometry and conventional octree occupancy coding.

A topology graph could defeat the entire proposal if the task requires only yes/no connectivity.

The stronger scientific regime therefore requires executable geometric paths, previously unseen agent dimensions and path-quality guarantees. The comparison must still include direct navigation-mesh transmission.

**PhD-scale contribution:** Develop a neural geometry tokenizer whose source units represent complementary groups of geometric constraints, supported by an empirical characterization of where additive semantic valuation breaks down.

---

## Panelist A — Comparative recommendation

| Criterion | 1. Memory poisoning | 2. Phase anchors | 3. Geometry complementarity |
|---|---|---|---|
| Scientific originality | High | Very high | High |
| Alignment with pretrained neural models | Excellent | Good | Good |
| Clean causal intervention | Excellent | Excellent | Excellent |
| Cheapest initial falsification | Low cost | Very low cost | Very low cost |
| Classical bypass risk | Medium–high | High | High |
| Potential theoretical depth | High | Very high | Very high |
| Overall priority | **1** | **2** | **3** |

### Common experimental discipline

For all three proposals, I would require equal **actual transmitted bits**, including selection indices, headers, side information and redundancy. Every corruption experiment should include adaptive low-bit coding with Reed–Solomon protection and error detection. Sender-side lookahead and receiver inference costs should also be matched or reported separately.

A semantic vulnerability that disappears under inexpensive conventional protection is an interesting diagnostic, but insufficient evidence for a new communication architecture.

### Final vote

**Proposal 1 is my strongest recommendation.** It offers the most direct path from a frozen real neural receiver to an experimentally identifiable scientific phenomenon, with a natural transition toward learned sender-side modeling.

**Proposal 2 is my highest-upside exploratory bet.** Its central hypothesis could fail quickly, but a positive result would connect neural source coding, physical consistency and conditional information value through a particularly clean mechanism.

The deeper research question connecting the three is whether semantic importance can be assigned to individual source tokens at all. Receiver memory, coupled inference and task feasibility each provide a distinct reason why that assumption might fail.