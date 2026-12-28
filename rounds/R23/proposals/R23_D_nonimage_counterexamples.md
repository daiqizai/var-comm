# Panelist D · Cycle 6 · Round 23
## Three Non-Image Semantic Communication Counterexamples

All three proposals target **reversals of an expected ordering**. Each has a cheap experiment that can kill the underlying hypothesis before training a communication model.

The numerical thresholds below are proposed preregistration criteria. No experiments have been run.

---

# D1. The Poisonous Keyframe
### Recovering a perfectly accurate video frame can destroy tracking identity

## 1. Dogma, modality & three-minute question

**Dogma:** Recovering additional accurate observations during a packet-loss burst should improve temporal understanding.

**Modality:** Streaming video, multi-object tracking, temporal identity reasoning.

**Question:** Can receiving one additional, perfectly accurate observation during a pedestrian crossing cause more persistent identity errors than receiving nothing throughout the crossing?

## 2. Counterintuitive anomaly

Consider two pedestrians crossing during a nine-frame transmission outage.

- **A — Complete outage:** The receiver extrapolates both trajectories through the outage.
- **B — Partial recovery:** The receiver additionally obtains the exact, unordered pedestrian bounding boxes at the middle frame.

The recovered observation contains zero localization error but retains identity ambiguity.

**Prediction:** On high-overlap crossings, B produces at least **10 percentage points more post-crossing identity swaps** than A, despite improving instantaneous localization accuracy.

The proposed mechanism is that an ambiguous observation corrupts an otherwise useful temporal state.

## 3. Competing explanations

- **H1 — Association poisoning.** An incorrect intermediate assignment updates both motion states, making subsequent incorrect associations self-reinforcing.
- **H2 — Motion-model mismatch.** Pedestrians accelerate or change direction during crossings. Constant-velocity extrapolation and observation updates both fail because of the underlying dynamics.

## 4. Decisive single-variable intervention

Change **only the association rule at the recovered frame** from Hungarian matching to ground-truth identity assignment.

Keep the boxes, timestamps, Kalman parameters, subsequent observations and outage unchanged.

If the excess identity swaps disappear, H1 wins. If they persist despite correct intermediate associations, H2 becomes more credible.

The oracle association is exclusively a diagnostic intervention.

## 5. Cheapest fail-fast falsifier

- **Dataset:** [MOT17 training annotations](https://motchallenge.net/data/MOT17Labels.zip), available separately from the video.
- **Frozen model:** SORT-style constant-velocity Kalman filter with Hungarian IoU assignment.
- **Experiment:** Extract up to 100 pedestrian-pair crossings with peak IoU above 0.4 and sufficient visible observations before and after crossing. Initialize tracks using ten preceding frames and prevent track expiration during the outage.
- **Compute:** Estimated 2–5 CPU-minutes. No video decoding or detector inference.

**Kill rule:** Abandon the hypothesis if fewer than 30 eligible crossings exist, partial recovery increases persistent swaps by less than 5 percentage points, or oracle association removes less than half the excess.

## 6. Ideal dataset, independent unit & metric

- **Dataset:** MOT17, followed by MOT20 for crowded-scene replication.
- **Independent unit:** Distinct pedestrian-pair crossing, with uncertainty clustered by original video sequence. Deduplicate MOT17 detector variants.
- **Primary metric:** Fraction of crossings with identities reversed for at least five consecutive visible frames following recovery.
- **Secondary metric:** Localization error at the recovered frame, establishing the proposed fidelity–identity reversal.

## 7. Deadliest baselines & honest failure prediction

| Challenger | Implementation |
|---|---|
| Classical codec + FEC | HEVC/AV1 with protected reference frames and RS(12,10) |
| Tiny bypass | Transmit two track IDs, association permutation and quantized velocities in fewer than 150 bits |
| Greedy objective-aware | Reject an observation whenever its best and second-best assignments are insufficiently separated |

**Honest failure prediction:** A simple ambiguity-aware update gate may eliminate most of the effect. Explicit identity metadata will probably dominate when sender-side tracking is reliable.

**Research opportunity:** Channel-adaptive temporal decoders that learn when received information should be incorporated, deferred or discarded.

---

# D2. The Anti-Interleaving Effect
### Concentrated speech loss can preserve more words than dispersed loss

## 1. Dogma, modality & three-minute question

**Dogma:** Spreading packet erasures across time makes speech easier to reconstruct and understand.

**Modality:** Speech communication, frozen ASR, spoken-agent input.

**Question:** At exactly the same number of missing audio samples, can one continuous outage preserve substantially more linguistic information than many short, isolated outages?

## 2. Counterintuitive anomaly

Compare two erasure patterns within each four-second speech segment.

| Pattern | Erasures | Total loss |
|---|---:|---:|
| Concentrated | 1 × 400 ms | 400 ms |
| Dispersed | 20 × 20 ms | 400 ms |

Both use identical zero-fill concealment initially.

**Prediction:** Dispersed loss increases word error rate by at least **5 absolute percentage points** relative to concentrated loss, even when dispersed loss produces better perceptual continuity.

The anomaly could arise because a concentrated outage destroys a few lexical units, whereas dispersed outages contaminate many otherwise recoverable units.

## 3. Competing explanations

- **H1 — Lexical contamination.** Recognition errors depend primarily on the number of distinct words touched by erasures.
- **H2 — Boundary artifacts.** Repeated abrupt waveform discontinuities corrupt acoustic representations independently of lexical coverage.

## 4. Decisive single-variable intervention

Change **only the number of distinct words touched** by twenty isolated 20-ms erasures.

Using clean-speech forced alignment, construct paired masks that:

- Concentrate the holes within three or four words.
- Distribute the holes across at least ten words.

Match total erased duration, number of boundaries, erased speech energy and approximate phonetic composition. Keep every hole isolated.

H1 predicts substantially higher WER under broad lexical coverage. H2 predicts a much smaller difference because the discontinuity count remains fixed.

## 5. Cheapest fail-fast falsifier

- **Dataset:** [LibriSpeech test-clean](https://www.tensorflow.org/datasets/catalog/librispeech), publicly available 16-kHz speech with reference transcripts.
- **Frozen model:** [Torchaudio WAV2VEC2_ASR_BASE_960H](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.html), greedy CTC decoding.
- **Experiment:** Select 80 utterances of 5–12 seconds, balanced across speakers. Evaluate clean audio and both erasure patterns with three random mask placements. Run the matched lexical-coverage intervention on eligible examples.
- **Compute:** Estimated 5–12 A800 GPU-minutes, with cached weights and audio.

**Kill rule:** Abandon if dispersed loss raises WER by less than 3 percentage points, or if matched broad lexical coverage produces less than a 2-point penalty over concentrated lexical coverage.

## 6. Ideal dataset, independent unit & metric

- **Dataset:** LibriSpeech test-clean and test-other.
- **Independent unit:** Speaker, aggregating paired utterance outcomes within speaker.
- **Primary metric:** Reference-normalized WER.
- **Secondary metrics:** Number of distinct corrupted reference words, deletion/substitution breakdown and exact recovery of numbers and proper nouns.

Use a second frozen ASR architecture to determine whether the effect generalizes beyond CTC decoding.

## 7. Deadliest baselines & honest failure prediction

| Challenger | Implementation |
|---|---|
| Classical codec + FEC | Opus at 12 kbps with native packet-loss concealment, in-band FEC and rate-matched RS(12,10) alternatives |
| Tiny bypass | Sender-side recognition followed by a sub-300-bit compressed keyword, entity or transcript message whenever it fits |
| Greedy objective-aware | Protect packets ranked by marginal CTC transcript degradation per transmitted bit |

**Honest failure prediction:** Opus concealment may reverse the ordering because isolated losses are much easier to conceal. If the anomaly exists only under zero filling, its practical significance is weak. Sender-side transcription is also likely to win for ASR-only applications.

**Research opportunity:** Channel-adaptive packetization that deliberately confines unavoidable semantic damage to fewer linguistic units, particularly when the receiver must retain reusable speech.

---

# D3. The Unimportant Bridge
### Protecting the most frequently used map regions can reduce navigation success

## 1. Dogma, modality & three-minute question

**Dogma:** Map regions traversed by the largest number of optimal routes deserve the strongest transmission protection.

**Modality:** Reusable occupancy maps, embodied navigation, task-oriented map communication.

**Question:** Can protecting a rarely visited corridor produce more successful executions than protecting the busiest intersection in the environment?

## 2. Counterintuitive anomaly

A central intersection serves hundreds of shortest paths but has multiple nearby detours. A peripheral passage serves relatively few routes but constitutes the only entrance to an entire region.

Under a limited route-length budget, the central intersection may be highly replaceable while the peripheral passage is indispensable.

**Prediction:** At equal protection cost, protecting low-traffic passages with scarce alternatives yields at least **10 percentage points higher navigation success** than protecting the highest-traffic tiles on maps with redundant central streets and peripheral bottlenecks.

More surprisingly, the winning policy may preserve substantially fewer original shortest paths.

## 3. Competing explanations

- **H1 — Route substitutability.** A tile's communication value depends on the availability and length of replacement paths after its loss.
- **H2 — Traffic estimation error.** Conventional importance ranking fails because sampled navigation queries inaccurately estimate future route demand.

## 4. Decisive single-variable intervention

Change **only the permitted route-length stretch**, keeping maps, queries, received tiles, protected tiles and planning algorithm fixed.

Evaluate execution budgets of:

\[
L_{\max}\in\{1.00,\;1.10,\;1.25,\;1.50\}L^\star
\]

where \(L^\star\) is the complete-map shortest-path length.

H1 predicts a ranking reversal as modest detours become feasible. High-traffic tiles lose importance, while irreplaceable passages retain their value.

H2 predicts much weaker systematic dependence on the stretch budget, especially when traffic is calculated using the evaluation query distribution itself.

## 5. Cheapest fail-fast falsifier

- **Dataset:** [Moving AI Street Maps](https://movingai.com/benchmarks/street/index.html), using 256×256 maps and their published navigation scenarios.
- **Frozen model:** Eight-connected A* with octile heuristic and prohibited corner cutting.
- **Experiment:** Use eight maps, 40 start–goal pairs per map and 16×16 independently decodable occupancy tiles. Compare shortest-path traffic ranking against replacement-path ranking under identical sampled tile erasures. Treat unknown cells as blocked.
- **Compute:** Estimated 5–12 CPU-minutes with compiled grid search, cached paths and a restricted candidate-tile set.

**Kill rule:** Abandon if replacement-path protection improves execution success by less than 5 percentage points at \(1.25L^\star\), or if no ranking reversal occurs on at least three maps as stretch increases.

## 6. Ideal dataset, independent unit & metric

- **Dataset:** Moving AI Street Maps and [Dragon Age Origins maps](https://www.movingai.com/benchmarks/dao/index.html) for contrasting topology.
- **Independent unit:** Original environment, grouping crops and alternative resolutions of the same map.
- **Primary executable metric:**

\[
S=\frac{1}{N}\sum_{i=1}^{N}
\mathbf{1}
\left[
\begin{array}{c}
\text{goal reached without collision}\\
\land\;L_i\leq1.25L_i^\star
\end{array}
\right]
\]

- **Secondary metrics:** Disconnected-query fraction, excess traversal distance and preserved shortest-path fraction.

Validate every executed step against the complete ground-truth occupancy map.

## 7. Deadliest baselines & honest failure prediction

| Challenger | Implementation |
|---|---|
| Classical codec + FEC | Quadtree+zlib for 2D maps, octree+zlib for 3D extension, independently restartable blocks with RS(12,10) |
| Tiny bypass | Twelve quantized 2D waypoints at 16 bits each plus framing, below 300 bits |
| Greedy objective-aware | Iteratively protect the tile with the largest simulated marginal navigation-success gain per bit |

**Honest failure prediction:** Exact greedy marginal-gain protection could match or outperform the proposed ranking. A waypoint bypass will probably dominate for one known destination. The reusable-map claim requires multiple destination queries revealed after transmission.

**Research opportunity:** Learn a channel-conditioned estimator of replacement-path availability that approximates expensive replanning while supporting previously unseen destinations.

---

# Comparative Verdict

| Criterion | D1 · Poisonous Keyframe | D2 · Anti-Interleaving | D3 · Unimportant Bridge |
|---|---|---|---|
| Challenged intuition | More observations help | Spreading loss helps | Frequent usage implies importance |
| Anomaly mechanism | Temporal state corruption | Distributed lexical damage | Route substitutability |
| Cheapest pilot | 2–5 CPU-min | 5–12 GPU-min | 5–12 CPU-min |
| Strongest threat | Association gating | Opus concealment | Greedy replanning |
| Tiny bypass vulnerability | High | High | Low for reusable maps |
| Scientific surprise | **Very high** | High | High |
| Channel-adaptive AI potential | High | High | **Very high** |

**Recommended priority: D1 → D3 → D2.**

D1 offers the sharpest scientific counterexample because additional ground-truth information could demonstrably worsen downstream factual correctness. D3 offers the strongest foundation for a reusable, channel-adaptive communication system. D2 is particularly attractive if the reversal survives native Opus concealment.

For all three, the final communication comparison must charge actual transmitted bytes, including headers, metadata, redundancy and feedback, under matched delivery deadlines. An anomaly that survives the diagnostic experiment but disappears against the strongest practical baseline should remain a scientific finding without a claimed communication-system advantage.