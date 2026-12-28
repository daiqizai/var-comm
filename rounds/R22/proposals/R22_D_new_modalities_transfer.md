# Panelist D · Cycle 6 · Round 22

All three proposals operate at the source and application layers. The proposed falsifiers are prospective experiments with hard compute caps. No datasets, files, or repository history were inspected.

## Proposal 1 — Repairing Overlapping Speech with Sparse Random-Walker Seeds

**1. Source discipline, target modality & 3-minute scientific question**

- **Source discipline:** Interactive medical segmentation, specifically [Grady’s random-walker algorithm](https://pubmed.ncbi.nlm.nih.gov/17063682/).
- **Target:** Two-speaker neural audio transmission.
- **Question:** Can 256 bits of carefully selected speaker assignments repair thousands of incorrectly separated time-frequency bins after lossy transmission?

Transmit an Opus downmix. A frozen separator produces two approximate source masks. The encoder, which has access to the original stems, identifies separation errors and transmits sparse corrective labels. The receiver propagates these labels through a weighted time-frequency graph using harmonic extension. The encoder allocates seeds according to expected packet survival and graph coverage.

**2. Concrete falsifiable prediction**

At identical bitrate, graph propagation improves permutation-invariant SI-SDR by at least **1 dB** over correcting only the transmitted bins. The advantage should concentrate in sustained speech overlaps with coherent harmonic structure.

**3. Competing explanations**

- **H1 — Acoustic connectivity:** Separation errors form coherent regions that sparse labels can repair collectively.
- **H2 — Energy concentration:** Almost all improvement comes from correcting a few dominant, high-energy bins.

**4. Decisive single-variable intervention**

Randomly permute graph edge weights within each edge orientation while preserving their distribution. Freeze seed coordinates, labels, decoded audio, separator outputs and packet-loss traces.

H1 predicts substantial degradation when acoustic connectivity is destroyed.

**5. Cheapest fail-fast falsifier**

- **Data:** [Libri2Mix](https://arxiv.org/abs/2005.11262), `wav8k/min/test/mix_clean`, 32 two-second excerpts.
- **Frozen model:** [speechbrain/sepformer-wsj02mix](https://huggingface.co/speechbrain/sepformer-wsj02mix).
- Construct a 64 × 64 time-frequency graph. Encode 16 seeds using 12 coordinate bits, one assignment bit and three confidence bits each.
- Compare sparse correction, genuine graph propagation and shuffled-weight propagation.
- **Budget:** ≤12 A800 GPU-min.
- **Kill:** Genuine propagation gains less than 0.5 dB over sparse correction, or shuffling retains more than 80% of its gain.

**6. Ideal dataset, independent unit & metric**

Libri2Mix followed by Libri3Mix and reverberant mixtures. Use disjoint speaker groups as independent units.

Primary metrics are utterance-level SI-SDR improvement, speaker leakage and identity-switch frequency. Assignment must remain fixed throughout each utterance.

**7. Deadliest baseline and honest failure prediction**

- Opus downmix plus frozen separation and RS(6,4).
- Independently Opus-coded stems at equal aggregate bitrate.
- A 256-bit coarse ideal binary mask, speaker embeddings, direct seed correction and separator resets.

**Expected failure:** A coarse binary mask may dominate on short mixtures. A clean separator reset may eliminate most identity errors. Independent stem coding should win as bitrate increases.

---

## Proposal 2 — Fault-Tree Importance for Executable SQL Transmission

**1. Source discipline, target modality & 3-minute scientific question**

- **Source discipline:** Reliability engineering, specifically [Birnbaum component importance](https://reference.wolfram.com/language/ref/BirnbaumImportance.html).
- **Target:** Executable SQL and distributed agent tool calls.
- **Question:** Does the semantic importance of a missing SQL fragment depend more on which other fragments disappear simultaneously than on its individual predictability?

Represent a query as a typed AST divided into recoverable fragments. A frozen code model reconstructs erased fragments. The sender estimates each fragment’s probability of being *pivotal* to correct execution under the current joint packet-loss distribution.

For fragment \(i\), estimate

\[
I_i=\mathbb E_{E_{-i}}\left[
S(\text{restore }i,E_{-i})-
S(\text{erase }i,E_{-i})
\right],
\]

where \(S\) measures execution correctness on calibration database instances. Allocate limited protection to fragments with the greatest expected contribution.

**2. Concrete falsifiable prediction**

At identical marginal erasure probabilities, changing burst correlation reverses the protection ranking of some SQL fragments. Correlation-aware protection improves executable accuracy by at least **5 percentage points** over isolated-fragment importance.

**3. Competing explanations**

- **H1 — Conditional pivotality:** Joint failures create non-additive semantic damage through interacting predicates, joins and aggregations.
- **H2 — Intrinsic importance:** Fragment entropy, syntactic type and individual reconstruction difficulty explain essentially all protection benefits.

**4. Decisive single-variable intervention**

Change only the **joint erasure distribution**. Compare uniformly sampled pairs of erased fragments against adjacent pairs on a circular packet ordering. Both distributions erase exactly two fragments and preserve every fragment’s marginal loss probability.

Freeze the model, fragments, reconstruction procedure, redundancy budget and evaluation queries.

**5. Cheapest fail-fast falsifier**

- **Data:** [Spider 1.0](https://arxiv.org/abs/1809.08887) development split, 32 multi-clause queries spanning at least eight databases.
- **Frozen model:** [Qwen2.5-Coder-0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B), deterministic fill-in-the-middle decoding.
- Partition each query into six approximately equal-cost AST fragments. Cache reconstructions for all singleton and pair erasures. Protect one fragment per query, charging actual serialized bits.
- Use separate calibration and evaluation database instances.
- **Budget:** ≤15 A800 GPU-min.
- **Kill:** Fewer than 15% of queries change their preferred protection fragment, or correlation-aware protection gains less than three percentage points over isolated importance.

**6. Ideal dataset, independent unit & metric**

Spider with [distilled SQL test suites](https://aclanthology.org/2020.emnlp-main.29/). The independent unit is the database schema.

Measure the fraction of reconstructed queries producing identical results across all withheld database instances. Invalid SQL, timeouts and incorrect ordering where ordering is specified count as failures.

**7. Deadliest baseline and honest failure prediction**

- Canonical AST serialization plus zlib and RS(7,6).
- Schema-dictionary coding and ordinary retransmission.
- A 128-bit checksum for selecting among reconstructed candidates.
- A sub-300-bit complete query encoding or direct result transmission whenever feasible.
- Stateless regeneration from the original natural-language instruction.

**Expected failure:** Short queries may fit entirely within the redundancy budget. Checksums should dominate when the correct reconstruction already appears in a small candidate list. The proposal survives only if joint semantic failures remain consequential after these comparisons.

---

## Proposal 3 — Pore-Throat Percolation for Navigable 3D Map Transmission

**1. Source discipline, target modality & 3-minute scientific question**

- **Source discipline:** Porous-media physics, particularly [pore-network extraction and invasion percolation](https://www.nature.com/articles/s41598-020-74581-0).
- **Target:** Compressed 3D occupancy maps for embodied navigation.
- **Question:** Can preserving a small number of geometrically critical constrictions retain more executable navigation capability than preserving substantially more surface detail?

Treat free space as a porous medium. Compute voxel clearance from obstacles, then progressively admit smaller spherical robots. Whenever two previously disconnected free-space components merge, record the controlling constriction and the obstacle voxels determining its clearance.

Transmit a conservative coarse occupancy map followed by refinement blocks ranked by the volume of free space connected through these constrictions. Adapt refinement allocation to expected packet survival.

**2. Concrete falsifiable prediction**

At equal transmitted bits, protecting constrictions that join large free-space regions improves collision-free navigation success by at least **10 percentage points** over ordinary geometric refinement, even when occupancy reconstruction accuracy is worse.

**3. Competing explanations**

- **H1 — Global connectivity:** The importance of a constriction depends on how much otherwise disconnected space it connects.
- **H2 — Local geometry:** Protecting narrow passages and high-curvature surfaces already captures the entire benefit.

**4. Decisive single-variable intervention**

Replace the connected-component volume product in the refinement score with a constant. Preserve candidate constrictions, local clearance, block size, packet budget and loss traces.

This isolates the contribution of non-local connectivity.

**5. Cheapest fail-fast falsifier**

- **Data:** [Moving AI 3D Voxel Pathfinding Benchmark](https://www.movingai.com/benchmarks/voxels.html), eight public Warframe maps, one deterministic 96³ occupied-region crop per map.
- **Frozen computational model:** SciPy exact Euclidean distance transform, descending-clearance union-find and six-connected A*.
- Compare geometric refinement, minimum-clearance refinement and component-weighted refinement using identical 4³-voxel refinement blocks.
- Evaluate 100 held-out start-goal pairs per crop across three robot radii.
- **Budget:** ≤15 CPU-min.
- **Kill:** The component-weighted method gains less than five percentage points over minimum-clearance refinement, or increases collision frequency.

The initial falsifier deliberately uses deterministic geometry. A surviving mechanism would justify training a sparse 3D neural encoder to predict critical blocks without repeated connectivity computation.

**6. Ideal dataset, independent unit & metric**

Extend to the [Industrial Plants and Sandstone voxel benchmarks](https://benchmarks.pathfinding.ai/3d-benchmarks/voxel-maps/). Use each complete environment as an independent unit.

A successful decoded-map plan must satisfy all three conditions:

- Reach the requested destination.
- Remain collision-free when replayed against the original full-resolution map.
- Have path length no greater than 1.2 times the original-map optimum.

Sample destinations and robot radii after transmission to test reusable map utility.

**7. Deadliest baseline and honest failure prediction**

- Octree occupancy coding plus zlib and RS(6,4).
- WebP/DCT-compressed depth slices with geometric reconstruction.
- Distance-transform-based adaptive refinement.
- A sub-300-bit waypoint sequence, connectivity answer or clearance certificate.
- Receiver reset to the last verified map followed by replanning.

**Expected failure:** For a known destination, transmitting waypoints may overwhelmingly outperform map reconstruction. Conservative octrees should also dominate in spacious environments with few consequential constrictions.

---

### Panelist D — Comparative recommendation

| Rank | Proposal | Scientific strength | Principal risk |
|---|---|---|---|
| **1** | Pore-throat percolation | Clean physical mechanism and executable ground truth | Existing geometric compression may suffice |
| **2** | SQL fault-tree importance | Strongest explicit channel-adaptive hypothesis | Exact serialization and checksum bypass |
| **3** | Speech random-walker repair | Immediate frozen-model experiment | Classical source separation and mask coding |

**Recommendation:** Run Proposal 3 first for its inexpensive causal test, followed by Proposal 2 for its direct investigation of channel-dependent semantic importance. Advance Proposal 1 only if its graph intervention establishes a measurable advantage over direct mask transmission.

All rate comparisons should charge payload, metadata, redundancy, packet identifiers and any feedback. The numerical thresholds above are proposed kill criteria, not measured results.