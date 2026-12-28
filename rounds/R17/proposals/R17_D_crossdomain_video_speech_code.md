# Round 17 · Panel D — Cleanroom Independent Divergence

I would advance three mechanisms operating at different points in the communication stack.

| Rank | Proposal | Modality | Migrated mechanism | Layer | DEV estimate |
|---|---|---|---|---|---|
| **1** | Visibility-constrained parity recovery | Real 3D | Free-space carving and geometric constraint propagation | L1/L2 | 10–14 CPU-min |
| **2** | Identity-disambiguating retransmission | Real video | Multi-hypothesis tracking and active experimental design | L2 | 12–20 A800 GPU-min |
| **3** | Erasure-coherent CTC decoding | Real speech | Latent-variable inference and sequence-equivalence classes | L2 | 15–25 A800 GPU-min |

The first has the strongest potential for a fundamental communication contribution. The second has the clearest interactive demonstration. The third provides the cleanest matched-compute causal experiment.

These are independently developed research hypotheses. I verified public dataset availability, annotation formats, and relevant neighboring mechanisms through public sources. I did not access workspace files, execute experiments, or perform repository operations. All performance thresholds below are proposed preregistration decisions, and all runtime estimates are prospective.

---

## Common experimental constitution

All three proposals must survive the following conditions.

- **Complete wire accounting.** Count source payloads, parity, calibration, packet headers, checksums, padding, retransmissions, feedback, and any transmitted model parameters.
- **Identical channel realizations.** Pair experiments using identical packet-loss masks and random seeds. Report i.i.d. erasures at \(p\in\{0.05,0.10,0.20\}\) and contiguous burst erasures.
- **Strong classical competition.** Optimize the primary-compression/parity split using systematic GF(256) Reed–Solomon codes. Include zero-parity, interleaved, and stronger-parity alternatives under the same total wire budget. [RFC 5510](https://www.rfc-editor.org/rfc/rfc5510) provides a reproducible RS reference.
- **Independent evaluation units.** Aggregate within each scene, video sequence, or speaker before computing cross-source averages. Repeated channel realizations do not increase the independent sample count.
- **Frozen OOD evaluation.** Select hyperparameters on DEV sources, freeze them, and evaluate untouched sources from a different domain.
- **Two separate victory conditions.** Demonstrate the causal mechanism against a matched intervention and beat the strongest practical equal-rate baseline. Passing only one condition is insufficient.

The screening experiments use a slotted packet-erasure channel with fixed scheduling and detected erasures. Physical synchronization costs outside this abstraction are excluded equally for all methods.

---

# D1. Visibility-constrained recovery beyond the RS erasure limit

**Priority A · Strongest fundamental research direction**

## 1. External source mechanism & 3-minute question

### Source mechanism

Multi-view reconstruction has a powerful asymmetric geometric constraint.

When a calibrated depth camera observes a surface at distance \(d\), the space between the camera and that surface provides evidence of free space. A hypothetical surface substantially in front of that observation contradicts the measurement. A hypothetical surface behind it can remain perfectly plausible because of occlusion.

This principle appears in classical [volumetric range-image reconstruction](https://www.graphics.stanford.edu/papers/volrange/paper_1_level/paper.html) and [visibility-constrained reconstruction](https://vision.cornell.edu/se3/wp-content/uploads/2014/09/cvpr05c.pdf).

### Three-minute question

> If two depth packets disappear and only one parity equation survives, can physical impossibility in one camera determine missing information in another camera through the surviving parity equation?

Consider two missing depth symbols \(x_A,x_B\) and a surviving parity relation

\[
x_A\oplus x_B=s.
\]

There are 256 feasible byte pairs before incorporating geometry.

Suppose the receiver discovers that most candidate values of \(x_A\) would place a surface inside independently observed free space. Each rejected candidate simultaneously eliminates a candidate for \(x_B\).

The striking possibility is that **geometric evidence about one surface can recover another surface with no direct geometric correspondence to it**.

That cross-symbol propagation is the thesis.

## 2. Exact wire/channel contract & dataset

### Dataset

Use the public [ETH3D high-resolution multi-view training datasets](https://www.eth3d.net/datasets).

ETH3D provides calibrated cameras, laser-scan-derived depth maps, and occlusion-aware rendering information. The [official documentation](https://eth3d.ethz.ch/documentation) specifies the depth representation and missing-value convention.

| Partition | Independent scenes |
|---|---|
| DEV | `pipes`, `kicker`, `office` |
| Held-out indoor | `terrains`, `delivery_area` |
| Outdoor OOD | `courtyard`, `electro`, `terrace` |

Each episode selects four source views and one withheld evaluation view using a fixed camera-overlap rule.

The fifth view's depth remains inaccessible to both encoder and decoder.

### Wire format

Each source view contains a \(64\times48\) depth grid.

- Eight-bit logarithmic depth quantization over 0.25–64 m.
- Codes 1–255 represent depth, with code 0 reserved for invalid measurements.
- Twelve \(16\times16\) tiles per view.
- One systematic RS(5,4) stripe per tile position, containing four source tiles and one parity tile.
- Each packet contains 256 payload bytes and four header/checksum bytes.
- Five rectified camera models, each represented by 16 float32 values, including intrinsics and extrinsics.
- The 320-byte calibration record is transmitted three times with four header/checksum bytes per copy.

| Component | Bytes |
|---|---:|
| 48 source packets | 12,480 |
| 12 parity packets | 3,120 |
| Three calibration packets | 972 |
| **Total** | **16,572** |
| **Total bits** | **132,576** |

Calibration losses remain part of the experiment. Losing all calibration copies disables geometric decoding and triggers the registered conventional fallback.

### Receiver

1. Apply ordinary RS recovery wherever possible.
2. For stripes with two missing source packets and surviving parity, enumerate the 256 feasible symbol pairs per byte position.
3. Reproject candidate surfaces into available calibrated depth views.
4. Penalize candidates violating observed free space, with tolerance for quantization and reprojection error.
5. Propagate candidate elimination through the parity equation.
6. Select the remaining joint assignment using a fixed spatial smoothness prior.

Use one synchronous inference pass for DEV.

### Objective evaluation

Render the recovered geometry into the withheld fifth camera.

Primary endpoint:

\[
E_{\mathrm{geo}}=
\frac{\#\{\text{valid GT rays with missing or }>3\%
\text{ relative depth error}\}}
{\#\{\text{valid GT rays}\}}.
\]

Secondary endpoints include false free-space predictions, foreground/background ordering errors, and exact recovery of erased quantized symbols.

Missing predictions count as failures.

## 3. Competing explanations

**H1 — Physical constraints propagate through parity.**

One-sided visibility evidence shrinks the channel-consistent candidate set. This allows accurate recovery of symbols that lack useful local observations.

**H2 — Ordinary spatial redundancy explains the gain.**

Depth smoothness, reprojection interpolation, and conventional multi-view fusion already supply the useful information. Surviving parity contributes little beyond standard RS decoding.

The distinguishing prediction is performance on **indirectly recoverable symbols** whose own locations lack geometric support while their parity partners possess strong support.

## 4. Decisive single-variable intervention

Give both receivers exactly the same:

- Quantized source bytes and parity.
- Erasure patterns and calibration.
- Candidate pairs and reprojections.
- Spatial priors and candidate-evaluation budget.

Change only whether geometric evidence can cross the parity relation.

| Arm | Candidate evaluation |
|---|---|
| Treatment | Jointly score visibility at both members of each parity-consistent pair |
| Control | Score each missing symbol using its own visibility evidence, with cross-partner evidence masked |

Both arms execute the complete candidate-scoring computation. The masking occurs immediately before candidate selection.

Measure the treatment effect specifically on symbols with zero direct support.

A second diagnostic replaces the one-sided visibility inequality with a symmetric depth-agreement penalty while preserving the arithmetic budget.

## 5. Deadliest baselines & KILL criteria

### Baselines

1. Descriptor-free 6-bit depth compression plus RS(5,3), repacked to the same byte budget.
2. Optimized 5–8-bit inverse-depth and logarithmic quantizers with shifted reconstruction thresholds.
3. PNG or lossless WebP compression plus optimized GF(256) RS.
4. Conventional RS followed by multi-view depth fusion and hole filling.
5. Parity-constrained spatial MAP decoding without visibility.
6. Geometry-guided distributed source decoding.

The final competitor is important. [Distributed coding of multi-view video and depth](https://perso.telecom-paristech.fr/cagnazzo/pub/c59.pdf) already exploits inter-view information and parity. A generic geometry-plus-parity claim would have weak novelty.

### Cheapest falsifying counterexample

Take two overlapping views of a smooth planar surface.

Erase two tiles, preserve parity, and compare against a six-bit quantizer with additional parity. If the classical design reconstructs the plane within the evaluation tolerance, the proposed complexity has little value in that regime.

A second counterexample places both erased tiles behind a common occluder. Neither receives useful free-space constraints.

### Preregistered KILL

Terminate if any condition holds:

- Less than **10% relative reduction** in held-out geometric error against the strongest equal-rate baseline.
- Less than **5 percentage points** of exact-symbol recovery improvement in the indirectly supported subset.
- More false free-space predictions than the strongest baseline.
- No positive transfer across the outdoor scenes.
- The same improvement survives removal of parity-mediated constraint propagation.

### Novelty audit

There is no learned descriptor, new quantization-index assignment, or adaptive source-rate allocation.

The wire remains fixed. The proposed contribution concerns **how physical feasibility changes an underdetermined channel decoding problem**.

## 6. Feasibility

| Operation | Estimated CPU-min |
|---|---:|
| Rectification and depth preparation | 2–3 |
| RS encoding and channel simulation | 1 |
| Vectorized candidate reprojection | 4–6 |
| Rendering and baseline evaluation | 3–4 |
| **Total** | **10–14** |

Start with three DEV scenes, four camera groups per scene, and a small paired set of ordinary and beyond-RS loss patterns. Use cached projections and vectorized array operations.

**Research upside:** A possible theory of semantic constraints reducing the residual uncertainty of conventional erasure codes, with experimentally measurable conditions for indirect recovery.

---

# D2. Retransmit the frame that distinguishes competing identities

**Priority A− · Strongest interactive demonstration**

## 1. External source mechanism & 3-minute question

### Source mechanism

Multi-hypothesis tracking maintains alternative explanations for ambiguous object assignments. In crowded scenes, locally plausible detections can correspond to several globally consistent identity histories.

Relevant prior work includes [modelling ambiguous assignments in multi-person tracking](https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Stadler_Modelling_Ambiguous_Assignments_for_Multi-Person_Tracking_in_Crowds_WACVW_2022_paper.pdf).

Active experimental design adds a further principle. A useful observation distinguishes competing explanations.

### Three-minute question

> Given one retransmission after a video burst loss, can the receiver request the particular missing frame that resolves a persistent identity permutation?

Imagine two pedestrians crossing.

The receiver has reliable observations before and after the missing interval. Two histories remain plausible.

- History A has the pedestrians passing each other.
- History B has them turning away and preserving their relative positions.

The most crowded or visually uncertain frame might support both histories equally well. An earlier frame can expose the different motion trajectories.

The communication opportunity is **retrospective selection of evidence that distinguishes identity histories**.

### Proposed mechanism

Construct the best \(K=8\) feasible assignment histories across an erased interval.

For each missing time \(t\), predict the *unordered* observation set under each history, including projected boxes and a simple visibility model.

Score the request using

\[
S(t)=\sum_{i<j}p_i p_j\,
D_{\mathrm{set}}\bigl(\widehat Z_t^{(i)},\widehat Z_t^{(j)}\bigr),
\]

where \(D_{\mathrm{set}}\) performs optimal matching between predicted detection sets and penalizes unmatched objects.

Request the missing frame with maximum score.

The unordered-set operation is essential. Two hypotheses differing solely in invisible identity labels cannot be distinguished by a camera observation.

## 2. Exact wire/channel contract & dataset

### Dataset

Use genuine pedestrian video with independently annotated identities from [MOT17](https://motchallenge.net/data/MOT17/) and [MOT20](https://motchallenge.net/data/MOT20/).

| Partition | Independent video sequences |
|---|---|
| DEV | MOT17-02, MOT17-04 |
| Held-out | MOT17-09, MOT17-11 |
| Crowd-density OOD | MOT20-01, MOT20-03, MOT20-05 |

Use the original images and ground-truth identity annotations for evaluation. Multiple detection releases of the same underlying MOT17 sequence count as one source.

### Wire format

Sample video at 5 frames/s and resize to \(640\times384\).

Each block contains eight consecutive frames.

- Eight independently decodable JPEG packets.
- Each packet has 12,288 payload bytes, including the JPEG bitstream, its length, and padding.
- Four additional bytes carry block/slot identification and checksum.
- A four-byte reverse-link request identifies the block and selected frame.
- One forward retransmission slot of identical capacity.
- A lost request produces an idle padded response.
- A lost retransmission is unrecoverable.
- Unused slots remain charged.

\[
B=8\,[9(12,288+4)+4]
=\boxed{885,056\text{ bits/block}}.
\]

The initial observation window is 1.6 seconds, followed by a common fixed feedback-and-repair deadline.

Run the same frozen pedestrian detector and tracker at the receiver for all primary experimental arms. The transmitter simply buffers compressed frames.

### Objective evaluation

Primary endpoint is sequence-level IDF1.

Secondary endpoints:

- Identity switches per 1,000 ground-truth object-frames.
- Incorrect identity persistence after a burst.
- HOTA association accuracy.
- Correct identity recovery within the next five observed frames.

Evaluate entire sequences, including easy intervals and unsuccessful requests.

## 3. Competing explanations

**H1 — Retransmission can selectively resolve assignment ambiguity.**

A frame that separates plausible global identity histories provides more useful information than one with high generic uncertainty.

**H2 — Ordinary scheduling explains the gain.**

The method preferentially selects busy scenes, central missing frames, large optical-flow regions, or long gaps. Existing uncertainty-based selective repeat produces the same improvement.

H1 predicts a benefit when competing identity histories have similar probabilities but sharply different observable consequences.

## 4. Decisive single-variable intervention

Compute the entire hypothesis set and all trajectory projections in both arms.

Change only the relationship between assignment histories and their predicted missing observations.

| Arm | Retransmission selection |
|---|---|
| Treatment | Score disagreement between the actual competing assignment histories |
| Control | Break the cross-time association by independently permuting endpoint correspondences before predicting intermediate observations |

Preserve the endpoint detections, hypothesis probabilities, trajectory count, candidate times, packet sizes, and number of distance calculations.

Use a separate strong control based on maximum marginal tracking uncertainty.

The causal test concerns whether preserving the correct **joint temporal association structure** improves request selection.

## 5. Deadliest baselines & KILL criteria

### Baselines

1. Descriptor-free JPEG plus RS(9,8).
2. Lower-quality primary compression plus RS(9,7) and RS(9,6), with identical total bytes.
3. H.264/AVC with optimized intra-refresh, periodic keyframes, and equal-rate FEC.
4. Shifted JPEG quantization tables and temporal interleaving.
5. Earliest, latest, middle, random, and maximum-motion retransmission.
6. Maximum detector entropy and tracking-covariance retransmission.
7. One-step task-aware rate-distortion selection using predicted tracking loss.
8. Sender-side tracking with compressed boxes and identity labels, charging all detection coordinates, IDs, confidence values, and protection.

The eighth baseline establishes whether the entire interactive architecture is economically justified when sender-side intelligence is available.

### Cheapest falsifying counterexample

Find two nearly identical pedestrians passing behind a fully opaque obstruction.

Every possible requested frame contains the same visible evidence under both hypotheses. The unobservable identities remain ambiguous.

A valid mechanism should predict negligible information gain there. Confident requests in this situation indicate a defective observation model.

### Preregistered KILL

- Less than **2 absolute IDF1 points** above the strongest equal-rate practical competitor.
- Less than **15% reduction** in persistent identity switches relative to the best conventional request policy.
- No positive advantage over the correspondence-permutation control.
- No improvement on at least two of the three MOT20 sequences.
- Gains disappear when compared with ordinary tracking-loss-based retransmission.

Also terminate the broader architecture claim if charged sender-side identity transmission consistently dominates.

### Novelty audit

This is distinct from conventional intra-refresh because the repaired packet belongs to an already transmitted interval and carries evidence about competing object histories.

There is nevertheless significant overlap with general task-aware rate-distortion scheduling. The defensible contribution rests on demonstrating a specific **observability failure of marginal importance scheduling**.

If a generic tracking-loss scheduler reproduces the result, the thesis should be abandoned.

## 6. Feasibility

| Operation | Estimated A800 GPU-min |
|---|---:|
| Frozen detector over sampled real video | 5–9 |
| Cached detection and appearance extraction | 2–3 |
| Alternative codec evaluations | 4–6 |
| Tracking and intervention replay | 1–2 |
| **Total** | **12–20** |

Use approximately 80 sampled frames per DEV sequence initially. Cache receiver detections for repeated packet-loss experiments while ensuring each decoder accesses only received observations.

**Research upside:** A semantic ARQ framework grounded in whether a missing observation can distinguish physically different histories, with a highly interpretable visual demonstration.

---

# D3. Preserve coherent speech hypotheses across packet erasures

**Priority B+ · Cleanest mechanistic falsification**

## 1. External source mechanism & 3-minute question

### Source mechanism

Connectionist Temporal Classification (CTC) maps many acoustic alignment paths to the same transcript through repeat collapsing and blank removal.

This creates an important distinction between uncertainty over complete paths and uncertainty over individual time frames. The underlying mechanism is explained in [Sequence Modeling with CTC](https://distill.pub/2017/ctc/).

### Three-minute question

> When several plausible repairs of a missing speech packet agree on the spoken word but disagree on its timing, can conventional posterior averaging manufacture a word error that none of the repairs contains?

Consider a three-step erased region with two equally plausible acoustic repairs.

| Repair | Step 1 | Step 2 | Step 3 | CTC output |
|---|---|---|---|---|
| A | `A` | blank | blank | `A` |
| B | blank | blank | `A` | `A` |

Both repairs agree that one `A` occurred.

Independent time-step averaging creates four possible paths:

| Path | Probability | Output |
|---|---:|---|
| `A blank blank` | 0.25 | `A` |
| `blank blank A` | 0.25 | `A` |
| `blank blank blank` | 0.25 | empty |
| `A blank A` | 0.25 | `AA` |

Half of the resulting probability mass represents transcripts supported by neither complete repair.

This is a concrete semantic failure caused by destroying temporal dependence.

### Proposed mechanism

Treat each contiguous erased packet run as a single latent repair variable.

Generate \(K=4\) equal-duration acoustic repairs using fixed receiver-side concealment rules. Preserve the chosen repair branch throughout that run while performing CTC forward inference.

For candidate transcript \(y\),

\[
P_{\mathrm{coherent}}(y)
=
\sum_k w_k
\sum_{\pi:B(\pi)=y}
\prod_t p_t^{(k)}(\pi_t).
\]

The competing factorized decoder uses

\[
P_{\mathrm{factorized}}(y)
=
\sum_{\pi:B(\pi)=y}
\prod_t\left[\sum_k w_kp_t^{(k)}(\pi_t)\right].
\]

For multiple erasures, branch only over the current erased run, retain CTC prefix and blank states, and merge equivalent states at run boundaries using a fixed beam.

## 2. Exact wire/channel contract & dataset

### Dataset

- DEV and held-out speech from [LibriSpeech OpenSLR 12](https://www.openslr.org/12/).
- Cross-corpus OOD from [VCTK version 0.92](https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928), which provides real English speech from speakers with varied accents.
- Fixed pretrained [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) recognition model.

| Partition | Independent speakers |
|---|---:|
| LibriSpeech DEV | 8 |
| LibriSpeech held-out | 12 |
| VCTK OOD | 12 |

Use speaker-disjoint subsets. Choose utterances deterministically before examining channel outcomes.

### Wire format

Use 16 kHz mono speech and [Opus](https://www.rfc-editor.org/rfc/rfc6716) in hard-CBR mode.

- Ten 40 ms speech packets per block.
- Each speech payload is 60 bytes, corresponding to 12 kb/s.
- Two RS parity packets of 60 bytes each.
- Six bytes per packet for block/slot identification, valid-sample count, and checksum.
- No transcript, phoneme label, confidence, timestamp descriptor, or repair seed is transmitted.

\[
B=12(60+6)8
=\boxed{6,336\text{ bits per 400 ms}},
\]

or **15.84 kb/s** including channel overhead.

The final block is padded and fully charged.

Receiver repair candidates use standard Opus concealment, left-context periodic continuation, right-context continuation, and interpolated boundary reconstruction. All four preserve the original sample count.

Use fixed context and recognition deadlines across methods. The DEV screen permits utterance-buffered ASR; a streaming deployment would require a later causal-model validation.

### Objective evaluation

Primary endpoint:

\[
\mathrm{WER}=\frac{S+D+I}{N}.
\]

Report substitutions, deletions, insertions, adjacent repeated-token errors, and exact utterance accuracy separately.

Predefine transcript normalization and use the published orthographic references.

## 3. Competing explanations

**H1 — Erasure-level temporal coherence matters.**

Individual repairs contain consistent phonetic evidence with different timing. Independent posterior mixing creates impossible combinations and avoidable lexical errors.

**H2 — Ordinary ensemble averaging explains the gain.**

Any improvement comes from evaluating several repaired waveforms, greater compute, or improved concealment quality. Preserving the latent repair identity provides no additional benefit.

H1 predicts particularly large effects when repairs have low transcript disagreement but high alignment-timing disagreement.

## 4. Decisive single-variable intervention

Generate exactly the same four waveforms and ASR posterior tensors for both arms.

Use the same weights, beam width, candidate budget, and arithmetic implementation.

Change only the repair-branch transition matrix inside an erasure run.

\[
T_{\mathrm{coherent}}=I,
\qquad
T_{\mathrm{independent}}=\mathbf{1}w^\top.
\]

The first matrix preserves the repair branch. The second independently resamples it at every time step.

Both arms execute dense transition operations, including multiplications by zero, to match compute.

This intervention preserves all per-time marginal posterior distributions while changing their joint temporal dependence.

**The three-step example above is an analytical positive control.** The decoder should reproduce its predicted discrepancy before any real-data experiment.

## 5. Deadliest baselines & KILL criteria

### Baselines

1. Standard Opus packet-loss concealment plus GF(256) RS(12,10).
2. Equal-rate lower-bitrate Opus with stronger RS, including RS(12,8).
3. Opus in-band FEC under the same aggregate wire budget.
4. Interleaved speech packets and standard waveform interpolation.
5. Classical uniformly quantized and half-step-shifted log-spectral features with RS, using a compatible frozen recognizer.
6. Four-repair posterior averaging.
7. Four-repair whole-transcript voting or minimum-Bayes-risk selection.
8. Time-aligned posterior fusion before CTC decoding.

The eighth baseline is especially dangerous. [Prior work on CTC posterior spike timing](https://arxiv.org/abs/1904.08311) already establishes that alignment mismatch affects posterior fusion.

### Cheapest falsifying counterexample

Start with real speech gaps containing silence or a stable vowel. The repairs should have minimal timing disagreement.

If coherent decoding improves equally in those regions and at unstable token boundaries, the proposed timing mechanism is doubtful.

Then examine whether simple temporal alignment before fusion removes the entire advantage.

### Preregistered KILL

- Less than **5% relative WER reduction** against the strongest equal-rate baseline.
- Less than **0.5 absolute WER percentage points** over the matched branch-resampling intervention under burst loss.
- No reduction in insertion and deletion errors on high-timing-disagreement examples.
- No positive speaker-macro improvement on VCTK.
- Whole-transcript voting or time-aligned posterior fusion matches the proposed method within 0.2 WER points.

### Novelty audit

The source quantizer, transmission schedule, RS code, and received bytes are identical in the causal experiment.

The research question concerns whether an L2 erasure event should remain a persistent latent variable through semantic decoding.

The principal risk is that reviewers will classify the contribution as ASR ensemble inference. To justify a communication contribution, the effect must specifically depend on the packet-erasure boundaries and outperform generic alignment-aware ensemble methods.

## 6. Feasibility

| Operation | Estimated A800 GPU-min |
|---|---:|
| Opus encoding, RS, concealment | <1 GPU-min |
| Four-repair batched ASR | 8–14 |
| Alternative rate/FEC configurations | 4–6 |
| CTC intervention and scoring | 3–4 |
| **Total** | **15–25** |

Begin with approximately eight minutes of DEV speech, a small set of paired channel masks, and cached recognition posteriors.

**Research upside:** A clean mathematical demonstration of how conventional uncertainty aggregation can create semantic errors while preserving every local marginal distribution.

---

# Cross-proposal selection

| Criterion | D1 · Geometry | D2 · Video | D3 · Speech |
|---|---|---|---|
| Fundamental communication contribution | **Very high** | High | Medium |
| Causal isolation | High | Medium-high | **Very high** |
| Independent factual verification | Excellent | Excellent | Excellent |
| Additional semantic descriptor bits | 0 | 32-bit feedback | 0 |
| Standard-method collision risk | Distributed source coding | Generic task-aware ARQ | CTC ensemble fusion |
| Most dangerous competitor | Lower precision + stronger RS | Sender tracking + charged IDs | Alignment-aware fusion |
| Cheapest decisive experiment | Parity-partner evidence ablation | Endpoint permutation | Latent transition replacement |
| Theoretical extension potential | **Very high** | High | High |

Calibration is explicitly charged in D1. D2's feedback is included in its total wire budget. D3's multiple repairs are generated exclusively at the receiver.

## Recommended execution order

1. **D1 first.** Establish whether indirect parity recovery exists on genuine laser-derived geometry before expanding the benchmark.
2. **D3 second.** The identical-marginals intervention offers an unusually inexpensive opportunity to establish or reject a precise mechanism.
3. **D2 third.** Advance only if a visual demonstration shows that assignment-disambiguating requests beat optimized classical FEC and ordinary task-aware retransmission.

### Final recommendation

**D1 is my nomination for the primary PhD research seed.**

Its central question admits a potentially general formulation. Let \(X\) denote missing source symbols, \(S\) surviving parity observations, and \(\mathcal F\) the physically feasible source configurations. Study when

\[
\left|\{x:Hx=S\}\cap\mathcal F\right|
\ll
\left|\{x:Hx=S\}\right|.
\]

The most valuable result would establish when independently verifiable physical constraints can recover semantic facts beyond conventional algebraic erasure recovery, and when spending the same bits on stronger classical protection remains superior.

That question has a meaningful negative result, a low-cost experimental entrance, and a plausible route from a geometric demonstration to a broader semantic communication theory.