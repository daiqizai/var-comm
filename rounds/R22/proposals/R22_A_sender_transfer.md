# Panelist A · Cycle 6 · Round 22
## Sender-Side Cross-Domain Mechanism Transfer

All three proposals operate at the source encoder. Selection indices, masks and auxiliary representations count toward the transmitted bit budget. The proposed numerical thresholds are prospective kill criteria, not experimental results.

---

## Proposal 1 — The Displacement Cascade Encoder

**Source discipline — Matching economics and assignment-market sensitivity**

### 1. Scientific question

When compressing stereo imagery, can a visually insignificant patch be indispensable because its corruption forces a cascade of incorrect correspondences elsewhere?

In assignment markets, removing one feasible assignment can displace multiple participants through an alternating path. Transfer this mechanism to dense visual correspondence.

The sender constructs a sparse bipartite matching graph between rectified stereo features. For each candidate latent tile, simulate its coarse reconstruction and measure the resulting **assignment displacement cascade**.

\[
S_i=\sum_{j\notin T_i}
\mathbf 1\left[|d_j^{(-i)}-d_j|>\tau\right]
\]

Here, \(T_i\) is the affected tile, and \(d^{(-i)}\) is the assignment after its degradation.

The encoder protects tiles whose removal destabilizes otherwise untouched correspondences.

### 2. Concrete phenomenon / prediction

Repetitive facades, fences, road markings and vehicle boundaries should contain low-texture or low-residual patches with disproportionately large displacement cascades.

**Prediction:** At equal source rate, protecting high-cascade tiles reduces downstream stereo disparity errors by at least 10% relative to protecting tiles ranked by local correspondence uncertainty.

The distinctive signature is improved disparity accuracy **outside the protected tiles**.

### 3. Competing explanations

- **H1 — Assignment externality.** A patch matters because it constrains competing correspondences across multiple spatial locations.
- **H2 — Local ambiguity.** Cascade scores merely rediscover regions with weak texture, uncertain disparity or large reconstruction error.

### 4. Decisive single-variable intervention

Toggle the **one-to-one capacity constraint** in the sender’s correspondence solver.

| Condition | Sender-side matching |
|---|---|
| Treatment | Capacity-constrained minimum-cost assignment |
| Control | Independent minimum-cost correspondence per location |

Both conditions compute both rankings, then use only the designated ranking. Keep candidate descriptors, coarse reconstructions, tile count, enhancement payload, selection-map length and receiver identical.

Match selected tiles by local uncertainty and distortion to isolate the effect of assignment competition.

### 5. Cheapest fail-fast falsifier

**Budget:** ≤15 A800 GPU-minutes, with cached weights and inputs.

- **Frozen receiver:** RAFT-Stereo, `raftstereo-sceneflow.pth`.
- **Benchmark:** Twelve rectified stereo pairs from KITTI 2015 training data.
- **Sender:** Census descriptors on sparsely sampled scanlines, bounded-disparity assignment and fixed-length tile residuals.
- **Experiment:** Starting from identical degraded stereo pairs, restore 10% of left-image tiles under each ranking. Keep the right image fixed.

**Kill rule:** Reject the mechanism if capacity-constrained selection fails to reduce median off-tile D1 error by at least 5% relative to independent matching, or if fewer than eight of twelve pairs improve.

### 6. Ideal public dataset, independent unit and factual metric

- **Dataset:** KITTI 2015 stereo and Middlebury 2014 stereo.
- **Independent unit:** Distinct scene, grouped by acquisition sequence where applicable.
- **Primary metric:** Ground-truth disparity D1 error.
- **Secondary metrics:** Off-tile disparity endpoint error, depth-boundary error and reconstructed-image fidelity.

The receiver should also include an independently trained stereo estimator to test transfer beyond the sender’s matching model.

### 7. Deadliest baseline and vulnerability

**Strongest bypass:** Transmit a compressed disparity field alongside conventionally compressed stereo imagery. Also compare against disparity-compensated image prediction and JPEG XL with optimized regional quality.

**Vulnerability:** If the application requires only depth, sending disparity directly could dominate. The defensible application requires reusable stereo imagery supporting subsequent correspondence, geometric reconstruction and visual inspection.

**Scientific value:** Establish whether semantic importance is an externality created by competition between source features.

---

## Proposal 2 — Compensatory Mutation Coding for Residual Vector Quantization

**Source discipline — Molecular genetics and protein double-mutant cycles**

### 1. Scientific question

Can two neural-codec tokens that appear individually indispensable become jointly disposable because their reconstruction errors compensate?

Protein engineering uses double-mutant cycles to distinguish independent mutation effects from genuine epistasis. Apply the same intervention to residual vector quantization in a frozen neural audio codec.

For two omitted RVQ tokens \(i,j\), define

\[
\epsilon_{ij}
=
D_{-ij}-D_{-i}-D_{-j}+D_{\varnothing},
\]

where \(D\) measures reconstruction distortion relative to the original waveform.

A sufficiently negative interaction indicates compensatory omission. The particularly interesting case is

\[
D_{-ij}<\min(D_{-i},D_{-j}).
\]

The sender searches for **jointly safe omission patterns** instead of ranking individual tokens by importance.

### 2. Concrete phenomenon / prediction

Later RVQ codebooks sometimes compensate for approximation errors introduced by earlier stages. Removing one contribution while retaining its compensation may be more damaging than removing both.

**Prediction:** A measurable population of speech frames exhibits reciprocal compensatory effects that survive nonlinear decoding.

At a fixed four-token-per-frame payload, interaction-aware selection should improve independent phonetic fidelity over both additive token selection and conventional prefix truncation.

### 3. Competing explanations

- **H1 — Nonlinear compensatory epistasis.** The frozen decoder creates context-dependent interactions that make particular omission pairs unusually safe.
- **H2 — Ordinary vector cancellation.** Apparent epistasis is explained by latent-vector geometry or the linearized waveform reconstruction error. Explicit double-mutant evaluation adds little.

### 4. Decisive single-variable intervention

Toggle the **measured nonlinear interaction term** in the sender’s omission objective.

Use the first six codebooks of a frozen EnCodec representation. Always retain the first two, then select two of codebooks 3–6.

The control estimates pair distortion from individual decoded waveform perturbations, including their linear cross-term. The treatment additionally incorporates the measured deviation from that prediction.

Both arms evaluate the same six candidate pairs and perform identical decoder calls.

Each frame carries:

- Four 10-bit RVQ indices.
- A fixed three-bit selection index identifying one of six patterns.

The two experimental arms therefore transmit exactly 43 bits per frame.

### 5. Cheapest fail-fast falsifier

**Budget:** ≤15 A800 GPU-minutes.

- **Frozen codec:** Meta `facebook/encodec_24khz`.
- **Independent evaluator:** `facebook/wav2vec2-base-960h`.
- **Benchmark:** Twenty-four four-second excerpts from distinct LibriSpeech `test-clean` speakers.
- **Experiment:** Batch single-token and paired-token ablations at temporally spaced probe frames. Use local multiresolution spectral distortion for sender selection. Evaluate assembled reconstructions using frozen Wav2Vec2 phonetic representations.

**Kill rule:** Reject nonlinear epistasis as a useful coding mechanism if either condition holds.

1. Fewer than 5% of tested frames exhibit reciprocal compensation exceeding 1% of the corresponding single-omission distortion.
2. Nonlinear selection improves median independent phonetic representation error by less than 3% over the linear-cancellation control.

### 6. Ideal public dataset, independent unit and factual metric

- **Dataset:** LibriSpeech `test-clean` and `test-other`, supplemented by VCTK for speaker-diversity testing.
- **Independent unit:** Speaker, with utterances nested within speaker.
- **Primary factual metric:** Word error rate against human transcripts.
- **Secondary metrics:** Speaker verification accuracy, intelligibility, waveform fidelity and listener preference.

The full experiment should evaluate multiple rates and unseen speakers.

### 7. Deadliest baseline and vulnerability

**Strongest bypass:** Opus at matched total rate, standard EnCodec prefix truncation with the saved mask budget reinvested, and an encoder-trained variable-rate RVQ model.

Also compare against direct latent-vector cancellation scoring, which could approximate the proposed mechanism almost for free.

**Vulnerability:** Nonlinear interactions may be statistically real but too small to justify selection overhead and encoder computation. A codec trained explicitly for four active codebooks may absorb most of the advantage.

A transcript-only bypass cannot reproduce the original voice, timing, emotion and acoustic environment, so waveform reconstruction remains mandatory.

**Scientific value:** Determine whether neural representation importance is fundamentally conditional on which other features survive.

---

## Proposal 3 — Boundary-Response Preservation for Queryable Images

**Source discipline — Numerical PDEs, domain decomposition and static condensation**

### 1. Scientific question

Can an encoder discard substantial interior image detail while preserving how a region influences arbitrary future segmentation queries?

Numerical PDE solvers eliminate interior degrees of freedom through a Schur complement while retaining their effect on boundary variables.

Construct a weighted pixel-affinity graph from an image or frozen visual representation. Partition each tile into boundary nodes \(B\) and interior nodes \(I\). Its effective boundary operator is

\[
S_T=L_{BB}-L_{BI}L_{II}^{-1}L_{IB},
\]

where \(L\) is the graph Laplacian.

For each candidate compression decision, estimate

\[
P_T=
\frac{\|S_T^{\mathrm{original}}-
S_T^{\mathrm{compressed}}\|_F}
{\|S_T^{\mathrm{original}}\|_F+\varepsilon}.
\]

The sender protects tiles whose compression changes their effective boundary response, even when their local reconstruction error is small.

### 2. Concrete phenomenon / prediction

A textured interior may tolerate aggressive compression if its effective connectivity remains intact. Conversely, a narrow low-contrast separator can become catastrophic when compression creates a new affinity path between two objects.

**Prediction:** Boundary-response preservation reduces remote segmentation leakage under previously unseen foreground/background scribbles.

An especially diagnostic result would be improved segmentation in pixels located entirely outside the restored tiles.

### 3. Competing explanations

- **H1 — Effective connectivity.** The relevant information is how interior structure mediates interactions between different boundary locations.
- **H2 — Conventional edge preservation.** The Schur-complement score merely identifies strong gradients, thin boundaries or large local affinity changes.

### 4. Decisive single-variable intervention

Toggle **interior elimination** before computing the sender’s distortion score.

| Condition | Importance score |
|---|---|
| Treatment | Boundary-response perturbation \(\|\Delta S_T\|_F\) |
| Control | Local graph perturbation \(\|\Delta L_T\|_F\) |

Compute both operators in both conditions. Match tiles by gradient energy, image distortion and local graph perturbation magnitude.

Use identical coarse reconstructions, fixed-size enhancement tiles and fixed-length selection maps. Generate receiver scribbles only after encoding decisions are finalized.

### 5. Cheapest fail-fast falsifier

**Budget:** ≤15 A800 GPU-minutes, with small batched linear solves.

- **Frozen codec:** CompressAI `bmshj2018-factorized`, pretrained quality level 1.
- **Frozen downstream algorithm:** Random-walker segmentation with fixed affinity parameters.
- **Benchmark:** Sixteen \(256\times256\) instance-rich crops from distinct Cityscapes validation images.
- **Experiment:** Evaluate \(16\times16\) candidate tiles, restore 10% under each ranking, and generate ten held-out scribble configurations per crop.

Use four-neighbor affinity graphs and eliminate only the tile interior. Keep the external boundary ring identical across candidate reconstructions.

**Kill rule:** Reject the mechanism if the Schur-complement ranking fails to improve mean held-out segmentation IoU by at least two percentage points over matched local graph perturbation ranking, or fails to reduce off-tile foreground leakage by 10%.

### 6. Ideal public dataset, independent unit and factual metric

- **Dataset:** Cityscapes fine annotations and Berkeley SBD instance masks.
- **Independent unit:** Original image or acquisition sequence. Multiple scribbles on one image are repeated measurements.
- **Primary factual metric:** Ground-truth instance-mask IoU under unseen prompts.
- **Secondary metrics:** Remote false-positive area, boundary F-score and number of corrective clicks needed to reach 90% IoU.

An independent transfer experiment should replace the random-walker receiver with frozen SAM ViT-B. This tests whether the operator captures reusable visual structure beyond its originating PDE.

### 7. Deadliest baseline and vulnerability

**Strongest bypass:** Transmit compressed instance masks or a sparsified affinity graph alongside a low-rate conventional image. Compare against edge-aware JPEG XL, ROI coding and direct transmission of compressed SAM image embeddings.

**Vulnerability:** A small, predetermined set of segmentation targets strongly favors direct mask transmission. The proposed mechanism becomes compelling only when future prompts, object subdivisions and downstream tasks remain unknown at encoding time.

Failure to transfer beyond random-walker segmentation would substantially narrow the contribution to application-specific graph compression.

**Scientific value:** Test whether a region's semantic indispensability can be quantified through its response to interventions that have not yet occurred.

---

## Comparative assessment

| Criterion | P1 · Assignment cascades | P2 · Compensatory mutations | P3 · Boundary response |
|---|---|---|---|
| Imported mechanism | Alternating displacement paths | Double-mutant cycles | Schur-complement elimination |
| Real neural substrate | RAFT-Stereo | EnCodec RVQ | CompressAI / SAM |
| Information identified | Catastrophic correspondence constraints | Jointly disposable tokens | Connectivity-critical interiors |
| Fundamental interaction | Competition | Compensation | Mediation |
| Main bypass threat | Direct disparity transmission | Native variable-rate codec | Direct mask transmission |
| Cheapest decisive experiment | Stereo restoration | Batched token ablation | Local operator elimination |
| Scientific novelty potential | High | High | Very high |
| Implementation risk | Medium | Low | Medium–high |

**Panelist A recommendation:** Prioritize **Proposal 2** for immediate falsification because it offers the cleanest intervention on a real pretrained neural representation. Advance **Proposal 3** as the highest-upside conceptual direction if its cheap experiment demonstrates genuine off-tile effects and subsequent transfer to an independent segmentation receiver.