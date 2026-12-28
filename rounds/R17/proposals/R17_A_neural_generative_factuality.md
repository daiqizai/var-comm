# Round 17 · Panel A — Independent Research Divergence

I would pursue three different scientific questions about **what information a pretrained generative receiver can extract, propagate, or compress**.

| Priority | Research problem | Central scientific uncertainty | DEV budget |
|---|---|---|---:|
| 1 | **Communicating a depth hypothesis** | Does diffusion randomness encode spatially coherent geometric uncertainty that a few bits can resolve? | 13 min |
| 2 | **Autoregressive semantic error amplification** | Does feeding uncertain visual tokens into subsequent generation destroy recoverable structural information? | 12 min |
| 3 | **Learning the source during decoding** | Can an autoregressive generative receiver discover image-specific semantic regularities without additional transmitted bits? | 9 min |
| | **Total** | | **34 A800 GPU-min** |

The budgets are prospective engineering estimates. The numerical thresholds below are proposed preregistration criteria, not experimental results. I verified the public model and dataset specifications against their primary sources. No workspace files, repository operations, experiments, or locked holdouts were accessed.

---

## Common scientific contract

All three proposals operate under four rules.

**1. Information accounting.** Every source-dependent selection, coordinate, index, mask, and model identifier must either be transmitted or deterministically reconstructible from information available to the receiver. Shared pretrained weights and source-independent randomness are free.

**2. Two different scientific claims.** A mechanism may be scientifically real while its communication application is inferior to a direct semantic codec. Record both conclusions separately. A generative communication superiority claim requires surviving the strongest equal-rate direct competitor.

**3. Explicit posterior null.** For every quantized observation \(C\), include the receiver distribution

\[
q_0(v\mid Y,C)=
\frac{p_\theta(v\mid Y)\mathbf1[v\in C]}
{\sum_{u\in C}p_\theta(u\mid Y)}.
\]

Use its exact implementation where tractable. Otherwise identify the approximation and measure its effective sample size. Compare against posterior decision rules as well as individual posterior samples.

**4. Independent-unit inference.** Use paired differences and bootstrap independent images or scenes. Pixels, keypoints, diffusion particles, and repeated seeds do not count as independent observations.

All proposed splits are disposable public DEV partitions. The screens determine whether larger experiments are warranted.

---

# Problem 1 — Can four bits communicate an entire geometric hypothesis?

**Recommended first experiment.**

### 1. Phenomenon and three-minute question

Consider a robot with an RGB camera and a depth sensor. The remote receiver already possesses the RGB image. Sending the complete depth map is expensive.

A pretrained monocular depth diffusion model can generate multiple plausible depth maps from the same photograph. Sometimes an entire table, chair, or wall changes its inferred spatial relationship between samples.

This raises a fundamental question.

> Does diffusion sampling expose a small collection of coherent scene-level geometric alternatives, such that selecting one alternative corrects many spatial relationships simultaneously?

The key prediction is that a four-bit selection among sixteen shared hypotheses should improve depth relationships **outside the region used to select the hypothesis**.

If this happens, diffusion randomness contains reusable geometric structure. If improvement remains local, the diffusion ensemble is a poor semantic codebook.

### 2. Exact bit, wire, and causal contract

**Model.** Frozen [Marigold Depth v1.1](https://huggingface.co/prs-eth/marigold-depth-v1-1), a Stable Diffusion-derived conditional depth model supporting short DDIM trajectories and ensemble inference.

**Dataset.** [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), containing 1,449 aligned RGB-depth pairs from 464 indoor scenes. Its labeled release includes projected raw depth measurements, filled depth maps, instance masks, and scene identifiers.

**Communication setting.** Conditional source coding with common RGB side information.

- Sender observes RGB \(Y\) and measured depth \(D\).
- Receiver observes exactly the same RGB \(Y\).
- Both possess the frozen model, deterministic inference implementation, and sixteen fixed seeds.
- Neither endpoint receives evaluation annotations.
- The sender communicates one candidate index.

\[
D_k=G_\theta(Y,z_k),\qquad k=0,\ldots,15.
\]

| Wire component | Bits |
|---|---:|
| Shared RGB under the stated side-information contract | 0 incremental |
| Seed table and region partition | 0 |
| Candidate index | 4 |
| **Total incremental rate** | **4 bits/image** |

Pack two indices per byte. This is an incremental RGB-conditioned depth communication experiment. Any broader end-to-end claim must additionally charge for RGB delivery.

**Geometric representation.** Convert each hypothesis into a spatial depth-rank field \(r_k\). This removes Marigold's scale and shift ambiguity.

Use a fixed four-quadrant partition. In each quadrant, construct 256 deterministic pairs of separated spatial patches. Score ordinal depth relations from valid raw sensor measurements with a minimum physical depth separation of 15 cm.

The encoder selects a hypothesis using only two diagonally opposed quadrants \(A\).

\[
k^*=\arg\min_k
\sum_{(i,j)\in A}
\ell\left(
\operatorname{sign}(D_i-D_j),
r_k(i)-r_k(j)
\right).
\]

Evaluate on the other two quadrants \(B\), including pairs across different object instances. Rotate the partition according to a fixed schedule.

Also run the application-oriented version where the sender optimizes over all quadrants and the evaluator uses disjoint pair locations.

**Independent unit.** Physical scene. Sample one frame per scene for the first screen.

**Clean evaluator gate.**

- Compare untouched raw-depth patch orderings against independently processed depth neighborhoods and the released filled-depth ordering.
- Require at least 97% agreement after validity and separation filtering.
- Report retained pair coverage and performance separately at object boundaries.
- Use raw measurements as primary truth. The filled-depth comparison is a consistency check, since it is derived from related measurements.

The primary outcome is **ordinal relation error**, supplemented by cross-instance ordering accuracy and depth-boundary recall.

### 3. Competing explanations

**H1 — Coherent posterior alternatives.**

The diffusion model represents correlated uncertainties about object arrangement, perspective, and surface continuation. A sample that resolves one geographic portion of the image correctly tends to resolve other portions correctly.

Four bits therefore select a high-dimensional structural explanation.

**H2 — Locally correlated noise and global calibration.**

Most sample variation consists of scale, offset, smooth spatial noise, or independent boundary fluctuations. Once these effects are removed, identifying a good hypothesis in one region provides negligible information about another.

Four bits merely perform ordinary best-of-\(K\) selection.

### 4. Decisive single-variable intervention

**Flip whether candidate identities are shared across spatial regions.**

Generate the same sixteen hypotheses exactly once.

For the treatment, preserve sample identities across the four quadrants.

\[
R^{\mathrm{shared}}_{k,q}=r_k|_q.
\]

For the control, independently permute candidate identities inside each quadrant.

\[
R^{\mathrm{perm}}_{k,q}=r_{\pi_q(k)}|_q.
\]

Keep the permutations identical on the encoder-selection quadrants and randomize them only on evaluation quadrants.

This preserves:

- Every regional candidate distribution.
- Every per-location depth value available among candidates.
- Every model call and diffusion trajectory.
- The selected four-bit message.
- Architecture, computation, and underlying random draws.

The intervention destroys only the association between the selected candidate and remote candidate identities.

Evaluate within-quadrant relationships to prevent artificial stitching boundaries from contaminating the result.

Define the transfer effect

\[
T=
\mathbb E[
L_B(R^{\mathrm{perm}}_{k^*})
-
L_B(R^{\mathrm{shared}}_{k^*})
].
\]

**H1 predicts \(T>0\).** H2 predicts approximately zero after normalization.

A second diagnostic removes the leading constant, planar, and low-frequency spatial components of ensemble variability. This tests whether the effect survives beyond simple geometric calibration.

### 5. Deadliest baselines and KILL criteria

| Competitor | Why it is dangerous |
|---|---|
| Zero-bit ensemble median and calibrated posterior ordering | Can outperform individual diffusion samples without communication. |
| Four direct ordinal relationship bits | Tests whether explicit geometric evidence is more valuable. |
| Four-bit selection among sixteen PCA residual fields | Tests whether a classical low-rank geometric codebook suffices. |
| Four-bit selection among sixteen residual fields learned from DINOv2 or Depth Anything features | Tests whether generative sampling contributes beyond predictive features. |
| Direct pairwise-order head conditioned on RGB features and the four-bit message | Can use all available information without generating depth maps. |
| Restricted posterior over Marigold candidates consistent with four transmitted order signs | Tests free posterior inference following direct semantic conditioning. |

Use [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) and [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) for lightweight predictive competitors.

For the finite empirical posterior, filter all sixteen candidates by the transmitted signs. Report empty-set frequency. Include a soft likelihood and posterior-weighted ordinal voting when exact filtering fails.

**Cheapest falsifier.** Generate sixteen samples for sixteen independent scenes. Search for cross-quadrant covariance of normalized ordering errors. If almost all covariance disappears after geometric detrending, the central mechanism is already doubtful.

**Preregistered KILL criteria**

- Clean ordering reliability below 97%, or insufficient valid comparisons.
- Cross-region transfer below **1.5 percentage points** of absolute ordinal-error reduction.
- More than 80% of the transfer disappears after removing low-frequency geometric modes.
- The best direct or restricted-posterior competitor matches the four-bit communication gain within one percentage point.
- The result reverses on unseen room categories.

**OOD check.** Construct codebooks and calibrators using bedrooms and living rooms. Evaluate separately on kitchens, offices, bathrooms, and other available room categories, with scene-disjoint partitions.

### 6. DEV feasibility

| Operation | A800 GPU-min |
|---|---:|
| 64 scenes × 16 samples × 2 DDIM steps, batched at approximately 384-pixel processing resolution | 9.0 |
| Frozen direct predictors and residual-codebook extraction | 2.0 |
| Posterior controls, throughput pilot, reruns | 2.0 |
| **Total** | **13.0** |

Cache all depth hypotheses. Spatial permutations, geometric detrending, codebook selection, and bootstrap calculations can run on CPU.

**Why this is promising:** the experiment isolates whether stochastic generative alternatives possess useful joint spatial structure. A conventional best-of-\(K\) reconstruction experiment cannot establish that.

---

# Problem 2 — Does an autoregressive receiver turn uncertainty into structural hallucination?

### 1. Phenomenon and three-minute question

Visual autoregressive models generate successively finer spatial scales. In communication, the transmitter might provide reliable coarse tokens followed by partially specified intermediate tokens.

A model resolves an ambiguous token by sampling a plausible visual detail. That sampled detail then becomes context for all subsequent generation.

Imagine a partially transmitted image of a person raising their left arm. An intermediate token is ambiguous about the elbow. Once the model samples an incorrect elbow configuration, later scales may construct an internally convincing but structurally incorrect arm.

The question is:

> Does treating a sampled intermediate token as certain evidence amplify structural errors that were still recoverable from the transmitted message?

The proposed intervention changes only the information passed forward through the autoregressive computation.

### 2. Exact bit, wire, and causal contract

**Model.** Frozen [FoundationVision VAR-d16](https://github.com/FoundationVision/VAR), with its pretrained VQ-VAE. The [tokenizer implementation](https://raw.githubusercontent.com/FoundationVision/VAR/main/models/vqvae.py) specifies a 4,096-entry vocabulary and the scale sequence

\[
(1,2,3,4,5,6,8,10,13,16).
\]

The [generation implementation](https://raw.githubusercontent.com/FoundationVision/VAR/main/models/var.py) explicitly feeds generated scales into subsequent autoregressive inputs.

**Dataset.** [COCO 2017 Keypoints](https://cocodataset.org/#keypoints-2017), using real photographs with annotated human joint positions, visibility indicators, and person instances.

Use public train2017 images only for DEV. Define a fixed single-person-dominant subset and a crowded-person subset using annotations strictly for experimental grouping and evaluation.

Use deterministic whole-image resizing to \(256\times256\). Do not send crops, person coordinates, or category labels. Use VAR's unconditional conditioning branch.

**Wire construction.**

Transmit full VQ tokens through scale six.

\[
1^2+2^2+3^2+4^2+5^2+6^2=91.
\]

Partition the 4,096 pretrained codebook embeddings into sixteen fixed clusters using offline clustering independent of evaluation images.

At the \(8\times8\) scale transmit only cluster identities.

| Wire component | Calculation | Bits |
|---|---:|---:|
| Exact prefix | \(91\times12\) | 1,092 |
| Intermediate token clusters | \(64\times4\) | 256 |
| Byte padding | 4 | 4 |
| **Total** | **169 bytes** | **1,352** |

The remaining scales are generated entirely at the receiver.

For intermediate site \(i\), construct the exact locally restricted distribution

\[
q_i(v)=
\frac{
p_\theta(v\mid Y)\mathbf1[c(v)=C_i]
}{
\sum_{u:c(u)=C_i}p_\theta(u\mid Y)
}.
\]

Here \(Y\) is the exact received prefix. VAR predicts the current scale's token distributions in parallel. This permits exact per-site restriction under its native factorization.

**Evaluator.** A frozen [Keypoint R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.keypointrcnn_resnet50_fpn.html) with COCO annotations, supplemented by an independently pretrained pose estimator for disputed examples.

Measure:

- Visible-joint PCK normalized by source person size.
- Limb orientation agreement.
- Left/right assignment errors.
- Missing-person and missing-limb rates.

Match detections to source instances before evaluating. Missing detections count as failures.

**Clean-image gate.** Run both evaluators on untouched images and deterministically resized source images. Require at least 85% visible-joint PCK at the chosen 0.2 person-size tolerance on the primary subset and report the crowded subset separately. Require high agreement on the direction of treatment effects between the two evaluators.

**Independent unit.** Source photograph. Aggregate all people and seeds within each image.

### 3. Competing explanations

**H1 — Autoregressive error amplification.**

Intermediate sampling uncertainty is committed prematurely. Later visual scales interpret an uncertain guess as established evidence and generate mutually reinforcing structural errors.

Reducing intermediate commitment should improve factual structure even though the emitted intermediate tokens themselves remain unchanged.

**H2 — Irreversible representational ambiguity.**

The intermediate cluster has already discarded the structural information. Subsequent generation cannot recover it. Any apparent benefit from changing the feedback representation is attributable to visual smoothing, evaluator behavior, or departure from the pretrained token manifold.

### 4. Decisive single-variable intervention

**Flip the intermediate representation supplied to future scales.**

For each site, sample exactly the same token \(v_i\sim q_i\) in both arms. Preserve this sampled token in the final image reconstruction.

Compute the posterior mean embedding

\[
\mu_i=\sum_v q_i(v)e_v
\]

and its nearest admissible codebook representative

\[
m_i=\arg\min_{u\in C_i}\|e_u-\mu_i\|^2.
\]

Then change only the intermediate embedding supplied to the subsequent VAR generation process.

| Component | Sample-feedback arm | Representative-feedback arm |
|---|---|---|
| Received packet | Identical | Identical |
| Emitted scale-eight tokens | \(v_i\) | \(v_i\) |
| Scale-eight token used for future prediction | \(v_i\) | \(m_i\) |
| Later generation randomness | Shared | Shared |
| Final VQ decoding architecture | Identical | Identical |

Maintain separate reconstruction and prediction accumulators. Compute both candidate feedback paths in both arms and select using one binary gate.

The representative belongs to the transmitted cluster and to the actual pretrained codebook. This avoids relying solely on off-manifold mean embeddings.

**Critical mechanistic measurement.** Before sampling subsequent tokens, evaluate the negative log-likelihood of the true source tokens at scale ten.

\[
\Delta_{\mathrm{future}}
=
-\log p_\theta(v^{\rm true}_{10}\mid Y,v_8)
+\log p_\theta(v^{\rm true}_{10}\mid Y,m_8).
\]

A positive value indicates that changing feedback makes true future tokens more predictable. This measurement is independent of RGB evaluators.

Then evaluate whether the same intervention improves actual limb geometry after generation.

A sham intervention substitutes another admissible posterior draw with matched embedding displacement. It checks whether generic perturbation explains the result.

### 5. Deadliest baselines and KILL criteria

The most dangerous competitor is a direct pose channel. A single-person skeleton is extremely cheap relative to the proposed visual packet.

For example, seventeen joints with two seven-bit coordinates and a visibility bit require only

\[
17(7+7+1)=255\text{ bits}.
\]

That fits inside the intermediate cluster budget.

This makes the following controls essential.

| Competitor | Rate |
|---|---:|
| Exact prefix plus directly transmitted estimated skeleton | 1,352 bits including padding |
| Exact prefix plus compressed DINOv2 spatial features | 1,352 bits |
| Full-budget multi-person pose/layout codec | 1,352 bits |
| Pose head operating directly on received embeddings and posterior moments | Same received packet |
| Native within-cluster posterior sampling | Same received packet |
| Restricted posterior MAP and posterior-averaged pose decisions | Same received packet |
| Skeleton-conditioned candidate selection or pose-guided generative correction | Same total rate |

Estimate sender-side poses from the source image. Report an annotation-oracle skeleton stream separately as an upper bound. Never silently grant ground-truth skeletons to an operational encoder.

The direct semantic competitor should be allowed to produce its own RGB output using the same generative compute ceiling.

**Cheapest falsifier.** On 24 images, calculate only the scale-ten true-token likelihood under the two feedback modes. No RGB generation is necessary. If representative feedback systematically reduces true-token predictability, H1 loses its main mechanistic foundation.

**Preregistered KILL criteria**

- Clean pose reliability fails the gate.
- True scale-ten token NLL improves by less than **0.02 nats/token**.
- Final visible-joint PCK improves by less than **three percentage points**.
- The improvement is reproduced by the displacement-matched sham.
- Exact restricted sampling, posterior voting, or direct embedding prediction eliminates the gain.
- Equal-bit direct skeleton conditioning dominates both factual recovery and image-level structural fidelity.
- Gains occur only in uncrowded photographs or vanish when the cluster partition is changed.

**OOD check.** Calibrate on ordinary single-person poses. Evaluate separately on sports, severe articulation, occlusion, and multi-person interactions. Repeat using a second independently constructed codebook partition.

### 6. DEV feasibility

| Operation | A800 GPU-min |
|---|---:|
| Approximately 96 images, VQ encoding and cluster construction | 1.5 |
| Cached-prefix VAR inference, paired feedback and sham arms | 5.5 |
| Clean and generated pose evaluation | 3.0 |
| Direct feature and semantic controls | 2.0 |
| **Total** | **12.0** |

**Scientific value:** this is a causal study of how an autoregressive architecture converts representational uncertainty into downstream structural errors. The direct skeleton competitor creates a substantial application risk. A positive mechanistic result alone would support a narrower paper on generative receiver reliability.

---

# Problem 3 — Can a generative receiver learn the current photograph while decoding it?

### 1. Phenomenon and three-minute question

Suppose a transmitter is communicating a photograph of an unusual bird. The pretrained model expects a particular species to have brown feathers. The actual bird has an unusual yellow wing pattern.

After decoding the first portion of that wing, the receiver has evidence that its pretrained color expectations are incorrect for this photograph.

The same correction may apply to another, spatially distant part of the bird.

> Can a receiver use already decoded observations to correct a pretrained generative model's image-specific semantic biases and thereby reduce the bits needed to communicate subsequent factual details?

The scientific distinction is between ordinary local color redundancy and **transfer of image-specific corrections across visually related but spatially distant regions**.

This proposal uses generative probabilities for actual source coding. The reconstructed structural target is lossless by contract.

### 2. Exact bit, wire, and causal contract

**Model.** The pretrained [Colorization Transformer, ColTran](https://github.com/google-research/google-research/tree/master/coltran). Its autoregressive model predicts a \(64\times64\) coarse color map conditioned on grayscale, using 512 color symbols corresponding to three bits per RGB channel. The authors provide pretrained checkpoints and an [implementation of the autoregressive colorizer](https://github.com/google-research/google-research/blob/master/coltran/models/colorizer.py).

**Dataset.** [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), with 11,788 real bird photographs, fifteen annotated part locations and 312 binary attributes per image.

Use [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) as an external OOD dataset with real animal photographs and pixel-level trimaps.

CUB's official page warns of potential ImageNet overlap. Consequently, cross-dataset evaluation is important, and the experiment should make no claim of pretraining independence.

**Source and target.**

For each image, deterministically produce:

- An eight-bit \(64\times64\) grayscale image \(Y\).
- A \(64\times64\) map \(V\) of three-bit-per-channel RGB symbols.
- Spatial feature descriptors \(f_i(Y)\) from a frozen grayscale-input DINOv2 encoder.

The receiver must reconstruct **every symbol of \(V\) exactly**. This preserves a 4,096-position color field, including the spatial distribution of properties across distinct parts.

No bird category, bounding box, part location, or source RGB feature is free side information.

**Wire format.**

| Component | Bits |
|---|---:|
| Raw grayscale | \(64\times64\times8=32,768\) |
| Coding mode | 1 |
| Color payload length | 16 |
| Color payload | Actual byte-aligned length |
| Header padding | 7 |

Use a deterministic integer-CDF arithmetic coder with a raw fallback.

\[
B=32,792+\min(8L_{\rm arithmetic},36,864).
\]

Here \(L_{\rm arithmetic}\) includes coder termination and byte padding, measured in bytes. Raw fallback packs the 4,096 nine-bit symbols directly.

The grayscale overhead is deliberately charged in full. Report both total rate and conditional color rate.

**Ground truth.**

- Exact decoded symbol equality is primary.
- Evaluate colors around visible CUB parts using neighborhoods defined from annotations only at evaluation.
- Report part-to-part color agreement and disagreement relative to the untouched source.
- Evaluate error propagation around region boundaries on Oxford pets.

**Clean-image gate.** Before assessing the communication model, compare the coarse target against untouched-source part colors. Require at least 90% agreement on broad, predetermined hue classes for chromatic visible regions. Report excluded low-saturation coverage. If quantization itself destroys the target facts, the semantic interpretation fails.

**Independent unit.** Source photograph, with species-grouped analysis.

### 3. Competing explanations

**H1 — Image-specific semantic miscalibration.**

The pretrained model has systematic errors shared by visually corresponding regions in a particular image. Once one such error has been transmitted, it predicts the direction of subsequent errors in distant related regions.

The receiver can exploit this correlation without new bits.

**H2 — Classical redundancy and deterministic constraints.**

Any compression gain comes from local chromatic continuity, globally repeated palettes, ordinary adaptive entropy coding, or grayscale-to-RGB feasibility constraints. A learned semantic association provides no additional predictive information.

### 4. Decisive single-variable intervention

**Flip which previously decoded observations supply calibration evidence.**

Let the frozen ColTran distribution at position \(i\) be

\[
p_i(v)=p_\theta(v\mid Y,V_{<i}).
\]

First impose the exact physically feasible color set \(C(Y_i)\), described below, and normalize.

Construct residuals from information already available at both endpoints.

\[
r_j(v)=\mathbf1[V_j=v]-q_j(v).
\]

For position \(i\), choose \(K=8\) previous positions at least twelve grid cells away, using similarity between grayscale-derived DINOv2 features.

Form a bounded, regularized correction

\[
a_i(v)=
\frac{1}{K}\sum_{j\in N_i}r_j(v),
\]

\[
\tilde q_i(v)\propto
q_i(v)\exp\{\lambda a_i(v)\}.
\]

Fix \(\lambda\) using a separate public DEV calibration subset. Include a chroma-relative residual version to avoid trivial differences in luminance.

Both sender and receiver calculate identical corrections using previously decoded source symbols.

**Treatment:** semantic neighbors from the received grayscale image.

**Control:** previously decoded neighbors matched on distance, luminance, local texture, and neighborhood size, with semantic correspondence removed by a fixed permutation within matching strata.

Keep the original ColTran logits, source sequence, arithmetic coder, number of neighbors, correction function, and computational schedule identical.

The binary intervention changes only neighbor correspondence.

Measure

\[
G_{\rm semantic}=
B_{\rm matched\ control}
-
B_{\rm semantic}.
\]

Further stratify by whether the contributing neighborhoods belong to the same anatomically annotated region or separate related parts. These annotations remain outside the codec.

### 5. Deadliest baselines and KILL criteria

#### Mandatory zero-bit physical-posterior baseline

Grayscale often makes certain RGB symbols impossible.

Precompute the feasible set by enumerating eight-bit RGB triples under the exact grayscale conversion used in preprocessing:

\[
C(y)=
\{Q_3(x):\operatorname{Gray}(x)=y\}.
\]

Condition the pretrained probability directly:

\[
q_i(v)=
\frac{p_i(v)\mathbf1[v\in C(Y_i)]}
{\sum_{u\in C(Y_i)}p_i(u)}.
\]

This costs zero additional transmitted bits.

Also test weighting feasible symbols by the number of eight-bit RGB values in their quantization cells. This removes a particularly dangerous deterministic explanation for apparent coding gains.

#### Other competitors

| Baseline | Alternative explanation tested |
|---|---|
| Frozen ColTran with exact support restriction | Ordinary generative posterior inference |
| Adaptive histogram and conditional arithmetic coding | Generic online calibration |
| Local color-context predictor | Spatial smoothness |
| Global image palette and entropy-coded assignment map | Direct color-semantic transmission |
| Explicit region palette plus residual stream | Direct semantic layout coding |
| DINOv2 color prediction head with residual entropy coding | Direct feature prediction without the autoregressive generator |
| Classical predictive RGB/chroma coding and lossless image codecs on the same target | Distribution-agnostic source coding |

Every competitor must reconstruct the same coarse color field exactly, and any palette, segmentation, feature stream, or residual map must appear in its bit count.

For the equal-bit comparison, impose common packet budgets and report the fraction of complete, exactly decodable images at each budget. Also compare matched semantic fidelity under truncation as a secondary experiment.

**Cheapest falsifier.** Compute frozen teacher-forced logits for 24 photographs. After enforcing grayscale feasibility, test whether distant semantic-neighbor residuals predict subsequent residuals better than matched random neighbors.

If they do not, implementing a full adaptive entropy codec is unnecessary.

**Preregistered KILL criteria**

- Any lossless round-trip disagreement.
- Coarse target fails clean part-color reliability.
- Semantic matching saves less than **0.05 bits per color position**, approximately 205 bits per image, over the strongest matched adaptive control.
- Gains disappear after physical support restriction or palette adaptation.
- A direct DINOv2 predictor with residual coding matches or beats the complete proposed codec.
- Improvement disappears on species-disjoint DEV or reverses on Oxford pets.
- Gain exists only within immediately adjacent spatial neighborhoods.

### 6. DEV feasibility

| Operation | A800 GPU-min |
|---|---:|
| 96 CUB and 32 Oxford images, batched teacher-forced ColTran inference | 3.0 |
| Grayscale DINOv2 extraction and direct predictive controls | 2.0 |
| Sequential causal replay and exact coder verification on a small image subset | 3.0 |
| Throughput pilot and reruns | 1.0 |
| **Total** | **9.0** |

Teacher forcing permits efficient calculation of causal probabilities for the DEV screen. It does not establish practical decoding throughput. Verify actual sequential round trips on a small subset before claiming a working codec.

The main engineering uncertainty is compatibility and sequential performance of the older ColTran implementation. The screen should stop at the budget ceiling if the necessary verification cannot be completed.

**Scientific value:** this question gives a measurable operational meaning to an autoregressive prior's ability to adapt to a particular source. Every useful prediction is evaluated in actual transmitted bits.

---

# Cross-proposal assessment

| Dimension | P1 — Depth hypotheses | P2 — VAR feedback | P3 — Online calibration |
|---|---|---|---|
| Generative mechanism | Diffusion ensemble | Multiscale autoregression | Conditional autoregressive density |
| Information transmitted | Hypothesis identity | Coarse visual tokens | Exact color symbols |
| Central variable | Spatial sample correspondence | Feedback representation | Semantic correspondence |
| Primary scientific endpoint | Remote geometric transfer | Future-token predictability and pose | Actual lossless codelength |
| Factual ground truth | Physical depth measurements | Human keypoint annotations | Source color field and annotated parts |
| Strongest threat | Direct residual codebook | Direct skeleton transmission | Classical adaptive entropy coding |
| Main scientific risk | Diffusion variation lacks useful structure | Intermediate information is already lost | Semantic correspondence adds no conditional information |
| Generative communication potential | High | Moderate | High if rate savings survive |
| DEV cost | 13 min | 12 min | 9 min |

## Recommended execution order

Start with the cheapest mechanism-level falsifiers before allocating the entire budget.

| Stage | Experiment | Approximate cumulative GPU-min |
|---|---|---:|
| 1 | Depth ensemble cross-region covariance on sixteen scenes | 2.5 |
| 2 | VAR scale-ten true-token likelihood on 24 photographs | 4.0 |
| 3 | ColTran distant residual predictability on 24 photographs | 5.5 |
| 4 | Complete surviving controlled experiments and direct competitors | ≤34 |

Use a throughput pilot and hard GPU-time cap. If a model is slower than estimated, reduce independent DEV samples according to a predetermined order and label the result inconclusive if uncertainty becomes too large. Do not remove the strongest baseline to preserve a favorable result.

## Final recommendation

**Problem 1 is my strongest candidate for a PhD research direction.** It asks a fundamental question about the communication value of high-dimensional generative uncertainty, and its candidate-permutation intervention provides an unusually clean causal test.

**Problem 2 is the most directly aligned with VAR-based semantic communication.** Its strongest contribution would be identifying when generative feedback destroys recoverable source information. Direct pose transmission represents a serious competitive threat.

**Problem 3 has the clearest operational criterion.** Successful semantic adaptation must reduce actual transmitted bits while preserving every target symbol. Its main uncertainty is whether learned correspondence contains useful information beyond classical conditional coding.

These are independent hypotheses. None requires a shared positive assumption about the superiority of generative reconstruction, and each can fail for a different scientific reason.