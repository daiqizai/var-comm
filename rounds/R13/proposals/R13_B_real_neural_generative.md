# Round 13 — Panel B | Three experimental proposals

These proposals target three different failure mechanisms in real generative communication systems. Each has an intervention that changes the hypothesized mechanism while preserving the transmitted information or explicitly accounting for its cost.

**All numerical predictions below are prospective falsification thresholds. None are reported experimental results.**

| Proposal | Neural model | Communication constraint | Predicted phenomenon | Ground truth |
|---|---|---|---|---|
| 1. Digit copying | Conditional diffusion | Burst packet erasure | A surviving digit causally induces an incorrect duplicate | House-number strings |
| 2. Frame alignment | DAC audio RVQ | Fixed bit budget | Sub-frame alignment determines whether a spoken word survives compression | Spoken-word labels |
| 3. Joint geometry | Next-scale VAR | Truncated token stream | Independent token sampling destroys spatial relations despite correct token marginals | Human keypoint coordinates |

---

# Mandatory experimental protocol

The following controls apply to **all three proposals**.

### A. Rate–distortion–perception baselines

For source \(X\), received message \(Y\), and reconstruction \(\hat X\), train a strong conditional MMSE estimator

\[
\mu(Y)\approx \mathbb E[X\mid Y].
\]

Include four receiver families in every experiment.

1. Deterministic MMSE reconstruction.
2. MMSE plus a conditional stochastic residual generator, calibrated on held-out data.
3. Posterior-mean rectified flow approximating the quadratic-cost optimal transport from \(P_{\mu(Y)}\) to \(P_X\).
4. Explicit empirical W2 transport using a training-only reference corpus, with minibatch transport and larger-block sensitivity checks.

The motivation follows [Posterior-Mean Rectified Flow, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9de62e421d58234dbf773abf43268630-Abstract-Conference.html).

Compare semantic performance along matched distortion–perception frontiers. Include randomized mixtures of operating points and direct task-optimized receivers. Report distributional discrepancies with uncertainty. Do not infer zero TV from a favorable FID.

### B. Finite-sample immunity

The primary metrics are directly observed semantic errors. For secondary probability estimates obtained from \(m\) independent decoder samples, use the diagonal-free Brier estimator

\[
\widehat B_{\mathrm{U}}
=
\frac{1}{m(m-1)}
\sum_{i\ne j}
(P_i-e_y)^\top(P_j-e_y).
\]

Here \(P_i\) is the predicted class-probability vector from sample \(i\), and \(e_y\) is the ground-truth one-hot vector.

Repeat with \(m=8,32,128\) on a diagnostic subset. Include nested refinements with randomized, uninformative additional bits. An apparent penalty reproduced by this null invalidates the corresponding calibration claim.

For dependent samples, including the coupled samples in Proposal 3, use independent replicate ensembles for the cross-products.

### C. Evidence-unit hygiene

Use the same received message whenever an intervention permits it. For unavoidable comparisons across timesteps, rates, phase conditions, or guidance strengths, independently estimate the task-relevant evidence

\[
\ell_c(Z)=
\log\frac{\widehat P(c\mid Z)}
{1-\widehat P(c\mid Z)}
-
\log\frac{\widehat P(c)}
{1-\widehat P(c)}.
\]

Fit these probes and their calibrators on separate development partitions. Match the class-conditional distributions of calibrated evidence, including uncertainty and competing-class margins.

Preregister a maximum 0.05-nat difference in mean evidence and a standardized distributional imbalance below 0.1. Check overlap before estimating matched effects.

These are operational evidence-equivalence tests. They do not establish equality of the complete statistical experiments. Report both unmatched total effects and matched mechanistic effects.

### D. Communication and statistical accounting

- Count actual payload, headers, masks, parity, alignment metadata and padding.
- Compare equal-rate classical compression with optimized unequal error protection, interleaving and block coding.
- Evaluate block lengths of 1, 16 and 64 independent source items where latency permits.
- Pair channel realizations, initial noise and random-number streams.
- Match neural evaluations, measured FLOPs and candidate-search budgets. Report latency separately.
- Use paired cluster bootstrap confidence intervals, with Holm correction across the three primary hypotheses.
- Determine sample sizes from a development-only variance pilot targeting 90% power. Never count decoder seeds as independent source observations.

---

# Proposal 1 — Does diffusion copy a surviving digit into an erased position?

## 1. Title and three-minute scientific question

**Causal digit duplication in conditional diffusion receivers under burst packet erasure**

**Model family:** Palette-style conditional image diffusion with a spatial self-attention U-Net.

Suppose the transmitter sends a photograph containing a real street number, such as `572`. A burst erasure removes most of the evidence for the middle digit while leaving the other two readable.

Will the diffusion receiver disproportionately reconstruct `552` or `522` because its attention mechanism transports identity-specific features from a surviving digit into the damaged region?

The immediate scientific question is whether the **identity of the surviving digit causally determines the direction of the reconstruction error**.

Conditional diffusion is already established for image restoration through [Palette](https://arxiv.org/abs/2111.05826). Text hallucination is also documented in [Text-Aware Image Restoration with Diffusion Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html). The proposed contribution is a specific causal explanation of which incorrect character appears.

## 2. Quantitative phenomenon, mechanism and prediction

Train a conditional diffusion receiver on full-number images normalized to \(128\times64\) grayscale resolution.

Use a reproducible packetization scheme.

- Divide each image into 128 blocks of \(8\times8\) pixels.
- Encode each block with a six-bit DC coefficient and five four-bit AC coefficients.
- Allocate 3,328 payload bits across 16 spatially localized packets.
- Erase one to four consecutive packets at randomized locations.

The principal evaluation stratum contains a damaged target digit and at least one legible donor digit with a different identity.

Let \(T\) denote the target label, \(D\) the donor label and \(\hat T\) the reconstructed target label.

Define the excess duplication probability

\[
\Delta_{\mathrm{copy}}
=
P(\hat T=D\mid T\ne D)
-
P(\hat T=D^\star\mid T\ne D^\star),
\]

where \(D^\star\) is a frequency-, position-, font- and confusion-matched placebo digit drawn from another image.

**Proposed mechanism.** Spatial self-attention transports donor-specific features into an ambiguous target region. Iterative denoising subsequently reinforces the incorrect identity.

**Preregistered predictions**

- Excess duplication reaches at least **6 percentage points** in the severe-erasure stratum.
- Removing the identity-bearing component of donor attention reduces excess duplication by at least **40%**.
- Exact whole-number accuracy improves by at least **2 percentage points**.
- Digit accuracy in undamaged regions decreases by less than **0.5 percentage points**.

The last condition prevents indiscriminate destruction of contextual information from qualifying as a successful intervention.

## 3. Competing explanations

| H1 — Identity transport through attention | H2 — Ordinary conditional ambiguity |
|---|---|
| Surviving digit features directly induce target-digit duplication. | Repeated digits reflect address frequencies, shape confusion, local interpolation and reduced target evidence. |
| Replacing identity-specific donor values should redirect the erroneous prediction. | Manipulating internal donor values should have little identity-specific effect after controlling for confidence and perturbation magnitude. |

## 4. Decisive discriminating intervention

Use the **identical received bitstream**, channel mask, initial noise and 32 denoiser evaluations.

Run four paired receiver conditions.

| Condition | Intervention |
|---|---|
| Native | Original conditional diffusion receiver |
| Identity removal | Remove donor identity directions from attention values reaching the damaged region |
| Matched placebo | Remove an equal-dimensional, equal-energy random feature subspace |
| Identity transplantation | Substitute donor identity components obtained from a different real digit while retaining the original attention weights and feature norms |

Learn identity directions from training images using cross-fitted linear probes. Match donor features for style, luminance, position and activation norm.

The strongest test is identity transplantation. If replacing the representation of a surviving `5` with that of a matched `8` increases the probability of reconstructing `8` in the erased location, the direction of the error becomes experimentally controllable.

This is a laboratory intervention. A deployable receiver must localize likely donor and target regions from the received message without access to test annotations or replacement images.

**Evidence control.** Compare interventions at the same diffusion timestep and received message. For early-versus-late localization experiments, match pre-intervention target-digit log-odds and donor-confidence distributions.

**Compute control.** Execute identical projection operations in all arms, using identity or placebo projections where appropriate.

## 5. Strongest baselines and kill criterion

**Classical**

- JPEG and JPEG XL with rate-optimized Reed–Solomon protection and interleaving.
- Nonlocal means, patch matching and exemplar-based inpainting.
- Gaussian diffusion and MBO-style thresholding applied to calibrated digit probability maps.
- Explicit digit-confusion and logistic donor-compatibility models.

**Neural**

- The common MMSE, stochastic MMSE and W2/PMRF baselines.
- A convolutional restoration U-Net without spatial attention.
- A transformer-based masked image receiver.
- An OCR-optimized joint source–channel receiver.
- A two-stream encoder allocating some payload directly to recognized text.

**Kill criterion**

Reject H1 if the identity transplant produces less than a **2-percentage-point** identity-directed shift, or if matched random projections explain the improvement.

Reject the communication contribution if attention correction fails to improve exact-string accuracy over the best matched-rate receiver, even if the internal copying effect is genuine.

## 6. Dataset, independent unit and objective metric

**Dataset:** [Stanford Street View House Numbers — Format 1](https://ufldl.stanford.edu/housenumbers/).

Format 1 supplies real variable-resolution street-number photographs with individual digit labels and bounding boxes.

- **Independent unit:** Original house-number photograph, clustering near-duplicate views of the same sign.
- **Primary metric:** Exact whole-number transcription accuracy.
- **Mechanistic metric:** Excess donor-specific substitution probability.
- **Secondary metrics:** Character error rate, undamaged-digit accuracy and spatial displacement.

Use two independently trained frozen OCR readers and blinded human transcription of a stratified verification sample. Ground-truth digit boxes are available to the evaluator only.

**Scientific payoff:** Establishing whether generative receivers can propagate a correct surviving fact into an incorrect neighboring fact through a specific internal neural pathway.

---

# Proposal 2 — Can moving speech by eight milliseconds change which word a neural codec transmits?

## 1. Title and three-minute scientific question

**Frame-alignment-dependent lexical errors in residual-vector-quantized neural audio codecs**

**Model family:** Pretrained Descript Audio Codec (DAC), with EnCodec as an independent replication family.

Consider a recording of someone saying “three.” Before compression, shift it slightly within a padded buffer. Following reconstruction, undo the shift exactly.

The clean source word, channel budget and playback alignment remain unchanged.

Does the position of the word relative to the neural encoder's strided convolution grid determine whether listeners hear the correct word?

Prior work on [neural audio codec code drift](https://arxiv.org/abs/2410.11025) has investigated token stability and small time shifts. The central question here concerns **lexical errors caused by the interaction between frame alignment and residual quantization**, including whether that interaction can be exploited at a fixed transmission rate.

## 2. Quantitative phenomenon, mechanism and prediction

Use the [pretrained 16-kHz DAC](https://huggingface.co/descript/dac_16khz/blob/main/config.json). Its encoder downsampling ratios multiply to 320 samples, corresponding to a nominal 20-ms frame grid. Verify the effective stride directly from the checkpoint before running the experiment.

For a waveform \(x\), define

\[
\hat x_{\delta,q}
=
S_{-\delta}
D\!\left[
Q_{1:q}\!\left(E(S_\delta x)\right)
\right],
\]

where \(S_\delta\) is a zero-padded shift and \(q\) is the number of retained RVQ layers.

Evaluate offsets

\[
\delta\in\{0,40,80,120,160,200,240,280\}
\]

in samples, corresponding to 0–17.5 ms.

Use two, four and eight quantizer layers, with the two-layer condition as the primary low-rate experiment.

**Proposed mechanism.** A sub-frame shift changes which latent vectors contain a transient consonant. Hard nearest-neighbor decisions in the first RVQ layer can then redirect subsequent residual quantizers toward a different representation of that transient.

The relevant phenomenon is lexical instability, measured by

\[
I_{\mathrm{word}}
=
P_x\left[
\min_\delta L(x,\delta)=0,\
\max_\delta L(x,\delta)=1
\right],
\]

where \(L\) indicates an incorrect reconstructed word.

**Preregistered predictions**

- At two RVQ layers, at least **10% of utterances** are correctly recognized at some offsets and incorrectly recognized at others.
- The instability is at least **twice** that of a continuous-latent, matched-distortion control.
- A sender-side alignment selector reduces word error by at least **15% relative**, after paying three alignment bits.
- The effect is concentrated in words distinguished by short consonantal events, with at least **1.5 times** the instability of matched vowel-dominated words.

## 3. Competing explanations

| H1 — RVQ decision-boundary amplification | H2 — Generic sampling and windowing |
|---|---|
| Early discrete quantizer decisions amplify otherwise small alignment changes. | Any strided filter bank, transform codec or recognition system would display comparable sensitivity. |
| Softening the relevant quantizer and controlling its downstream residuals should selectively reduce lexical instability. | Comparable improvements should follow conventional antialiasing or window alignment alone. |

## 4. Decisive discriminating intervention

Use identical clean utterances with a fixed-length padded buffer. Exclude boundary regions from the mechanistic analysis and verify that shifts by a complete codec hop preserve interior outputs up to numerical tolerance.

Run a crossed intervention.

| Encoder/quantizer condition | Purpose |
|---|---|
| Native hard RVQ | Measure baseline alignment sensitivity |
| Continuous latent plus matched correlated noise | Isolate the effect of discretization |
| Soft first-layer assignment | Test the first quantizer's contribution |
| Soft final-layer assignment | Matched alternative intervention |
| Antialiased downsampling plus hard RVQ | Test ordinary sampling explanations |
| Hard RVQ with counterfactually recomputed residuals | Measure downstream amplification |

The soft and continuous interventions are mechanistic diagnostics. They do not qualify as rate-matched codecs unless their representations are explicitly encoded.

Measure how often a first-layer code change precipitates additional code changes in the later layers and whether these changes predict word substitutions after controlling for latent perturbation magnitude.

### Deployable test

Construct an eight-offset sender that selects the alignment minimizing a frozen, label-free phonetic feature discrepancy between the original and locally reconstructed speech.

Transmit the selected offset using three bits.

For example, a 70-frame buffer with two 1,024-entry codebooks requires

\[
70\times2\times10+3=1,403\text{ bits}.
\]

Compare all systems within the same 1,408-bit envelope, including padding. Give competing encoders the same eight-candidate search allowance.

Include a random-offset selector, energy-based alignment, classical window optimization and a supervised task-aware selector.

**Evidence control.** Verify that shifts followed by inverse shifts produce identical clean-word evidence. Match pre-quantization phonetic log-odds across phase conditions for the mechanism test. Retain unmatched comparisons for the end-to-end communication effect.

**Compute control.** Eight encoder–decoder evaluations per candidate-search receiver. For continuous and soft interventions, execute matched network passes and report additional quantization cost.

## 5. Strongest baselines and kill criterion

**Classical**

- Opus and low-rate CELP-family speech compression at feasible matched operating points.
- MDCT codecs with optimized window placement.
- Antialiased polyphase filter banks with vector quantization.
- Classical source coding plus optimized FEC in a secondary packet-loss experiment.

**Neural**

- Pretrained DAC and EnCodec.
- A shift-augmented DAC trained with a matched optimization budget.
- Continuous-latent neural compression with entropy-coded quantization.
- Waveform MMSE plus calibrated stochastic residuals.
- Posterior-mean W2/rectified-flow waveform reconstruction, including phase-aligned transport controls.
- A semantic side-information codec transmitting a word hypothesis alongside compressed speech.

The last baseline is essential. A 35-word vocabulary makes direct label transmission extremely inexpensive. Require preservation of speaker identity and waveform naturalness alongside word accuracy for any claim of general audio compression improvement.

**Kill criterion**

Reject the RVQ-specific mechanism if continuous or classical matched-distortion controls reproduce at least **80% of the measured alignment instability**, or if first-layer intervention is indistinguishable from equally sized late-layer perturbations.

Reject the practical contribution if paid alignment selection fails to outperform equal-compute classical window selection or ordinary shift-augmented neural coding.

## 6. Dataset, independent unit and objective metric

**Dataset:** [Google Speech Commands v0.02 — official archive](https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz), with [dataset documentation](https://arxiv.org/abs/1804.03209).

Use the original spoken-word folders and speaker identifiers, retaining all 35 lexical classes.

- **Independent unit:** Speaker.
- **Primary metric:** Speaker-balanced exact-word error rate.
- **Mechanistic metric:** Within-utterance alignment-dependent correctness reversal.
- **Secondary metrics:** Phonetic confusion matrix, speaker-verification accuracy and blinded listening transcription.

Use speaker-disjoint splits. Verify the result with two independently trained word recognizers and human evaluation of paired reconstructions.

A subsequent external replication can use [LibriSpeech](https://www.openslr.org/12/) with reference transcripts to test open-vocabulary word errors.

**Scientific payoff:** Discovering whether an ordinarily arbitrary preprocessing choice controls the semantic reliability of a real neural tokenizer, and whether that reliability can be purchased with only a few explicitly counted bits.

---

# Proposal 3 — Can VAR preserve every token marginal and still break human pose?

## 1. Title and three-minute scientific question

**Spatial relation failures caused by factorized next-scale sampling in progressive VAR communication**

**Model family:** Pretrained FoundationVision VAR-d16 with a multiscale residual VQ tokenizer, adapted to conditional reconstruction.

Transmit the coarse visual tokens of a real photograph containing a person. The receiver generates the remaining scales.

Suppose the receiver assigns appropriately calibrated probabilities to the appearance of each wrist individually. Can its sampling procedure nevertheless reconstruct the wrong relationship between the two wrists?

For example, the source person's left wrist is above the right wrist, while the reconstruction reverses that relationship.

The central experimental question is whether **changing only the coupling between sampled token locations can recover verifiable spatial facts while preserving every location's empirical token distribution exactly**.

The [official VAR implementation](https://github.com/FoundationVision/VAR) provides the required next-scale architecture. [ARPC](https://github.com/Joanna-0421/ARPC) establishes progressive VAR compression as an existing direction. [Logit Refiner](https://arxiv.org/abs/2609.11804) specifically studies within-scale dependency modeling.

This proposal therefore targets a narrower unresolved question involving semantic communication errors under an exact marginal-preservation intervention.

## 2. Quantitative phenomenon, mechanism and prediction

Use the standard VAR scale sequence

\[
(1,2,3,4,5,6,8,10,13,16)
\]

and its 4,096-entry token vocabulary.

Transmit all scales through \(8\times8\), giving

\[
B
=
12(1+4+9+16+25+36+64)
=
1,860\text{ bits}.
\]

This corresponds to approximately 0.0284 bits per pixel for a \(256\times256\) image, before any additional framing.

Fine-tune the receiver on transmitted image prefixes without providing ground-truth class or pose information.

Select people with visible left and right wrists and a sufficiently large vertical separation.

Define the true spatial relation

\[
R(X)=
\mathbf 1[y_{\mathrm{left}}<y_{\mathrm{right}}],
\]

and define the reconstruction relation analogously.

**Proposed mechanism.** At the next generated scale, independently sampled spatial residuals are individually plausible but jointly inconsistent. The accumulated residual representation then propagates the inconsistency into finer geometry.

**Preregistered predictions**

- A learned, marginal-preserving coupling at the \(10\times10\) scale reduces wrist-order errors by at least **4 percentage points**.
- The improvement remains at least **3 percentage points** after matching individual-wrist localization accuracy.
- Performance improves more strongly for relations crossing the manipulated region boundary than for matched within-region relations.
- Randomly permuting the learned coupling destroys at least **75%** of the gain.

## 3. Competing explanations

| H1 — Missing joint spatial dependence | H2 — Insufficient individual evidence |
|---|---|
| The token marginals contain enough information, but independent sampling combines incompatible spatial configurations. | The transmitted prefix contains insufficient pose information, or the tokenizer has already lost it. |
| A receiver can restore some spatial relations by changing the joint coupling alone. | Any meaningful improvement requires changing token probabilities, transmitting more information or strengthening the decoder. |

## 4. Decisive discriminating intervention

This proposal has the cleanest information-preserving intervention of the three.

For each received prefix \(Y\), sample \(M=32\) candidate token maps at the first untransmitted scale.

Split each map into two spatial regions using a predetermined partition.

\[
Z_i=(A_i,B_i),\qquad i=1,\ldots,M.
\]

Construct alternative maps through a permutation

\[
Z'_i=(A_i,B_{\pi(i)}).
\]

Choose \(\pi\) using a learned joint compatibility score trained exclusively on real training-image token maps.

The crucial identity is

\[
\forall j,k:\quad
\sum_i\mathbf 1[Z_{ij}=k]
=
\sum_i\mathbf 1[Z'_{ij}=k].
\]

Every token identity at every spatial position occurs exactly as often before and after intervention. The entire empirical distribution inside each unmodified region is also preserved.

Only cross-region dependence changes.

Run five experimental arms.

| Arm | Pairing rule |
|---|---|
| Native | Original independently sampled maps |
| Random permutation | Dependence-free permutation control |
| Classical coupling | Gaussian-copula or empirical covariance matching |
| Logistic compatibility | Pairing optimized using simple boundary and pose-proxy features |
| Learned joint coupling | Conditional neural compatibility trained on real token configurations |

Use minimum-cost assignment to construct the couplings. Continue the remaining \(13\times13\) and \(16\times16\) scales with paired random streams.

An additional diagnostic decodes the \(10\times10\) cumulative representation directly, excluding later-scale differences.

The receiver never sees test-image keypoints. Use fixed spatial partitions or partitions predicted solely from the received prefix.

**Evidence control.** The received prefix is identical, and the complete empirical token marginals at the manipulated scale are exactly equal. Verify individual-wrist log-odds independently before drawing conclusions about joint geometry.

**Compute control.** All arms receive 32 candidate maps, identical finer-scale evaluations and matched assignment-network computation. Average performance over the resulting samples without selecting the reconstruction closest to the ground truth.

## 5. Strongest baselines and kill criterion

**Classical**

- JPEG XL and JPEG 2000 progressive transmission, with optimized rate allocation.
- Multiscale wavelet reconstruction with classical spatial priors.
- Gaussian smoothing, MBO threshold dynamics and explicit skeletal consistency projection.
- Gaussian copula, pairwise Markov random field and logistic compatibility matching.
- Block coding across multiple images with the same aggregate payload.

**Neural**

- Standard VAR ancestral sampling.
- VAR with temperature and guidance calibration.
- Within-scale autoregressive refinement, including a Logit Refiner-style implementation.
- Masked-token joint completion.
- A pose-conditioned decoder using only pose estimates inferred from the transmitted prefix.
- MMSE, calibrated stochastic MMSE and posterior-mean W2/PMRF receivers.
- A task-aware alternative spending part of the payload on compressed pose coordinates predicted at the sender.

Include a full-token tokenizer reconstruction to measure how much spatial information the tokenizer itself destroys.

**Kill criterion**

Reject H1 if the marginal-preserving learned coupling improves wrist-order accuracy by less than **2 percentage points**, or if its gain disappears after matching individual-wrist localization evidence.

Reject the claim of a distinct deep generative mechanism if classical covariance or logistic compatibility explains at least **90%** of the improvement.

Reject the receiver-design contribution if equal-rate direct pose transmission or existing joint neural refinement dominates the proposed method on the matched reconstruction frontier.

## 6. Dataset, independent unit and objective metric

**Dataset:** [MS COCO 2017 — official keypoint annotations](https://cocodataset.org/#keypoints-2017), available from the [official download page](https://cocodataset.org/#download).

Use the official training data for adaptation and an untouched validation partition for confirmation.

- **Independent unit:** Original photograph, clustering all people within the same photograph.
- **Primary metric:** Correct left-versus-right wrist vertical ordering.
- **Secondary metrics:** Elbow ordering, wrist-to-shoulder relations, joint PCK and normalized coordinate error.
- **Verification:** Independent pose estimators followed by blinded manual landmark annotation of a stratified sample.

Require ground-truth wrist separation above 10% of person-box height to avoid ambiguous near-ties. Count missing or unrecognizable reconstructed wrists as failures rather than excluding them.

**Scientific payoff:** A direct experiment separating the quality of individual neural token predictions from the quality of their joint spatial organization under a real communication budget.

---

# Panel assessment

| Criterion | P1 — Diffusion copying | P2 — DAC alignment | P3 — VAR geometry |
|---|---|---|---|
| Mechanistic specificity | High | High | Very high |
| Ground-truth quality | Very high | Very high | High |
| Intervention cleanliness | High | High | Very high |
| Computational feasibility | Moderate | High | Moderate |
| Risk of classical explanation | Moderate | High | Moderate |
| Prior-work overlap | Moderate | Moderate | High |
| Recommended priority | 2 | 3 | **1** |

## Recommendation

**Prioritize Proposal 3 for the main scientific investigation.** Its exact marginal-preserving permutation provides unusually strong experimental identification. Its novelty depends on establishing a semantic communication effect beyond existing within-scale dependency modeling.

**Run Proposal 2 first as a feasibility experiment.** A pretrained codec, public audio recordings and deterministic alignment sweeps permit an inexpensive initial falsification.

**Retain Proposal 1 as the strongest diffusion-specific direction.** The identity transplantation experiment offers a particularly interpretable result if the proposed mechanism survives its controls.

Across all three proposals, a mechanistic discovery and an improved communication system are separate research outcomes. A real neural failure mechanism can survive causal testing even when optimal transport, conventional coding or explicit semantic side information delivers a better practical receiver.