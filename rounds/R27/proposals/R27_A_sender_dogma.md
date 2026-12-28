# R27-A — Sender-Side Dogma Refutation

Four falsifiable counterexample proposals using public pretrained models and real datasets. These are **prospective experiments**, with no assumed checkpoints, local data, or empirical results. The cited literature establishes model properties and experimental feasibility.

The common principle is to hold the receiver and communication budget fixed while improving a conventional sender-side objective. A successful counterexample requires statistically significant degradation of the actual downstream task.

| ID | Sender-side dogma | Proposed reversal | Fixed budget |
|---|---|---|---|
| R27-A1 | Better RVQ optimization improves communication | Lower latent distortion worsens transcription | 1.5 kbps |
| R27-A2 | Task-gradient magnitude identifies valuable packets | Gradient-prioritized transmission loses to random sampling | 49 packets/image |
| R27-A3 | More accurate geometry improves generative reconstruction | Better depth estimation destroys semantic fidelity | 32,768 bits/image |
| R27-A4 | Additional truthful information improves retrieval | A verified additional fact increases retrieval errors | 514 bits/query |

---

## R27-A1 — The better quantizer produces worse speech recognition

**1. Common dogma & counterexample**

Given fixed pretrained RVQ codebooks, searching harder for the minimum-distortion codeword combination should improve downstream performance.

Use [EnCodec 24 kHz](https://github.com/facebookresearch/encodec) at **1.5 kbps**, with two 1,024-entry codebooks and 75 frames/s.

- **Sender A:** Native sequential greedy RVQ.
- **Sender B:** Joint exhaustive search over both codebooks, minimizing squared latent reconstruction error.
- **Receiver:** Identical frozen EnCodec decoder followed by frozen [Wav2Vec2-Large](https://huggingface.co/facebook/wav2vec2-large-960h-lv60).

For every frame, Sender B has a mathematical guarantee of equal or lower latent distortion because the greedy solution belongs to its search space.

**Predicted anomaly:** Joint search systematically increases word error rate (WER), particularly on acoustically difficult utterances, despite strictly reducing aggregate latent distortion.

**2. Competing explanations**

- **H1 — Learned codeword compatibility.** The decoder has adapted to the distribution of combinations produced by sequential residual quantization. Joint search selects unusual combinations that reconstruct latent vectors accurately but produce unreliable acoustic details.
- **H2 — Temporal instability.** Independent framewise optimization introduces rapid changes in quantization error that corrupt phonetic transitions. Codeword rarity itself is incidental.

**3. Decisive discriminating intervention**

Construct two alternative sender searches using the same candidate codeword pairs.

- Penalize low-probability codeword combinations using a conditional frequency model estimated from training speech.
- Penalize temporal variation of the latent quantization residual.

Match the resulting methods on aggregate latent distortion and measure both combination rarity and temporal variation.

Recovery under the first intervention supports H1. Recovery under the second supports H2. Confirm that the result transfers to an independently pretrained recognizer.

**4. Cheapest lethal baseline**

Introduce a small prior penalty into joint search:

\[
J(i,j)=\|z-e_i-e_j\|^2-\lambda\log \hat p(j\mid i).
\]

If a single validation-tuned coefficient preserves the distortion advantage and eliminates the WER penalty, the effect reduces to ordinary distribution-aware quantization.

**5. Public data & evaluation**

- **Data:** [LibriTTS](https://openslr.org/60/) test-clean and test-other, providing native 24 kHz speech.
- **Primary:** WER with fixed transcription normalization.
- **Secondary:** Character error rate, latent MSE, acoustic reconstruction quality, conditional codeword surprisal.
- **Independent units:** Speakers, using paired speaker-cluster bootstrap.

**Research value:** Exceptionally clean because the conventional sender objective is guaranteed to improve without changing the bitstream format.

---

## R27-A2 — The most task-sensitive patches are the wrong packets to send

**1. Common dogma & counterexample**

Under severe bandwidth constraints, send the patches to which the downstream classifier is most sensitive.

Use a pretrained [MAE ViT-L/16](https://github.com/facebookresearch/mae) with a frozen species-classification head fitted on training data. The sender has a copy of the receiver and computes the clean-image predicted-class margin gradient.

For a \(224\times224\) image containing 196 patches, transmit exactly **49 visible patches**.

- RGB patch payload: \(16\times16\times3\times8=6,144\) bits.
- Position: 8 bits.
- Total: **301,448 bits/image**, including positions.

Compare top-49 gradient magnitude, uniform random selection, and spatially stratified random selection. The receiver processes only transmitted patch tokens with their original positions.

**Predicted anomaly:** Top-gradient transmission produces lower species-classification accuracy than uniform random transmission, even though it retains substantially more clean-image gradient mass.

**2. Competing explanations**

- **H1 — Redundant semantic evidence.** High-gradient patches repeatedly describe the same discriminative bird part. The sender discards complementary evidence needed to distinguish similar species.
- **H2 — Mask-distribution mismatch.** MAE was pretrained with random masking. Concentrated deterministic masks harm the encoder independently of the information they contain.

**3. Decisive discriminating intervention**

Cross two experimental factors.

- **Selection:** Gradient-ranked versus random patches, matched for spatial occupancy and pairwise patch-distance distribution.
- **Receiver adaptation:** Classification heads fitted under random masks versus a balanced mixture of random and gradient masks.

Additionally, compare ordinary gradient ranking with selection that recomputes marginal task sensitivity after each selected group.

H1 predicts recovery from complementary selection and increased coverage of distinct annotated bird parts. H2 predicts recovery primarily from mask-distribution adaptation.

**4. Cheapest lethal baseline**

Apply spatial nonmaximum suppression before selecting the top-gradient patches, or select the highest-gradient patch from each \(2\times2\) patch block.

If this eliminates the reversal, the contribution reduces to a spatial redundancy correction.

**5. Public data & evaluation**

- **Data:** [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), with species labels and annotated anatomical parts.
- **Primary:** Macro-averaged species top-1 accuracy.
- **Secondary:** Distinct visible-part coverage, retained gradient mass, accuracy on visually similar species.
- **Independent units:** Original images, with species-clustered sensitivity analysis. Average random-mask repetitions within each image.

**Research value:** Directly challenges gradient-based semantic importance allocation while providing anatomical evidence for the mechanism.

---

## R27-A3 — A more accurate depth encoder makes a generative receiver less faithful

**1. Common dogma & counterexample**

Replacing a weak semantic feature extractor with a more accurate foundation model should improve a generative communication system at unchanged rate.

Transmit a uniformly quantized \(64\times64\), 8-bit inverse-depth map, totaling **32,768 bits/image**. Use identical resizing, depth polarity, robust normalization, and quantization.

Compare three senders:

- **A:** MiDaS depth prediction.
- **B:** [Depth Anything V2-Large](https://github.com/DepthAnything/Depth-Anything-V2).
- **C:** Registered sensor depth, serving as a diagnostic reference.

Use frozen Stable Diffusion 1.5 with [ControlNet-Depth](https://huggingface.co/lllyasviel/sd-controlnet-depth), whose documented training conditions were generated using MiDaS. Use an identical, fixed generic indoor-scene prompt and paired diffusion seeds.

**Predicted anomaly:** Sender B achieves lower transmitted-depth error than A but produces reconstructions with worse object-instance retention and spatial layout. Sensor depth may exhibit the same reversal.

**2. Competing explanations**

- **H1 — Encoder-specific semantic leakage.** MiDaS systematically introduces appearance-dependent structures into estimated depth. The generative receiver has learned to exploit those structures as semantic cues.
- **H2 — Ordinary conditioning mismatch.** Differences in contrast, depth histograms, boundary sharpness, or quantization cause the degradation.

**3. Decisive discriminating intervention**

First match depth histograms, spatial frequency spectra, and edge-strength distributions using calibration scenes.

Then isolate the aligned MiDaS prediction residual relative to sensor depth and compare three equal-rate conditions:

- Accurate depth plus the original spatially aligned MiDaS residual.
- Accurate depth plus a phase-randomized residual with matched spectral energy.
- Accurate depth plus a residual from another matched indoor scene.

Requantize every condition and verify geometric error again.

H1 predicts selective semantic recovery from the aligned residual. H2 predicts recovery from generic distribution correction or matched residual statistics.

**4. Cheapest lethal baseline**

Perform robust inverse-depth normalization, histogram matching to MiDaS, and a validation-tuned ControlNet conditioning scale.

If these inexpensive adjustments eliminate the reversal, reject the stronger semantic-leakage explanation.

**5. Public data & evaluation**

- **Data:** [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), containing aligned RGB, sensor depth, semantic labels, and instance annotations across 464 scenes.
- **Sender-side prerequisite:** Improved affine-aligned inverse-depth error on valid raw sensor pixels after transmission.
- **Primary:** Source-object instance retention with correct class and spatial overlap, verified through blinded human annotation on a prespecified subset.
- **Secondary:** Semantic mIoU, object-count error, relative object-position accuracy.
- **Independent units:** Physical scenes. Average diffusion seeds within scenes.

**Research value:** Potentially exposes a fundamental limitation of modular generative semantic communication, where an encoder's systematic prediction errors become useful components of the learned communication interface.

---

## R27-A4 — One additional truthful semantic bit makes retrieval worse

**1. Common dogma & counterexample**

Once a useful semantic description has been transmitted, spending spare capacity on an additional verified fact should improve or preserve retrieval performance.

Use a frozen [OpenAI CLIP ViT-L/14](https://github.com/openai/CLIP) retrieval receiver. Establish a shared, predetermined object category for each retrieval task.

Transmit:

- 32 fixed-width 16-bit caption-token slots.
- One refinement-validity bit.
- One object-presence bit.

Total budget: **514 bits/query**.

Sender A transmits the base description with refinement disabled. Sender B preserves the entire base description and adds a verified presence or absence fact. The receiver renders the refinement through a fixed natural-language template.

Example:

- Base: “A person sitting at a dining table.”
- Refined: “A person sitting at a dining table without a laptop.”

Construct galleries containing matched scenes with and without the specified object.

**Predicted anomaly:** Verified absence refinements increase retrieval of images containing the explicitly excluded object. The effect should become stronger when many gallery distractors contain that object.

This extends the documented negation difficulty in [NegBench](https://negbench.github.io/) into a controlled sender-side bit-allocation experiment.

**2. Competing explanations**

- **H1 — Lexical attraction.** Mentioning an object activates its visual concept more strongly than the negation operator suppresses it.
- **H2 — Generic caption dilution.** Appending any clause weakens the original semantic representation through length, attention redistribution, or prompt-template effects.

**3. Decisive discriminating intervention**

Use matched refinements with the same object noun:

- Affirmative presence.
- Truthful absence.
- Length-matched neutral continuation.
- A logically equivalent alternative absence template.

Measure changes in retrieval scores separately for object-present and object-absent distractors. Independently vary the prevalence of object-present distractors while preserving gallery size.

H1 predicts attraction specifically toward images containing the named object, even under negation. H2 predicts broader degradation without that directional specificity.

**4. Cheapest lethal baseline**

Decode the refinement through signed similarity composition:

\[
s(I)=s_{\mathrm{base}}(I)-\lambda s_{\mathrm{object}}(I)
\]

for absence, with addition for presence.

If this one-line receiver adjustment restores monotonic improvement, the anomaly is attributable to the natural-language interface. A sender-only alternative is to suppress negative refinements.

**5. Public data & evaluation**

- **Data:** [MS COCO](https://cocodataset.org/) and NegBench, with manually verified absences to avoid treating missing annotations as true negatives.
- **Primary:** Recall@1 and Recall@5 against the complete intended query semantics.
- **Secondary:** Excluded-object intrusion rate, positive-negative ranking margin, refinement gain per bit.
- **Independent units:** Source queries grouped by original image, with object-category-clustered uncertainty estimates.

**Research value:** The refined message strictly contains the base message and an additional truthful fact. There is no payload displacement explanation.

---

## Recommended prioritization

| Rank | Candidate | Experimental cost | Main advantage | Principal rejection risk |
|---|---|---|---|---|
| 1 | **A1 — RVQ** | Low–medium | Guaranteed sender-objective improvement | Joint search may improve WER too |
| 2 | **A3 — Depth** | Medium–high | Strong generative communication implications | Simple calibration may eliminate effect |
| 3 | **A2 — Gradient** | Low–medium | Direct relevance to semantic packet allocation | Spatial suppression may suffice |
| 4 | **A4 — Truthful bit** | Very low | Strict information inclusion | Existing negation literature limits novelty |

### Common acceptance criterion

Promote a candidate to a genuine counterexample only when all four conditions hold.

1. The conventional sender objective demonstrably improves.
2. The actual transmitted budget and receiver configuration remain identical.
3. The downstream degradation survives paired uncertainty analysis on independent test units.
4. The proposed mechanism survives its cheapest lethal baseline.

**My recommendation is R27-A1 for the first experiment and R27-A3 for the highest-upside research direction.** A4 is the fastest preliminary demonstration. None of these proposals implies that additional information harms an optimal receiver. They investigate failure of monotonicity in practical pretrained neural communication systems with fixed decoding interfaces.