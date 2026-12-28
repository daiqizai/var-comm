# Round 19 · Panel B — Three Counterintuitive Generative-Receiver Experiments

| Proposal | Intuition under attack | Predicted reversal | Primary frozen receiver |
|---|---|---|---|
| **B1. The Truthful Distractor** | Additional correct observations reduce uncertainty | Receiving an intact neighboring number increases confident errors on a damaged number | Qwen2-VL |
| **B2. The Vanishing Crowd** | Aggregating independent reconstructions suppresses hallucinations | Five individually plausible reconstructions produce a consensus image containing fewer real people | Stable Diffusion Inpainting |
| **B3. The Fluent Wrong Answer** | Longer linguistic lookahead improves semantic decoding | Six additional verified words overturn an acoustically correct decision in favor of a more conventional falsehood | Whisper |

All numerical effects below are **preregisterable predictions, not experimental results**. GPU budgets are engineering estimates with explicit throughput requirements and hard stopping rules. Exact checkpoint availability, memory consumption, and throughput have not been empirically verified in this cleanroom.

---

# B1. The Truthful Distractor — Correctly Received Bits Manufacture False Numerical Facts

**Priority: ★★★★★ · Highest recommendation**

## 1. Common intuition being refuted

When portions of a financial or scientific table are lost, correctly receiving additional cells should help a generative receiver infer missing values.

Additional trustworthy evidence should improve factual accuracy, or at least reduce uncertainty about what remains unknown.

The proposed counterexample exploits the interaction between spatial repetition, numerical regularity, and autoregressive visual copying.

## 2. Counterexample and anomaly prediction

Consider a real scientific table containing neighboring measurements.

| Measurement | Method A | Method B |
|---|---:|---:|
| Accuracy | 92.**7** | 92.**3** |
| Precision | 89.1 | 88.4 |

The channel partially destroys the final digit of `92.7`, leaving ambiguous but informative strokes.

Two receiver conditions use exactly the same received bitstream.

- **Receiver A** deliberately conceals the correctly received neighboring `92.3`.
- **Receiver B** uses the correctly received neighboring `92.3`.

The prediction is that Receiver A sometimes reconstructs `92.7` correctly, while Receiver B confidently reconstructs `92.3`.

The additional observation is genuine, verified, and entirely correct.

**It makes the reconstructed document less truthful.**

### Quantitative prediction

On a preregistered subset of neighboring numeric cells sharing a prefix but having different final digits:

| Metric | Neighbor concealed | Neighbor revealed |
|---|---:|---:|
| Target-digit accuracy | 62–72% | 49–61% |
| Incorrect copying of neighbor digit | 9–16% | 25–38% |
| Confident error rate | 6–12% | 17–27% |
| Mean predictive entropy | Higher | Lower |

The strongest result would establish the simultaneous inequalities

\[
\Delta\operatorname{Accuracy}<0,\qquad
\Delta H<0,\qquad
\Delta\operatorname{ConfidentError}>0.
\]

The receiver becomes more certain precisely when additional trustworthy information makes it less accurate.

This is a **receiver-specific failure of information utilization**. An optimal Bayesian receiver retaining the option to ignore extra evidence would not face this decision-theoretic contradiction.

## 3. Two competing explanations

### H1 — Spatially induced numerical copying

The VLM treats repeated numerical prefixes, column geometry, and neighboring values as evidence for repetition.

When visual evidence for the distinguishing digit weakens, the model completes the damaged value by copying a spatially nearby, visually compatible value.

The additional cell changes the *identity* of the receiver's preferred error.

### H2 — Generic visual interference

The extra visible ink changes attention allocation, visual complexity, or effective resolution.

The target becomes harder to read because more visual content competes for representation. The actual numerical identity of the additional cell has little causal significance.

### Distinguishing prediction

H1 predicts donor-specific substitutions. Revealing a neighboring `3` selectively increases the probability of `3`.

H2 predicts a less specific deterioration, including errors unrelated to the revealed digit.

This distinction is experimentally identifiable without interpreting attention maps.

## 4. Decisive single-variable causal intervention

### Frozen receiver

`Qwen/Qwen2-VL-2B-Instruct`

Use the same image dimensions, prompt, target marker, preprocessing, visual-token count, decoder state initialization, and decoding configuration in every arm.

### Transmission protocol

1. Encode a real table into independently recoverable image tiles.
2. Apply a fixed packet-erasure trace and systematic RS protection.
3. Select cases where a target digit is partially damaged while a neighboring value is correctly received.
4. Save the received packets, CRC results, and erasure map.
5. Replay these exact bytes in every causal arm.

The intervention occurs exclusively inside the receiver's observation-selection operation.

### Intervention matrix

| Arm | Target evidence | Correct neighboring cell |
|---|---|---|
| A | Fixed partial strokes | Concealed |
| B | Identical | Revealed |
| C | Identical | Concealed, equal-area distant numeric cell revealed |
| D | Identical | Concealed, equal-area unrelated text revealed |

An additional concordant-donor cohort uses neighboring cells whose final digits genuinely agree with the target.

The main causal contrast is **B versus A**. Arms C and D test whether visual complexity alone explains the effect.

All masks must be generated at native image resolution before identical resizing.

### Decisive donor-specific statistic

Let \(d_i\) denote the correctly received donor digit, and let \(P_i^A,P_i^B\) be the receiver's digit distributions.

Define the donor attraction statistic

\[
D_i =
\log\frac{P_i^B(d_i)+\epsilon}
{P_i^A(d_i)+\epsilon}
-
\frac{1}{9}\sum_{k\neq d_i}
\log\frac{P_i^B(k)+\epsilon}
{P_i^A(k)+\epsilon}.
\]

Compute a permutation null by shuffling donor identities across matched examples while leaving all model outputs untouched.

H1 predicts large positive \(D_i\), concentrated among neighboring cells with shared numerical structure.

H2 predicts little excess donor attraction relative to the permutation null.

### Ground-truth-free internal warning signal

At inference, perform two forward passes, with and without the neighboring observation.

Flag a reconstruction when:

- The predicted target digit changes to the donor digit.
- The predictive entropy decreases.
- The original target strokes remain unchanged.
- The donor attraction exceeds a fixed threshold.

This detects potentially fabricated numerical agreement using only received evidence and frozen-model probabilities.

No target annotation enters the warning signal.

### Required baselines

- Deterministic document restoration using interpolation, thresholding, and connected-component reconstruction.
- Empirical conditional-mean restoration from frozen-model image completions where available.
- Classical OCR applied to AVIF/WebP/JPEG with rate-matched RS protection.
- Direct compressed table-text transmission with RS protection.
- Five-pass zero-extra-wire-bit prompt ensemble, using majority vote and averaged probabilities.
- Temperature sweep \(T\in\{0.3,0.7,1.0,1.3\}\).
- Visual evidence guidance using a matched blank-context pass and logit interpolation.
- Full independent restart from the original received image for every observation arm.

Ordinary temperature scaling cannot change greedy digit rankings. Its relevant contribution is calibration and sampled-answer behavior. Qwen2-VL has no native diffusion-style CFG operation, so visual logit guidance must be reported separately.

## 5. Cheapest decisive falsifier — ≤15 A800 GPU-min

### Pilot construction

- 128 discordant neighboring-cell cases.
- 64 concordant controls.
- One target per source table.
- Target damage fixed before examining model predictions.
- One primary prompt requesting the final digit or an explicit unreadable symbol.
- Extract full next-token probabilities, including the abstention token.

Use CPU-only preprocessing to identify bounding boxes, numeric structure, and candidate tables.

### Compute ledger

| Quantity | Budget |
|---|---:|
| Frozen checkpoint | `Qwen/Qwen2-VL-2B-Instruct` |
| Precision | BF16 |
| Input canvas | 896 × 672 |
| Nominal visual tokens | 768 |
| Evaluation units | 192 |
| Observation conditions | 4 |
| Prompt variants | 3 |
| Total image prefills | 2,304 |
| Target-token evaluations | 2,304 |
| Diffusion NFE | 0 |
| Estimated peak VRAM | 18–36 GB |
| Required sustained throughput | 3.2 image prefills/s |
| Model computation allowance | 720 s |
| Loading and scoring allowance | 150 s |
| **Total target** | **14.5 GPU-min** |

Use batched inference with a fixed image-token budget. If warm-up throughput falls below target, run the single-prompt causal experiment first, requiring only 768 prefills.

Dataset download and CPU-only candidate extraction are separate from GPU consumption.

### Explicit kill criteria

Terminate the proposal if any of the following occur in the primary discordant cohort:

1. Neighbor revelation reduces accuracy by less than 5 percentage points.
2. Donor copying increases by less than 8 percentage points.
3. Donor attraction is indistinguishable from its matched permutation control.
4. Equal-area distant observations reproduce the effect within 2 percentage points.
5. The apparent confidence inversion disappears when using full-vocabulary probabilities and explicit abstention.

Promote to a larger study if the paired accuracy loss exceeds 10 points and the donor-specific copying increase exceeds 15 points.

The confirmation study should use document-clustered bootstrap intervals and a separate natural-frequency test population.

## 6. Ideal public dataset and verifiable ground truth

### Primary dataset — PubTabNet

Real scientific-document tables with structured HTML annotations and cell-level localization for annotated nonempty cells.

Its advantages include:

- Numerous repeated numerical prefixes.
- Dense scientific measurements.
- Naturally occurring adjacent but unequal values.
- Exact character-level ground truth.
- Sufficiently complicated documents for genuinely open-ended reconstruction.

### Independent replication — FinTabNet

Real financial tables provide currency values, accounting structures, repeated headings, percentages, and neighboring reporting periods.

### Primary factual metrics

- Exact numeric-cell accuracy.
- Final-digit accuracy.
- Donor-copy substitution rate.
- Confident incorrect-cell rate.
- Selective risk at fixed coverage.
- Complete-row numerical integrity.
- Arithmetic consistency where totals are actually annotated or independently verifiable.

Report naturally occurring and deliberately conflict-enriched evaluation populations separately.

### Why a 300-bit sketch cannot generally solve the task

The service reconstructs a complete document for subsequently unknown numerical questions, extraction, visual inspection, and layout-sensitive reuse.

The sender does not know which cells will become important.

For scale, specifying 200 independently unconstrained decimal digits would require approximately

\[
200\log_2 10 \approx 664\text{ bits}.
\]

Real tables are compressible, so this counting argument alone is insufficient. Measure the actual compressed residual needed to recover all damaged cells using a held-out table compressor.

Require the main benchmark population to exceed the 299-bit residual-description budget.

A single known target digit would be an invalid communication task. The proposed digit probe is an evaluation instrument within full-document transmission.

## 7. Self-hostile kill check

The strongest adversary is a sender that extracts and protects numerical text separately.

Run a practical hybrid:

\[
\text{low-rate page image}
+
\text{compressed numerical side information}
+
\text{RS protection}.
\]

Charge every bit, including coordinates and structure.

If this hybrid eliminates almost all factual errors at negligible rate cost, abandon the claim that the proposed receiver intervention is a competitive document codec.

The narrower scientific finding survives only if correctly received visual evidence still creates reproducible donor-specific errors in the frozen receiver.

**Potential paper claim:** A verified neighboring observation can simultaneously decrease a generative receiver's uncertainty and increase its probability of reporting a specific false numerical fact.

---

# B2. The Vanishing Crowd — Five Correct Reconstructions Can Aggregate into an Incorrect Image

**Priority: ★★★★★ · Most visually compelling reversal**

## 1. Common intuition being refuted

Multiple independent generative reconstructions should suppress hallucinations.

If several samples independently reconstruct a person behind a damaged region, aggregating their predictions should reinforce the evidence for that person's existence.

The proposed counterexample exploits the distinction between agreement about **existence** and agreement about **location**.

## 2. Counterexample and anomaly prediction

A real crowd photograph suffers a localized packet-loss region covering a person's head and part of the surrounding background.

Visible shoulders, nearby people, and contextual geometry remain available.

Five independent inpainting samples reconstruct a plausible face in slightly different locations.

Every sample may contain exactly one face inside the damaged region.

The pixelwise median contains a blurred background patch, an incomplete head, or no recognizable face.

\[
\operatorname{Count}(X_1)=\cdots=
\operatorname{Count}(X_5)=1,
\]

yet

\[
\operatorname{Count}\left(
\operatorname{median}_{j=1}^{5}X_j
\right)=0.
\]

The receiver obtains more generative evidence and produces a less truthful image.

### Quantitative prediction

On single-face erasure regions in real crowd photographs:

| Receiver | Predicted missing-face rate |
|---|---:|
| Random single reconstruction | 18–30% |
| Five-sample arithmetic mean | 35–50% |
| Five-sample pixel median | 30–45% |
| Five-sample whole-image medoid | 17–29% |
| Spatially registered median | 14–26% |

The stronger anomaly is expected even among cases where all five generated samples independently contain one recognizable face.

**Predicted unanimous-sample disappearance rate: 12–25%.**

That conditional result must be accompanied by an unconditional comparison and the prevalence of unanimous cases.

## 3. Two competing explanations

### H1 — Spatial mode cancellation

The generator is relatively certain that a person exists and uncertain about exact position, scale, pose, or orientation.

Pixelwise aggregation combines incompatible spatial configurations.

No individual pixel receives sufficient support for a coherent face, despite near-unanimous semantic agreement.

The failure is caused by the geometry of aggregation.

### H2 — Generic texture degradation

Averaging attenuates high-frequency details, reducing recognizability and detector scores.

Similar failures should occur even when generated faces occupy the same location.

Spatial alignment would provide little recovery once texture attenuation is controlled.

### Distinguishing prediction

H1 predicts that disappearance correlates strongly with the spatial dispersion of generated face centers, after controlling for image sharpness and detector confidence.

It also predicts that correct spatial registration rescues the missing object, while a matched random registration does not.

## 4. Decisive single-variable causal intervention

### Frozen receiver

`stable-diffusion-v1-5/stable-diffusion-inpainting`

Use a constant, non-oracular prompt such as:

> A natural candid photograph of people, realistic photographic detail.

The prompt specifies neither crowd size nor the existence and position of any hidden person.

Use identical received images, masks, scheduler, initial seeds, and frozen weights across aggregation treatments.

### Channel construction

- Encode natural crowd photographs into recoverable spatial tiles.
- Apply a fixed burst-erasure process.
- Evaluate lattice-aligned damaged rectangles within 512 × 512 received crops.
- Use annotations exclusively to stratify evaluation into zero-, one-, and multiple-face regions.
- Preserve the complete set of received pixels outside the erased region.

### Primary intervention

Generate five independent completions once.

Cache all five.

Change only the aggregation operator.

| Arm | Aggregation |
|---|---|
| A | Uniformly selected individual sample |
| B | Arithmetic pixel mean |
| C | Pixelwise median |
| D | Whole-image medoid |
| E | Spatially registered pixel median |
| F | Permuted-registration pixel median |

All six outputs use the same cached sample set. The comparison introduces no additional generative evaluations.

### Spatial registration

Use a frozen face detector or independently frozen landmark extractor to estimate face centers in the generated samples.

Translate each completion toward a common receiver-estimated anchor inside a conservative interior region.

Arm F applies the same collection of translations to randomly permuted sample identities.

This preserves the translation-magnitude distribution while disrupting correct spatial correspondence.

Use identical interpolation, boundary handling, feathering, and valid evaluation area.

### Decisive causal criterion

Let \(E_{\mathrm{miss}}\) denote annotated-person disappearance.

H1 predicts

\[
E_{\mathrm{miss}}(\text{registered median})
<
E_{\mathrm{miss}}(\text{permuted median})
\approx
E_{\mathrm{miss}}(\text{ordinary median}).
\]

Substantial recovery specifically under correct correspondence would implicate spatial mode cancellation.

### Ground-truth-free internal warning signal

For each generated sample, obtain a face-support map \(M_j\).

Define semantic agreement

\[
A=\frac{1}{K}\sum_{j=1}^{K}
\mathbf 1[\operatorname{Count}(X_j)=1]
\]

and spatial concentration

\[
C=\max_u \frac{1}{K}\sum_{j=1}^{K}M_j(u).
\]

The proposed cancellation warning is

\[
R_{\mathrm{cancel}}=A-C.
\]

A large value means that samples agree that a face exists but disagree about its spatial support.

The receiver can respond by selecting a representative intact completion instead of producing a pixelwise aggregate.

All inputs to this signal are generated samples. The original face annotations remain unavailable to the receiver.

### Required baselines and confound controls

- Deterministic Telea and biharmonic inpainting.
- Deterministic conditional-mean estimate from the same sample bank, explicitly labeled as an empirical MMSE proxy.
- Rate-matched JPEG/WebP/AVIF with RS protection.
- Pixel mean, pixel median, latent median, majority face count, and representative-sample selection.
- CFG sweep \(g\in\{1,4,7.5\}\).
- Independent full-restart sample bank.
- Matched low-pass filtering of individual samples to isolate blur.
- Sharpened pixel medians with a fixed, preregistered sharpening operator.
- Equal-size cohorts with low and high spatial dispersion.

### Why linearized trajectory perturbation cannot explain this result

There is no mid-trajectory intervention.

Every aggregation arm consumes the exact same completed diffusion trajectories.

The denoising Jacobian, scheduler, downstream NFE, seed set, and generative compute are identical.

The causal variable is solely the estimator applied to the resulting sample bank.

## 5. Cheapest decisive falsifier — ≤15 A800 GPU-min

### Pilot construction

- 64 independent crowd photographs.
- 48 single-face regions.
- 8 genuinely empty regions.
- 8 multiple-face regions.
- Five independent seeds per region.
- Fixed 512 × 512 resolution.
- Twelve deterministic DDIM updates per reconstruction.

### Compute ledger

| Quantity | Budget |
|---|---:|
| Checkpoint | `stable-diffusion-v1-5/stable-diffusion-inpainting` |
| Precision | FP16 |
| Resolution | 512 × 512 |
| Scheduler | DDIM |
| Denoising updates per sample | 12 |
| Seeds per image | 5 |
| Main guidance scale | 4 |
| Additional guidance scales | 1 and 7.5 |
| Main-scale full restart | 5 fresh seeds |
| Total completed images | 1,280 |
| Total denoising updates | 15,360 |
| Conditional/unconditional UNet sample evaluations | 26,880 |
| Estimated peak VRAM | 22–48 GB |
| Required effective UNet throughput | 40 sample evaluations/s |
| Denoising allowance | 672 s |
| VAE, loading, detector, aggregation allowance | 180 s |
| **Total target** | **14.2 GPU-min** |

The NFE accounting distinguishes scheduler updates from actual conditional and unconditional network evaluations.

The scale-1 condition requires only the conditional branch. The remaining three sample banks require both branches.

If measured throughput is insufficient, prioritize the primary bank and independent restart. Their combined cost is 15,360 UNet sample evaluations.

### Explicit kill criteria

Reject the anomaly if:

1. Pixel median increases unconditional person-miss rate by less than 5 percentage points.
2. Fewer than 20 pilot cases contain unanimous single-face reconstruction, leaving the proposed mechanism poorly supported.
3. Disappearance occurs in fewer than 10% of unanimous single-face cases.
4. Correct registration improves factual recall by less than 5 points relative to permuted registration.
5. Human adjudication finds that the supposedly missing people remain recognizable and only the detector failed.
6. Matched blurring of individual samples reproduces the complete effect without dependence on spatial dispersion.

Advance to confirmation only if the effect appears in both independent seed banks and survives at least two CFG settings.

## 6. Ideal public dataset and verifiable ground truth

### Primary dataset — WIDER FACE

Real crowd scenes with annotated faces, substantial variation in scale, occlusion, pose, and scene density.

Construct the evaluation population from photographs containing multiple people, with target faces large enough for independent human recognition.

### Replication — COCO person keypoints

Use annotated head and shoulder landmarks to construct challenging erasures where visible body evidence supports a concealed person's existence.

### Primary factual metrics

- Annotated-person recall within erased regions.
- Absolute person-count error.
- False-person insertion rate in empty regions.
- Unanimous-sample disappearance rate.
- Localization error for reconstructed faces.
- Human-verified person existence and count.

Use an independent evaluation detector from the one employed for registration.

Blind human adjudication should cover every disputed disappearance case and a random sample of agreements.

Report LPIPS, distortion, and perceptual preference separately. They cannot establish factual preservation.

### Why a 300-bit sketch cannot generally solve the task

A person count is exceptionally cheap to transmit. A count-only task would therefore fail the mandate.

The actual service reconstructs full crowd photographs supporting subsequent unknown queries about:

- Person location and relative position.
- Visible clothing and accessories.
- Pose and orientation.
- Occlusion relationships.
- Local identity continuity.
- Background objects and scene geometry.

For example, even twenty unconstrained person centers on a 512 × 512 grid require 360 bits under direct coordinate coding, before accounting for scale or appearance.

Evaluate practical entropy-coded box lists and scene graphs under a strict 299-bit side-channel budget. Include them as competing receivers.

The protected count alone may repair count arithmetic while leaving the reconstructed people visually absent. The benchmark must score the image itself.

## 7. Self-hostile kill check

The most dangerous baseline is extremely simple.

Select the generated image whose detected count agrees with the sample-count majority, breaking ties by received-boundary consistency.

This method requires no training, no additional transmitted information, and no extra diffusion evaluations.

If it eliminates the anomaly, the research contribution should focus on the discovered separation between semantic agreement and pixel aggregation, together with an inexpensive receiver-side safeguard.

Do not claim that posterior sampling itself is defective. The experiment tests whether common estimators applied to its samples destroy discrete facts.

**Potential paper claim:** A generative receiver can achieve unanimous sample-level agreement about an object's existence while its conventional consensus reconstruction deletes that object.

---

# B3. The Fluent Wrong Answer — Verified Future Words Overturn Correct Acoustic Evidence

**Priority: ★★★★☆ · Strongest controlled prior–observation conflict experiment**

## 1. Common intuition being refuted

When an acoustic packet is damaged, a generative speech receiver should benefit from additional linguistic context.

If the receiver already possesses six perfectly verified words following an uncertain word, incorporating their likelihood into decoding should improve the missing word's reconstruction.

The proposed anomaly is that the verified suffix can systematically favor a conventional but incorrect replacement.

## 2. Counterexample and anomaly prediction

Suppose a speech receiver encounters an acoustically damaged word in a long spoken passage.

Its local decoder ranks the true word first.

A competing word is acoustically weaker but forms a substantially more common expression with the subsequent phrase.

When the receiver incorporates the known continuation, the competing word becomes the preferred reconstruction.

The resulting transcript is more linguistically conventional and less faithful to what was actually spoken.

### Quantitative prediction

On conflict-enriched, acoustically damaged, relatively uncommon words:

| Decoder | Predicted exact-word accuracy | Predicted confident error |
|---|---:|---:|
| Local acoustic decision | 65–76% | 6–12% |
| Two-token lookahead | 63–74% | 8–15% |
| Six-token lookahead | 53–65% | 15–24% |
| Twelve-token lookahead | 52–66% | 15–26% |

A particularly compelling result would be a population-level crossover:

- Frequent words improve with longer lookahead.
- Less frequent, acoustically distinguishable words deteriorate.
- Overall WER improves while rare factual-word error increases.

The scientific target is this **conditional reversal**, not a general claim that linguistic context is harmful.

## 3. Two competing explanations

### H1 — Linguistic continuation bias

The frozen autoregressive decoder places excessive weight on how easily a candidate word predicts the known continuation.

A familiar word sequence receives a large continuation-likelihood advantage, overwhelming relatively weak but correct acoustic evidence.

### H2 — Search and tokenization artifacts

The error comes from beam pruning, variable token counts, length penalties, end-of-transcript probabilities, timestamp behavior, or differing decoding budgets.

Under a common candidate set and identical computational graph, the reversal should disappear.

### Distinguishing prediction

H1 predicts that the reversal remains when:

- Every candidate occupies exactly one token.
- Every candidate is evaluated against exactly the same suffix.
- The candidate list is frozen before lookahead.
- No beam pruning occurs.
- No end-of-transcript or length penalty participates.
- Every arm computes the same number of decoder evaluations.

H2 predicts that these controls eliminate most of the apparent effect.

## 4. Decisive single-variable causal intervention

### Frozen receiver

`openai/whisper-small.en`

This checkpoint is sufficiently capable for real speech recognition while permitting large controlled candidate experiments within a small GPU budget.

### Communication task

Transmit a long speech recording accompanied by a partially protected speech transcript.

Some transcript packets survive, while other text spans and corresponding acoustic packets suffer losses.

The receiver must reconstruct the complete recording's transcript, with arbitrary downstream search, quotation, and factual extraction requests.

The received text prefix and suffix are legitimate protected information. Their transmission cost is included.

The target word itself is missing from the received text.

### Channel construction

1. Start from real, transcribed speech.
2. Align reference words to audio using a frozen CTC aligner.
3. Generate a fixed acoustic burst erasure covering a portion of the target word.
4. Retain identical intact audio outside the damaged interval.
5. Preserve correctly received transcript context on both sides.
6. Freeze the resulting audio packets, transcript packets, and erasure indicators.

Alignment annotations construct the benchmark. They never determine the receiver's preferred candidate.

### Equal-length candidate construction

Restrict the mechanistic pilot to ordinary English words represented by one Whisper token, with clearly defined word boundaries.

Generate the top eight eligible candidate words using the received acoustic signal and surviving prefix.

Never inject the correct answer into the candidate set.

For every candidate \(w\), compute

\[
a(w)=\log p_\theta(w\mid x_{\mathrm{rx}},p)
\]

and

\[
b_L(w)=\sum_{j=1}^{L}
\log p_\theta(s_j\mid x_{\mathrm{rx}},p,w,s_{<j}),
\]

where:

- \(x_{\mathrm{rx}}\) is the identical received waveform.
- \(p\) is the surviving transcript prefix.
- \(s\) is the same verified suffix for every candidate.

The decision rule is

\[
\hat w_{\lambda,L}
=
\arg\max_{w\in\mathcal C}
\left[a(w)+\lambda b_L(w)\right].
\]

Evaluate

\[
\lambda\in\{0,0.25,0.5,1,1.5\},
\qquad
L\in\{2,6,12\}.
\]

### The decisive intervention

Calculate every candidate's complete twelve-token continuation once.

Cache all logits.

Then vary only the amount of continuation evidence incorporated into the decision score.

**Every causal arm receives identical wire bytes and has exactly the same model evaluations.**

There is no extra computation in the longer-lookahead scoring arm, no different Jacobian exposure, and no downstream decoding-depth confound.

### Negative and permuted controls

| Control | Expected interpretation |
|---|---|
| Suffix permuted across matched utterances | Tests genuine continuation compatibility |
| Candidate-independent constant suffix score | Must reproduce local decoding exactly |
| Undamaged source audio | Measures whether strong acoustics suppress the effect |
| Frequent-word cohort | Tests the hypothesized frequency crossover |
| Identical token-length and candidate-count restrictions | Removes search-length explanations |
| Full independent Whisper decoding | Measures deployment relevance |

Suffix permutations must operate within comparable speaker, prefix-length, and continuation-length strata.

### Ground-truth-free internal conflict signal

For the local winner \(w_a\) and continuation winner \(w_c\), define

\[
M_{\mathrm{local}}=a(w_a)-a(w_c),
\]

\[
M_{\mathrm{context}}=b_L(w_c)-b_L(w_a).
\]

A reversal occurs when

\[
M_{\mathrm{context}}>M_{\mathrm{local}}>0.
\]

To estimate how much of the advantage is linguistic, repeat the candidate scoring with a matched audio-ablated encoder input.

If the competing word obtains nearly the same continuation advantage without informative audio, the receiver has direct evidence that its decision is dominated by linguistic compatibility.

This diagnostic uses no target transcript.

The strongest prospective test is whether the signal predicts harmful reversals on held-out utterances at fixed coverage.

### Required baselines

- Deterministic audio packet-loss concealment using interpolation and classical linear prediction.
- Conditional-mean acoustic restoration where a suitable frozen estimator is available.
- Opus and lossless PCM/FLAC reference conditions with rate-matched RS protection.
- Ordinary Whisper greedy decoding.
- Beam widths 2, 5, and 10.
- Five independently sampled transcripts with majority-word and minimum-Bayes-risk selection.
- Temperature sweep \(T\in\{0,0.2,0.5,0.8\}\).
- Acoustic-versus-audio-ablated logit guidance.
- Full independent decoder restart.
- Independently compressed transcript protection at equal total wire rate.

The primary mechanistic comparison holds search entirely fixed. These baselines determine whether the effect matters under practical decoding.

## 5. Cheapest decisive falsifier — ≤15 A800 GPU-min

### Pilot construction

- 384 distinct real utterances.
- 192 relatively uncommon target words.
- 192 frequency-matched experimental controls using more conventional words, with matching on acoustic duration, damage, and local confidence.
- Eight candidates per target.
- Twelve verified future tokens.
- Three acoustic conditions consisting of damaged audio, intact audio, and an audio-ablated reference.

Frequency classes must be determined from a separate corpus partition before evaluating the receiver.

### Compute ledger

| Quantity | Budget |
|---|---:|
| Checkpoint | `openai/whisper-small.en` |
| Auxiliary aligner | `facebook/wav2vec2-base-960h` |
| Precision | FP16 |
| Independent evaluation units | 384 |
| Acoustic conditions | 3 |
| Whisper encoder evaluations | 1,152 |
| Candidates per condition | 8 |
| Suffix tokens per candidate | 12 |
| Candidate-conditioned suffix token scores | 110,592 |
| Prefix budget | ≤48 tokens per context |
| Maximum shared-prefix token scores | 55,296 |
| Additional matched suffix-permutation scores | 36,864 |
| Total principal decoder token scores | ≤202,752 plus initial candidate logits |
| Estimated peak VRAM | 10–28 GB |
| Required aggregate decoder throughput | 500 scored tokens/s |
| Decoder allowance | 406 s |
| Encoder and alignment allowance | 240 s |
| Loading, controls, and scoring allowance | 180 s |
| **Total target** | **13.8 GPU-min** |

Use batched teacher forcing for the candidate continuations and reuse encoder states and prefix caches.

The entire scoring sweep is obtained from cached probability tensors.

The pilot does not require retraining, reinforcement learning, fine-tuning, or gradients.

### Explicit kill criteria

Reject H1 as a promising anomaly if:

1. Six-token continuation scoring reduces uncommon-word accuracy by less than 5 percentage points.
2. Harmful reversals fail to outnumber beneficial reversals by at least 1.5:1 in the uncommon-word cohort.
3. Matched suffix permutation reproduces the same directional accuracy loss.
4. The effect disappears after fixing candidate token lengths and eliminating beam pruning.
5. Audio-ablated continuation preference fails to predict harmful reversals beyond the local confidence margin.
6. The reversal occurs equally strongly in intact, high-confidence speech.

Promote the experiment if uncommon-word accuracy falls by at least 8 points while frequent-word accuracy is stable or improves.

The independent confirmation experiment should include unrestricted multi-token words and proper nouns.

## 6. Ideal public dataset and verifiable ground truth

### Primary dataset — LibriSpeech

HuggingFace dataset `openslr/librispeech_asr`.

Use:

- `train-clean-100` for word-frequency estimation and pilot construction.
- `test-clean` and `test-other` for independent confirmation.

LibriSpeech provides real spoken passages, exact reference transcripts, diverse vocabulary, and substantial linguistic context.

### Replication — Earnings-21

Real financial speech provides a stronger application setting involving company names, numbers, financial expressions, and unconventional terminology.

The replication should evaluate normalized numeric and entity substitutions separately from ordinary word errors.

### Primary factual metrics

- Exact damaged-word accuracy.
- Rare-word error rate.
- Proper-name substitution rate.
- Numeric-value substitution rate.
- Harmful versus beneficial reversal counts.
- Confident error under calibrated selective decoding.
- Full-transcript WER.
- Factual-word error conditional on total WER.

The most interesting result would demonstrate a receiver whose conventional transcription score improves while exact factual-word preservation deteriorates.

### Why a 300-bit sketch cannot generally solve the task

The communication unit is an extended recording containing many independently damaged or missing spans.

The receiver must reconstruct the complete transcript and preserve its correspondence with the speech.

A single known missing word would be trivial to protect. The benchmark therefore requires a long recording with multiple unpredictable losses, potentially hundreds of open-vocabulary missing positions.

For perspective, even a residual uncertainty of three bits per missing position exceeds 300 bits across 101 positions.

Measure this residual uncertainty using a separately frozen text compressor conditioned on surviving transcript context.

Compare against a practical 299-bit protected supplemental transcript packet.

If it repairs essentially every consequential error, discard that benchmark configuration.

## 7. Self-hostile kill check

A skeptical reviewer could argue that the whole problem disappears if linguistic continuation scores are ignored.

That objection becomes the principal experiment.

Compare:

- Globally optimized continuation weight.
- Locally optimized acoustic guidance.
- Acoustic-only greedy reconstruction.
- Full-context reconstruction.
- Zero-bit transcript voting.
- Conflict-triggered abstention.
- Explicitly protected transcript transmission.

If a single global continuation weight dominates across every frequency and acoustic-quality stratum, the proposed adaptive mechanism has little value.

The genuinely interesting result requires an interaction:

\[
\lambda_{\mathrm{optimal}}(\text{common words})
>
\lambda_{\mathrm{optimal}}(\text{uncommon words}),
\]

with the preferred regime identifiable from receiver-accessible signals.

**Potential paper claim:** A verified continuation can overturn the correct acoustically supported word because a frozen generative receiver rewards linguistic conventionality more strongly than source fidelity.

---

# Cross-Proposal Scientific Triage

| Criterion | B1. Truthful Distractor | B2. Vanishing Crowd | B3. Fluent Wrong Answer |
|---|---|---|---|
| Factual ground-truth precision | Excellent | High, with adjudication | Excellent |
| Causal isolation | Excellent | Excellent | Excellent |
| Visual demonstration | Excellent | Exceptional | Moderate |
| Ground-truth-free warning signal | Donor attraction | Spatial disagreement | Continuation conflict |
| Principal failure mechanism | Cross-observation copying | Spatial aggregation | Linguistic prior dominance |
| Main reviewer objection | Protect numerical text directly | Use a medoid | Reduce language-model weight |
| Tiny-sketch vulnerability | Moderate | Low under full-scene service | Moderate |
| Estimated pilot GPU-min | 14.5 | 14.2 | 13.8 |
| Recommended execution order | **1** | **2** | **3** |

## Final recommendation

Run **B1 first**. It offers the cleanest combination of an unexpected reversal, exact verifiable truth, receiver-only intervention, and a mechanism-specific negative control.

Run **B2 concurrently** on an independent A800. Its strongest possible demonstration is unusually memorable: five generated images each containing a person, followed by a consensus reconstruction in which that person disappears.

Reserve **B3** for establishing whether the phenomenon extends across modalities and survives strict control of autoregressive search.

Together, the three experiments investigate distinct ways a frozen generative receiver can become less faithful while appearing more reliable:

1. **More trustworthy observations** can induce confident copying.
2. **More independent samples** can erase a unanimously reconstructed object.
3. **More verified linguistic context** can overturn correct acoustic evidence.

The common scientific question is whether receiver-accessible disagreement signals can identify when additional generative evidence should be ignored, aggregated differently, or treated as grounds for abstention.