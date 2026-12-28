# Proposal 1 — Can a Generative Receiver Forget Evidence It Eventually Receives?

**External discipline:** Cognitive psychophysics · Temporal evidence weighting and reversible perturbation experiments.

## 1. Mechanism and scientific problem

Perceptual decision-making experiments use brief evidence pulses to determine when a decision becomes committed. Transfer this experimental mechanism into a pretrained diffusion receiver.

The scientific question is whether diffusion-based semantic reconstruction exhibits **irreversible factual commitment**. An intermediate denoising state might commit to a particular character, object, or identity before the remaining observations can correct it.

This would expose a limitation of treating generative reconstruction as approximate posterior inference. Two trajectories with equivalent final observations could retain substantially different factual beliefs.

**Receiver:** Frozen `stabilityai/stable-diffusion-x4-upscaler`, deterministic DDIM sampling, fixed text conditioning.

## 2. Counterintuitive prediction

**Briefly weakening observation conditioning early in denoising causes persistent factual errors, even after explicitly cancelling the direct numerical effect of that perturbation and restoring the complete observation.**

An equivalent late perturbation produces substantially fewer persistent errors.

The three-minute explanation is a receiver that initially reads a blurry sign as `HOTEL`. Once it has committed to that interpretation, later evidence supporting `HOSTEL` may be insufficient to change the generated letters.

## 3. Competing explanations

| Hypothesis | Mechanism | Prediction |
|---|---|---|
| **H1 — Trajectory commitment** | Early evidence changes the semantic interpretation encoded in subsequent nonlinear denoising states. | Early perturbations survive direct cancellation and disproportionately alter factual identity. |
| **H2 — Numerical sensitivity** | Different noise levels and scheduler coefficients amplify perturbations differently. | Matched, compensated perturbations eliminate the apparent early commitment effect. |

## 4. Decisive single-variable intervention

Write a deterministic denoising update as

\[
x_{k+1}=a_kx_k+b_kf_\theta(x_k,c),
\]

where \(c\) is the received image.

Construct an observation-specific perturbation

\[
\delta_k=b_k[f_\theta(x_k,B(c))-f_\theta(x_k,c)],
\]

where \(B\) is a fixed low-pass filter.

Inject the perturbation at step \(k\), resume normal conditioning for two updates, then subtract its direct propagated contribution:

\[
x_{k+3}\leftarrow x_{k+3}-a_{k+2}a_{k+1}\delta_k.
\]

The subtraction cancels the linear propagation of the injected displacement. Any surviving difference arises through subsequent state-dependent computations.

**Single manipulated variable:** Injection time, step 2 versus step 9 of 12.

Match perturbation magnitudes in signal-normalized latent coordinates using the smaller available magnitude for each image pair.

| Control | Purpose |
|---|---|
| Unmodified trajectory | Establish factual reconstruction accuracy. |
| Immediate injection and cancellation | Verify implementation-level numerical reversibility. |
| Spatially permuted perturbation, matched norm | Measure generic nonlinear sensitivity. |
| Three-seed pixel median and OCR majority | Test ordinary sampling variance reduction. |
| CFG weights 1, 3, 7 | Test conventional guidance optimization. |
| Bicubic, Wiener restoration, pretrained deterministic SR | Establish whether generation contributes useful factual information. |
| Equal-byte JPEG/WebP plus RS protection | Establish the engineering baseline under packet loss. |

Every trajectory intervention receives exactly the same bits, starting noise, scheduler and pretrained weights.

The decisive estimand is

\[
D=(CER_E-CER_{E,\pi})-(CER_L-CER_{L,\pi}),
\]

where \(\pi\) denotes the permuted perturbation.

## 5. Cheapest decisive falsifier

**Dataset:** 64 independently sampled IIIT5K test word images.

**Wire:** Fixed \(64\times32\) received grayscale thumbnail, 2 bits per pixel, totaling **4,096 bits per image**. Replicate grayscale into RGB. Use a predetermined packet layout with one of eight packets erased during the loss experiment.

| Computation | U-Net evaluations/image |
|---|---:|
| Reference trajectory | 12 |
| Two alternative conditioning evaluations | 2 |
| Early and late compensated branches | 13 |
| Corresponding permuted branches | 13 |
| Two additional ensemble seeds | 24 |
| Two additional CFG settings, two evaluations per step | 48 |
| **Total** | **112** |

Total budget: **7,168 U-Net evaluations**, 576 VAE decodes and 576 OCR passes. Cache common trajectory prefixes. Immediate cancellation requires no additional trajectory.

- Frozen FP16 inference, microbatch 4–8.
- Target peak VRAM ≤32 GiB.
- Required throughput for a 15-minute pilot is approximately 8 U-Net evaluations/s inclusive of overhead.
- Hard timeout at 900 seconds. Record actual GPU-seconds, peak allocated VRAM and synchronized end-to-end latency.

**Kill criteria**

- \(D<0.04\) absolute CER.
- The permuted perturbation reproduces ≥80% of the early factual degradation.
- Fewer than eight reference-correct words exhibit persistent early factual corruption.
- Immediate cancellation fails to recover the numerical reference trajectory within the declared floating-point tolerance.

A positive pilot warrants replication across at least 1,000 images, multiple noise schedules and a second diffusion architecture.

## 6. Ideal public dataset and factual ground truth

**Primary:** IIIT5K official scene-text benchmark, 3,000 test images.

**Replication:** TextZoom paired low-resolution/high-resolution scene-text benchmark.

- Independent unit is the original word crop, grouped by source photograph where identifiable.
- Primary metrics are character edit distance and exact word accuracy.
- Secondary metrics include insertion, deletion and substitution rates, with particular attention to plausible but incorrect words.
- Use a frozen independent OCR recognizer and blinded human adjudication of decisive disagreements.
- Report LPIPS and image fidelity separately.

Scope is transcription fidelity of visible text. The experiment cannot establish unrestricted visual factuality.

## 7. Self-hostile kill check

**Deadliest baseline:** Deterministic restoration followed by OCR, supplemented by direct text transmission.

A 12-character alphanumeric answer requires approximately 72 bits with a six-bit alphabet. That consumes only 1.76% of the proposed thumbnail budget.

Consequently, any end-to-end communication gain must survive a comparator allocating 72–299 bits to sender-side OCR and the remaining bits to image transmission. Include an oracle transcription comparator as an upper bound.

The scientific claim survives this challenge because sender-side transcription cannot explain a time-dependent, observation-specific perturbation effect inside a fixed receiver.

The engineering claim dies if deterministic restoration or the direct sketch achieves comparable factual accuracy and image quality at matched total cost.

**Potential dissertation contribution:** A theory and empirical measurement of factual commitment time, followed by receivers that detect commitment and selectively reopen uncertain regions.

---

# Proposal 2 — The Receiver Remembers Evidence That Has Already Been Corrected

**External discipline:** Causal inference · Path-specific mediation through counterfactual activation replacement.

## 1. Mechanism and scientific problem

Autoregressive generative receivers maintain historical hidden states while processing observations that can subsequently improve.

Consider speech recognition when the receiver first obtains an incomplete transmission and later receives the missing packets. Updating the acoustic encoder representation may leave historical decoder states carrying information derived from the earlier corrupted observation.

Transfer **causal mediation analysis** to isolate this historical pathway.

**Receiver:** Frozen `openai/whisper-base.en`.

The central question is whether a receiver can remain confidently wrong because its internal memory contains stale evidence, even when its current observation has been corrected.

## 2. Counterintuitive prediction

**Two Whisper receivers with identical final audio, identical previously generated tokens and identical weights can have different factual continuation accuracy solely because their historical attention caches were computed from different versions of the observation.**

Recomputing those historical states could recover words without changing a single previously emitted token.

This phenomenon would distinguish memory-induced fabrication from conventional autoregressive error propagation.

## 3. Competing explanations

| Hypothesis | Mechanism | Prediction |
|---|---|---|
| **H1 — Hidden-state mediation** | Historical self-attention keys and values retain corrupted acoustic information that influences later predictions. | Refreshing historical states improves continuation accuracy with the textual prefix fixed. |
| **H2 — Textual commitment** | Errors originate primarily from incorrect emitted tokens and the language prior conditioned on them. | Refreshing historical states has little effect once prefix tokens are controlled. |

## 4. Decisive single-variable intervention

Let \(A\) denote the early incomplete waveform and \(B\) the final repaired waveform.

Generate six draft tokens \(p\) from \(A\). Preserve those exact token IDs throughout the experiment.

Compute historical decoder states independently:

\[
M_A=M_\theta(p,A),\qquad M_B=M_\theta(p,B).
\]

Evaluate continuations using

\[
P_\theta(y_t\mid p,M_i,E_j),
\]

where \(E_j\) denotes the current acoustic encoder representation.

| Historical memory | Current audio | Interpretation |
|---|---|---|
| \(M_A\) | \(E_A\) | Original incomplete receiver |
| \(M_A\) | \(E_B\) | Repaired observation with stale memory |
| \(M_B\) | \(E_B\) | Repaired observation with refreshed memory |
| \(M_B\) | \(E_A\) | Reverse intervention |

The decisive comparison is between the middle two conditions.

Refresh all cross-attention caches in both conditions. Replace only historical self-attention keys and values. Recompute the current prediction position identically.

Additional controls:

- Recompute \(M_A\) twice as a numerical null.
- Permute matched-norm memory corrections across utterances.
- Compare with unrestricted fresh decoding from \(B\).
- Compare with beam search, three-sample minimum-Bayes-risk decoding and deterministic ASR.
- Evaluate sender-side transcript sketches and equal-byte stronger packet protection.

A subsequent layerwise experiment can identify which decoder layers mediate stale acoustic evidence.

## 5. Cheapest decisive falsifier

**Dataset:** 192 LibriSpeech test-clean utterances lasting 4–8 seconds. Pad to eight seconds. Select examples before inspecting recognition results.

**Wire:** Opus CBR at 12 kb/s, 20 ms packets. Transmit 401 fixed 30-byte packets including the final padding packet.

\[
401\times30\times8=\mathbf{96,240\ bits}.
\]

Use a fixed early delivery schedule withholding two of every five packets. Deliver all withheld packets before the final decoding condition. No additional information is transmitted between memory interventions.

Use a fixed 48-token output budget and six draft tokens. Pad completed sequences for exact compute accounting.

| Computation | Decoder token-position evaluations/utterance |
|---|---:|
| Three historical cache constructions, seven input positions each | 21 |
| Four factorial continuations, permutation and null | 252 |
| Fresh unrestricted decoding | 49 |
| Four-beam decoding upper budget | 196 |
| Three additional sampled decodes | 147 |
| **Total** | **665** |

Total budget: **384 encoder forwards and 127,680 decoder token-position evaluations**. Count actual batched decoder calls separately from token-position evaluations.

- FP16, batch approximately 24–48.
- Target peak VRAM ≤24 GiB.
- Target ≤900 GPU-seconds, including encoder inference and the neural decoding controls.
- Record time to first transcript, repair latency and time to final transcript independently.

**Kill criteria**

- Refreshed memory improves corpus WER by less than 1.5 percentage points relative to stale memory.
- Fewer than 12 utterances exhibit corrected lexical errors attributable to memory refresh.
- Permuted memory correction captures ≥50% of the improvement.
- The effect disappears when the initial six-token draft agrees with the reference.
- Confidence increases after refresh without a corresponding reduction in factual errors.

The expensive follow-up is justified only if the controlled memory effect survives these tests.

## 6. Ideal public dataset and factual ground truth

**Primary:** LibriSpeech test-clean and test-other.

**Replication:** TED-LIUM Release 3 with official reference transcripts.

- Independent unit is an utterance, with speaker-clustered uncertainty intervals.
- Primary metric is corpus word error rate.
- Report substitutions, insertions, deletion rates and changes in reference-aligned lexical correctness.
- Evaluate confidence using word-level Brier scores and selective WER at 80%, 90% and 95% retained coverage.
- Prefix-correct subgroup analysis uses reference transcripts exclusively for evaluation.

This study concerns lexical fabrication under delayed observation repair. It does not establish whether a correctly transcribed speaker's statements are factually true.

## 7. Self-hostile kill check

**Deadliest baseline:** Discard the entire cache and decode the repaired audio from scratch.

This baseline is particularly dangerous because Whisper is relatively inexpensive. A whole-decoder restart could eliminate the practical value of sophisticated memory repair.

Require any subsequent selective repair method to achieve both:

\[
\frac{WER_{\rm stale}-WER_{\rm selective}}
{WER_{\rm stale}-WER_{\rm restart}}\geq0.9
\]

and at least **30% lower measured repair latency** than restarting, evaluated on longer utterances with a substantial committed prefix.

Additionally, compare against:

- A 299-bit sender-side transcript sketch with real sender ASR errors.
- An oracle transcript where it fits.
- Lower-rate Opus with the released bytes assigned to stronger erasure protection.
- Deterministic CTC recognition on the same repaired waveform.

Failure against these baselines eliminates the deployment claim. The causal finding remains meaningful if stale internal memory independently induces lexical errors.

**Potential dissertation contribution:** A causal theory of observation revision in generative receivers, extending from Whisper to streaming multimodal models, video token caches and interactive generative reconstruction.

---

# Proposal 3 — When Enforcing a Correct Constraint Makes the Receiver More Confidently Wrong

**External discipline:** Stochastic optimal control · Doob \(h\)-transform, constrained path distributions and conformal prediction.

## 1. Mechanism and scientific problem

A common solution to semantic fabrication is to constrain a generative receiver to produce admissible answers.

However, locally masking invalid tokens changes the probability distribution over complete valid outputs. An unlikely prefix can receive a substantial probability boost merely because most of its possible continuations have been removed.

Migrate the **Doob \(h\)-transform**, which conditions stochastic trajectories on eventual satisfaction of a terminal constraint.

**Receiver:** Frozen `microsoft/trocr-base-handwritten` operating on compressed handwritten word images.

The scientific question is whether formally correct constraints can create systematic overconfidence by distorting the competition between valid factual hypotheses.

## 2. Counterintuitive prediction

**Even when the correct transcription is guaranteed to belong to the admissible vocabulary, conventional constrained decoding can increase both factual errors and confidence in incorrect answers.**

Exact conditioning on eventual admissibility should recover some of these errors without changing the observation, pretrained model, vocabulary or permissible output set.

The important distinction is between eliminating impossible answers and preserving relative evidence among the remaining possible answers.

## 3. Competing explanations

| Hypothesis | Mechanism | Prediction |
|---|---|---|
| **H1 — Constraint-induced probability distortion** | Local renormalization rewards prefixes that discard large amounts of probability mass. | Exact terminal conditioning changes candidate rankings and decreases factual error. |
| **H2 — Observation ambiguity** | The pretrained recognizer already assigns incorrect relative likelihoods because the received strokes are insufficient. | Exact conditioning produces little improvement despite correcting path normalization. |

## 4. Decisive single-variable intervention

Construct a fixed vocabulary \(V\) of 128 real handwritten words using training-set frequency alone. Retain words represented by two to four content tokens. Build the corresponding token trie.

For every admissible candidate, compute its complete sequence probability, including EOS.

### Conventional local constraint

\[
Q_{\rm local}(w\mid c)
=
\prod_t
\frac{p_\theta(w_t\mid w_{<t},c)}
{Z(w_{<t},c)},
\]

where \(Z\) is the probability mass assigned to currently admissible next tokens.

### Exact terminal constraint

\[
Q_{\rm global}(w\mid c)
=
\frac{p_\theta(w\mid c)}
{\sum_{v\in V}p_\theta(v\mid c)}.
\]

Equivalently, use the survival function

\[
h(u)=P_\theta(Y\in V\mid Y_{\leq |u|}=u,c)
\]

and transform next-token probabilities by \(h(ua)/h(u)\).

**Single manipulated variable:** The probability normalization rule.

Both receivers reuse exactly the same exhaustive candidate likelihood table. This eliminates beam-search failures, sampling variance and unequal compute as explanations.

The mechanistic observable is

\[
R(w,c)=-\sum_t\log Z(w_{<t},c),
\]

the log-probability bonus introduced by local masking.

### Essential controls

- Permute \(R\) among candidates of equal token length.
- Remove only terminal EOS normalization.
- Apply temperature calibration fitted on independent writers.
- Compare against unconstrained greedy and four-beam TrOCR.
- Compare against nearest-word projection of unconstrained output.
- Compare against Tesseract or a frozen discriminative handwriting recognizer with identical vocabulary constraints.
- Compare against deterministic restoration and equal-byte protected image transmission.

Use split conformal prediction separately for each normalization rule. Evaluate whether one produces smaller prediction sets at matched empirical coverage.

## 5. Cheapest decisive falsifier

**Dataset:** IAM Handwriting Database, official word images and transcriptions.

Use a deterministic writer-disjoint split.

- 160 calibration writers, one eligible in-vocabulary image each.
- 160 evaluation writers, one eligible in-vocabulary image each.
- 160 out-of-vocabulary images from the evaluation writers.
- Construct the lexicon exclusively from remaining training writers.

Total: **480 real word images**. Verify eligibility before fixing the random sample. Insufficient eligible writers invalidates this particular pilot specification.

**Wire:** Resize to \(128\times32\), binarize, transmit the packed bitmap.

\[
128\times32=\mathbf{4,096\ bits/image}.
\]

Apply an identical predetermined 12.5% packet erasure mask to all decoding methods.

| Computation | Exact allocated budget |
|---|---:|
| Vision encoder forwards | 480 |
| Exhaustive candidate scoring, six padded positions | \(480\times128\times6=368,640\) |
| Unconstrained greedy, 12 positions | 5,760 |
| Four-beam control, 12 positions | 23,040 |
| **Total decoder token-position evaluations** | **397,440** |
| Additional neural evaluations for local/global comparison | **0** |

Reuse vision embeddings and projected cross-attention states. Score candidates with batched teacher forcing.

- Target peak VRAM ≤32 GiB.
- Required throughput approximately 442 decoder token positions/s inclusive of overhead.
- Hard timeout at 900 GPU-seconds.
- Record candidate-scoring latency, ordinary beam latency, memory consumption and conformal postprocessing time separately.

**Kill criteria**

- Global conditioning corrects fewer than eight net word errors among 160 in-vocabulary evaluation images.
- Wrong local predictions show no excess normalization bonus relative to the true candidate.
- EOS-only correction explains ≥90% of the improvement, reducing the proposed multistep mechanism to a simple termination bias.
- At 90% target coverage, conformal mean set size improves by less than 10% and selective factual risk does not decrease.
- Benefits disappear after elementary temperature or length calibration.

## 6. Ideal public dataset and factual ground truth

**Primary:** IAM Handwriting Database, with writer identity and exact word-level transcriptions.

**Replication:** RIMES handwritten word recognition data, subject to its access conditions.

| Evaluation population | Ground-truth metric |
|---|---|
| In-vocabulary words | Exact word accuracy, CER, negative log-likelihood |
| Ambiguous in-vocabulary words | Prediction-set coverage and mean set size |
| Out-of-vocabulary words | False acceptance and confidently fabricated valid-word rate |
| Selective recognition | Factual error at fixed retained coverage |

For the 160-example calibration set, use the 145th ordered nonconformity score for nominal 90% split-conformal coverage.

The coverage claim is restricted to exchangeable in-vocabulary examples. Measure out-of-vocabulary rejection independently. A closed-vocabulary conformal guarantee cannot establish open-world validity.

## 7. Self-hostile kill check

**Deadliest baseline:** Transmit the answer directly.

The entire 128-word vocabulary requires only seven bits per known answer, or eight bits including an out-of-vocabulary indicator. This is under 0.2% of the proposed bitmap budget.

Therefore, this proposal has a deliberately severe qualifying condition.

An end-to-end system must outperform a sender-side recognizer transmitting its eight-bit decision alongside the remaining image payload. The comparator receives the original source image, and its computation must be charged. Also evaluate an oracle eight-bit label as the factual upper bound.

For a receiver-only contribution, the strongest challenge is simpler:

\[
\hat w=\arg\max_{w\in V}\log p_\theta(w\mid c).
\]

This exhaustive rescoring baseline implements the proposed exact distribution's MAP decision directly. The dissertation must therefore establish more than a rescoring improvement.

The deeper research direction is predicting the survival probability \(h\) efficiently for large structured output spaces, such as real document tables, code fragments and multimodal entity records, while maintaining calibrated abstention under observation loss.

Kill the scalable-method claim unless an approximation retains at least 90% of exhaustive conditioning's factual improvement at less than 25% of its measured decoding cost.

---

# Panel B — Comparative Research Judgment

| Criterion | P1 · Diffusion commitment | P2 · Stale evidence memory | P3 · Constraint distortion |
|---|---|---|---|
| External mechanism | Psychophysical perturbation | Causal mediation | Doob conditioning |
| Scientific object | Denoising trajectory | Historical internal state | Probability measure over valid outputs |
| Causal switch | Perturbation timing | Historical cache provenance | Normalization rule |
| Primary factual outcome | Character fabrication | Lexical fabrication | Wrong valid transcription |
| Exact same-wire comparison | Yes | Yes | Yes |
| Pilot experimental units | 64 images | 192 utterances | 480 images |
| Most dangerous baseline | Deterministic SR | Full decoder restart | Exhaustive rescoring |
| Principal scientific risk | Generic nonlinear sensitivity | Negligible memory mediation | Elementary normalization effect |
| PhD-scale potential | **Very high** | **High** | **High, conditional on scalability** |
| Recommended priority | **1** | **2** | **3** |

## Recommended thesis direction

**When Does a Generative Receiver Stop Listening to Its Observations?**

Start with Proposal 1. It offers the strongest alignment with diffusion, flow matching and generative semantic communication expertise, alongside a concise scientific question.

A coherent 1–2 year research program would have three stages.

1. **Discovery:** Establish whether factual commitment occurs at identifiable points in real pretrained generative trajectories.
2. **Mechanism:** Separate prior-driven commitment, observation sensitivity and persistent internal-state effects through controlled interventions.
3. **Receiver design:** Develop selective trajectory reopening, observation revision and calibrated abstention, evaluated against equal-rate deterministic coding and direct factual transmission.

The central scientific target is a measurable condition under which *additional available evidence ceases to improve factual reconstruction because of the receiver's internal computation*.

**Experimental status:** All thresholds, computational budgets and latency targets above are prospective preregistration specifications. No experiments were executed, and dataset eligibility and A800 throughput remain unverified under the cleanroom restrictions.