# R27-B — Generative & Multimodal Receiver Counterexamples

These are **four prospective, falsifiable research hypotheses**, with no assumed experimental results, local datasets, or available checkpoints. The proposed numerical thresholds are screening criteria for deciding which anomalies merit further investigation.

## R27-B1 — More denoising steps erase recoverable facts

**1. Common dogma & counterintuitive receiver anomaly**

More diffusion steps improve reconstruction by reducing sampling error.

**Prediction:** Under moderately undersampled observations, increasing a DDNM-style receiver from 10 to 100 steps improves perceptual quality while systematically removing thin eyeglass frames. At higher observation rates, the effect reverses.

The interesting regime is where the transmitted measurements retain enough information to identify the glasses, yet additional generative refinement removes them.

**2. Two competing explanations**

- **H1 — Prior attraction.** Late denoising preferentially resolves ambiguous structures toward more probable unobstructed faces.
- **H2 — Numerical accumulation.** Repeated projection and discretization introduce errors that disproportionately damage thin structures.

**3. Decisive discriminating intervention**

Run a factorial experiment varying denoiser evaluations and measurement-projection frequency independently. Maintain identical observations, initial noise, and exact final measurement consistency.

At matched computational cost, redistribute evaluations between early and late denoising. Separately, rebalance the eyeglasses prevalence through lightweight prior fine-tuning.

H1 predicts sensitivity to prior prevalence and late refinement. H2 predicts sensitivity to projection frequency and numerical solver choice.

**4. Cheapest lethal baseline / simplest refutation**

Compare against a supervised MSE decoder, Monte Carlo reconstruction mean, direct measurement classifier, and validation-optimized sampling schedules.

Kill the hypothesis if the effect disappears under solver retuning or if the direct classifier cannot recover the supposedly suppressed information.

**5. Ideal public data & ground-truth factual metric**

- [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), using the Eyeglasses attribute and identity-disjoint evaluation.
- Public receiver implementation from [DDNM](https://github.com/wyhuai/DDNM).
- Primary metric is eyeglasses false-negative rate at matched false-positive rate, verified by blinded human inspection.
- Independent unit is **person identity**.
- Screening threshold is a ≥5 percentage-point false-negative increase alongside improved LPIPS.

---

## R27-B2 — Perfectly truthful semantic side information increases factual errors

**1. Common dogma & counterintuitive receiver anomaly**

Accurate semantic descriptions should help a multimodal receiver recover missing visual information.

**Prediction:** Providing the *correct bird species* alongside a compressed photograph improves recognition of typical plumage but increases errors on atypical individuals, such as birds displaying uncommon breast coloration.

The strongest reversal occurs at intermediate rates, where visual evidence is informative enough to contradict the species stereotype but insufficiently strong to dominate it.

**2. Two competing explanations**

- **H1 — Semantic substitution.** The receiver substitutes species-level statistics for individual visual evidence.
- **H2 — Modality competition.** Additional text reduces effective visual attention irrespective of its semantic content.

**3. Decisive discriminating intervention**

Evaluate a Qwen2.5-VL-class receiver under four conditions with identical visual observations.

- No informative side information.
- Correct natural-language species name.
- Length-matched opaque species identifier.
- Opaque identifier accompanied by controlled demonstrations establishing either the typical or reversed attribute association.

Keep demonstration counts, visual quality, and token budgets matched. Define attribute typicality using training data exclusively.

H1 predicts that errors follow the experimentally established association. H2 predicts degradation primarily with textual or contextual load.

**4. Cheapest lethal baseline / simplest refutation**

Use a calibrated late-fusion classifier combining visual evidence and species-conditioned attribute frequencies. Include visual-only inference, text-only inference, and validation-tuned modality weighting.

Kill the stronger claim if ordinary reliability-weighted fusion eliminates the reversal, or if errors are explained by uncertain attribute annotations.

**5. Ideal public data & ground-truth factual metric**

- [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), with individual-image attribute annotations, species labels, and visible-part information.
- [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) as a candidate multimodal receiver.
- Primary metric is the change in attribute error conditional on within-species typicality.
- Secondary metric is the fraction of incorrect predictions that specifically adopt the species-majority attribute.
- Independent unit is **deduplicated source photograph**, with additional species-clustered uncertainty estimates.
- Screening threshold is ≥5 percentage-point harm on atypical individuals alongside ≥2 percentage-point improvement on typical individuals.

**Why this is interesting:** The semantic packet is completely correct. The failure arises from how the receiver uses truthful information to infer untransmitted facts.

---

## R27-B3 — Better reconstruction makes the receiver read the wrong number

**1. Common dogma & counterintuitive receiver anomaly**

Improving pixel and perceptual fidelity should reduce downstream factual mistakes.

**Prediction:** A higher-fidelity receipt reconstruction improves global PSNR, LPIPS, and character recognition accuracy while increasing errors in the extracted transaction total.

The proposed mechanism is that newly legible subtotals, taxes, and cash-tendered amounts become competing answers, even when the true total remains equally legible.

**2. Two competing explanations**

- **H1 — Semantic distractor activation.** Improved reconstruction makes plausible competing numerical fields accessible to the multimodal receiver.
- **H2 — Local reconstruction damage.** Global quality improvements conceal degradation of the actual target digits.

**3. Decisive discriminating intervention**

Construct paired reconstructions using a progressive or generative receiver. For causal diagnosis, hold the entire true-total row pixel-identical across versions while independently restoring:

- Competing monetary fields.
- Nonmonetary text of comparable length and contrast.
- Background regions with comparable distortion reduction.

Keep image dimensions and visual-token budgets fixed. Then exchange competing numerical values between matched receipts.

H1 predicts that extraction errors track the newly visible competing amounts, including exchanged values. H2 predicts that locking the target row eliminates the effect.

The target-row intervention is an offline diagnostic and requires no assumption of oracle information at deployment.

**4. Cheapest lethal baseline / simplest refutation**

Compare full-image extraction against OCR followed by a simple field-selection rule, target-crop recognition, and an MSE-trained reconstruction receiver.

Kill the hypothesis if target-row locking removes the reversal or if increased errors consist primarily of unrelated digit substitutions.

**5. Ideal public data & ground-truth factual metric**

- [SROIE](https://arxiv.org/abs/2103.10213), with receipt text localization and annotated key information.
- [DiffBIR](https://arxiv.org/abs/2308.15070) provides a candidate generative restoration architecture with controllable fidelity.
- Primary metric is exact transaction-total accuracy normalized to integer cents.
- Mechanistic metric is the fraction of errors equal to another monetary amount actually printed on that receipt.
- Independent unit is **original receipt**, with merchant-disjoint evaluation where feasible.
- Screening threshold is ≥3 percentage-point deterioration in total extraction despite simultaneous PSNR, LPIPS, and OCR improvement.

**Why this is interesting:** It isolates a factual failure that can persist even after every pixel containing the requested answer is protected.

---

## R27-B4 — More posterior samples improve likelihood but destroy confidence ranking

**1. Common dogma & counterintuitive receiver anomaly**

Averaging more generative reconstructions should stabilize semantic predictions, and stronger sample agreement should identify safer decisions.

**Prediction:** Increasing reconstruction samples from 4 to 64 lowers aggregate semantic negative log-likelihood while increasing factual error among the most confident 20% of received messages.

Ambiguous observations occasionally generate diverse but mostly correct hypotheses. Other observations produce highly concentrated, systematically incorrect reconstructions. More sampling reveals the latter concentration with increasing precision.

**2. Two competing explanations**

- **H1 — Shared generative bias.** Conditional generation concentrates around an incorrect semantic mode despite recoverable evidence in the observations.
- **H2 — Downstream reader bias.** Generated samples preserve meaningful diversity, but the semantic classifier maps distinct samples to the same incorrect answer.

**3. Decisive discriminating intervention**

For each fixed received observation, generate a nested sample pool and evaluate the same reconstructions using independent recognition architectures and blinded human readers.

Measure the semantic distribution both before and after automated classification. Repeat using a separately trained generative prior while preserving the observation operator.

H1 predicts human-visible wrong consensus that changes with the generative prior. H2 predicts disagreement between human interpretation and automated consensus that changes with the reader.

**4. Cheapest lethal baseline / simplest refutation**

Compare against:

- A discriminative classifier operating directly on received measurements.
- Classification of the posterior-mean reconstruction.
- Averaged semantic probabilities across samples.
- Temperature scaling fitted separately for every sample count.
- A validation-trained confidence estimator incorporating measurement residual and sample disagreement.

Use a binary digit-confusion task initially. Positive scalar temperature scaling preserves binary confidence ordering, making selective-risk deterioration particularly difficult to dismiss as temperature miscalibration.

Kill the hypothesis if the reversal disappears under semantic probability averaging, independent reader substitution, or ordinary confidence recalibration.

**5. Ideal public data & ground-truth factual metric**

- [SVHN](https://ufldl.stanford.edu/housenumbers/), using original full-number images and character-level bounding boxes.
- Start with prespecified digit pairs such as 3/8 and 5/6. Extend to complete house-number recognition.
- Primary metrics are semantic negative log-likelihood, risk at 20% coverage, and area under the risk–coverage curve.
- Independent unit is **original house-number photograph**, grouping all digit crops and generated samples.
- Screening threshold is ≥3 percentage-point deterioration in selective accuracy alongside lower held-out negative log-likelihood.

---

## Comparative prioritization

| Candidate | Central reversal | Cheapest decisive experiment | Research priority |
|---|---|---|---|
| **B1** | More denoising → fewer recovered facts | Step–projection factorial sweep | 4 |
| **B2** | Truthful side information → more stereotype errors | Species association reversal | **1** |
| **B3** | Higher fidelity → worse factual extraction | Pixel-identical target-row intervention | **2** |
| **B4** | Lower likelihood loss → worse selective reliability | Nested sampling and independent readers | **3** |

## Shared acceptance criteria

All four candidates should satisfy the following before being promoted into a research claim.

- **Matched communication cost.** Count semantic metadata, enhancement packets, and visual payloads. Report receiver computation separately.
- **Strong receiver comparisons.** Include direct measurement-to-task prediction, a learned MMSE approximation, Monte Carlo averaging, and validation-selected guidance and sampling settings wherever applicable.
- **Independent statistical units.** Use paired source-level bootstrap confidence intervals. Reconstruction seeds and repeated questions are repeated measurements.
- **Prespecified reversal.** Require opposite-direction effects across predetermined evidence regimes or subgroups, with confidence intervals excluding zero for the principal comparison.
- **Independent factual verification.** Ground truth must come from source annotations or blinded adjudication. The generative receiver cannot certify its own factual correctness.

**Recommended lead candidate — R27-B2.** It challenges the operational assumption that reliable semantic assistance is intrinsically beneficial to a learned receiver. An optimal Bayesian decision-maker can always ignore additional information, so the scientifically consequential result would be a reproducible, mechanistically identified failure of practical multimodal receivers to exercise that option. B3 offers the cleanest complementary causal experiment.