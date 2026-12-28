# Panelist B · Layer 1 · Cycle 6 · Round 22

## Proposal 1 — Can a Hallucination Predict Photons It Has Never Seen?

**1. Source discipline & 3-minute scientific question**

**Statistical inverse problems — Poisson thinning and data fission.** Can a generative receiver distinguish genuine facial attributes from plausible hallucinations by reserving statistically independent observational evidence for verification?

**2. Concrete phenomenon or falsifiable prediction**

A diffusion reconstruction can convincingly invent eyeglasses while fitting noisy observations. Reconstructions containing genuine eyeglasses should better predict independently withheld photon counts around the eyes.

Predict that independent verification improves factual candidate selection by at least 8 percentage points over verification against reused observations.

**3. Competing explanations**

- **H1 — Evidence overfitting.** Generative reconstructions explain particular noise realizations. Independent observations expose fabricated attributes.
- **H2 — Structural ambiguity.** Both factual and hallucinated reconstructions predict essentially identical observable measurements. Independent verification cannot distinguish them.

**4. Decisive single-variable intervention**

Simulate low-light source acquisition using Poisson counts \(Y\). At the receiver, perform binomial thinning:

\[
A\mid Y\sim\operatorname{Binomial}(Y,1/2),\qquad B=Y-A.
\]

Generate four diffusion candidates from each half. Rank candidates using eye-region Poisson likelihood after applying the known downsampling operator.

- **Control:** Score \(A\)-generated candidates against \(A\), and conversely.
- **Treatment:** Score \(A\)-generated candidates against \(B\), and conversely.

Only the verification pairing changes. Received counts, generated candidates, masks and computation remain identical.

**5. Cheapest fail-fast falsifier**

- Frozen model `stabilityai/stable-diffusion-x4-upscaler`
- 20 balanced CelebA faces, \(64\times64\) observations, eight candidates per face, 12 denoising steps, empty prompt.
- Blind human annotation of generated eyeglasses.
- **Budget:** Hard stop at 15 A800 GPU-min.
- **Kill:** Fewer than five faces exhibit factual candidate disagreement, or independent verification produces no net improvement on disagreeing faces.

**6. Ideal dataset, independent unit & metric**

CelebA with identity-disjoint evaluation and controlled acquisition degradation. Independent unit is person identity. Primary metrics are eyeglasses balanced accuracy, false-positive rate and selective factual risk.

**7. Deadliest baselines & honest death prediction**

Full-observation posterior mean, MAP, Bayesian candidate averaging, best single-sample likelihood, eye-region cropping and direct low-resolution attribute classification. Sender bypass is one eyeglasses bit or an attribute caption.

**Likely death:** A direct classifier using all observations may dominate because thinning sacrifices useful evidence. The mechanism survives only if independent verification generalizes across previously unspecified attributes.

---

## Proposal 2 — Does an Acoustic Occluder Give Whisper Permission to Hallucinate?

**1. Source discipline & 3-minute scientific question**

**Auditory psychophysics — phonemic restoration and auditory continuity illusion.** Does a plausible acoustic interruption cause a pretrained speech receiver to trust its linguistic prior more aggressively when factual evidence is missing?

**2. Concrete phenomenon or falsifiable prediction**

For commands such as “turn **on** the lights” and “turn **off** the lights,” erase the distinguishing word while preserving surrounding speech.

Predict that an acoustically continuous masker increases the influence of misleading textual context relative to an interrupted masker containing exactly the same noise samples.

**3. Competing explanations**

- **H1 — Perceptual restoration.** The decoder interprets continuous occlusion as justification for completing missing speech from context.
- **H2 — Generic evidence loss.** Hallucination depends entirely on remaining acoustic information and language-model bias. Masker continuity contributes no additional interaction.

**4. Decisive single-variable intervention**

Use identical received speech with a fixed-duration missing interval. Internally rearrange the same noise and silence samples within that interval to create continuous versus interrupted masking.

For both conditions, evaluate identical ON-biased and OFF-biased context prompts. Measure contextual susceptibility:

\[
G_f=L_f(\text{ON prompt})-L_f(\text{OFF prompt}),
\]

where \(L_f\) is the teacher-forced ON-versus-OFF transcript log-likelihood ratio.

The intervention changes only masker continuity. The receiver can subsequently use excessive susceptibility as an abstention signal.

**5. Cheapest fail-fast falsifier**

- Frozen model `openai/whisper-small.en`
- 80 matched command recordings, four masking-context combinations, multiple fixed noise seeds.
- **Budget:** At most 8 A800 GPU-min.
- **Kill:** Continuous masking increases median contextual susceptibility by less than 0.5 nat, or fails to increase confidently wrong decisions under misleading prompts.

**6. Ideal dataset, independent unit & metric**

Fluent Speech Commands with verified activation/deactivation intents. Independent unit is speaker. Measure action inversion rate, confidently incorrect action rate, Brier score and risk at fixed coverage. Include partially erased commands in the main evaluation.

**7. Deadliest baselines & honest death prediction**

Context-free MAP decoding, simple decoder-state reset, opposite-prompt Bayesian averaging, silence filling, single-sample decoding and isolated-word recognition. Sender bypass is one action-polarity bit or the complete intent tuple.

**Likely death:** Resetting the textual context may eliminate nearly all excess hallucinations. The mechanism earns relevance only if susceptibility detects unreliable decisions while retaining useful context on recoverable commands.

---

## Proposal 3 — Frustrated Triangles as Hallucination Detectors in Visual Language Models

**1. Source discipline & 3-minute scientific question**

**Statistical mechanics and mathematical voting theory — frustration and probabilistic ranking consistency.** Can contradictions among individually confident visual judgments reveal which factual answers are unreliable without accessing ground truth?

**2. Concrete phenomenon or falsifiable prediction**

A VLM may confidently report that object A is closer than B, B closer than C, and C closer than A.

For coherent probabilistic depth rankings, pairwise probabilities must satisfy

\[
1\leq p_{AB}+p_{BC}+p_{CA}\leq2.
\]

Predict that edges participating in strongly violated triangles have elevated factual error even after matching individual answer confidence.

**3. Competing explanations**

- **H1 — Localized frustration.** Hallucinated relations create identifiable contradictions with otherwise coherent neighboring judgments.
- **H2 — Shared systematic bias.** The receiver constructs a globally consistent but incorrect scene interpretation. Contradictions primarily reflect ordinary uncertainty.

**4. Decisive single-variable intervention**

Extract all pairwise depth probabilities among six marked locations. Compute each edge’s mean triangle violation magnitude.

- **Treatment:** Assign each answer its actual frustration score.
- **Control:** Permute frustration scores among confidence-matched edges within the same scene.

Both arms reuse exactly the same VLM outputs and calculations. Only the association between an answer and its contradiction evidence changes.

**5. Cheapest fail-fast falsifier**

- Frozen model `Qwen/Qwen2.5-VL-3B-Instruct`
- 24 RGB-D scenes, six locations per scene, 15 pairs, reversed marker assignments, forced-choice token scoring.
- **Budget:** Hard stop at 15 A800 GPU-min.
- **Kill:** Fewer than 10% of triangles violate the bounds by 0.1, or genuine frustration fails to improve error-detection AUROC by 0.05 over confidence alone.

**6. Ideal dataset, independent unit & metric**

NYU Depth V2 with sensor-derived depth ordering, excluding invalid measurements and near-ties. Independent unit is physical scene. Primary metrics are depth-order factual accuracy, error-detection AUROC, selective risk and calibration error.

**7. Deadliest baselines & honest death prediction**

Single-query MAP, marker-swap averaging, confidence rejection, ROI cropping, Bradley–Terry fitting, exact Bayesian averaging over all \(6!=720\) rankings and a frozen monocular-depth specialist. Sender bypass is a depth-ranking permutation requiring only 10 bits for six locations when reliable ordering is available.

**Likely death:** Systematically wrong rankings can have zero frustration. Exact ranking inference or a depth specialist may dominate. The strongest surviving contribution would be a transferable reliability diagnostic for relational questions lacking specialist models.

---

## Panelist B Recommendation

| Priority | Proposal | Scientific upside | Principal existential threat |
|---|---|---|---|
| **1** | Independent photon verification | Statistically grounded evidence for distinguishing observation-supported generative details | Full-observation inference |
| **2** | Frustrated relational triangles | Ground-truth-free detection of confident factual errors | Coherent systematic hallucination |
| **3** | Acoustic restoration susceptibility | Causal evidence of perceptual completion in pretrained speech receivers | Simple context reset |

**I would advance Proposal 1 first.** Poisson thinning supplies an explicit independence argument, a tightly controlled intervention and a direct opportunity to falsify whether generative factual errors are observationally detectable.

All numerical thresholds are proposed screening criteria. GPU budgets are experimental caps, not measured runtimes.