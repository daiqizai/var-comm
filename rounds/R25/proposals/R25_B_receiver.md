# R25-B — Generative Receiver: Prior–Observation Conflict, Factuality & Uncertainty

Four independent clean-room proposals, each targeting a different failure mechanism. All are prospective hypotheses, with no assumed local datasets, pretrained checkpoints, or experimental results.

---

## R25-B1 — When Better Context Makes a Receiver More Wrong

### 1. Core Phenomenon or Prediction
A generative receiver can reconstruct a more visually coherent scene while becoming **less accurate about an explicitly transmitted object attribute**. This reversal may occur even when the received evidence remains sufficient for a lightweight discriminative decoder to recover that attribute.

The scientific question is whether contextual knowledge can actively suppress recoverable evidence.

### 2. Two Competing Explanations
- **H1 — Learned prior override.** The generator resolves conflicts by favoring statistically familiar attribute combinations over contradictory observations.
- **H2 — Observation bottleneck.** Compression has already eliminated the distinguishing information. Contextual hallucination merely exposes an existing ambiguity.

### 3. Decisive Discriminating Intervention
Train two matched generative receiver adapters with **opposite contextual correlations**, keeping the source encoder, transmitted target features, attribute frequencies, and test observations fixed.

For example, make red cubes predominantly accompany blue spheres in one training distribution and green spheres in the other.

- **H1 predicts** that the direction of reconstruction errors reverses with the learned correlation, including cases where an independent probe reliably recovers the target attribute.
- **H2 predicts** that errors remain concentrated in observations with insufficient distinguishing information. Reversing the prior should have little effect on strongly informative observations.

Verify successful prior manipulation separately using fully masked targets.

### 4. Cheapest Lethal Counterexample / Strong Baseline
A frozen linear or shallow nonlinear attribute classifier operating directly on received features, together with a context-free decoder and a simple CFG sweep.

If the classifier also fails throughout the purported conflict regime, the claim of suppressed recoverable evidence collapses.

### 5. Ideal Data & Evaluation Metric
- **Dataset:** CLEVR, using scene-graph annotations and controlled rendering to construct counterbalanced attribute–context combinations.
- **Independent unit:** Original scene configuration, grouping all counterfactual renders together.
- **Primary metrics:** Attribute error conditional on independently recoverable evidence, prior-reversal effect size, and factual accuracy versus perceptual quality.
- **Evaluation safeguard:** Validate reconstructed attributes with blinded human judgments on a subset.

---

## R25-B2 — Do Early Generative Mistakes Become Self-Fulfilling Evidence?

### 1. Core Phenomenon or Prediction
In a coarse-to-fine visual autoregressive receiver, an incorrect early token can cause **additional factual errors in subsequently decoded regions whose own transmissions are intact**.

Later refinement may make the initial mistake increasingly convincing while spreading its semantic consequences.

### 2. Two Competing Explanations
- **H1 — Autoregressive error propagation.** Later generation treats erroneous earlier predictions as trustworthy evidence and generates compatible downstream content.
- **H2 — Representation entanglement.** Coarse tokens directly encode multiple spatial regions. The apparent propagation arises from their shared influence on the final renderer.

### 3. Decisive Discriminating Intervention
Perform **history-only correction** in a multi-scale receiver.

Inject a controlled early token error. In the intervention branch, supply the correct early token to subsequent autoregressive conditioning while retaining the erroneous token in the final reconstruction pathway. Keep later received packets and sampling randomness identical.

- **H1 predicts** that downstream factual errors substantially decrease despite retaining the original rendering error.
- **H2 predicts** that downstream errors persist because the corrupted coarse representation still enters the renderer.

The intervention separates the causal influence of decoding history from the direct influence of the token representation.

### 4. Cheapest Lethal Counterexample / Strong Baseline
An ordinary hierarchical VQ decoder with no autoregressive feedback, subjected to the same coarse-token corruption.

If it exhibits comparable downstream factual damage, representation entanglement may explain the entire phenomenon.

### 5. Ideal Data & Evaluation Metric
- **Dataset:** Full-number SVHN, using digit identities, ordering, and bounding boxes. Extend to CLEVR for object-count and spatial-relation errors.
- **Independent unit:** Original street-number image or independently generated scene.
- **Primary metrics:** Excess error rate on initially unaffected digits, downstream error distance, sequence exact-match accuracy, and error reduction under history-only correction.
- **Evaluation safeguard:** Measure direct rendering damage separately using reference finer-scale tokens.

---

## R25-B3 — When a Unanimous Generative Receiver Is Still Uncertain

### 1. Core Phenomenon or Prediction
Repeated stochastic reconstruction can produce nearly identical semantic answers while the receiver remains frequently wrong.

The receiver may exhibit **high sample agreement precisely where transmission uncertainty should demand caution**.

### 2. Two Competing Explanations
- **H1 — Missing observation uncertainty.** A hard token decision discards alternative transmission hypotheses. Subsequent sampling captures only uncertainty conditional on that decision.
- **H2 — Intrinsic generative overconfidence.** Even when supplied with correctly weighted observation hypotheses, the conditional generator assigns excessive probability to familiar semantic outcomes.

### 3. Decisive Discriminating Intervention
Construct a controlled ambiguous-token channel with two candidate received code sequences and known posterior weights. This can be implemented through independently paired source packets and a randomized noisy indicator identifying the transmitted member.

Replace hard-decision decoding with **exact marginalization over both candidates**, keeping the conditional generator frozen.

- **H1 predicts** that marginalization largely restores semantic calibration, especially when the two candidates imply different words.
- **H2 predicts** persistent overconfidence after marginalization, including measurable miscalibration when conditioning on the correct packet alone.

The known candidate probabilities remove uncertainty-estimation quality as a confound.

### 4. Cheapest Lethal Counterexample / Strong Baseline
A single-pass semantic classifier with temperature scaling, supplied with packet reliability and candidate disagreement information.

If this inexpensive predictor matches the generative uncertainty estimator across unseen corruption levels, elaborate generative uncertainty modeling loses much of its justification.

### 5. Ideal Data & Evaluation Metric
- **Dataset:** Google Speech Commands v2, using labeled utterances transmitted through a learned discrete speech codec.
- **Independent unit:** Speaker, with speaker-disjoint evaluation and speaker-clustered confidence intervals.
- **Primary metrics:** Word-level Brier score, negative log-likelihood, selective risk–coverage curves, and error rate among predictions exceeding 95% confidence.
- **Critical stratification:** Separate candidate-agreement and candidate-disagreement cases at matched nominal confidence.

---

## R25-B4 — Is Factual Hallucination Actually Required for Perceptual Realism?

### 1. Core Phenomenon or Prediction
Two generative receivers can produce **exactly the same distribution of realistic outputs**, achieve comparable reconstruction distortion, and nevertheless exhibit substantially different factual accuracy.

This raises a fundamental question about whether the observed perception–factuality trade-off is unavoidable or arises from how generators associate plausible reconstructions with individual observations.

### 2. Two Competing Explanations
- **H1 — Fundamental incompatibility.** Under limited information, simultaneously maintaining perceptual realism and low distortion necessarily forces substantial factual errors.
- **H2 — Suboptimal observation–output coupling.** Existing generators assign realistic outputs to inappropriate observations even when a more factually accurate assignment satisfies the same constraints.

### 3. Decisive Discriminating Intervention
Construct a finite-source benchmark with a known transmission model and an exactly enumerable source posterior.

Hold the output image distribution fixed and **reassign reconstruction probabilities across received observations** to minimize expected factual error under the original distortion budget.

This is a diagnostic oracle experiment using a small linear program, with no access to the individual transmitted ground truth during decoding.

- **H1 predicts** little improvement over the original receiver, with a substantial remaining gap from unconstrained factual classification.
- **H2 predicts** substantial factual improvement without changing output realism or exceeding the distortion budget.

A positive result directly demonstrates that the original hallucinations were avoidable under the specified constraints.

### 4. Cheapest Lethal Counterexample / Strong Baseline
Posterior class-MAP decoding followed by selection of a representative image from the predicted class.

If this simple rule already approaches the constrained optimum while maintaining the required output distribution, sophisticated generative assignment mechanisms are unnecessary.

### 5. Ideal Data & Evaluation Metric
- **Dataset:** Fashion-MNIST for exact finite-gallery experiments, followed by CIFAR-10 or annotated CLEVR galleries for richer semantics.
- **Independent unit:** Source image, with repeated experiments over disjoint source galleries.
- **Primary metrics:** Minimum achievable factual error at fixed output marginal and distortion, excess factual error above that optimum, and the remaining gap from Bayes classification error.
- **Evaluation safeguard:** Verify output-distribution equality directly in the finite benchmark. Use perceptual metrics only as supplementary evidence in larger-scale extensions.

---

## Scientific Divergence Summary

| Candidate | Central scientific question | Distinct causal mechanism | Main research contribution |
|---|---|---|---|
| **R25-B1** | Can prior knowledge suppress available facts? | Learned contextual bias | Evidence-sensitive generative reception |
| **R25-B2** | Can a mistake generate further mistakes? | Autoregressive feedback | Causal understanding of iterative decoding errors |
| **R25-B3** | What uncertainty does receiver sampling miss? | Discarded observation uncertainty | Calibrated semantic confidence |
| **R25-B4** | Is hallucination necessary for realism? | Observation–output assignment | Perception–distortion–factuality limits |

**Research prioritization:** B1 offers the clearest initial causal experiment. B2 has the strongest architectural research opportunity. B3 has the most direct relevance to trustworthy semantic communication. B4 offers the deepest foundational question, with the greatest challenge in extending exact results beyond controlled benchmarks.