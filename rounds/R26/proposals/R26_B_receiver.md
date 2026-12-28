# R26-B — Cross-Domain Mechanism Transfer
### Generative & Multimodal Receivers

All four candidates are prospective hypotheses. No local datasets, checkpoints, or experimental results are assumed.

**Shared experimental contract.** Match transmitted rate, channel realizations, available observations, and inference budgets. Every candidate must confront a posterior-mean/MMSE receiver, a single-pass temperature-scaled receiver, and conventional fidelity endpoints (PSNR, MS-SSIM, LPIPS where applicable). Evaluate semantic decisions from both reconstructed outputs and posterior marginals. Estimate uncertainty over independent source units, treating repeated corruptions and decoding seeds as nested measurements.

---

## R26-B1 — Counterfactual Null-Space Auditing

**Source discipline — Inverse problems and partial identification**

1. **Source Discipline Principle & Core Generative-Receiver Prediction**

   Inverse problems distinguish properties identifiable from measurements from properties determined by regularization. For a generative receiver, search for competing reconstructions that reverse a semantic fact while maintaining comparable observation likelihood.

   **Prediction:** The existence of an observation-compatible factual alternative predicts confident hallucination beyond posterior sampling variance. An ambiguity-aware receiver can selectively withhold unsupported attributes while preserving identifiable ones.

2. **Two Competing Explanations**

   - **H1 — Structural non-identifiability.** The generator confidently collapses onto one interpretation of an observationally ambiguous fact.
   - **H2 — Ordinary uncertainty miscalibration.** Posterior dispersion and calibrated confidence already capture the relevant ambiguity.

3. **Decisive Discriminating Intervention**

   Construct paired scenes differing only in one object's color. Use a controlled progressive representation with separate geometry and chromatic information. Erase the distinguishing chromatic component, then progressively restore it while holding geometry fixed.

   Compare likelihood-constrained counterfactual search against equal-compute independent posterior sampling, matching initial confidence and sample disagreement.

   **Discriminator:** H1 predicts additional hallucination detection from counterfactual feasibility, concentrated where distinguishing evidence is absent and disappearing when it returns.

4. **Cheapest Lethal Counterexample / Strong Baseline**

   Enumerate the exact posterior over a small, known scene inventory under the same corruption model. Compare exact attribute marginals, MMSE reconstruction, temperature scaling, and posterior-sample disagreement.

   Kill the proposal if counterfactual feasibility adds no predictive value beyond accessible posterior uncertainty, or predominantly discovers negligible-probability alternatives that degrade selective accuracy.

5. **Ideal Public Data & Task-Faithful Evaluation Metric**

   - **Data:** [CLEVR and CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/), with ground-truth object attributes, locations, relationships, and executable question programs. Generate controlled counterfactual twins using the public scene specification.
   - **Primary metric:** Unsupported attribute error at fixed factual coverage, stratified by experimentally established identifiability.
   - **Secondary:** Attribute Brier score, risk–coverage AUC, identifiable-fact retention, standard image fidelity.
   - **Independent unit:** Original scene graph, grouping all counterfactual twins, associated questions, and channel repetitions.

---

## R26-B2 — Hysteresis Detection in Iterative Generative Decoding

**Source discipline — Nonlinear dynamical systems and bifurcation theory**

1. **Source Discipline Principle & Core Generative-Receiver Prediction**

   Multistable dynamical systems can retain different states under identical terminal conditions because their trajectories crossed different attraction basins.

   **Prediction:** Iterative video receivers exhibit semantic hysteresis during progressive evidence integration. An incorrect early object association can survive the arrival of corrective evidence. Detecting hysteresis and selectively restarting unstable object representations should reduce persistent identity errors.

2. **Two Competing Explanations**

   - **H1 — Basin trapping.** Early decoding decisions create persistent, path-dependent semantic attractors.
   - **H2 — Insufficient convergence.** Apparent path dependence results from finite iteration budgets, stochastic sampling, or inadequate numerical convergence.

3. **Decisive Discriminating Intervention**

   Select sequences containing visually similar objects undergoing occlusion or crossing. Construct two complementary evidence groups favoring alternative identity assignments.

   Run forward and reverse evidence-weight sweeps, preserving identical terminal observations, initialization conventions, and coupled randomness. Increase settling iterations at each weight and measure the separation between the resulting identity trajectories.

   Compare object-selective restart with equal-compute extra iterations and unconditional restart.

   **Discriminator:** H1 predicts a reproducible hysteresis loop that persists under slower sweeps and contracts following targeted state reset. H2 predicts contraction through ordinary convergence alone.

4. **Cheapest Lethal Counterexample / Strong Baseline**

   Begin with two-object synthetic crossings and a deterministic iterative decoder. Compare posterior-mean video reconstruction, Bayesian identity smoothing, temperature-scaled identity predictions, and equal-budget multistart inference.

   Kill the proposal if sufficiently converged decoding eliminates path dependence or if unconditional multistart achieves equivalent semantic recovery.

5. **Ideal Public Data & Task-Faithful Evaluation Metric**

   - **Data:** [Kubric MOVi](https://github.com/google-research/kubric/blob/main/challenges/movi/README.md), with persistent instance identifiers, segmentation masks, object trajectories, and visibility metadata.
   - **Primary metric:** Post-occlusion identity-switch probability conditional on correct pre-occlusion association.
   - **Mechanistic metric:** Integrated forward–reverse difference in identity posterior probability across evidence weights.
   - **Secondary:** Identity recovery latency, IDF1, temporal reconstruction consistency, standard video-frame fidelity.
   - **Independent unit:** Independently generated physical scene or simulation seed, grouping all frames, objects, and evidence schedules.

---

## R26-B3 — Minimal-Conflict Repair for Generative Document Receivers

**Source discipline — Automated program repair and model-based diagnosis**

1. **Source Discipline Principle & Core Generative-Receiver Prediction**

   Program diagnosis identifies minimal sets of statements responsible for violated constraints and repairs those statements while preserving unaffected behavior.

   **Prediction:** A multimodal receiver reconstructing corrupted documents can localize factual hallucinations by identifying minimal conflicting field sets, then reopening only the implicated visual and textual tokens for observation-conditioned regeneration.

2. **Two Competing Explanations**

   - **H1 — Localized causal corruption.** A small number of erroneous decoded fields propagate contradictions across otherwise reliable document content.
   - **H2 — Generic structured regularization.** Improvements arise entirely from enforcing arithmetic or schema consistency, independent of conflict localization.

3. **Decisive Discriminating Intervention**

   Construct matched receipt corruptions affecting either one causally influential field or several unrelated fields at equal transmitted rate and approximately matched initial OCR error.

   Compare minimal-conflict repair against global constrained decoding, confidence-based token repair, and random repair with identical regeneration budgets.

   Include deliberately constructed, arithmetically consistent but factually incorrect receipts as negative controls. Apply constraints only to receipts whose applicable arithmetic relationships are verified from clean annotations.

   **Discriminator:** H1 predicts superior recovery of the original erroneous field and fewer collateral edits, particularly under sparse influential corruption. Consistency alone should fail on the negative controls.

4. **Cheapest Lethal Counterexample / Strong Baseline**

   Enumerate a small candidate lattice for each numeric field and perform exact likelihood-weighted constrained inference. Include MMSE-plus-OCR, temperature-scaled OCR, and global constrained maximum-posterior decoding.

   Kill the proposal if exact structured inference or simple low-confidence token replacement matches factual recovery and collateral preservation, or if repair increases internally consistent hallucinations.

5. **Ideal Public Data & Task-Faithful Evaluation Metric**

   - **Data:** [CORD](https://github.com/clovaai/cord), with receipt text, field categories, bounding coordinates, row identifiers, quantities, unit prices, and transaction amounts.
   - **Primary metric:** Exact recovery of corrupted factual fields at a fixed maximum rate of damage to initially correct fields.
   - **Secondary:** Transaction-level exact match, incorrect-but-consistent output rate, repair precision, character error rate, standard image fidelity.
   - **Independent unit:** Original receipt, with merchant/template-disjoint evaluation wherever identifiable. Group all synthetic corruptions of each receipt.

---

## R26-B4 — Bayesian Causal Binding for Multimodal Receivers

**Source discipline — Multisensory psychophysics and Bayesian causal inference**

1. **Source Discipline Principle & Core Generative-Receiver Prediction**

   Human multisensory perception can infer whether observations originate from a common cause before combining them. Reliability alone is insufficient when individually trustworthy modalities describe different events.

   **Prediction:** A multimodal generative receiver that explicitly marginalizes over common-source and separate-source hypotheses will reduce cross-modal factual substitution under packet misassociation, temporal displacement, and asymmetric corruption.

2. **Two Competing Explanations**

   - **H1 — Erroneous causal binding.** Hallucinations arise because the receiver incorrectly assumes that both modalities describe the same underlying fact.
   - **H2 — Reliability misweighting.** A sufficiently calibrated reliability-aware fusion rule explains the errors without a separate causal-binding variable.

3. **Decisive Discriminating Intervention**

   Construct paired spoken-digit and handwritten-digit observations under experimentally controlled common-source and independent-source generation.

   Independently manipulate modality quality, semantic agreement, and an observable temporal correspondence cue. Include independent pairs that coincidentally contain the same digit. Counterbalance cue validity and hold unimodal evidence fixed during cue interventions.

   Require the receiver to reconstruct each modality's original digit separately.

   **Discriminator:** H1 predicts that changing correspondence evidence selectively alters cross-modal influence, even at fixed unimodal confidence. The effect should track cue validity and reverse when its statistical meaning reverses.

4. **Cheapest Lethal Counterexample / Strong Baseline**

   Start with ten-class calibrated unimodal likelihood vectors and an analytically specified pairing process. Compare exact Bayesian causal inference, joint posterior-mean reconstruction, temperature-scaled fusion, reliability-weighted product-of-experts, and a learned fusion gate receiving identical cues.

   Kill the proposal if a calibrated flexible gate matches substitution risk and calibration across held-out pairing probabilities and cue-validity shifts, leaving no measurable benefit from explicit causal decomposition.

5. **Ideal Public Data & Task-Faithful Evaluation Metric**

   - **Data:** [AudioMNIST](https://github.com/soerenab/AudioMNIST) and [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2B), providing independently labeled spoken and handwritten digits. Pairing provenance and correspondence cues are experimentally generated ground truth.
   - **Primary metric:** Cross-modal substitution probability on conflicting independent-source pairs, measured at matched common-source recognition accuracy.
   - **Secondary:** Per-modality factual accuracy, common-cause Brier score, joint negative log-likelihood, image fidelity, and audio reconstruction fidelity.
   - **Independent unit:** Original speaker and handwriting contributor, with disjoint contributor partitions and clustered evaluation accounting for reused source observations.

---

### Comparative Research Positioning

| Candidate | Imported mechanism | Distinct failure mode | Decisive observable |
|---|---|---|---|
| R26-B1 | Partial identification | Confident unsupported attributes | Counterfactual feasibility beyond posterior dispersion |
| R26-B2 | Dynamical hysteresis | Persistent iterative identity errors | Nonvanishing forward–reverse trajectory separation |
| R26-B3 | Minimal-conflict diagnosis | Propagated structured hallucinations | Factual repair with minimal collateral damage |
| R26-B4 | Bayesian causal binding | Cross-modal factual substitution | Correspondence-dependent fusion at fixed reliability |

**Recommended first falsification experiment:** R26-B4 offers the cheapest analytically tractable test. **R26-B2** offers the most distinctive mechanism for investigating iterative generative-receiver instability, provided its hysteresis survives rigorous convergence controls. These are prospective research judgments, with no empirical ranking assumed.