# R26-D — Cross-Domain Mechanism Transfer

Four independent, untested proposals spanning streaming video, neural speech, satellite imaging, and interactive agents. Each specifies a falsifiable mechanism, an explicit communication budget, and an inexpensive experiment capable of killing the idea. No local data, checkpoints, or prior experimental results are assumed.

## R26-D1 — Breaking Temporal Aliasing Through Astronomical Observation Scheduling

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

Astronomers use irregular observation schedules to distinguish periodic phenomena that become indistinguishable under regular sampling.

Transfer this principle to bandwidth-constrained streaming video. At **four 4-KiB frame packets per second**, a deterministic sampling schedule designed to suppress temporal aliases should improve repetitive-action counting over uniform sampling and random jitter. The receiver extracts frozen DINOv2 embeddings and estimates periodicity using timestamp-aware spectral analysis.

**2. Two Competing Explanations**

- **H1 — Spectral alias suppression.** The sampling schedule determines whether competing action frequencies remain distinguishable.
- **H2 — Local motion preservation.** Improvements arise because irregular schedules occasionally preserve closely spaced frames containing useful motion information.

**3. Decisive Discriminating Intervention**

Normalize video to 24 fps. Compare repeated interframe-gap sequences:

- Schedule A — `[4,8,4,8,4,8]`
- Schedule B — `[4,4,4,8,8,8]`

Both have identical packet counts, gap histograms, average sampling rates, and maximum gaps. Their spectral windows differ.

Sweep playback speed across predicted alias frequencies. H1 predicts frequency-specific performance differences aligned with the spectral windows. H2 predicts approximately equivalent performance.

**4. Cheapest Lethal Counterexample / Strong Baseline**

Uniform low-resolution video at a higher frame rate under identical total bytes, random stratified sampling, and sender-side motion-energy transmission. Kill the proposal if straightforward temporal downscaling dominates or performance differences fail to track spectral-window predictions.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Dataset:** RepCount-A, with Countix for external validation.
- **Independent units:** Original source videos, grouping all speed variants together.
- **Metrics:** Normalized repetition-count MAE, off-by-one accuracy, and alias-frequency error rate versus transmitted bits.

---

## R26-D2 — Exploiting the Auditory Continuity Illusion for Neural Speech Recovery

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

Auditory neuroscience studies phonemic restoration, where listeners perceptually reconstruct missing speech when an interruption plausibly masks the underlying sound.

Test whether pretrained neural speech recognizers exhibit an analogous mechanism. Under **16-kbps Opus, 20-ms packets, and 60–160-ms burst erasures**, inserting locally calibrated masking noise into erased intervals should improve frozen Whisper recognition without additional transmitted bits.

**2. Two Competing Explanations**

- **H1 — Masking-induced linguistic restoration.** Plausible acoustic occlusion encourages contextual reconstruction of missing linguistic content.
- **H2 — Generic acoustic stabilization.** Improvements arise from smoother signal boundaries or reduced feature-distribution mismatch.

**3. Decisive Discriminating Intervention**

Cross two experimentally controlled factors:

- Masking noise below versus above the estimated local speech-masking threshold.
- Linguistically informative versus uninformative surrounding context, preserving the target word and its immediate acoustic neighborhood.

Match boundary envelopes and independently control filler energy and spectral shape.

H1 predicts a context-dependent restoration benefit concentrated around plausible masking conditions. H2 predicts improvements primarily explained by acoustic continuity.

**4. Cheapest Lethal Counterexample / Strong Baseline**

Native Opus packet-loss concealment, waveform repetition, cross-faded interpolation, and conventional comfort noise. Kill the mechanism if energy-matched generic fillers perform equally well or improvements primarily increase plausible but incorrect word substitutions.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Dataset:** LibriSpeech test-clean and test-other.
- **Independent units:** Speakers, with utterances and erasure realizations nested within speakers.
- **Models:** Frozen Whisper and wav2vec 2.0 ASR systems.
- **Metrics:** WER, erased-word recovery accuracy, incorrect contextual substitutions, and insertion rate.

---

## R26-D3 — Percolation-Critical Bit Allocation for Satellite Road Reconstruction

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

Statistical physics studies percolation transitions in which a small number of occupied or missing connections radically changes global connectivity.

Apply this mechanism to satellite imagery transmission. Under a **0.10-bpp base image plus a 0.02-bpp refinement budget**, prioritize image patches whose uncertain road segments could change large-scale network connectivity.

A DINOv2-backed road segmentation model estimates candidate connections. The sender ranks refinements by their predicted effect on downstream route accessibility.

**2. Two Competing Explanations**

- **H1 — Connectivity criticality.** Semantic utility concentrates around connections capable of merging otherwise separated road components.
- **H2 — Ordinary segmentation uncertainty.** Apparent benefits arise because those patches contain difficult, visually ambiguous road pixels.

**3. Decisive Discriminating Intervention**

Construct paired routing evaluations using identical compressed imagery and candidate refinement patches. Change only the externally known road network surrounding the image region, introducing or removing available detour connections.

This changes a candidate road segment's global importance while preserving its local appearance, segmentation uncertainty, and coding cost.

H1 predicts that the preferred refinement patch switches when detour availability changes. H2 predicts approximately unchanged priorities.

**4. Cheapest Lethal Counterexample / Strong Baseline**

JPEG2000 or learned image compression with entropy-ranked region refinement, simple graph-bridge prioritization, and direct transmission of a vectorized road graph under identical total bytes.

Kill the proposal if elementary graph-bridge detection captures the entire gain or direct graph transmission consistently dominates.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Dataset:** SpaceNet 3 Road Network Detection.
- **Independent units:** Geographically disjoint regions, with city-held-out evaluation.
- **Metrics:** Average Path Length Similarity (APLS), reachable origin–destination fraction, shortest-path distortion, and unusable-route frequency.
- **Diagnostic:** Measure whether gains concentrate near estimated connectivity transitions.

---

## R26-D4 — Motor Efference Copies for Bandwidth-Limited GUI Agents

**1. Source Discipline Principle & Core Semantic-Comm Prediction**

Motor neuroscience proposes that an efference copy of an outgoing action enables prediction of its sensory consequences, concentrating attention on unexpected outcomes.

Transfer this mechanism to remote GUI agents. A shared forward model predicts the next screen from the previously reconstructed screen and issued action. The sender communicates visually meaningful discrepancies between predicted and observed outcomes.

Under **4 KiB per interaction, 150-ms feedback latency, and 5% packet erasure**, action-conditioned prediction should improve closed-loop task completion for a frozen Qwen2.5-VL-7B-Instruct agent.

**2. Two Competing Explanations**

- **H1 — Sensorimotor prediction.** Communication efficiency comes from anticipating predictable action consequences and explicitly correcting unexpected outcomes.
- **H2 — Spatial attention.** Benefits arise because post-action screen changes typically occur near the clicked or typed region.

**3. Decisive Discriminating Intervention**

Replay identical recorded GUI transitions under three prediction conditions:

- Correct action history.
- Permuted action semantics with preserved interaction coordinates.
- Coordinate-only prediction.

Then introduce controlled execution failures, including dropped clicks and incorrect text insertion, during closed-loop evaluation.

H1 predicts a specific dependence on correct action semantics and improved recovery from unexpected execution outcomes. H2 predicts that coordinate-preserving permutations retain most of the benefit.

**4. Cheapest Lethal Counterexample / Strong Baseline**

Frame differencing, click-centered crops, conventional interframe compression, and a one-bit action acknowledgment combined with residual updates.

Kill the proposal if acknowledgment plus ordinary frame differencing matches action-conditioned prediction at equal bandwidth and latency.

**5. Ideal Public Data & Task-Faithful Evaluation Metric**

- **Environment:** Public MiniWoB++ through BrowserGym.
- **Independent units:** Task templates and independently generated episodes, with held-out templates.
- **Metrics:** Task success rate, transmitted bytes per successful episode, interaction count, execution-failure recovery rate, and completion latency.
- **Protocol:** Pixel-only observation, with identical initial-screen costs and action-history access across methods.

---

## Comparative Research Prioritization

| Candidate | Imported discipline | Distinctive mechanism | First decisive experiment | Research risk |
|---|---|---|---|---|
| R26-D1 | Observational astronomy | Temporal alias suppression | Matched-gap schedule crossover | Medium |
| R26-D2 | Auditory neuroscience | Perceptual restoration | Masking × linguistic context | High |
| R26-D3 | Statistical physics | Connectivity transitions | Counterfactual detour availability | Medium |
| R26-D4 | Motor neuroscience | Action-conditioned sensory prediction | Action-semantic permutation | Medium–high |

**Recommended first investigation — R26-D1.** Its central prediction is mathematically testable, its intervention tightly controls communication resources, and its initial experiment requires no model training.

**Highest potential application impact — R26-D4.** It directly connects communication efficiency to successful interactive behavior.

**Strongest scientific imaging candidate — R26-D3.** Its counterfactual intervention cleanly separates downstream structural importance from local visual uncertainty.

These are prospective research hypotheses. Novelty, dataset suitability for the proposed interventions, and empirical advantages remain unverified.