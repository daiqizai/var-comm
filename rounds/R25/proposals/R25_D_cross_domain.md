# R25-D — Cross-Domain Mechanism Transfer

Four independent research directions, each built around a different mathematical mechanism, a falsifiable prediction, and an inexpensive experiment that could terminate the direction early.

All four are clean-room proposals. No local files, checkpoints, or experimental results were inspected or assumed. Public dataset availability and relevant scientific mechanisms were checked against external sources. All predicted improvements remain hypotheses.

---

## R25-D1 — Perceptual Cue Trading for Semantic Speech Communication

**Can a speech decoder preserve intended meaning by deliberately exaggerating an acoustic feature that survived transmission?**

### 1. Source Discipline Mechanism & Core Semantic-Comm Prediction

**Source discipline — Cognitive science and speech psychophysics.**

Human listeners combine multiple acoustic cues when interpreting prosody. Pitch, duration, and intensity can contribute differently to the same linguistic judgment, with substantial variation between listeners. [Jasmin et al., 2019](https://labs.la.utexas.edu/holtlab/files/2024/07/2019_JasminDickHoltTierney2019.pdf)

Model a listener's interpretation of contrastive focus through

\[
P(y=1\mid x,u)=\sigma(w_u^\top x+b_u),
\qquad x=(F_0,D,I),
\]

where \(w_u\) represents listener-specific perceptual weights.

Suppose transmission damages pitch information. A generative speech decoder could compensate by modifying duration to approximately preserve the original perceptual decision variable.

\[
w_{u,D}\Delta D\approx-w_{u,F_0}\Delta F_0.
\]

**Prediction.** Under severe bandwidth constraints, deliberately less faithful acoustic reconstruction can produce more faithful linguistic interpretation. The optimal compensation should depend on the receiver's perceptual weights.

### 2. Two Competing Explanations

- **H1 — Perceptual compensation.** Cross-feature substitution preserves meaning because listeners integrate redundant acoustic evidence.
- **H2 — Generic prominence enhancement.** Any increase in acoustic prominence improves comprehension, independently of individual cue weights or which information was lost.

### 3. Decisive Discriminating Intervention

Estimate listener-specific cue weights using a separate calibration experiment. Then independently manipulate transmitted pitch and duration information while fixing the linguistic content, bitrate, and decoder architecture.

Compare four reconstruction conditions.

- Faithful reconstruction of surviving cues.
- Compensation using the correct listener's weights.
- Compensation using another listener's weights.
- Equal-magnitude generic prominence enhancement.

**Decisive signature.** A crossover interaction between listener preference, erased acoustic dimension, and compensation direction. H1 predicts that the same reconstructed utterance can benefit one listener while harming another in a predictable manner.

Use previously unseen speakers and sentences for the evaluation.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Transmit a binary focus-location label alongside an ordinary low-rate speech codec, then apply rule-based prosody synthesis.

Also compare against fixed pitch-duration redundancy and a population-average compensation rule.

**Kill criterion.** If the binary-label baseline matches the proposed system across unseen speakers, or personalization produces no reproducible interaction with perceptual weights, the central research justification becomes weak.

### 5. Ideal Data & Evaluation Metric

- **Dataset:** [English Prosody Dataset](https://osf.io/pkrh8/), containing recordings from six voice actors, 47 contrastive-focus pairs and 42 phrase-boundary pairs, with controlled acoustic morphs. [Dataset paper](https://www.cambridge.org/core/journals/studies-in-second-language-acquisition/article/english-prosody-dataset-for-investigating-english-prosody-acquisition/C34ABF542C27BB6406A68898754FB841)
- **Independent source units:** Lexically matched sentence pairs crossed with speakers. Acoustic morphs from the same recording remain grouped. Human listeners constitute a separate sampling dimension.
- **Primary metric:** Human accuracy in recovering intended focus or syntactic interpretation at fixed transmitted bits per utterance.
- **Secondary metrics:** Individual interpretation error, semantic accuracy versus bitrate, naturalness MOS, WER and acoustic distortion.

New listener judgments would be required. The public recordings provide the controlled stimuli.

---

## R25-D2 — Correlation-Preserving Transmission of Executable Documents

**Can a compressed spreadsheet remain computationally trustworthy even when many of its numerical values are inaccurate?**

### 1. Source Discipline Mechanism & Core Semantic-Comm Prediction

**Source discipline — Numerical verification and abstract interpretation.**

[Affine arithmetic](https://www.ic.unicamp.br/en/~stolfi/EXPORT/projects/affine-arith/) represents uncertain quantities using shared symbolic error variables.

\[
\tilde{x}_i=a_{i0}+\sum_j a_{ij}\epsilon_j,
\qquad \epsilon_j\in[-1,1].
\]

Shared symbols preserve dependencies between uncertain quantities. Consider two spreadsheet outputs

\[
A=x+a,\qquad B=x+b.
\]

Even if \(x\) is reconstructed imprecisely, preserving its shared occurrence allows cancellation in

\[
A-B=a-b.
\]

An independent reconstruction of \(A\) and \(B\) can destroy this property.

**Prediction.** A document codec that jointly represents numerical values and their dependency structure can preserve downstream decisions, arithmetic relationships and editable behavior at substantially lower rates than independent cell reconstruction.

### 2. Two Competing Explanations

- **H1 — Dependency preservation.** Shared reconstruction errors protect downstream computations through algebraic cancellation and common provenance.
- **H2 — Ordinary compression efficiency.** Improvements arise from exploiting repeated values, predictable formulas and low-entropy numerical residuals.

### 3. Decisive Discriminating Intervention

Construct paired spreadsheet workloads with identical displayed values, marginal quantization errors, formula depth and transmitted bit budgets.

- **Shared-dependency condition:** Multiple outputs reference the same uncertain input.
- **Independent-dependency condition:** Replace that input with separately editable copies initialized to identical values.

Apply controlled input edits after transmission and evaluate previously undisclosed downstream queries.

Additionally, permute the assignment of shared error symbols while preserving their marginal distributions.

**Decisive signature.** H1 predicts a selective advantage on cancellation-sensitive computations that disappears when true dependencies are broken. The advantage should track symbolic dependency structure even when cell-level reconstruction accuracy remains constant.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Serialize the original formula graph losslessly, entropy-code primitive numerical inputs, and recompute every derived cell at the receiver.

Add conventional delta coding and value deduplication.

**Kill criterion.** If this straightforward representation matches the proposed method's decision accuracy and execution fidelity across the rate range, a learned dependency-aware codec has little justification.

The scientifically interesting regime would be one where preserving every primitive value exactly is unaffordable.

### 5. Ideal Data & Evaluation Metric

- **Dataset:** [Enron Spreadsheet Corpus](https://gitlab.com/rsheets/enron_corpus), supported by the [original corpus analysis](https://www.felienne.com/archives/3634). The collection contains over 16,000 distinct spreadsheets by file hash.
- **Controlled extension:** [Modified EUSES Corpus](https://spreadsheets.sai.tugraz.at/index.php/corpora-for-benchmarking/euses/) provides spreadsheets with injected formula faults and identified affected outputs.
- **Independent source units:** Workbooks grouped by template and version lineage. Individual cells and generated queries are repeated observations within workbooks.
- **Primary metric:** Fraction of downstream decisions preserved following unseen input edits, at fixed bits per workbook.
- **Secondary metrics:** Threshold-crossing error, ranking inversion rate, numerical execution error, certified decision coverage and false-certification rate.

The evaluation would generate reproducible edit-and-query workloads from real workbook dependencies. The original datasets do not supply those interactive workloads directly.

---

## R25-D3 — Contact-Mode-Preserving Semantic Communication for Robotic Manipulation

**Does a robot need an accurate motion command, or does it primarily need a command that stays within the correct physical contact regime?**

### 1. Source Discipline Mechanism & Core Semantic-Comm Prediction

**Source discipline — Robotic manipulation and nonsmooth mechanics.**

In planar pushing, a **motion cone** separates pusher velocities that produce sticking contact from velocities that produce sliding contact. Its geometry depends on friction, contact location and object mechanics. [Lynch et al., Mechanics of Pushing](https://publications.ri.cmu.edu/storage/publications/pub_files/pub2/lynch_kevin_1992_2/lynch_kevin_1992_2.pdf)

Represent the intended sticking region as

\[
\mathcal C(s)=
\{v\mid A(s)v\geq0\},
\]

where \(s\) describes the physical contact state.

Define the directional margin to the nearest contact-mode boundary as

\[
m(s,v)=\min_i\frac{a_i(s)^\top v}{\|a_i(s)\|}.
\]

A remote visuomotor policy transmits compressed action sequences. A physics-aware source codec allocates precision according to the probability that quantization or packet loss changes the intended contact mode.

**Prediction.** Two action reconstructions with identical Euclidean error can produce radically different manipulation outcomes. Additional transmission precision should be disproportionately valuable near contact-mode boundaries.

### 2. Two Competing Explanations

- **H1 — Contact-mode transition.** Communication errors become especially destructive when they move an action across a sticking/sliding boundary.
- **H2 — Smooth control sensitivity.** Performance degradation is explained by conventional action distortion and local trajectory sensitivity.

### 3. Decisive Discriminating Intervention

At matched physical states, construct pairs of action perturbations with equal magnitude and approximately equal predicted smooth trajectory error.

- One perturbation crosses the estimated motion-cone boundary.
- The other remains within the original contact regime.

Repeat while changing friction or contact position, thereby moving the physical boundary independently of the nominal transmitted command.

Evaluate one-step effects and closed-loop manipulation trajectories.

**Decisive signature.** The location of excess task failure should move with the experimentally manipulated physical boundary. A fixed action-space sensitivity explanation cannot account for that movement once smooth sensitivity has been controlled.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Compare against:

- Uniform scalar quantization of action coordinates.
- Predictive delta coding with standard FEC.
- Greedy bit allocation using the local dynamics Jacobian.
- A hand-engineered contact-mode label plus coarsely quantized action magnitude and direction.

**Kill criterion.** If a simple mode label and scalar quantizer achieve comparable closed-loop performance, or crossing the proposed boundary produces no excess task loss after controlling for smooth sensitivity, the learned mechanism loses its scientific advantage.

### 5. Ideal Data & Evaluation Metric

- **Real physical dataset:** [MIT MCube Planar Pushing Dataset](https://mcube.mit.edu/push-dataset/index.html), containing measured object motion, pusher motion and interaction forces across different surfaces, shapes, contact locations and pushing directions.
- **Closed-loop evaluation:** [Push-T demonstrations](https://huggingface.co/datasets/lerobot/pusht) and the [Gym-PushT simulator](https://github.com/huggingface/gym-pusht/), with controlled modifications to contact parameters for intervention experiments.
- **Independent source units:** Complete physical pushes and independently initialized manipulation episodes. Hold out object–surface combinations and initial configurations.
- **Primary metric:** Closed-loop task success or final target coverage at fixed transmitted bits per second and action deadline.
- **Secondary metrics:** Unintended contact-mode transitions, object pose error, recovery time, displacement error and tail failure probability.

The physical dataset supports mechanism identification. New simulated rollouts are necessary for causal communication interventions and closed-loop evaluation.

---

## R25-D4 — Forcing Sets for Identity-Preserving Video Communication

**Can transmitting one strategically selected identity correspondence resolve an entire group of visually ambiguous moving objects?**

### 1. Source Discipline Mechanism & Core Semantic-Comm Prediction

**Source discipline — Combinatorial mathematics and perfect-matching theory.**

A *forcing set* is a subset of edges belonging to a perfect matching whose inclusion uniquely determines the entire matching. Such a set must intersect every alternating cycle of the matching. [Forcing-number theory](https://www.sciencedirect.com/science/article/pii/S0166218X22003614)

Consider a receiver reconstructing video across an interval of packet loss or aggressive temporal subsampling. It detects objects before and after the missing interval but cannot reliably establish their identities.

Represent candidate associations as a bipartite graph

\[
G=(U,V,E).
\]

Let \(M\) denote the sender's estimated matching. Its minimum forcing-set size is

\[
f(G,M)=
\min_{S\subseteq M}
\{|S|:\ M\text{ is the unique perfect matching containing }S\}.
\]

The sender transmits selected identity correspondences alongside compressed video tokens. The receiver propagates these constraints through the association graph.

**Prediction.** The communication cost of resolving identity ambiguity should depend strongly on the topology of competing associations. Scenes with identical numbers of objects and identical local association uncertainty can require dramatically different numbers of identity anchors.

### 2. Two Competing Explanations

- **H1 — Global combinatorial forcing.** A strategically selected correspondence can eliminate a large family of competing identity assignments through global consistency.
- **H2 — Local uncertainty reduction.** Benefits arise because the sender identifies difficult objects and supplies additional appearance or motion information.

### 3. Decisive Discriminating Intervention

Construct controlled association graphs for eight objects, with exactly two equally plausible candidate matches per object.

| Association structure | Local candidate entropy | Feasible perfect matchings | Minimum identity anchors |
|---|---:|---:|---:|
| One alternating cycle spanning eight objects | 1 bit/object | 2 | 1 |
| Two disjoint cycles spanning four objects each | 1 bit/object | 4 | 2 |
| Four independent pairwise ambiguities | 1 bit/object | 16 | 4 |

Keep the number of objects, local candidate probabilities, available appearance features and communication budget fixed.

Then validate the same relationship on naturally occurring crossing and occlusion events.

**Decisive signature.** H1 predicts sharply different identity recovery curves across the three structures despite identical local uncertainty. An additional experiment should compare graphs with equal numbers of feasible matchings but different distributions of ambiguity across objects, testing which anchor maximizes partial recovery.

### 4. Cheapest Lethal Counterexample / Strong Baseline

Entropy-code the complete association permutation conditional on the receiver's candidate graph.

Also compare against Hungarian matching, greedy uncertainty-based identity updates, periodic identity refreshes and standard tracking-by-detection.

**Kill criterion.** If directly encoding the feasible matching index matches or dominates forcing-set transmission after counting graph synchronization and anchor identifiers, the proposed representation has no intrinsic rate advantage.

The deeper research opportunity concerns uncertain candidate graphs, partial recovery, progressive transmission and unequal consequences of identity errors.

### 5. Ideal Data & Evaluation Metric

- **Dataset:** [DanceTrack](https://github.com/DanceTrack/DanceTrack), containing 100 videos emphasizing visually similar people and diverse motion, with public training and validation annotations.
- **Independent source units:** Complete videos or independent recording sessions. Crossing events and missing-frame intervals remain nested within their source videos.
- **Primary metric:** Association accuracy (AssA) and IDF1 versus total transmitted bits per video.
- **Secondary metrics:** Identity switches following erasure bursts, identity recovery latency, persistent identity error and correct identity recovery per transmitted anchor.
- **Controlled evaluation:** Generate ambiguity graphs separately from natural tracking experiments. Ground-truth identities are used for evaluation and oracle bounds. A deployable sender must infer its own correspondences.

---

## Comparative Research Assessment

| Dimension | R25-D1 | R25-D2 | R25-D3 | R25-D4 |
|---|---|---|---|---|
| Modality | Speech | Executable documents | Embodied control | Interactive video |
| Imported mechanism | Perceptual cue trading | Affine arithmetic | Motion cones | Matching forcing sets |
| Semantic quantity | Listener interpretation | Computational correctness | Physical contact regime | Persistent identity |
| Mathematical structure | Weighted evidence integration | Correlated symbolic uncertainty | Piecewise contact dynamics | Alternating cycles |
| Primary AI component | Generative speech decoder | Structured document codec | Visuomotor action codec | Object-centric video model |
| Most dangerous shortcut | Focus label | Lossless formula graph | Contact-mode label | Permutation entropy coding |
| Initial experiment cost | Low–medium | Low | Medium | Low |
| Main research risk | Listener variability | Classical symbolic compression | Simulator-to-real transfer | Classical matching compression |

### Recommended prioritization

**R25-D3 — Strongest overall PhD direction.** The physical boundary provides an unusually clean causal intervention. It also supports a progression from analytical mechanics to learned action compression, channel-adaptive decisions and closed-loop validation.

**R25-D2 — Strongest unconventional direction.** Executable-document communication introduces a semantic fidelity criterion that can be checked mechanically, including under future edits. Its classical baseline should be tested immediately.

**R25-D4 — Fastest mathematical falsification.** The controlled graph experiment can establish the mechanism with minimal computation. Conditional permutation coding is the critical early competitor.

**R25-D1 — Strongest human-centered generative direction.** The possibility that controlled acoustic distortion improves linguistic fidelity offers a compelling scientific story. Its credibility depends on direct human perceptual evidence.

These rankings reflect prospective research judgment. No experimental superiority or literature-level novelty is claimed.