# R5-A — Three independent Layer 1 research directions

I would organize this research around three fundamentally different failure modes of generative semantic communication.

| Proposal | Fundamental failure | Central scientific object | Research potential |
|---|---|---|---|
| **A1. Noise or Novelty?** | The receiver cannot determine whether to trust an unexpected observation | Conditional information lost during source compression | **Highest priority** |
| **A2. Cross-Scale Semantic Avalanches** | Multiple individually harmless token errors jointly destroy a fact | Non-additive causal interaction between representation scales | **Best fit for VAR expertise** |
| **A3. The Price of One Plausible World** | The most probable individual facts cannot coexist in one reconstruction | Cost of enforcing joint semantic consistency | **Highest conceptual originality, highest risk** |

The common theme is that a generative receiver can produce an excellent-looking, internally plausible, factually incorrect reconstruction. Each proposal identifies a different reason why that happens.

I have checked closely related research and public dataset annotations. I also performed exact finite-alphabet calculations for A1 and A3. Numerical targets for real-image experiments below are proposed falsification thresholds, not measured results.

---

# A1. Noise or Novelty? When Should a Generative Receiver Distrust Its Prior?

## 1. Title & scientific question

**Can a transmitter preserve enough independent evidence about rare source facts for a generative receiver to distinguish genuine novelty from channel corruption, and when is transmitting that evidence more valuable than conventional error protection?**

### Three-minute explanation

Imagine an industrial inspection camera transmitting an image of a box containing six components.

The receiver's generative model has seen thousands of normal boxes. It expects six components.

An unexpected received token suggests that one component is missing.

There are two possibilities.

- A channel error corrupted the representation of a perfectly normal box. The receiver should restore the missing component.
- The component really is missing. Restoring it would conceal the defect.

Both situations can produce the same received tokens, the same low generative likelihood, and the same receiver confidence.

Even a receiver with perfect knowledge of channel noise cannot always distinguish them.

The scientific opportunity lies in discovering **which information must survive the source bottleneck to resolve this ambiguity**.

## 2. Core phenomenon and quantitative prediction

Let

- \(F\) denote a verifiable source fact, such as whether a component is missing.
- \(X\) denote the original image.
- \(Z=Q(X)\) denote its compressed generative representation.
- \(Y\) denote the received representation.
- \(W\) denote an auxiliary description extracted from the original source.

A fundamental distinction arises between two kinds of additional information.

| Additional transmitted information | What it can resolve |
|---|---|
| Parity computed from \(Z\) | Uncertainty about the transmitted representation |
| Evidence extracted from \(X\) before quantization | Potentially both representation errors and source facts discarded by quantization |

For any redundancy \(P\) computed exclusively from \(Z\),

\[
I(F;P\mid Z)=0.
\]

Even perfect recovery of the compressed representation leaves uncertainty

\[
H(F\mid Z).
\]

An independently informative source description can reduce this uncertainty whenever

\[
I(F;W\mid Z)>0.
\]

This gives a precise research boundary. An auxiliary description that merely re-encodes information already available in the clean tokens has no intrinsic advantage over protection of those tokens.

### An exact result from a two-bit experiment

Consider a deliberately minimal model.

- Rare fact probability \(P(F=1)=0.05\).
- A primary source observation \(Z\) has a 4% error probability.
- A weaker secondary observation \(W\) has an 8% error probability.
- The observations are conditionally independent given \(F\).
- The transmitter gets exactly two BSC channel uses.

I enumerated **all 256 deterministic encoders** from the four possible \((Z,W)\) inputs to four possible two-bit codewords. The decoder uses the exact Bayesian posterior.

The objective is expected factual log loss in bits.

| BSC crossover | Send \(Z,W\) | Repeat \(Z,Z\) | Send \(Z,Z\land W\) | Optimal strategy among all 256 |
|---:|---:|---:|---:|---|
| 0.01 | **0.05838** | 0.10943 | 0.06136 | Independent observations |
| 0.05 | 0.09493 | 0.12630 | **0.09108** | Conditional confirmation |
| 0.30 | 0.25147 | **0.24934** | 0.24980 | Repetition |

The middle regime is particularly interesting. The best encoder uses its second bit to confirm an unexpected positive observation.

At crossover probability 0.05, this reduces factual log loss by approximately **28% relative to repetition**, despite perfect receiver calibration and identical channel resources.

This establishes an existence result in a simplified model. It does not establish that real visual representations contain the required complementary evidence.

### Empirical prediction

For a frozen generative image codec, there should exist a region of source rate and channel quality where allocating 5–15% of the budget to complementary source evidence produces at least a **20% relative reduction in missed anomalies at a fixed false-positive rate**, compared with optimally allocated conventional protection.

The advantage should disappear as either source aliasing vanishes or channel corruption becomes dominant.

## 3. Two competing explanations

**H1 — Source compression creates an identifiable information deficit.**

A generative tokenizer discards details that are individually expensive to represent but decisive for detecting rare facts. Complementary source information can recover those facts even when the main representation is accurately decoded.

**H2 — The apparent benefit comes from ordinary redundancy or an inadequate receiver.**

A stronger continuous posterior estimator, better FEC, an independently optimized PCA-VQ representation, or a small transmitted anomaly score achieves the same factual performance.

H2 is lethal. If a calibrated one-byte anomaly score solves the entire application, there is little justification for developing a sophisticated generative communication architecture around it.

## 4. Decisive mechanistic intervention

**Change only whether the auxiliary information has access to the pre-quantization source.**

Start with a frozen VQGAN or multi-scale tokenizer.

Construct a short description \(W\) from quantized projections of the source residual, such as

\[
R=X-D(Q(X)).
\]

Compare two experimental conditions.

| Condition | Auxiliary description |
|---|---|
| Source evidence | Actual residual description from the original image |
| Conditional control | A description sampled from the conditional distribution \(P(W\mid Z)\), independently of the original source given \(Z\) |

The conditional control preserves the statistical relationship between the auxiliary description and the main representation while removing its additional dependence on the original fact.

In an exact discrete experiment, this intervention can be implemented perfectly. In real images, conditional resampling must be validated carefully, using repeated coarse-code groups or a fitted conditional model with held-out diagnostics.

Both arms receive identical channel uses, auxiliary lengths, decoder capacity and computational budgets.

If the advantage disappears under conditional resampling, the evidence supports H1.

Separately benchmark the winning design against:

- Optimized forward FEC and unequal error protection.
- Direct PCA-VQ of source residuals.
- Additional ordinary visual tokens.
- Quantized continuous anomaly scores or spatial anomaly maps.
- A calibrated soft decoder with oracle channel statistics.

The eventual research contribution would be a source representation that preserves complementary factual information efficiently across multiple unknown anomaly types.

## 5. Cheapest possible counterexample

**Run the clean-channel experiment first.**

1. Freeze a generative tokenizer.
2. Encode and reconstruct normal and anomalous images at several rates.
3. Measure whether true anomalies become indistinguishable from normal examples in the compressed representation.
4. Test whether inexpensive source residual features recover factual information beyond a strong classifier operating on the complete clean token representation.

A small initial screen could use 200–500 images.

**Kill the proposal if** the clean tokens already retain nearly all detectable anomaly information, or if complementary residuals provide no reproducible improvement after conditioning on those tokens.

An equally important negative control is to construct perfectly informative source tokens, \(Z=F\). In that case, complementary factual evidence should have no intrinsic advantage over optimally chosen channel coding.

The exact enumeration above provides a second, image-free starting experiment.

## 6. Ideal dataset and ground-truth evaluation

**Dataset — [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad).**

**Independent unit — One original inspection image**, with all channel realizations and reconstructions grouped under that image.

**Ground truth — Official normal, logical-anomaly and structural-anomaly labels, together with pixel-level anomalous-region annotations.**

The dataset contains 3,644 images across five industrial categories, including missing objects and invalid object arrangements. These are especially suitable because a generative receiver can plausibly repair a genuine logical anomaly.

| Metric | Scientific interpretation |
|---|---|
| Missed-anomaly rate at 5% false-positive rate | Genuine defects erased by reconstruction |
| False-anomaly rate on normal sources | Channel-induced defects surviving reconstruction |
| Factual negative log-likelihood and Brier score | Quality of continuous factual uncertainty |
| Official anomaly localization metrics | Whether the correct anomalous region survives |
| Blind human verification of reconstructed defects | Whether the reconstructed image itself preserves the fact |

Use normal-only training for the generative prior. Hold out anomaly categories when testing generalization. Report logical and structural anomalies separately.

Manipulate anomaly prevalence experimentally because the dataset's test prevalence does not represent a universal deployment prior.

### Why this could sustain a PhD

Prior work already characterizes [anomaly detection from compressed data](https://ieeexplore.ieee.org/document/10233222), and [generative semantic communication under degraded conditioning](https://ieeexplore.ieee.org/document/11505923/) is established.

The deeper contribution here would be a theory and practical characterization of the boundary between **protecting a compressed observation and preserving evidence that compression discarded**, under simultaneous source novelty and channel corruption.

That boundary can support theoretical analysis, representation learning, and a substantial experimental study.

---

# A2. Cross-Scale Semantic Avalanches in Visual Autoregressive Communication

## 1. Title & scientific question

**Do multi-scale generative representations exhibit superadditive factual failures in which two individually tolerable token errors jointly trigger an incorrect semantic interpretation, and can representation design suppress those interactions?**

### Three-minute explanation

Imagine transmitting a scene containing three red cubes and one blue sphere.

A coarse-scale token error slightly changes the apparent location of a cube. The decoder still reconstructs the scene correctly.

A middle-scale error independently weakens the evidence that the cube is separate from its neighbor. Again, the decoder succeeds.

When both errors occur together, the generative model decides that the two cubes are a single object. Every subsequent scale adds realistic texture and shading to the wrong interpretation.

The result looks excellent. The object count is wrong.

A conventional importance model might assign low importance to both tokens because either error alone is harmless.

The question is whether **semantic importance belongs to interactions between tokens and scales**, and whether these interactions are specifically generated by autoregressive conditioning.

## 2. Core phenomenon and quantitative prediction

Let \(L\) represent factual reconstruction loss.

Select a coarse-scale perturbation \(a\) and a middle-scale perturbation \(b\). Evaluate the four counterfactual outcomes.

\[
\begin{aligned}
L_{00}&=\text{Neither perturbation},\\
L_{10}&=\text{Coarse perturbation only},\\
L_{01}&=\text{Middle perturbation only},\\
L_{11}&=\text{Both perturbations}.
\end{aligned}
\]

Define the cross-scale interaction

\[
\boxed{
J_{ab}=L_{11}-L_{10}-L_{01}+L_{00}
}
\]

An additive importance model predicts \(J_{ab}=0\) before any nonlinear decision effects.

An illustrative semantic avalanche would produce:

| Condition | Probability of incorrect object count |
|---|---:|
| Clean | 2% |
| Coarse error | 5% |
| Middle error | 6% |
| Both errors | 40% |

Here,

\[
J_{ab}=0.40-0.05-0.06+0.02=0.31.
\]

The joint intervention introduces 31 percentage points of excess error.

However, a thresholded classifier alone could create this pattern. The scientific object must therefore extend beyond the final binary outcome.

### Mechanistic prediction

Cross-scale perturbations affecting related spatial regions should cause an interaction in the generative model's later token distributions **before the final image or factual classifier is produced**.

A proposed experimental target is:

- At least 10 percentage points of excess factual error for a reproducible subset of cross-scale pairs.
- A substantially smaller interaction for spatially unrelated or same-scale matched pairs.
- At least half the excess interaction removed when the autoregressive propagation pathway is interrupted.

Test signed factual margins and token distribution changes alongside thresholded factual errors.

## 3. Two competing explanations

**H1 — The autoregressive prior amplifies interacting errors.**

The model encounters competing semantic interpretations. Joint perturbations push its conditional distribution toward a different interpretation, and subsequent scales reinforce that choice.

**H2 — Ordinary nonlinear reconstruction and coarse-token importance explain everything.**

The apparent avalanche is caused by nonlinear VQ decoding, spatial overlap, classifier thresholds, greater coarse-scale distortion, or poorly protected important tokens.

A stronger soft posterior decoder and optimized unequal error protection could eliminate the apparent advantage of modeling interactions.

This distinction matters because generic VAR error accumulation is already an active research area. [Adversarial Error Correction for Visual Autoregressive Generation](https://arxiv.org/abs/2605.24843) explicitly investigates cross-scale error propagation, while [ARPC](https://github.com/Joanna-0421/ARPC) already uses multi-scale autoregressive generation for progressive compression.

Simply demonstrating that early errors propagate would be insufficient.

## 4. Decisive mechanistic intervention

**Change only whether the generated fine-scale tokens can respond to the corrupted prefix.**

For each source, save a clean autoregressive continuation using a fixed random seed.

Then run the same four perturbation conditions through two decoding pathways.

```text
                    Corrupted transmitted scales
                               │
                  ┌────────────┴────────────┐
                  │                         │
             Live generation           Replay control
                  │                         │
          Generate later scales       Insert the saved
          from corrupted prefix       clean continuation
                  │                         │
                  └────────────┬────────────┘
                               │
                       Same VQ decoder
                               │
                       Factual evaluation
```

In the replay condition, the corrupted prefix still reaches the final image decoder. Only its ability to influence later generated tokens is blocked.

Run the same model evaluations in both arms and discard unused outputs to match computational expenditure.

Define

\[
J_{\mathrm{prop}}
=
J_{\mathrm{live}}-J_{\mathrm{replay}}.
\]

A positive value isolates the contribution associated with changing the generative continuation, subject to checking that replay-induced incompatibility is not itself driving the result.

The saved clean continuation is an **oracle diagnostic**. It is never available to a deployed receiver and cannot be counted as a communication improvement.

Additional mechanistic checks should include:

- The interaction in teacher-forced next-scale logits.
- The scale at which the correct object interpretation first disappears.
- Spatially unrelated perturbations matched for token displacement.
- Continuous factual margins to exclude purely threshold-induced effects.

### Eventual communication design

If H1 survives, investigate source representations that reduce cross-scale dependence, including overlapping descriptions of critical object boundaries or selectively transmitted independently decodable refinements.

An important possibility is that the best solution changes the tokenizer itself, reducing the need for special channel protection.

## 5. Cheapest possible counterexample

Use the pretrained [FoundationVision VAR implementation](https://github.com/FoundationVision/VAR), whose [generation code](https://github.com/FoundationVision/VAR/blob/main/models/var.py) explicitly passes accumulated representations into subsequent scales, or the compression-oriented ARPC checkpoints.

Start with approximately 100–200 held-out scenes.

1. Establish reliable clean reconstruction at a suitable prefix length.
2. Select spatially overlapping coarse and middle token perturbations.
3. Evaluate all four perturbation outcomes.
4. Repeat with the clean continuation replayed.
5. Compare against matched same-scale and unrelated-location perturbations.

Use fixed-length token packets initially to avoid confusing entropy-decoder desynchronization with generative propagation.

**Kill the hypothesis if** \(J_{\mathrm{live}}\) is adequately explained by \(J_{\mathrm{replay}}\), or if continuous intermediate logits show no meaningful interaction.

There is a second practical falsification test. Estimate the frequency of these damaging error combinations after optimized conventional protection.

Even spectacular conditional failures may have negligible operational relevance. For example, a 30-percentage-point interaction occurring with probability \(10^{-4}\) contributes only \(0.003\) percentage points to average factual error.

A PhD-worthy communication contribution requires meaningful probability-weighted impact.

## 6. Ideal dataset and ground-truth evaluation

**Dataset — [CLEVR v1.0](https://cs.stanford.edu/people/jcjohns/clevr/), using the annotated validation split.**

**Independent unit — One underlying rendered scene**, grouping all associated questions, interventions and generated samples.

**Ground truth — Official scene graphs containing object attributes, locations and relationships, plus executable question programs and answers.**

The dataset allows exact measurement of semantic changes that are otherwise difficult to annotate consistently.

| Metric | Failure measured |
|---|---|
| Exact object-count accuracy | Object creation and disappearance |
| Object attribute binding accuracy | A correct attribute attached to the wrong object |
| Spatial-relation F1 | Reversal of left/right or front/behind relationships |
| Scene-graph edit distance | Number of factual changes |
| Program execution accuracy | Consequences for downstream reasoning |
| \(J_{\mathrm{prop}}\) | Generative contribution to cross-scale interaction |

A frozen scene parser must be validated on uncompressed originals and clean reconstructions. Human audits should establish whether apparent errors actually occur in the rendered scene.

A pretrained natural-image VAR may perform poorly on CLEVR. Establishing a clean reconstruction operating point is therefore an essential prerequisite. A poor clean baseline would invalidate the intervention study.

### Why this could sustain a PhD

The promising contribution is a quantitative theory of **when cross-scale factual errors are approximately additive and when autoregressive generation creates higher-order interactions**.

That creates three natural research stages.

1. Causal measurement of cross-scale interactions.
2. Prediction of dangerous interactions from clean source representations.
3. Training representations that retain generative efficiency while reducing interaction-induced factual failures.

This is the direction most directly aligned with a researcher comfortable modifying VAR, VQGAN and DeepJSCC architectures.

---

# A3. The Price of One Plausible World — Factual Inconsistency in Generative Reconstruction

## 1. Title & scientific question

**How much factual accuracy must a generative receiver sacrifice when it is required to produce one globally consistent image from an uncertain posterior whose individually most probable facts contradict one another?**

### Three-minute explanation

Suppose a receiver reconstructs a compressed financial chart with three bars, A, B and C.

Its perfectly calibrated posterior yields:

- A is taller than B with probability \(2/3\).
- B is taller than C with probability \(2/3\).
- C is taller than A with probability \(2/3\).

Each answer is individually reasonable.

Together, they are impossible.

No ordinary bar chart can simultaneously show

\[
A>B>C>A.
\]

A receiver answering each comparison independently can maximize its factual accuracy on every question. A generative receiver drawing one coherent chart must contradict at least one of those answers.

Even an infinitely powerful and perfectly calibrated generative model faces this limitation.

The research question is whether a source encoder should consider **the joint compatibility of uncertain facts** when deciding what information to preserve.

## 2. Core phenomenon and quantitative prediction

Let \(S\) denote the true structured source, \(Y\) the received representation, and \(f_j(S)\) a factual query.

The minimum expected error when each question can be answered independently is

\[
R_{\mathrm{ind}}(Y)
=
\frac{1}{m}
\sum_{j=1}^{m}
\min_a
\Pr(f_j(S)\neq a\mid Y).
\]

The minimum expected error when every answer must come from one valid reconstructed scene is

\[
R_{\mathrm{scene}}(Y)
=
\min_{\hat S\in\mathcal S}
\frac{1}{m}
\sum_{j=1}^{m}
\Pr(f_j(S)\neq f_j(\hat S)\mid Y).
\]

Their difference is

\[
\boxed{
G(Y)=R_{\mathrm{scene}}(Y)-R_{\mathrm{ind}}(Y)\geq0
}
\]

This measures the factual cost of producing a single coherent reconstruction.

It is distinct from uncertainty itself. Two posterior distributions can exhibit identical per-question confidence magnitudes and substantially different values of \(G\).

### Exact one-bit counterexample

Consider a source uniformly distributed over the six possible rankings of three bars.

The source encoder sends one noiseless bit, partitioning the six rankings into two equal groups.

Here, `ABC` means \(A>B>C\).

| Encoder | Rankings represented by bit 0 | Rankings represented by bit 1 |
|---|---|---|
| Cyclic | ABC, BCA, CAB | ACB, BAC, CBA |
| Consistent | ABC, ACB, BCA | BAC, CAB, CBA |

Both encoders provide:

- Exactly one transmitted bit.
- Exactly three equally likely posterior states per received value.
- Identical conditional entropy.
- Identical \(2/3\) confidence for every most-probable pairwise answer.
- Perfectly calibrated continuous posteriors.

I enumerated the ranking outcomes and obtained:

| Receiver objective | Cyclic encoder | Consistent encoder |
|---|---:|---:|
| Independent factual accuracy | 66.67% | 66.67% |
| Best single valid chart accuracy | **55.56%** | **66.67%** |
| Posterior-sampled chart accuracy | 55.56% | 55.56% |
| Consistency cost \(G\) | **11.11 pp** | **0 pp** |

This is an exact 11.11-percentage-point difference in the best achievable factual accuracy of a single reconstruction, despite identical rates, posterior entropy and marginal confidence magnitudes.

A further result from the enumeration is important. A better direct one-bit ranking code can achieve **77.78%** pairwise accuracy with a valid reconstruction.

That result establishes how strong the classical structured-coding baseline must be.

### Empirical prediction

At sufficiently low source rates, codes trained principally for perceptual reconstruction or independent factual accuracy will sometimes create posterior groups with incompatible factual decisions.

A representation optimized for joint consistency should reduce this gap, ideally by at least **3 absolute percentage points of realized factual accuracy** at matched rate and comparable perceptual quality.

## 3. Two competing explanations

**H1 — Source representations create avoidable incompatibility between probable facts.**

Two representations retaining similar amounts of information can create different posterior structures. Some make it fundamentally harder to reconstruct an image that is accurate across many factual queries.

**H2 — Existing structured prediction and direct compression solve the problem.**

Real posteriors rarely contain meaningful contradictions. Apparent inconsistencies arise from poor calibration, OCR failures, insufficient sampling or an inadequate decoder.

A conventional compressed table, ranking code, structured VQ codebook or optimal consensus ranking decoder achieves equivalent performance.

Part of the underlying mathematics is classical. In particular, finding an optimal representative ranking under pairwise disagreement is related to [Kemeny consensus ranking](https://www.cs.cornell.edu/conferences/alt2018/A/Clemencon18Paper.pdf).

The research opportunity is to determine whether the **source compression process systematically creates or removes this cost** in generative reconstruction.

## 4. Decisive mechanistic intervention

**Change only the partition of source states induced by the encoder.**

The three-bar example already supplies an exact intervention. Swap the source partition while preserving the number of transmitted bits, posterior entropy, marginal confidence magnitudes and receiver computation.

For larger experiments:

1. Represent a chart by its underlying numerical table.
2. Build low-rate discrete codebooks over these tables.
3. Construct paired codebooks with comparable rate, factual uncertainty and distortion, but different posterior incompatibility.
4. Decode each using the same structured decision rule and the same renderer.

Evaluate three receivers from the same posterior.

| Receiver | Purpose |
|---|---|
| Independent calibrated factual predictor | Measures achievable question-level accuracy |
| Optimal consistent representative | Measures the cost of one valid reconstruction |
| Generative posterior sample | Measures the additional cost of stochastic realism |

For small charts, enumerate all valid rankings. For larger charts, use established ranking algorithms and explicitly report approximation error.

The initial experiment can be conducted entirely in the structured source domain, eliminating OCR, image synthesis and channel estimation as explanations.

Then introduce a VQ or flow-based chart generator and test whether the measured structural cost predicts its factual failures.

## 5. Cheapest possible counterexample

Start with the exact three-bar example above, followed by an empirical study using public chart metadata.

For charts with three to six distinct numerical values:

1. Form low-rate codebooks using scalar quantization, PCA-VQ and small structured VQ.
2. Estimate posterior distributions over rankings within each codeword.
3. Compute \(R_{\mathrm{ind}}\), \(R_{\mathrm{scene}}\) and \(G\) by enumeration.
4. Compare against direct ranking compression.
5. Evaluate on held-out charts to prevent posterior estimation artifacts.

**Kill the proposal if** realistic low-rate codebooks produce negligible consistency costs, or if direct structured coding dominates throughout the entire meaningful rate range.

A particularly strong negative control is a source with independent unimodal numerical uncertainty for which the preferred comparisons are already transitive. The consistency cost should vanish even with substantial uncertainty.

This is a high-risk proposal precisely because the theoretical counterexample is easier to establish than its practical importance.

## 6. Ideal dataset and ground-truth evaluation

**Dataset — [DVQA](https://github.com/kushalkafle/DVQA_dataset), starting with its released bar-chart metadata.**

**Independent unit — One underlying numerical chart table**, grouping associated questions, renderings, channel realizations and generative samples.

**Ground truth — Released numerical tables, bar names, colors, bounding boxes, text strings and question-answer annotations.**

These annotations permit direct construction of factual queries without relying upon a language model to generate or judge the ground truth.

| Metric | Interpretation |
|---|---|
| Pairwise comparison accuracy | Whether relative magnitudes are preserved |
| Kendall ranking distance | Total number of inverted comparisons |
| Exact maximum/minimum identity | Whether the main conclusion survives |
| Exact numerical-value accuracy | Whether displayed values remain trustworthy |
| Label-to-value binding accuracy | Whether numbers are associated with the correct categories |
| Consistency cost \(G\) | Irreducible cost of a single valid representation |
| Posterior-sampling excess risk | Additional factual cost of sampling a plausible reconstruction |

Initially use a canonical chart renderer with fixed formatting. Include the cost of transmitting labels and numerical content whenever they are not shared beforehand.

Later evaluate unconstrained generative reconstruction, counting invalid charts and unreadable labels as explicit failures.

### Why this could sustain a PhD

The [uncertainty–perception tradeoff](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2847d43f17410c5beb25b2736c3ae778-Abstract-Conference.html) provides important existing foundations for studying hallucinations.

A3 introduces a more specific distinction between three objectives:

1. Accurately answering individual factual questions.
2. Producing one internally consistent semantic interpretation.
3. Sampling a perceptually plausible realization of the source posterior.

These objectives can separate even with perfect models and exact posterior knowledge.

A successful project could develop a rate–distortion formulation incorporating structured factual compatibility and extend it to scene graphs, diagrams, documents and multimodal generation.

---

# Cross-proposal adversarial stress test

Every proposal should survive the following comparisons before substantial architecture training begins.

| Stress test | A1 — Noise or novelty | A2 — Semantic avalanches | A3 — One plausible world |
|---|---|---|---|
| **Equal-bit classical coding** | Optimized FEC, direct residual VQ, anomaly scores and extra visual tokens | MDS on erasures, soft FEC on BSC/AWGN, unequal protection and independent refinement coding | Direct table, permutation, PCA-VQ and structured rate–distortion coding |
| **Continuous calibrated receiver** | Exact or calibrated \(P(F\mid Y)\) | Soft token posterior, posterior marginalization and continuous factual margins | Exact marginal and joint posteriors |
| **Zero-pilot causal estimation** | Give the receiver true channel statistics | Give the receiver true channel statistics and erasure locations | Establish the phenomenon on a noiseless channel |
| **Verifiable factuality** | Official anomaly labels and masks | Executable scene-graph queries | Exact underlying numeric tables |
| **Strongest mundane explanation** | Better ordinary source coding or anomaly detector | Nonlinear VQ decoder and unequal importance | Classical structured prediction |
| **Primary falsifier** | No complementary information remains outside clean tokens | Interaction survives unchanged when propagation is blocked | Meaningful posterior incompatibility is absent |

For all three, charge every transmitted header, location index, confidence value, caption, parity bit and auxiliary description. Compare methods at identical total channel uses and transmit energy, with optimized conventional baselines.

Report uncertainty using independent-source-level paired confidence intervals. Repeated channel draws and generative samples are nested observations, so they must not inflate the effective sample size.

---

# Final recommendation

| Criterion | A1 | A2 | A3 |
|---|---|---|---|
| Three-minute explainability | Excellent | Excellent | Excellent |
| Mechanistic depth | Very high | Very high | Very high |
| Fit to existing AI expertise | Excellent | Excellent | Good |
| Cheap initial falsification | Excellent | Good | Excellent |
| Conceptual originality potential | High | High | Very high |
| Risk of classical coding eliminating practical gains | Medium | Medium–high | High |
| Independence from channel engineering | Excellent | Excellent | Excellent |

## My choice — A1 as the primary PhD direction

**When should the receiver correct an unexpected observation, and when would correcting it destroy the very information the sender needed to communicate?**

That is the strongest central question because it naturally connects generative priors, source compression, uncertainty, distribution shift, factuality and communication resource allocation.

A2 is the strongest alternative for a researcher who wants to work deeply inside multi-scale autoregressive architectures.

A3 is worth an immediate, inexpensive theoretical and metadata-based investigation. Its exact counterexample is compelling, while its practical significance remains the least certain.

The three questions ultimately address different scientific problems:

- **A1 asks what evidence survives compression.**
- **A2 asks how generation transforms surviving errors.**
- **A3 asks whether surviving knowledge can be expressed in one coherent reconstruction.**

These are sufficiently independent to justify separate research programs, with a shared foundation in generative semantic representation.