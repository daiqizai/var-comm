# Round 15 · Panel B — Three real-neural counterexamples for Layer 1

**Recommendation:** Screen Proposal 1 first. It has the cleanest causal intervention, requires no large-model training, and tests a mechanism specific to an existing pretrained generative receiver. Proposal 2 has the strongest mathematical foundation. Proposal 3 carries the greatest experimental risk and the clearest potential communications contribution.

All three are prospective experiments. No numerical improvement, phase transition, or A800 runtime is presented as an observed result.

## Executive comparison

| | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Working title | **The Poisoned Scale** | **Perfect Realism, Wrong Geometry** | **When Interleaving Loses** |
| Intuition challenged | More source information improves generation | Minimum-MSE perceptual transport preserves facts | Dispersing related information improves resilience |
| Real receiver | Frozen VAR-d16 + VQ-VAE | Neural posterior mean + rectified flow + empirical OT | Pretrained VQ-VAE + learned concealment |
| Mechanism | Quantized evidence contaminates future generation | Pixel-optimal coupling exchanges source-specific geometry | Complementary neural descriptions benefit from correlated survival |
| Decisive intervention | Change only the next-scale conditioning input | Change only the transport cost | Permute the same eight packets |
| Analytical signature | Conditioning harm exceeds direct reconstruction gain | Assignment cycles with opposite pixel and geometry costs | Burst-dependent joint survival of complementary descriptions |
| Screening budget | 42 GPU-min | 40 GPU-min | 44 GPU-min |
| Priority | **1** | **2** | **3** |

---

# 0. Common experimental constitution

## 0.1 What the receiver must reconstruct

Use **COCO 2017 train**, with deterministic image-ID splits created before experimentation. Preserve official validation and test data for subsequent confirmation.

Use images containing at least two non-crowd annotated instances, each covering at least 2% of the resized image. Resize to \(256\times256\) for VAR and normalize evaluation coordinates consistently.

The common ground truth has three layers.

### A. Continuous visual field

Extract normalized patch features from frozen `dinov2_vitb14_reg` at \(224\times224\).

\[
Z(X)\in\mathbb R^{256\times768}.
\]

Score aligned patch reconstruction and the complete off-diagonal relational field:

\[
G_{ij}(X)=Z_i(X)^\top Z_j(X),\qquad i<j.
\]

There are exactly

\[
\binom{256}{2}=32,640
\]

relations per image.

Define continuous relational loss

\[
D_{\mathrm{rel}}(X,\hat X)
=
\frac{1}{32640}\sum_{i<j}
\left[G_{ij}(X)-G_{ij}(\hat X)\right]^2.
\]

The official DINOv2 implementation exposes the normalized patch tokens separately from its register tokens. [DINOv2 backbone](https://github.com/facebookresearch/dinov2/blob/main/dinov2/hub/backbones.py) · [Feature extraction implementation](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py)

### B. Independently annotated geometry

Rasterize COCO instance masks onto the same grid, retaining continuous cell occupancy fractions.

Evaluate:

- Foreground occupancy in all 256 cells.
- Same-instance membership for foreground patch pairs.
- Instance centroid displacement and area error.
- Number of visible instances above the registered area threshold.
- Relative horizontal and vertical object ordering, with a fixed ambiguity margin.

Use a frozen, independently pretrained instance segmenter on reconstructed RGB images. Score detections against source annotations using category-independent Hungarian mask matching. Unmatched source objects incur maximal missing-object penalties.

Also measure this evaluator's accuracy on original RGB. Kill assertions about any geometric endpoint whose clean-image evaluator performance is inadequate.

### C. Distortion and realism

Report simultaneously:

- RGB MSE and PSNR.
- VQ latent MSE where applicable.
- Global DINO cosine similarity.
- Patch-field error.
- Inception-feature unbiased squared MMD, or KID.
- COCO geometry and relational losses.

Use KID as the primary finite-sample distributional metric. Report FID descriptively if calculated. Small-sample FID alone cannot establish equal perceptual quality.

**The image is the independent unit**, except where transport explicitly couples images into batches. Neither patch pairs nor generated samples increase the nominal experimental sample size.

## 0.2 Mandatory probabilistic scoring

For every stochastic receiver, generate \(M=4\) independent samples per received message.

For a binary factual query with true answer \(y\) and generated answers \(a_1,\dots,a_M\), use

\[
\widehat B_U
=
\frac{1}{M(M-1)}
\sum_{m\ne n}(a_m-y)(a_n-y).
\]

Conditional independence gives

\[
\mathbb E[\widehat B_U\mid X,Y]
=
\left(\mathbb E[a\mid Y]-y\right)^2.
\]

The usual squared sample mean introduces a positive sampling-variance term. This matters particularly when comparing posterior sampling against deterministic transport.

Use the same diagonal-free construction for continuous vector queries through inner products.

For DINO relations, define binary queries using pair-distance-stratified similarity thresholds fitted exclusively on the training split. Keep the continuous Gram error as a separate endpoint.

Average scores within images before statistical inference. Negative individual unbiased estimates remain valid and must not be clipped.

## 0.3 Mandatory bypass baselines

Every proposal includes both:

1. **Direct prefix predictor.** Train a small convolutional or transformer head from received latent information and validity masks directly to the dense DINO field, occupancy field, and instance-affinity predictions. Include a decoder-feature version where the generated RGB is never produced.

2. **Paid semantic stream.** Replace part of the texture payload with a compressed source DINO field. For example, a shared PCA/product-quantization codebook with \(8\times8\) spatial cells and four bits per cell costs exactly 256 bits. Also test an annotation-free edge/layout stream at the same rate.

The semantic encoder cannot access ground-truth annotations. Codebooks, predictors, thresholds, and normalizations are learned only on the training partition.

A direct predictor victory is scientifically meaningful. It kills an image-generation advantage claim while potentially supporting a mechanism paper about information lost during generation.

## 0.4 Modern-baseline reality check

The specific recent competitors materially constrain what can be claimed.

| Competitor | Relevant mechanism | Required treatment |
|---|---|---|
| [Logit Refiner, 2609.11804](https://arxiv.org/abs/2609.11804) | Sequential within-scale sampling conditioned on frozen VAR features | Test intra-scale dependency restoration wherever a generated scale is implicated |
| [SAVAR, 2611.11200](https://arxiv.org/abs/2611.11200) | Source-derived initialization and retained-scale-aware caption conditioning | Include paid caption and source-conditioned reconstruction controls |
| [Every Packet Counts, 2608.11096](https://arxiv.org/abs/2608.11096) | Information redistribution, channel interleaving, short entropy dependencies | Compare against balanced and learned dispersion with independently decodable packets |
| [PMRF](https://arxiv.org/abs/2410.00418) | Posterior-mean estimation followed by approximate optimal transport | Include trained posterior-mean flow and exact finite empirical assignment controls |

There is an important feasibility distinction. The [official Logit Refiner repository](https://github.com/CompVis/logit-refiner) reports that model code and checkpoints are not yet included and lists 66 H200-hours for VAR-d16 refiner training. SAVAR's published configuration uses a fine-tuned VAR-d36 and a separately trained caption-conditioning architecture. [SAVAR methodology](https://arxiv.org/html/2611.11200v1)

Consequently, a 45-minute experiment can test their mechanisms and any available compatible weights. It cannot honestly claim full reproduction of unavailable pretrained systems.

**Publication gate:** If an exact competitor is unavailable, label the corresponding comparison unresolved. A proxy victory does not establish superiority over the published system.

---

# Proposal 1 — The Poisoned Scale

## Can additional correctly transmitted source information make frozen VAR factually worse?

### 1.1 Intuition overturned and three-minute scientific question

A coarse-to-fine generative receiver uses a transmitted scale twice. The scale contributes directly to the reconstructed latent and influences the distribution of every subsequent generated scale.

Those two effects can have opposite signs.

> Can a correctly received, lossy representation of the \(8\times8\) source scale improve the current latent estimate while causing the subsequent VAR completion to invent incorrect object relationships?

This tests a genuine failure of progressive generative decoding. There is no packet loss, adversarial bit corruption, or incorrect sender label.

The mechanism is directly accessible in the [official VAR inference implementation](https://github.com/FoundationVision/VAR/blob/main/models/var.py) and [residual quantizer](https://github.com/FoundationVision/VAR/blob/main/models/quant.py).

### Exact source and compute contract

Use frozen `VAR-d16` and `vae_ch160v4096z32`, with the official scale sequence

\[
(1,2,3,4,5,6,8,10,13,16).
\]

Use the learned unconditional embedding in the primary experiment. No free ImageNet labels.

The prefix through \(6\times6\) contains

\[
1+4+9+16+25+36=91
\]

tokens. At 12 bits per token, this costs 1,092 bits.

Compress the \(8\times8\) scale using training-fitted vector-codebook clusters. Transmit the cluster containing each true residual token.

| Operating point | Actual source payload | bpp at \(256^2\) |
|---|---:|---:|
| Prefix through 6 | 1,092 bits | 0.01666 |
| + 2-bit scale-8 clusters | 1,220 bits | 0.01862 |
| + 4-bit scale-8 clusters | 1,348 bits | 0.02057 |
| + 6-bit scale-8 clusters | 1,476 bits | 0.02252 |
| + exact scale 8 | 1,860 bits | 0.02838 |

The primary comparison is 1,092 versus 1,348 bits.

Use a fixed 1,348-bit envelope for the matched control, padding the shorter message. Explicitly report useful source bits and physical envelope bits.

All causal arms execute identical operations:

- Generate the scale-8 prior logits.
- Compute the source-cluster representative.
- Construct both conditioning tensors.
- Run the same remaining three VAR scales.
- Apply the same frozen decoder.

Use common random numbers between arms, independent across the four sampling replicates.

**Primary operating point:** Top-\(k=900\), top-\(p=0.96\), unconditional generation, no additional guidance. Freeze these settings before screening.

---

## 1.2 Mathematical derivation

Let \(H_6\) denote the accumulated latent after the exact prefix. Let \(A\) denote the transmitted scale-8 reconstruction and \(S\) a sampled scale-8 reconstruction from the prior.

Write \(F(h)\) for the expected future residual contribution conditional on latent state \(h\).

The ordinary source-conditioned reconstruction is approximately

\[
\hat H_{\mathrm{native}}
=
H_6+A+F(H_6+A).
\]

The prefix-only reconstruction is

\[
\hat H_{\mathrm{base}}
=
H_6+S+F(H_6+S).
\]

Introduce a path-separated receiver:

\[
\hat H_{\mathrm{split}}
=
H_6+A+F(H_6+S).
\]

This expression represents the conceptual intervention. In implementation, maintain separate accumulated reconstruction and generative-conditioning states through the remaining scales.

For any factual loss \(L\), define

\[
G_{\mathrm{direct}}
=
\mathbb E[L_{\mathrm{base}}-L_{\mathrm{split}}],
\]

\[
H_{\mathrm{condition}}
=
\mathbb E[L_{\mathrm{native}}-L_{\mathrm{split}}].
\]

Then the following identity is exact:

\[
\boxed{
\mathbb E[L_{\mathrm{native}}-L_{\mathrm{base}}]
=
H_{\mathrm{condition}}-G_{\mathrm{direct}}.
}
\]

Therefore the additional scale is harmful precisely when

\[
\boxed{H_{\mathrm{condition}}>G_{\mathrm{direct}}.}
\]

This is an experimentally identifiable decomposition. It does not require a linearized model or an assumption of Bayes optimality.

### Mechanistic prediction

For a local perturbation \(e\) of the source residual, the propagated error is approximately

\[
\delta H_{\mathrm{final}}
\approx
(I+J_F)e.
\]

A factual readout with Jacobian \(J_Q\) experiences error proportional to

\[
\|J_Q(I+J_F)e\|^2.
\]

A small latent perturbation can therefore be consequential if it excites a high-gain conditioning direction.

**Prospective prediction:** The 2-bit or 4-bit representation occupies the harmful regime. Exact 12-bit transmission should reduce the effect or restore monotonicity.

The interesting rate curve is consequently

\[
D_{\mathrm{fact}}(6)
<
D_{\mathrm{fact}}(6+8_{\mathrm{coarse}})
>
D_{\mathrm{fact}}(6+8_{\mathrm{exact}}).
\]

This curve is a prediction to test, not an analytical consequence.

---

## 1.3 Competing explanations

### H1 — Conditioning-path amplification

Cluster representatives improve the immediate latent approximation but create atypical combinations of residual features. Frozen VAR interprets them as reliable evidence and completes them into incorrect spatial structures.

Predictions:

- Immediate latent MSE improves.
- Future generated residuals show increased factual error.
- Suppressing the conditioning contribution substantially restores faithfulness.
- The effect depends on quantizer confidence and reduces under exact transmission.

### H2 — Ordinary lossy representation error

The extra scale injects locally incorrect content that directly causes the factual failure.

Predictions:

- Removing its influence on future logits provides little benefit.
- A stronger conditional estimator of the missing token within its transmitted cluster resolves the problem.
- Similar degradation is present before stochastic completion.

---

## 1.4 Decisive single-variable intervention

### A counterfactual conditioning switch

At the scale-8 boundary, compute

\[
H_{\mathrm{recon}}=H_6+A,
\]

and construct the next-scale conditioning input using

\[
H_{\mathrm{context}}(\alpha)
=
H_6+\alpha A+(1-\alpha)S.
\]

Primary intervention:

\[
\alpha=1 \quad\text{versus}\quad \alpha=0.
\]

Both arms contain exactly the same transmitted scale in the reconstruction accumulator. Only its participation in future generation changes.

Compute the intermediate \(\alpha=0.5\) arm as a prespecified dose-response diagnostic.

| Quantity | Native | Path-separated |
|---|---|---|
| Received bits | Identical | Identical |
| Source residual in final accumulator | \(A\) | \(A\) |
| Source residual used for subsequent generation | Yes | No |
| Generated scale-8 prior sample | Computed | Computed |
| Subsequent transformer calls | Identical | Identical |
| RNG streams | Paired | Paired |

A useful secondary intervention replaces the centroid with a categorical draw from the VAR logits restricted to the transmitted cluster:

\[
p(v\mid C,Y)
\propto
p_{\mathrm{VAR}}(v\mid Y)\mathbf 1\{v\in C\}.
\]

This is a particularly dangerous baseline. It restores codebook support without spending another bit.

If it eliminates the anomaly, the broader progressive-decoding claim dies. The narrower off-manifold conditioning mechanism may survive.

---

## 1.5 Deadliest baselines and preregistered KILL criteria

### Required baselines

1. Prefix-only VAR and exact-prefix VAR.
2. Deterministic truncated VQ-VAE reconstruction.
3. Conditional within-cluster MAP and restricted posterior sampling.
4. Direct dense prefix prediction.
5. 1,092-bit prefix plus 256-bit DINO or edge side-channel.
6. Rate-matched JPEG and neural VQ reconstruction.
7. Source-conditioned initialization plus paid caption, inspired by SAVAR.
8. Within-scale conditional refinement, including compatible Logit Refiner weights if available.
9. Posterior-mean neural reconstruction followed by empirical W2 transport and a small PMRF-style flow.

For the refinement comparison, evaluate the primary factual inversion before and after applying the same trained restoration procedure to both operating points. This prevents a weak raw sampler from carrying the claim.

### KILL criteria

Register the 4-bit arm as primary. The other rates are diagnostics.

**Kill the primary anomaly if any condition fails:**

- Immediate pre-completion latent MSE improves by at least 3%.
- Native completed RGB MSE improves by at least 1%.
- Native relational Brier worsens by at least 3% relative to the prefix-only receiver, with a positive paired lower confidence bound.
- At least one independently annotated COCO geometry endpoint worsens significantly.
- The effect survives the restricted-posterior control and the strongest available refinement control.

**Kill the conditioning mechanism** if the \(\alpha=0\) intervention recovers less than 50% of the excess relational loss, or if its recovery is accompanied by more than 1% RGB-MSE deterioration.

Additionally report equivalence tests for global DINO cosine within 0.005 and RGB MSE within 1% for the matched conditioning comparison. Use paired equivalence tests across all images, without selecting favorable image subsets after observing the outcomes.

**Kill the codec-improvement claim** if the paid semantic stream or direct predictor dominates the proposed repair at its corresponding task and rate.

---

## 1.6 DEV screening and feasibility

- 1,024 COCO training images for quantization and small prediction heads.
- 128 calibration images.
- 192 disjoint screening images.
- Four stochastic completions per operating point.
- BF16 inference with frozen checkpoints and cached prefix states.

| Stage | GPU-min ceiling |
|---|---:|
| Checkpoint preparation, throughput pilot, feature caching | 5 |
| Prefix and quantizer preparation | 4 |
| Main paired VAR interventions | 12 |
| Conditional sampling and refinement controls | 7 |
| Direct heads and posterior-mean controls | 7 |
| DINO and independent geometry evaluation | 5 |
| Reserve | 2 |
| **Total** | **42** |

Use cached prefix KV states only when the conditioning histories are identical. Recompute states after the intervention boundary.

### Why this deserves first priority

The experiment directly tests whether the frozen receiver converts useful new evidence into harmful generative feedback.

A clean negative result is valuable. If conditional token sampling eliminates the inversion, the problem is likely the representation of uncertainty supplied to VAR rather than progressive source information itself.

---

# Proposal 2 — Perfect Realism, Wrong Geometry

## Can the pixel-optimal perceptual coupling systematically exchange source-specific facts?

### 2.1 Intuition overturned and three-minute scientific question

PMRF connects minimum-MSE restoration under a perfect perceptual constraint to transport from the posterior mean toward the clean-image distribution. Its optimality concerns squared reconstruction distortion.

The unresolved operational question is how that coupling treats the geometry of individual sources.

> When two receivers produce exactly the same collection of realistic images, can the minimum-pixel-cost assignment systematically allocate those images to the wrong source layouts?

The proposal directly manipulates the coupling while holding the output distribution invariant.

There is relevant existing theory on the tension between perfect perceptual quality, consistency, and stochastic estimation. [Ohayon et al., ICML 2023](https://proceedings.mlr.press/v202/ohayon23a.html) · [PMRF, ICLR 2025](https://arxiv.org/abs/2410.00418)

The proposed novelty is an experimentally measurable, dense, source-specific geometric inversion and its intervention on real neural receivers.

---

## 2.2 Exact bit and compute contract

Use \(128\times128\) COCO RGB images for the learned posterior-mean and flow experiment, with DINO evaluation at \(224\times224\).

Transmit:

| Source observation | Bits |
|---|---:|
| \(8\times8\) RGB block means, 4 bits/channel | 768 |
| \(8\times8\) horizontal and vertical luminance-contrast signs | 128 |
| **Total** | **896** |

Rate:

\[
896/128^2=0.0546875\text{ bpp}.
\]

The contrast signs are determined by differences between the two halves of each spatial cell. They are measurable from the source RGB and reconstructible from any candidate image.

Denote the complete observation by \(Y\), and its 128-bit geometric component by \(g(Y)\).

Train:

- A small multiscale convolutional posterior-mean estimator \(m_\theta(Y)\).
- A lightweight rectified-flow network transporting its predictions toward clean images.
- An independent direct dense semantic predictor.

Use a fixed eight-step Euler solver and identical noise scales for both flow-based arms. Fit everything exclusively on the development training subset.

### Two complementary experimental settings

**Setting A — Exact empirical transport**

Within each batch of 32 source observations, draw a separate bank of 32 real COCO images from a disjoint reference split. Solve an exact linear assignment between posterior-mean estimates and that real-image bank.

This gives an exact empirical marginal constraint without granting the receiver access to its source targets.

**Setting B — Deployable neural candidate bank**

Generate one flow candidate per received message and pool the 32 candidates. Apply the same two transport objectives to this common bank.

This setting uses only transmitted messages and receiver randomness. It tests whether the mechanism persists without a gallery of real images.

Every receiver in a comparison produces the same candidate bank, computes both cost matrices, and executes both assignment solvers. A final selector chooses which assignment to return.

---

## 2.3 Mathematical derivation

### Verified posterior-mean identity

Suppose \(\hat X\) is generated from \(Y\) and receiver randomness conditionally independent of \(X\) given \(Y\).

With the true posterior mean

\[
m(Y)=\mathbb E[X\mid Y],
\]

the orthogonality identity gives

\[
\mathbb E\|X-\hat X\|^2
=
\mathbb E\|X-m(Y)\|^2
+
\mathbb E\|m(Y)-\hat X\|^2.
\]

Under a prescribed output marginal, minimizing the second term is a quadratic optimal transport problem.

For independent image batches, the identity extends to the batch estimator conditional on all received messages.

The learned \(m_\theta\) only approximates \(m\). Therefore actual held-out RGB distortion must also be measured.

### Exact finite empirical W2 assignment

For predicted means \(m_i\) and a fixed candidate bank \(r_j\), define

\[
C_{ij}=\frac{1}{d}\|m_i-r_j\|^2.
\]

The exact quadratic assignment is

\[
\pi_0=\arg\min_{\pi\in S_B}
\sum_{i=1}^{B}C_{i,\pi(i)}.
\]

Define the observed geometric inconsistency

\[
A_{ij}
=
\frac1{128}d_H\big(g(Y_i),g(r_j)\big).
\]

The constrained assignment is

\[
\pi_\lambda
=
\arg\min_{\pi\in S_B}
\sum_i\left(C_{i,\pi(i)}+\lambda A_{i,\pi(i)}\right).
\]

Both assignments are permutations of exactly the same bank. Consequently,

\[
\boxed{
\frac1B\sum_i\delta_{r_{\pi_0(i)}}
=
\frac1B\sum_i\delta_{r_{\pi_\lambda(i)}}.
}
\]

All marginal distributional metrics calculated on those outputs are identical, including FID, KID, MMD and any feature-distribution statistic.

This is exact equality of empirical output distributions.

In Setting A the common marginal is the real reference bank. In Setting B it is the neural generator's candidate marginal. Neither setting alone proves equality to the unknown population image distribution.

### Exact exchange boundary

Consider reassignment of two candidates \(a,b\) between observations \(i,j\).

The pixel-cost penalty for exchanging them is

\[
\Delta C
=
C_{ib}+C_{ja}-C_{ia}-C_{jb}.
\]

The geometric gain is

\[
\Delta A
=
A_{ia}+A_{jb}-A_{ib}-A_{ja}.
\]

When \(\Delta C>0\) and \(\Delta A>0\), the exchange becomes preferable when

\[
\boxed{
\lambda>\lambda^\star
=
\frac{\Delta C}{\Delta A}.
}
\]

The same derivation applies to longer permutation cycles.

More generally, defining the total costs \(C(\pi)\) and \(A(\pi)\), optimality implies

\[
C(\pi_\lambda)\ge C(\pi_0),
\qquad
A(\pi_\lambda)\le A(\pi_0)
\]

for positive \(\lambda\).

### Prospective scientific prediction

The nontrivial result would be that relatively inexpensive assignment cycles also improve **untransmitted** object geometry:

\[
D_{\mathrm{COCO}}(\pi_\lambda)
<
D_{\mathrm{COCO}}(\pi_0),
\]

and

\[
D_{\mathrm{rel}}(\pi_\lambda)
<
D_{\mathrm{rel}}(\pi_0),
\]

while true RGB MSE remains within 1%.

The transmitted contrast signs themselves cannot serve as the decisive endpoint. Improving them is built into the constrained objective.

---

## 2.4 Competing explanations

### H1 — Genuine objective conflict

Pixel transport spends its assignment freedom matching color, illumination and dominant texture. Low-cost exchanges can consequently substitute one arrangement of objects for another.

Predictions:

- Geometry improves in both real and generated candidate banks.
- Improvements extend to untransmitted instance relationships.
- The gain persists as posterior-mean estimation improves.
- Low-cost assignment cycles explain a substantial fraction of the effect.

### H2 — Posterior-mean estimation or candidate-bank artifact

A weak posterior-mean network produces unstable assignments. The geometry term merely compensates for its estimation errors or the limited diversity of a small candidate bank.

Predictions:

- The effect disappears with a stronger posterior mean.
- Gains are confined to a real-image retrieval bank.
- Increasing batch size substantially changes the sign of the result.
- The ordinary, source-preserving PMRF assignment dominates both reassignment procedures.

---

## 2.5 Decisive single-variable intervention

Change only

\[
\lambda=0
\quad\longrightarrow\quad
\lambda=\lambda_{\mathrm{cal}}.
\]

Choose \(\lambda_{\mathrm{cal}}\) once on calibration images, selecting the largest value on a fixed logarithmic grid that increases estimated mean-to-candidate pixel cost by at most 0.5%.

Freeze it before screening.

The paired intervention holds constant:

- Actual transmitted bits.
- Candidate images.
- Flow randomness.
- Posterior-mean network.
- Marginal output distribution.
- Number of transport solves.
- All neural forward passes.

As a mechanistic negative control, randomly permute the association between the 128-bit sketches and the observations while preserving their complete marginal distribution.

If random sketches perform comparably, the proposed geometric interpretation fails.

### Important identity-assignment control

In Setting B retain the initial correspondence between each source and its own flow-generated candidate:

\[
\pi_{\mathrm{id}}(i)=i.
\]

If identity assignment already dominates the constrained transport, the proposed repair has no deployment advantage. The empirical W2 failure may still be scientifically valid.

---

## 2.6 Deadliest baselines and preregistered KILL criteria

### Required baselines

1. Posterior mean alone.
2. Direct conditional posterior sampling.
3. Eight-step PMRF-style restoration.
4. Exact empirical pixel W2 assignment.
5. Source-preserving flow candidate identity assignment.
6. Sinkhorn transport with calibration-selected regularization.
7. Pixel-plus-observed-geometry transport.
8. Direct dense predictor.
9. Paid semantic replacement stream.
10. Rate-matched JPEG and neural VQ reconstruction.
11. A stronger posterior-mean estimator using a fixed larger architecture or an ensemble.

For the paid stream, use 768 bits for RGB block means plus 128 bits for a learned \(4\times4\) semantic-field code with eight bits per cell. Compare against the geometric sketch at exactly 896 bits.

### KILL criteria

Primary endpoint is relational diagonal-free Brier on untransmitted queries.

**Kill the conceptual transport anomaly if:**

- Constrained transport improves relational Brier by less than 4% in the real-reference experiment.
- Actual held-out RGB MSE increases by more than 1%.
- The independently annotated geometry composite fails to improve by at least 3%.
- Replacing the geometric sketch by a randomized sketch yields more than half of the observed gain.
- The improvement disappears with the stronger posterior-mean estimator.

**Kill the real-neural receiver claim if:**

- The effect fails to replicate in the generated candidate bank.
- Source-preserving PMRF produces better geometry and distortion than the proposed constrained coupling.
- The effect exists only at batch size 8 and disappears at the primary batch size 32 or the robustness setting 64.

Verify marginal equality computationally by comparing the sorted candidate identities before calculating any metric.

Use four independently generated flow banks for the diagonal-free score. For real-reference experiments, draw four independent reference banks.

The independent unit is the **transport batch**, because assignments couple different sources. Bootstrap complete batches with all associated candidates and queries together.

---

## 2.7 DEV screening and feasibility

- 4,096 COCO training images.
- 512 calibration images.
- 1,024 screen images, forming 32 disjoint batches of 32.
- Separate reference images for Setting A.
- Small posterior-mean U-Net, approximately 5–10M parameters.
- Lightweight flow network operating at reduced spatial resolution with cached training targets.

| Stage | GPU-min ceiling |
|---|---:|
| Feature and observation preparation | 5 |
| Posterior-mean model | 7 |
| Rectified flow | 12 |
| Stronger mean and direct heads | 5 |
| Candidate generation | 5 |
| Independent factual evaluation | 4 |
| Reserve | 2 |
| **Total** | **40** |

Exact assignment uses `scipy.optimize.linear_sum_assignment` on the CPU. Candidate features are cached because the same candidate images recur under different permutations.

### What a negative result settles

If the unconstrained coupling already preserves dense geometry at matched distortion, even near its lowest-cost exchange cycles, the experiment weakens the proposed objective-conflict mechanism for real visual restoration.

If only the real-reference experiment succeeds, the result identifies a finite empirical transport pathology. It would not justify claiming a general failure of PMRF.

---

# Proposal 3 — When Interleaving Loses

## Do complementary neural descriptions need to survive together?

### 3.1 Intuition overturned and three-minute scientific question

Loss-resilient learned codecs generally try to distribute information across packets so that individual packet loss causes limited damage.

That argument implicitly treats the utility of different descriptions as approximately additive or redundant.

A coarse object outline and its corresponding fine residual may instead be complementary. Preserving either piece alone could be less useful than preserving both pieces for a smaller number of objects.

> With the same packet contents, identical marginal packet-loss probabilities, and the same neural receiver, can deliberately correlating the survival of complementary information improve dense visual faithfulness as burst variability increases?

The intervention directly tests an assumption underlying conventional interleaving and information redistribution.

---

## 3.2 Exact source and channel contract

Use eight packets.

Each contains 120 payload bytes and a two-byte protected framing field carrying a packet identifier and integrity information.

\[
B_{\mathrm{wire}}
=
8(120+2)8
=
7,808\text{ bits}.
\]

At \(256\times256\), this is approximately 0.1191 wire bpp.

The erasure simulator identifies missing packets perfectly. No retransmission or feedback is allowed. Every method pays identical framing costs.

### Neural source representation

Use the frozen VAR VQ-VAE encoder and decoder.

Divide each packet into two 60-byte portions.

**Base layer**

- Systematic \(\operatorname{RS}(8,4)\) over GF(256).
- Four source portions supply 240 bytes.
- The exact prefix through \(8\times8\) costs \(155\times12=1,860\) bits.
- Its 60 unused bits are padded.

This base survives every burst of length \(0\) through \(4\).

**Enhancement layer**

- Eight independently decodable 60-byte descriptions.
- Each contains 40 fixed-width VQ indices.
- Total enhancement payload is 320 indices.

Transmit all 100 tokens at scale 10, all 169 tokens at scale 13, and 51 predetermined scale-16 tokens.

Total useful VQ payload:

\[
12(155+320)=5,700\text{ bits}.
\]

All maps and token-selection orders are shared in advance.

### Description construction

Partition enhancement tokens into four spatially localized groups of 80 tokens by a deterministic, capacity-constrained spatial assignment.

Split each group into two 40-token descriptions:

- \(A_j\), containing relatively coarse enhancement information.
- \(B_j\), containing corresponding finer residuals.

A shared small masked residual network fills missing VQ embeddings. It receives the validity mask, decoded base and all surviving enhancement tokens. The frozen decoder then produces RGB.

Train it with random missing patterns independently of the packet permutation being evaluated.

---

## 3.3 Variable-burst channel

Choose burst start uniformly over the eight cyclic positions.

Let

\[
L\in\{0,1,2,3,4\}.
\]

Use the preregistered mixture

\[
P_t(L)
=
(1-t)P_0(L)+tP_1(L)
\]

with

\[
P_0=(0.05,0.15,0.60,0.15,0.05)
\]

and

\[
P_1=(0.45,0.04,0.02,0.04,0.45).
\]

Both distributions have

\[
\mathbb E[L]=2.
\]

Hence every packet has exactly 25% marginal erasure probability.

The variance is

\[
\boxed{
\operatorname{Var}_t(L)=0.70+2.98t.
}
\]

This isolates changes in the burst-length distribution at fixed mean loss.

Strictly, higher moments also change. Any discovered threshold is initially a boundary for this channel family. A second distribution family is required before claiming that variance alone governs the transition.

---

## 3.4 Mathematical phase-boundary derivation

### Pair survival

For two packets separated by cyclic distance \(d\le4\), the probability that both survive a uniformly positioned burst of length \(L\) is

\[
p_{11}(L,d)
=
1-\frac{2L}{8}
+
\frac{(L-d)_++(L-(8-d))_+}{8}.
\]

For \(L\le4\), compare the standard antipodal separation \(d=4\) with the experimental separation \(d=2\).

\[
\boxed{
p_{11}(L,2)-p_{11}(L,4)
=
\frac{(L-2)_+}{8}.
}
\]

This yields:

| Burst length | Additional joint survival from \(d=2\) |
|---:|---:|
| 0 | 0 |
| 1 | 0 |
| 2 | 0 |
| 3 | 0.125 |
| 4 | 0.250 |

Both individual packet survival probabilities remain unchanged.

Under the specified channel mixture,

\[
\Delta p_{11}(t)
=
\frac{0.25+0.69t}{8}.
\]

Thus the additional joint survival increases from 3.125 to 11.75 percentage points.

### Neural complementarity

Let \(U(a,b)\) denote factual utility when a complementary description pair has reception indicators \(a,b\), holding other received descriptions fixed.

Define

\[
\gamma=
U(1,1)-U(1,0)-U(0,1)+U(0,0).
\]

Then

\[
U(a,b)
=
U(0,0)+\beta_Aa+\beta_Bb+\gamma ab
\]

is an exact decomposition for that pair.

If \(\gamma>0\), joint survival has additional value.

Under a pairwise additive utility model,

\[
\boxed{
\Delta\mathbb E[U]
=
\sum_j\gamma_j\Delta p_{11}(t).
}
\]

The trained neural decoder may also have cross-pair and higher-order interactions. Accordingly, this last equality is a model prediction for the full packetization experiment. Measure its residual explicitly.

### Exact optimal-RS comparison boundary

For each codec \(c\) and systematic RS dimension \(k\in\{1,\ldots,8\}\), estimate its conditional factual risk

\[
r_{c,k,\ell}
=
\mathbb E[L_{\mathrm{fact}}\mid L=\ell].
\]

Its expected risk is

\[
R_{c,k}(t)=a_{c,k}+b_{c,k}t.
\]

The best fixed-rate systematic RS envelope is

\[
R_{\mathrm{RS}}^\star(t)
=
\min_{c,k}R_{c,k}(t).
\]

This lower envelope is piecewise affine.

For the proposed packetization,

\[
R_P(t)=a_P+b_Pt.
\]

The crossing with any particular baseline occurs at

\[
\boxed{
t^\star_{c,k}
=
\frac{a_{c,k}-a_P}{b_P-b_{c,k}}
}
\]

when the denominator is nonzero and the crossing belongs to the active baseline segment.

This is the correct way to predict a transition against optimized RS. Comparing against a single arbitrarily chosen code rate would be inadequate.

### Prospective prediction

At low burst variability, a rate-optimized homogeneous RS code remains competitive.

At sufficiently high variability, protected-base transmission combined with positively complementary enhancement descriptions may surpass its entire fixed-rate envelope.

Whether a crossing exists is deliberately left open.

---

## 3.5 Competing explanations

### H1 — Positive neural complementarity

The decoder needs aligned coarse and fine evidence to restore accurate object relationships. Losing both descriptions of one region can be preferable to leaving two regions with individually inadequate evidence.

Predictions:

- Measured \(\gamma\) is positive for associated descriptions.
- The advantage concentrates at \(L=3,4\).
- Deliberately separating paired descriptions reduces factual accuracy.
- Randomly reassigning corresponding fine descriptions removes the advantage.

### H2 — Redundancy and ordinary unequal importance

Neural enhancement descriptions are largely redundant, or any measured gain comes from placing valuable information under stronger protection.

Predictions:

- \(\gamma\) is nonpositive or too small to explain the result.
- Ordinary interleaving wins.
- Energy-balanced channel redistribution removes the effect.
- No advantage remains after optimizing RS rate and accounting for partially recovered systematic packets.

---

## 3.6 Decisive single-variable intervention

Keep the eight enhancement descriptions unchanged.

Apply the following two packet orders:

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Dispersed, \(d=4\) | A0 | A1 | A2 | A3 | B0 | B1 | B2 | B3 |
| Coupled, \(d=2\) | A0 | A1 | B0 | B1 | A2 | A3 | B2 | B3 |

The base-layer RS arrangement remains fixed.

The intervention changes only the enhancement permutation.

Hold constant:

- Actual image and encoded VQ tokens.
- Every transmitted byte apart from its packet location.
- Parity allocation.
- Burst length and starting position.
- Decoder weights and computation.
- Any stochastic concealment seeds.

Average across cyclic starts and use balanced rotations of the four source groups to remove privileged spatial positioning.

Include \(d=1\) as a secondary prespecified comparison. A monotone response to joint survival would strengthen the complementarity explanation.

The primary falsification diagnostic is the absence of a meaningful effect at \(L\le2\), subject to the separately measured higher-order interaction residual.

---

## 3.7 Deadliest classical and modern baselines

### A. Systematic JPEG+RS

Test every \(k=1,\ldots,8\).

At each \(k\), JPEG encoding has a source budget of \(120k\) bytes including all JPEG headers. Optimize quantization and input resolution using calibration images.

Include both whole-image JPEG and independently decodable tile/restart configurations.

On RS failure, retain usable systematic information. Treating every uncorrectable codeword as a black image would create an artificially weak baseline.

### B. Neural VQ+RS

At every \(k\), the available complete fixed-length VQ indices are

\[
N_k=
\left\lfloor\frac{960k}{12}\right\rfloor
=
80k.
\]

Optimize token selection and packet distribution on calibration data.

For erasures exceeding parity capacity, decode the surviving systematic tokens using the same trained masked neural concealment receiver.

### C. Strong unequal-protection controls

- Two-layer RS with optimized base fraction.
- Two-layer RS with independently optimized \(k_1,k_2\).
- Greedy factual-sensitivity allocation.
- Uniform random interleaving.
- Spatial checkerboard interleaving.
- Energy-balanced channel redistribution.
- Learned interleaved channel grouping with short decoding dependencies.

Include the complete [Every Packet Counts mechanism](https://arxiv.org/html/2608.11096v1) when compatible weights are available. Otherwise clearly identify the implemented redistribution and grouping controls.

### D. Semantic alternatives

- Direct prediction from surviving packets.
- A paid 256-bit dense DINO sketch protected inside the base-layer budget.
- Paid edge-layout sketch with identical protection.
- Source-adaptive importance ordering, charging its permutation metadata.

For example, an arbitrary ordering of eight descriptions requires

\[
\lceil\log_2(8!)\rceil=16
\]

bits. Those bits must be protected and removed from the available source payload.

The primary fixed permutation is shared and incurs zero image-specific metadata.

---

## 3.8 Preregistered KILL criteria

### Kill the complementarity hypothesis if any of the following occurs

1. Mean associated-pair \(\gamma\) is nonpositive.
2. The coupled permutation fails to improve relational Brier by at least 3% at \(L=4\).
3. The \(L=3,4\) improvement fails to replicate on COCO geometry.
4. The cross-pair interaction residual explains more than half of the predicted gain.
5. Randomly pairing spatially unrelated descriptions produces a comparable improvement.

### Kill the phase-transition claim unless all conditions hold

- The proposed scheme loses to the optimized homogeneous RS envelope at \(t=0\).
- It beats the envelope by at least 3% relative factual loss at \(t=1\).
- All \(k=1,\ldots,8\) have been evaluated for both JPEG and neural VQ.
- The crossing lies inside \(0.1<t^\star<0.9\).
- The bootstrap 95% interval for the crossing has width below 0.35.
- The high-variability advantage survives optimized unequal protection and learned dispersion.
- The proposed method remains within 0.25 dB PSNR and the preregistered KID noninferiority margin of the strongest fidelity-matched alternative.

Compute RS dominance in two ways. First use calibration-selected rates, which describe deployment. Second use the pointwise best observed screening envelope, which gives the competitors an optimistic advantage.

A result surviving both is considerably stronger.

### Secondary variance-specific falsification

Evaluate a second mean-two burst family with a different relationship between the third and fourth moments.

If the transition moves materially at matched variance, describe the result as burst-distribution dependent. Drop any universal variance-threshold claim.

---

## 3.9 DEV screening and feasibility

- 1,024 images for masked residual prediction.
- 128 calibration images for packetization and RS tuning.
- 128 independent screen images.
- Exhaustive five-length, eight-start evaluation for the primary coupled and dispersed arms.
- Balanced stratified start sampling for the large baseline family.
- Deterministic neural concealment for the primary test.

Cache VQ embeddings and source DINO features. Deduplicate identical received states, including successful RS decodes. Cache JPEG encoding and RS operations on the CPU.

| Stage | GPU-min ceiling |
|---|---:|
| VQ source preparation and throughput pilot | 4 |
| Masked neural concealment training | 7 |
| Primary exhaustive packet permutations | 9 |
| Systematic RS and layered controls | 11 |
| Semantic and redistribution baselines | 5 |
| Geometry evaluation and interaction measurements | 6 |
| Reserve | 2 |
| **Total** | **44** |

If stochastic generative concealment is introduced, the four-sample diagonal-free evaluation and the posterior-mean restoration controls become mandatory. Keep the primary experiment deterministic to isolate packet complementarity.

### What a negative result settles

If complementarity is present but optimized layered RS wins, the finding supports a neural interaction mechanism without establishing a new coding advantage.

If dispersion wins even for descriptions measured to be complementary, higher-order spatial interactions dominate the pairwise model.

Both are useful, falsifiable outcomes.

---

# 4. Screening discipline and feasibility safeguards

## 4.1 Statistical preregistration

Apply the following rules uniformly:

- One primary endpoint and operating point per proposal.
- Paired comparisons on identical source images, traces and random draws.
- Cluster bootstrap with 5,000 replicates.
- Whole-batch resampling for transport.
- Holm correction across the three primary anomaly tests.
- Report absolute differences alongside relative improvements.
- Use predefined equivalence or noninferiority margins.
- No screening on favorable object categories, seeds, configurations, or individual outcomes.
- No official COCO validation or test images during screening.

Estimate uncertainty in the phase boundary by recomputing the complete optimized baseline envelope in each bootstrap replicate.

## 4.2 Enforcing the 45 GPU-minute limit

The proposed durations are engineering allocations, not measured benchmarks.

Run a timed pilot on the target A800 using the actual software stack and pre-staged checkpoints. Measure complete pipeline throughput, including feature extraction and evaluator overhead.

For each stage, calculate

\[
N_{\max}
=
\left\lfloor
\frac{0.9T_{\mathrm{remaining}}}
{\widehat t_{\mathrm{unit}}}
\right\rfloor.
\]

Before inspecting scientific outcomes, reduce the screening image count according to a fixed image-ID ordering if needed.

Minimum acceptable screening sizes:

| Proposal | Minimum independent units |
|---|---:|
| Poisoned Scale | 96 images |
| Perfect Realism, Wrong Geometry | 24 batches of 32 |
| When Interleaving Loses | 96 images |

If throughput cannot accommodate these minimum sizes and the mandatory comparisons, declare the screen computationally inconclusive.

Do not remove destructive baselines to manufacture feasibility.

---

# 5. Final panel recommendation

| Criterion | Poisoned Scale | Perfect Realism, Wrong Geometry | When Interleaving Loses |
|---|---|---|---|
| Real pretrained mechanism | **Excellent** | Good | Very good |
| Analytical identifiability | Excellent | **Excellent** | Very good |
| Single-variable intervention | **Excellent** | Excellent | Excellent |
| Resistance to cheap semantic bypass | High | High | High |
| Risk of classical baseline dominance | Medium | Medium | **High** |
| Feasibility within screening budget | **Highest** | Medium | Medium |
| Value of a negative result | High | High | High |
| Potential communications contribution | High | High | **Very high** |

## Recommended execution order

**First — The Poisoned Scale.** The central opportunity is a real frozen-model failure where source information improves the latent reconstruction while damaging the future generative prior. The path-separated intervention makes the mechanism identifiable.

**Second — Perfect Realism, Wrong Geometry.** Exact empirical marginal matching eliminates a common objection to factuality experiments. The important result would be an independently measured geometric difference that persists beyond retrieval and survives a strong posterior-mean receiver.

**Third — When Interleaving Loses.** This has the strongest communications payoff if the crossing survives optimal RS and learned redistribution. The packet-permutation intervention is particularly clean, although the performance claim faces the strongest classical competition.

The common scientific contribution across the three proposals is to identify **where useful visual information stops translating into verifiable source faithfulness**: inside autoregressive conditioning, inside perceptual transport, or inside the joint survival structure of neural descriptions.

No repository files were written, and no Git operations were performed.