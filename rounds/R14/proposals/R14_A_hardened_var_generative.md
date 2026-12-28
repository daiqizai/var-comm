# Panel A — Round 14 | Layer 1

## Three proposals for hardened real-system evaluation

| Proposal | Scientific mechanism | Rate | Primary causal variable | GPU budget |
|---|---|---:|---|---:|
| **A1** | Histogram-preserving spatial coupling of VAR samples | 0.0284 bpp | Assignment of already-sampled tokens | 44 min |
| **A2** | Source-adaptive packet ordering using neural concealment interactions | 0.1260 bpp | Which latent packets can disappear together | 42 min |
| **A3** | Decoder-side-information binning using semantic confusion costs | 0.0820 bpp including cached preview | Which neural codewords share a transmitted index | 43 min |

**Recommendation:** Prioritize A2 for its particularly clean causal identification, A3 for its theoretical structure, and A1 for continuity with the previous research direction.

All numerical effects below are **prospective, falsifiable predictions**. No experimental results are claimed. The current workspace has no functioning GPU driver, so the execution budgets are pre-registered allocations requiring an A800 timing check.

---

# Common experimental constitution

These rules apply to all three proposals.

## C1. A communication task that cannot collapse into classification

Transmit a \(256\times256\) image from which the receiver must support subsequently specified spatial queries and reconstruct a visually faithful image.

Use frozen [DINOv2-wReg-B](https://github.com/facebookresearch/dinov2) at \(224\times224\), extracting the \(16\times16\) grid of 768-dimensional patch descriptors, excluding register and class tokens.

For source \(x\) and reconstruction \(\hat x\), define three losses.

**Dense semantic fidelity**

\[
D_F=\frac1{256}\sum_{u=1}^{256}
\frac{1-\langle f_u(x),f_u(\hat x)\rangle}{2},
\]

where descriptors are unit-normalized.

**Spatial relational fidelity**

\[
D_R=\frac1{\binom{256}{2}}
\sum_{u<v}
\frac{(f_u^\top f_v-\hat f_u^\top\hat f_v)^2}{4}.
\]

This tests 32,640 spatial relationships per image. These are correlated measurements within an image, not independent observations.

**Photometric fidelity**

\[
D_X=\frac{\|x-\hat x\|_2^2}{3\cdot256^2},
\qquad x,\hat x\in[0,1].
\]

The encoder never receives the particular downstream query. Evaluation covers the entire descriptor field and relationship matrix, equivalent to supporting arbitrary subsequent region and pair selections from the specified family.

Additionally measure distributional realism using unbiased kernel MMD on frozen DINO global descriptors, with an RBF bandwidth fixed from training images. This is a realism proxy, with no claim that it establishes human perceptual equivalence.

A1 adds independently annotated human geometry.

### Fixed scalar score

Normalize each distortion by the corresponding **training-calibration** distortion of the proposal's untreated reference decoder:

\[
d_j=\frac{D_j}{\max(\bar D_{j,\mathrm{ref}},10^{-6})}.
\]

Freeze denominators before testing.

For A2 and A3,

\[
L=0.40d_F+0.30d_R+0.30d_X.
\]

For A1,

\[
L=0.35d_G+0.25d_F+0.20d_R+0.20d_X.
\]

A smaller score is better. These weights specify a single operating preference. Individual components and the realism frontier remain mandatory guardrails.

## C2. Mandatory adversaries

Every proposal must include:

- **Direct prefix predictor.** A small convolutional predictor trained on the received representation to estimate the descriptor field, spatial relations and, where applicable, keypoints directly. Give it a separate RGB reconstruction head. Report its native predictions as well as predictions extracted from its RGB output.
- **Paid semantic side channel.** Sender-computed geometry or compressed DINO features, with every transmitted coordinate, index, confidence and header charged against the identical budget.
- **Classical codec.** Optimized JPEG with fixed shared tables, explicitly charged per-image metadata and, for packet-loss experiments, optimized Reed–Solomon protection.
- **Neural distortion decoder.** A trained conditional-mean predictor.
- **Transport decoder.** A small posterior-mean rectified-flow implementation trained on the same observations, plus a Gaussian \(W_2\) transport control in a reduced latent representation.

[Posterior-Mean Rectified Flow, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9de62e421d58234dbf773abf43268630-Abstract-Conference.html) transports a posterior-mean estimate toward a natural-image distribution. Each proposed mechanism changes a different operational quantity. Nevertheless, a superior transport decoder can kill the practical advantage.

The rapidly trained transport controls are budget-matched implementations. They are not claims of reproducing the published full-capacity PMRF model.

## C3. Statistical and decision rules

- Fixed COCO train2017 development/calibration split and disjoint val2017 test images, ordered using a predeclared hash of image IDs.
- Independent evidence unit = **source image**.
- All candidates, query pairs, packet masks and random seeds remain nested within that image.
- Paired cluster bootstrap with 10,000 resamples. Recompute distributional metrics inside each bootstrap replicate.
- One primary estimand per proposal. Use simultaneous one-sided 95% bounds for the predeclared baseline and guardrail family.
- A codec claim fails if a matched baseline or randomized mixture of matched baselines dominates its distortion–realism operating point. Evaluate mixtures with expected-rate accounting and no source-dependent oracle selection.
- Reject a purported gain if any individual normalized distortion worsens by more than 2% relative to the untreated control, or if the upper bound on its increase in squared MMD exceeds 0.005.

For any auxiliary probability forecast formed from **independent** binary samples \(Z_m\), use

\[
\widehat{\mathrm{BS}}=
\frac{\sum_{m\ne n}(Z_m-y)(Z_n-y)}{M(M-1)}.
\]

For coupled samples, use independent ensemble replicates and cross-products **between** replicates. A diagonal-free calculation within a dependent ensemble is generally biased.

No proposal uses sample diversity as a substitute for reconstruction error.

---

# A1. Exact marginal-preserving spatial coupling in progressive VAR communication

## 1. Three-minute question and contract

**Can rearranging the spatial dependence of already-sampled VAR tokens improve the expected factual accuracy of an individual reconstruction, while preserving every empirical token marginal exactly?**

Use frozen `VAR-d16` and `vae_ch160v4096z32`.

The [official VAR implementation](https://github.com/FoundationVision/VAR/blob/main/models/__init__.py) uses the scale schedule

\[
(1,2,3,4,5,6,8,10,13,16).
\]

The intervening \(13\times13\) scale is essential to this experiment.

Transmit the true VQ prefix through \(8\times8\):

\[
N_P=1+4+9+16+25+36+64=155.
\]

Each codebook index costs 12 bits.

| Field | Bits |
|---|---:|
| 155 VQ indices | 1,860 |
| Byte alignment | 4 |
| **Total** | **1,864 = 233 bytes** |

Rate \(=0.02844\) bpp.

Use the model's unconditional class embedding. No transmitted class, caption, source box, pose or ground-truth conditioning. Teacher-force the received prefix with the ordinary VAR scale transformations.

At the receiver, generate \(M=8\) candidate \(10\times10\) token maps using frozen logits, temperature 1, top-\(k=100\), and fixed sampling seeds. Continue through scales 13 and 16.

The receiver releases one uniformly chosen candidate. It receives no oracle selection signal.

## 2. The mechanism

Let \(A_{mi}\) denote the sampled token at spatial site \(i\) in candidate \(m\).

Construct

\[
B_{mi}=A_{\pi_i(m),i},\qquad \pi_i\in S_8.
\]

Every site's token histogram is preserved:

\[
\forall i,k:\quad
\sum_m\mathbf1\{B_{mi}=k\}
=
\sum_m\mathbf1\{A_{mi}=k\}.
\]

Consequently, for **every** sitewise separable statistic,

\[
\frac1M\sum_m\sum_i h_i(B_{mi})
=
\frac1M\sum_m\sum_i h_i(A_{mi}).
\]

This is an exact finite-sample invariant. It is stronger than matching an estimated marginal in expectation.

### Constructing the spatial dependence

1. Extract true neighboring \(10\times10\) token pairs from training images.
2. Train a small compatibility network distinguishing true neighboring pairs from shuffled pairs, conditioned on the decoded prefix, relative direction and frozen VQ embeddings.
3. Fix a spatial spanning tree using prefix-derived edge affinities.
4. At each parent–child edge, solve the \(8\times8\) Hungarian assignment maximizing aggregate pair compatibility.
5. Propagate assignments from the root.

For a tree with additive pair scores, this exactly optimizes the specified empirical coupling objective. There are 99 small assignment problems per image.

Randomize the common final candidate-row ordering. This removes any privilege associated with a particular row.

No logits are modified. No token is discarded, duplicated or introduced.

## 3. Geometry and primary estimand

Use COCO 2017 person keypoint annotations, containing 17 anatomical joints. Preselect evaluation images having one sufficiently large annotated person and at least eight visible joints. Apply a fixed whole-image letterbox transformation.

Annotations determine evaluation eligibility and scoring only.

Train a frozen full-frame keypoint heatmap head on DINO training descriptors. It receives no ground-truth boxes at inference. Validate its accuracy on original images before running the codec experiment.

For visible joint set \(V\), coordinates normalized to the image frame, define

\[
D_G=
\frac{1}{2|V|}\sum_{j\in V}\|\hat p_j-p_j\|^2
+
\frac{1}{2\binom{|V|}{2}}
\sum_{j<k\in V}
\|(\hat p_j-\hat p_k)-(p_j-p_k)\|^2.
\]

Use heatmap expectations for all joints, including difficult predictions. No confidence-based deletion.

This tests absolute locations and all visible pairwise displacement vectors, alongside dense semantic and visual fidelity.

### Single primary estimand

\[
\boxed{
\Delta_1=
\mathbb E_x\left[
\frac18\sum_{m=1}^{8}
\left(
L(x,\hat x^{16}_{A,m})-
L(x,\hat x^{16}_{B,m})
\right)
\right].
}
\]

It is the improvement in **mean individual full-resolution reconstruction loss**.

Majority voting, pixel averaging, best-of-eight selection and oracle reranking are excluded from the estimand.

### Prospective predictions

- Full-resolution relative loss reduction \(\geq 2.0\%\).
- Direct \(10\times10\)-only relative loss reduction \(\geq 1.0\%\).
- Full-resolution geometric loss reduction \(\geq 3.0\%\).
- Exactly zero histogram discrepancies across all 100 modified sites.

These are intentionally demanding predictions. A coupling that only generates more coherent hallucinations should fail.

## 4. Competing hypotheses and discriminating intervention

**H1 — Recoverable spatial dependence.** The factorized VAR sampler generates incompatible local combinations. Restoring spatial dependence improves source-specific geometry and appearance even when unary token statistics are fixed.

**H2 — Plausibility without factual recovery.** Rearrangement improves local smoothness or realism while leaving source fidelity unchanged. Alternatively, apparent improvement originates entirely in subsequent changes to token marginals.

**Single intervention:** identity versus compatibility-optimized permutations of the **same sampled token matrix**.

Both arms compute the same compatibility matrices and assignments. The control discards the resulting permutations. Suffix sampling uses paired random numbers.

### Mandatory downstream marginal audit

Write \(D(P,Z_{10},Z_{13},Z_{16})\) for VQ reconstruction, with omitted residual stages skipped using the [official residual accumulation procedure](https://github.com/FoundationVision/VAR/blob/main/models/quant.py).

| Diagnostic | Control | Treatment | Interpretation |
|---|---|---|---|
| Direct 10-only | \(D(P,A)\) | \(D(P,B)\) | Effect before downstream sampling |
| Frozen suffix | \(D(P,A,U_A,V_A)\) | \(D(P,B,U_A,V_A)\) | Controlled effect with identical suffix tokens |
| Through 13 | \(D(P,A,U_A)\) | \(D(P,B,U_B)\) | First downstream response |
| Full 16 | \(D(P,A,U_A,V_A)\) | \(D(P,B,U_B,V_B)\) | Operational total effect |

Here \(U,V\) denote scales 13 and 16.

For each downstream scale \(s\), record both empirical histogram drift and model-probability drift:

\[
T_s=\frac1{s^2}\sum_i
\operatorname{TV}\left(
\frac1M\sum_m p^A_{smi},
\frac1M\sum_m p^B_{smi}
\right).
\]

The distributions are measured immediately before the corresponding draw, after the fixed sampling transformations.

At scale 10 the histogram discrepancy must be zero. At scales 13 and 16 it can be positive.

The full-minus-frozen contrast measures the suffix response under the specified intervention. It does not identify a unique natural mediation effect.

## 5. Deadliest baselines and novelty boundary

| Adversary | Exact challenge |
|---|---|
| Independent VAR | Same candidate bank |
| Random column permutations | Same histogram conservation |
| Smoothness-only Hungarian | Tests whether simple VQ embedding smoothness suffices |
| Greedy and posterior-mean VQ decoding | Tests whether sampling is needed |
| Sequential learned conditional refiner | Genuine within-scale dependency competitor |
| Prefix-compatible candidate reranking | Equal candidate count and decoder budget |
| Direct prefix predictor | Native geometry, DINO and RGB heads |
| Paid skeleton | 136 indices × 12 + 17 × 13 joint bits + 11 padding = 1,864 bits |
| Paid dense semantics | 91 indices × 12 + 64 × 12 semantic indices + 4 padding = 1,864 bits |
| JPEG and neural transport | Same 233-byte budget |

The skeleton baseline sends sender-estimated \(6+6\)-bit coordinates and one visibility bit per joint. The retained 136-token mask is fixed in advance. Also test a more aggressive skeleton allocation and train the reconstruction head to consume the side channel.

### Separation from the named papers

- [Logit Refiner](https://arxiv.org/abs/2609.11804) learns sequential within-scale sampling conditioned on frozen backbone features. A1 imposes a finite-sample conservation law on an existing candidate bank. Its contribution would be the identified value of dependence under that restriction. General intra-scale dependence modeling is already established.
- [SAVAR](https://arxiv.org/abs/2611.11200) transmits early tokens and a compact caption and introduces source-conditioned initialization and conditioning. A1 freezes conditioning and transmits no new semantic information.
- [ATLAS](https://arxiv.org/abs/2610.25390) searches and prunes generation trajectories using attention-based signals. A1 retains all candidates and evaluates a uniformly released reconstruction.
- PMRF transports posterior-mean estimates. A1 operates on discrete empirical token couplings under fixed sitewise frequency constraints. Mathematical connections to optimal transport remain, since the Hungarian operation itself solves a discrete transport problem.

### KILL criteria

Kill A1 if any of the following occurs:

1. One modified site fails exact histogram conservation.
2. The primary gain is below 2%, or its paired confidence interval includes zero.
3. Direct 10-only improvement is below 1%, or frozen-suffix improvement is nonpositive.
4. A smoothness-only or learned sequential-refinement baseline matches the effect within 0.5 percentage points at matched compute.
5. A direct predictor or paid semantic codec dominates the joint frontier.
6. The geometry gain disappears when checked against a separately trained evaluation head.

An improvement appearing exclusively after suffix regeneration supports a downstream-conditioning result. The proposed exact-coupling explanation would be rejected.

## 6. Feasibility

**Benchmark:** COCO train2017, 4,096 development images, 512 calibration images, 192 distinct eligible val2017 test images.

| A800 operation | Minutes |
|---|---:|
| Timing, VQ and DINO feature cache | 7 |
| Geometry, prefix and compatibility heads | 7 |
| VAR candidate generation and coupling | 9 |
| Direct, frozen and regenerated suffix audits | 8 |
| Paid-side-channel, learned refiner and transport controls | 8 |
| Scoring and reserve | 5 |
| **Total** | **44** |

Cache the shared prefix and candidate bank. Reuse all corresponding VAR hidden states and decoded tensors.

**Risk:** The factual gain could be extremely small because the transmitted prefix contains all available source information. This proposal is scientifically valuable precisely because it can decisively reject the claimed mechanism.

---

# A2. Source-adaptive packet ordering from neural concealment interactions

## 1. Three-minute question and contract

**When two consecutive image packets disappear, can the sender use nonlinear interactions in a neural reconstruction model to decide which packets should be adjacent?**

This proposal changes the arrangement of source descriptions. It neither modifies the neural decoder nor generates multiple competing final reconstructions.

Use the frozen [SD 1.5 VAE](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/vae/config.json), taking the posterior mode rather than sampling the encoder.

For a \(256\times256\) source, obtain a \(4\times32\times32\) latent.

Fit a 256-centroid vector quantizer to the four-dimensional latent vectors using training images. Quantize each location into eight bits.

Partition the grid into eight fixed, spatially dispersed polyphase descriptions:

\[
g(r,c)=4(r\bmod2)+(c\bmod4).
\]

Each description contains 128 eight-bit indices.

| Field | Bits |
|---|---:|
| Eight latent descriptions | 8,192 |
| Eight one-byte headers | 64 |
| **Total** | **8,256** |

Rate \(=0.12598\) bpp.

Each header identifies its logical group using three bits, with the remaining five bits reserved. Received descriptions are scattered back into their fixed spatial locations.

No additional ordering message is needed. The decoder receives only the unordered set of surviving logical descriptions.

**Stress channel:** erase exactly two cyclically consecutive transmission slots, with the start uniformly distributed over eight positions. Enumerate all eight starts.

The cyclic mask is a deliberately specified burst-erasure benchmark. Also report non-wrapping bursts, single erasures and clean performance as secondary robustness checks.

## 2. Neural model and quantitative phenomenon

Train a small mask-conditioned latent flow-matching network using cached SD latents. Use a six-block residual convolutional network, width 96, with timestep and mask conditioning.

Observed quantized locations remain clamped. Integrate with four fixed Euler steps for missing locations, then use the frozen SD VAE decoder.

For source \(x\), define the cost of jointly losing logical descriptions \(i,j\):

\[
C_{ij}(x)
=
\ell_{\mathrm{proxy}}
\left(z(x),\tilde z_{-i,-j}(x)\right).
\]

The sender computes all \(\binom82=28\) costs using the small latent predictor and a training-fitted latent-to-DINO projection. It does not run 28 full SD image decodes.

Use a fixed proxy composed of standardized latent MSE and predicted dense-feature distortion with equal weights. The final evaluation uses the independently extracted image features in C1.

For cyclic order \(\pi\), the predicted burst cost is

\[
J_x(\pi)=\frac18\sum_{k=1}^8
C_{\pi_k,\pi_{k+1}}(x),
\qquad \pi_9=\pi_1.
\]

There are only

\[
\frac{(8-1)!}{2}=2520
\]

distinct undirected cycles. Exhaustively minimize \(J_x\).

### The key identification result

Suppose the joint loss is additive:

\[
C_{ij}=a_i+a_j+c.
\]

Then

\[
J_x(\pi)=\frac{2}{8}\sum_i a_i+c
\]

for every order.

Every physical ordering loses each logical description equally often. No ordering can exploit ordinary packet importance alone.

Define the interaction residual using least-squares projection:

\[
R_{ij}=C_{ij}-(\hat a_i+\hat a_j+\hat c).
\]

The entire ordering gain must arise from the non-additive residual. This is a precise, independently testable mechanism.

## 3. Single estimand and prospective predictions

Let \(\pi^*(x)\) be the source-specific minimizing cycle, and \(\pi_{\mathrm{static}}\) the single best cycle obtained by minimizing average training-calibration cost.

\[
\boxed{
\Delta_2=
\mathbb E_x
\frac18\sum_{b=1}^{8}
\left[
L(x,\hat x_{\pi_{\mathrm{static}},b})
-
L(x,\hat x_{\pi^*(x),b})
\right].
}
\]

The expectation is over independent images. Each image contributes its exact eight-mask average.

**Prospective predictions**

- At least 4% relative reduction in primary burst loss against the best static cycle.
- At least 3% reduction in dense relational distortion.
- At least 60% of the predicted gain survives evaluation through the full frozen SD decoder, measured by relative gain in the corresponding normalized scores.
- Clean-channel bitstreams recover identical logical latent maps.
- Exactly zero ordering effect for the additive projection of the cost matrix, up to numerical tolerance.

## 4. Competing hypotheses and intervention

**H1 — Source-dependent concealment complementarity.** Co-loss of particular descriptions creates spatially coherent ambiguities that the neural prior cannot repair. The harmful combinations depend on each image.

**H2 — Generic dispersion suffices.** Apparent gains arise from fixed geometry, packet importance or proxy overfitting. A source-independent interleaver performs equally well.

**Single intervention:** replace the static transmitting permutation with the source-specific minimizing permutation.

Hold fixed:

- Every quantized latent index.
- Logical packet partition.
- Total bit count.
- Erasure law.
- Decoder weights and sampling seeds.
- Sender computation, including computation of the 28 pair costs in both arms.

A second matched diagnostic uses a cycle selected from an independent donor image. This preserves the distribution of selected cycles while destroying source–cycle alignment.

### Preventing a hidden semantic channel

An adaptive permutation can implicitly reveal information about the source.

Therefore:

1. The reconstruction model receives the logical presence mask and payloads only.
2. It receives neither physical arrival order nor the selected cycle.
3. No route-dependent neural conditioning is allowed.
4. Include a paid 12-bit source-feature index baseline, sufficient to represent any one of the 2,520 cycles, with equivalent payload reduction.
5. Include a mask-only direct predictor to quantify information inadvertently retained in the missing logical pair.

The ordering itself is part of the communication strategy, so any remaining benefit attributable to the observed erasure pattern must be measured explicitly.

## 5. Deadliest adversaries and KILL criteria

**Classical**

- JPEG with RS(8,6), guaranteeing recovery under the primary two-erasure condition.
- JPEG with alternative redundancy allocations optimized on calibration images.
- The same neural VQ codec reduced to six information packets and protected with RS(8,6).
- Random interleaving, checkerboard dispersion and the globally optimal static order.

At 128 payload bytes per packet, the guaranteed-recovery JPEG competitor has up to 768 information bytes, with its framing and image-specific parameters included in that allowance.

It is entirely plausible that JPEG+RS wins.

**Modern**

- Conditional-mean latent inpainting and matched PMRF-style restoration.
- Confidence-weighted packet importance.
- Learned direct prefix-to-DINO predictor.
- Paid semantic VQ residual descriptions replacing one or more latent packets.
- A source-adaptive geometric ordering computed from local gradients alone.

[Every Packet Counts](https://arxiv.org/abs/2608.11096) already addresses loss-resilient learned compression through channel redistribution and interleaved grouping. A2 must demonstrate the additional value of source-dependent, pairwise concealment costs over optimized fixed dispersion.

**Why \(W_2\)-OT does not subsume the intervention:** the operation changes the distribution of available observation subsets under a fixed burst process. A transport decoder can be substituted in both arms. The ordering effect is tested again after that substitution.

### KILL criteria

- Primary reduction below 4% or confidence interval including zero.
- Independent donor ordering retains more than half of the gain.
- The measured interaction matrix has negligible predictive association with realized pairwise reconstruction costs on held-out images.
- Gradient-only ordering matches performance within 0.5 percentage points.
- JPEG+RS, neural VQ+RS or paid semantic protection dominates the frontier.
- The advantage disappears with the budget-matched transport decoder.

## 6. Feasibility

**Benchmark:** COCO train2017, 4,096 cached training images, 256 calibration images, 192 untouched val2017 images.

| A800 operation | Minutes |
|---|---:|
| SD VAE latent cache, VQ dictionary, timing | 6 |
| Masked latent flow training | 8 |
| Conditional mean, transport and direct heads | 7 |
| Pair-cost prediction and exact cycle search | 4 |
| Full SD reconstructions and erasure evaluation | 10 |
| Classical, semantic and neural adversaries | 5 |
| Reserve | 2 |
| **Total** | **42** |

Cache reconstructions by logical erased pair. There are only 28 possible pairs per image, so a different transmitting order usually requires a table lookup rather than another generative decode.

**Principal advantage:** A2 has an exact null theorem. Under additive packet importance, every cycle is equivalent. A positive result identifies a genuinely nonlinear opportunity in source communication.

---

# A3. Semantic-confusion binning with decoder-only visual side information

## 1. Three-minute question and contract

**Can an encoder intentionally merge neural codewords that a receiver can distinguish using its own imperfect preview, choosing merges according to the semantic damage caused by an incorrect disambiguation?**

This is a neural distributed source-coding problem. It uses neither packet ordering nor cross-sample coupling.

### Receiver-only information

The receiver holds an independently acquired \(32\times32\), four-bit grayscale preview \(Y\) of the source. Generate it by antialiased downsampling, random subpixel acquisition offset, calibrated dither and quantization.

The sender knows the acquisition distribution but lacks the realized offset and dither.

The preview is charged in the full system rate. Its acquisition parameters are receiver-local and are not transmitted by the enhancement encoder.

The sender extracts the frozen SD VAE latent and groups each \(2\times2\) latent neighborhood into a 16-dimensional vector, giving 256 vectors per image.

Fit 64 fine VQ centroids on training images. Pair them into 32 bins. Send the five-bit bin index at each location.

| Field | Bits |
|---|---:|
| Charged decoder preview | 4,096 |
| 256 enhancement bins × 5 bits | 1,280 |
| **Total** | **5,376** |

Total rate \(=0.08203\) bpp. Incremental enhancement rate \(=0.01953\) bpp.

The original 64-centroid indices would require 1,536 enhancement bits. Pairing saves exactly 256 bits.

All dictionaries and matching tables are shared training artifacts, fixed independently of the test set.

## 2. Quantitative mechanism

Train a small preview-conditioned CNN that estimates the fine-index probabilities at each location:

\[
p_i(y)=P(I=i\mid Y=y).
\]

When the received bin contains centroids \(i,j\), the conditional probability of \(i\) is

\[
q_i(y)=\frac{p_i(y)}{p_i(y)+p_j(y)}.
\]

For each fine index, estimate a local target vector \(m_i(y)\), containing a reduced DINO descriptor, local RGB coefficients and latent coordinates.

For squared target error, the excess conditional Bayes risk caused by merging two indices is

\[
\boxed{
w_{ij}
=
\mathbb E_Y
\left[
\frac{p_i(Y)p_j(Y)}{p_i(Y)+p_j(Y)}
\|m_i(Y)-m_j(Y)\|_W^2
\right].
}
\]

The integrand is zero when both probabilities vanish.

This expression follows from the conditional variance decomposition. It captures two effects:

- How often the preview leaves the alternatives genuinely confusable.
- How damaging that confusion would be to the downstream representation.

The decomposition is exact for true conditional probabilities and means under the designated quadratic local target. The learned quantities are plug-in estimates. Actual end-to-end RGB and relational losses require independent evaluation.

Estimate the 2,016 pair costs on calibration data. Construct a minimum-weight perfect matching over 64 fine indices:

\[
\mathcal M^*
=
\arg\min_{\mathcal M}
\sum_{(i,j)\in\mathcal M}w_{ij}.
\]

Use a standard blossom solver. The expensive optimization is offline.

### Decoder

For each received bin, construct its probability-weighted latent estimate and ambiguity map. Feed these, together with \(Y\), into a compact conditional flow-matching network.

Use four Euler steps and a frozen SD VAE decoder.

Train the restoration network on randomized matchings, including all evaluated matched alternatives, so the intervention does not receive a secretly better-trained decoder.

## 3. Single estimand and prospective predictions

The primary competitor is the **confusion-only matching**

\[
w^{\mathrm{conf}}_{ij}
=
\mathbb E_Y
\frac{p_i(Y)p_j(Y)}{p_i(Y)+p_j(Y)}.
\]

It exploits receiver side information while ignoring semantic error severity.

The primary estimand is

\[
\boxed{
\Delta_3=
\mathbb E_{x,Y}
\left[
L(x,\hat x_{\mathrm{conf}})
-
L(x,\hat x_{\mathrm{semantic}})
\right].
}
\]

Use two independently acquired previews per test image, shared between arms. Average within each image before inference.

**Prospective predictions**

- At least 3% relative reduction in primary reconstruction loss against confusion-only matching.
- At least 5% reduction in dense semantic loss against random matching.
- Recover at least 50% of the loss gap between naive five-bit quantization and the six-bit fine-index reference, provided that the reference gap is positive.
- At least 50% attenuation of the main advantage when the receiver preview is independently shuffled across images and the decoder is evaluated under the corresponding pre-trained missing-information condition.

The six-bit reference is a higher-rate diagnostic and cannot establish a same-rate win.

## 4. Competing hypotheses and intervention

**H1 — Semantic severity matters.** Minimizing index confusion is insufficient, because equally likely mistakes can have radically different visual and spatial consequences.

**H2 — Conventional binning is sufficient.** A good conditional probability predictor or ordinary high-rate quantizer captures nearly all attainable gain. Semantic weighting contributes negligible additional value.

**Single intervention:** replace the 32-pair matching table.

Everything else is identical:

- Same fine VQ index for every source location.
- Same realized receiver-only preview.
- Same five-bit transmission length.
- Same conditional probability model.
- Same reconstruction network and flow seeds.
- Same decoder compute.

Include a geometry-only matching using the squared distance between SD latent centroids. This distinguishes semantic severity from ordinary latent distortion.

### Conceptual separation

[Neural Distributed Compressor Discovers Binning](https://arxiv.org/abs/2310.16961) establishes that learned distributed compression can discover binning behavior. [Neural Distributed Image Compression with Cross-Attention Feature Alignment](https://arxiv.org/abs/2207.08489) demonstrates the use of decoder-only image side information.

A3's potential contribution is narrower and testable: an explicit, globally optimal pairing under a learned conditional semantic-risk functional, with an exact rate and fixed decoder.

The auxiliary matching problem is combinatorial. PMRF acts after the bin is received. A post-reception transport map cannot restore information discarded through a poorly chosen partition in every case, although it may make the practical gap negligible.

## 5. Deadliest adversaries and KILL criteria

| Baseline | Why dangerous |
|---|---|
| Ordinary 32-centroid VQ | Eliminates the need for an ambiguity model |
| Five-bit residual VQ against an encoder-predicted preview | Exploits predictable preview content |
| Random balanced pairing | Tests whether any binning suffices |
| Maximum-distance pairing | Classical separation heuristic |
| Confusion-only matching | Uses all conditional index probabilities |
| Latent-MSE matching | Tests whether semantic weighting contributes |
| Conditional entropy coding | Potentially retains more fine indices under the same rate |
| Direct preview-plus-bin predictor | Avoids generative reconstruction errors |
| Paid DINO product quantization | Uses all 1,280 enhancement bits for dense semantics |
| JPEG at 672 bytes | Uses the entire system allocation without a cached preview |
| PMRF and conditional-mean decoders | Test reconstruction-method dependence |

For the classical distributed-coding adversary, include syndrome-based recovery of fine-index bit planes with a fixed 1,280-bit enhancement allowance, calibrated using the same preview likelihoods. Report decoding failures with their actual reconstruction penalties.

JPEG+RS is still included in the common baseline family. The primary channel here is error-free, so its zero-parity case is the relevant strongest classical codec.

### KILL criteria

1. Semantic matching fails to beat confusion-only matching by 3%, or its confidence interval includes zero.
2. Latent-MSE matching achieves the same performance within 0.5 percentage points.
3. The estimated matching-risk advantage fails to predict held-out local target-error reduction.
4. Removing informative receiver side information leaves the full claimed gain intact.
5. Ordinary VQ, syndrome coding, paid DINO transmission, transport decoding or total-budget JPEG dominates the frontier.
6. Providing the encoder with the realized preview becomes necessary for the proposed method to work.

The final criterion prevents silently converting distributed compression into standard conditional residual coding.

## 6. Feasibility

**Benchmark:** 6,144 COCO training images, 512 calibration images and 256 untouched validation images.

| A800 operation | Minutes |
|---|---:|
| VAE/DINO feature extraction and dictionaries | 8 |
| Preview-conditioned probability and target heads | 6 |
| Estimate matching costs and solve matchings | 2 |
| Shared conditional flow training | 8 |
| Mean, transport and semantic baselines | 7 |
| Matched-table evaluation and robustness tests | 9 |
| Reserve | 3 |
| **Total** | **43** |

The matching uses only 64 vertices and 2,016 possible edges. CNN training and frozen-model inference dominate computation.

**Principal risk:** A 32-centroid direct quantizer or a conventional distributed coding method may outperform the paired fine-index design. That outcome would directly refute the proposed contribution.

---

# Final hostile-audit assessment

| Audit | A1 | A2 | A3 |
|---|---|---|---|
| Cheap one-label attack | Dense field, geometry and RGB | Dense field and RGB | Dense field and RGB |
| Direct predictor | Mandatory | Mandatory | Mandatory |
| Paid semantic alternatives | Skeleton and DINO | Packet and route-equivalent bits | DINO enhancement |
| Exact causal variable | Candidate permutations | Transmission order | Codeword matching |
| Mathematical invariant | Every empirical site histogram | Every packet has equal loss exposure | Exactly five bits per fine-index pair |
| Main classical threat | JPEG, smoothness assignment | JPEG+RS | Direct VQ, syndrome coding |
| Main modern threat | Learned intra-scale refinement | Learned dispersion and concealment | Neural distributed coding |
| Main scientific risk | Coherence without truth | Generic dispersion suffices | Semantic weighting adds little |
| Priority | 3 | **1** | **2** |

## Execution discipline

Each budget is per proposal on one A800 80GB. Use frozen pretrained backbones, cached features, BF16 inference where supported and small trained heads. Include compilation, warm-up and baseline execution in the timing ledger.

Run a training-only timing pilot before opening the test split. If the projected workload exceeds 45 GPU-minutes, reduce development-set size or compact model width before registration is frozen. Preserve the test set, mandatory adversaries and causal controls. An incomplete baseline suite cannot support a superiority claim.

**Panel A verdict:** A2 offers the strongest initial experiment because its additive-null theorem sharply separates the proposed effect from conventional importance allocation. A3 offers an analytically motivated distributed-coding result. A1 now has a precise conservation law, downstream accounting, an individual-sample estimand and explicit semantic-channel adversaries, but remains the highest-risk empirical bet.