# Round 18 · Panel A

## Common experimental contract

All three proposals investigate **which structure the sender should preserve before channel coding**. The receiver's query arrives after transmission, and the sender receives no feedback about that query.

### Wire-rate and compute accounting

Use systematic RS over GF(256), applied columnwise across 1,024-byte packet payloads. Each packet carries an additional 8-byte transport header. Each source stream includes a 64-byte codec header.

\[
B_{\mathrm{wire}}=1032n,\qquad
B_{\mathrm{source}}\leq1024k.
\]

Every transmitted basis, normalization parameter, coordinate, mask, exception, calibration value and padding byte counts toward the budget.

| Proposal | RS operating point | Total wire bytes | Independent source |
|---|---:|---:|---|
| 1. Topological bottlenecks | RS(10,8) | 10,320 | Terrain tile |
| 2. Spatial discrepancy | RS(192,153) | 198,144 | Batch of 16 images |
| 3. Angular registration | RS(165,132) | 170,280 | Multi-illumination object |

**Mandatory hostile comparison.** At each wire budget, sweep the strongest feasible combination of range-adaptive scalar quantization, predictive residual coding, PCA/SVD, JPEG, WebP, BPG, AVIF, VTM and applicable pretrained neural codecs with RS redundancy. Permit competitors to redistribute bytes between source coding and protection. Include zero-loss operation and packet-erasure probabilities of 5%, 10% and 20%.

For causal comparisons, execute identical candidate-generation kernels and select the transmitted candidate using a single experimental switch. Match encoder and decoder compute separately. For competitive comparisons, impose identical compute ceilings, including feature extraction, optimization and decoding. Record actual latency, FLOPs and peak memory.

Shared pretrained model weights are fixed infrastructure available to every method. Source-specific parameters are always charged.

The experiments below are proposed falsification protocols. Numerical thresholds are preregistered research decisions, not reported results.

---

# Proposal 1 — The Semantic Cost of a Single Wrong Saddle

**Migrated discipline:** Computational topology, persistent homology and graph filtration.

**Research priority:** Highest for conceptual originality.

## 1. Working title and transferred mechanism

### *Beyond Distortion: Topological Bottleneck Coding for Open-Ended Spatial Reasoning*

Consider transmitting a high-resolution terrain elevation image for subsequent interactive spatial reasoning.

For two locations \(u,v\), define their minimum connecting elevation

\[
h_X(u,v)=\min_{\pi:u\leadsto v}\max_{p\in\pi}X_p.
\]

This is the merge height of their connected components in the sublevel-set filtration of \(X\).

Computational topology uses merge trees to characterize the evolution of connected components. Migrate this mechanism into **sender-side rate allocation** by identifying reconstruction errors that change the merge heights of many future query pairs.

For candidate correction block \(b\), define

\[
S_b=
\sum_{(u,v)\in Q_{\mathrm{probe}}}
\left[
|h_X(u,v)-h_{\hat X}(u,v)|
-
|h_X(u,v)-h_{\hat X^{+b}}(u,v)|
\right].
\]

The sender transmits corrections with high \(S_b\).

The communication constraint changes the problem fundamentally. We need to identify which small subset of filtration errors deserves scarce bytes, while supporting arbitrary future spatial queries.

## 2. Core phenomenon and prediction

**An elevation error of two metres at a strategically located saddle can be more expensive than hundreds of twenty-metre errors elsewhere.**

The reason is combinatorial. Moving a saddle between components containing \(a\) and \(b\) query locations can change up to \(ab\) pairwise connectivity answers.

A visually insignificant region can therefore determine a disproportionate fraction of future semantic utility.

**Prediction:** At equal wire bytes, topology-selected corrections reduce held-out merge-height error by at least 25% relative to distortion-selected corrections, even when their elevation RMSE is worse.

## 3. Competing explanations

| | H1 — Shared topological bottlenecks | H2 — Ordinary reconstruction difficulty |
|---|---|---|
| Cause of semantic failure | Small errors change shared connectivity thresholds | Large elevation errors dominate downstream failures |
| Best correction location | Pivotal saddles and narrow connecting passes | High-residual or high-gradient regions |
| Effect on distant queries | Large improvements possible without correcting either endpoint | Improvements predominantly local |
| Expected relationship to RMSE | Weak or occasionally reversed | Strong and monotonic |

## 4. Decisive single-variable intervention

Construct one common reconstruction and all candidate residual corrections.

Change **only the ordering used to select 45 correction blocks**.

- **Treatment:** Rank by counterfactual merge-height improvement \(S_b\).
- **Negative control:** Randomly permute scores within bins matched for local residual energy and gradient magnitude.
- **Classical control:** Rank by exact reduction in elevation squared error.
- **Strong semantic competitor:** Rank by persistence magnitude or terrain curvature.

Compute every score for every arm before applying the selection switch.

Use 64 sender-visible probe locations. Evaluate on 256 separate, receiver-selected locations. The principal causal endpoint excludes queries whose endpoints lie inside any corrected block.

This last restriction isolates nonlocal effects mediated by connectivity.

## 5. Cheapest decisive falsifier

**Budget:** At most 15 CPU-min. No training or learned weights.

Use six \(256\times256\) elevation tiles. Construct a \(64\times64\) downsampled base image and reconstruct with deterministic bilinear interpolation.

Partition the original into \(8\times8\) correction blocks.

| Component | Bytes |
|---|---:|
| Header, including elevation range | 64 |
| Base image, \(64^2\times10\) bits | 5,120 |
| 45 block indices, 16 bits each | 90 |
| 45 signed int8 residual blocks | 2,880 |
| Padding | 38 |
| **Source stream** | **8,192** |
| **Total RS-protected wire stream** | **10,320** |

Use one-metre residual steps with deterministic clipping.

Compute merge heights by an elevation-ordered union-find sweep on the four-neighbour terrain graph. Evaluate all candidate blocks using bucket-sorted integer elevations, initially screening a uniformly sampled subset of candidates if necessary to respect the CPU limit.

**Kill immediately if:**

- Topological selection fails to improve distant-query error by 10% over residual-energy selection.
- Its advantage disappears under residual-matched permutation.
- A conventional predictive elevation codec achieves lossless reconstruction within the same source budget on most pilot tiles.

## 6. Dataset and ground-truth metric

**Dataset:** [AWS Terrain Tiles — public elevation data](https://registry.opendata.aws/terrain-tiles/).

Example source files:

- [N39W106](https://s3.amazonaws.com/elevation-tiles-prod/skadi/N39/N39W106.hgt.gz)
- [N38W107](https://s3.amazonaws.com/elevation-tiles-prod/skadi/N38/N38W107.hgt.gz)
- [N44W111](https://s3.amazonaws.com/elevation-tiles-prod/skadi/N44/N44W111.hgt.gz)

Use geographically separated parent tiles as independent experimental units. Treat crops from the same parent as clustered observations.

### Primary metric

Mean absolute merge-height error

\[
D_{\mathrm{merge}}
=
\frac{1}{|Q|}
\sum_{(u,v)\in Q}
|h_X(u,v)-h_{\hat X}(u,v)|.
\]

This metric has an exact semantic interpretation. For connectivity query \(C_X(u,v,t)\),

\[
\int_{\mathbb R}
|C_X(u,v,t)-C_{\hat X}(u,v,t)|\,dt
=
|h_X(u,v)-h_{\hat X}(u,v)|.
\]

Secondary metrics include threshold-conditioned connectivity disagreement and the 99th percentile of merge-height error.

The dataset establishes faithful preservation of spatial relationships in the reference elevation raster. It cannot establish physical flood behaviour, which also depends on hydrology and other environmental factors.

## 7. Self-hostile kill check

### Strongest threat — Transmit the merge tree directly

A sufficiently compact contour-tree representation could answer all requested connectivity queries without transmitting a conventional elevation image.

This deserves a dedicated baseline including vertex-to-component assignment, critical heights and tree topology.

Let

\[
R_{\mathrm{tree}}
=
R_{\mathrm{assignment}}+
R_{\mathrm{topology}}+
R_{\mathrm{height}}.
\]

If \(R_{\mathrm{tree}}\leq65,536\) bits and the resulting query error is lower, abandon the proposed correction codec.

The interesting regime occurs when assigning arbitrary spatial locations to their relevant branches dominates the tree description cost.

**Why a 300-bit answer cannot generally suffice:** A terrain containing \(m\) independently variable passes produces at least \(2^m\) distinguishable connectivity patterns. Supporting arbitrary queries that expose these passes requires at least \(m\) bits in the worst case. A single \(256\times256\) raster can accommodate considerably more than 300 such independently queryable structures.

**PhD-scale question:** Can we develop a rate-distortion theory in which the cost of an error is governed by the number of future relational decisions that share its topological bottleneck?

---

# Proposal 2 — Can Two-Bit Tokens Behave Like Eight-Bit Features?

**Migrated discipline:** Discrepancy theory, survey sampling and dependent randomized rounding.

**Research priority:** Highest for alignment with neural semantic representation research.

## 1. Working title and transferred mechanism

### *Spatially Coupled Quantization for Unknown Future Visual Queries*

A sender transmits a dense visual feature field. The receiver subsequently supplies arbitrary regions, visual exemplars or semantic prototypes and performs interactive recognition.

Standard scalar quantization treats rounding errors independently. Survey sampling offers a different mechanism through **systematic dependent rounding**, which preserves aggregate quantities despite coarse individual decisions.

For one feature channel, write the normalized coefficient as

\[
z_i=\lfloor z_i\rfloor+p_i,\qquad p_i\in[0,1).
\]

Order spatial tokens along a Morton curve. Define

\[
P_i=\sum_{j\leq i}p_j,
\]

and draw one \(U\sim\mathrm{Uniform}(0,1)\) per channel.

Transmit

\[
q_i=\lfloor z_i\rfloor+
\lfloor P_i+U\rfloor-
\lfloor P_{i-1}+U\rfloor.
\]

Each coefficient has exactly the same marginal rounding distribution as ordinary stochastic rounding.

However, for every contiguous interval \(I\),

\[
\left|\sum_{i\in I}(q_i-z_i)\right|<1.
\]

The proposed migration exploits spatial ordering to preserve a large family of unknown future region queries without transmitting region descriptions.

## 2. Core phenomenon and prediction

**The sender can improve the accuracy of future visual reasoning without assigning additional bits to any feature token.**

Consider a region of \(m\) tokens represented by its average embedding.

Independent rounding produces typical average error scaling as

\[
O\left(\frac{\Delta}{\sqrt m}\right).
\]

Dependent rounding gives the deterministic bound

\[
\left|\overline e_R\right|
<
\frac{r_R\Delta}{m},
\]

where \(r_R\) is the number of contiguous runs occupied by that region in the token ordering.

Aligned square regions in Morton order can occupy a single run.

**Prediction:** With identical two-bit symbols, spatially coupled rounding produces over threefold lower pooled embedding error on aligned \(8\times8\) token regions and at least a three-percentage-point improvement in low-margin semantic decisions.

Individual-token recognition should remain statistically unchanged.

## 3. Competing explanations

| | H1 — Query-dependent discrepancy | H2 — Marginal quantization quality |
|---|---|---|
| Source of semantic error | Spatial accumulation of correlated feature errors | Individual token precision and feature-channel range |
| Spatial permutation | Destroys much of the gain | Little systematic effect |
| Increasing query area | Improves relative advantage for compact regions | Similar improvements across all quantizers |
| Single-token queries | No expected advantage | Gains should follow local fidelity |

The hypotheses make different predictions even when expected per-token squared distortion is identical.

## 4. Decisive single-variable intervention

Change **only the token ordering in the cumulative rounding algorithm**.

1. **Treatment:** Morton spatial ordering.
2. **Negative control:** Uniformly random spatial permutation.
3. **Geometric control:** Raster ordering.
4. **Classical control:** Independent stochastic rounding and optimized deterministic range-adaptive scalar quantization.

All coupled arms use the same feature tensor, PCA basis, quantization intervals, random-offset distribution, cumulative-sum operations and bit packing.

The receiver simply dequantizes the symbols in canonical spatial order. It does not need the random offsets or traversal order.

Evaluate three query families:

- Compact, multiscale square regions.
- Irregular ground-truth object regions.
- Spatially dispersed token sets with matched cardinality.

The decisive result is an interaction between traversal order and query geometry. H1 predicts that dispersed sets lose the advantage.

## 5. Cheapest decisive falsifier

**Budget:** At most 15 A800 GPU-min. Zero training.

**Exact frozen backbone:** [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small).

Resize images to \(448\times448\). Extract the final \(32\times32\) grid of 384-dimensional patch tokens, excluding the CLS token.

Fit a 32-dimensional PCA basis to a batch of 16 transmitted images. Use channelwise two-bit quantization with identical ranges across experimental arms.

| Component | Bytes |
|---|---:|
| Header | 64 |
| PCA basis, \(384\times32\), FP16 | 24,576 |
| Feature mean, 384 FP16 values | 768 |
| 32 lower and upper bounds, FP16 | 128 |
| \(16\times1024\times32\times2\) bits | 131,072 |
| Padding | 64 |
| **Source stream** | **156,672** |
| **Total RS-protected wire stream** | **198,144** |

This gives approximately 0.494 wire bits per input pixel.

### Pilot

- Use 128 training images to construct receiver-side semantic prototypes from annotated regions.
- Evaluate four independent 16-image validation batches.
- Sweep region sizes of \(1, 4, 16, 64\) tokens.
- Repeat quantization over 16 random offsets without repeating backbone inference.
- Include a codec arm that transmits images using AVIF followed by receiver-side DINOv2 inference.

**Kill immediately if:**

- Morton ordering fails to reduce pooled quantization MSE by at least 50% on aligned \(8\times8\) regions.
- The gains disappear after embedding normalization.
- Large reductions in pooled numerical error produce less than one percentage point of improvement on low-margin semantic queries.

The third condition is particularly important. A discrepancy theorem alone does not establish a useful semantic communication problem.

## 6. Dataset and ground-truth metric

**Dataset:** [PASCAL VOC 2012 — semantic segmentation](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/).

**Independent source unit:** A disjoint 16-image batch, because PCA parameters are shared across that batch.

Construct receiver-side class prototypes by averaging normalized features from training regions of the corresponding ground-truth class.

For a validation query region \(R\),

\[
\hat y_R=
\arg\max_c
\cos\left(
\frac{1}{|R|}\sum_{i\in R}\hat f_i,\mu_c
\right).
\]

Evaluate regions with at least 80% ground-truth class purity, excluding void labels.

### Primary metrics

- Macro-averaged region classification accuracy.
- Accuracy on the lowest quartile of uncompressed prototype margins.
- Semantic segmentation mIoU for multiscale region voting.
- Query decision disagreement relative to uncompressed features, reported separately from ground-truth accuracy.

Use [ADE20K](https://ade20k.csail.mit.edu/) as a larger-vocabulary replication.

These datasets test semantic retention under spatial aggregation. They cannot by themselves establish general-purpose VLM reasoning or arbitrary natural-language understanding.

## 7. Self-hostile kill check

### Strongest threat — Haar-transform coding of the feature field

A multiscale transform can explicitly preserve regional means with high precision. It may capture the entire benefit of dependent rounding.

Compare against rate-optimized Haar and DCT feature coding, including PCA residual coding, coefficient significance maps and all side information.

For a query region \(R\),

\[
\operatorname{Var}\left(\sum_{i\in R}e_i\right)
=
\sum_{i\in R}\operatorname{Var}(e_i)
+
2\sum_{i<j}\operatorname{Cov}(e_i,e_j).
\]

Range-adaptive quantization primarily improves the first term. The proposed mechanism directly manipulates the second.

The theoretical opportunity exists when

\[
r_R\ll\sqrt{|R|}.
\]

The phase boundary is explicit. Highly fragmented query regions can eliminate the advantage. Transform coding may dominate when the query distribution is accurately known and concentrated on fixed scales.

**Why a 300-bit answer cannot generally suffice:** The receiver can supply previously unavailable visual exemplars and request similarities for arbitrary subsets of 1,024 spatial locations. Even the restricted problem of preserving one independently variable binary comparison at every location requires 1,024 bits in the worst case. The full contract supports many comparisons and pooled continuous embeddings.

A separate direct-label baseline should transmit the best available segmentation map. If that baseline answers the entire evaluation suite adequately, the evaluation suite is too narrow to support the research claim.

**PhD-scale question:** Can quantization error dependence become an independent semantic coding resource, with provable guarantees determined by the geometry of future queries?

---

# Proposal 3 — Paying Bits for Geometry to Make Appearance Compressible

**Migrated discipline:** Functional data analysis, phase–amplitude separation and curve registration.

**Research priority:** Highest for generative vision and inverse-rendering integration.

## 1. Working title and transferred mechanism

### *Registration Before Compression: Separating Geometric Phase from Appearance in Neural Relighting*

Consider a sender observing an object under 96 calibrated illumination directions. The receiver wants to generate interactive relighting, inspect appearances and compare material responses under future lighting choices.

At pixel \(p\), the observed appearance is a function of illumination direction

\[
x_p(\ell)=I(p,\ell).
\]

Specular responses can be visually similar across pixels while peaking at different illumination directions.

Functional data analysis distinguishes:

- **Amplitude variation**, describing differences in response shape.
- **Phase variation**, describing displacement of otherwise similar responses.

Migrate curve registration into source coding.

Estimate a local diffuse vector \(g_p\), derive a normal \(n_p\), and use it to define a permutation \(P_p\) of illumination samples ordered according to their angular distance from the predicted mirror direction.

Subtract the diffuse prediction and register the residual:

\[
r_p=x_p-\max(0,Lg_p),
\]

\[
z_p=P_p r_p.
\]

Apply a shared low-rank representation to the registered residual matrix \(Z\). The receiver reconstructs the residual and applies \(P_p^{-1}\).

The communication problem introduces an explicit trade-off between the cost of transmitting registration information and the reduction in appearance complexity.

## 2. Core phenomenon and prediction

**Moving highlights may appear high-dimensional principally because the sender represents them in the wrong coordinates.**

Suppose each pixel has an identical narrow specular lobe, shifted according to its surface orientation.

In the original illumination coordinates, these responses can span a high-dimensional subspace. After perfect registration, the same responses can form a rank-one matrix.

Consequently, transmitting geometry can reduce the total communication cost of appearance, even when the receiver never explicitly requests a surface normal map.

**Prediction:** For glossy objects, normal-conditioned registration reduces rank-two residual reconstruction error by at least 30% and improves highlight retrieval F1 by at least 0.10 at fixed wire cost.

The improvement should be substantially smaller for diffuse objects.

## 3. Competing explanations

| | H1 — Geometric phase variation | H2 — Intrinsic appearance complexity |
|---|---|---|
| Source of high rank | Misalignment of similar reflectance responses | Different materials, visibility, interreflections and cast shadows |
| Correct registration | Produces rapid singular-value decay | Produces limited systematic improvement |
| Permuted normals | Destroys the gain | Similar to correctly aligned processing |
| Sensitivity to normal noise | Predictable degradation as angular error grows | Weak or inconsistent dependence |

## 4. Decisive single-variable intervention

Transmit exactly the same fitted diffuse vectors and use the same rank-two residual codec in every causal arm.

Change **only the normal-to-pixel correspondence used for residual registration**.

- **Treatment:** Correctly associated estimated normals.
- **Negative control:** Spatially permuted normals within diffuse-intensity bins.
- **Classical control:** A common illumination ordering for all pixels.
- **Additional control:** Diffuse-angle ordering instead of mirror-direction ordering.

All arms execute the same sorting, factorization, quantization and reconstruction kernels.

Supply the same permutation rule to the receiver through the fixed codec mode. A deterministic permutation can be derived from an agreed seed stored in the header.

A common column permutation preserves singular values exactly. This provides a particularly strong mathematical control against implementation artifacts.

## 5. Cheapest decisive falsifier

**Budget:** At most 15 A800 GPU-min. No training or learned weights.

Use the public DiLiGenT benchmark.

Start with four objects covering different reflectance characteristics, such as `ball`, `cow`, `bear` and `pot1`.

Use the calibrated green-channel intensity stack, sampling a \(128\times128\) grid over each object's foreground bounding box. Retain the foreground mask.

Estimate diffuse vectors with a fixed number of robust least-squares iterations. Derive all registration coordinates from the transmitted FP16 vectors.

Use a rank-two SVD of the registered residuals, with symmetric int8 spatial coefficients.

| Component | Bytes |
|---|---:|
| Header | 64 |
| Binary foreground mask | 2,048 |
| 96 lighting directions, three FP32 values each | 1,152 |
| 96 intensity calibration values, FP32 | 384 |
| \(128^2\times3\) diffuse vector, FP16 | 98,304 |
| \(128^2\times2\) residual coefficients, int8 | 32,768 |
| \(96\times2\) residual basis, FP16 | 384 |
| Two FP16 coefficient scales | 4 |
| Padding | 60 |
| **Source stream** | **135,168** |
| **Total RS-protected wire stream** | **170,280** |

The background is reconstructed as zero. Fixed-size arrays are charged in full even outside the foreground.

Compute the energy beyond rank \(r\):

\[
E_r(Z)=
\frac{\sum_{j>r}\sigma_j^2(Z)}
{\sum_j\sigma_j^2(Z)}.
\]

**Kill immediately if:**

- Correct registration reduces \(E_2\) by less than 15% relative to the common-ordering baseline on glossy objects.
- Permuted normal registration performs comparably.
- Quantized normal errors eliminate the apparent advantage.
- Improved singular-value decay fails to improve actual relighting fidelity.

## 6. Dataset and ground-truth metric

**Dataset:** [DiLiGenT — Benchmark Dataset for Photometric Stereo](https://sites.google.com/site/photometricstereodata).

The benchmark provides real objects under multiple calibrated lighting conditions, together with reference surface information.

**Independent source unit:** One physical object, with all its illumination images grouped together.

### Primary metric A — Highlight retrieval

For foreground pixel \(p\), let \(T_p\) denote the eight brightest measured illumination directions and \(\hat T_p\) their reconstructed counterparts.

\[
F_{\mathrm{highlight}}
=
\frac{1}{|\Omega|}
\sum_{p\in\Omega}
\frac{|T_p\cap\hat T_p|}{8}.
\]

Use a fixed deterministic tie-breaking convention.

### Primary metric B — Future relighting accuracy

Generate 256 receiver-side lighting mixtures \(w_j\) after transmission, with nonnegative weights summing to one.

\[
D_{\mathrm{relight}}=
\frac{1}{256}\sum_j
\frac{
\left\|Xw_j-\hat Xw_j\right\|_1
}{
\left\|Xw_j\right\|_1+\epsilon
}.
\]

Include sparse directional mixtures and broad environment-like mixtures.

### Secondary metric

Pairwise illumination preference accuracy for light pairs whose measured intensity difference exceeds a preregistered margin.

The dataset establishes fidelity to measured reflectance responses and their linear combinations. It cannot independently establish accuracy under arbitrary continuous lighting directions, novel viewpoints or complex dynamic illumination.

## 7. Self-hostile kill check

### Strongest threat — Explicit parametric reflectance coding

A normal map plus diffuse albedo, specular amplitude and roughness may provide a much cheaper representation than a registered residual basis.

The strongest competitor should fit a compact microfacet reflectance model, transmit its parameters and spend all remaining bytes on optimized residual coding.

Also compare against conventional PCA, robust PCA, sparse highlight coordinates and VTM coding of illumination-ordered image sequences.

Let \(R_g\) be the additional registration information and \(R_{\mathrm{raw}}(D)\), \(R_{\mathrm{reg}}(D)\) the residual rates needed to reach distortion \(D\).

Registration is economically justified only when

\[
R_{\mathrm{raw}}(D)-R_{\mathrm{reg}}(D)>R_g.
\]

For the matched diffuse-plus-residual intervention, \(R_g=0\) incrementally because all arms already transmit the diffuse vectors. The unrestricted competitive comparison must charge their complete cost.

A second boundary concerns angular uncertainty. For a highlight of characteristic width \(\sigma_h\), registration becomes unreliable when orientation-induced displacement is comparable to or larger than \(\sigma_h\).

**Why a 300-bit answer cannot generally suffice:** The receiver selects illumination mixtures and spatial inspection locations after receipt. Even encoding an independently variable peak direction among 96 possibilities at only 1,024 locations requires approximately

\[
1024\log_2(96)\approx6,743\text{ bits}
\]

in the unrestricted worst case. Full relighting additionally requires amplitude, response shape and visibility information.

**PhD-scale question:** Can a semantic encoder discover the cheapest content-dependent coordinate system in which an entire family of future generative outputs becomes compressible?

---

# Comparative Research Decision

| Criterion | 1. Topological bottlenecks | 2. Spatial discrepancy | 3. Angular registration |
|---|---|---|---|
| External mathematical mechanism | Merge-tree filtration | Dependent rounding | Functional registration |
| Fundamental coding resource | Nonlocal consequence of errors | Error covariance | Representation coordinates |
| Main causal variable | Correction priority | Spatial traversal order | Geometric correspondence |
| Strongest hostile baseline | Compressed merge tree | Multiscale transform coding | Parametric reflectance coding |
| Zero-training falsifier | CPU | Frozen DINOv2 | Matrix factorization |
| Mathematical tractability | Very high | Very high | High |
| Direct fit with AI/DeepJSCC background | Moderate | Very high | Very high |
| Generative modeling extension | Moderate | High | Very high |
| Principal research risk | Specialized application | Classical transforms dominate | Existing reflectance representations dominate |

## Recommended first bet — Proposal 2

Its strongest scientific feature is that **two encoders can have identical bitrate, identical per-token error distributions and identical expected local distortion, yet produce systematically different downstream semantic accuracy**.

That creates a particularly clean causal research program:

1. Establish the discrepancy effect analytically and with frozen visual features.
2. Characterize which future query geometries benefit.
3. Develop learned, query-distribution-aware dependent quantizers.
4. Extend the mechanism to hierarchical visual tokens, generative conditioning and progressively transmitted feature fields.
5. Determine whether the advantage survives unrestricted classical transform coding and image-codec-plus-inference baselines.

The central thesis is explainable in three minutes:

> When future users combine many visual tokens to answer questions, the sender should control how quantization errors combine. The relationship between errors may be as important as the precision of individual tokens.

**Proposal 1** is the strongest alternative if the objective is a distinctive mathematical thesis. **Proposal 3** is the strongest alternative if the objective is a direct path into generative semantic communication and physically grounded visual synthesis.