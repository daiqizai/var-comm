# R6-A — Three research proposals for verifiable generative semantic communication

**My strongest recommendation is Proposal 3 for theoretical depth, Proposal 1 for experimental tractability, and Proposal 2 for an immediately understandable factuality problem.**

The three proposals investigate different structural failures of continuous neural representations.

| Proposal | Structural failure | Scientific object | Primary ground truth |
|---|---|---|---|
| **1. Stereo phase coherence** | Spatial sampling errors become inconsistent across views | Cross-view quantization error covariance | Disparity and metric depth |
| **2. Quantitative identity binding** | Reconstructed measurements become associated with the wrong series | Permutation structure of latent representations | Numerical time series |
| **3. The price of geometric validity** | A plausible reconstruction must commit to an uncertain physical configuration | Geometry of conditional uncertainty | Continuous 3D object orientation |

All quantitative thresholds below are **proposed falsification criteria, not measured results**. The literature establishes the neighboring problems. The specific scientific hypotheses remain to be tested.

---

# Proposal 1 — When generative reconstruction breaks stereo geometry

## 1. Title & scientific question

### Phase-Coherent Neural Compression for Geometrically Faithful Stereo Reconstruction

**At fixed bitrate, perceptual quality and latent distortion, does the relative sampling phase of two compressed neural representations determine whether a generative decoder preserves metric depth?**

The three-minute explanation is straightforward.

A stereo camera observes the same object from two positions. A generative decoder reconstructs a convincing object in each image. Nevertheless, if it moves the object's edges differently in the two views, the reconstructed scene acquires incorrect depth.

The crucial variable may be **how reconstruction errors correlate across views**.

Existing work already explores generative stereo compression, including [SDiD, ICML 2026](https://proceedings.mlr.press/v306/xia26l.html). Separately, [Alias-Free Latent Diffusion Models, CVPR 2025](https://arxiv.org/abs/2503.09419) establishes that latent diffusion architectures suffer from spatial shift inconsistency.

The research opportunity is to investigate whether these phenomena interact through a predictable, rate-dependent geometric distortion mechanism.

## 2. Core phenomenon or prediction

Suppose a corresponding physical edge appears at coordinates \(x_L,x_R\), with disparity

\[
d=x_L-x_R.
\]

After reconstruction, the edge locations have errors \(\epsilon_L,\epsilon_R\). Therefore,

\[
\hat d-d=\epsilon_L-\epsilon_R.
\]

For equally distributed, zero-mean localization errors with variance \(\sigma^2\) and correlation \(\rho\),

\[
\mathbb E[(\hat d-d)^2]
=2\sigma^2(1-\rho).
\]

Two codecs can consequently have identical monocular reconstruction errors while producing substantially different depth accuracy.

### The deeper prediction

For a neural autoencoder with spatial downsampling factor \(s\), reconstruction error may depend periodically on the position of an edge relative to its latent sampling grid.

A simple first-harmonic model predicts

\[
D_{\mathrm{disp}}(d)
\approx C+A\left[1-\cos\left(\frac{2\pi d}{s}\right)\right].
\]

This is a testable approximation. The periodicity is the important prediction.

Corresponding structures separated by a half-stride may experience opposing geometric errors, even when each reconstructed image looks convincing.

**Proposed experimental gates**

- At 256, 512 and 1,024 total bits per stereo crop pair, observe a reproducible stride-related component in excess disparity MSE.
- Changing relative sampling phase reduces disparity MSE by at least **15%** at two rates.
- Mean latent MSE remains within 5%, and LPIPS changes by less than 0.01.
- The effect persists after continuous disparity calibration.

The particularly interesting result would be a stronger periodic component under generative refinement than under deterministic VAE reconstruction.

## 3. Two competing explanations

| | Explanation |
|---|---|
| **H1 — Representation-induced geometric inconsistency** | Quantization and generative reconstruction amplify sampling-phase-dependent spatial errors. Relative latent alignment controls the covariance of these errors and therefore depth accuracy. |
| **H2 — Ordinary distortion and estimator error** | Depth degradation is explained by conventional information loss, stereo matcher bias or insufficient joint compression. Joint PCA-VQ, disparity-compensated residual coding and calibrated continuous disparity estimation eliminate the apparent advantage. |

H2 must include:

- Independent PCA-VQ on both continuous latent tensors.
- Joint PCA-VQ on their concatenation.
- Disparity-compensated prediction followed by residual VQ.
- Standard learned stereo compression.
- Equal-total-bit FEC-protected versions under channel errors.

A further lethal control is a receiver that estimates disparity directly from the received representations, bypassing image generation.

If the direct receiver eliminates the effect, the finding concerns generative rendering fidelity. Claims about fundamental information loss must then be narrowed accordingly.

## 4. Decisive mechanistic intervention

### Change only the relative origin of the latent sampling grids.

For an eightfold-downsampling VAE:

1. Apply a shared, randomly selected horizontal offset to both input crops.
2. Add a controlled relative offset \(k\in\{0,\ldots,7\}\) to the right crop.
3. Encode and quantize using identical frozen models and codebooks.
4. Decode and undo the offsets.
5. Evaluate the identical central image region using sufficient surrounding margins.

The offset schedule is predetermined and available to both endpoints. No ground-truth disparity is supplied.

The predicted response becomes

\[
D_{\mathrm{disp}}(d,k)
\approx C+A\left[1-\cos\left(\frac{2\pi(d-k)}{s}\right)\right].
\]

**The decisive observation is whether the error pattern moves with the deliberately shifted grid.**

This separates architecture-induced distortion from naturally difficult scene geometry.

For an operational codec, subsequently estimate a useful phase from source-side stereo matching. Charge every transmitted alignment parameter to the budget and provide the same alignment information to competing methods.

## 5. Cheapest decisive falsification experiment

**Frozen components**

- [Stable Diffusion KL-f8 VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original), deterministic posterior mean.
- PCA followed by product vector quantization.
- [RAFT-Stereo pretrained weights](https://github.com/princeton-vl/RAFT-Stereo).
- A conventional subpixel stereo matcher as an independent measurement system.

**Protocol**

- Use approximately 1,000 stereo crop pairs of \(128\times128\) pixels.
- Test 256, 512 and 1,024 bits per pair.
- Evaluate all eight relative offsets on the same crops.
- Repeat without quantization to measure the underlying encoder-decoder contribution.
- Add fixed-step diffusion refinement only if the deterministic test reveals a meaningful signal.

Fit sine and cosine regressors to excess disparity error using source-pixel fixed effects across offsets.

For a stricter check, directly measure corresponding edge displacements against ground-truth geometry, avoiding dependence on a learned stereo matcher.

**Kill the proposal if** the harmonic disappears after subtracting the uncompressed control, fails to move with the imposed grid shift, or disappears under strong joint coding and calibrated decoding.

## 6. Ideal public dataset & independently verifiable evaluation

**Dataset:** [Spring stereo and scene-flow dataset](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi%3A10.18419%2FDARUS-3376).

The dataset provides rendered stereo imagery and high-resolution ground-truth disparity. Its [official documentation](https://www.spring-benchmark.org/faq) specifies camera geometry and the conversion from disparity to depth.

- **License:** CC BY 4.0.
- **Transmission unit:** One synchronized stereo crop pair.
- **Independent statistical unit:** Source sequence. Split and bootstrap by sequence to prevent adjacent-frame leakage.

| Metric | Definition |
|---|---|
| Disparity MSE | \(\frac1N\sum_i(\hat d_i-d_i)^2\) |
| Metric depth AbsRel | \(\frac1N\sum_i|\hat Z_i-Z_i|/Z_i\), for finite valid depths |
| Inverse-depth MSE | \(\frac1N\sum_i(1/\hat Z_i-1/Z_i)^2\) |
| Cross-view error covariance | Covariance of corresponding reconstructed edge displacements |
| Perception | LPIPS, DISTS and blinded stereo-view quality assessment |
| Representation distortion | MSE in the original continuous latent coordinates |

### Why this could sustain a PhD

The initial experiment tests a specific physical mechanism. A successful result opens questions about geometry-preserving tokenization, sampling-equivariant generative autoencoders, multiview distortion theory and covariance-aware source coding.

**Main risk:** Strong existing stereo compression methods may already suppress most of the effect. The phase intervention makes that relatively inexpensive to discover.

---

# Proposal 2 — When generative codecs preserve the numbers but lose their identities

## 1. Title & scientific question

### Identity-Preserving Latent Representations for Quantitative Visual Communication

**Does spatial neural compression systematically preserve the visible distribution of numerical measurements while destroying their association with the entities they describe?**

Imagine a chart showing electricity consumption for several customers.

After transmission, the chart remains visually plausible. Nearly every line segment is in a reasonable position. The colors, slopes and overall distribution appear correct.

However, after two lines cross, the reconstructed chart associates subsequent consumption values with the wrong customers.

This is a **quantitative identity-binding failure**.

Existing chart extraction work such as [LineFormer](https://arxiv.org/abs/2305.01837) treats individual line recovery as an instance-segmentation problem. The proposed research asks how finite-rate representation geometry changes the information available for recovering these identities.

## 2. Core phenomenon or prediction

Let \(Y\in\mathbb R^{K\times T}\) denote the true values of \(K\) named series at \(T\) positions.

Define identity-sensitive distortion

\[
D_{\mathrm{id}}
=\frac{1}{KT}\sum_{k,t}(\hat Y_{k,t}-Y_{k,t})^2.
\]

Define an identity-insensitive measure using the optimal assignment at each position:

\[
D_{\mathrm{set}}
=\frac{1}{KT}\sum_t
\min_{\pi_t\in S_K}
\sum_k(\hat Y_{\pi_t(k),t}-Y_{k,t})^2.
\]

The difference

\[
D_{\mathrm{bind}}=D_{\mathrm{id}}-D_{\mathrm{set}}
\]

measures numerical error attributable to incorrect assignment beyond unordered measurement distortion.

A line chart can achieve small \(D_{\mathrm{set}}\) and large \(D_{\mathrm{id}}\).

### Why continuous Bayesian decoding cannot automatically solve this

Suppose two reconstructed measurements have possible values \(a,b\), with posterior probability \(p\) that their assignments were exchanged.

The optimal squared-error estimate for the first measurement is

\[
\hat y=(1-p)a+pb.
\]

Its conditional Bayes risk is

\[
p(1-p)(a-b)^2.
\]

Even perfect confidence calibration leaves a continuous loss whenever identity information has been destroyed.

With multiple crossings, the scientific object becomes the posterior over **entire assignment trajectories**.

### Proposed predictions

For charts containing 4–6 series and 48–96 measurements per series:

- Increasing the number of ambiguous crossings increases \(D_{\mathrm{bind}}\) faster than \(D_{\mathrm{set}}\).
- At 256–1,024 bits, assignment error accounts for at least **25% of numerical MSE** in a prespecified high-crossing subset.
- Identity-aware quantization reduces numerical Bayes risk by at least **20%** while maintaining comparable unordered numerical distortion and perception.
- Identity-aware coding may willingly accept higher ordinary latent MSE.

The last result would be particularly scientifically valuable because it would establish a mismatch between Euclidean latent fidelity and quantitative fidelity.

## 3. Two competing explanations

| | Explanation |
|---|---|
| **H1 — Binding information is structurally underrepresented** | Spatial tokenization and local reconstruction losses preferentially preserve visible line geometry while discarding the long-range associations required to recover named trajectories. |
| **H2 — Ordinary measurement loss or chart-parser weakness** | Most errors result from insufficient resolution, poor color recovery or an inadequate downstream parser. PCA-VQ with an optimal continuous trajectory decoder is competitive. Explicit numerical source coding dominates the proposed approach. |

The strongest H2 baseline is particularly important here.

**Extract the numerical series at the transmitter and compress them directly** using predictive coding, transform coding or piecewise-linear approximation, followed by chart rendering at the receiver.

The extractor receives the same raster image available to the neural codec. An additional oracle-table baseline establishes what becomes possible when the transmitter already possesses the underlying data.

If direct source coding dominates across the relevant perception–distortion frontier, abandon the claim that a specialized generative representation is preferable for that operating regime.

## 4. Decisive mechanistic intervention

### Change only whether quantization preserves named or unordered measurements.

Use the same frozen image encoder, latent codebook, candidate bitstreams and generative decoder.

For every source chart, construct a fixed-size candidate set of equal-length product-VQ reconstructions. Decode all candidates using the same computation.

Let \(F\) be a frozen, differentiable or conventional soft chart extractor. Score each candidate using

\[
J_\lambda =
D_z+\alpha D_{\mathrm{perc}}
+\beta\left[
(1-\lambda)D_{\mathrm{set}}
+\lambda D_{\mathrm{id}}
\right].
\]

Here, the numerical comparisons are between the source-side extracted measurements and the candidate's extracted measurements.

The experimental variable is solely \(\lambda\).

- Both arms calculate both measurements.
- Both evaluate the same candidate count.
- Both transmit the selected ordinary VQ bitstream.
- Neither receives the underlying numerical table during coding.

This intervention tests whether existing latent codewords already contain a favorable identity-preserving alternative that conventional latent distortion systematically rejects.

A successful result motivates a deeper representation-learning program involving series-conditioned tokenization and long-range association-aware latent spaces.

## 5. Cheapest decisive falsification experiment

**Frozen components**

- [DINOv2-based representation autoencoder and pretrained decoder](https://github.com/lupin4/rae).
- Stable Diffusion KL-f8 VAE as an architectural comparison.
- PCA/product-VQ with approximately 32–128 eight-bit code indices.
- Color-based numerical extraction and a second independent chart parser.

**Protocol**

Generate around 3,000 controlled charts from public numerical measurements.

Manipulate independently:

1. Crossing density.
2. Inter-series color distance.
3. Measurement separation after crossings.
4. Line thickness and chart resolution.

Use counterfactual pairs in which two trajectories exchange their continuations at intersections while retaining nearly identical unordered geometry.

Evaluate the uncompressed frozen autoencoder first. If the backbone already destroys essentially all chart information, it is unsuitable for the test.

Then compare three receiver types:

- Numerical extraction from the reconstructed image.
- A calibrated trajectory estimator operating directly on decoded latent features.
- Posterior averaging over candidate series associations using continuous squared-error loss.

**Kill the proposal if** crossing density provides no additional predictive power after controlling for unordered numerical accuracy, if the effect is exclusive to one chart parser, or if a strong conventional codec matches the identity-aware representation throughout the useful rate region.

## 6. Ideal public dataset & independently verifiable evaluation

### Primary controlled dataset

[UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams2011).

It contains electricity-consumption measurements for 370 clients at 15-minute intervals.

- **License:** CC BY 4.0.
- **Transmission unit:** One multiseries chart constructed from a specified time window.
- **Independent statistical unit:** Disjoint client group and time block.
- **Ground truth:** Original numerical measurements and known series identities.

Render standardized charts with fixed public axis conventions, randomized palettes and retained source tables.

### External validation

[IBM Granite ChartNet](https://huggingface.co/datasets/ibm-granite/ChartNet), licensed under CDLA-Permissive-2.0, includes chart images, associated tables and descriptions. Use its multiseries charts to test transfer beyond controlled rendering.

| Metric | Purpose |
|---|---|
| Identity-sensitive normalized RMSE | Primary factual distortion |
| Optimal-assignment RMSE | Unordered numerical fidelity |
| \(D_{\mathrm{bind}}\) | Numerical error attributable to association |
| Integrated trajectory error | Long-range quantitative fidelity |
| Per-series cumulative error | Error in total consumption or other aggregates |
| LPIPS and latent MSE | Visual and representation fidelity |

Normalize numerical errors by the displayed axis range. Evaluate every required series and position, including uncertain or missing predictions through a prespecified continuous fallback.

### Why this could sustain a PhD

The general research problem extends beyond charts to document tables, object trajectories, medical measurements, spatial relations and repeated objects in generative reconstruction.

It asks whether **the topology of associations is an independently compressible component of semantic information**.

**Main risk:** Direct numerical coding is extremely competitive. This proposal is strongest when the transmitter receives a raster image, generalized visual reconstruction matters, and the semantic queries are not completely specified in advance.

---

# Proposal 3 — The irreducible price of generating a physically valid answer

## 1. Title & scientific question

### Rate–Distortion–Geometric Validity: How Latent Quantization Shapes the Cost of Generative Commitment

**Can two neural codecs with equal optimal continuous estimation error nevertheless have fundamentally different minimum errors when the receiver must generate one physically valid reconstruction?**

Consider a compressed image of a rigid object whose front and back have similar appearances.

The receiver is uncertain about its orientation.

A conventional Bayesian estimator can average the possible orientations in an unconstrained representation. A physically valid generative reconstruction must depict a particular orientation.

Different latent quantizers may distribute ambiguity differently:

- One leaves moderate uncertainty in almost every image.
- Another reconstructs most images perfectly but creates severe ambiguity in a minority.

Even when their optimal continuous estimation errors are identical, the cost of generating a valid physical scene can differ.

This is the most theoretically promising of the three proposals.

## 2. Core phenomenon or prediction

Begin with planar orientation, represented continuously as

\[
U=(\cos\theta,\sin\theta),\qquad \|U\|=1.
\]

Let \(M\) denote the received message, including any channel corruption.

Define

\[
\mu(M)=\mathbb E[U\mid M],
\qquad
r(M)=\|\mu(M)\|.
\]

The scalar \(r\in[0,1]\) measures orientation concentration.

### A. Optimal unrestricted continuous estimation

The conditional mean minimizes squared error:

\[
D_{\mathrm{free}}(M)=1-r^2.
\]

### B. Optimal physically valid reconstruction

A valid orientation must satisfy \(\|\hat U\|=1\).

The optimal constrained decoder chooses

\[
\hat U_{\mathrm{valid}}=\frac{\mu}{\|\mu\|},
\]

with any unit direction permissible when \(r=0\).

Its conditional distortion is

\[
D_{\mathrm{valid}}(M)=2(1-r).
\]

Therefore, the exact additional price of geometric validity is

\[
\boxed{
D_{\mathrm{valid}}-D_{\mathrm{free}}
=\mathbb E[(1-r)^2].
}
\]

These equations use continuous squared error and the optimal Bayesian receiver.

### The scientifically interesting consequence

At fixed unrestricted Bayes distortion,

\[
D_{\mathrm{free}}=1-\mathbb E[r^2],
\]

the valid-reconstruction distortion is

\[
D_{\mathrm{valid}}=2(1-\mathbb E[r]).
\]

Thus, two quantizers with equal \(\mathbb E[r^2]\) can have different optimal physically valid distortion because they induce different distributions of posterior concentration.

#### Exact illustrative comparison

| Property | Codec A | Codec B |
|---|---:|---:|
| Posterior concentration | \(r=\sqrt{0.8}\) always | \(r=1\) for 80%, \(r=0\) for 20% |
| Optimal unrestricted MSE | 0.200 | 0.200 |
| Optimal valid-orientation MSE | 0.211 | 0.400 |
| Additional validity cost | 0.011 | 0.200 |

Codec B has approximately **89% higher optimal valid-orientation distortion**, despite identical unrestricted Bayes MSE.

This is an analytical example of the mechanism, independent of any small-bit construction. The experimental question is whether realistic neural quantizers induce consequential differences of this kind.

### Additional sharp prediction

An exact conditional posterior sampler satisfies

\[
D_{\mathrm{sample}}=2D_{\mathrm{free}}.
\]

Consequently, the distinction above disappears for exact posterior sampling at matched unrestricted Bayes risk.

That is a particularly valuable negative control. It separates the cost of requiring a valid point estimate from the cost of requiring posterior-distributed samples.

Prior [distortion–perception theory](https://proceedings.mlr.press/v162/yan22b.html) already studies optimal perceptual reconstruction, and [Implicit-PDF](https://research.google/pubs/implicit-pdf-non-parametric-representation-of-probability-distributions-on-the-rotation-manifold/) studies uncertainty over object rotations. The proposed contribution concerns how finite-rate representation design changes the distribution of geometric uncertainty and its constrained Bayes cost.

## 3. Two competing explanations

| | Explanation |
|---|---|
| **H1 — Quantization-induced uncertainty geometry** | Conventional neural quantization concentrates posterior ambiguity into geometrically difficult regions. An uncertainty-aware representation can redistribute that ambiguity and improve the best physically valid reconstruction at comparable unrestricted distortion. |
| **H2 — Calibration, ordinary rate allocation or explicit pose coding** | Observed differences disappear with accurate posterior inference, optimal conditional decoding, supervised pose-sensitive PCA-VQ or direct orientation transmission. Practical generative failures arise from poor decoder implementation. |

The theoretical identity survives H2. The proposed **neural codec advantage** may fail.

That distinction gives the research a useful theoretical foundation even if early engineering approaches underperform.

## 4. Decisive mechanistic intervention

### Change the quantizer objective from unrestricted to geometrically constrained Bayes risk.

Use identical continuous image features, codeword counts, initialization, codebook sizes and training samples.

For a quantization cell \(c\), estimate

\[
\mu_c=\mathbb E[U\mid c].
\]

For an initial frozen-feature experiment, compare codebook partition objectives:

\[
J_{\mathrm{free}}
=
D_z+\lambda\sum_c p_c(1-\|\mu_c\|^2)
\]

and

\[
J_{\mathrm{valid}}
=
D_z+\lambda\sum_c p_c\,2(1-\|\mu_c\|).
\]

The sole intervention is the geometric form of the task distortion.

Construct both using the same number of lightweight quantizer-refinement iterations. For realistic product codes, estimate posterior moments conditionally on the complete received representation using cross-fitted predictors instead of attempting to populate every possible bitstream cell.

At evaluation:

- Match total transmission bits.
- Match candidate-search and quantizer computation.
- Sweep \(\lambda\) to compare overlapping regions of unrestricted risk.
- Use exactly the same receiver architecture and calibration protocol.

The quantity of interest is the distribution of \(r\), particularly its lower tail.

## 5. Cheapest decisive falsification experiment

### Phase I — Controlled experiment with exact Bayesian decoding

Use textured public 3D object meshes to render a finite, explicitly defined source distribution.

Generate scenes with:

- Multiple object instances.
- Continuous-valued orientation targets sampled on a dense angular grid.
- Randomized lighting, backgrounds and partial occlusion.
- Controlled front–back appearance ambiguity.

Encode using frozen DINOv2/RAE or VAE features and stochastic product quantization with known assignment probabilities.

For this finite source ensemble, calculate

\[
P(U\mid M)\propto P(M\mid U)P(U)
\]

by enumerating the render bank and marginalizing nuisance variables.

Use factorized object-level experiments to control enumeration cost, then aggregate several object representations into complete 256–1,024-bit scenes. Test deterministic quantization separately.

This establishes a setting in which the continuous posterior mean and optimal valid orientation can be computed without relying on learned confidence estimates.

### Phase II — Real-image verification

Use real annotated object scenes and independently calibrated rotation-distribution heads.

Compare:

1. PCA-VQ optimized for latent reconstruction.
2. PCA-VQ with an ordinary pose-sensitive objective.
3. The proposed constrained-risk objective.
4. Explicit estimated-pose transmission plus an appearance residual.
5. Frozen generative image reconstruction followed by pose recovery.

Determine separately how much error comes from uncertainty already present in the bitstream and how much additional error the actual generative decoder introduces.

### Falsification criterion

Proceed to heavy training only if:

- At two realistic rates, competing quantizers can be matched within 3% unrestricted pose risk.
- Their optimal valid-pose distortion differs by at least 10%.
- The difference is predicted by independently measured posterior concentration.
- The result survives explicit pose coding as a competitive operating-point comparison, or reveals a distinct advantage in joint appearance and pose preservation.

If every practical quantizer produces nearly the same uncertainty distribution once unrestricted risk is matched, the proposed representation-design opportunity is weak.

## 6. Ideal public dataset & independently verifiable evaluation

**Dataset:** [NVIDIA HOPE through the BOP benchmark](https://bop.felk.cvut.cz/datasets/).

The dataset provides textured 3D models and annotated 6D poses of 28 toy grocery objects. The original [HOPE repository](https://github.com/swtyree/hope-dataset) also provides meshes suitable for controlled rendering experiments.

- **License:** CC BY-SA 4.0.
- **Transmission unit:** One image containing several objects.
- **Independent statistical unit:** Physical scene arrangement, grouped across lighting variations and camera views.
- **Generalization test:** Hold out object identities or appearance families in addition to scene-level splits.

### Extension from planar orientation to full 3D rotation

For \(R\in SO(3)\), define

\[
A(M)=\mathbb E[R\mid M].
\]

Under squared Frobenius distortion, the unrestricted Bayes risk is

\[
D_{\mathrm{free}}(M)=3-\|A\|_F^2.
\]

The optimal valid reconstruction is the projection of \(A\) onto \(SO(3)\), obtainable by a small SVD.

The excess constrained risk becomes

\[
\boxed{
D_{\mathrm{valid}}(M)-D_{\mathrm{free}}(M)
=
\operatorname{dist}^2(A,SO(3)).
}
\]

No heavy non-convex optimization is required.

| Metric | Purpose |
|---|---|
| Squared rotation chordal error | Primary continuous metric corresponding to the theory |
| Rotation geodesic error | Intuitive angular accuracy |
| ADD or symmetry-aware model-point distance | Actual 3D surface displacement |
| Projected model-point RMSE | Verifiable image-space geometry |
| Posterior concentration distribution | Mechanistic measurement |
| LPIPS and latent MSE | Appearance–geometry tradeoff |

For genuinely symmetric objects, use the dataset's symmetry annotations or a symmetry-equivalent target. A single unobservable orientation label would create a misleading result.

### Why this could sustain a PhD

The analytical starting point is elementary. The deeper research concerns its consequences for finite-rate neural representations:

- Which latent partitions induce concentrated catastrophic ambiguity?
- When does optimizing constrained risk change rate allocation?
- How do the results extend to multiple objects, rigid transformations and articulated geometry?
- When does a diffusion or flow decoder approach the optimal valid reconstruction?
- How does perception-constrained sampling differ from geometry-constrained point estimation?

**Main risk:** The mathematical identity alone is insufficient for a substantial paper. The research contribution must establish meaningful achievable tradeoffs, develop representation-design principles and demonstrate them with realistic neural codecs.

---

# Common experimental contract

I would impose the following protocol across all three proposals before claiming a semantic communication advantage.

## A. Realistic rate accounting

| Source | Total transmitted bits | Example effective rate |
|---|---:|---:|
| Stereo pair, \(2\times128^2\) pixels | 256–1,024 | 0.0078–0.0313 bpp |
| Chart, \(256^2\) pixels | 256–1,024 | 0.0039–0.0156 bpp |
| Object scene, \(256^2\) pixels | 256–1,024 | 0.0039–0.0156 bpp |

These are aggressive compression regimes. Establish the frozen autoencoder reconstruction floor and include higher-rate diagnostic points to detect catastrophic representation collapse.

The accounting must include

\[
B_{\mathrm{total}}=
B_{\mathrm{latent}}
+B_{\mathrm{metadata}}
+B_{\mathrm{alignment}}
+B_{\mathrm{protection}}.
\]

No free instance-specific masks, poses, assignment maps, prompts or side information.

## B. Mandatory classical and neural baselines

Every proposal should face:

1. PCA plus optimized product VQ on the identical continuous latent.
2. Residual and task-weighted VQ.
3. A conventional learned image codec at matched measured rate.
4. Explicit task-variable coding with appearance residuals.
5. Equal-total-budget FEC or packet-erasure protection.
6. Direct continuous task estimation from received features.
7. Generative reconstruction with deterministic and stochastic decoding.

Start with a noiseless digital link. Introduce packet erasures or a simple BSC only after establishing the source-representation phenomenon.

If the advantage appears exclusively under channel errors and disappears with conventional protection, the Layer 1 claim is weak.

## C. Separate information loss from generative decoder failure

For a received message \(M\), continuous ground-truth target \(Y\), and generated task output \(\hat Y\), squared error decomposes as

\[
\underbrace{\mathbb E\|Y-\hat Y\|^2}_{\text{Observed factual distortion}}
=
\underbrace{\mathbb E\|Y-\mathbb E[Y\mid M]\|^2}_{\text{Unavoidable information loss}}
+
\underbrace{\mathbb E\|\hat Y-\mathbb E[Y\mid M]\|^2}_{\text{Additional decoder error}},
\]

assuming the decoder's randomness is conditionally independent of the original source given the received message.

This decomposition is central to the entire research program.

A calibrated learned estimator provides an empirical approximation to the first term. Exact Bayesian claims should be reserved for controlled distributions where the posterior is computable.

Report both terms wherever possible. They distinguish improvements in source representation from improvements in generative rendering.

---

# Final assessment

| Criterion | 1. Stereo phase | 2. Identity binding | 3. Geometric validity |
|---|---:|---:|---:|
| Three-minute explainability | 5/5 | 5/5 | 4/5 |
| Theoretical depth | 4/5 | 4/5 | **5/5** |
| Cheap falsifiability | **5/5** | 4/5 | 4/5 |
| Resistance to Bayesian decoding objection | 3/5 | 4/5 | **5/5** |
| Resistance to explicit semantic coding | 4/5 | 2/5 | 3/5 |
| Alignment with generative AI strengths | 5/5 | 4/5 | **5/5** |
| Potential for sustained PhD research | 4/5 | 4/5 | **5/5** |

These scores are my research judgments.

## Recommended research direction

I would pursue **Proposal 3 as the primary PhD hypothesis**, while running Proposal 1 as the first inexpensive experimental investigation.

Proposal 3 has a particularly strong central scientific question:

> **At a fixed communication rate, how should a neural representation distribute uncertainty when the receiver must reconstruct a physically valid world?**

It admits an exact continuous-loss formulation, survives optimal Bayesian estimation as a theoretical distinction, creates a concrete representation-learning objective, and connects naturally to RAEs, diffusion, flow matching and generative semantic communication.

Proposal 1 offers the fastest route to discovering a concrete structural distortion in existing neural codecs. Proposal 2 offers a compelling independent direction if the research priority is quantitative factuality and trustworthy generative reconstruction.