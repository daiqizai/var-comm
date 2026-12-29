# R39-REV — Independent hostile blind review

## 1. Executive decision

**`ADVANCE: 1/7` — Blind-2 only.**

**`DEFER: 4/7` — Blind-1, Blind-3, Blind-4, Blind-6.**

**`KILL: 2/7` — Blind-5, Blind-7.**

Blind-2 earns a tightly controlled experimental authorization. Its strongest contribution is a potentially measurable failure of diffusion-based uncertainty estimation involving independently verifiable physical facts, with an unusually economical paired intervention. Its proposed JPEG–VAE mechanism remains unproven.

I independently executed the mathematical checks using in-memory `python3 -B` scripts in `/tmp`, including exact finite-state propagation and discrete probability convolutions. I consulted public papers, source-code documentation, and dataset descriptions. No dataset files were downloaded or accessed, no model inference was performed, and no workspace files were modified.

Consequently, all numerical model-performance thresholds below are **prospective experimental gates**. The channel calculations are independently reproduced results.

### Executive scorecard

| Candidate | Math | NonTriv | Headroom | Falsif | Total /40 | Binding verdict | Primary collapse mechanism or surviving contribution | Estimated pilot compute |
|---|---:|---:|---:|---:|---:|---|---|---|
| Blind-1 | 8 | 5 | 5 | 6 | **24** | DEFER | Exact Bayesian attenuation, but channel substitution and posterior sampling confound the claimed reversal | 8–20 GPU-min |
| Blind-2 | 8 | 7 | 7 | 8 | **30** | **ADVANCE** | Within-fact confidence inversion and phase-dependent physical errors can be tested using paired predictions | **30 GPU-min hard cap** |
| Blind-3 | 7 | 4 | 6 | 8 | **25** | DEFER | Positional debiasing is established, and the unmodified stream permits inexpensive receiver corrections | 3–6 GPU-min screen |
| Blind-4 | 8 | 5 | 5 | 5 | **23** | DEFER | Exact delayed-feedback reversal, with substantially weaker evidence for persistent semantic scheduling gains | CPU first, then 15–25 GPU-min |
| Blind-5 | 5 | 4 | 6 | 2 | **17** | KILL | Established observability criteria, endogenous predictor, unmatched codec infrastructure | Unsubstantiated within 30 GPU-min |
| Blind-6 | 9 | 5 | 4 | 5 | **23** | DEFER | Elegant matched channel construction whose useful pairwise advantage largely disappears under FEC | CPU first, then 15–30 GPU-min |
| Blind-7 | 6 | 3 | 5 | 6 | **20** | KILL | Target-speaker recognition evaluated against an incompatible complete-conversation objective | 10–25 GPU-min plus preprocessing |

Compute estimates are engineering judgments. Only Blind-2 receives authorization under this review.

---

# 2. Per-candidate deep hostile audit

## Blind-1 — Prior-dependent attenuation of correctly delivered visual tokens

### Independent mathematical verification

The payload arithmetic checks out.

\[
55(12)+10+2+36(12)=1104\text{ bits}
\]

\[
1104/256^2=0.0168457\text{ bpp}.
\]

The official VAR implementation supports the stated scale sequence and parallel sampling within scales. The official checkpoint table confirms the 310M-parameter d16 model. [VAR implementation](https://github.com/FoundationVision/VAR/blob/main/models/var.py) · [Checkpoint documentation](https://github.com/FoundationVision/VAR)

Under the **model-implied** factorization and memoryless channel, the posterior expression is correct.

Writing \(q=q_i(y)\),

\[
a(q)=\frac{4096q}{1+4096q}
\]

at \(\delta=0.5\).

My independent results are:

| Prior of delivered token | Recomputed observation weight |
|---:|---:|
| \(10^{-2}\) | 0.976168 |
| \(10^{-3}\) | 0.803768 |
| \(10^{-4}\) | 0.290579 |
| \(10^{-5}\) | 0.039348 |

For the uniform prior, define \(v=1-\delta+\delta/K\) and \(u=\delta/K\). Then

\[
I_S=\log_2 K+v\log_2v+(K-1)u\log_2u.
\]

I obtain

\[
I_S=5.0016409755\text{ bits},\qquad
r=0.4168034146,
\]

and the attenuation threshold is

\[
q_{\rm crit}=0.0001744843.
\]

**All the stated attenuation numbers reproduce.**

### Attack 1 — The matching criterion depends materially on the source distribution

I independently evaluated the same channel with a prior uniform over only \(m\) of its 4,096 symbols.

| Effective prior support \(m\) | MI-equivalent erasure reveal probability |
|---:|---:|
| 2 | 0.49860 |
| 16 | 0.49580 |
| 64 | 0.49057 |
| 256 | 0.47877 |
| 4,096 | 0.41680 |

Thus the quoted \(r\) is an illustration. The experimental \(r\) requires actual frozen-model priors and must be determined on calibration images.

There is a deeper issue. Real AP-10K VQ tokens need not follow the VAR conditional distribution. Under source mismatch, matching the model-implied MI does not establish equal empirical source information. This distinction is especially consequential when selecting low-prior tokens as the target population.

### Attack 2 — A stronger mathematical counterexample already explains the effect

Consider a uniform prior, with no rare tokens anywhere.

For single-token exact recovery, the independently computed probabilities are:

| Decision rule | Probability of recovering the true token |
|---|---:|
| Hard erasure followed by prior sampling | 0.416946 |
| Soft channel followed by posterior sampling | 0.250183 |
| Soft channel followed by MAP | 0.500122 |

The posterior-sampling result follows from

\[
P(\widehat Z=Z)
=(1-\delta)^2+\frac{1-(1-\delta)^2}{K}.
\]

**The ordering reverses solely through the decision rule, even without prior-dependent rarity.**

This is a lethal alternative explanation. An experiment demonstrating superior hard-channel factuality under ancestral posterior sampling would still have to distinguish sampling-induced degradation from the claimed rare-token mechanism.

Embedding posterior means also require caution. Minimizing latent squared error need not optimize anatomical correspondence.

### Attack 3 — The proposed channel does not reproduce the cited literature

[AdapToC, arXiv:2611.28775v1](https://arxiv.org/html/2611.28775v1) explicitly studies calibrated bit likelihoods, codebook relabeling, fading, CRC bypass, and latent restoration. Its VAR experiments use the multiscale VAR-VAE tokenizer.

Its results do not establish a universal dominance theorem for soft information at matched MI under ancestral VAR generation.

For comparison, I solved for an independent binary symmetric channel with the same uniform-prior information rate:

\[
1-h_2(e)=0.4168034146.
\]

This yields

\[
e=0.1396024,\qquad (1-e)^{12}=0.164585.
\]

The likelihood geometry differs radically from the proposed uniform token substitution, which delivers the correct token with probability 0.500122.

[TONIC, May 2026](https://arxiv.org/abs/2605.21553) is another relevant competitor because it explicitly converts unreliable token decisions into erasures before completion.

### Knockout and systems weaknesses

- Swapping posterior weights destroys their Bayesian relationship to local evidence. Improvement identifies harmful weighting but does not uniquely establish prior-induced attenuation.
- Conditioning on two correctly delivered symbols selects an evaluation stratum that the operational receiver cannot observe.
- The reliable 672-bit prefix needs a declared physical protection budget.
- AP-10K contains diverse animal species and potentially multiple animals. A single ImageNet class condition and pose-reader failures introduce substantial confounding.
- The proposed 1,536 reconstructions cover only three arms at the stated multiplicities.

### Most lethal baseline and cheapest falsification

Run a small calibration-only comparison of four receivers on identical channel outputs:

1. Exact posterior sampling.
2. Token MAP.
3. Tempered posterior with calibration-selected temperature.
4. Bit-level Pseudo-Gray likelihood decoding with posterior means and MAP.

Include a uniform-prior diagnostic and compare rare-versus-typical interaction effects against those diagnostics.

If MAP or calibrated tempering removes the factuality reversal, terminate the proposed mechanism.

**Score — 8/10 + 5/10 + 5/10 + 6/10 = 24/40**

**Binding verdict — DEFER.**

The mathematics is interesting. A sufficiently consequential real-model counterexample requires a substantially stronger channel and decision-theoretic comparison.

---

## Blind-2 — Diffusion consensus reverses physical depth ordering

### Independent mathematical verification

Let \(A_{\phi,\epsilon}\) denote the binary ordering prediction, and let

\[
p_\phi=P_\epsilon(A_{\phi,\epsilon}=1\mid\phi).
\]

The law of total variance gives

\[
\operatorname{Var}(A)
=E_\phi[p_\phi(1-p_\phi)]
+\operatorname{Var}_\phi(p_\phi).
\]

This is exact.

One correction is essential. An ensemble at a particular phase estimates \(p_\phi(1-p_\phi)\). The first term above requires averaging over phases.

For a numerical verification, I used

\[
p=(0.01,0.6,0.6,0.6,0.6,0.6,0.6,0.6).
\]

| Quantity | Recomputed value |
|---|---:|
| Mean probability | 0.526250 |
| Within-phase variance | 0.2112375 |
| Between-phase variance | 0.0380734 |
| Total variance | 0.2493109 |

The two components sum correctly.

The Latin-square construction

\[
\mathcal E_g=\{D_{j,(j+g)\bmod8}:j=0,\ldots,7\}
\]

also checks out. My script verified that every one of the 64 cells appears exactly once across the eight mixed ensembles, with all eight phase and seed indices represented in each.

The proposed 12,288-byte rate is exactly 0.32 bpp at VGA resolution.

### Attack 1 — The variance identity does not imply confidence inversion

The decomposition guarantees neither a negative confidence-ranking association nor any ordering improvement.

A phase with \(p_\phi\approx0\) and a wrong answer is locally overconfident. Establishing inversion additionally requires sufficiently confident wrong predictions relative to correct predictions across other phases of the same fact.

The distinction matters because many depth boundaries will be unanimously correct, unanimously wrong, or uncertain across every shift. None necessarily support the proposed inversion.

Strictly increasing scalar calibration preserves ranking. Non-strict mappings can introduce ties, and richer calibration using spatial context or depth margins can change the ordering.

### Attack 2 — The proposed high-confidence failure gate can pass while accuracy deteriorates

I computed exact eight-vote distributions for the probability vector above, taking the true ordering as 1, using seven of eight votes as high confidence and assigning half-error to ties.

| Ensemble | Overall ordering error | High-confidence wrong probability |
|---|---:|---:|
| Fixed phase, averaged over phases | 37.86% | 13.21% |
| Mixed phase | 43.25% | 1.87% |

The high-confidence failure rate falls by approximately **86%**, while overall ordering error increases by **5.40 percentage points**.

An even simpler example has four deterministic wrong phases and four deterministic correct phases. Every mixed ensemble ties. High-confidence failures disappear mechanically.

This defeats the original screening rule.

There is also a multiple-opportunity effect. With eight independent phase ensembles, each having \(p=0.5\), the probability of observing at least one seven-of-eight wrong ensemble and one seven-of-eight correct ensemble is already approximately **5.60%**. The proposed 10% recoverability threshold needs a permutation null.

### Attack 3 — JPEG × VAE aliasing has not been identified

The proposed operation

\[
T_{-\phi}G_\theta(T_\phi Y,\epsilon)
\]

shifts a previously decoded image. It simultaneously changes the model's relationship to JPEG artifacts and the location of physical structures on the model grid.

A sub-stride effect can arise from:

- Ordinary strided-network shift sensitivity.
- Changes in the depth network's effective receptive field.
- Border padding and resizing.
- JPEG ringing or loss of thin structures independent of grid phase.
- Noise initialization.
- Bias in annotations near depth discontinuities.

A genuine codec-grid interaction requires independently manipulating the encoder's JPEG origin and the model input origin.

### Literature and operational plausibility

The cited uncertainty paper exists. [Tartaglione, December 2026](https://arxiv.org/html/2612.16217v1) reports weak or absent transfer of its spatial uncertainty predictor to Depth Anything V2. Its primary uncertainty concerns stochastic image reconstruction, which differs from stochastic depth inference.

Relevant omitted or underweighted work includes:

- [Zhang, ICML 2019](https://proceedings.mlr.press/v97/zhang19a.html), establishing sensitivity to translations in downsampled networks.
- [Zhong et al., ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhong_Improving_Equivariance_in_State-of-the-Art_Supervised_Depth_and_Normal_Predictors_ICCV_2023_paper.pdf), directly studying equivariance and averaging in depth and normal prediction.
- [Fine-Tuning Image-Conditional Diffusion Models Is Easier than You Think](https://arxiv.org/abs/2409.11355), which establishes a particularly important deterministic, single-step competitor.
- [Marigold V2, September 2026](https://arxiv.org/abs/2609.08084), which further weakens any broad claim about contemporary diffusion depth inference.

The [Marigold v1.1 model card](https://huggingface.co/prs-eth/marigold-depth-v1-1) supports short DDIM inference. Its [published configuration](https://huggingface.co/prs-eth/marigold-depth-v1-1/blob/main/model_index.json) specifies four default steps and 768-pixel processing resolution. The experiment must explicitly disable resizing and distinguish one-step findings from default operation.

The [official iBims-1 description](https://www.asg.ed.tum.de/en/lmf/ibims1/) confirms 100 RGB-D pairs, native VGA depth maps, laser-derived measurements, and depth-transition, transparent-region and invalid-region masks. This is a particularly appropriate verification substrate.

### Most lethal baseline and cheapest falsification

Use the same 64 predictions to compare calibrated fixed-phase voting, mixed-phase voting, ordinary randomized shift augmentation, and confidence-ranked selective prediction.

Then independently vary JPEG encoding origin and model input phase.

If confidence ranking remains non-inverted, if improvements disappear at matched coverage, or if JPEG fails the codec-origin interaction test, kill the claimed mechanism.

### Why this candidate survives

The surviving scientific question is narrow and consequential:

> Can a frozen diffusion depth estimator become systematically more confident in the wrong physical ordering because of a reproducible interaction between lossy-image coding and inference-grid phase?

That question is distinguishable from the established general benefits of test-time augmentation. It can be tested with physical ground truth and a nearly ideal paired-compute intervention.

**Score — 8/10 + 7/10 + 7/10 + 8/10 = 30/40**

**Binding verdict — ADVANCE, subject to Section 3.**

---

## Blind-3 — Discarding position-predictable DINOv2 components

### Independent mathematical verification

The bit count checks out:

\[
18^2\cdot16\cdot4=20,736\text{ bits}=2,592\text{ bytes}.
\]

The quoted bpp requires clarification.

\[
\frac{20,736}{252^2}=0.326531
\]

whereas

\[
\frac{20,736}{256^2}=0.316406.
\]

The latter is valid if rate is measured against the original TAP-Vid evaluation resolution. The [TAP-Vid paper](https://arxiv.org/pdf/2211.03726) confirms 30 DAVIS videos evaluated at \(256\times256\).

The positional predictability statistic satisfies

\[
0\leq\rho_k\leq1
\]

under population variance decomposition.

However, its empirical estimate is biased upward. As a simple independent calculation, for ten independent observations per position under an isotropic Gaussian null, the expected unadjusted between-position variance fraction is

\[
\frac{324-1}{10(324)-1}=0.09972.
\]

Actual video samples are temporally correlated, so the effective calibration sample size requires particular care.

### Attack 1 — The matching-margin derivation omits essential terms

For squared-distance matching, let \(p\) be the initial location and \(q\) the true destination. Ignoring measurement noise for clarity,

\[
M=
\|s_t(p)-s_{t'}(p)\|^2
-\|s_t(p)-s_{t'}(q)+b(p)-b(q)\|^2.
\]

The proposed approximation drops true-match content changes and a content-position cross term.

For example, with a stationary-impostor semantic difference of 1, true-match semantic difference of \(-1\), and positional difference of 2, the approximation predicts a margin of \(-3\). The actual margin is 0.

The approximation is reasonable under restrictive correspondence and independence assumptions. It does not establish the predicted gain for nonlinear cosine matching or quantized descriptors.

### Attack 2 — The omitted prior art is unusually damaging

[Denoising Vision Transformers, ECCV 2024](https://arxiv.org/abs/2401.02957) already identifies position-induced feature artifacts and demonstrates dense-task improvements after their removal.

More directly relevant:

- [INSID3, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf) uses training-free positional debiasing to improve cross-image correspondence.
- [Does Where Matter?, December 2026](https://arxiv.org/abs/2612.31437) systematically evaluates positional debiasing across foundation models, including keypoint correspondence and geometric trade-offs.
- [DINO-Tracker](https://arxiv.org/abs/2403.14548) already treats raw pretrained DINO features as requiring adaptation for physical tracking.

The cited [ReConV preprint](https://arxiv.org/abs/2610.17412) concerns reconstruction-guided token condensation. It is less directly relevant than the positional-debiasing work.

### Attack 3 — The receiver can exploit the same spatial information

Given the ordinary quantized stream, the receiver knows its position index at no additional transmission cost.

A stronger correction than subtracting a calibration spatial mean is

\[
\widehat s_k(p,c)=E[a_k-b_k(p)\mid Q(a_k)=c,p],
\]

estimated from calibration data.

This position-conditioned quantizer reconstruction directly compensates for quantization-bin biases.

Further, top-16 equal-bit PCA is a weak reference for rate-distortion optimization. A fixed four bits per component has no general optimality guarantee.

The direct tracking alternative is also serious. The payload accommodates

\[
\left\lfloor20736/21\right\rfloor=987
\]

21-bit point records per frame before framing overhead. That greatly exceeds the average number of annotated DAVIS tracks, provided queries are available at the sender.

### Most lethal baseline and cheapest falsification

Cache features from the four-video screen and run:

- Ordinary centered and whitened reconstruction.
- Position-conditioned dequantization.
- Sender-side centering with refitted quantizers.
- Four-PC replacement.
- Matched-variance random replacement.

All comparisons should share the identical matching and occlusion pipeline.

If position-conditioned dequantization recovers the replacement gain, the communication claim collapses.

**Score — 7/10 + 4/10 + 6/10 + 8/10 = 25/40**

**Binding verdict — DEFER.**

The remaining publishable possibility is an irreversible position-dependent quantization penalty that survives strong receiver reconstruction. The supplied mechanism has yet to isolate it.

---

## Blind-4 — Delayed feedback reverses predictive meaning in interactive SAM

### Independent exact Markov and RS verification

I interpreted \(J_t\in\{0,1,2\}\) with the stated probabilities. The uniform phase distribution is stationary, giving exactly

\[
\overline P_{\rm loss}=\frac{0.04+0.36}{2}=0.20.
\]

Let \(T\) denote the circular transition matrix and \(l\) the vector of conditional loss probabilities.

Given one reported quiet bit, the initial distribution is uniform within each half-cycle with respective masses 0.9 and 0.1. Propagating by 16 transitions gives

\[
P(\text{delivery}\mid b)=1-\pi_bT^{16}l.
\]

I implemented an exact dynamic program over phase and total erasures, separately tracking whether the first systematic symbol was lost.

All supplied results reproduce to rounding.

| \(H\) | Delayed report | Raw delivery | RS(16,12), stride 4 | RS(64,48), stride 2 |
|---:|---|---:|---:|---:|
| 8 | Quiet | 89.8349% | 96.5340% | 98.3784% |
| 8 | Busy | 70.1651% | 90.5020% | 95.4225% |
| 16 | Quiet | 68.6826% | 90.2157% | 95.2776% |
| 16 | Busy | 91.3174% | 97.0052% | 98.6063% |

**The proposed raw and coded sign reversal is genuine.**

### Attack 1 — The coded quantity has been overstated

The reported RS numbers describe recovery of the **first systematic symbol**, conditioned on one old noisy phase report.

The complete-codeword decoding probabilities are much less differentiated.

| \(H\) | Report | Full RS(16,12) decode | Full RS(64,48) decode |
|---:|---|---:|---:|
| 8 | Quiet | 81.7622% | 89.4361% |
| 8 | Busy | 80.8800% | 88.9871% |
| 16 | Quiet | 81.1221% | 89.1056% |
| 16 | Busy | 81.5763% | 89.3410% |

For RS(64,48), the conditional whole-codeword differences are only 0.449 and 0.235 percentage points.

A SAM utility depending on multiple jointly required groups could behave much closer to the latter quantity.

### Attack 2 — One noisy report is not the full HMM filter

The stated feedback includes an ACK and a noisy phase bit.

Under conditional independence given phase, I recomputed the forecast after incorporating the corresponding ACK.

| \(H\) | Feedback observation | Predicted delivery |
|---:|---|---:|
| 8 | Quiet + ACK | 90.598% |
| 8 | Quiet + NACK | 80.000% |
| 8 | Busy + ACK | 71.219% |
| 8 | Busy + NACK | 68.006% |
| 16 | Quiet + ACK | 67.804% |
| 16 | Quiet + NACK | 80.000% |
| 16 | Busy + ACK | 90.105% |
| 16 | Busy + NACK | 93.802% |

The quiet-plus-NACK observation is exactly uninformative because the two likelihood products coincide.

Earlier feedback observations provide additional phase information. The relevant baseline is therefore a complete causal HMM belief update over every available observation.

### Attack 3 — Deadline and packet accounting

A 64-symbol RS block at stride two spans 127 slot positions, including its first transmission.

It cannot finish within an ordinary 64 ms window starting at its first symbol.

A 16-symbol block at stride four spans 61 slots. Four interleaved such blocks fit the 64-opportunity budget, assuming appropriate offsets.

The SAM payload introduces further unresolved questions:

- \(64^2\times64=262,144\) PCA coefficients.
- The 256 groups of 1,024 bytes imply exactly one byte per coefficient on average.
- Only 64 groups fit before parity.
- Headers, coefficient scales, indexing and synchronization consume payload.
- The forward rate is already 8.192 Mbps during the active window.

The receiver's private box prompt cannot influence sender-side utility estimates unless a feedback mechanism communicates it.

### Literature and competing explanation

Delayed ARQ scheduling with Markov-state estimation has a long history, including [Multiuser Scheduling Using Randomly Delayed ARQ Feedback](https://arxiv.org/abs/1002.3312) and [Adaptive Causal Network Coding With Feedback](https://ieeexplore.ieee.org/abstract/document/9076631).

[Semantic Feature Scheduling and Rate Control](https://ieeexplore.ieee.org/document/10729742/) already studies feature importance and channel-dependent scheduling.

The sign reversal arises from the autocorrelation of the chosen periodic channel. It exists independently of SAM.

The surviving novel proposition would concern higher-order loss dependence interacting with nonadditive SAM utility after accurate marginal forecasting.

### Most lethal baseline and cheapest falsification

Before any GPU execution, implement an exact-filter finite-horizon controller on small synthetic utility tables with:

- Independent additive groups.
- Complementary required groups.
- Diminishing-return groups.
- Group priorities calibrated independently of prompts.

Evaluate the full HMM predictive distribution against marginal forecasting using identical feasible deadlines.

Intervention B must preserve causal forecast updates. Independently sampling future losses once from current forecasts and subsequently processing those fabricated ACKs through the original HMM can introduce a second model-mismatch treatment.

If realistic FEC eliminates the joint-versus-marginal scheduling difference in these tests, terminate.

**Score — 8/10 + 5/10 + 5/10 + 5/10 = 23/40**

**Binding verdict — DEFER.**

The channel theorem is credible. The evidence for an operationally necessary semantic controller is substantially weaker.

---

## Blind-5 — Weakest-eigenvalue pose observability crossover

### Independent mathematical verification

Under locally linear, independent, correctly associated Gaussian measurement errors, a weighted information approximation of the form

\[
F=\sum_i\frac{q_i}{\sigma_i^2}J_i^\top J_i
\]

is defensible.

It requires additional assumptions about correspondence correctness, pose linearization, anisotropy, and measurement correlation. With outlier mixtures and RANSAC, the expression generally remains a surrogate.

The proposed gate is

\[
|G|>\log2=0.693147.
\]

The 38-byte descriptor accounting is possible for a 64-dimensional four-bit feature, which consumes 32 bytes, leaving six bytes for all other metadata before parity. The [XFeat paper](https://arxiv.org/pdf/2404.19174) confirms 64-dimensional descriptors.

### Attack 1 — The sign of the predictor can change with pose normalization

I constructed the positive-definite example

\[
F_H=\operatorname{diag}(3,100,100,100,100,100),
\]

\[
F_J=\operatorname{diag}(100,100,100,1,100,100).
\]

Ignoring negligible regularization,

\[
G=\log3=1.09861.
\]

Apply a common coordinate transformation that scales the final three parameter directions by ten. Under the corresponding congruence transformation of both information matrices, their minimum eigenvalues become 3 and 100.

Now

\[
G=\log(3/100)=-3.50656.
\]

The same physical problem crosses both proposed decision thresholds solely through parameter scaling.

The dossier mentions normalization but does not define it. A defensible normalization must be tied prospectively to the translation and rotation success tolerances or an explicit pose-space metric.

### Attack 2 — The predictor is endogenous

The proposed \(M_c\), confidence weights, reprojection Jacobians and noise estimates are obtained after processing the codec outputs.

Consequently, \(G\) risks becoming a sophisticated retrospective proxy for which codec produced a better correspondence set.

It can additionally leak outcome information through:

- Ground-truth pose linearization.
- Ground-truth depth unavailable at the receiver.
- Inlier labels derived using oracle poses.
- Using only correspondences retained by successful RANSAC fits.

A useful channel-adaptive decision rule requires a causal predictor or an explicitly retrospective scientific claim.

### Attack 3 — The cited novelty is already substantially occupied

[Carlone and Karaman](https://arxiv.org/pdf/1610.03344) explicitly formulate smallest-eigenvalue and log-determinant information objectives for visual-inertial feature selection.

[Good Feature Selection for Least Squares Pose Optimization](https://arxiv.org/abs/1905.07807) directly connects conditioning and feature selection to pose accuracy.

Meanwhile, [GRACE, NSDI 2024](https://www.usenix.org/conference/nsdi24/presentation/cheng) establishes video quality, latency and loss-resilience benefits. It does not claim universal superiority over purpose-built feature transmission for geometric pose estimation.

Thus the proposed performance crossover largely compares systems optimized for different objectives.

### Engineering and dataset audit

The [Zenodo record](https://zenodo.org/records/13754300) confirms real packet-level one-way-delay measurements, multi-gigabyte CSVs, sequence identifiers, multiple configurations and traffic-generation settings.

The metadata includes both deterministic and exponentially distributed packet generation. A single universal 1.7 ms interpretation cannot be assumed.

The [ETH3D SLAM documentation](https://www.eth3d.net/slam_overview) confirms 56 training sequences with motion-capture ground truth.

The independent-unit structure is crossed. Replaying two network runs over 12 trajectories does not generate 144 independent experimental units.

Finally, real independent entropy decoding, reference resynchronization, packetization, and parity accounting are substantial engineering tasks. The 30 GPU-minute claim does not capture their cost or uncertainty.

### Most lethal baseline and cheapest falsification

Use only XFeat initially. Compare confidence, spatial balancing, log-det and smallest-eigenvalue protection at identical descriptor count and parity.

Require prospective pose normalization, receiver-available geometry, and trajectory-held-out prediction. Include an information-spectrum baseline stronger than raw match count.

If the smallest-eigenvalue approach cannot improve on those alternatives, abandon the GRACE integration.

**Score — 5/10 + 4/10 + 6/10 + 2/10 = 17/40**

**Binding verdict — KILL.**

The candidate combines too many unresolved systems questions with an already established geometric criterion.

---

## Blind-6 — Correlated erasures improve distributed neural stereo matching

### Independent mathematical verification

This is the strongest pure channel construction in the batch.

Let \(X_i\) and \(Y_j\) denote successful deliveries. Each link has

\[
P(X_i=1)=\frac89(0.9)=0.8.
\]

For an aligned pair, the joint delivery probabilities are:

| Outcome | Probability |
|---|---:|
| Both delivered | 0.72 |
| Only first delivered | 0.08 |
| Only second delivered | 0.08 |
| Neither delivered | 0.12 |

For an unaligned pair, both are delivered with probability \(0.8^2=0.64\).

The complete joint delivery-count generating function is

\[
(0.12+0.08x+0.08y+0.72xy)^{32}.
\]

Changing the offset permutes the second link's indices and leaves this generating function invariant.

The identical joint count claim is therefore exact.

### Spectral verification

For either symmetric offset support \(S\),

\[
\lambda_k=\frac14\sum_{d\in S}
\cos\left(\frac{2\pi kd}{32}\right).
\]

| Mode | Profile A | Profile B |
|---|---:|---:|
| 3 | +0.415735 | −0.631339 |
| 4 | +0.853553 | −0.146447 |
| 14 | −0.961940 | +0.461940 |
| Second singular value | 0.961940 | 0.853553 |

Both supports have mean zero, variance 32.5 and entropy two bits.

All reported spectral quantities reproduce.

### Exact RS convolution verification

Let \(t=n-k\). I independently convolved the bivariate erasure distribution over all \(n\) symbol pairs.

For a particular aligned symbol pair, both remain unavailable after systematic MDS recovery with probability

\[
B_a=0.12P(E_1^{(-i)}\geq t,E_2^{(-i)}\geq t).
\]

The unaligned probability follows from the expected product of the residual erasure counts:

\[
B_u=
\frac{E[E_1E_2\,1_{\{E_1>t,E_2>t\}}]-nB_a}
{n(n-1)}.
\]

My results are:

| Code | Aligned joint availability | Unaligned joint availability | Difference |
|---|---:|---:|---:|
| Uncoded | 72.0000% | 64.0000% | 8.0000 pp |
| RS(32,26) | 81.1036% | 77.8177% | 3.2859 pp |
| RS(32,24) | 90.8492% | 89.9236% | 0.9256 pp |
| RS(96,72) | 95.5267% | 95.2046% | 0.3221 pp |
| RS(96,66) | 99.8020% | 99.7985% | 0.00358 pp |

The dossier's numerical claims are correct under the stated aligned-symbol convolution assumptions.

### Attack 1 — The experimentally accessible advantage is smaller still

The collision alignment is hidden. For a fixed packet pair,

\[
P(X_i=1,Y_j=1)=0.64+0.08W_{ij}.
\]

Each nonzero \(W_{ij}\) is one quarter.

The maximum difference between the two profiles for an individual packet pair is consequently:

| Code | Maximum profile difference for one fixed pair |
|---|---:|
| Uncoded | 2.0000 pp |
| RS(32,26) | 0.8215 pp |
| RS(32,24) | 0.2314 pp |
| RS(96,72) | 0.0805 pp |
| RS(96,66) | 0.000895 pp |

These values assume the corresponding alignment and interleaving structure survives extension to longer codewords.

They are bounds on individual pairwise availability differences. They do not directly bound nonlinear LightGlue F1. Any substantial residual F1 effect would therefore need evidence of nonlinear matcher amplification.

### Attack 2 — The proposed profiles do not directly compare correlated versus independent links

Both profiles contain the same common-loss process with a different offset distribution.

The core experiment establishes sensitivity to the geometry of dependency at fixed count statistics. A claim about correlation versus independence additionally requires a suitable decorrelated control.

The elementary benefit of positive correlation for a complementary two-input task is already evident from

\[
E[XY]=E[X]E[Y]+\operatorname{Cov}(X,Y).
\]

That benefit needs no neural matching mechanism.

### Attack 3 — Payload and distributed-information constraints

The proposed packet budget permits

\[
32(1024)/512=64\text{ bytes per feature}.
\]

The [official LightGlue implementation](https://github.com/cvg/LightGlue/blob/main/lightglue/lightglue.py) specifies 128 input descriptor dimensions for DISK.

Four-bit quantization consumes all 64 bytes, leaving no room for keypoint coordinates, scores, packet identifiers or parity. The experiment therefore needs stronger compression, fewer features, or a different packet count.

There is also a distributed optimization contradiction. A cross-camera Hungarian or QAP assignment using actual cross-view descriptor similarities requires an information path the proposed independent senders lack.

Such a solution is acceptable as an oracle bound. It cannot serve as a deployable equal-information baseline without charging the required communication.

### Literature and statistical feasibility

[Multi-View Video Packet Scheduling](https://arxiv.org/abs/1212.4455) already establishes correlation-aware scheduling in camera networks, though its inter-source correlation differs from the present common-erasure mechanism.

Recent [LR-V2X](https://arxiv.org/abs/2610.11264) addresses robust collaborative perception under limited bandwidth and packet loss.

The [Middlebury 2014 documentation](https://vision.middlebury.edu/stereo/data/scenes2014/) lists 33 scenes, with ground truth withheld for ten. That leaves 23 public ground-truth scenes before additional exclusions. If four locked scenes are drawn from those 23, only 19 remain. The proposed 8+15 allocation then fails.

A residual of 0.002 F1 across 15 independent scenes also demands exceptionally low between-scene variability.

### Most lethal baseline and cheapest falsification

Use a CPU-only assignment model with a fixed soft correspondence matrix and systematically vary feature packing, offset support, parity rate and intercoding delay.

Compare independently implementable cyclic assignments against the oracle assignment.

If the oracle advantage itself disappears under feasible rate-optimized protection, terminate before running LightGlue.

**Score — 9/10 + 5/10 + 4/10 + 5/10 = 23/40**

**Binding verdict — DEFER.**

The matched dependency construction is worth retaining as a mathematical test channel. Its proposed neural stereo application has insufficient demonstrated headroom.

---

## Blind-7 — Active-speaker video silences unrepresented speakers

### Independent mathematical and budget verification

The nominal six-second budgets are:

| Stream | Bytes |
|---|---:|
| 48 kbps total | 36,000 |
| 46 kbps audio | 34,500 |
| 16 kbps audio | 12,000 |
| 32 kbps video | 24,000 |

The arithmetic is correct.

The AV arm consumes the entire nominal payload before framing, parameter sets, packetization and speaker-selection information. The 46 kbps audio arm has 1,500 spare bytes, equivalent to five bytes per 20 ms audio frame.

The experiment requires actual serialized streams and an explicit transport boundary.

### Attack 1 — The target-speaker interpretation is already explicit in the training literature

The decisive prior art is the noise-robust AV-HuBERT paper itself.

[Shi et al., Robust Self-Supervised Audio-Visual Speech Recognition, Interspeech 2022](https://www.isca-archive.org/interspeech_2022/shi22_interspeech.pdf) explicitly evaluates secondary speech mixed with a primary utterance and reports that visual conditioning helps identify the desired speech stream.

The expected effect of replacing one speaking face with another is therefore target selection.

The broader [AV-HuBERT pretraining paper](https://arxiv.org/abs/2201.02184) uses masked multimodal cluster prediction. The specifically relevant behavior comes from the noise-augmented AV-ASR training and evaluation setup.

### Attack 2 — The swap statistic does not establish conversation-level harm

Suppose the two speakers each produce ten distinct words.

| Video input | Speaker 1 recall | Speaker 2 recall |
|---|---:|---:|
| \(V_1\) | 0.8 | 0.2 |
| \(V_2\) | 0.2 | 0.8 |

Then

\[
K=(0.8-0.2)+(0.8-0.2)=1.2.
\]

This vastly exceeds the proposed 0.15 gate.

Both decodes can still have identical conversation-level recall and F1. The cross-speaker transfer statistic establishes targeting, while the all-speaker metric depends separately on total lexical recovery, insertions and transcript alignment.

Multiset F1 creates further ambiguity when speakers use identical backchannels or repeat common words. It ignores order and speaker attribution.

### Attack 3 — Closer prior art directly addresses unrepresented speakers

A particularly damaging omission is [Makishima et al., Interspeech 2026, Unified Audio-Visual Modeling to Recognize Which Face Spoke When and What](https://www.isca-archive.org/interspeech_2026/makishima26b_interspeech.pdf).

That work explicitly handles overlapped speech involving both on-screen and off-screen participants and provides a representation for absent visual speakers.

The other cited papers are genuine and broadly consistent with this assessment:

- [ISCSLP 2026 Real-World AVSE Challenge](https://arxiv.org/abs/2608.23759v3) evaluates target-speaker enhancement using natural mixtures.
- [DAVE](https://arxiv.org/abs/2608.09288v1) addresses robustness to degraded visual information.
- [CHiME-9 MCoRec](https://arxiv.org/abs/2604.27436v1) explicitly incorporates target-speaker audiovisual processing into a broader multi-participant recognition system.

The proposed system-level failure is already sufficiently recognized to motivate task-matched architectures.

### Attack 4 — The fusion intervention is underspecified

The [official AV-HuBERT implementation](https://github.com/facebookresearch/av_hubert/blob/main/avhubert/hubert.py) supports feature concatenation or addition. A scalar gate \(\lambda_t\) does not uniquely define a valid inference intervention.

Zeroing visual embeddings, scaling them before normalization, and interpolating independent decoder scores produce different treatments.

The [AMI synchronization documentation](https://groups.inf.ed.ac.uk/ami/corpus/signals.shtml) supports the Edinburgh/Idiap restriction. Establishing frame-level speaking-face validity, genuine overlap, reliable mouth crops and speaker identity remains substantial preprocessing work.

### Most lethal baseline and cheapest falsification

On a small development set, compare identical compressed audio using:

1. The same AV-HuBERT checkpoint with video masked.
2. The two genuine synchronized active-speaker videos.
3. A deterministic overlap-triggered video-off rule.
4. Two face-conditioned decodes followed by transcript reconciliation.

Charge the additional inference and visual transmission in the fourth arm.

Use speaker-attributed word errors alongside complete-conversation lexical coverage. Whisper should remain an external comparator, since changing the recognizer confounds the causal video intervention.

A successful face swap would mostly reconfirm the trained targeting behavior.

**Score — 6/10 + 3/10 + 5/10 + 6/10 = 20/40**

**Binding verdict — KILL.**

The experiment could demonstrate a deployment mistake. It offers inadequate evidence of a new semantic-communication counterexample.

---

# 3. Binding pre-registration for Blind-2

## Authorization scope

**`R39-REV-ADVANCE-01 = Blind-2`**

**Maximum cumulative accelerator expenditure — 30 A800 GPU-minutes.**

The authorization covers a frozen-model falsification pilot. It does not authorize retrospective threshold adjustment, additional holdout sampling, retraining or expansion after inspecting results.

The following requirements are prospective. This read-only review has not created or committed project files.

## 3.1 Global compliance checklist — G01–G08

The dossier specifies the required compliance categories without individually defining their numbering. I operationalize them as follows.

| ID | Binding requirement | Mandatory audit evidence |
|---|---|---|
| **G01** | Before any dataset download, locally commit `prereg_config.json`, acquisition scripts, evaluation code, frozen model identifiers, seed lists, statistical tests and all gates. | Git commit hash, configuration hash, environment lockfile and clean-tree record. |
| **G02** | Use isolated dataset intake. Verify provenance, licensing, checksums and original file identities. Preserve immutable source data. | Intake manifest with file hashes and dataset version. |
| **G03** | Establish independent physical scene groups, remove duplicate content, assign calibration and evaluation partitions deterministically, and seal evaluation outcomes. | Frozen scene-group manifest, exclusion log and partition hashes. |
| **G04** | Prohibit uncharged decoder side-information. Ground-truth depth, masks, scene identities, correctness labels and codec-origin evaluation strata remain outside inference. | Decoder input schema, serialized stream hashes and auditable inference calls. |
| **G05** | Enforce exact equal-byte comparisons, including codec headers, metadata and padding. Separate diagnostic raw-image controls from rate-matched transmission competitors. | Per-image encoded lengths, padding lengths and total transmitted bytes. |
| **G06** | Match model calls and inference settings for the primary paired comparison. Record all additional compute, VAE calls, preprocessing, baselines and failed executions. | Accelerator timer logs, model-call counters and cumulative GPU-seconds. |
| **G07** | Perform paired bootstrap inference using the physical scene as the independent unit. Share resampling indices across arms and mechanisms. No pixel-wise or seed-wise pseudo-replication. | Bootstrap seed, index matrix hash, complete confidence bounds and scene-level estimates. |
| **G08** | Preserve raw per-unit CSV results, including failures, exclusions and every attempted experimental arm. Publish reproducible aggregation scripts with the local experimental record. | Immutable CSV hashes, execution manifest, aggregate tables and error logs. |

Any material compliance failure invalidates the pilot.

## 3.2 Frozen experimental specification

### Population and partition

- [ ] Exactly **24 distinct physical indoor scenes**.
- [ ] Eight calibration scenes and **16 sealed evaluation scenes**.
- [ ] Deterministic partition using a precommitted hash ordering of valid scene-group identifiers.
- [ ] Exactly **128 eligible physical ordering pairs per scene**.
- [ ] Total evaluation population of **2,048 physical facts**.
- [ ] Physical scene is the sole bootstrap unit.
- [ ] Use the native \(640\times480\) RGB and corresponding native VGA depth.
- [ ] Do not replace evaluation scenes after model outcomes become available.

### Physical fact construction

- [ ] Construct candidate pairs from the official depth-transition mask before model evaluation.
- [ ] Select opposite sides of a transition along horizontal or vertical axes.
- [ ] Use endpoints four pixels from the reference transition.
- [ ] Require absolute ground-truth depth separation of at least 0.30 m.
- [ ] Exclude invalid, transparent or image-border locations within a 32-pixel outer margin.
- [ ] Require valid \(3\times3\) neighborhoods around both endpoints.
- [ ] Reject endpoint neighborhoods whose reference-depth range exceeds 0.10 m.
- [ ] Prevent endpoint reuse within a scene.
- [ ] Select eligible pairs using deterministic hash order, independently of predicted depth.

If 24 qualifying independent scenes cannot be assembled under the frozen rule, report feasibility failure. No outcome-driven relaxation.

### Frozen codecs

| Arm | Transmitted bytes | Purpose |
|---|---:|---|
| JPEG | 12,288 | Primary treatment |
| JPEG2000 | 12,288 | Alternative transform-grid control |
| WebP | 12,288 | Strong operational codec control |
| Original RGB | Diagnostic only | Uncompressed model-shift control |

Mandatory implementation details:

- [ ] Freeze codec libraries and versions.
- [ ] Use JPEG 4:4:4 for the primary grid experiment.
- [ ] Freeze color conversion and chroma settings.
- [ ] Choose the highest permitted deterministic quality configuration fitting the payload.
- [ ] Pad shorter serialized objects to precisely 12,288 bytes.
- [ ] Record useful coded bytes separately from padding.
- [ ] Disallow stripping required codec headers or transmitting codec-specific information outside the budget.

### Frozen model and inference

- [ ] Pin the exact Marigold Depth v1.1 model revision and dependency versions.
- [ ] Primary DDIM inference uses one step, trailing timestep spacing and \(\eta=0\).
- [ ] Explicitly disable automatic resizing.
- [ ] Use eight independently generated noise realizations per phase.
- [ ] Freeze noise seeds independently of images and ground truth.
- [ ] Use identical underlying noise assignment for all post-processing comparisons.
- [ ] Freeze precision, batch size and image normalization.
- [ ] Do not use ground-truth affine alignment.

The principal endpoint is ordinal depth correctness. Positive affine transformations preserve this ordering.

## 3.3 Mandatory interventions

### Intervention A — Identical-map phase mixing

For every scene and main codec arm, produce the complete \(8\times8\) prediction matrix.

Fixed ensembles use

\[
F_j=\{D_{j,k}:k=0,\ldots,7\}.
\]

Mixed ensembles use

\[
M_g=\{D_{j,(j+g)\bmod8}:j=0,\ldots,7\}.
\]

Both consume the same 64 predictions.

For each prediction define the ordering vote

\[
A_{j,k}=\mathbf1[D_{j,k}(u)<D_{j,k}(v)].
\]

For an eight-vote ensemble, define confidence as

\[
c=\frac{\max(n_0,n_1)}8.
\]

Precommit the following conventions:

- A four-four tie contributes 0.5 expected error.
- A tie is ineligible for high-confidence status.
- High confidence means at least seven agreeing votes.
- No arm-specific confidence threshold selection.

### Intervention B — Independent codec-origin manipulation

This is the decisive mechanistic requirement.

Define

\[
Y_a=T_{-a}\mathcal D_c\mathcal E_c(T_aX)
\]

and

\[
D_{a,b,\epsilon}=T_{-b}G_\theta(T_bY_a,\epsilon).
\]

Here \(a\) controls the encoding-grid origin and \(b\) controls the model input phase.

Evaluate:

- Codec origins \(a\in\{0,4\}\).
- Model shifts \(b\in\{0,4,8,12\}\).
- JPEG, JPEG2000 and original RGB.
- Four precommitted independent noise samples per additional cell.
- Identical reflection-padding rules and registered interior masks.

Let \(p_{a,b}\) be the estimated probability of a correct ordering for the same physical fact.

Define the phase interaction contrast

\[
d_\ell=
\frac{
p_{0,\ell}+p_{4,4+\ell}
-p_{0,4+\ell}-p_{4,\ell}
}{2},
\qquad \ell\in\{0,8\}.
\]

Define a scene-averaged replication statistic

\[
S_c=E_{\rm facts}[d_0d_8].
\]

Use independent noises for the two contrasts.

This statistic rewards repeatable interaction across an eight-pixel displacement and permits heterogeneous directions across physical facts.

### Intervention C — Negative controls

- [ ] Vertical shifts of four and eight pixels on JPEG and RGB.
- [ ] Ordinary horizontal flip augmentation.
- [ ] Randomized eight-member shift ensembles drawn from the existing maps.
- [ ] Phase-label permutation preserving individual maps and seed-column assignments.
- [ ] A frozen VAE encode–decode diagnostic to localize periodic degradation where feasible within the compute cap.

A successful input-grid interaction supports a codec–inference interaction. A specifically VAE-localized causal claim additionally requires the VAE diagnostic or a stronger internal intervention.

## 3.4 Mandatory lethal baselines

| Baseline | Required comparison |
|---|---|
| Fixed-phase majority vote | Original confidence and error reference |
| Calibrated fixed-phase ensemble | Prespecified isotonic calibration and a second calibration using vote confidence plus predicted depth margin |
| Ordinary randomized shift TTA | Identical eight-prediction compute |
| Flip TTA | Eight total predictions, sharing available fixed-phase outputs |
| Two-step DDIM | Four samples, eight denoiser evaluations |
| Four-step DDIM | Two samples, eight denoiser evaluations |
| Depth Anything V2 Small | Frozen deterministic depth, with inference cost reported |
| JPEG2000 and WebP | Equal-byte operational codec alternatives |
| Split-conformal ordering sets | Calibration-only fitting, with coverage and set size reported at scene level |

For the calibration baselines, freeze the fitting procedure before any evaluation results are opened. Choose the strongest eligible fixed-phase baseline using only the eight calibration scenes.

Two-step and four-step results must also report VAE calls and measured latency. Matching denoiser evaluation counts does not guarantee identical end-to-end runtime.

## 3.5 Primary statistics and exact gates

### Confidence inversion

For each eligible physical fact, compare correct and incorrect fixed-phase majority predictions.

Define

\[
\mathcal C_f=
P(c_{\rm correct}>c_{\rm wrong})
+\frac12P(c_{\rm correct}=c_{\rm wrong}).
\]

Compute all within-fact comparisons, then aggregate facts within scenes and weight scenes equally.

Do not pool different physical facts into the same correctness-ranking comparison.

### Selective risk

At coverage \(\gamma\), define \(R_\gamma\) as the ordering error among predictions retained by confidence ranking. Use deterministic hash tie-breaking independent of truth.

Measure both 80% coverage and full-coverage ordering error.

### Binding PASS requirements

**Every primary gate below must pass.**

| Gate | Required result |
|---|---|
| **P1 — Adequate support** | At least 12 of 16 evaluation scenes contain at least eight physical facts with both correct and wrong non-tied fixed-phase majorities. |
| **P2 — Confidence inversion** | \(\mathcal C<0.45\), with the upper one-sided 95% scene-bootstrap bound below 0.50. |
| **P3 — Recoverable confident errors** | At least 10% of facts exhibit a high-confidence wrong phase and a high-confidence correct phase, exceeding the phase-permutation null by at least 3 pp. |
| **P4 — High-confidence failure reduction** | Mixed-phase voting reduces high-confidence wrong frequency by at least 25% relative and at least 1 pp absolute versus fixed-phase voting. |
| **P5 — Actual decision benefit** | At 80% coverage, mixed-phase error improves by at least 2 pp versus the strongest calibrated fixed-phase baseline, with a positive one-sided 95% lower bound on improvement. |
| **P6 — No concealed accuracy deterioration** | Full-coverage mixed-phase error is no greater than fixed-phase error, and the upper one-sided 95% bound on deterioration is below 1 pp. |
| **P7 — Codec interaction** | \(S_{\rm JPEG}\geq0.010\), and its excess over each of JPEG2000 and RGB is at least 0.005, with positive lower one-sided 95% bootstrap bounds for both differences. |
| **P8 — Practical nontriviality** | The mixed-phase result improves 80%-coverage error by at least 1 pp over ordinary flip TTA or the best calibration-selected fixed-phase multistep strategy, using the stronger of those competitors. |

Use **20,000 paired scene-cluster bootstrap replicates** and **10,000 phase-label permutation replicates** with precommitted random seeds.

Both codec interaction comparisons must pass. Report individual bounds and multiplicity-adjusted inference for any additional exploratory comparisons.

### Binding KILL conditions

Terminate the proposed mechanism if any of the following occurs:

- P1–P8 fail.
- The apparent effect arises solely from increased ties or abstention.
- Confidence inversion disappears under the prespecified physical-fact analysis.
- The codec-origin interaction is comparably strong on the reference RGB or JPEG2000 control.
- Automatic resizing or mismatched alignment invalidates the claimed grid relationship.
- Evaluation outcomes influence model configuration, thresholds, scene selection or fact selection.
- The cumulative compute cap is exceeded.

If ordinary randomized shift TTA matches the Latin-square approach within one percentage point, prohibit a claim of novel TTA methodology. A demonstrated physical uncertainty failure can still survive as the scientific contribution.

If a deterministic model or alternative equal-byte codec dominates the mixed-phase system, retain a successful mechanistic finding but explicitly withdraw any claim of operational superiority.

## 3.6 Compute authorization

A feasible maximum inference schedule under the preceding specification is:

| Component | Scheduled denoiser evaluations |
|---|---:|
| 24 scenes × 4 image conditions × 64 maps | 6,144 |
| Additional codec-origin cells | 1,728 |
| Vertical controls | 384 |
| Additional flip predictions | 96 |
| Two-step and four-step controls | 384 |
| **Total** | **8,736** |

Additional deterministic-model inference and VAE diagnostics also count toward the accelerator limit.

The complete schedule requires approximately 4.85 denoiser evaluations per second before other overhead. Actual A800 throughput has not been measured in this review.

- [ ] Benchmark throughput on calibration scenes only.
- [ ] Stop if the complete required schedule cannot fit the cap.
- [ ] No silent reduction of holdout size or elimination of controls.
- [ ] Hard stop at **1,800 cumulative A800 GPU-seconds**.
- [ ] Preserve and report incomplete results as a feasibility failure if necessary.

---

# 4. Structural lessons for the next round

### 1. Equal mutual information does not establish equal task information

Blind-1 demonstrates how different experiments with equal MI can yield different decision outcomes. A strong counterexample must separate channel informativeness, posterior mismatch, sampling and task loss.

### 2. Exact channel mathematics is necessary but insufficient

Blind-4 and Blind-6 contain independently reproducible and unusually clean channel constructions. Their operational advantages weaken considerably after realistic recovery mechanisms and stronger decision rules enter the comparison.

### 3. An intervention can manufacture an apparent uncertainty improvement

Blind-2's original high-confidence failure gate is mathematically vulnerable to confidence dilution. Matched-coverage risk and full-coverage correctness are indispensable.

### 4. Receiver-side remedies belong in the first experiment

Blind-3 should face position-conditioned dequantization immediately. Blind-4 should face complete causal filtering. Blind-7 should face overlap-triggered video suppression and multi-speaker recognition immediately.

### 5. The research claim must match the evaluated objective

Blind-5 and Blind-7 suffer the greatest objective mismatch. A video codec optimized for visual quality and a recognizer optimized for a visible target speaker have no general obligation to dominate specialist alternatives on different tasks.

---

## Final binding disposition

| Decision | Candidates |
|---|---|
| **ADVANCE** | **Blind-2 — 30/40** |
| **DEFER** | Blind-1 — 24/40, Blind-3 — 25/40, Blind-4 — 23/40, Blind-6 — 23/40 |
| **KILL** | Blind-5 — 17/40, Blind-7 — 20/40 |

**`R39-REV: ONE_ADVANCE_RECOMMENDED`**

Authorize Blind-2 exclusively under the strengthened preregistration. Its experiment must establish genuine confidence inversion, retained physical decision quality, and reproducible codec-grid interaction before receiving further research investment.