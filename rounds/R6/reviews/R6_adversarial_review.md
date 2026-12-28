# Round 6 — Independent Blind Adversarial Review

## Executive verdict

**Advance Blind-2 and Blind-3 only.** Both earn a tightly controlled development experiment. Neither has earned a substantial training run.

Blind-4 has the strongest information-theoretic starting point, but its central advantage can be obtained through ordinary adaptive source coding. Blind-1 has a reproducible numerical result with a serious causal-feedback vulnerability. Blind-5 is elegant mathematics with an exceptionally cheap competing codec. Blind-6 has an appealing physical explanation that risks rediscovering layered video coding.

### Final ranking

| Rank | Candidate | Clarity /10 | Baseline resistance /10 | Cheap falsifiability /10 | PhD depth & fit /10 | Total /40 | Decision |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | **Blind-2** | 9 | 7 | 10 | 8 | **34** | **ADVANCE** |
| 2 | **Blind-3** | 9 | 6 | 9 | 9 | **33** | **ADVANCE** |
| 3 | Blind-4 | 8 | 4 | 9 | 7 | **28** | Reject as proposed |
| 4 | Blind-1 | 9 | 4 | 9 | 5 | **27** | Reject |
| 5 | Blind-6 | 9 | 3 | 8 | 6 | **26** | Reject |
| 6 | Blind-5 | 9 | 2 | 9 | 4 | **24** | Reject |

The ranking reflects the probability of obtaining a defensible research contribution after introducing the strongest competing explanation. Mathematical correctness alone receives limited credit.

I independently reran the Boolean enumeration, checked the Gaussian allocation calculations, recomputed the geometric examples, and examined the cited literature and relevant earlier work. The real-data experiments below are proposed experiments. I have not executed the frozen-model GPU evaluations.

---

# I. Common adversarial evaluation protocol

Every candidate must face the same resource accounting.

### 1. Charge the complete communication transcript

\[
B_{\mathrm{total}}=
B_{\rightarrow}+B_{\leftarrow}
+B_{\mathrm{headers}}+B_{\mathrm{indices}}
+B_{\mathrm{protection}}+B_{\mathrm{signaling}}.
\]

Match transmission energy, causal deadlines and available channel uses. Report both directional bit counts separately alongside total expenditure.

Existing causal ACKs and channel observations are available to every method without additional charges. A proposed feedback mechanism cannot conceal new application information inside supposedly free ACKs.

Where swapping reverse-link bits for forward-link bits is physically impossible, evaluate both the actual duplex constraint and the pooled-resource counterfactual.

### 2. Give the baseline the same intelligence

Every competing codec can use:

- Calibrated posterior probabilities and conditional-mean reconstruction.
- Optimal bit allocation within its representation family.
- Progressive transmission, entropy coding, unequal error protection and appropriate parity.
- The same frozen feature extractors, causal observations and computational budget.
- Joint optimization of the application loss and communication policy.

Resource matching must hold per operating point. Averaging expensive and cheap configurations together can manufacture a misleading advantage.

### 3. Require continuous outcomes

Use MSE, Brier skill, cross-entropy, EPE, translation RMSE or continuous rotation error as primary outcomes. Thresholded accuracy and success rates are secondary diagnostics.

For all proposed gates below, gains are paired relative loss reductions,

\[
G=1-\frac{L_{\mathrm{candidate}}}{L_{\mathrm{baseline}}},
\]

unless explicitly given in absolute units.

Use held-out scenes or source instances as the independent statistical units. Bootstrap scenes or trajectories, keeping their crops, frames, phase sweeps and channel realizations together. Preselect the baseline on development data.

**The numerical gates below are my proposed preregistration thresholds. They are deliberately demanding and are not reported experimental findings.**

---

# II. Individual hostile reviews

## Blind-1 — When Redundancy Beats Synergy

**Score: 27/40 — REJECT**

### Independent analytical audit

I reproduced the claimed enumeration under independent uniform binary source variables, independent erasures, simultaneous nonadaptive transmissions and unrestricted assignment of the three symbols.

There are eight visual Boolean functions and 128 table Boolean functions after identifying output complements. The reliable transmission is distinguished, while the two unreliable transmissions are exchangeable.

\[
136\binom{137}{2}=1,266,976.
\]

The numerical result checks out.

| Reliable probability | Best visual owner | Best table owner | Winner | XOR skill |
|---:|---:|---:|---|---:|
| 0.8000 | 0.409250 | 0.397375 | Visual | 0.44000 |
| 0.9415 | 0.405452 | 0.405451 | Visual, marginally | 0.45121 |
| 0.9900 | 0.402078 | 0.412918 | Table | 0 |

I obtain the crossover at approximately \(h^*=0.9415052\).

The problem appears when we inspect the winning codes.

### 1. Simplest mundane explanation

At the first endpoint, the optimal code is simply

\[
(H,L_1,L_2)=(A,D,C).
\]

Its utility is

\[
U_V=.075h+.275l+.45hl.
\]

At the second endpoint, an optimal code is

\[
(H,L_1,L_2)=(C,R,C\oplus R).
\]

Its utility is

\[
U_T=.275[h+(1-h)l^2]
+.2[l+(1-l)hl].
\]

This is ordinary unequal protection of two independent bits using a parity symbol.

Three observations are damaging.

- The high-\(h\) optimum can be implemented entirely by the table terminal.
- Sending \(C,R,R\) achieves **0.412845**, only **0.0000734** below the enumerated optimum.
- Overall utility increases by just **0.003668** between the two headline endpoints, approximately **0.90% relative**.

The dramatic effect is the disappearance of one task under a weighted objective. The winning communication strategy is extremely conventional.

Moreover, 70.05% is the recovery skill of the shared variable \(R\). Calling it a quantitative PID redundancy allocation requires a separate definition and justification.

The closest cited paper already explicitly derives a reliability-dependent threshold for retaining parity features. Its analysis recognizes that channel corruption changes the value of complementary evidence. The proposed result therefore does not directly contradict its central claim. [SC-DJSCC, Section III](https://arxiv.org/pdf/2611.00648)

### 2. Deadliest equal-resource baseline

**An ACK-conditioned, task-weighted systematic erasure code with adaptive transmission ordering.**

I constructed and evaluated a particularly damaging policy. Transmit \(A,C\) over the two weak uses first. Keep the table as the reliable owner throughout.

Use the two causal ACKs to select the reliable symbol.

| Weak transmissions received | Reliable table symbol |
|---|---|
| Neither | \(C\) |
| Only \(A\) | \(D\) |
| Only \(C\) | \(R\) |
| Both | \(D\) |

This uses precisely three forward symbols and no extra feedback payload.

| \(h\) | Original global optimum | Fixed-table ACK policy | Improvement | ACK-policy XOR skill |
|---:|---:|---:|---:|---:|
| 0.80 | 0.409250 | **0.474650** | +16.0% | 0.44000 |
| 0.99 | 0.412918 | **0.491917** | +19.1% | 0.45045 |

Allowing the reliable owner itself to depend on these ACKs makes the attack stronger. Sending \(A,D\) first and then completing the missing evidence achieves **0.503872** utility and **0.698015** XOR skill at \(h=.99\).

This attack requires the weak transmissions to complete before the reliable one. If the intended physical channel forces strictly simultaneous transmissions, the attack belongs to a different timing model. That restriction must be explicit.

The original analytical result survives in the simultaneous model. Its interpretation as a general communication principle does not survive causal scheduling.

### 3. Cheapest decisive experiment

**Stage A — CPU only**

Enumerate the complete protocol family for:

- Simultaneous, reliable-first and weak-first schedules.
- Fixed versus ACK-dependent reliable ownership.
- Perturbed task distributions and correlated source bits.
- Exact calibrated Brier decoding.

There is no reason to touch a neural network before this audit.

**Stage B — Real numerical evidence**

Use a small subset of the [ChartQA validation data](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/main/data), approximately 50 MB for the validation shard. Construct chart/table splits with genuinely distributed numerical evidence.

Include a comparison task, a ranking task and a shared-value task. Evaluate calibrated posterior probabilities over delayed questions, including partially informative individual modalities.

Learn discrete partitions using validation-set optimization. Compare against the ACK-conditioned systematic code with quantized numerical sufficient statistics.

### 4. Reopening gates

Reconsider only if all conditions hold.

- Ownership reversal survives at least **80% of 200** preregistered perturbations of task weights and source statistics.
- Cross-modal Brier skill falls by at least **0.20 absolute** while total skill improves by at least **0.01 absolute**.
- The effect holds on at least two real numerical task families.
- The proposed policy beats the optimal conventional causal scheduler by **0.01 absolute Brier skill**, under the same timing model.

**Current verdict:** The toy result is correct. The proposed generalization is too fragile, and the original headline utility improvement already misses my practical threshold.

---

## Blind-2 — Stereo Phase Coherence in Neural Compression

**Score: 34/40 — ADVANCE FIRST**

This is the cleanest candidate for discovering a measurable property of an existing frozen neural codec.

### 1. Simplest mundane explanation

Strided downsampling aliases high-frequency structure. A sub-stride displacement changes which samples enter the representation. A stereo matcher measures differences between two reconstructions and therefore inherits their relative sampling errors.

Additional explanations include:

- Ordinary block-grid alignment.
- Pixel locking in stereo matching.
- Padding and crop-boundary artifacts.
- Unequal phase-dependent monocular distortion.
- Quantization-grid alignment introduced by the product-VQ implementation.

CNN sampling sensitivity has extensive prior art. [Adaptive Polyphase Sampling](https://openaccess.thecvf.com/content/CVPR2021/papers/Chaman_Truly_Shift-Invariant_Convolutional_Neural_Networks_CVPR_2021_paper.pdf) and [Alias-Free Latent Diffusion](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_Alias-Free_Latent_Diffusion_Models_Improving_Fractional_Shift_Equivariance_of_Diffusion_CVPR_2025_paper.pdf) establish relevant shift-equivariance problems. Stereo pixel locking is also well established. [Stein et al.](https://publications.ri.cmu.edu/attenuating-stereo-pixel-locking-via-affine-window-adaptation)

The interesting possibility is a **predictable cross-view error interaction that survives equal monocular distortion and can be exploited at negligible communication cost**.

### Analytical concern

The covariance identity requires care.

For genuine correspondence-localization errors \(e_L,e_R\),

\[
\mathbb E[(e_L-e_R)^2]
=\sigma_L^2+\sigma_R^2-2\rho\sigma_L\sigma_R
+(\mu_L-\mu_R)^2.
\]

The proposed expression requires equal variances and equal biases.

Image reconstruction residuals are not automatically disparity-localization errors. Under a local brightness-constancy approximation,

\[
\delta d\approx
\frac{\sum_x I_x(x)[\epsilon_L(x)-\epsilon_R(x-d)]}
{\sum_x I_x(x)^2}.
\]

This suggests exactly what to measure. Estimate the gradient-weighted, correspondence-aligned residual covariance, then test whether it predicts the observed disparity error.

A periodic disparity curve by itself would be weak evidence.

### 2. Deadliest equal-resource baseline

**A jointly optimized disparity-compensated predictive codec operating on the same frozen representation.**

The baseline may:

1. Estimate coarse disparity from the original stereo pair.
2. Quantize and transmit the coarse disparity field.
3. Warp the reference representation into the other view.
4. Encode the remaining residual using PCA/product-VQ.
5. Optimize the division of bits among reference, disparity and residual.
6. Estimate final disparity directly from received representations or decoded images, whichever performs better.

It also receives the option of conventional anti-aliased sampling and block-grid alignment.

This is a serious competitor because disparity-based aligned compression already exists, including [DSIC](https://arxiv.org/abs/1908.03631), [aligned cross-view priors](https://arxiv.org/abs/2212.00459) and [ECSIC](https://openaccess.thecvf.com/content/WACV2024/papers/Wodlinger_ECSIC_Epipolar_Cross_Attention_for_Stereo_Image_Compression_WACV_2024_paper.pdf).

A three-bit phase index is cheap. A phase index computed using ground-truth disparity is privileged information. The deployed method must select it from information actually available at the sender or receiver.

### 3. Cheapest decisive experiment

#### Stage A — Isolate the mechanism without quantization

Use the existing SD1.5 fp16 VAE in deterministic posterior-mean mode.

- Take 128 textured natural-image crops.
- Generate right views using exact integer translations \(d=0,\ldots,31\).
- Sweep right-view phase \(k=0,\ldots,7\).
- Repeat with different absolute left-view phases.
- Encode with sufficient surrounding image context, undo the displacement after reconstruction and score only a common interior region.

This gives 32,768 primary configurations before additional controls.

Measure:

- Reconstruction MSE and LPIPS per view.
- Aligned residual covariance.
- Disparity MSE using both a subpixel classical matcher and an independent matching method.
- Results from an identity codec, ordinary stride-8 downsampling and anti-aliased downsampling.

Fit the preregistered model

\[
D_{d,k}=a_d+b_k+
c\cos\frac{2\pi(d-k)}8+
s\sin\frac{2\pi(d-k)}8+\epsilon.
\]

The \(a_d\) and \(b_k\) terms absorb disparity-only and phase-only difficulty.

The key scientific question is whether the **interaction** is predictable on unseen images.

#### Stage B — Introduce actual bits

Test 256, 512 and 1,024 total bits per stereo crop pair with a fixed crop size, initially \(128\times128\).

These correspond to approximately 0.0078, 0.0156 and 0.0313 bits per pixel per view when averaged across both views. The proposed rates are aggressive enough that quantization could completely overwhelm the phase effect.

Fit PCA and small product codebooks on disjoint images. Charge phase signaling and any per-crop side information.

#### Stage C — Real stereo

The [Middlebury Stereo benchmark](https://vision.middlebury.edu/stereo/submit3/) offers quarter-resolution stereo inputs in approximately 30 MB and corresponding left-view disparity ground truth in 13 MB.

Use the 15 labeled pairs, with development and evaluation split by scene. Evaluate nonoccluded regions, textured regions and boundary regions separately.

### 4. Non-negotiable PASS/KILL gates

| Gate | Required PASS |
|---|---|
| Mechanism | Held-out stride-8 interaction explains **≥30%** of residual disparity-error variance after disparity and phase main effects |
| Effect size | Fitted peak-to-trough modulation **≥15%** of mean disparity MSE |
| Predicted phase | Estimated optimum tracks the predicted relative phase within **1 pixel** for ≥75% of tested disparity bins |
| Causal evidence | Gradient-weighted covariance predicts held-out phase-dependent disparity MSE with **\(R^2\ge0.40\)** |
| Controls | Identity or matched shift-equivariant control has ≤25% of the original interaction amplitude |
| Monocular matching | Per-view reconstruction or aligned latent MSE within **5%**, LPIPS within **0.01**, at each compared rate |
| Real communication gain | Deployable phase-aware codec reduces real-scene disparity MSE by **≥10%** against the strongest baseline at two of three rates |
| Reliability | Scene-bootstrap 95% lower confidence bound on gain exceeds **3%**, with positive gain on ≥70% of held-out scenes |

**Kill immediately** if the phase effect disappears when padding is excluded, appears only in a single matcher, or survives the unquantized codec but disappears at actual transmitted rates.

A physically real phase interaction with no competitive coding gain could support a narrower representation-analysis paper. It would fail the proposed semantic communication direction.

### Why this advances

The primary intervention is unusually clean. The mechanism has a falsifiable periodic prediction, continuous measurement and a straightforward negative control.

The major risk is that the successful intervention turns out to be ordinary disparity alignment. The baseline above is designed to expose exactly that.

---

## Blind-3 — Receiver-Directed 6-DoF Pose Observability Feedback

**Score: 33/40 — ADVANCE SECOND**

This candidate has the strongest receiver-private information argument.

### 1. Simplest mundane explanation

The system is performing classical Bayesian experimental design. The receiver knows which directions are uncertain and requests measurements that reduce that uncertainty.

The arithmetic checks out:

\[
\sqrt{\frac15+\frac1{29}}=0.484234,
\]

\[
\sqrt{\frac18+\frac1{25}}=0.406202.
\]

The claimed 16.1% reduction is correct.

But a source that knows the weak direction and spends all eight measurements there obtains

\[
\sqrt{\frac19+\frac1{25}}=0.388730.
\]

Consequently, the real scientific variable is **how much useful information is privately available at the receiver after conditioning on everything the sender can already infer**.

Stable geometric sampling has existed since [Gelfand et al., 2003](https://gfx.cs.princeton.edu/pubs/Gelfand_2003_GSS/stabicp.pdf). [X-ICP](https://arxiv.org/abs/2211.16335) addresses weakly constrained registration directions. [Re2CoDrive](https://arxiv.org/abs/2612.38325) already proposes receiver-directed evidence acquisition with application-specific utility.

The remaining opportunity is a compact, decision-relevant representation of receiver uncertainty.

### Serious analytical weakness

For a six-dimensional pose, translation and rotation have incompatible physical units. The raw weakest eigenvector changes when meters become centimeters.

Furthermore, minimizing translation RMSE need not correspond to strengthening the weakest eigenvector of the full information matrix.

Let \(\Sigma=H^{-1}\), let \(P_t\) select translation, and let a candidate normalized measurement have Jacobian \(j\). Its exact single-measurement reduction in linearized translation variance is

\[
\Delta_t(j)=
\frac{j\Sigma P_t^\top P_t\Sigma j^\top}
{1+j\Sigma j^\top}.
\]

This expression accounts for all weak directions and translation–rotation coupling. It can disagree strongly with a weakest-direction heuristic.

The proposed \(\cos^2\theta\) law describes projected information under a restricted measurement model. It is insufficient as a general prediction of registration RMSE.

### 2. Deadliest equal-resource baseline

**A finite-rate codebook of receiver-selected measurement policies optimized directly for translation Bayes risk.**

Construct \(2^b\) shared policies for \(b=6,9,12\). Each policy specifies a sampling rule over sender-observable attributes such as normals, depth, image position, estimated overlap and geometric diversity.

The receiver selects the policy that minimizes expected translation risk using its private map and a model of available sender measurements. The sender applies that policy to its current frame.

This competitor receives exactly the same feedback bits as the eigenvector method. It can represent mixtures of weak directions and exploit translation–rotation coupling without transmitting a full matrix.

Compare its optimized envelope with the zero-feedback source-only policy spending the recovered bits on depth precision, additional samples or FEC.

This is substantially stronger than comparing against uniform sampling.

### 3. Cheapest decisive experiment

#### Stage A — CPU linear-Gaussian simulation

Generate 10,000 physically plausible pose information matrices from projective point-to-plane Jacobians, with:

- Single and multiple weak directions.
- Different scene scales.
- Translation–rotation coupling.
- Varying correlation between source geometry and receiver map.
- Measurement noise and direction uncertainty.

Whiten pose coordinates using a fixed, declared physical prior.

Evaluate exact posterior translation risk under quantized eigenvector feedback, the policy-codebook baseline and the optimized zero-feedback strategy.

Include the full-information receiver oracle as an upper bound.

The first question is whether six to twelve bits can approach the useful private-information oracle.

#### Stage B — Real RGB-D without heavy models

Use the five-frame [Open3D Redwood sample](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleRedwoodRGBDImages.html) for implementation checks.

Then selectively retrieve depth frames, timestamps and ground-truth trajectories from the [TUM RGB-D collection](https://huggingface.co/datasets/voviktyl/TUM_RGBD-SLAM/tree/main). Individual frame access allows a small pilot without downloading complete sequences.

Construct a receiver map from earlier frames. Give the sender the current depth frame and all mutually observable transmitted history.

Run point-to-plane ICP under identical pose perturbations and correspondence rejection settings.

Test **256, 512 and 1,024 total communication bits**, including point coordinates, depth quantization, validity flags and feedback.

A particularly important intervention is to hold the current source frame fixed and vary the receiver's genuinely private map history. This isolates the mechanism more convincingly than merely changing scenes.

### 4. Non-negotiable PASS/KILL gates

| Gate | Required PASS |
|---|---|
| Information value | Full receiver-information oracle improves translation RMSE by **≥15%** over optimized zero-feedback sampling |
| Practical feedback | At most 12 feedback bits recover **≥60%** of the oracle's risk reduction |
| Equal total expenditure | Translation RMSE improves **≥10%** over the best no-feedback allocation at two of three budgets |
| Receiver-specific mechanism | Shuffling feedback across comparable receiver states removes **≥70%** of the gain |
| Strong feedback baseline | Eigenvector scheme comes within **2% relative RMSE** of the optimized policy codebook while using demonstrably lower policy complexity, or beats it by **≥3%** |
| Real geometry | Positive improvement across at least **4 of 5** held-out trajectory groups |
| Other pose quality | Rotation RMSE degradation ≤3%, registration failure increase ≤1 percentage point |
| Statistical evidence | Trajectory-bootstrap 95% lower bound on primary gain exceeds **3%** |
| Physical consistency | Changing length units and applying consistent whitening changes the gain by <1 percentage point |

For the orientation intervention, require \(R^2\ge0.90\) for projected information against \(\cos^2\theta\) in the controlled simulator. Do not impose that functional form on real ICP RMSE.

**Kill immediately** if the receiver's uncertainty can be reconstructed sufficiently well from common history, if the full-information oracle lacks headroom, or if a six-bit conventional policy index dominates the proposed geometric representation.

### Why this advances

The private information is structurally meaningful. It comes from a receiver-side accumulated state that may be inaccessible to the source. That provides a genuine reason for finite-rate feedback.

The important thesis would be the relationship between receiver uncertainty, measurement geometry, feedback rate and realized registration risk. Sending an eigenvector alone is too small a contribution.

---

## Blind-4 — Continuous Multi-Task Non-Refinability with Free ACK History

**Score: 28/40 — REJECT AS PROPOSED**

This is the strongest mathematical candidate and the easiest one to mistake for a fundamentally new communication effect.

### Independent analytical audit

Assume per-coordinate Gaussian MSE, source-independent channel history conditional on the stated regimes, and \(t=R_{\rm short}/128\).

Let \(x\) denote the information allocated to task \(A\) at the prefix in bits per source dimension, and \(y\) its cumulative allocation at the long endpoint.

The Gaussian information-allocation lower envelope is

\[
L_p(x,y)=p\left(4^{-x}+\frac{4^{x-t}}{16}\right)
+(1-p)\left(4^{y-2t}+\frac{4^{-y}}{16}\right),
\]

subject to

\[
0\le x\le t,\qquad x\le y\le x+t.
\]

At the relevant optima, \(y=x\). The solution is ordinary weighted allocation with the prefix nesting constraint.

I obtain the following values.

| Bits | Fixed Gaussian lower envelope | History-switched Gaussian lower envelope | Relative envelope gap |
|---|---:|---:|---:|
| 128/256 | 0.245566 | 0.183509 | 25.27% |
| 256/512 | 0.068108 | 0.057081 | 16.19% |

The first claimed fixed lower bound is correct.

The proposed \(0.19700\) switched upper bound is also credible. Using random spherical quantization at 128 dimensions, I obtain a conservative expected-loss construction below **0.1944**.

The **22.0%** claim at 256/512 bits needs its derivation disclosed. It exceeds the Gaussian allocation-envelope gap. Finite-block operational coding requires a separate comparison because the two envelopes individually are lower bounds. My additional finite-dimensional calculation also puts a strict 22.0% improvement over the unrestricted optimal fixed code in doubt.

I would withhold that headline until the exact operational construction and converse are provided.

### 1. Simplest mundane explanation

The sender has a good forecast of whether an enhancement layer will arrive. It assigns more importance to whichever task is most likely to be scored.

The forecast is extremely strong:

\[
P(\mathrm{short}\mid H_F)=.94,\qquad
P(\mathrm{short}\mid H_S)=.02.
\]

The utility also switches substantially between endpoints.

A representation optimized for the unconditional distribution will naturally lose to one conditioned on a highly informative forecast.

The basic mechanism is established rate-distortion scheduling. [Equitz and Cover](https://isl.stanford.edu/~cover/papers/paper94.pdf) provide the successive refinement foundation, and [Chou and Miao](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ChouM06.pdf) study distortion-optimized scheduling over lossy packet networks.

The cited [Matryoshka Semantic Learning](https://arxiv.org/abs/2612.29112) is relevant to prefix optimization. Restricting the competing encoder to history independence creates the central weakness.

### 2. Deadliest equal-resource baseline

**A conditional progressive transform codec with sample-dependent rate-distortion scheduling.**

For each frozen representation:

1. Estimate task-specific conditional expected losses from each additional quantization packet.
2. Use calibrated causal truncation probabilities.
3. Allocate packets by dynamic programming over their marginal expected utility, dependencies and bit costs.
4. Include shared principal directions and task-private residuals.
5. Allow per-sample selection among a small mixture of linear transforms or codebooks.
6. Let both ends infer shared history-dependent choices without transmitting redundant mode bits.

This baseline can exploit sample-dependent task overlap too. Merely observing varying overlap does not guarantee a neural advantage.

For the Gaussian example, an especially simple policy already works well. On likely-short histories send \(A\) first and \(B\) second. On likely-long histories send a coarse \(B\) representation first and refine \(B\) second.

### 3. Cheapest decisive experiment

Start with real continuous source statistics on small image batches using frozen DINOv2 features.

Use two dense regression targets derived from RGB-D imagery, such as low-resolution depth and appearance structure, followed by actual semantics and depth if the first experiment survives.

Freeze features and use ridge heads, PCA and product-VQ. Estimate the per-sample benefit of sending each feature block.

Sweep:

- History informativeness from independent to nearly deterministic.
- Task preference ratio from 1 through 16.
- Prefix/total budgets of 128/256 and 256/512 bits.
- True histories, shuffled histories and deliberately miscalibrated histories.

A critical control holds the task weighting identical at both endpoints. This separates multi-task non-refinability from ordinary endpoint-dependent prioritization.

### 4. Reopening gates

- **≥5%** additional continuous loss reduction over the best sample-adaptive classical scheduler at both budgets.
- At least **3%** gain when truncation forecasts are moderately informative, with regime probabilities no more extreme than 70% versus 20%.
- Survival under task preference ratios of **4:1 or less**.
- Shuffling history removes at least **80%** of the history-dependent advantage.
- The high-rate analytical theorem must distinguish fixed-block achievable performance from an ideal Gaussian allocation envelope.

**Current verdict:** Worth preserving as a theoretical fallback. The proposed adaptive-versus-fixed result is insufficient evidence of a new source-AI mechanism.

---

## Blind-5 — Rate–Distortion–Geometric Validity

**Score: 24/40 — REJECT**

### 1. Simplest mundane explanation

This is the conditional expectation projection theorem.

For any Euclidean embedding and conditional mean \(\mu_M\),

\[
\mathbb E[\|X-a\|^2\mid M]
=
\mathbb E[\|X-\mu_M\|^2\mid M]
+\|\mu_M-a\|^2.
\]

Restrict \(a\) to a manifold. The excess loss is immediately the squared distance from the conditional mean to that manifold.

The proposed \(S^1\) identities follow exactly. The \(SO(3)\) version follows under squared Frobenius distance, with the appropriate closest proper rotation.

The posterior sampling identity is also correct for independent conditional draws.

The arithmetic is sound.

However, there is an even sharper elementary characterization. Let \(D=D_{\rm free}\). Since \(0\le r\le1\),

\[
1-D=\mathbb E[r^2]
\le\mathbb E[r]
\le\sqrt{1-D}.
\]

Therefore,

\[
\boxed{2(1-\sqrt{1-D})\le D_{\rm valid}\le2D.}
\]

At \(D=.2\), the endpoints are precisely

\[
0.211146\quad\text{and}\quad0.400000.
\]

The dramatic example simply achieves the two elementary moment bounds.

The relevant prior art includes [extrinsic means on manifolds](https://arxiv.org/abs/math/0507423) and [constrained quantization](https://arxiv.org/abs/2305.11110). The absence of recent papers using the dossier's exact terminology would provide little novelty protection.

### 2. Deadliest equal-resource baseline

**Explicit quantization of the optimal valid pose estimate, followed by appearance residual coding.**

For \(S^1\), compute the best source-side angular estimate and quantize it uniformly using \(b\) bits.

The worst-case squared chordal error introduced by angle quantization is bounded by

\[
2[1-\cos(\pi/2^b)].
\]

| Pose bits | Worst-case additional angular quantization distortion |
|---:|---:|
| 6 | 0.002409 |
| 8 | 0.000151 |
| 10 | 0.0000094 |

If the sender observes noisy features, use its calibrated conditional pose estimate. The baseline does not receive ground-truth pose.

At the proposed 32–512-bit budgets, a dedicated pose substream is potentially devastating to the proposed joint neural quantizer.

A second issue is that the proposed \(J_{\rm valid}\) is closely related to the direct constrained reproduction distortion already optimized by manifold quantization.

### 3. Cheapest decisive experiment

No GPU is initially necessary.

Generate one shared orientation source with appearance and impose the same message-cardinality or entropy budget. Construct exact finite partitions and solve for the Pareto front over:

- Appearance reconstruction.
- Unrestricted orientation MSE.
- Physically valid orientation MSE.
- Explicit pose-plus-residual coding.

Verify the posterior sampling identity and the moment bounds.

Then rotate real textured crops and apply the frozen VAE or DINOv2 only if the controlled frontier shows a competitive advantage.

### 4. Reopening gates

- Match \(D_{\rm free}\) within **1%** and appearance MSE within **2%**.
- Demonstrate **≥15%** separation in valid MSE on actual data.
- Beat explicit pose-plus-residual coding by **≥10%** at two competitive points on the joint rate-distortion frontier.
- Preserve the advantage under both chordal and continuous geodesic rotation error.
- Demonstrate an independently meaningful channel-dependent effect beyond changing the pose-bit allocation.

**Current verdict:** The identities are useful teaching material and potentially a good diagnostic. The proposed research contribution is overwhelmingly vulnerable to standard constrained estimation and explicit parameter coding.

---

## Blind-6 — Communicating Border Ownership Across Video Blackouts

**Score: 26/40 — REJECT**

### 1. Simplest mundane explanation

The future position of a moving occlusion contour depends on which layer owns it. Transmitting the owner communicates the boundary's motion model.

This is classical layered video representation.

[Wang and Adelson](https://hd.media.mit.edu/tech-reports/TR-279-ABSTRACT.html) introduced overlapping moving layers for image sequence compression decades ago. Foreground/background assignment from motion cues has also been studied directly. [Brox et al., 2011](https://lmbweb.informatik.uni-freiburg.de/Publications/2011/Bro11c/)

The proposed ambiguity exists for a carefully constructed instantaneous observation. A real receiver usually has multiple decoded frames, boundary trajectories, partial occlusion evidence and appearance information.

Those observations can resolve much of the ambiguity before a new ownership bit arrives.

### Analytical audit

For a locally straight boundary, constant layer velocities and small enough displacement, the misassigned strip area is

\[
A_{\rm wrong}\simeq
Lh|n^\top\Delta u|.
\]

Multiplying its fraction of the image by flow disagreement and error probability gives

\[
\mathbb E[\mathrm{EPE}]
\simeq
q\frac LAh\|\Delta u\||n^\top\Delta u|.
\]

The derivation checks out under those conditions.

With the supplied parameters,

\[
.5\times\frac1{128}\times8^2=.25,
\]

which gives the claimed \(0.25h\) dependence for normal motion.

There are three important qualifications.

- The formula describes an area-normalized contribution to EPE. A fixed-width boundary-mask metric has a different normalization and eventually saturates.
- The 0.125 position cost requires an additional positional uncertainty assumption.
- The \(q=.5\) assumption is very favorable to ownership transmission. In practice, \(q\) must be measured after conditioning on decoded causal history.

With calibrated ownership probability \(p\), \(q\) for binary hard decisions is \(\min(p,1-p)\). For squared error, an optimal soft prediction instead produces a factor proportional to \(p(1-p)\).

### 2. Deadliest equal-resource baseline

**A causal layered motion codec that entropy-codes the boundary's normal velocity innovation.**

The receiver tracks decoded contours and estimates their normal motion from history. It also maintains both possible layer assignments and their posterior probabilities.

The sender can spend additional bits on whichever of the following reduces future distortion most:

- Boundary normal velocity.
- Boundary position.
- Layer velocity residual.
- Depth ordering.
- Forward protection of existing motion information.

For the ideal two-layer model, the competing sender can simply encode which of the two candidate normal velocities the contour follows.

That can require exactly one bit.

It produces the same predicted contour motion as the ownership label, under the proposed model. This is an immediate equivalence competitor.

### 3. Cheapest decisive experiment

**Stage A — CPU analytic renderer**

Render two textured translating layers with variable:

- Relative motion angle.
- Motion magnitude.
- Initial position uncertainty.
- History length.
- Appearance similarity.
- Burst duration.

Use exact conditional posteriors and evaluate continuously measured future flow and warped-image distortion.

Compare ownership and normal-velocity innovation under identical message alphabets.

**Stage B — Real video**

Select short sequences from a lightweight [DAVIS video mirror](https://huggingface.co/datasets/emirkisa/DAVIS-2017-480p-mp4), with corresponding annotations where available.

Use frozen RAFT-small for causal flow estimation. Score against clean future-frame reconstruction and annotated boundary displacement. Treat RAFT-derived future flow as a proxy if independent flow ground truth is unavailable.

Generate bursty and dispersed loss schedules with exactly 25% loss and identical forward transmission opportunities.

Charge contour geometry, object association, layer velocity and all ownership updates.

### 4. Reopening gates

- Synthetic angular law achieves **\(R^2\ge0.95\)** before strip saturation.
- Calibrated causal history leaves at least **0.15** mean ownership decision error on the targeted boundary population.
- Ownership representation beats direct normal-motion innovation by **≥10%** on future boundary EPE at horizons 2–6.
- At least **3%** reduction in full-frame continuous reconstruction loss.
- Positive improvement on at least **70%** of held-out sequences.
- Burst-specific gain survives matched loss, horizon exposure and protection budgets.

**Current verdict:** The ownership bit is frequently a relabeling of a motion-model index. The proposed synthetic law cannot distinguish these explanations. I would terminate after Stage A if the equivalence holds.

---

# III. Cross-candidate diagnosis

The proposals fail for different reasons.

| Candidate | What appears genuinely correct | Most dangerous explanation | Residual research opportunity |
|---|---|---|---|
| Blind-1 | Exact optimizer changes discontinuously | Systematic parity coding and causal scheduling | Robust structural transition under realistic timing constraints |
| Blind-2 | Relative sampling phase can affect correspondence | Standard aliasing and grid alignment | Predictive cross-view covariance and low-cost compensation |
| Blind-3 | Private receiver state can increase measurement value | Classical optimal experimental design | Compact communication of receiver-side uncertainty |
| Blind-4 | Predictive history can improve progressive allocation | Conditional rate-distortion scheduling | Finite-rate characterization of genuinely sample-dependent overlap |
| Blind-5 | Validity creates a projection penalty | Conditional expectation geometry | Competitive joint quantization under substantial nuisance constraints |
| Blind-6 | Occlusion uncertainty grows with extrapolation | Layered motion and contour-velocity coding | Irreducible ownership information after causal inference |

The decisive distinction is whether the candidate has a measurable phenomenon that remains interesting after its most natural classical explanation is implemented.

Blind-2 and Blind-3 have plausible paths to that outcome.

---

# IV. Recommended immediate development allocation

## First 48 hours

| Priority | Work | Hardware | Stop condition |
|---:|---|---|---|
| 1 | Blind-2 deterministic VAE translation and phase sweep | A800 | No reproducible relative-phase interaction |
| 2 | Blind-3 receiver-private Gaussian registration simulator | CPU | Oracle gain below 15% |
| 3 | Blind-2 actual-bit PCA/product-VQ sweep | CPU + A800 | Quantization destroys the effect |
| 4 | Blind-3 optimized feedback-policy codebook | CPU | Generic policy index clearly dominates |
| 5 | Blind-2 Middlebury evaluation | A800 | No matched-quality real disparity gain |
| 6 | Blind-3 selective TUM RGB-D evaluation | CPU | Private information provides insufficient realized gain |

Do not start VGGT-1B experiments, large-scale training, learned entropy models or extensive dataset acquisition during this phase. The initial decision can be made with small frozen-model and geometric experiments.

## Final selection

### **ADVANCE — Blind-2**

The highest-priority experiment. Its merit is the combination of a controlled intervention, a quantitative frequency prediction and a direct route to measuring whether a frozen neural representation destroys useful cross-view coherence.

Its survival depends on beating conventional disparity-compensated coding at matched monocular quality.

### **ADVANCE — Blind-3**

The strongest communication-theoretic motivation. Receiver-private geometric uncertainty supplies a concrete reason to spend reverse-link bits.

Its survival depends on demonstrating that those bits capture useful information unavailable through shared history and that the proposed geometric feedback remains competitive with direct policy selection.

### **REJECT — Blind-1, Blind-4, Blind-5, Blind-6**

Preserve Blind-4's analytical development as a fallback. The other three should require new evidence before receiving additional development resources.

**My recommendation is two advances, zero unconditional approvals, and no commitment to fill the remaining slots.**