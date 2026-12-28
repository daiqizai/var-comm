# R6-C — Three cross-domain research proposals for geometric visual communication

I would pursue three mechanisms that change **which geometric information deserves transmission** in fundamentally different ways.

| Priority | Proposal | Outside-domain mechanism | Distinct communication phenomenon | Primary metric |
|---|---|---|---|---|
| **1** | Stereo Correspondence Complementarity | Multiple-baseline projective geometry | Two individually ambiguous messages can become valuable only when received together | Depth AbsRel |
| **2** | Receiver-Directed Pose Observability | Robotics and experimental design | The receiver knows which spatial motion the sender should help resolve | Translation RMSE |
| **3** | Communicating Border Ownership | Visual neuroscience and moving-boundary dynamics | Identical instantaneous motion fields can imply different future motion under packet loss | Optical-flow EPE |

All three admit a **training-free falsification experiment**, a mathematical mechanism test, and a subsequent learned source-coding implementation.

I verified the dataset and methodological references below and calculated the illustrative toy-model results. The proposed real-dataset improvements are **preregistered research hypotheses**, not measured results. The novelty claims concern the proposed communication mechanisms and require further literature clearance before publication.

---

# Proposal 1 — Stereo Correspondence Complementarity

### When should complementary camera observations be allowed to disappear together?

## 1. Scientific question

**Can deliberately increasing the joint delivery probability of complementary camera observations improve metric depth reconstruction, even when every camera retains exactly the same bitrate and marginal packet-loss probability?**

This is my strongest recommendation.

The counterintuitive prediction is that conventional transmission diversity can sometimes damage geometric perception by separating information that has little standalone value.

## 2. Outside-communication mechanism and information structure

### Mechanism — Multiple-baseline ambiguity resolution

Multiple-baseline stereo exploits the fact that incorrect correspondence hypotheses induced by repetitive textures can occur at different candidate depths for different camera baselines. Combining observations can eliminate these ambiguous matches.

This is an established geometric mechanism in [Okutomi and Kanade's multiple-baseline stereo](https://www.ri.cmu.edu/publications/a-multiple-baseline-stereo-2/).

Consider a receiver with a local reference image \(I_0\) and two remote cameras with calibrated baselines \(B_1,B_2\).

For inverse depth \(\rho\), the corresponding disparities satisfy

\[
d_i=fB_i\rho.
\]

A repetitive texture with spatial period \(P\) creates multiple plausible inverse depths separated by

\[
\Delta\rho_i=\frac{P}{fB_i}.
\]

Different baselines induce different false-match locations.

| Participant | Available information | Decision |
|---|---|---|
| Remote camera A | Its own image and calibration | Encode epipolar feature strips |
| Remote camera B | Its own image and calibration | Encode complementary feature strips |
| Receiver | Reference image, calibration, previously received features | Estimate multimodal depth ambiguity |
| Scheduler | Packet identities, compact ambiguity information, causal delivery statistics | Deliver corresponding packets together or distribute them across opportunities |

The remote cameras do not exchange raw images. The receiver can communicate a compact grouping request, whose cost must be included.

The wrong decision either destroys the simultaneous availability of complementary evidence or unnecessarily concentrates redundant evidence into the same erasure event.

### Why communication changes the problem

With reliable delivery, the receiver eventually obtains both observations. Under a deadline and erasures, reconstruction quality depends on the **joint distribution of received views**, even when their marginal delivery probabilities are identical.

A scalar confidence estimate for each camera cannot generally represent this interaction.

## 3. Core phenomenon and quantitative prediction

Define the reconstruction risk for a received subset \(S\) as

\[
R(S)=\mathbb E\left[
\frac{|\hat Z_S-Z|}{Z}
\right].
\]

Define the geometric interaction

\[
\boxed{
C=R(A)+R(B)-R(AB)-R(\varnothing)
}
\]

- \(C>0\) indicates complementary observations.
- \(C<0\) indicates redundant observations.

For fixed individual delivery probabilities \(p_A,p_B\), let \(q\) be the probability that both packets arrive.

Then

\[
\mathbb E[R]
=
R(\varnothing)
+p_A[R(A)-R(\varnothing)]
+p_B[R(B)-R(\varnothing)]
-qC.
\]

Consequently,

\[
\frac{\partial\mathbb E[R]}{\partial q}=-C.
\]

This gives an exact prediction about when increasing joint delivery helps.

### Calculated toy example

Consider six equiprobable inverse-depth hypotheses \(\rho_k=k\rho_0\), \(k=1,\ldots,6\). Choose baselines such that the periodic texture observations identify \(k\bmod 2\) and \(k\bmod 3\), respectively.

Using the Bayes-optimal estimator under AbsRel gives

| Available evidence | Expected AbsRel |
|---|---:|
| Neither view | 0.3667 |
| A only | 0.3667 |
| B only | 0.3083 |
| Both views | 0.0000 |

For marginal delivery probabilities of 0.5 each,

| Delivery arrangement | Both delivered | Expected AbsRel |
|---|---:|---:|
| Complementary packets always separated | 0 | 0.3375 |
| Independent delivery | 0.25 | 0.2604 |
| Complementary packets delivered together | 0.50 | **0.1833** |

Joint delivery reduces expected AbsRel by **29.6% relative to independent delivery** in this toy model.

If either camera independently resolves depth, the preference reverses. Independent or separated delivery becomes desirable.

That reversal is the central scientific result to investigate.

**Real-data prediction.** At 20–40% erasure rates, ambiguity-aware packet grouping should reduce scene-averaged AbsRel by at least 5% over the strongest equal-budget baseline, with a substantially larger improvement on repetitive structures.

## 4. Competing explanations

**H1 — Geometric complementarity**

Multiple baselines resolve different modes of the depth posterior. The interaction \(C\) predicts the value of joint delivery beyond camera quality, entropy, and individual confidence.

**H2 — Conventional redundancy already explains the gain**

Equal-bit PCA-VQ, multiview predictive coding, interleaving, or MDS protection preserves sufficient information. A calibrated receiver that retains the complete depth posterior can recover the same performance without geometry-dependent grouping.

The lethal baseline should include adaptive FEC allocation using estimated marginal depth utility, plus a joint source-coding upper comparison wherever the encoder information structure permits it.

If this eliminates the gain, the proposed semantic scheduler has little practical justification.

## 5. Decisive mechanistic intervention

**Change only the correspondence between packet identity and delivery opportunity.**

Use two coupled transmission opportunities and multiple scene regions.

| Opportunity | Grouped arrangement | Separated arrangement |
|---|---|---|
| 1 | \(A_1,B_1\) | \(A_1,B_2\) |
| 2 | \(A_2,B_2\) | \(A_2,B_1\) |

Keep the following identical across experiments.

- Source features and quantization
- Packet count and length
- Physical erasure trace
- Per-camera marginal delivery rate
- Energy and deadline
- Receiver weights and calibration

The arrangement is feasible when two packet streams share correlated transmission opportunities, such as common backhaul congestion or deadline windows.

Sweep the camera baseline ratio while retaining overlapping scene content.

The decisive signature is a **sign reversal in the benefit of grouping** as the predicted complementarity changes from positive to negative.

Include an independent-erasure control. Packet permutation alone should lose its effect when every packet experiences exchangeable independent erasures.

## 6. Cheapest falsification experiment

No neural training is necessary.

1. Generate calibrated image triplets from existing scenes.
2. Construct an inverse-depth cost volume using Census matching, normalized cross-correlation, or frozen visual features.
3. Evaluate reconstruction under all four received-view subsets.
4. Compute the ground-truth interaction \(C\) offline.
5. Estimate \(C\) without ground truth using the overlap and separation of competing cost-volume peaks.
6. Replay identical erasure traces with grouped, randomized and separated packet arrangements.

The earliest rejection criterion is whether **predicted complementarity reliably identifies the sign of the measured continuous depth-risk interaction** on held-out scenes.

If an oracle scheduler using measured \(C\) barely improves depth, stop before developing a learned encoder.

### AI upgrade

A SwinJSCC or VQ-based encoder could learn epipolar feature tokens and a small pairwise utility predictor. The receiver retains a multimodal inverse-depth distribution until complementary messages arrive.

The relevant learning target is the interaction between observations.

## 7. Ideal dataset and ground-truth evaluation

**[Hypersim](https://github.com/apple-aiml-research/ml-hypersim)**

| Property | Evaluation design |
|---|---|
| License | CC BY-SA 3.0 Unported |
| Available data | 461 indoor scenes, 77,400 images, camera information and metric geometric annotations |
| Independent unit | Entire `ai_VVV_NNN` scene, including every trajectory |
| Primary metric | Scene-averaged metric-depth AbsRel |
| Secondary metrics | Depth RMSE in meters, inverse-depth MAE |
| Controlled factors | Baseline ratio, texture periodicity, visibility overlap, erasure correlation |

Hypersim provides Euclidean camera-ray distances in its depth files. Convert them to optical-axis depth before evaluating stereo geometry. Its published split operates at scene granularity. [Dataset documentation](https://github.com/apple-aiml-research/ml-hypersim)

**Primary risk:** A small amount of coarse disparity or direct depth information might eliminate the ambiguity more economically. Include those baselines whenever their computation is possible from the sender's actual observations.

---

# Proposal 2 — Receiver-Directed Pose Observability

### Can a receiver describe what it cannot currently localize?

## 1. Scientific question

**Can a few feedback bits identifying the least observable camera-motion direction improve remote 6-DoF localization more than spending those bits on additional depth samples, visual features, or forward error correction?**

## 2. Outside-communication mechanism and information structure

### Mechanism — Geometric observability in robotic registration

In point-to-plane registration, a large number of accurate depth observations can provide almost no information about particular directions of motion.

For example, observing a flat wall constrains translation normal to the wall but provides little information about translation along it.

Established foundations include [geometrically stable sampling for ICP](https://pixl.cs.princeton.edu/pubs/Gelfand_2003_GSS/stabicp.pdf) and [X-ICP's localizability analysis](https://arxiv.org/abs/2211.16335).

For a 3D point \(p_i\) and normal \(n_i\), the linearized point-to-plane Jacobian is

\[
J_i=
\begin{bmatrix}
(p_i\times n_i)^\top & n_i^\top
\end{bmatrix}.
\]

The receiver maintains an information matrix

\[
H_{\mathrm{rx}}
=
H_{\mathrm{prior}}
+
\sum_{i\in\mathcal R}
w_iJ_i^\top J_i.
\]

Rotation and translation must first be normalized using a fixed characteristic scene length.

Let \(v_{\min}\) be the weakest eigenvector of this normalized matrix.

The receiver quantizes that direction and sends its codebook index back to the robot.

The robot ranks candidate depth or feature packets using

\[
s_i=w_i\left\|J_i v_{\min}\right\|^2.
\]

The local Jacobians are approximated using source depth, local surface normals and a shared predicted pose.

| Participant | Available information | Decision |
|---|---|---|
| Robot | Current RGB-D observation, local features and predicted pose | Choose points or feature packets |
| Remote server | Private accumulated map, received history and pose covariance | Identify weak motion direction |
| Feedback path | Quantized direction index and necessary signaling | Guide the next source representation |

The server's private map is important. If the robot already knows the complete receiver state and can calculate the final pose locally, sending the estimated pose directly becomes a formidable baseline.

### Why communication changes the problem

The sender knows what it sees. The receiver knows what the accumulated observations fail to constrain.

Asynchronous packet delivery causes their geometric knowledge to diverge. The most useful source features depend on the receiver's surviving pose constraints.

A transmission policy based on local saliency or channel reliability alone cannot necessarily infer that missing direction.

## 3. Core phenomenon and quantitative prediction

Consider a simplified two-dimensional pose-estimation problem with receiver information

\[
H_{\mathrm{rx}}=
\begin{bmatrix}
1&0\\
0&25
\end{bmatrix}.
\]

Suppose eight equal-cost measurements are available. Each contributes one unit of information along either axis.

Use the RMS pose uncertainty proxy

\[
E_{\mathrm{pose}}=\sqrt{\operatorname{tr}(H^{-1})}.
\]

The calculated results are

| Allocation | Final RMS uncertainty |
|---|---:|
| Four measurements along each axis | 0.4842 |
| Eight along the weak axis | **0.3887** |
| Seven along the weak axis, one measurement-equivalent spent on feedback | **0.4062** |
| Eight along the already strong axis | 1.0150 |

Even after charging feedback the equivalent of an entire measurement, the improvement over balanced sampling is **16.1%**.

This is a local linear-Gaussian calculation. Its predictive value must be tested against actual pose errors.

**Real-data prediction.** With 6–12 bits of direction feedback per update, including separately accounted framing and protection, receiver-directed selection should reduce translation RMSE by at least 10% in geometrically anisotropic scenes at a fixed total communication budget.

The gain should shrink continuously as the receiver's information matrix becomes isotropic or feedback becomes stale.

## 4. Competing explanations

**H1 — Receiver-private observability**

The receiver's weak direction contains high-value information unavailable to the source. Encoding measurements aligned with that direction reduces pose uncertainty disproportionately.

**H2 — Better conventional measurement selection is sufficient**

Source-only geometric sampling, normal-space diversity, PCA-VQ feature coding, direct depth compression, and covariance-aware receiver fusion already achieve the same result.

Particularly strong controls include

- Source-only D-optimal or minimum-eigenvalue feature selection.
- Receiver feedback containing scalar pose uncertainty.
- Feedback containing an equally sized spatial importance map.
- Transmission of the full compressed covariance matrix.
- Perfectly acknowledged packet history with source-side reconstruction of receiver state.

If source-only selection matches directional feedback, the central distributed-information claim fails.

## 5. Decisive mechanistic intervention

**Rotate the feedback direction while preserving its bitrate and all source observations.**

Compare feedback aligned with the weakest eigenvector against directions rotated through a controlled angle \(\theta\) in the normalized pose space.

For an ideal rank-one measurement, information gained along the true weak direction scales as

\[
\Delta I_{\mathrm{weak}}\propto\cos^2\theta.
\]

Sweep

\[
\theta\in\{0^\circ,15^\circ,30^\circ,45^\circ,60^\circ,90^\circ\}.
\]

Keep receiver confidence calibration, channel prediction, candidate measurements and total energy fixed.

The desired evidence is a graded deterioration in actual pose accuracy as directional alignment declines.

A second control uses the same feedback index with a randomized direction codebook.

If randomly oriented feedback works equally well, reject the observability explanation.

## 6. Cheapest falsification experiment

Run a depth-only registration simulator.

1. Build a receiver map from previously received depth frames.
2. Generate small controlled pose perturbations around reference poses.
3. Construct local surface normals and point-to-plane Jacobians.
4. Compute receiver information using surviving measurements.
5. Select the next fixed-size batch of depth samples under competing policies.
6. Apply a single damped \(6\times6\) linear pose correction.
7. Evaluate translation and rotation against ground truth.

This avoids full bundle adjustment and expensive nonlinear optimization.

First evaluate with known correspondences to isolate observability. Then repeat with projective association and realistic source-side Jacobian estimates.

The key rejection test is whether receiver-private direction information improves **actual pose recovery** beyond source-only geometric sampling when charged its full communication cost.

### AI upgrade

Use a frozen visual backbone or Swin encoder to generate candidate geometry tokens. Condition token selection on a quantized receiver observability vector.

Only a small conditioning or token-ranking module initially needs training.

## 7. Ideal dataset and ground-truth evaluation

**[Microsoft RGB-D 7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)**

| Property | Evaluation design |
|---|---|
| License | Microsoft dataset-specific agreement, non-commercial use only |
| Available data | Kinect depth, RGB, camera-to-world poses and reconstructed environments |
| Independent unit | Physical scene, grouping all its sequences |
| Primary metric | Translation RMSE in centimeters |
| Secondary metrics | Rotation geodesic error in degrees, relative pose error |
| Validation | Leave-one-scene-out policy calibration |

Microsoft documents two important limitations. Its reference poses come from KinectFusion, and RGB and depth cameras lack precise mutual calibration. The initial experiment should therefore use depth-camera geometry only. [Official dataset description and license](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)

With only seven independent physical environments, this dataset is suitable for real-world mechanistic validation but insufficient for strong population-level claims. Use Hypersim's independent scenes for larger-scale confirmation with exact synthetic poses.

**Primary risk:** This proposal is close to established geometric feature selection. Its defensible contribution depends on demonstrating the value of **receiver-private, delivery-dependent observability information** beyond existing source-side methods.

---

# Proposal 3 — Communicating Border Ownership

### What information makes a motion field predictable after a communication blackout?

## 1. Scientific question

**When future video packets may disappear, is it more valuable to transmit which surface owns a motion boundary than to transmit a more accurate instantaneous optical-flow field?**

This is the most unconventional proposal and potentially the strongest fit for generative video or flow-matching expertise.

## 2. Outside-communication mechanism and information structure

### Mechanism — Border ownership and moving discontinuities

Visual neuroscience studies *border ownership*, the assignment of a visible contour to the surface that creates it. See [Zhou, Friedman and von der Heydt, 2000](https://pubmed.ncbi.nlm.nih.gov/10964965/).

Related computer-vision foundations include [layered motion representation](https://persci.mit.edu/pub_pdfs/wang_tr221.pdf) and [occlusion-boundary detection](https://openaccess.thecvf.com/content_cvpr_2016/papers/Fu_Occlusion_Boundary_Detection_CVPR_2016_paper.pdf).

Consider two regions with instantaneous optical flows \(u_L\) and \(u_R\), separated by a boundary at \(b_0\).

The same observed motion field can arise from two different depth orderings.

- The left surface is foreground and its contour moves with the left surface.
- The right surface is foreground and its contour moves with the right surface.

Under a local rigid-layer approximation, the boundary evolves according to

\[
b_h=b_0+h\,n^\top u_{\mathrm{owner}},
\]

where \(n\) is the boundary normal.

Even an exactly reconstructed instantaneous flow field can leave future boundary motion ambiguous.

| Participant | Available information | Decision |
|---|---|---|
| Sender | Recent high-resolution frames, optional local stereo, estimated layered motion | Encode motion precision or boundary ownership |
| Receiver | Previously decoded video, motion state and received packets | Propagate layers through a missing-frame interval |
| Channel predictor | Causal delivery history | Estimate the distribution of future update gaps |

The transmitter may estimate ownership from depth ordering, T-junctions, or local occlusion history. All competing encoders receive the same permitted source observations.

The wrong decision assigns a growing image region to the incorrect motion layer.

### Why communication changes the problem

For ordinary instantaneous flow reconstruction, an ownership bit might contribute no immediate EPE improvement.

When future updates are unavailable, that bit can determine which motion field occupies newly exposed or occluded pixels.

The source representation should therefore depend on the expected duration of future communication gaps.

## 3. Core phenomenon and quantitative prediction

Define

\[
\Delta u=u_L-u_R.
\]

An incorrect ownership assignment produces approximate boundary displacement

\[
\Delta b_h=h|n^\top\Delta u|.
\]

For a boundary of length \(L\) within image area \(A\), the resulting full-image EPE contribution is approximately

\[
\boxed{
\mathbb E[\mathrm{EPE}_{\mathrm{boundary}}(h)]
\approx
q\frac{L}{A}
h\|\Delta u\|_2
|n^\top\Delta u|
}
\]

where \(q\) is the calibrated probability of choosing the incorrect owner before receiving an ownership message.

The approximation assumes persistent local motion, small displacement relative to region dimensions, and negligible overlapping error strips.

Three predictions follow.

1. Ownership value grows with the duration of the missing-update interval.
2. Its benefit increases approximately quadratically with motion contrast when motion is normal to the boundary.
3. Its benefit approaches zero for purely tangential relative motion.

### Calculated toy crossover

Suppose

\[
\|\Delta u\|=|n^\top\Delta u|=8,
\qquad
L/A=1/128,
\qquad q=0.5.
\]

The expected ownership-induced EPE is

\[
0.25h\ \text{pixels}.
\]

Consider a one-bit enhancement budget and two otherwise identical base representations.

- **Position refinement** resolves a two-pixel contour-position uncertainty but leaves ownership ambiguous.
- **Ownership refinement** resolves foreground ordering but retains the two-pixel contour-position uncertainty.

| Missing-update duration | Position refinement EPE | Ownership refinement EPE |
|---|---:|---:|
| 0 | **0.000** | 0.125 |
| 1 | 0.250 | **0.125** |
| 2 | 0.500 | **0.125** |
| 4 | 1.000 | **0.125** |

The preferred representation reverses as the prediction horizon increases.

**Real-data prediction.** At matched 25% average packet loss, increasing mean erasure-run length from approximately one to four frames should increase the value of ownership coding. Target at least 5% lower full-frame EPE during missing updates and 15% lower boundary-region EPE against the strongest competing codec.

## 4. Competing explanations

**H1 — Missing causal information about layer evolution**

The source possesses foreground-order information that remains unresolved in the receiver's decoded motion state. Explicitly transmitting it improves extrapolation across blackouts.

**H2 — Ordinary temporal coding already preserves the relevant information**

A strong video codec, direct quantized flow, PCA-VQ motion latents, recurrent flow prediction, disparity coding, or calibrated occlusion-aware propagation already conveys the ordering implicitly.

The most dangerous control is a **layered motion codec with explicit depth ordering and optimized bit allocation**.

If this baseline performs equally well, the mechanism may still be valid, but a new learned communication architecture would lack a compelling advantage.

## 5. Decisive mechanistic intervention

**Rotate relative motion with respect to the boundary normal while keeping its magnitude fixed.**

Let

\[
|n^\top\Delta u|=\|\Delta u\||\cos\theta|.
\]

Generate controlled two-layer sequences with identical texture statistics, boundary length, initial flow energy, bitrate and erasure trace.

Vary only \(\theta\).

The predicted improvement from ownership information follows

\[
G(\theta)\propto|\cos\theta|.
\]

| Relative motion | Predicted ownership value |
|---|---|
| Normal to contour | Maximum |
| \(45^\circ\) to contour | Approximately 71% of maximum |
| Tangential to contour | Approximately zero |

This intervention separates the mechanism from generic edge preservation and confidence-based motion coding.

A complementary intervention swaps true and incorrect ownership labels at identical bit length. The error should grow with the duration of missing updates.

## 6. Cheapest falsification experiment

### Stage A — Exact geometric experiment

Generate two translating textured layers with known depth order.

Construct two histories whose final instantaneous flow fields coincide while foreground ordering differs.

Transmit the same quantized flow, then compare a fixed extra budget used for

- Boundary-position refinement.
- Motion-vector refinement.
- Foreground ordering.

Measure EPE through simulated blackouts of one to eight frames.

### Stage B — Frozen-model experiment

Use frozen optical-flow and stereo estimators to obtain motion fields and depth ordering from real benchmark inputs.

1. Extract candidate motion contours.
2. Estimate surface velocities on either side.
3. Encode polyline segments and ownership information, charging all geometry and indexing overhead.
4. Propagate layers causally using the received ordering.
5. Compare against direct flow coding, compressed video extrapolation and recurrent motion prediction.

Use ground-truth ownership derived from disparity only for an explicitly labeled oracle upper bound.

Reject the proposal if ownership information is already predictable from the receiver's decoded history, or if the gain disappears after counting contour signaling and velocity refinement costs.

### AI upgrade

Condition a latent flow-matching video decoder on sparse ordered contours, layer velocities and elapsed time since the last received observation.

A particularly interesting question is whether the conditioning reduces the model's tendency to propagate the wrong surface into disoccluded regions.

## 7. Ideal dataset and ground-truth evaluation

**[Spring — High-Resolution Scene Flow, Optical Flow and Stereo](https://doi.org/10.18419/DARUS-3376)**

| Property | Evaluation design |
|---|---|
| License | CC BY 4.0 |
| Available annotations | Forward/backward optical flow, disparities, camera data, matching and rigidity maps |
| Independent unit | Entire rendered sequence, with related shots grouped when necessary |
| Primary metric | Full-frame future optical-flow EPE |
| Secondary metrics | Boundary EPE, disocclusion-region EPE, horizon-integrated EPE |
| Evaluation subset | Publicly labeled training sequences, partitioned by sequence |

The [official dataset repository](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-3376) provides the required annotations and license.

Spring's ground truth has twice the image resolution in each spatial dimension, while displacement vectors retain Full HD pixel units. The evaluation should respect this convention and ignore invalid ground-truth values. [Official evaluation FAQ](https://spring-benchmark.org/faq)

Because sequences share assets from the same animated production, report a sensitivity analysis grouping related shots and environments.

**Primary risk:** Visible flow history may already reveal foreground order. The meaningful quantity is the remaining ownership uncertainty conditional on everything the receiver has actually decoded.

---

# Shared experimental protocol

The three proposals should face the same unusually strong evaluation standard.

## A. Equal-resource accounting

For every method, enforce

\[
B_{\mathrm{total}}
=
B_{\mathrm{payload}}
+B_{\mathrm{metadata}}
+B_{\mathrm{feedback}}
+B_{\mathrm{FEC}}
+B_{\mathrm{retransmission}}.
\]

Match total transmission energy, channel uses and deadlines. For continuous JSCC, use an explicit channel-use and energy comparison alongside any digital-equivalent rate comparison.

Charge codebook indices, token positions, contour coordinates, calibration updates and other side information.

## B. Baseline ladder

| Baseline | What it challenges |
|---|---|
| HEVC/AV1 with tuned packetization and FEC | Ordinary compression efficiency |
| Quantized depth, disparity, pose or flow | Direct transmission of task outputs |
| PCA-VQ of identical frozen features | Benefit beyond latent dimensionality reduction |
| Systematic MDS with optimized code rate | Recoverability through classical redundancy |
| Adaptive unequal error protection | Benefit beyond importance weighting |
| Calibrated continuous receiver posterior | Benefit beyond calibrated uncertainty |
| Zero-pilot causal channel predictor | Benefit beyond delivery-state awareness |
| Domain-specific geometry-aware codec | Benefit beyond established geometric algorithms |

Allow the baselines to optimize their source rate versus protection rate on validation scenes.

For distributed problems, preserve observation parity. A centralized encoder with access to all views can be reported as an additional upper comparison.

## C. Channel conditions

Use packet-level simulation without physical-layer complexity.

- Independent erasures at 0%, 10%, 25% and 40%.
- Bursty erasures with matched stationary loss rates.
- Asymmetric camera-link conditions at fixed aggregate expected delivery.
- Causal channel estimation using previous packet outcomes.
- An oracle channel-state comparison to establish the maximum possible benefit of channel prediction.

The proposed mechanism should remain useful when every competitor receives the same channel-state estimate.

## D. Statistical independence

Compute one primary result per independent scene or sequence.

\[
\bar L=
\frac{1}{N}
\sum_{s=1}^{N}
\frac{1}{|T_s|}
\sum_{t\in T_s}L_{s,t}.
\]

Use paired scene-level bootstrap confidence intervals, matched channel traces and scene-disjoint calibration.

Report both absolute metric differences and relative reductions. Missing outputs must receive the error of a specified causal fallback estimator.

Thousands of pixels or hundreds of frames from the same environment cannot establish independent statistical evidence.

---

# Final research prioritization

| Criterion | Stereo complementarity | Pose observability | Border ownership |
|---|---|---|---|
| Outside-domain transfer | Projective ambiguity | Control and robotics | Neuroscience and dynamics |
| Communication-specific mechanism | Very strong | Strong | Very strong |
| Analytical tractability | Excellent | Excellent | Good |
| Training-free falsification | Excellent | Excellent | Excellent |
| Exposure to existing-method overlap | Medium | High | Medium |
| Fit to modern generative AI | High | Medium | Very high |
| Most dangerous baseline | Optimized joint coding | Source-only geometric selection | Layered temporal coding |

**I would start with Proposal 1.** Its interaction equation gives a precise, falsifiable explanation for why changing packet dependence can improve or degrade continuous metric depth at identical marginal delivery rates.

**Proposal 3 is the highest-upside generative-AI direction.** It asks whether a representation optimized for instantaneous reconstruction is fundamentally different from one optimized for future geometric evolution during communication gaps.

**Proposal 2 is the lowest-cost robotics experiment**, although it faces the greatest prior-art pressure.

The common scientific theme is that communication constraints change the geometric inference problem by determining **which observations coexist, which spatial directions remain unresolved, and which physical ambiguities persist into the future**. Each mechanism creates a different experimentally measurable reason to change source-side AI decisions.