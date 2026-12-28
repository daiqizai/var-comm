# Cycle 6 · Round 23 — Panelist C
## Layer 2 · Channel-Adaptive AI Counterexamples & Reversals

I propose three falsifiable anomalies targeting different AI decisions: **feedback representation, semantic routing, and temporal inference**.

The numerical examples below are analytical counterexamples and experimental predictions. They are not claimed experimental results.

### Common experimental contract

All three proposals use a fixed deadline \(D\), fixed transmission budget \(B\), and fixed compute budget \(C\).

- **Wire accounting:** Charge payloads, packet headers, timestamps, CRCs, parity, retransmissions, feedback, and any dedicated channel probes.
- **Compute accounting:** Charge encoding, decoding, channel prediction, routing, neural inference, and speculative computation, including discarded work.
- **Causality:** Oracle channel information provides an upper bound only. The principal result must use observable delivery histories or charged feedback.
- **Comparison:** Optimize static policies on validation data. Give classical and learned competitors identical resources, including the opportunity to spend saved feedback or computation elsewhere.
- **Statistics:** Use paired channel realizations and independent source-level bootstrap intervals. Never treat repeated channel simulations of one source as independent samples.

---

# Proposal 1 — The Best CSI Bit Is the Wrong Bit

**Keywords:** Feedback quantization, split inference, decision-aware CSI, conditional computation.

## 1. Dogma, scientific question and decision contract

**Dogma:** A more accurate channel predictor should produce better channel-adaptive AI decisions under an identical feedback budget.

**Three-minute scientific question:** Can a one-bit feedback quantizer with demonstrably worse packet-delivery prediction outperform the globally optimal one-bit channel predictor because it preserves the particular distinction that changes an AI inference decision?

### Four-part decision contract

| Component | Specification |
|---|---|
| **Who observes what?** | A network gateway observes recent packet outcomes. An edge processor has a cached low-resolution image and receives one charged feedback bit from the gateway. |
| **When?** | Before committing its remaining inference time, while an optional high-resolution refinement packet is in flight. |
| **Which AI decision changes?** | Start a slow, accurate local classifier immediately, or wait for the refinement and run a fast classifier with an inexpensive fallback. |
| **Wrong-decision cost** | Waiting unsuccessfully sacrifices classification accuracy. Starting immediately forfeits the potential accuracy gain from successful refinement. |

## 2. Concrete anomaly — Worse CSI prediction, better AI

Consider three equally likely channel regimes with packet-delivery probabilities

\[
p\in\{0.10,0.70,0.95\}.
\]

Suppose the three inference outcomes have the following calibrated accuracies.

| Inference outcome | Accuracy |
|---|---:|
| Slow local inference | 0.84 |
| Fast inference with refinement | 0.90 |
| Fast fallback without refinement | 0.50 |

The expected accuracy of waiting is

\[
U_{\mathrm{wait}}(p)=0.50+0.40p.
\]

Waiting becomes preferable only when \(p>0.85\).

Now compare two one-bit quantizers.

| Feedback policy | Partition of channel regimes | CSI quantization MSE | Final accuracy |
|---|---|---:|---:|
| Prediction-optimal | \(\{0.10\}\mid\{0.70,0.95\}\) | 0.0104 | 84.00% |
| Decision-optimal | \(\{0.10,0.70\}\mid\{0.95\}\) | 0.0600 | **85.33%** |

The decision-optimal feedback has approximately **5.76 times greater CSI estimation MSE**, yet improves accuracy by **1.33 percentage points**.

The prediction-optimal quantizer pools the two better regimes into a group whose mean reliability is \(0.825\), just below the inference switching threshold.

Both systems experience exactly the same physical channel.

**Research prediction:** Similar reversals will occur naturally when the relative benefits of neural early exits, generative refinement, and local fallback create sharp decision thresholds.

## 3. Competing explanations

**H1 — Genuine decision-channel interaction.**  
The optimal feedback partition depends on the downstream neural utility function. Its boundaries can differ substantially from those minimizing channel prediction error.

**H2 — Quantization or oracle artifact.**  
The reversal disappears when predictors use causal histories, calibrated posteriors, optimized inference thresholds, or a slightly larger feedback alphabet. The apparent gain may simply reflect a poorly implemented CSI baseline.

## 4. Decisive single-variable intervention

Change **only the feedback quantization objective**.

- Quantizer A minimizes forecast Brier score.
- Quantizer B maximizes validated downstream classification utility.

Keep the channel observations, predictor backbone, feedback alphabet, physical packet outcomes, source images, inference models, wire bytes, and deadline identical.

Enumerate every binary partition of a small discretized channel posterior, allowing exact optimization of both objectives.

A particularly strong result would show that the reversal persists under independently calibrated decision rules for both quantizers.

## 5. Cheapest fail-fast falsifier

**Budget:** ≤10 CPU-min.

- Use the public `sklearn` handwritten digits dataset.
- Train and freeze three inexpensive classifiers representing low-resolution fast inference, low-resolution strong inference, and full-resolution fast inference.
- Cache their per-example predictions.
- Simulate block-persistent erasure regimes using causal histories of 4, 8 and 16 preceding packet outcomes.
- Enumerate binary feedback partitions and inference decisions.

**Kill rule:** Terminate if the decision-aware quantizer cannot simultaneously achieve:

1. At least 20% worse channel prediction MSE.
2. At least 0.5 percentage points higher held-out task accuracy.
3. Positive improvement over the best static inference policy.

These conditions must hold for at least two history lengths without tuning on the test split.

## 6. Ideal dataset, independent unit and metric

| Item | Specification |
|---|---|
| Dataset | CIFAR-100 or ImageNet-1K with frozen multi-resolution classifiers |
| Independent unit | Original test image |
| Primary metric | Deadline-constrained top-1 accuracy |
| Secondary metrics | Forecast Brier score, feedback bits, inference latency, energy |
| Decisive plot | Downstream accuracy versus channel prediction error across all feasible feedback partitions |

## 7. Deadliest baseline

A causal Bayesian delivery predictor followed by exhaustive feedback quantization, Bayes-optimal inference selection, and optimized resource allocation.

Also include:

- A universal missing-refinement-trained classifier.
- End-to-end learned feedback and inference gating.
- Equal-wire RS/UEP and deadline-feasible interleaving.
- Zero-, one-, two- and four-bit feedback competitors with actual framing costs.
- Shuffled feedback and a static compute-allocation policy.

**Scientific boundary:** This does not contradict the value of genuinely more informative observations. The counterexample concerns competing finite-rate summaries ranked by conventional CSI accuracy.

---

# Proposal 2 — Give the Better Channel to the Weaker Neural Expert

**Keywords:** Multimodal semantic communication, correlated erasures, negative importance routing, conditional redundancy.

## 1. Dogma, scientific question and decision contract

**Dogma:** The most individually informative neural feature should receive the most reliable transmission resource.

**Three-minute scientific question:** Can the optimal assignment systematically protect the weaker expert, even when the stronger expert remains more useful both individually and conditionally, solely because of how packet failures coincide?

### Four-part decision contract

| Component | Specification |
|---|---|
| **Who observes what?** | Three distributed sensors independently encode features \(A,B,C\). A gateway observes previous joint reception masks and estimates the current correlation regime. |
| **When?** | Before each simultaneous transmission opportunity. |
| **Which AI decision changes?** | Assign expert \(A\) or \(B\) to the more reliable transmission opportunity. Expert \(C\) occupies a separate fixed opportunity. |
| **Wrong-decision cost** | The receiver obtains redundant evidence during successful transmissions and loses complementary evidence during the masks that matter most. |

## 2. Concrete anomaly — Identical marginal reliability, opposite routing

Consider three transmission opportunities:

- \(H\), a stronger link with reliability 0.70.
- \(L\), a weaker link with reliability 0.60.
- \(C\), a third link with reliability 0.50.

Let \(A\) be a stronger neural expert than \(B\), but share substantial information with expert \(C\).

Define their conditional utility differences:

\[
d_0=U(A)-U(B)=0.12,
\]

\[
d_1=U(A,C)-U(B,C)=0.03.
\]

Thus, \(A\) remains better even when \(C\) is available.

Construct two joint erasure regimes.

| Reception event | Regime X | Regime Y |
|---|---:|---:|
| Only \(H\) arrives, \(C\) absent | 0.25 | 0.05 |
| Only \(H\) arrives, \(C\) present | 0.05 | 0.25 |
| Only \(L\) arrives, \(C\) absent | 0.00 | 0.20 |
| Only \(L\) arrives, \(C\) present | 0.20 | 0.00 |
| Both \(H,L\) arrive | 0.40 | 0.40 |
| Neither \(H,L\) arrives | 0.10 | 0.10 |

Split each of the final two rows equally between \(C\) present and absent in both regimes.

These regimes preserve:

- Every individual link's reliability.
- The entire distribution of the number of received packets.
- Total expected received bytes.
- The joint reception distribution of \(H,L\).

Only their dependence on \(C\) changes.

The utility advantage of assigning \(A\) to \(H\) becomes

\[
\Delta_X=0.25d_0-0.15d_1=+0.0255,
\]

\[
\Delta_Y=-0.15d_0+0.25d_1=-0.0105.
\]

| Regime | Optimal assignment | Advantage |
|---|---|---:|
| X | Stronger expert \(A\rightarrow H\) | 2.55 pp |
| Y | **Weaker expert \(B\rightarrow H\)** | 1.05 pp |

**The semantic importance ranking stays unchanged. The optimal protection ranking reverses.**

## 3. Competing explanations

**H1 — Genuine neural evidence interaction.**  
The marginal decision value of each transmitted representation depends on the other surviving representations. Channel dependence interacts with the redundancy structure of learned features.

**H2 — Classical diversity artifact.**  
An ordinary correlation-aware scheduler, independent redundancy allocation, packet interleaving, or erasure coding explains the entire advantage. The neural representation contributes no distinctive mechanism.

## 4. Decisive single-variable intervention

Change **only the coupling between the third link and the two routing opportunities**.

Use a paired permutation of reception masks that preserves every link's success frequency and the received-packet-count histogram.

Keep sensor observations, feature encoders, packet lengths, neural fusion model, marginal CSI estimates, source ordering and compute fixed.

The receiver's fusion model is trained universally across all eight reception masks.

The decisive prediction is a sign change in the measured routing advantage that follows the analytically estimated \(d_0,d_1\).

## 5. Cheapest fail-fast falsifier

**Budget:** ≤15 CPU-min.

- Use public PAMAP2 wearable activity data.
- Construct independent hand, chest and ankle feature vectors using inexpensive window statistics.
- Train and freeze lightweight activity classifiers or a shared mask-trained fusion classifier.
- Cache predictions for all eight sensor-availability masks.
- Estimate the conditional utility differences on training subjects.
- Apply the two joint channel distributions to held-out subjects.

Use block-persistent regimes and estimate them using only previous reception masks.

**Kill rule:** Terminate if any of the following occurs:

- No validated sensor ordering produces opposite routing preferences.
- The smaller reversal margin is below 0.5 percentage points.
- Causal regime estimation fails to retain at least half the oracle adaptive gain.
- Equal-budget classical redundancy allocation eliminates the adaptive advantage.

## 6. Ideal dataset, independent unit and metric

| Item | Specification |
|---|---|
| Dataset | PAMAP2 with three physical sensor locations |
| Independent unit | Held-out participant |
| Primary metric | Subject-macro activity recognition accuracy |
| Secondary metrics | Macro-F1, conditional utility differences, routing regret |
| Decisive plot | Routing advantage against channel dependence at fixed marginal reliability |

A subsequent experiment should replace statistical features with independently trained, quantized neural sensor encoders.

## 7. Deadliest baseline

A causal correlation-aware scheduler that learns the entire joint reception-mask distribution and optimizes the expected utility of every feasible assignment.

Additional mandatory competitors:

- Optimal static assignment across both regimes.
- Individually optimized and conditional-importance UEP.
- Per-sensor RS protection, packet splitting and duplication.
- Deadline-feasible temporal interleaving.
- Universal mask-trained neural fusion.
- Shuffled correlation estimates with preserved marginal CSI.
- Learned cross-sensor coding wherever the system permits prior feature exchange, with that exchange charged.

The distributed-source assumption matters. If an accessible centralized encoder can cheaply fuse all three sensor streams before transmission, that architecture must also compete.

**Publication criterion:** Demonstrate that learned semantic redundancy measurements explain and predict the routing reversal better than packet statistics alone.

---

# Proposal 3 — A Fresher Remote Observation Makes an Older Local Frame More Valuable

**Keywords:** Channel-adaptive video inference, delay jitter, temporal evidence selection, age of information.

## 1. Dogma, scientific question and decision contract

**Dogma:** When forecasting a moving scene under limited computation, process the freshest available frame to minimize information age.

**Three-minute scientific question:** Can receiving a fresher remote observation make a deliberately older local frame the optimal neural inference input, even though inference on the newest frame remains equally affordable?

### Four-part decision contract

| Component | Specification |
|---|---|
| **Who observes what?** | A receiver observes the timestamp and content of a delivered remote detection and maintains a local video buffer. |
| **When?** | Immediately after packet arrival, before spending the remaining one-frame neural inference budget. |
| **Which AI decision changes?** | Select the temporal position of the local frame on which to execute the expensive detector or pose estimator. |
| **Wrong-decision cost** | Selecting two nearly simultaneous observations produces a poor motion estimate. Selecting an excessively old observation introduces trajectory curvature and association errors. |

## 2. Concrete anomaly — Better freshness reverses the inference direction

Assume that the remote observation has age \(a\), the selected local frame has age \(b\), and the prediction horizon is \(h\).

For a short constant-velocity trajectory with independent observation noise of variance \(\sigma^2\), the two-observation extrapolation variance is

\[
\operatorname{Var}(\hat{x}_h)
=
\sigma^2
\frac{(h+b)^2+(h+a)^2}{(a-b)^2},
\qquad a\ne b.
\]

Consider \(h=4\) frames and a choice between processing the newest local frame \(b=0\) and an older buffered frame \(b=5\).

| Remote observation | Process newest local frame | Process older local frame | Optimal selection |
|---|---:|---:|---|
| Fresh, \(a=1\) | \(41\sigma^2\) | \(6.625\sigma^2\) | **Older frame** |
| Delayed, \(a=4\) | \(5\sigma^2\) | \(145\sigma^2\) | **Newest frame** |

With a fresh remote observation, the older frame reduces the analytical prediction variance by approximately **84%**.

The reason is temporal separation. Two individually fresh measurements can provide poor evidence about velocity when their timestamps are nearly identical.

The research question is whether this reversal survives realistic neural detection errors, occlusions, motion changes and learned forecasting.

## 3. Competing explanations

**H1 — Genuine channel-conditioned temporal evidence selection.**  
The network determines which evidence is already available. The neural inference budget should be allocated to the buffered observation with the greatest additional predictive value.

**H2 — Elementary temporal geometry or synthetic-noise artifact.**  
A classical timestamp-aware motion estimator explains the entire effect. Real tracking errors, nonlinear motion, cheap optical flow or a learned temporal model eliminate the advantage of adaptive neural frame selection.

## 4. Decisive single-variable intervention

Change **only the packet-delay assignment** between two remote observations.

Construct paired delivery traces in which:

- The packet captured at \(t-1\) arrives before the decision deadline in one condition.
- The packet captured at \(t-4\) arrives before the deadline in the other.
- The remaining packet misses the decision deadline.
- Both packets are transmitted and charged in both conditions.

Use balanced swaps across the experiment to preserve the aggregate delay distribution and marginal deadline reliability.

Keep the video, forecasting horizon, available local buffer, detector, packet bytes, arrival count and neural execution budget identical.

The causal adaptive policy observes the delivered packet's actual timestamp. It receives no future trajectory information.

## 5. Cheapest fail-fast falsifier

**Budget:** ≤15 CPU-min using cached public detections.

- Use MOT17 public pedestrian detections and annotated trajectories.
- Cache short track segments and candidate local-frame detections.
- Fit a simple timestamp-conditioned ridge predictor or lightweight temporal network.
- Evaluate every feasible buffered-frame age, including the newest frame.
- Compare static age selection, newest-first selection, temporal-separation selection and learned adaptive selection.

Ground-truth association may be used for the initial mechanism screen. Any surviving claim must subsequently use causal association.

**Kill rule:** Terminate if:

1. Fresh and delayed remote observations do not produce different optimal local-frame ages.
2. Adaptive frame selection reduces held-out forecast error by less than 5% against the best static age.
3. A compute-matched classical tracking and frame-selection baseline recovers at least 95% of the learned policy's gain.

The third condition determines whether this deserves an AI communication paper or merely reproduces classical motion-estimation geometry.

## 6. Ideal dataset, independent unit and metric

| Item | Specification |
|---|---|
| Dataset | MOT17 for screening, followed by synchronized multi-camera pedestrian tracking data such as WILDTRACK |
| Independent unit | Independent recording sequence, with trajectories clustered by sequence |
| Primary metric | Future-position average displacement error at fixed deadline |
| Secondary metrics | Final displacement error, association failures, inference latency, processed-frame age |
| Decisive plot | Optimal local neural inference age against delivered remote observation age |

For multicamera evaluation, project observations into a common ground-plane coordinate system and include synchronization and association costs.

## 7. Deadliest baseline

A timestamp-aware Kalman tracker with optimized measurement uncertainty, adaptive historical-frame selection, and inexpensive optical flow over the available local buffer.

Also include:

- Exhaustively optimized static frame age.
- Latest-frame and maximum-temporal-separation heuristics.
- A universal temporal transformer trained across all missing-frame patterns.
- Causal jitter-history prediction and shuffled timestamp controls.
- Equal-wire remote trajectory summaries, RS/UEP and deadline-feasible interleaving.
- Compute-matched processing of multiple low-resolution frames.

**Publication criterion:** The learned temporal selector must retain a measurable advantage after classical motion estimation and efficient multi-frame inference receive the same resources.

---

# Comparative assessment

| Criterion | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Dogma overturned | Better CSI helps AI | Protect the strongest expert | Process the freshest frame |
| Channel variable | Finite feedback representation | Joint erasure dependence | Packet-delay assignment |
| AI adaptation | Inference architecture selection | Semantic expert routing | Temporal inference selection |
| Analytical reversal | Exact | Exact | Exact under stated motion model |
| Principal experimental risk | Conventional quantization theory | Classical correlation-aware coding | Classical tracking geometry |
| Cheapest screening | 10 CPU-min | 15 CPU-min | 15 CPU-min |
| Research priority | **2** | **1** | **3** |

## Recommendation

**Prioritize Proposal 2 — Give the Better Channel to the Weaker Neural Expert.**

It provides the strongest controlled anomaly because the reversal survives simultaneous preservation of marginal channel reliability, expected received bytes, received-packet-count distribution, and individual semantic importance ordering.

Proposal 1 offers the cleanest theoretical starting point and is particularly suitable for channel-adaptive conditional inference.

Proposal 3 offers the most visually intuitive demonstration, but faces the greatest risk of being fully explained by classical estimation.

All three should be screened before substantial neural training. The combined proposed fail-fast budget is **40 CPU-minutes**, excluding dataset acquisition and preprocessing beyond the specified cached inputs.