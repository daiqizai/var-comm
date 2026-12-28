# Round 14 · Panel D — Layer 2

## Executive verdict

I ran development experiments on all three proposals using locally available real datasets and PyTorch models. The results materially change which direction I would advance.

| Proposal | Transferred mechanism | AI decision that changes | Development evidence | Verdict |
|---|---|---|---|---|
| **D1** | Speculative execution | Which visual region receives expensive feature extraction | Physical saturation verified, but a dual-resolution baseline wins | **KILL current implementation** |
| **D2** | Optimal stopping and learning to defer | Whether to expend scarce review capacity immediately | 34–46% first-action reversal, with sensitivity to classifier and calibration | **Advance first** |
| **D3** | Rate-constrained predictive control | Whether to commit directionally or remain neutral | 14.7–18.3% action reversal, positive cost reduction on four development subjects | **Advance second** |

The important distinction is between **a measurable change in decisions** and **a measurable improvement in decision quality**. D1 demonstrates why both are necessary.

### Experimental status

- The available runtime had PyTorch `2.11.0+cu128` and torchvision `0.26.0+cu128`, together with a CPU-accessible Xeon Platinum 8350C.
- The GPU driver was unavailable. All measurements below used the CPU execution route, with one pinned CPU core and one PyTorch thread.
- COCO 2017, CLINC150 and UCI-HAR were available locally.
- The measurements are development pilots. The proposed confirmation thresholds below are prospective. I did not evaluate the designated confirmation test labels.

---

# Shared experimental contract

All proposals use **paired, exactly balanced channel experiments**.

For D1 and D3, define \(H\in\{0,1\}\) as an observed previous delivery outcome and \(S\in\{0,1\}\) as the relevant future delivery outcome.

| Joint probability | Persistent | Independent | Alternating |
|---|---:|---:|---:|
| \(P(H=0,S=0)\) | .45 | .25 | .05 |
| \(P(H=0,S=1)\) | .05 | .25 | .45 |
| \(P(H=1,S=0)\) | .05 | .25 | .45 |
| \(P(H=1,S=1)\) | .45 | .25 | .05 |

Every column has

\[
P(H=1)=P(S=1)=0.5.
\]

The confirmation experiment evaluates every held-out input under all four joint outcomes and applies the exact rational weights above. This removes Monte Carlo imbalance and accidental correlation between image difficulty and packet delivery.

The causal predictor is simply

\[
q_h=P(S=1\mid H=h).
\]

It uses **zero pilots and zero additional feedback bits**. Every baseline receives the same causal packet observations unless it is deliberately designated history-blind.

D2 uses an even stricter construction in which all pairwise delivery statistics are identical.

---

# D1 — Hard-deadline speculative visual-backbone reversal

**Transfer source:** speculative execution, computational resource allocation and active visual recognition.

## 1. Three-minute question and causal contract

> When a remote observation may duplicate one locally available visual region, should the receiver spend its only expensive backbone execution on that region or on a complementary region?

### Real task

Use [COCO 2017](https://cocodataset.org/) images containing two non-overlapping annotated objects.

The receiver must classify both objects into their respective COCO categories.

- \(X_A\) is the local grayscale crop of the priority object.
- \(X_B\) is the local grayscale crop of a secondary object.
- \(Z_A\) is a remote RGB-derived feature vector covering object A exclusively.
- The remote sensor has no observation of B.

The crop coordinates are supplied to every method. This is a recognition experiment with known regions, so localization quality cannot masquerade as a channel-adaptation gain.

### Exact timing

| Time | Observation or action |
|---|---|
| \(-16.667\) ms | Receiver observes delivery outcome \(H\) of the preceding scheduled packet. |
| \(0\) ms | Receiver obtains both local 224×224 grayscale crops. |
| \(0\)–\(12\) ms | Receiver routes and executes expensive local feature extraction. |
| \(12\) ms | Remote feature \(Z_A\) arrives or its erasure becomes observable. |
| \(12\)–\(16.667\) ms | Receiver performs fusion, fallback inference and classification. |
| \(16.667\) ms | Both classifications must be committed. |

The deadline is a 60 Hz application contract.

The remote packet contains 1,024 quantized feature values and one FP32 scale, totaling **1,028 bytes**. Its delivery probability is exactly one half under every channel condition.

### Changed AI decision

The receiver chooses between

\[
a=A:\text{ prioritize local object A},
\qquad
a=B:\text{ prioritize local object B}.
\]

If remote delivery is likely, B becomes attractive because the receiver expects complementary information about A.

### Exact cost

\[
L=
\mathbf1[\hat y_A\ne y_A]
+0.7\mathbf1[\hat y_B\ne y_B].
\]

A missed deadline costs \(1.7\).

All reported timed comparisons charge this penalty.

---

## 2. Physical saturation — actually measured

I used the pretrained torchvision AlexNet convolutional backbone, adaptive 2×2 pooling, and trained classification heads.

The fast buffered competitor uses the first two convolutional stages at approximately 75×75 input resolution, followed by a separately trained fusion head.

The following measurements come from real COCO inputs.

| Operation | Minimum | Median | 95th percentile |
|---|---:|---:|---:|
| Full A backbone | 9.81 ms | 10.26 ms | 16.35 ms |
| Full B backbone | 9.63 ms | 10.00 ms | 16.43 ms |
| Two sequential full backbones | 19.27 ms | 20.13 ms | 23.83 ms |
| Two full crops in one batch | 17.92 ms | 18.66 ms | 21.49 ms |
| Lightweight buffered inference, separate timing run | 1.06 ms | 1.14 ms | 1.84 ms |

Using the faster observed full-backbone minimum,

\[
2C_{\min}=2(9.63)=19.26\text{ ms}
>12\text{ ms}.
\]

Also,

\[
t_2+C_{\min}=12+9.63
=21.63\text{ ms}
>16.667\text{ ms}.
\]

Even the fastest measured packed dual execution exceeded the entire deadline.

The buffered competitor has

\[
C_{\text{fast},95}=1.84\text{ ms}
<16.667-12=4.667\text{ ms}.
\]

**The physical timing objection is resolved for this measured CPU configuration.** This establishes feasibility for the tested implementations, without asserting a hardware-independent lower bound.

An important additional observation is that CPU scheduling jitter was substantial. One preliminary speculative run missed 37 of 320 deadlines. The subsequent trained-router comparison missed one. Confirmation must retain timed execution and charge every miss.

---

## 3. Exact decision mathematics

Let \(r_{as}(x)\) denote conditional expected deadline-inclusive cost for action \(a\), given local observations \(x\) and eventual packet outcome \(s\).

Define the specialist advantages

\[
d_0(x)=r_{B0}(x)-r_{A0}(x),
\]

\[
d_1(x)=r_{A1}(x)-r_{B1}(x).
\]

An informative crossover requires both quantities to be positive.

The exact one-step Bellman decision is

\[
a^*(x,h)=
\arg\min_a\left[
(1-q_h)r_{a0}(x)+q_hr_{a1}(x)
\right].
\]

The reversal threshold is

\[
q^*(x)=\frac{d_0(x)}{d_0(x)+d_1(x)}.
\]

For the persistent channel, the decision reverses whenever

\[
0.1<q^*(x)<0.9.
\]

The scientific question is whether expensive neural representations exhibit enough complementary specialization to improve the best feasible computation strategy. Bellman optimality itself is already established.

---

## 4. H1 versus H2 and single-variable intervention

**H1 — Representation complementarity.** Expensive processing of the secondary crop provides additional information when the remote priority crop arrives. The best resolution allocation consequently depends on channel persistence.

**H2 — Universal representation sufficiency.** A single universal network, or two cheaper local encoders, extracts enough information from both objects to eliminate the value of speculation.

**Discriminating intervention:** change only

\[
P(S=H)\in\{0.9,0.5,0.1\}.
\]

Keep the images, remote feature contents, marginal arrival probability, backbone weights, execution hardware and deadlines fixed.

The adaptive advantage should disappear under independence and recover under alternating outages when the routing direction is reversed.

---

## 5. Deadliest baselines and actual pilot results

I tested 600 training images and 320 separate development images from COCO train2017.

The universal comparator receives both local regions as a single mosaic, uses the same pretrained backbone, is trained under both remote availability conditions, and uses temperature-2 distillation from the two specialized teachers. Its two availability-conditioned heads match the specialist head parameter budget.

The input-conditioned router uses local thumbnail features to estimate conditional specialist losses.

| Method | Deadline-inclusive cost ↓ | Deadline misses / 320 |
|---|---:|---:|
| History-adaptive specialist | 1.0025 | 1 |
| Input-conditioned history-blind router | 1.0056 | 1 |
| Distilled universal mosaic | 1.0609 | 5 |
| Fast buffered receiver | 1.1713 | 1 |
| **Two 144×144 local encoders** | **0.9116** | 2 |
| Two sequential 224×224 encoders | 1.7000 | 320 |
| Packed 224×224 pair | 1.7000 | 320 |

I then tested a stronger redesign in which the receiver allocates 224×224 to one object and 96×96 to the other, reversing that allocation using the channel forecast.

| Hardened method | Deadline-inclusive cost ↓ |
|---|---:|
| Adaptive 224+96 allocation | 0.9688 |
| History-blind 224+96 allocation | 0.9753 |
| Distilled universal dual-view model | 0.9741 |
| **Symmetric 144+144 allocation** | **0.8769** |

The adaptive policy changed its allocation on approximately 19.7% of development inputs in this second implementation. It still lost decisively to symmetric processing.

### KILL criteria

Kill the representation-reversal claim if any of the following occurs.

1. A measured serial, packed or partially shared full-backbone implementation fits the deadline.
2. A lighter dual-resolution model matches or beats the adaptive method.
3. The benefit against the best history-blind router is below 0.01 expected cost.
4. The benefit disappears after charging realistic deadline misses.
5. A compute-matched universal dropout-and-distillation model closes the gap.

**Criteria 2 and 3 are already triggered.**

### 6. Exact confirmation plan

| CPU stage | Budget |
|---|---:|
| Select 1,800 training, 600 calibration and 600 test image pairs | 1 min |
| Cache pretrained multiresolution representations | 8 min |
| Train specialist, universal and distilled heads | 3 min |
| Train out-of-fold conditional risk routers | 2 min |
| Replay timed comparisons and resolution competitors | 7 min |
| Paired image bootstrap and audit | 2 min |
| **Total** | **23 CPU-min** |

Independent unit is the original COCO image.

**Panel recommendation:** retain D1 as a negative-control experiment demonstrating that genuine physical saturation alone is insufficient. I would discontinue the current architecture.

---

# D2 — Correlation-aware reservation of scarce AI review capacity

**Transfer source:** optimal stopping, stochastic resource allocation and [learning to defer](https://proceedings.neurips.cc/paper/2018/file/09d37c08f7b129e96277388757530c72-Paper.pdf).

## 1. Three-minute question and causal contract

> Should an AI system defer an ambiguous request now when the exact marginal reliability of every future request is unchanged, but future information failures may occur together or separately?

This mechanism exploits the distribution of **future competing demands for a shared resource**.

### Real task

Use [CLINC150](https://github.com/clinc/oos-eval), a real intent-classification dataset with 150 in-scope intents.

Three independent requests A, B and C require classification. A single specialist review service is initially available.

| Time | Receiver observation and mandatory action |
|---|---|
| \(-1\) s | Delivery outcome \(H\) from a previous scheduled request. |
| \(0\) s | First four normalized words of A. |
| \(0.1\) s | Commit A's automatic classification or dispatch it for review. |
| \(1\) s | First two words of B. |
| \(1.05\) s | B's remaining text arrives or is erased. |
| \(1.1\) s | Commit or dispatch B. |
| \(2\) s | First two words of C. |
| \(2.05\) s | C's remaining text arrives or is erased. |
| \(2.1\) s | Commit or dispatch C. |

A dispatched request occupies the review service for four seconds. Consequently, any dispatch during this episode prevents another dispatch before the final decision.

This is an explicit simulated service contract. The experiment does not assume that the neural classifier is computationally incapable of waiting.

The full text fits a padded 160-byte packet. I verified that the longest original CLINC150 training utterance occupies 136 bytes.

### Decision and cost

Each request receives one of 151 actions, consisting of 150 intent labels and a review action.

\[
L_i=
\begin{cases}
0 & \text{correct automatic classification},\\
1 & \text{incorrect automatic classification},\\
0.10 & \text{review},\\
1 & \text{missed dispatch deadline}.
\end{cases}
\]

Total episode cost is \(\sum_iL_i\).

The idealized review service is assumed correct, with its service cost explicitly charged. Confirmation should additionally test imperfect review.

---

## 2. A channel intervention invisible to all pairwise statistics

Let \(U,H\) be independent fair bits.

Under channel law \(+\),

\[
S_B=U,\qquad
S_C=
\begin{cases}
U&H=1,\\
1-U&H=0.
\end{cases}
\]

Under channel law \(-\), exchange the two conditions on \(H\).

| Observable statistic | Law \(+\) | Law \(-\) |
|---|---:|---:|
| \(P(H=1)\) | .5 | .5 |
| \(P(S_B=1)\) | .5 | .5 |
| \(P(S_C=1)\) | .5 | .5 |
| \(P(S_B=S_C)\) | .5 | .5 |
| Correlation of any pair | 0 | 0 |
| Expected delivered future bytes | 160 | 160 |

The only difference is the three-variable dependence.

Under \(H=1\), law \(+\) produces either two successful deliveries or two failures. Law \(-\) produces exactly one failure.

Therefore, at the first decision,

\[
P(S_B=1\mid H)=P(S_C=1\mid H)=0.5
\]

in both laws.

Even a perfectly calibrated marginal delivery predictor cannot distinguish their reservation values.

This is the main scientific novelty of D2.

---

## 3. Exact Bellman mathematics

Let \(e_i\) be calibrated conditional classification error, and define the immediate value of review

\[
D_i=e_i-0.10.
\]

With one review remaining, let

\[
m_s=\mathbb E[(D_C)_+\mid S_C=s].
\]

At B, after observing \(S_B\), the exact decision is to review if

\[
D_B\geq m_{S_C},
\]

because \(H\), the channel law and \(S_B\) determine C's delivery outcome in this construction.

Define

\[
M_{ij}=\mathbb E[\max(D_B^{(i)},m_j)].
\]

Then the opportunity cost of reviewing A immediately is

\[
V_{\rm same}=\frac{M_{00}+M_{11}}2,
\]

\[
V_{\rm opposite}=\frac{M_{01}+M_{10}}2.
\]

The first decision becomes

\[
\text{Review A}\iff D_A\geq V(H).
\]

When missing text increases review value in the sense of stochastic dominance,

\[
V_{\rm opposite}\geq V_{\rm same}.
\]

This is a consequence of diminishing returns from multiple simultaneous high-value review opportunities.

The reversal interval is

\[
\boxed{V_{\rm same}<D_A<V_{\rm opposite}}.
\]

The receiver should spend its review capacity immediately when the future failures cluster, and reserve it when at least one future failure is assured.

### Development measurements

I fitted a TF-IDF prototype intent classifier, calibrated its error probabilities on 1,500 development utterances, and evaluated on another 1,500.

| Quantity | Measured |
|---|---:|
| Two-word classification error | 78.67% |
| Four-word classification error | 56.87% |
| Full-text classification error | 19.07% |
| \(V_{\rm same}\) | 0.4462 |
| \(V_{\rm opposite}\) | 0.6943 |
| **First-decision reversal rate** | **46.0%** |

For example, an ambiguous request with estimated error 0.65 has review value 0.55. It should be reviewed under the first condition and automatically classified under the second.

A lightweight buffered full-text inference path measured approximately 0.103 ms at the 99th percentile, well inside the 50 ms post-arrival interval.

---

## 4. H1 versus H2 and single-variable intervention

**H1 — Shared-resource opportunity cost.** Higher-order channel dependence changes the value of retaining review capacity, even when all marginal and pairwise delivery statistics coincide.

**H2 — Calibration or classifier artifact.** A sufficiently strong universal classifier removes the uncertainty interval in which resource reservation would change.

**Discriminating intervention:** invert only the XOR relation between \(H,S_B,S_C\). Keep all utterances, classifier outputs, resource availability, dispatch timestamps and delivery marginals fixed.

### Prospective confirmation predictions

- First-action reversal rate above 25%.
- \(V_{\rm opposite}-V_{\rm same}>0.10\).
- At least 0.01 reduction in expected episode cost against a history-blind policy that regains channel history immediately after deciding A.
- Reversal disappears when the specialist service time is reduced below the inter-request interval.

The last prediction isolates the shared-resource mechanism.

---

## 5. Killer baselines and pilot results

| Policy | Prototype classifier episode cost ↓ |
|---|---:|
| Greedy review whenever beneficial | 1.0057 |
| Exact history-blind DP | 0.9405 |
| History-blind only at A, full information subsequently | 0.9278 |
| **Joint-history Bellman DP** | **0.9064** |

I also trained two neural availability specialists and a universal neural classifier with modality dropout and distillation from the corresponding teachers.

The universal model reduced full-text classification error to approximately 15.3%. First-action reversal remained approximately 34%.

The stronger classifier also exposed a weakness.

| Universal neural comparison | Estimated saving |
|---|---:|
| Against completely history-blind DP, one pairing | 0.0093 |
| Against history revealed immediately after A, one pairing | −0.0011 |
| Against the latter baseline, averaging over rotated request distributions | 0.0097 |

The direction is promising, but the cost advantage is sensitive to episode construction. The stronger first-decision-only comparison remains unresolved.

### Mandatory baselines

1. Calibrated confidence and selective-classification thresholds.
2. Perfect causal Bayesian inference of the joint channel law, using previous payload outcomes.
3. History-blind DP with the entire neural confidence vector.
4. History revealed immediately after A.
5. Universal text classifier with missing-suffix augmentation and specialist distillation.
6. Exact Bellman DP under the complete joint distribution.
7. A noncausal future-outcome oracle as an upper bound.

For coding fairness, each text suffix becomes available only at its own request time. Each independently generated suffix has one atomic delivery opportunity before its decision deadline. Cross-request parity cannot repair an earlier deadline using a future request.

### KILL criteria

- Less than 0.01 cost improvement against the first-decision-only blind comparator.
- A confidence interval covering zero after aggregating over independently sampled request triples.
- The effect vanishes with the strongest universal classifier.
- The effect remains after removing competition for review capacity, indicating an implementation confound.
- An equally informed causal DP provides the same result as the proposed policy, if the claimed contribution is algorithmic superiority. The contribution here is the higher-order channel mechanism.

### 6. Exact execution plan

CLINC150 provides 15,000 original in-scope training examples, 3,000 validation examples and 4,500 original in-scope test examples. Use normalized-text deduplication across splits.

| CPU stage | Budget |
|---|---:|
| Normalization, deduplication and sparse features | 2 min |
| Prototype and specialist classifiers | 3 min |
| Universal dropout and distillation model | 5 min |
| Calibration and conditional loss distributions | 3 min |
| Exact Bellman enumeration and baseline policies | 2 min |
| Pairing sensitivity and clustered bootstrap | 4 min |
| **Total** | **19 CPU-min** |

Independent unit is a disjoint triple of utterances. If multiple permutations are evaluated, bootstrap the original utterances or disjoint triples rather than treating permutations as independent.

**Panel recommendation:** advance D2. Its strongest feature is exact invariance of every marginal and pairwise channel statistic.

---

# D3 — Channel-delay-aware reversible actuation in neural activity recognition

**Transfer source:** [rate-constrained model predictive control](https://www2.imm.dtu.dk/pubdb/edoc/imm5313.pdf#page=30).

## 1. Three-minute question and causal contract

> If an AI controller will eventually receive exactly the same sensor information, should it commit to a predicted direction now or remain neutral so that it can respond immediately when the information arrives?

The mechanism is the irreversible consequence of the current AI decision on the next feasible action set.

### Real task

Use [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

The dataset contains smartphone inertial measurements from 30 participants at 50 Hz. Use the upstairs and downstairs activities, with the original 128-sample windows.

The task is a simulated direction-dependent assist-mode controller driven by real neural activity recognition.

- Receiver obtains one local gyroscope axis.
- Remote sensor supplies three-axis acceleration.
- The neural model estimates upstairs versus downstairs probabilities.
- A simulated actuator has three modes, \(-1,0,+1\).

This is a replay experiment with an explicit actuator model. It is not a physical assistive-device validation.

### Exact timing

| Time | Event |
|---|---|
| \(-60\) ms | Receiver knows the previous packet's delay class \(H\). |
| \(0\) ms | Completed local gyroscope window becomes available. The remote acceleration window is released. |
| \(5\) ms | Commit \(a_0\). |
| \(20\) ms | Acceleration packet arrives if early. |
| \(25\) ms | Commit \(a_1\). Absence of an early packet reveals late delivery. |
| \(40\) ms | Late acceleration packet arrives. |
| \(45\) ms | Commit \(a_2\). |

The remote packet contains

\[
128\times3\times16=6,144\text{ bits}.
\]

Use fixed-point quantization in confirmation.

Both channel conditions deliver **100% of packets**, exactly 768 bytes per episode, with identical delay histograms.

Only the temporal predictability of early versus late delivery changes.

### Action constraints

\[
a_t\in\{-1,0,+1\},\quad a_{-1}=0,
\]

\[
|a_t-a_{t-1}|\leq1.
\]

An actuator committed to \(+1\) must pass through zero before entering \(-1\), and vice versa.

### Exact cost

For true activity direction \(Y\in\{-1,+1\}\),

\[
\ell(a,Y)=
\begin{cases}
0&a=Y,\\
0.35&a=0,\\
1&a=-Y.
\end{cases}
\]

The episode loss is

\[
L=0.2\ell(a_0,Y)+\ell(a_1,Y)+\ell(a_2,Y).
\]

A missed command deadline incurs the maximum directional error for that stage, and the previous actuator mode is retained.

---

## 2. Exact mathematics and a numerical reversal

Let

\[
p=P(Y=+1\mid X_{\text{gyro}}),
\]

and let \(r\) be the posterior after receiving acceleration.

The conditional action-cost vector is

\[
c(p)=(p,\;0.35,\;1-p).
\]

Define the rate-constrained Bellman operator

\[
[\mathcal Bv](a)=
\min_{b:\,|b-a|\leq1}v(b).
\]

The final-step value is

\[
V_2(a,r)=[\mathcal Bc(r)](a).
\]

If acceleration arrives early,

\[
V_E(a,p)=
\mathbb E_{r\mid p}
\left[
\mathcal B\big(c(r)+V_2(\cdot,r)\big)(a)
\right].
\]

If acceleration arrives late,

\[
V_L(a,p)=
\mathcal B\left(
c(p)+\mathbb E_{r\mid p}V_2(\cdot,r)
\right)(a).
\]

The initial decision is exactly

\[
a_0^*=
\arg\min_a
\left\{
0.2c_a(p)+q_hV_E(a,p)+(1-q_h)V_L(a,p)
\right\}.
\]

Here \(q_h\) is the causal probability of early arrival.

### Worked example

Suppose the gyroscope posterior is \(p=0.2\), and the forthcoming acceleration observation resolves direction perfectly.

The difference between committing to \(-1\) and remaining neutral is

\[
Q(-1)-Q(0)=-0.03+0.07q_h.
\]

Thus the reversal threshold is

\[
q^*=\frac{3}{7}\approx0.429.
\]

| Early-arrival forecast | Optimal first command |
|---|---|
| \(q_h=0.1\) | Commit to \(-1\) |
| \(q_h=0.5\) | Remain neutral |
| \(q_h=0.9\) | Remain neutral |

The receiver preserves the ability to act on an informative observation expected soon.

Every channel delivers the same ultimate information.

---

## 3. H1 versus H2

**H1 — Value of reversibility.** Predictable observation delay changes the value of retaining access to both future directional actions.

**H2 — Confidence-only explanation.** A calibrated universal neural classifier and a fixed uncertainty threshold can reproduce the policy without delivery history.

The decisive distinction is whether the same posterior \(p\) leads to different first actions under different causal delay predictions.

---

## 4. Single-variable discriminating intervention

Change only

\[
P(S=H)\colon 0.9\rightarrow0.1,
\]

where \(S=1\) means arrival at 20 ms.

Keep fixed:

- The exact gyroscope and acceleration windows.
- The complete neural posterior vectors.
- Every packet payload and delivery count.
- The marginal proportion of early arrivals.
- The actuator dynamics and stage costs.

As a separate mechanism ablation, remove the rate constraint by permitting direct transitions between \(-1\) and \(+1\).

With that constraint removed,

\[
a_0^*=\arg\min_a c_a(p),
\]

independently of the arrival probability.

This is an unusually strong falsification test because the causal mechanism has an exact mathematical null prediction.

---

## 5. Real neural pilot and killer baselines

I used the first 13 training subjects for neural fitting, four additional training subjects for calibration, and four further training subjects for development evaluation.

The pipeline extracts per-axis statistics and 24 FFT magnitudes, followed by real PyTorch MLP classifiers.

The universal network receives zero-filled missing acceleration features and an availability indicator. It is trained with modality dropout and distillation from the local and fused teachers.

| Measurement | Separate teachers | Distilled universal |
|---|---:|---:|
| Local-only classification accuracy | 78.37% | 79.09% |
| Fused classification accuracy | 98.80% | 96.39% |
| Neutral action under likely early arrival | 37.50% | 35.82% |
| Neutral action under likely late arrival | 19.23% | 21.15% |
| **Initial-action reversal** | **18.27%** | **14.66%** |
| Cost saving against \(q=0.5\) DP | 0.00576 | 0.00209 |

The measured universal buffered inference path, including feature extraction and constrained action selection, had:

- Median latency of **0.186 ms**.
- 99th-percentile latency of **0.230 ms**.
- Maximum observed latency of **1.599 ms** across 1,000 timed trials.

It comfortably fits the 5 ms observation-to-command interval.

This proposal therefore has no dependence on an artificially slow receiver.

### Subject-level evidence

| Development subject | Teacher-policy saving | Universal-policy saving |
|---|---:|---:|
| 27 | 0.00295 | 0.00482 |
| 28 | 0.00387 | 0.00072 |
| 29 | 0.00590 | 0.00211 |
| 30 | 0.00921 | 0.00108 |

All four development subjects show a positive estimated advantage in the universal-model experiment. The absolute benefit is small, and four subjects are insufficient for confirmation.

### Mandatory baselines

1. Myopic minimum-risk action.
2. Tuned confidence-based neutral zone.
3. History-blind finite-horizon DP with full local neural posterior.
4. Causal Bayesian delay prediction using every previously observed delivery outcome.
5. Distilled universal modality-dropout model coupled to each controller.
6. Learned history-blind policy network with local features and actuator state.
7. Exact finite-horizon Bellman DP with known transition law.
8. Noncausal early/late arrival oracle.
9. Unconstrained direct-reversal actuator ablation.

GF(256) parity cannot make the atomic acceleration packet arrive before its assigned service time. To guard against an encoding artifact, confirmation should also allow an equally sized causal progressive representation whenever subpacket delivery is permitted. If progressive delivery removes the benefit, restrict the finding explicitly to atomic-delay channels.

### Prospective predictions and KILL criteria

Require all of the following on the nine untouched test subjects.

- Initial-action reversal above 10%.
- Mean universal-controller improvement above 0.002 expected cost.
- Positive improvement on at least eight of nine subjects.
- Positive paired subject-level uncertainty assessment.
- Reversal below 1% after removing the actuator rate constraint.
- Improvement survives stronger confidence calibration and a tuned history-blind abstention policy.

The observed development gains are close to the proposed minimum effect size. D3 remains higher-risk than D2.

---

## 6. Exact execution plan

The local dataset contains 2,059 upstairs/downstairs training windows and 891 such test windows belonging to nine independent test participants.

| CPU stage | Budget |
|---|---:|
| Load inertial signals and construct subject splits | 1 min |
| Quantization and spectral features | 1 min |
| Train local and fused neural teachers | 2 min |
| Train three universal-model seeds | 4 min |
| Calibrate posteriors and estimate transition distributions | 2 min |
| Exact DP and competing policies | 2 min |
| Timed replay and actuator ablation | 2 min |
| Subject-level uncertainty and sensitivity analysis | 3 min |
| **Total** | **17 CPU-min** |

The independent unit is the participant. Overlapping activity windows never receive independent statistical weight.

---

# Final Panel D ranking

| Criterion | D1 | D2 | D3 |
|---|---|---|---|
| Identical average channel service | Yes | Yes | Yes |
| Actual physical timing measured | Yes | Yes | Yes |
| Zero-pilot causal forecast | Yes | Yes | Yes |
| Genuine multi-step state coupling | No | Yes | Yes |
| Universal distillation tested | Yes | Yes | Yes |
| Stronger alternative discovered | Dual-resolution execution | First-decision-only information comparator | Universal model reduces gain |
| Development reversal evidenced | Yes | Yes | Yes |
| Development cost advantage robust enough to claim | No | Unresolved | Unresolved |
| Priority | 3 | **1** | **2** |

## Recommended Round 15 question

**Can higher-order channel dependence alter the optimal allocation of scarce AI decision resources when every first-order and pairwise reliability statistic is held exactly constant?**

D2 provides the cleanest route to this question. It survives the objection that an improved marginal CSI estimator explains the result, has a genuine coupled resource state, admits exact Bellman analysis, and can be tested using inexpensive real intent-classification pipelines.

D3 is the strongest complementary direction because all packets eventually arrive and the total delivered information is identical. Its mechanism can be switched off through one precisely defined actuator-dynamics intervention.

D1 should remain the hostile-audit benchmark. Its failure establishes a useful scientific lesson for the next round: **a physically binding compute deadline does not guarantee that channel-dependent neural specialization has value.**