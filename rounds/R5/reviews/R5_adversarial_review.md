# Round 5 — Blind Adversarial Review

## 1. Final selection

**Advance two candidates. Leave the other two available slots empty.**

| Rank | Candidate | Clarity /10 | Baseline resistance /10 | Cheap falsification /10 | PhD depth & fit /10 | Total /40 | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | **Blind-1** | 9 | 9 | 8 | 9 | **35** | **ADVANCE** |
| 2 | **Blind-5** | 9 | 9 | 7 | 9 | **34** | **ADVANCE** |
| 3 | Blind-6 | 8 | 5 | 6 | 9 | **28** | DEFER |
| 4 | Blind-3 | 9 | 3 | 10 | 6 | **28** | DEFER |
| 5 | Blind-4 | 9 | 3 | 8 | 6 | **26** | KILL |
| 6 | Blind-2 | 10 | 2 | 9 | 4 | **25** | KILL |
| 7 | Blind-7 | 8 | 1 | 9 | 4 | **22** | KILL |

The decisive distinction is whether the proposed phenomenon survives an intelligent conventional encoder with the same information and resource budget.

- **Blind-1 and Blind-5** have defensible separations against extraordinarily powerful competing encoder classes. Both still face substantial deployment and novelty risks.
- **Blind-6** has an interesting causal question but no demonstrated operational consequence.
- **Blind-3** has a reproducible mathematical phenomenon. I found a simple causal code that beats both proposed channel-specific optima once the transmission rule is allowed to change.
- **Blind-2, Blind-4, and Blind-7** have compelling demonstrations whose central effects are largely explained by established decision, quantization, or reservation mechanisms.

I independently recomputed the finite-block calculation for Blind-1, exhaustively enumerated Blind-2, Blind-3 and Blind-4, and checked Blind-5's counting argument. The numerical results below distinguish those completed checks from proposed experiments. I did not run the public-data or GPU experiments.

---

## 2. Common adversarial evaluation contract

Every candidate faces these requirements.

| Resource | Mandatory accounting |
|---|---|
| Communication | All forward and reverse bits, headers, mode flags, acknowledgements, masks, codebook indices and synchronization |
| Energy | Equal energy budget, including feedback reception and transmission. Report pulse counts separately for event-triggered schemes |
| Channel knowledge | Give competitors the true channel law and every causally available observation, including free protocol metadata |
| Confidence | Use calibrated continuous scores and Bayes-optimal decoding wherever feasible |
| Latency | Equal deadlines, including feedback round trips, buffering and decoding |
| Compute | Equal hardware, optimized batching and parallel execution where applicable |
| Statistical evidence | Freeze hyperparameters before evaluation. Split by independent source units and use paired cluster bootstrap confidence intervals |
| Training | No expensive neural training until a cheap experiment establishes the underlying effect |

For empirical gates, I would use 95% confidence intervals clustered by independent images, patients, documents or scenarios. The thresholds below are **proposed research investment criteria**, rather than claims about existing experimental results.

---

# 3. Individual hostile reviews

## Blind-1 — Channel-conditioned context retrieval

### Verdict: ADVANCE — 35/40

**Strongest candidate in this round.**

### Three-minute explanation

Four cameras observe four regions. Two camera feeds survive. A historical archive can afford to transmit only half the historical scene.

If changes are predictable, compressed historical information can cover every possible surviving pair. If changes are unpredictable, the archive must know which regions matter. A single feedback bit can then become extremely valuable.

The interesting question is whether source predictability determines when communication should switch from universal coding to selective retrieval.

### Mundane explanation

This is recognizable as **decoder-side information combined with demand-dependent source coding**.

The archive receives information about which historical descriptions are required. Naturally, a demand-aware encoder can outperform an uninformed encoder.

The more relevant prior art extends beyond CST. It includes [generalized complementary delivery](https://arxiv.org/abs/0710.4987), [multiterminal source coding with complementary delivery](https://arxiv.org/abs/0804.1602) and [sequential coding for computing](https://arxiv.org/abs/1504.00553).

[CST](https://arxiv.org/abs/2608.22115) establishes a contemporary learned retrieval comparison, but beating CST would be insufficient evidence for a new information-theoretic result.

### Independent mathematical check

Assume the archive has 128 forward bits in the adaptive protocol and the blind competitor receives 129 reliable forward bits.

At \(r=0.9\), demand probabilities are

\[
(0.45,0.45,0.05,0.05).
\]

The adaptive archive specializes to the two row demands. Its guaranteed success probability is

\[
0.9(1-0.03)=0.873.
\]

Now grant the blind decoder all four current camera views.

If one archive output permits correct reconstruction under two distinct demands, it permits reconstruction of at least three historical regions. That entails identifying at least 192 independent Bernoulli change bits.

The maximal probability mass covered by \(2^{129}\) guesses of those 192 bits is obtained by taking the lowest Hamming-weight patterns first.

My exact calculation gives

\[
S(192,129,0.3)=0.000171811253.
\]

A weighted pairwise-intersection argument consequently gives

\[
P_{\rm blind}
\leq 0.45+0.70S
=0.450120268.
\]

| Protocol | Exact recovery |
|---|---:|
| Any blind encoder under this information structure | ≤45.0121% |
| Simple one-bit specialization | ≥87.3000% |
| Certified separation | **≥42.2879 pp** |

The supplied 45.11% bound is conservative. The separation survives my check.

### What I reject in the current interpretation

**First, the entropy boundaries are asymptotic.**

The values \(1/2\) and \(2/3\) follow from fitting four or three conditionally compressed regions into a two-region budget:

\[
4nh\leq2n,\qquad 3nh\leq2n.
\]

At \(n=64\), finite-block effects are substantial.

| Change probability | \(H_2(p)\) | Maximum mass of 192-bit source covered by 129 bits |
|---:|---:|---:|
| 0.10 | 0.469 | 99.985% |
| 0.15 | 0.610 | 91.596% |
| 0.18 | 0.680 | 59.463% |
| 0.20 | 0.722 | 32.108% |
| 0.30 | 0.881 | 0.0172% |

Do not draw sharp finite-block phase transitions at the asymptotic boundaries.

**Second, universal coding can tie in the low-entropy regime.** An adaptive protocol that is allowed to ignore feedback need never perform worse unless feedback expenditure is compulsory.

**Third, orientation reversal is partly a symmetry argument.** Exchanging rows and columns in an exchangeable source exchanges the optimal action automatically. The stronger result would establish a nontrivial interaction between asymmetric source correlations and channel geometry.

### Single deadliest baseline

**A demand-blind, globally optimized joint archive encoder with decoder-side information.**

Give it:

- 129 reliable forward bits.
- All current camera views at the decoder.
- Exact source and erasure distributions.
- Arbitrary joint coding across regions.
- Optimized unequal syndrome allocation, including non-systematic cross-region parity.
- Every erasure indicator already available through existing protocol metadata.

The last point is potentially fatal. If the archive can observe which camera packets arrived through existing network state, the supposedly valuable feedback information may already be free.

### Cheapest decisive falsification

Use [LEVIR-CD](https://justchenhao.github.io/LEVIR/), which provides 637 annotated bitemporal image pairs and binary building-change labels for academic use.

CPU experiment:

1. Divide each image pair into four spatial regions.
2. Construct fixed binary descriptors independently from the historical and current images.
3. Calculate their observed differences.
4. Estimate conditional compressibility using held-out coding lengths.
5. Compare optimized blind syndromes against one-bit demand-conditioned retrieval.
6. Sweep equal-marginal row/column erasure laws.
7. Repeat after spatial shuffling and after preserving spatial correlations.

**Important:** Directly treating annotated change masks as independent BSC noise would manufacture the desired source model. The actual historical and current descriptors must be constructed separately.

### Quantitative prediction and mandatory gates

| Gate | PASS | KILL |
|---|---|---|
| Analytical | Reproduce the finite-block bound and establish achievable and converse descriptions for all three asymptotic regimes | Only a single isolated numerical separation survives |
| Real-data advantage | ≥10 pp exact-recovery improvement, with lower 95% bound ≥5 pp | Any required comparison fails |
| Entropy interaction | High-complexity advantage exceeds low-complexity advantage by ≥8 pp | Gain is essentially constant across source complexity |
| Geometry | Opposite specialization policies each outperform the wrong orientation by ≥8 pp on the corresponding asymmetric channel | Effect disappears outside the symmetric synthetic model |
| Practicality | Advantage survives causally available metadata and charged feedback latency | Existing metadata eliminates the advantage |

**Non-negotiable:** Pass every gate before training a learned retrieval system.

### Remaining PhD opportunity

Develop finite-block demand-adaptive distributed coding for correlated, spatially heterogeneous sources, including partial feedback, imperfect demand inference and learned discrete semantic representations.

That is potentially substantial research. Merely sending the two requested regions is insufficient.

---

## Blind-2 — The price of one plausible world

### Verdict: KILL — 25/40

### Three-minute explanation

Three uncertain pairwise comparisons can individually favor \(A>B\), \(B>C\), and \(C>A\). A valid chart cannot satisfy all three. Enforcing global consistency therefore costs factual accuracy.

Clear, elegant, and mathematically correct.

### Mundane explanation

This is the Condorcet paradox under a posterior distribution, followed by Kemeny-optimal aggregation.

The [median rule in judgment aggregation](https://link.springer.com/article/10.1007/s00199-021-01348-7) already addresses logically consistent decisions minimizing aggregate disagreement.

The communication system creates the posterior. The contradiction itself comes from a familiar decision-theoretic mechanism.

### Independent exhaustive check

I enumerated every nontrivial binary partition of the six rankings, modulo exchanging the two output labels.

| One-bit partition, first cell shown | Independent accuracy | Best valid accuracy | Consistency cost |
|---|---:|---:|---:|
| `{ABC,BCA,CAB}` | 66.67% | 55.56% | 11.11 pp |
| `{ABC,ACB,BCA}` | 66.67% | 66.67% | 0 |
| `{ABC,ACB,BAC}` | 77.78% | 77.78% | 0 |

The third partition is globally optimal for the toy problem.

That is devastating.

The dramatic example demonstrates what happens when the encoder selects a particularly unfavorable partition. A task-aware one-bit encoder obtains higher factual accuracy while eliminating the consistency penalty altogether.

### Single deadliest baseline

**Direct constrained Bayes-risk quantization over valid rankings.**

Optimize encoder partitions and valid decoder outputs jointly:

\[
\min_{e,d}
\mathbb E[d_{\rm Kendall}(X,d(e(X)))].
\]

Give this baseline the same rate, channel, source distribution, and calibrated posterior information.

For three to six bars, exact enumeration of valid decoder rankings is trivial. Small codebooks can be optimized directly or with certified bounds.

### Cheapest decisive falsification

Use the underlying numerical tables from the [official ChartQA dataset](https://github.com/vis-nlp/ChartQA), which explicitly includes table data.

Measure three quantities separately:

- Consistency cost under ordinary value quantization.
- Consistency cost after direct ranking quantization.
- Accuracy loss imposed by any independently justified numerical-fidelity constraint.

A large \(G\) under a generic quantizer establishes a deficiency of that quantizer. It does not establish an unavoidable communication penalty.

### Sharp prediction

I expect a direct ranking-aware encoder to eliminate most of the observed consistency cost at low rates.

**Reopening threshold:** At matched numerical distortion, demonstrate an unavoidable consistency penalty of at least 3 pp across multiple rates, with a lower confidence bound above 1 pp, against independently optimized encoder partitions.

Without that additional constraint, the researcher is choosing an inferior encoder to produce the phenomenon.

### Score

**10 + 2 + 9 + 4 = 25/40.**

Excellent teaching example. Weak standalone PhD direction.

---

## Blind-3 — The meaning of silence

### Verdict: DEFER — 28/40

**The most important adversarial finding in this review is here.**

### Three-minute explanation

A missing event transmission could mean that nothing happened or that a packet was lost. Bursty losses and dispersed losses create different ambiguities, so a summary bit optimized for one channel can be poor on the other.

### Independent exhaustive reproduction

I reconstructed the stated numerical results using:

- Stationary initialization \(P(X_1=1)=9/19\).
- Four event slots.
- A fifth transmitted summary slot subject to the same erasure process.
- Four uniformly selected erased positions among twenty for dispersed losses.
- A circular burst of four consecutive erased positions for burst losses.
- Exact posterior entropy of the four-slot event history.
- All 128 summary partitions, modulo complements.

| Summary scheme | Dispersed loss | Burst loss |
|---|---:|---:|
| Best linear parity for that channel | 0.168856 | 0.184055 |
| Dispersed-optimal nonlinear | **0.149951** | 0.196824 |
| Burst-optimal nonlinear | 0.256613 | **0.175049** |

The original calculation checks out.

However, there are two serious problems.

### Problem 1 — The 71% headline exaggerates the operational value

Under equally likely channel laws, a single robust fixed summary achieves average posterior entropy

\[
0.173387.
\]

Using the individually optimal summaries achieves

\[
0.162500.
\]

The actual gain over the best fixed compromise is approximately **6.28%**, considerably smaller than the worst mismatched-policy comparison.

### Problem 2 — A simple causal code beats both optima

Keep the same four data opportunities and one summary opportunity.

Transmit the following causal binary sequence using the original silence/pulse convention:

\[
\begin{aligned}
T_1&=X_1,\\
T_2&=X_2,\\
T_3&=X_1\oplus X_3,\\
T_4&=X_2\oplus X_4,\\
S&=X_4.
\end{aligned}
\]

No feedback. No channel adaptation. No nonlinear summary.

I evaluated this code with the same exact Bayes decoder and erasure laws.

| Scheme | Dispersed entropy ↓ | Burst entropy ↓ |
|---|---:|---:|
| Channel-specific nonlinear optima | 0.149951 | 0.175049 |
| **Fixed causal XOR code** | **0.133368** | **0.166758** |
| Baseline improvement | **11.06%** | **4.74%** |

Expected data-slot pulse counts are also favorable.

| Scheme | Expected pulses in four data slots |
|---|---:|
| Original event-triggering | 1.8947 |
| Fixed causal XOR | **1.1368** |

The competing code uses **40% fewer expected data-slot pulses** under the stated source and the same maximum number of slots. Both protocols use a fifth summary transmission.

This counterexample changes the event transmission rule. It therefore preserves the narrow mathematical result conditional on mandatory raw event triggering. It undermines the broader equal-resource communication claim.

### Mundane explanation

The event process is highly predictable. Since consecutive ones are prohibited and transitions from zero to one are very likely, lag-two prediction is powerful.

The original encoder spends resources transmitting predictable events. A simple predictive residual code removes that redundancy before channel coding.

### Single deadliest baseline

**An optimized causal predictive encoder under the same pulse-energy budget.**

Search causal Boolean transmission mappings, starting with lagged XORs, innovations, short-memory convolutional codes and a jointly optimized terminal summary.

Give the decoder the exact channel law.

Additionally enforce identical event-reporting deadlines if immediate event delivery is genuinely part of the application. That requirement must be justified by the application because it changes the problem materially.

### Cheapest decisive falsification

The [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) is excellent for this purpose. PhysioNet confirms 48 recordings from 47 subjects and approximately 110,000 expert-reviewed beat annotations.

Use annotation timestamps directly. No ECG classification model is necessary.

1. Estimate renewal or duration-dependent source models on training subjects.
2. Evaluate multiple fixed bin widths.
3. Compare exact or approximate Bayesian decoding under identical temporal loss laws.
4. Optimize both the summary and the causal transmission mapping.
5. Evaluate by held-out subject.

The original example's unusually strong period-two structure makes this real-data check essential.

### Sharp prediction

I predict that the large crossover disappears or shrinks substantially once the encoder can transmit innovations.

**Reopening gates:**

- Channel-conditioned causal codes reduce posterior entropy by ≥5% against the best robust causal code.
- The lower confidence bound exceeds 2%.
- The result survives at least three bin widths and a majority of independent subjects.
- Any mandatory instantaneous-event constraint has an externally justified operational reason.

### Score

**9 + 3 + 10 + 6 = 28/40.**

Defer. The candidate deserves an inexpensive rescue experiment because its narrow mathematical phenomenon is real and the public-data test is unusually convenient.

---

## Blind-4 — Noise or novelty?

### Verdict: KILL — 26/40

### Three-minute explanation

A corrupted representation and a genuine anomaly can both look improbable. Repeating an already-compressed representation cannot recover evidence discarded by compression. Sending some complementary source information can.

### Independent exhaustive check

I enumerated all 256 deterministic encoders mapping \((Z,W)\) to two binary channel inputs, with exact Bayes decoding.

| BSC probability | Globally optimal mapping | Optimal log-loss | Repetition log-loss |
|---:|---|---:|---:|
| 0 | Separate evidence | 0.049004 | 0.105714 |
| 0.01 | Separate evidence | 0.058380 | 0.109431 |
| 0.05 | Conditional confirmation | 0.091081 | 0.126301 |
| 0.10 | Conditional confirmation | 0.131139 | 0.151141 |
| 0.20 | Conditional confirmation | 0.201331 | 0.204703 |
| 0.30 | Repetition | 0.249341 | 0.249341 |

The transitions between these three winning mappings occur near

\[
p=0.02304,\qquad p=0.26916.
\]

The toy phenomenon is correct.

### Mundane explanation

This is **channel-optimized quantization of a sufficient statistic**.

The calibrated posterior probabilities calculated from the two observations are:

| \(Z\) | \(W\) | \(P(F=1\mid Z,W)\) |
|---:|---:|---:|
| 0 | 0 | 0.000191 |
| 0 | 1 | 0.024599 |
| 1 | 0 | 0.098969 |
| 1 | 1 | 0.935593 |

Look at the three optimal encoders.

- At low noise, distinguish all four confidence levels.
- At intermediate noise, merge the two lowest confidence levels.
- At high noise, merge both low levels and both high levels, then repeat the binary result.

A channel-aware quantizer of one calibrated scalar reproduces every claimed winning behavior.

This belongs directly to the established literature on [optimal quantizer design for noisy channels](https://drum.lib.umd.edu/items/fc81b1af-9cfe-4492-a163-6378a65fc27a).

### Single deadliest baseline

**Quantize the calibrated pre-bottleneck posterior \(P(F=1\mid X)\), jointly optimizing decision thresholds and channel codewords.**

For a binary fact under log-loss, this posterior is sufficient. Any encoder acting on the raw observations can be simulated statistically from the posterior by sampling from the conditional distribution of observations given that posterior. A deterministic optimum can then be obtained for the finite-alphabet problem.

That gives the baseline a fundamental advantage.

The proposed \(I(F;W\mid Z)>0\) condition explains why extra evidence can help a representation that has already discarded information. It does not establish that residual transmission improves on an unrestricted source-aware encoder.

### Cheapest decisive falsification

Use [KolektorSDD](https://www.vicos.si/resources/kolektorsdd/), a public real industrial dataset containing 399 images, including 52 images with visible defects.

The dataset is suitable for a screening experiment, although 52 positives limit statistical precision.

1. Extract frozen visual features.
2. Construct nested feature representations.
3. Fit a cross-validated calibrated anomaly score at the encoder.
4. Enumerate channel-aware quantizations of that score.
5. Compare against residual transmission and parity.
6. Split by physical production item to prevent leakage.

Start with the clean channel. If there is no recoverable fact-specific information loss in the primary bottleneck, terminate immediately.

### Sharp prediction

For the stated single known binary fact, a competent posterior quantizer should match or beat the proposed evidence architecture.

A different direction could become interesting if the eventual factual query is unknown to the transmitter. In that setting, one binary posterior is no longer sufficient.

**Reopening threshold for that revised problem:** At least 5% relative factual log-loss improvement over a jointly optimized multi-query posterior compressor across unseen fact categories and multiple channel conditions.

### Score

**9 + 3 + 8 + 6 = 26/40.**

Kill the current formulation. The mathematical example is an unusually clean demonstration of conventional noisy-channel quantizer design.

---

## Blind-5 — Abandoning successive refinement

### Verdict: ADVANCE — 34/40

**Highest potential for a direct challenge to contemporary neural semantic communication.**

### Three-minute explanation

A short message can completely solve one task. A longer message can solve a different, more valuable task. If the two tasks require incompatible information, the best short message may consume precisely the bits needed for the best long message.

Predicting whether the transmission will continue can therefore change what the sender should communicate first.

### Independent analytical check

Let \(A_s,A_l,B_s,B_l\) denote indicators of successful task recovery at the short and long horizons.

The blind encoder's expected utility is

\[
U_{\rm blind}
=\tfrac12 E[A_s+A_l]
+\tfrac34 E[B_s+B_l].
\]

For the independent uniform sources and one extra reliable forward bit, counting gives

\[
P(B_s=1)\leq 2^{1-n},
\]

and

\[
P(A_s=B_l=1),\;
P(A_l=B_l=1)\leq 2^{1-n}.
\]

The first joint bound follows because a long transcript fixes both its prefix's short-task answer and its own long-task answer.

Using the pointwise inequality

\[
\tfrac12(A_s+A_l)+\tfrac34B_l
\leq
1+\tfrac38(A_s+A_l)B_l,
\]

we obtain

\[
U_{\rm blind}
\leq1+1.5\cdot2^{1-n}.
\]

At \(n=12\):

\[
U_{\rm blind}\leq1.00073242.
\]

The specialized adaptive policy obtains at least

\[
U_{\rm adaptive}
\geq \tfrac12(1)+\tfrac12(1.5)(0.95)
=1.2125.
\]

The supplied separation survives.

### Mundane explanation

This is value of predictive channel information under a non-successively-refinable source distortion problem.

[Equitz and Cover's successive refinement work](https://isl.stanford.edu/~cover/papers/paper94.pdf) already establishes that optimal progressive descriptions need not exist.

The novel opportunity is to identify measurable conditions under which this limitation materially affects modern semantic representations.

The contemporary [Matryoshka Semantic Learning paper](https://arxiv.org/abs/2612.29112) explicitly proposes nested semantic embeddings whose prefixes support progressively refined downstream predictions. That makes it relevant, although a counterexample constructed from independent exact-match tasks does not directly invalidate its empirical findings.

### My strongest objections

#### 1. The task pair is engineered to be incompatible

The sources are independent and both tasks demand exact recovery. Sending even one incorrect bit can destroy an entire task's utility.

Real semantic tasks generally offer partial credit and share underlying structure.

If the effect disappears under graded losses, this is a brittle construction.

#### 2. Persistence reversal is partially tautological

For a symmetric two-state channel, the best one-step horizon predictor has accuracy

\[
q=\max(\rho,1-\rho).
\]

Both \(\rho=0.95\) and \(\rho=0.05\) give 95% prediction accuracy. One predicts persistence and the other predicts switching.

The optimal action conditional on the previous state reverses. The achievable utility need not change.

The important experimental curve is utility against predictive information, including \(\rho=0.5\).

#### 3. A delayed feedback bit may be free

If the transmitter already knows the previous packet's delivered length through its transport stack or acknowledgement state, the comparison must include that causal information.

In that case, the research contribution concerns representation switching given available channel history. The incremental value of purchasing a feedback bit could be zero.

### Single deadliest baseline

**An unrestricted optimized causal progressive encoder granted all free channel history, one additional forward bit, and oracle receiver CSI.**

This baseline must permit:

- Arbitrary nested partitions.
- Source-dependent task allocation.
- Nonlinear mixtures of both tasks.
- Unequal protection.
- Joint task decoding.
- Channel prediction from any ordinarily available history.

A single Matryoshka network with a particular training objective is a weak substitute for this baseline.

For reduced alphabets, solve the actual optimization with exhaustive enumeration, dynamic programming, or mixed-integer optimization before involving neural networks.

### Cheapest decisive falsification

Use real multi-attribute annotations.

| Dataset | Compact task | Detailed task | Purpose |
|---|---|---|---|
| [CLINC150](https://github.com/clinc/oos-eval) | Domain | Intent | Naturally nested negative control |
| [COCO annotations](https://www.tensorflow.org/datasets/catalog/coco) | Dominant-object supercategory | Another object's category and spatial location | Potentially incompatible real tasks |
| [ChartQA tables](https://github.com/vis-nlp/ChartQA) | Leading category | Detailed ordering or values of other categories | Structured partial-overlap test |

Predefine the label constructions before examining the refinement gaps.

For each task pair, compute

\[
G_{\rm refine}
=
\tfrac12(U_s^*+U_l^*)-U_{\rm progressive}^*.
\]

Then calculate

\[
G_{\rm switch}
=
U_{\rm adaptive}^*-
U_{\rm blind,+1}^*.
\]

The latter is the operational quantity.

Do not rely solely on mutual information to predict incompatibility. Two source distributions with identical mutual information can have different decision geometries and refinement properties.

### Hard quantitative prediction

For the supplied toy construction, a specialized policy guarantees

\[
U_{\rm adaptive}\geq0.5+0.75q.
\]

It exceeds the supplied blind upper bound whenever

\[
q>0.66764
\]

at \(n=12\).

That gives a simple, falsifiable predictive-accuracy threshold.

### Mandatory dev gates

Normalize empirical utilities to \([0,1]\) using the full-information utility.

| Gate | PASS | KILL |
|---|---|---|
| Genuine refinement gap | ≥0.05 on two independently defined real task pairs | Gap exists only for constructed independent labels |
| Charged switching advantage | ≥0.03 normalized utility with lower 95% bound ≥0.015 | Optimized progressive coding closes the gap |
| Nesting control | ≤0.01 gain on naturally nested tasks | Similar gains occur regardless of refinement compatibility |
| Channel prediction | Gain ≤0.01 at \(\rho=0.5\), with increasing gains at predictive extremes | Improvement persists without predictive channel information |
| Loss robustness | Retain ≥50% of the hard-decision advantage under graded task losses | Effect depends almost entirely on exact-match discontinuities |
| Causal information | Gain survives comparison against all free channel observations | Existing history gives the competitor the same actionable information |

**Non-negotiable:** No neural-codec training until all six gates pass.

### Remaining PhD opportunity

The strongest contribution would be a computable measure of semantic refinement incompatibility that predicts when a source encoder should maintain nested descriptions and when it should switch representations.

That could connect rate-distortion theory, channel prediction and learned semantic representations in a coherent way.

---

## Blind-6 — Cross-scale semantic avalanches

### Verdict: DEFER — 28/40

### Three-minute explanation

One coarse token mistake is tolerable. One middle-scale mistake is tolerable. Together they may change the generated object's identity or count.

By replaying the clean later tokens, one can test whether autoregressive continuation amplifies the joint mistake.

### Mundane explanation

There are at least three ordinary mechanisms capable of producing positive interaction:

1. Thresholding a continuous confidence score.
2. A nonlinear VQ decoder.
3. Correlated semantic sensitivity across scales.

Consider a continuous margin of \(+1\). Each error reduces it by \(0.6\). The individual errors leave the prediction correct, while both errors flip the classification.

The binary loss table becomes

\[
(L_{00},L_{10},L_{01},L_{11})=(0,0,0,1).
\]

Consequently,

\[
J_{ab}=1.
\]

Yet the underlying perturbations are perfectly additive.

This counterexample alone invalidates interpreting positive binary \(J\) as evidence of an autoregressive avalanche.

### Literature threat

[AID-VAR](https://arxiv.org/abs/2605.24843) already explicitly discusses amplification of coarse-scale errors through the hierarchy.

[EAAR](https://arxiv.org/abs/2612.09566) addresses verification in autoregressive visual decoding. [SAVAR](https://arxiv.org/abs/2611.11200) provides an especially relevant compression setting involving source-anchored autoregression.

The candidate needs to establish a distinct second-order operational effect beyond ordinary scale sensitivity and error propagation.

### Single deadliest baseline

**Probability-weighted, first-order unequal error protection with optimized interleaving and systematic erasure coding.**

Estimate each token group's marginal expected semantic damage under the actual channel law.

Then optimize parity allocation and packet placement using only those first-order damages.

Give this baseline:

- The same total bits and protection budget.
- The same confidence features.
- Exact channel statistics.
- Equivalent interleaving and packetization freedom.
- The same number of batched generator evaluations for estimating protection priorities.

If this baseline achieves essentially the same factual reliability, the second-order mechanism has no demonstrated communication value.

### Cheapest decisive falsification

The [official VAR repository](https://github.com/FoundationVision/VAR) lists a 310M-parameter VAR-d16 model and its VQ autoencoder checkpoint. A frozen-model screening experiment is feasible on an appropriate GPU installation.

**Stage 0 — Validate the source reconstruction task.**

Use 128–256 independently annotated images with an objectively checkable attribute or count.

Measure:

- Original-image fact accuracy.
- Clean VQ reconstruction fact accuracy.
- Clean source-conditioned continuation fact accuracy.

A class-conditioned generative sample cannot automatically be treated as a reconstruction of the original image. Establish source fidelity first.

**Stage 1 — Controlled interaction.**

For each sampled error pair, evaluate the four factorial conditions using common random numbers for generation.

Compute interactions on:

- Binary factual error.
- Calibrated factual log-loss.
- Continuous factual margin.
- Latent or decoded feature changes.

Repeat with clean-continuation replay.

Include matched within-scale pairs, random cross-scale pairs, spatially separated pairs and pairs with matched marginal damages.

**Stage 2 — Operational relevance.**

Sample errors according to the actual codec and channel. Arbitrary token substitutions can create spectacular failures that have negligible probability in deployment.

At independent error probability \(p\), a specific pair occurs with probability \(p^2\). A large conditional interaction can therefore have almost no expected impact.

### Reopening gates

| Gate | Required result |
|---|---|
| Clean source fidelity | ≥85% accurate factual retention on independently selected examples |
| Genuine interaction | Mean continuous-loss \(J_{\rm prop}>0\), with lower 95% confidence bound above zero |
| Robustness | Interaction remains after matching marginal token damage and controlling threshold effects |
| Operational significance | Interaction-aware protection reduces factual failures by ≥10% relative and ≥1 pp absolute against optimized first-order UEP |
| Cost | Same communication, latency and inference budget |

I would reconsider advancement if these gates pass.

### Score

**8 + 5 + 6 + 9 = 28/40.**

The idea has considerable source-AI relevance. Its current evidentiary maturity is substantially lower than Blind-1 and Blind-5.

---

## Blind-7 — Communicating freedom to act

### Verdict: KILL — 22/40

### Three-minute explanation

Agents that communicate before learning their final goals should preserve several compatible choices. Communicating a single path can unnecessarily restrict their later actions.

### Mundane explanation

This is a reservation system with flexible execution.

A compatibility commitment selects two path sets such that

\[
\forall a\in A',\forall b\in B',\qquad C(a,b)=1.
\]

In graph terminology, this is a biclique in a bipartite compatibility graph.

Flexible execution and contingent planning are already established MAPF research themes. Relevant examples include [contingent planning for robust MAPF](https://ojs.aaai.org/index.php/SOCS/article/download/18578/18367/22097) and [switchable passing orders](https://ojs.aaai.org/index.php/AAAI/article/view/29706).

### The fatal equivalence

Suppose conventional reservations can encode arbitrary time-indexed occupied vertices and directed edges.

Given a compatible subset \(A'\), reserve the union of its space-time resources:

\[
R_A=\bigcup_{a\in A'}R(a).
\]

Define \(R_B\) similarly, accounting for edge swaps as conflicts.

Because every cross-pair is compatible, the two unions contain no mutually conflicting resources.

A conventional flexible reservation can therefore reproduce the same available trajectories and late replanning capability.

With a shared codebook, it can even use the same message index.

The proposed mechanism has no demonstrated representational advantage over that baseline.

### Single deadliest baseline

**An optimally compressed, codebook-indexed space-time reservation allowing unrestricted local replanning within the reservation.**

Give both sides identical:

- Path libraries.
- Communication alphabets.
- Late-goal distributions.
- Erasure handling.
- Shared precomputation.
- Collision guarantees.
- Parallel replanning budgets.

The conventional baseline can reproduce each feasible candidate commitment under the stated representation assumptions.

### Cheapest decisive falsification

Use [Moving AI MAPF benchmarks](https://www.movingai.com/benchmarks/mapf.html).

For each \(8\times8\) path compatibility matrix:

1. Enumerate the 255 nonempty subsets for agent A.
2. Intersect compatible neighbors to construct maximal agent-B subsets.
3. Calculate expected late-goal utility.
4. Translate every commitment into its corresponding flexible reservation.
5. Compare utility at the same codebook size.
6. Verify collision safety for every message-reception pattern, including asymmetric erasures.

This requires no neural networks.

### Sharp prediction

Under unrestricted shared reservation codebooks,

\[
U^*_{\rm reservation}
\geq
U^*_{\rm compatibility}.
\]

The expected positive advantage is zero.

A positive result would require identifying an actual difference in representation constraints, message length, decentralized knowledge, or computational complexity. Such a constraint must arise from the application.

### Score

**8 + 1 + 9 + 4 = 22/40.**

The dossier already concedes that a conventional reservation matches the toy result. I see no reason to advance it.

---

# 4. What survived the numerical audit?

| Candidate | Original numerical claim | Independent finding | Consequence |
|---|---|---|---|
| Blind-1 | 87.30% vs ≤45.11% | Confirmed, tightened bound to ≤45.0121% | Strong separation |
| Blind-2 | 11.11 pp consistency gap | Confirmed, globally optimal 1-bit ranking quantizer has zero gap | Poor encoder choice explains headline |
| Blind-3 | Nonlinear summary crossover | Confirmed, fixed causal XOR beats both channel-specific optima under the energy budget | Restricted protocol assumption |
| Blind-4 | Three optimal operating regimes | Confirmed, all reproduced by channel-aware posterior quantization | Established coding mechanism |
| Blind-5 | 1.21250 vs ≤1.00073 | Confirmed to stated precision | Strong separation |
| Blind-6 | Positive propagation interaction | No empirical evidence supplied | Threshold and decoder confounds unresolved |
| Blind-7 | +37.5 pp late-goal effect | Flexible reservations can reproduce the commitment | Baseline equivalence |

The largest concern across this dossier is that several candidates have mathematically correct results obtained by restricting the competing system at precisely the point where ordinary engineering would improve it.

---

# 5. Recommended execution order

## Priority A — Blind-1

**Initial budget: two CPU research days.**

1. Formalize exactly who observes the erasure geometry and when.
2. Complete finite-block and asymptotic proofs.
3. Implement strong joint syndrome baselines.
4. Measure conditional compressibility of real historical/current descriptor pairs.
5. Apply the five mandatory gates.

**Immediate termination condition:** Real source redundancy permits a universal archive code to recover essentially everything, or existing network metadata reveals the demand.

## Priority B — Blind-5

**Initial budget: three CPU research days.**

1. Construct real semantic task pairs.
2. Solve small-alphabet progressive and specialized code optimization problems.
3. Certify optimization gaps.
4. Sweep channel predictability, source overlap and graded utility.
5. Apply the six mandatory gates.

**Immediate termination condition:** Nontrivial refinement gaps occur only for independent, artificially constructed exact-match tasks.

## Reserve experiments

| Candidate | Maximum initial investment | Purpose |
|---|---|---|
| Blind-3 | Half a CPU day | Determine whether the causal predictive baseline destroys the real-data effect |
| Blind-6 | One short frozen-model GPU screening run | Establish clean factual reconstruction and continuous-loss interaction |
| Blind-2 | None | Reconsider only with an independently justified fidelity constraint |
| Blind-4 | None | Reconsider only with unknown or multiple future factual queries |
| Blind-7 | None | Reconsider only after proving a reservation representation separation |

These reserve experiments do not constitute advancement.

---

# 6. Final research judgment

Blind-1 and Blind-5 share a particularly promising underlying question:

> **When does information about the channel change which source information should be communicated in the first place?**

Blind-1 studies how an observed erasure pattern changes the value of historical source descriptions.

Blind-5 studies how a predicted delivery horizon changes the value of competing semantic descriptions.

Both offer a plausible route to results that combine source structure, channel uncertainty and fundamental limits on universal encoding. Both can produce informative negative results without consuming substantial GPU resources.

Their shared danger is equally clear. If ordinary causal channel observations already reveal the relevant state, or real sources are sufficiently compressible and nested, the impressive synthetic separations may disappear.

That is exactly what the dev experiments should try to establish.

**Final disposition**

- **ADVANCE:** Blind-1, Blind-5.
- **DEFER:** Blind-3, Blind-6.
- **KILL:** Blind-2, Blind-4, Blind-7.

**Two advances. Zero expensive training approvals at this stage.**

The literature checks here establish relevant precedents and accessible sources, rather than exhaustive novelty certification. In particular, I could verify several of the supplied 2026 arXiv records but could not directly retrieve the MOSAIC arXiv page. None of the selection decisions depends on assuming an exhaustive absence of prior work.