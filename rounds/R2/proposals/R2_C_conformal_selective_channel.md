# R2-C — Round 2 independent ideation report

## Central thesis

The most promising research direction is to investigate **how a communication channel changes the statistical decision problem faced by an AI system, even when its average information delivery capability remains unchanged.**

Conformal prediction becomes scientifically interesting here when channel adaptation changes the information being represented, the structure of uncertainty being certified, or the decision about which predictions to trust.

I propose three distinct questions.

| Priority | Research question | Imported mechanism | Layer | Central channel variable |
|---|---|---|---|---|
| **1** | Can identical token confidence require different document-level certificates? | Counterfactual conformal calibration and simultaneous coverage | L2 | Information age and correlated uncertainty |
| **2** | Should semantic representations be designed for the prediction sets induced by packet loss? | Risk-controlling prediction sets and set-valued source coding | L1 + L2 | Joint packet-survival distribution |
| **3** | When should the receiver reverse which channel conditions it trusts? | Anytime-valid e-processes and selective deferral | L2 | Changing dependence between channel structure and semantic errors |

All three proposals concern discrete semantic decisions. None requires PHY optimization, hidden-channel-state inference, or progressive pixel reconstruction.

The mathematical examples below are constructed analytical witnesses. They establish that the proposed phenomena can exist under explicit assumptions. They are not experimental results or claims of verified literature novelty.

---

# Question 1 — Can identical token confidence require different document-level certificates?

### Channel-conditioned conformal prediction under changing semantic error dependence

## 1. Imported mechanism and layer

**Layer 2 — Channel-adaptive structured semantic decoding.**

Imported mechanisms:

- Split conformal prediction.
- Simultaneous prediction sets for structured outputs.
- Non-exchangeable conformal prediction.
- Counterfactual calibration using replayable interventions.
- Randomized conformal risk control.

### Three-minute research question

Suppose a speech receiver reports four semantic fields, each with 96% confidence.

The probability that the complete command is correct could be approximately 96%, 90%, or 85%, depending on whether errors occur together or separately.

Wireless delivery delay changes which pieces of evidence are available simultaneously. It can therefore change the dependence between semantic errors without substantially changing individual confidence scores.

**Can the receiver use the realized channel delivery pattern to construct a smaller prediction set that certifies the entire semantic message?**

This concerns the uncertainty of a complete structured decision, including a command, form, prescription, or transaction.

---

## 2. Core phenomenon and observability

Consider a streaming semantic encoder that transmits an early prediction followed by additional evidence as more of the source becomes available.

A channel deadline determines which evidence reaches the receiver.

Two important cases are:

- **Stale evidence:** Multiple fields depend on unresolved, partially independent ambiguities.
- **Fresh evidence:** Remaining errors arise primarily from a shared ambiguity affecting several fields simultaneously.

The counterintuitive prediction is that **a receiver can need substantially fewer alternative labels even when its remaining uncertain fields have exactly the same confidence as before.**

### L2 observability table

| Component | Specification |
|---|---|
| Source observation | Partial speech, sequential document acquisition, or progressively observed semantic evidence |
| Encoder observation | Evidence acquired up to the current transmission time |
| Encoder knowledge of channel | Historical delivery statistics, without future packet outcomes |
| Receiver observation | Received semantic features, timestamps, availability mask, model logits and field predictions |
| Receiver does not observe | Ground truth, missing future source evidence, or actual semantic errors |
| Decision time | Fixed application deadline |
| Channel variation | Delivery age, burst duration, and which evidence updates arrive together |
| AI decision that changes | Which fields receive alternative labels and how large the joint prediction set becomes |
| Wrong decision cost | An incorrect complete command is accepted, or unnecessary alternatives trigger review |
| Calibration information | Previously labeled complete source examples that can be replayed under different delivery traces |
| Feedback requirement | None during deployment |
| Controlled resource | Transmitted bits, acquisition schedule and decision deadline |

---

## 3. Competing mechanistic explanations

### H1 — Dependence-shift hypothesis

The channel changes the joint distribution of semantic errors.

In particular, it changes whether uncertainty is concentrated in a common failure mode or distributed across several independent decisions.

Consequently, marginally calibrated token probabilities are insufficient for efficient simultaneous certification.

### H2 — Ordinary confidence-shift hypothesis

The apparent effect arises because the receiver is simply less accurate under delayed evidence.

A sufficiently good confidence estimator, temperature recalibration, or scalar channel-quality feature should eliminate the benefit of structured calibration.

**The scientific discriminator is whether the effect survives matching marginal confidence and token-level error rates.**

---

## 4. Discriminating intervention and minimal mathematics

### Proposed mechanism — Counterfactual channel replay calibration

Let \(X_i\) denote a complete source example, \(Y_i\) its structured label, and \(m\) an observed delivery trace.

Let

\[
Z_i(m)=D(T_m(E(X_i)))
\]

denote the receiver output obtained by replaying trace \(m\) on source example \(i\).

For a multi-field task, construct a simultaneous conformal score

\[
S_i(m)=\max_{j\leq J}s_j(Z_i(m),Y_{ij}).
\]

For the actual deployment trace \(m_*\), replay that same trace on the calibration examples and calculate

\[
q(m_*)=
\operatorname{Quantile}_{\lceil(n+1)(1-\alpha)\rceil}
\{S_i(m_*)\}_{i=1}^{n}.
\]

The decoder constructs

\[
C_j(m_*)=
\{y:s_j(Z_*(m_*),y)\leq q(m_*)\}.
\]

The target is simultaneous coverage

\[
\Pr\left\{
\forall j,\; Y_{*j}\in C_j(m_*)
\mid m_*
\right\}\geq 1-\alpha.
\]

Under exchangeable source examples, a frozen pipeline, and an exogenous delivery trace independent of the current source example, ordinary rank symmetry gives this guarantee for a fixed trace.

The important opportunity is that the **channel sequence itself need not be exchangeable**. Its temporal dependence can be reproduced as an intervention on calibration examples.

If delivery depends on current source content, this argument requires additional assumptions or a different calibration procedure. That is a central research boundary.

### Analytical witness

Consider four binary fields and a target simultaneous error rate of 5%.

The early semantic prediction has two equally likely unresolved modes.

| Latent ambiguity | Probability | Error mechanism |
|---|---:|---|
| Shared ambiguity | 0.5 | All four fields flip together with probability 0.04 |
| Separate ambiguity | 0.5 | Exactly one uniformly chosen field flips with probability 0.16 |

Every field has marginal error probability 0.04 in either mode.

The stale receiver's probability of any error is

\[
R_{\mathrm{stale}}
=0.5(0.04)+0.5(0.16)=0.10.
\]

Suppose subsequent source evidence resolves the separate ambiguity completely and identifies the shared ambiguity without resolving it.

The fresh receiver then has

\[
R_{\mathrm{fresh}}=0.5(0.04)=0.02.
\]

The remaining uncertain fields still have confidence 0.96.

Assume stale and fresh deliveries occur equally often.

### Comparison against naive split conformal

Pooled singleton risk is

\[
R_{\mathrm{pooled}}=0.06.
\]

For a randomized nested prediction-set family that expands all uncertain fields with probability \(r\), pooled calibration selects

\[
r_{\mathrm{global}}
=1-\frac{0.05}{0.06}
=\frac16.
\]

This attains marginal coverage while leaving stale deliveries with error

\[
0.10(1-1/6)=0.0833.
\]

The nominal 95% certificate provides only **91.67% coverage during stale delivery**.

Channel-conditioned calibration selects

\[
r_{\mathrm{stale}}=0.5,\qquad
r_{\mathrm{fresh}}=0.
\]

It satisfies both channel-specific risk targets.

### Comparison against global temperature calibration

All unresolved fields have identical confidence. A global temperature transformation preserves that equality.

A confidence-only expansion rule satisfying the stale risk constraint must expand uncertain fields with probability at least 0.5 everywhere.

The resulting average number of additional candidate labels is

\[
B_{\mathrm{global}}
=0.5(4)(0.5)+0.5(0.5)(4)(0.5)
=1.5.
\]

The channel-conditioned policy requires

\[
B_{\mathrm{adaptive}}
=0.5(4)(0.5)=1.
\]

This gives a **33% reduction in unnecessary alternatives** at the same channel-conditional risk constraint within this decision family.

### Comparison against equal-bit forward FEC

Use a causal source-availability constraint.

- The early prediction consists of four bits.
- The later evidence can contain the updated prediction and a mode indicator.
- Both systems receive the same transmission budget and deadline.
- During a stale event, later evidence cannot arrive before the deadline.

Even a genie delivering all currently available early evidence perfectly cannot reveal the subsequently acquired evidence.

Forward FEC cannot resolve this missing future information.

The comparison should therefore include a **perfect early-information receiver** combined with global conformal calibration. The analytical advantage survives this stronger reliability baseline.

An unrestricted decoder that models joint uncertainty and conditions on information age could match the proposed method. That is an important competing AI baseline.

---

## 5. Cheapest counterexample and falsification probe

### Dataset and frozen model

**Fluent Speech Commands**, using a frozen speech encoder and fixed semantic classification heads for action, object and location.

A second option is **SROIE**, using frozen document OCR and field extraction for company, address, date and total.

### Minimum experiment

1. Cache predictions from multiple source acquisition times.
2. Simulate delivery deadlines and correlated update delays.
3. Construct matched subsets with similar maximum probability, entropy and marginal field accuracy.
4. Measure the probability that at least one field is wrong.
5. Compare pooled conformal, temperature scaling, age-binned conformal, and counterfactual trace replay.
6. Repeat using a perfect-reception baseline for all evidence acquired before the cutoff.

No JSCC training is necessary for this first experiment.

### Immediate falsification conditions

Abandon or substantially revise the question if:

- Matching marginal accuracy eliminates the joint-risk difference.
- A scalar information-age feature provides essentially the same efficiency as full delivery-pattern replay.
- An ordinary learned joint-confidence model consistently dominates replay calibration at matched validity.
- Benefits disappear when the earlier source information is delivered perfectly.

The second condition specifically falsifies the need for detailed channel-structure adaptation.

---

## 6. Ideal dataset, independent unit and metrics

| Category | Recommended specification |
|---|---|
| Ideal dataset | SLURP, Fluent Speech Commands, SROIE, FUNSD or multi-field document QA |
| Independent unit | Complete utterance or document, with speaker or document-template grouping |
| Channel experiment | Equal average delay with different burst duration and evidence synchronization |
| Primary validity metric | Simultaneous semantic coverage |
| Worst-group metric | Maximum conditional miscoverage excess across trace families |
| Efficiency metric | Mean number of additional candidate labels |
| Operational metric | Fraction of complete commands requiring clarification |
| Communication metric | Transmitted bits per correctly certified complete command |
| Mechanism diagnostic | Pairwise error dependence and distribution of the number of incorrect fields |

Calibration and evaluation must keep all replayed versions of the same underlying source in the same data partition.

---

## 7. AI/source-side scope check

The primary research objects are structured semantic uncertainty, counterfactual calibration, and set-valued decoding.

The channel is represented through timestamps and delivery masks.

**Scope fit: Excellent.**

**Scientific risk: Moderate.** The most important challenge is demonstrating that realistic channel traces cause meaningful dependence shifts after controlling for ordinary confidence.

---

# Question 2 — Should semantic representations be designed for the prediction sets induced by packet loss?

### Risk-controlled set-valued semantic source coding under non-exchangeable erasures

## 1. Imported mechanism and layer

**Layer 1 + Layer 2 — Semantic representation design and channel-adaptive prediction-set construction.**

Imported mechanisms:

- Risk-controlling prediction sets.
- Set-valued classification.
- Decision-theoretic lossy source coding.
- Classification with decoder side information.
- Conformal calibration of learned discrete representations.

### Three-minute research question

A conventional semantic encoder attempts to communicate a label or recoverable latent representation.

However, a downstream AI system may already possess useful local evidence. It may only need a few transmitted bits to eliminate the most consequential ambiguity.

If different packet subsets survive, each subset induces a different prediction set.

**Can we learn a semantic representation whose partially received fragments produce the smallest valid prediction sets under the actual joint distribution of packet losses?**

The research object is the geometry of ambiguous label sets created by partial semantic messages.

---

## 2. Core phenomenon and observability

Consider an edge OCR device and a receiver with its own low-quality document view.

The receiver may already know that a character is either `O` or `0`, or that a recognized amount belongs to a small candidate list.

A transmitted bit that distinguishes common confusion pairs can be more valuable than a bit that distributes information uniformly across the vocabulary.

The counterintuitive prediction is:

> Two channels with exactly the same packet delivery probability can require different optimal semantic representations, including different amounts of redundancy between semantic fragments.

### L2 observability table

| Component | Specification |
|---|---|
| Source observation | High-quality image, source-side semantic posterior or high-confidence prediction |
| Encoder observation | Source representation and historical joint packet-survival distribution |
| Encoder does not observe | Current receiver-side candidate set or future packet outcomes |
| Receiver observation | Local degraded observation, candidate distribution and received semantic fragments |
| Channel information available before transmission | Estimated distribution over possible erasure masks |
| Channel information available after transmission | Exact received-fragment mask |
| AI encoder decision | Which semantic distinctions each fragment represents |
| AI decoder decision | Which labels remain in the prediction set after combining local evidence and received fragments |
| Wrong decision cost | True label omitted, excessive ambiguity or unnecessary human review |
| Feedback requirement | Slow adaptation to a channel regime, without per-example interaction |
| Controlled resource | Fixed number and size of forward packets |

---

## 3. Competing mechanistic explanations

### H1 — Semantic confusion geometry hypothesis

Packet fragments should be designed according to the distribution of confusion sets at the receiver.

A representation can deliberately duplicate some semantic distinctions because those distinctions resolve disproportionately frequent ambiguities.

The optimal duplication depends on the joint packet-survival distribution.

### H2 — Generic redundancy hypothesis

Any apparent advantage arises from ordinary unequal protection or poor baseline coding.

An equal-bit MDS code, repetition code, or optimized ordinary source mapping followed by FEC should recover the entire benefit.

The experiment must include all of these baselines.

---

## 4. Discriminating intervention and minimal mathematics

Let the semantic label be \(Y\), receiver-side evidence be \(Z\), and encoder be

\[
c(Y)=(c_1(Y),\ldots,c_K(Y)).
\]

Given received fragment subset \(M\), the decoder constructs

\[
C(Z,M)=
\{y\in A(Z): c_M(y)=c_M(Y)\},
\]

where \(A(Z)\) is the receiver's initial candidate set.

The design objective is

\[
\min_c \mathbb E_{M,Z,Y}|C(Z,M)|
\]

subject to

\[
\Pr\{Y\notin C(Z,M)\mid G(M)=g\}
\leq\alpha
\]

for predeclared channel groups \(g\).

In a practical system, develop the codebook on a training split and calibrate the final prediction-set rule on an independent split.

The encoder must never use the final calibration labels to select its representation without accounting for that selection.

### Analytical witness that explicitly includes MDS protection

Consider four possible labels represented by two binary coordinates.

\[
Y\in\{00,01,10,11\}.
\]

The receiver has a candidate pair containing the true label. The two candidates differ by a binary vector \(d\).

Assume the three possible difference types have probabilities

\[
p_A=0.16,\qquad
p_B=0.18,\qquad
p_C=0.66.
\]

A balanced binary semantic fragment partitions the four labels into two groups.

There are three distinct balanced partitions, denoted \(A,B,C\). Each fails to distinguish one difference type, with corresponding collision probability \(p_A,p_B,p_C\).

The encoder transmits **three one-bit packets**.

Compare three representations.

| Representation | Transmitted fragments | Interpretation |
|---|---|---|
| Repetition | \(AAA\) | Repeat the most useful semantic distinction |
| Binary MDS | \(ABC\) | Any two fragments uniquely identify the label |
| Proposed representation | \(AAB\) | Duplicate a useful semantic distinction while preserving full-label recovery when all arrive |

Every design uses exactly three forward bits.

### Channel regime I

- With probability 0.5, exactly one uniformly selected packet arrives.
- With probability 0.5, exactly two uniformly selected packets arrive.

Each packet has arrival probability 0.5.

Let \(P_{\mathrm{amb}}\) be the probability that both labels remain possible.

#### MDS code

With two received packets, the receiver always resolves the label.

With one packet, mean collision probability is \(1/3\).

Therefore

\[
P_{\mathrm{amb}}^{ABC}
=\frac12\frac13
=0.1667.
\]

#### Best balanced repetition code

\[
P_{\mathrm{amb}}^{AAA}=0.16.
\]

#### Proposed representation

With one packet received, mean collision probability is

\[
\frac{2p_A+p_B}{3}.
\]

With two packets received, only the duplicated \(AA\) pair can remain ambiguous.

Thus

\[
P_{\mathrm{amb}}^{AAB}
=
\frac{2p_A+p_B+p_A}{6}
=0.11.
\]

### Channel regime II — Same mean reliability

- With probability 0.25, no packet arrives.
- With probability 0.75, exactly two uniformly selected packets arrive.

Every packet still has arrival probability 0.5.

The ambiguity probabilities become

\[
P_{\mathrm{amb}}^{ABC}=0.25,
\]

\[
P_{\mathrm{amb}}^{AAB}
=0.25+0.75\frac{0.16}{3}
=0.29,
\]

\[
P_{\mathrm{amb}}^{AAA}
=0.25+0.75(0.16)
=0.37.
\]

### Result

| Equal-bit representation | Regime I ambiguity | Regime II ambiguity |
|---|---:|---:|
| Best balanced repetition | 16.00% | 37.00% |
| MDS | 16.67% | **25.00%** |
| Proposed \(AAB\) | **11.00%** | 29.00% |

**The preferred semantic representation reverses despite identical marginal packet reliability.**

This is particularly valuable because MDS wins in one regime. The research question concerns when its recovery guarantees are aligned with downstream uncertainty.

### Comparison against conformal and temperature baselines

Assume the two candidates are equiprobable whenever the received representation cannot distinguish them.

A singleton decision on such an ambiguous pair incurs 50% error.

For target error \(\alpha\), any nonempty prediction set therefore satisfies

\[
\mathbb E|C|
\geq
1+P_{\mathrm{amb}}-2\alpha.
\]

At \(\alpha=0.01\), in regime I:

- MDS with an optimal randomized confidence-based decoder has expected set size at least \(1.1467\).
- Repetition has expected set size at least \(1.14\).
- The proposed \(AAB\) representation achieves \(1.11\) with zero error in this idealized example.

Neither temperature scaling nor recalibrating a fixed MDS representation can recover the missing label distinction.

In regime II:

- The proposed representation has expected set size at least \(1.27\).
- MDS achieves \(1.25\) with zero error.

This demonstrates why the encoder itself must adapt.

### Important limitation

An unrestricted optimized three-bit joint source-channel code can implement \(AAB\). The analytical witness does not establish superiority over every possible code.

That unrestricted design is precisely the strongest competing explanation and should be included experimentally.

The research contribution must ultimately concern scalable representation learning for uncertain receiver-side candidate distributions and risk constraints.

---

## 5. Cheapest counterexample and falsification probe

### Frozen-model experiment

Use a realistic OCR confusion problem.

Candidate datasets:

- EMNIST Balanced for character-level experiments.
- IIIT5K or ICDAR scene-text images.
- SROIE for numerical fields and identifiers.

Use two frozen recognition pipelines:

1. High-quality source-side OCR.
2. Receiver-side OCR operating on degraded images.

Construct source-side labels or posterior messages and receiver-side candidate lists.

### Minimal experiment

1. Select groups of four or eight frequently confused labels.
2. Estimate empirical confusion-set frequencies.
3. Exhaustively enumerate small binary semantic codebooks.
4. Evaluate multiple joint erasure-mask distributions with identical per-packet reliability.
5. Calibrate prediction sets on held-out examples.
6. Compare against bit-matched MDS, repetition, unequal protection and optimized label mappings.

Begin with a genie source label to isolate representation geometry. Then replace it with the actual frozen source model to expose source errors.

### Immediate falsification conditions

Reject the idea if:

- Optimized conventional FEC with soft or list decoding matches all gains.
- The same representation remains optimal across materially different joint mask distributions.
- Receiver-side confusion sets are insufficiently concentrated to support useful semantic partitions.
- Source prediction errors eliminate the advantage.
- The learned code only memorizes a small label vocabulary and fails on realistic structured outputs.

A particularly informative negative control is to randomize the correspondence between label identity and receiver confusion pairs while preserving class frequencies.

H1 predicts that much of the benefit should disappear.

---

## 6. Ideal dataset, independent unit and metrics

| Category | Recommended specification |
|---|---|
| Ideal dataset | Real document OCR with recurring confusions, noisy speech token recognition or VQA candidate sets |
| Independent unit | Complete document, utterance or question-image pair |
| Primary metric | Expected prediction-set cardinality at fixed risk |
| Channel robustness | Worst-group coverage over packet mask families |
| Communication efficiency | Bits per correctly certified singleton |
| Human workload | Residual candidate comparisons per example |
| Mechanism diagnostic | Collision probability weighted by empirical confusion frequency |
| Channel adaptation diagnostic | Regret from using a codebook optimized for the wrong joint mask distribution |
| Strongest coding baseline | Exhaustively optimized small codebook or learned joint source-channel code |

---

## 7. AI/source-side scope check

The work involves semantic codebooks, discrete representation learning, uncertainty sets and posterior-aware decoding.

The initial analytical and experimental stages can use exhaustive enumeration and frozen models. Larger systems could use standard neural representation learning and discrete codebook training.

No PHY design or specialized optimization solver is required.

**Scope fit: Excellent.**

**Scientific risk: Moderate to high.** The novelty must extend beyond classical index assignment, functional compression, graph coloring and multiple-description coding.

**Potential upside: Highest of the three questions for a communications-oriented advisor.**

---

# Question 3 — When should the receiver reverse which channel conditions it trusts?

### Anytime-valid selective deferral under changing channel–semantic dependence

## 1. Imported mechanism and layer

**Layer 2 — Sequential semantic decision-making with delayed and selectively observed labels.**

Imported mechanisms:

- E-values and test martingales.
- Game-theoretic sequential testing.
- Selective classification and learning to defer.
- Adaptive conformal inference.
- Randomized auditing under selective labels.

### Three-minute research question

A semantic receiver can automatically process easy requests and defer difficult requests to a human or stronger cloud model.

During calibration, one type of channel trace may reliably indicate dangerous semantic errors.

After deployment, the association may reverse, even though mean packet reliability, aggregate model accuracy and confidence histograms remain unchanged.

**Can the receiver detect when its deferral rule has become harmful, using only sparse delayed labels, and safely reverse that rule before too many semantic decisions fail?**

The key statistical object is the relationship between observable channel structure and semantic decision loss.

---

## 2. Core phenomenon and observability

Consider two communication trace groups:

- \(A\): Losses concentrated early in a transmission.
- \(B\): Losses concentrated late in a transmission.

Both groups have the same average loss rate and transmission budget.

The application processes pairs of requests and has sufficient cloud capacity to defer only one request in each pair.

During calibration, group \(A\) is safer.

After a deployment change, group \(B\) becomes safer.

Possible causes include changes in source acquisition conditions, the ordering of semantic features, or the association between environmental obstruction and source difficulty.

### L2 observability table

| Component | Specification |
|---|---|
| Encoder observation | Current image, document, speech or semantic representation |
| Receiver observation | Delivered representation, model predictions, confidence scores and packet-loss timing |
| Receiver does not observe | Current conditional semantic error rates or the time of a dependence change |
| Initial knowledge | Historical calibration data associating trace groups with semantic errors |
| Decision time | Before automatic acceptance or cloud deferral |
| AI decision that changes | Which trace group receives scarce expert review |
| Feedback | Delayed ground truth from randomized audits and completed expert review |
| Feedback delay | Fixed or bounded number of decision rounds |
| Wrong decision cost | Incorrect automatic semantic action or wasted expert capacity |
| Controlled resources | Forward bits, cloud capacity, audit rate and feedback delay |
| Channel variation | Changing association between trace structure and semantic difficulty at fixed mean reliability |

The receiver directly observes the trace groups. It performs no inference of hidden fading states.

---

## 3. Competing mechanistic explanations

### H1 — Channel-conditioned risk-order reversal

The ranking of semantic risks between channel groups genuinely changes.

A globally calibrated model can remain accurate on average while systematically assigning scarce expert capacity to the wrong requests.

Sequential evidence about relative decision losses is therefore valuable.

### H2 — Ordinary calibration drift

The apparent reversal reflects global model degradation or changing confidence calibration.

A rolling temperature estimator, standard ACI procedure or recent-window recalibration should recover the benefit.

The intervention must hold aggregate risk and confidence distributions fixed while reversing the conditional ordering.

---

## 4. Discriminating intervention and minimal mathematics

### Analytical witness

Let a decision round contain one example from each trace group.

The semantic error probabilities are

| Period | Group A | Group B | Aggregate error |
|---|---:|---:|---:|
| Before change | 0.02 | 0.18 | 0.10 |
| After change | 0.18 | 0.02 | 0.10 |

Assume model confidence distributions are identical between groups and remain unchanged over time.

The receiver can defer one example per round to an ideal expert.

Before the change, it should automatically accept \(A\) and defer \(B\).

After the change, it should automatically accept \(B\) and defer \(A\).

A static deferral policy increases automatic decision error from 2% to 18%.

A confidence-only policy with random tie-breaking experiences 10% error throughout.

Aggregate calibration sees no change.

### Proposed mechanism — Paired semantic-loss e-process

Let

\[
L_t^A,L_t^B\in\{0,1\}
\]

denote the potential automatic prediction errors.

Both model outputs are recorded before deferral.

Define the paired loss difference

\[
X_t=L_t^A-L_t^B.
\]

Initially, automatically accepting \(A\) is preferable.

Test the sequential null

\[
H_0:
\mathbb E[X_t\mid\mathcal F_{t-1}]\leq0.
\]

Let \(I_t\) indicate an independent randomized paired audit.

For a predictable betting fraction \(0<\lambda<1\), construct

\[
E_t=
\prod_{i=1}^{t}
(1+\lambda I_iX_i).
\]

Under the conditional null and valid audit sampling,

\[
\mathbb E[E_t\mid\mathcal F_{t-1}]
\leq E_{t-1}.
\]

Ville's inequality gives

\[
\Pr_{H_0}
\left(
\sup_t E_t\geq\frac1\delta
\right)
\leq\delta.
\]

When sufficient evidence accumulates, reverse which group receives expert review.

For unknown change times, use a pre-specified mixture of restart e-processes or allocate a false-alarm budget across candidate start times.

For fixed delayed feedback, updates can be processed in chronological order as paired labels become available.

### Why use relative losses?

Ordinary calibration monitors whether the model is accurate enough.

The actual application decision is which request should consume a scarce review opportunity.

The paired loss directly measures the consequence of that allocation decision.

### Quantitative feasibility calculation

Suppose after the change:

\[
p_A=0.18,\qquad p_B=0.02.
\]

For independent errors within a pair,

\[
\Pr(X=1)=0.1764,
\]

\[
\Pr(X=-1)=0.0164.
\]

With \(\lambda=0.8\), expected log-evidence per audited pair is

\[
\begin{aligned}
g
&=0.1764\log(1.8)
+0.0164\log(0.2)\\
&\approx0.0773.
\end{aligned}
\]

At a 25% paired audit rate, gain per decision round is approximately

\[
0.25g=0.0193.
\]

With 100 predeclared candidate restart times and total false-alarm probability 0.05, an individual threshold is 2000.

The approximate evidence accumulation time is

\[
\frac{\log(2000)}{0.0193}
\approx394
\]

rounds, plus feedback delay and restart-grid delay.

This is an important practical constraint. If the dependence changes every 50 requests, the proposed mechanism is unlikely to be useful at this audit rate.

### Comparison against naive split conformal

Globally calibrated singleton predictions maintain 90% aggregate coverage throughout the deployment.

The coverage of the initially preferred group nevertheless falls from 98% to 82%.

A static channel-specific calibration rule also becomes outdated after the reversal.

### Comparison against temperature calibration

A global temperature transformation cannot distinguish the two groups when their confidence distributions are identical.

Its aggregate calibration objective contains no evidence of the reversal.

### Comparison against equal-bit forward FEC

Construct the strongest diagnostic version in which the receiver already possesses the complete semantic representation needed by the frozen local classifier.

The residual errors arise from source ambiguity and the association between acquisition conditions and observed channel traces.

In this setting, even perfect delivery leaves the local model's error ordering unchanged.

Forward FEC cannot identify which apparently reliable prediction should consume the available expert review.

All comparison systems receive identical transmission budgets, expert capacity and audit budgets.

The advantage must be reconsidered if stronger forward coding delivers additional source evidence that removes the original ambiguity. That is an essential experimental control.

### Comparison against ACI

A pooled ACI controller observes an unchanged aggregate error rate.

A group-specific ACI controller is a much stronger competitor and may adapt effectively.

The proposed e-process offers a different guarantee concerning the probability of reversing a valid policy at an arbitrary monitoring time. Its practical value must be judged against the resulting detection delay and cumulative decision regret.

**The e-process alone does not guarantee post-change semantic coverage.** A separate risk-control mechanism is needed if the application also demands that guarantee.

---

## 5. Cheapest counterexample and falsification probe

### Frozen-model experiment

Use one of the following:

- Frozen Whisper on real noisy speech.
- Frozen OCR on real degraded forms.
- Frozen document VQA models on DocVQA.
- Frozen visual question answering on text-heavy images.

### Controlled intervention

1. Cache model outputs, correctness labels and confidence scores.
2. Construct trace groups with equal numbers of delivered bits and different temporal loss patterns.
3. Match examples across groups by predicted confidence and aggregate error.
4. Introduce a predeclared reversal in the association between trace group and naturally difficult examples.
5. Reveal labels with a randomized audit probability and controlled delay.
6. Compare online decisions using identical review budgets.

This initial intervention explicitly tests the statistical mechanism. A subsequent experiment must establish that comparable dependence changes arise naturally from a realistic acquisition and communication process.

### Baselines

- Fixed confidence threshold.
- Split conformal deferral.
- Temperature-scaled deferral.
- Global ACI.
- Group-specific ACI.
- Sliding-window empirical risk ranking.
- CUSUM or another conventional change detector operating on semantic losses.
- Perfect-reception local classifier.
- Oracle deferral allocation.

### Immediate falsification conditions

Reject or narrow the proposal if:

- Realistic dependence changes are too small to detect with affordable audits.
- The environment changes more rapidly than reliable evidence accumulates.
- Group-specific ACI achieves lower cumulative regret at comparable false-alarm rates.
- A conventional change detector achieves equivalent guarantees and better adaptation.
- Complete semantic delivery removes the dependence entirely.
- The association exists only under artificially assigned channel groups.

---

## 6. Ideal dataset, independent unit and metrics

| Category | Recommended specification |
|---|---|
| Ideal dataset | Multi-environment speech recognition, mobile document capture or multimodal assistance |
| Independent unit | Session, route, speaker or acquisition episode |
| Primary metric | Cumulative abstention or deferral regret |
| Sequential validity | Probability of unjustified policy reversal |
| Adaptation metric | Detection delay following a persistent risk-order reversal |
| Safety metric | Number of incorrect automatic decisions before adaptation |
| Coverage metric | Rolling and worst-group automatic-decision coverage |
| Resource metric | Forward bits, audit labels and expert reviews per correct automatic decision |
| Mechanism diagnostic | Difference between group-specific risks at constant aggregate accuracy |

Temporal dependence must be addressed explicitly. Marginal risk ordering alone does not imply the conditional supermartingale assumption used above.

A block-level sequential formulation may be necessary for strongly correlated deployment sessions.

---

## 7. AI/source-side scope check

The sequential evidence concerns observed semantic prediction losses.

The adaptive intervention changes acceptance, abstention and expert allocation.

There is no inference of instantaneous channel noise parameters, hidden channel states or physical-layer transition probabilities.

**Scope fit: Very good.**

**Scientific risk: Moderate to high.** The primary risk is that the channel serves only as a weak proxy for source difficulty. The naturally occurring dependence needs convincing experimental evidence.

---

# Cross-proposal comparison

| Criterion | Q1 — Joint certificates | Q2 — Set-valued coding | Q3 — Sequential deferral |
|---|---|---|---|
| Main scientific object | Dependence between semantic errors | Geometry of semantic ambiguity | Evolution of relative semantic risk |
| AI decision | Prediction-set expansion | Representation and set construction | Assignment of expert review |
| Main imported field | Conformal inference | Statistical decision theory and source coding | Anytime-valid inference |
| Channel structure | Delay and evidence synchronization | Joint packet survival | Time-varying channel–risk dependence |
| Equal-mean-reliability intervention | Strong | **Very strong** | Strong |
| Explicit MDS comparison | Causal information bound | **Analytical reversal** | Perfect-delivery control |
| Vulnerability to simple recalibration | Moderate | Low in analytical witness | Moderate |
| Need for new encoder training | Optional | Eventually yes | No |
| First experiment cost | Low | Low | Low |
| Alignment with AI expertise | **Excellent** | Excellent | Very good |
| Communications identity | Strong | **Very strong** | Moderate |
| Potential theoretical depth | High | High | High |

---

# Recommended research prioritization

## First choice — Question 1

**Channel-conditioned simultaneous semantic certification under dependence shift.**

This is the best balance of AI expertise, statistical depth, experimental accessibility and a clear three-minute scientific story.

The decisive early result would demonstrate that two receiver conditions with matched marginal uncertainty have materially different complete-message risks.

A possible paper title is:

> **When Token Confidence Is Insufficient: Channel-Conditioned Conformal Prediction for Structured Semantic Communication**

The longer-term research opportunity is to establish when counterfactual channel replay can recover valid structured uncertainty estimates despite non-exchangeable channel deployment.

## Second choice — Question 2

**Risk-controlled semantic representation design for partially received messages.**

This has the strongest explicit communications mechanism and the cleanest equal-mean-reliability analytical reversal.

A possible paper title is:

> **Coding for Ambiguity Resolution: Risk-Controlled Semantic Representations Under Structured Packet Loss**

Its central research challenge is demonstrating scalable benefits beyond optimized conventional source coding and list decoding.

## Third choice — Question 3

**Anytime-valid reversal of channel-conditioned deferral policies.**

This is attractive if the research environment provides realistic temporal deployment data and delayed supervision.

A possible paper title is:

> **When Channel Reliability Misleads Semantic Decisions: Anytime-Valid Adaptation of Selective Deferral**

Its most important feasibility constraint is the amount of trustworthy feedback available relative to the rate of deployment change.

---

# Final recommendation for Round 2

I would advance **Questions 1 and 2 to independent falsification experiments** before committing to a full neural communication architecture.

They investigate complementary scientific questions.

- **Question 1:** How should the decoder certify uncertainty when the channel changes dependence between semantic errors?
- **Question 2:** How should the encoder represent semantic information when the channel changes which ambiguities survive transmission?

Both could ultimately support a unified 1–2 year research program:

> **Risk-controlled semantic communication under structured channel uncertainty.**

The strongest central claim to pursue is that **the joint structure of channel delivery determines which semantic distinctions should be transmitted and which semantic decisions can be safely certified, even at fixed average reliability and communication cost.**

That claim is falsifiable, explainable within three minutes, and directly connected to AI-side representation learning and uncertainty quantification.