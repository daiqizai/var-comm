# Round 3-B — Three counterintuitive channel-adaptive AI questions

I would prioritize these three anomalies because they arise from different mechanisms and have different relationships with optimal Bayesian inference.

| Priority | Research question | Intuition overturned | Survives unrestricted Bayesian inference? |
|---|---|---|---|
| **1** | Can improving the channel make an AI system purchase *more* verification before eventually purchasing less? | Better communication reduces computational intervention. | **Yes.** This is an optimal decision reversal. |
| **2** | Can receiving an additional independent, correctable sensor observation make inference worse, even after perfect calibration? | More successfully delivered evidence helps fusion. | **No.** It requires an irreversible AI fusion bottleneck. |
| **3** | Can two channels with identical reliability and identical delivered packet counts require different semantic representations? | Marginal channel quality determines which features deserve protection. | **Yes**, under a causal representation budget. |

The distinction matters. Question 1 concerns the **value of computation**, Question 2 concerns **information destruction inside AI architectures**, and Question 3 concerns **the interaction between channel dependence and semantic complementarity**.

All three witnesses below are first-principles constructions. I checked the finite calculations by enumeration. They are theoretical predictions, with no claim of empirical validation or literature novelty.

---

# Question 1 — Can better communication make AI verification more necessary?

## 1. Common intuition overturned and surprising phenomenon

**Research question**

> When does improving a communication channel increase the optimal frequency of expensive AI verification, even when the additional information never changes the ordinary classification decision?

Imagine an edge camera and a remote sensor independently classifying an event.

- On a terrible channel, the remote sensor is practically useless. Trust the camera.
- On a moderately good channel, the remote sensor becomes credible enough to create meaningful disagreements. Purchase expensive verification.
- On an excellent channel, the remote sensor becomes sufficiently trustworthy to resolve those disagreements itself.

The resulting optimal computational policy is **low–high–low** as communication quality improves.

The stronger anomaly is that the intermediate channel can have **zero additional value for ordinary classification accuracy** while having strictly positive value for verification decisions.

This gives a concrete scientific question beyond ordinary confidence-based early exiting.

**Can information be valuable primarily because it reveals when another AI model should be invoked?**

## 2. Full L2 observability table

| Component | Specification |
|---|---|
| Task | Binary classification of latent event \(Y\), with uniform prior. |
| Sender observes | A noisy observation \(X\) with accuracy \(0.96\). It never observes \(Y\), the receiver's observation, or the realized channel state. |
| Receiver initially observes | An independent local observation \(L\) with accuracy \(0.8\). |
| Channel model | Three binary transmissions through independent bit flips conditional on a common block state \(p\in\{0.48,0.38,0.02\}\). Each state is equally likely. |
| Timing | At \(t_0\), observations are generated. At \(t_1\), the sender transmits three bits. At \(t_2\), the receiver observes the received bits and current channel state. At \(t_3\), it makes its verification decision. |
| AI decision | Predict locally, use the remote evidence to predict, or invoke an expensive verifier. |
| Wrong-decision cost | Incorrect prediction costs 1. Verification costs \(c=0.25\), including its expected residual error. |
| Feedback cost | Zero. The channel state is receiver-side information. |
| Causality | The verification result is unavailable before verification is purchased. Labels are available only for offline evaluation. |

The binary channel can be implemented as hard-decision AWGN with different noise levels.

## 3. Minimal mathematical witness

### Step A — Derive the verification region

Let the remote majority vote have conditional accuracy \(s\), accounting for the received vote pattern and channel quality.

When the local and remote predictions disagree, their respective unnormalized posterior probabilities are

\[
P(\text{local correct},D)=0.8(1-s),
\]

\[
P(\text{remote correct},D)=0.2s.
\]

The minimum conditional classification risk is therefore

\[
r_D(s)=
\frac{\min\{0.8(1-s),0.2s\}}
{0.8(1-s)+0.2s}.
\]

Verification is optimal exactly when

\[
r_D(s)>0.25.
\]

Solving gives

\[
\boxed{\frac47<s<\frac{12}{13}}.
\]

Thus, verification occurs inside an intermediate reliability interval.

Both extremely weak and extremely strong remote evidence fall outside it.

### Step B — Include equal-bit forward FEC

Use the three-bit repetition code

\[
X\longmapsto(X,X,X).
\]

This is also the binary \([3,1,3]\) MDS code.

Let \(k\in\{2,3\}\) denote the majority size among the received bits. The posterior accuracy of that majority as an estimate of \(Y\) is

\[
s_k(p)=
0.04+
0.92
\frac{(1-p)^kp^{3-k}}
{(1-p)^kp^{3-k}+p^k(1-p)^{3-k}}.
\]

The resulting exact predictions, rounded for display, are:

| Channel crossover \(p\) | Unanimous accuracy \(s_3\) | Split-vote accuracy \(s_2\) | Optimal verification frequency | Total Bayes risk |
|---|---:|---:|---:|---:|
| 0.48 | 0.5550 | 0.5184 | **0%** | 0.20000 |
| 0.38 | 0.7878 | 0.6104 | **40.25%** | 0.16815 |
| 0.02 | 0.9600 | 0.9416 | **0%** | 0.04109 |

At \(p=0.38\), both remote accuracies remain below the local accuracy of \(0.8\).

Consequently, the unverified Bayes classifier **always follows the local observation**. Its error remains exactly \(0.2\).

Nevertheless, communication reduces verification-aware risk from \(0.2\) to approximately \(0.16815\).

That is the central anomaly.

### Step C — Challenge it with the optimal static encoder and decoder

A binary source mapped into three transmitted bits has two codewords. Up to permutations and bit complements, every deterministic encoder is characterized by their Hamming distance \(d\in\{0,1,2,3\}\).

This includes encoders that use constant bits to help infer channel quality.

Enumerating all received words and local observations gives:

| Codeword distance | Optimal risk with channel state | Optimal risk without explicit channel state |
|---:|---:|---:|
| 0 | 0.200000 | 0.200000 |
| 1 | 0.148253 | 0.157702 |
| 2 | 0.140407 | 0.150040 |
| 3 | **0.136414** | **0.149293** |

The state-blind baseline may infer channel quality from the received pattern and implement any decision rule.

The remaining channel-adaptation benefit is

\[
\boxed{0.149293-0.136414=0.012879.}
\]

Randomized encoding cannot improve the optimum because the expected risk of a randomized encoder with a fixed decoder is a mixture of deterministic-encoder risks.

**Why this survives coding:** even optimal forward coding leaves a posterior distribution over the task. The economic value of verification depends non-monotonically on that distribution.

**Bayesian boundary:** total optimal risk decreases with channel quality, as expected. The non-monotonic quantity is the optimal use of computation.

## 4. Competing mechanisms and discriminating intervention

### H1 — Credible disagreement

Verification is valuable when two independently informative sources conflict, and neither dominates sufficiently to settle the decision.

The channel changes the relative credibility of the two observations.

### H2 — Communication-induced uncertainty

The verifier is predominantly responding to uncertainty in the remote decoder itself. Increased corruption should produce more verification.

### Discriminating intervention

Hold the remote channel, messages and decoder fixed. Change local-model accuracy from \(0.8\) to \(0.5\).

Under H1, the verification curve should change substantially. At the weakest channel, both observations now provide insufficient evidence, so verification becomes optimal almost everywhere.

Under H2, the remote uncertainty distribution remains unchanged, so its predicted verification pattern should remain approximately unchanged.

The key measurement is the interaction between **local competence and channel quality**.

## 5. Cheapest falsification probe and lethal baselines

Start with a synthetic binary simulator. The entire witness requires only three channel states, eight received words and two local observations.

Then substitute independently trained small and large classifiers.

| Lethal baseline | What it tests |
|---|---|
| Equal-bit forward repetition FEC | Whether error correction eliminates the effect. |
| MDS coding | Already included through the \([3,1,3]\) code. |
| Best static policy | Arbitrary state-blind receiver mapping with jointly optimized encoder. |
| Temperature scaling | Whether the apparent reversal comes from ordinary confidence miscalibration. |
| Conformal risk control | Whether calibrated selective prediction reproduces the effect without a specialized learned controller. |
| Optimal unconstrained three-bit coding | Exhaustive enumeration over codeword distances. |
| Perfect Bayesian receiver | Establishes that the reversal is genuine even with correct posterior inference. |

**Kill criteria**

- Kill the theoretical mechanism if the non-monotonic verification pattern disappears under exact posterior inference in the proposed witness.
- Kill the broader research direction if realistic imperfect verifiers eliminate the intermediate verification region across plausible cost ranges.
- Kill a proposed neural controller contribution if a calibrated analytic threshold consistently achieves the same risk at the same computational cost.

The last outcome would preserve the scientific finding while weakening the case for a complicated algorithm.

## 6. Ideal dataset, independent statistical unit and metrics

**Ideal dataset:** synchronized acoustic and vibration recordings of machine faults, with independent inspection outcomes and a more expensive diagnostic model.

The task naturally supports multiple noisy sources, disagreement, verification and asymmetric computation costs.

| Item | Choice |
|---|---|
| Independent statistical unit | Machine or independently occurring fault episode, with machine-level train/test separation. |
| Primary metric | Expected classification loss plus verification cost. |
| Secondary metrics | Verification frequency, unverified accuracy, selective risk, compute latency. |
| Signature metric | Height and location of the interior verification maximum. |
| Critical analysis | Whether communication reduces decision risk in regions where ordinary classification accuracy is unchanged. |

**Why it deserves 1–2 years:** the research target is a general characterization of when channel improvement increases the marginal value of computation, including imperfect experts, multiclass ambiguity, heterogeneous model costs and finite deadlines.

---

# Question 2 — Can correctly received independent evidence be harmful after perfect calibration?

## 1. Common intuition overturned and surprising phenomenon

**Research question**

> When should a receiver deliberately erase a successfully received, independently informative observation before feeding it into a frozen AI fusion model?

Consider a receiver with two relatively accurate local observations and three weaker remote sensors.

The deployed fusion architecture pools all available votes into a single count. It knows how many observations arrived, but loses their individual identities during fusion.

The surprising prediction is:

- Receive one remote packet — use it.
- Receive two remote packets — deliberately discard one.
- Receive three remote packets — use all three.

Every remote observation is independently informative. There are no duplicate observations, adversarial packets or erroneous packet decodes.

The problem arises because the fusion operation can destroy distinctions that become important when the channel changes the composition of received evidence.

This is potentially relevant to frozen multimodal models, mean-pooled distributed embeddings, quantized fusion and permutation-invariant sensor networks.

## 2. Full L2 observability table

| Component | Specification |
|---|---|
| Task | Binary inference of uniform latent label \(Y\). |
| Sender observes | Each of three physically separate sensors observes one private noisy vote \(X_i\), independently correct with probability \(0.70\) conditional on \(Y\). |
| Receiver initially observes | Two independent local votes \(L_1,L_2\), each correct with probability \(0.75\). |
| Channel model | Three packet-erasure links. Exactly \(N\in\{1,2,3\}\) packets arrive, with surviving identities uniform conditional on \(N\). |
| Timing | Sensors transmit simultaneously at \(t_0\). At \(t_1\), the receiver observes the erasure mask. At \(t_2\), a mask-dependent admission policy selects packets. At \(t_3\), irreversible pooling and classification occur. |
| AI decision | Which successfully delivered observations enter the frozen fusion model. |
| Architectural constraint | The fusion model exposes only the total positive-vote count and observation count. The downstream classifier can be arbitrarily calibrated. |
| Wrong-decision cost | Unit misclassification loss. |
| Feedback cost | Zero. All admission decisions are receiver-side. |
| Causality | Admission is based on the erasure mask, before inspecting packet values. No sender knows future delivery outcomes. |

The architecture constraint is essential and experimentally testable.

## 3. Minimal mathematical witness

### Step A — Receive one remote observation

Use the majority of the two local observations and one remote observation.

An error occurs when both locals are wrong, or when they disagree and the remote observation is wrong.

\[
R_1
=
0.25^2
+
2(0.75)(0.25)(0.30).
\]

Therefore,

\[
\boxed{R_1=0.175.}
\]

This is also the full-information Bayes risk with those observations.

### Step B — Receive two remote observations

The frozen model now pools four observations.

Even with exact posterior calibration of the pooled count, a two-versus-two tie is ambiguous by symmetry.

The resulting error is

\[
\begin{aligned}
R_2
={}&0.25^2(1-0.5\cdot0.70^2)\\
&+2(0.75)(0.25)(0.30)\\
&+0.75^2(0.5\cdot0.30^2)\\
={}&0.185.
\end{aligned}
\]

Hence,

\[
\boxed{R_2>R_1.}
\]

Receiving a second independent observation increases classification error by one percentage point.

The reason becomes visible in two events:

| Event | Probability conditional on the true label |
|---|---:|
| Both local observations correct, both remote observations wrong | \(0.75^2 0.30^2=0.050625\) |
| Both local observations wrong, both remote observations correct | \(0.25^2 0.70^2=0.030625\) |

The pooled representation maps both events to the same count.

Their probabilities differ. A receiver retaining source identity can exploit that difference.

The calibrated pooled classifier cannot.

### Step C — Receive three remote observations

With five votes, majority classification produces

\[
\begin{aligned}
R_3={}&
0.25^2(1-0.70^3)\\
&+2(0.75)(0.25)
\left[3(0.30)^2(0.70)+(0.30)^3\right]\\
&+0.75^2(0.30)^3\\
={}&0.13725.
\end{aligned}
\]

The complete prediction is therefore:

| Successfully delivered remote observations | Use all available observations | Optimal admission | Resulting error |
|---:|---:|---|---:|
| 1 | 0.17500 | Keep 1 | 0.17500 |
| 2 | **0.18500** | **Keep 1** | **0.17500** |
| 3 | 0.13725 | Keep 3 | 0.13725 |

The optimal policy deliberately erases information at the intermediate channel state.

### Step D — Challenge the effect with static coding

Suppose each sender can apply any deterministic one-bit encoding to its private binary observation.

Each encoder can transmit its observation, invert it or transmit a constant. The two constant choices are equivalent after conditioning on the known encoder and erasure mask.

There are therefore \(3^3=27\) relevant distributed encoding configurations.

For equally likely \(N=1,2,3\), exhaustive enumeration with an optimal post-pooling Bayesian decoder gives:

| Static transmission strategy | Mean error |
|---|---:|
| Three truthful senders | **0.165750** |
| Two truthful senders, one constant | 0.187778 |
| One truthful sender, two constants | 0.200000 |
| Always retain one available remote vote | 0.175000 |
| Best of all 27 static encoder configurations, pooling all arrivals | **0.165750** |
| Channel-dependent packet admission | **0.162417** |

The average improvement is modest in this deliberately small witness. Its significance is that the direction of the effect is exact and survives optimal calibration and distributed static encoding.

There is an even stronger conditional result. With exactly two uniformly selected survivors, optimizing over all 27 static encoders gives minimum error \(0.178333\), still above \(0.175\) achieved by adaptive admission.

### Why forward FEC and MDS do not trivially eliminate it

Each sensor already transmits its complete private binary observation. A surviving packet is decoded perfectly. A lost packet undergoes whole-packet erasure.

Within-link forward coding cannot repair the subsequent pooling operation.

Cross-sensor MDS requires joint access to source observations or an additional coordination channel. Neither is available in this distributed model.

A centralized encoder with access to all observations would constitute a meaningful stronger baseline, but it changes the information structure.

### The fatal Bayesian boundary

Give the receiver separate local and remote counts.

It can use the log-likelihood ratio

\[
\Lambda=
(2K_L-2)\log 3+
(2K_R-N)\log(7/3).
\]

With two remote observations,

\[
R_2^{\text{full Bayes}}=0.175.
\]

Consequently,

\[
R_2^{\text{full Bayes}}\le R_1.
\]

The anomaly disappears.

**The research opportunity exists precisely because deployed AI architectures often discard information before their final decision layer.** The witness establishes no fundamental benefit from discarding evidence for an unrestricted receiver.

## 4. Competing mechanisms and discriminating intervention

### H1 — Irreversible evidence aliasing

Pooling maps observations with different posterior probabilities into the same internal representation.

The channel controls how frequently these collisions occur.

### H2 — Ordinary confidence miscalibration

The fusion network retains sufficient information, but its confidence estimate or decision threshold is poorly calibrated for different packet counts.

### Discriminating intervention

Compare three representations on exactly the same received samples:

1. A single pooled count with learned calibration.
2. A single pooled count with oracle posterior calibration.
3. Two separate counts preserving local versus remote provenance, with oracle calibration.

| Prediction | H1 | H2 |
|---|---|---|
| Oracle calibration removes the degradation | No | Yes |
| Restoring source provenance removes the degradation | Yes | Possibly |
| Identical pooled representations contain different optimal labels | Yes | No, if sufficient information was retained |

The witness specifically predicts H1.

The deeper research target is whether the same mechanism appears in realistic continuous embeddings and frozen neural fusion architectures.

## 5. Cheapest falsification probe and lethal baselines

Begin with the exact five-vote experiment. Then replace votes with continuous sensor embeddings and freeze the aggregation module.

| Lethal baseline | What it tests |
|---|---|
| Equal-bit forward FEC | Whether channel decoding errors created the anomaly. |
| Per-source MDS or repetition under whole-block erasures | Whether local redundancy changes the result. |
| Centralized cross-source MDS genie | How much depends on the distributed observation constraint. |
| Best static encoding, admission budget and packet-priority policy | Whether a fixed configuration captures the gain. |
| Temperature scaling conditioned on packet count | Ordinary confidence mismatch. |
| Conformal calibration conditioned on packet count | Whether selective risk can be controlled without changing admission. |
| Oracle post-pooling Bayesian decoder | The strongest possible calibration of the existing representation. |
| Source-aware unconstrained fusion | The architectural upper bound and intended mechanism test. |

**Kill criteria**

- Kill the aliasing explanation if oracle calibration of the original pooled representation removes the degradation.
- Kill the practical algorithmic direction if adding a negligible-cost source identifier or separate pooling branch consistently dominates adaptive admission.
- Kill the broader anomaly claim if it appears only at exact discrete ties and vanishes immediately under continuous observations, perturbations or realistic neural aggregation.

That third test is particularly important. The binary example establishes existence, not prevalence.

## 6. Ideal dataset, independent statistical unit and metrics

**Ideal dataset:** synchronized recordings from multiple heterogeneous wearable or industrial sensors observing the same underlying event, with at least two sensor quality classes.

An especially useful configuration would include a frozen model originally trained with complete sensor availability.

| Item | Choice |
|---|---|
| Independent statistical unit | Participant, machine or independently generated event, depending on application. |
| Primary metric | Classification risk conditioned on the delivery mask. |
| Secondary metrics | Calibration error, retained packet count, risk after deliberate deletion. |
| Mechanism metric | Variation in the full-information posterior among samples mapped to the same or nearby pooled representations. |
| Signature metric | Frequency and magnitude of cases where adding a successfully decoded independent observation increases risk. |

A useful theoretical quantity would be

\[
\Delta_{\text{alias}}(m)
=
R^*(Z_m)-R^*(X_m),
\]

where \(X_m\) is the full received evidence and \(Z_m\) is its irreversible fused representation under mask \(m\).

The question becomes whether channel-conditioned admission can predict and suppress increases in this gap.

**Why it deserves 1–2 years:** potentially, it connects communication-dependent missing modalities with representation sufficiency and irreversible AI computation. Its main risk is that a simple architectural repair may render adaptive deletion unnecessary.

---

# Question 3 — Can identical packet reliability require opposite semantic representations?

## 1. Common intuition overturned and surprising phenomenon

**Research question**

> If every subchannel has identical delivery probability, and exactly the same number of packets always arrive, can channel dependence alone reverse which semantic feature an AI system should compute and retain?

Consider a streaming system that must compress an early observation into a single binary feature before discarding its raw buffer.

Later, four distributed sensors may provide additional evidence. The system will subsequently receive a question about one of four attributes.

Two possible communication environments have identical marginal reliability:

- In environment I, sensors \(A,B\) arrive together or sensors \(C,D\) arrive together.
- In environment II, sensors \(A,C\) arrive together or sensors \(B,D\) arrive together.

Every sensor succeeds exactly half the time.

Exactly two packets always arrive.

Nevertheless, the optimal early feature changes:

\[
\boxed{
\text{Environment I: } A\oplus C
}
\]

\[
\boxed{
\text{Environment II: } A\oplus B
}
\]

Moreover, if the channel environment is unknown when the feature must be computed, the optimal static representation becomes simply \(A\).

Thus the system switches between two relational features, while the best channel-blind strategy abandons relational representation entirely.

## 2. Full L2 observability table

| Component | Specification |
|---|---|
| Task | Predict a subsequently requested binary attribute or defer. |
| Early observation | An AI feature extractor observes four independent uniform binary cues \(X=(A,B,C,D)\). |
| Ground truth | Attribute \(Y_i=X_i\oplus E_i\), with independent \(P(E_i=1)=0.1\). The cues are informative proxies, not ground truth. |
| Remote senders | Sender \(i\) observes only \(Z_i=X_i\oplus W_i\), with independent \(P(W_i=1)=0.05\). |
| Receiver at \(t_0\) | Knows the current channel regime from previously available link information. It does not know the future delivery mask or query. |
| Early AI decision at \(t_1\) | Choose a binary feature \(U=f(X)\) to retain. The raw observation is then unavailable. |
| Channel at \(t_2\) | Four binary packet-erasure links with correlated delivery outcomes. Exactly two packets arrive. |
| Receiver at \(t_3\) | Observes \(U\), delivery mask and received observations. The query \(J\) is revealed with probabilities \((0.4,0.3,0.2,0.1)\). |
| Final AI decision | Predict \(Y_J\) or defer. |
| Wrong-decision cost | Incorrect classification costs 1. Deferral costs \(0.42\). |
| Feedback cost | Zero when the feature extractor is receiver-local. A split implementation requiring regime feedback would need one additional control bit, which must be separately budgeted. |

The early feature constraint can represent a streaming memory limit, a one-bit communication interface or an irreversible low-cost feature computation.

## 3. Minimal mathematical witness

### Step A — Construct two channels with exactly matched reliability

| Channel | Delivery mask with probability \(1/2\) | Other mask with probability \(1/2\) |
|---|---|---|
| I | \(AB\) | \(CD\) |
| II | \(AC\) | \(BD\) |

Both satisfy

\[
P(i\text{ delivered})=\frac12
\]

for every sensor, and

\[
N_{\text{delivered}}=2
\]

with probability one.

They have the same aggregate packet throughput and marginal erasure-channel capacities. Their joint erasure distributions differ.

### Step B — Simplify the final classification risk

Let \(e\) denote the posterior error probability for predicting the underlying cue \(X_J\).

The true attribute prediction error is

\[
P(\hat Y_J\ne Y_J)=0.1+0.8e.
\]

The deferral cost satisfies

\[
0.42=0.1+0.8(0.4).
\]

Therefore the optimal risk can be written as

\[
R=0.1+0.8R_X,
\]

where

\[
R_X=\mathbb E[\min(e,0.4)].
\]

This lets us calculate everything in cue space.

### Step C — Environment I favors \(A\oplus C\)

The receiver retains

\[
U=A\oplus C.
\]

Under either possible delivery mask, exactly one of \(A,C\) arrives.

Consequently, both attributes can be inferred with error \(0.05\), using the retained parity and the noisy arriving cue.

Their combined query probability is \(0.6\).

The attributes \(B,D\), with combined query probability \(0.4\), are each available half the time. Their average normalized risk is

\[
\frac12(0.05)+\frac12(0.4)=0.225.
\]

Therefore,

\[
R_X^{\mathrm I}(A\oplus C)
=
0.6(0.05)+0.4(0.225)
=
\boxed{0.12}.
\]

### Step D — Environment II favors \(A\oplus B\)

Now the pair guaranteed to be separated is \(A,B\).

Their combined query probability is \(0.7\).

Therefore,

\[
R_X^{\mathrm{II}}(A\oplus B)
=
0.7(0.05)+0.3(0.225)
=
\boxed{0.1025}.
\]

### Step E — The best channel-blind representation

Retaining \(A\) directly gives zero cue error whenever attribute \(A\) is queried.

The remaining attributes have combined probability \(0.6\), each with average normalized risk \(0.225\).

Thus,

\[
R_X(A)=0.6(0.225)=\boxed{0.135}.
\]

This is independent of the channel regime.

The complete comparison is:

| Retained representation | Channel I normalized risk | Channel II normalized risk | Equal-mixture risk |
|---|---:|---:|---:|
| \(A\) | 0.1350 | 0.1350 | **0.13500** |
| \(A\oplus C\) | **0.1200** | 0.2250 | 0.17250 |
| \(A\oplus B\) | 0.2250 | **0.1025** | 0.16375 |
| Regime-adaptive representation | **0.1200** | **0.1025** | **0.11125** |

Returning to the actual task loss,

\[
R_{\text{static}}=0.1+0.8(0.135)=0.208,
\]

\[
R_{\text{adaptive}}=0.1+0.8(0.11125)=0.189.
\]

The absolute risk reduction is

\[
\boxed{0.019}.
\]

### Step F — Challenge it with optimal unconstrained one-bit representation coding

There are exactly

\[
2^{2^4}=65,536
\]

Boolean functions of four binary inputs.

We can therefore optimize over every possible one-bit representation, including nonlinear encoders, majority functions, lookup tables and arbitrary task-specific coding.

For a candidate encoder \(f\), mask \(m\), received observations \(z\) and query \(i\), define the joint masses

\[
a_b=P(X_i=b,U=u,Z_m=z\mid m).
\]

The optimal normalized loss contribution is

\[
\min\{a_0,a_1,0.4(a_0+a_1)\}.
\]

A reproducible enumeration is:

```python
for f in all_65536_boolean_functions:
    for regime in [I, II]:
        risk = 0
        for mask in regime.masks:
            for query in range(4):
                for u in [0, 1]:
                    for z in all_received_bit_patterns(mask):
                        a0, a1 = joint_masses(f, mask, query, u, z)
                        risk += (
                            0.5 * query_probability[query]
                            * min(a0, a1, 0.4 * (a0 + a1))
                        )
        save(f, regime, risk)
```

Here `joint_masses` sums over the 16 equally likely cue vectors and uses the independent remote noise probability \(0.05\).

The exact enumeration gives:

| Optimization problem | Globally optimal representation, up to output complement | Minimum normalized risk |
|---|---|---:|
| Channel I | \(A\oplus C\) | 0.1200 |
| Channel II | \(A\oplus B\) | 0.1025 |
| Equal mixture, static encoder | \(A\) | 0.1350 |

Each optimum is unique up to complementing the stored bit.

This rules out an undiscovered static nonlinear one-bit representation that matches the adaptive policy.

### Why ordinary forward FEC and MDS cannot trivially remove it

The distributed remote senders each possess a private observation. Each already transmits its entire binary observation.

The missing evidence is generated at geographically separate sources.

A conventional joint MDS encoder would require one transmitter to possess those separate observations before transmission. The early feature extractor does not observe the future remote noise realizations.

Furthermore, the enumeration already optimizes over every one-bit feature of the early observation, including parity coding.

**Important boundary:** if the receiver can retain all four early cues, or wait until the arrival mask is revealed before computing its feature, the representation-selection problem fundamentally changes.

The result depends on an irreversible early AI decision under a fixed representation budget.

## 4. Competing mechanisms and discriminating intervention

### H1 — Conditional semantic complementarity

A feature becomes valuable when future evidence is likely to supply its complementary component.

Marginal delivery probabilities are insufficient because the usefulness of a relational feature depends on joint arrival events.

### H2 — Marginal importance and reliability

Feature selection is primarily determined by individual attribute importance, expected channel quality and average task relevance.

Under this hypothesis, \(A\) should remain dominant because it has the highest query probability and every channel has equal marginal reliability.

### Discriminating intervention

Change only the correlation structure of erasures, continuously interpolating between the two channel regimes:

\[
P_\lambda(m)
=
\lambda P_{\mathrm I}(m)
+
(1-\lambda)P_{\mathrm{II}}(m).
\]

For every value of \(\lambda\):

- Individual packet success probabilities remain \(0.5\).
- Exactly two packets arrive.
- Query frequencies remain unchanged.
- Source observations and noise remain unchanged.

H1 predicts a change in the optimal representation as \(\lambda\) varies.

H2 predicts no systematic change.

The finite witness further predicts that the optimal representation must pass through a region favoring a non-relational feature, because \(A\) is uniquely optimal at the equal mixture.

## 5. Cheapest falsification probe and lethal baselines

Start with exhaustive Boolean enumeration. Then introduce a small learned streaming encoder with a strict binary bottleneck.

| Lethal baseline | What it tests |
|---|---|
| Equal-bit forward FEC | Whether ordinary per-link protection explains the improvement. |
| Per-source MDS | Whether feasible distributed redundancy removes the advantage. |
| Joint-source MDS genie | The value of relaxing source separation. |
| Best static semantic representation | Exhaustive optimization over all 65,536 Boolean functions. |
| Marginal-CSI adaptive encoder | Whether individual delivery probabilities suffice. |
| Temperature and conformal calibration | Whether downstream uncertainty correction substitutes for representation adaptation. |
| Optimal unrestricted Bayesian decoding | Already included in the witness. |
| Optimal one-bit coding | Already included in the enumeration. |
| Delayed encoding genie | Measures how much of the effect comes from irreversible timing. |

**Kill criteria**

- Kill the correlation mechanism if an encoder observing only marginal reliability achieves the same risk across genuinely different joint erasure distributions.
- Kill practical relevance if small increases in memory or coding budget eliminate the gain across realistic tasks.
- Kill any claimed advantage over ordinary coding if a feasible equal-budget distributed code reproduces the gain without channel-regime information.
- Kill the implementation direction if the cost of obtaining and communicating the regime forecast exceeds its decision value.

## 6. Ideal dataset, independent statistical unit and metrics

**Ideal dataset:** asynchronous multi-sensor industrial monitoring with downstream queries that are revealed after observation acquisition.

An example would be a manufacturing process where an early inspection station observes multiple quality attributes, while later distributed sensors provide partial measurements. The eventual diagnostic query depends on downstream inspection needs.

The key properties are causal observation order, heterogeneous semantic attributes and naturally or experimentally correlated missing measurements.

| Item | Choice |
|---|---|
| Independent statistical unit | Production item or independent process episode, grouped by production run where necessary. |
| Primary metric | Expected query-weighted prediction and deferral loss. |
| Secondary metrics | Representation bits, deferral rate, latency, regime-estimation cost. |
| Signature metric | Change in optimal representation under marginal-preserving erasure-correlation interventions. |
| Mechanism metric | Reduction in conditional task uncertainty contributed by the retained feature given future arrivals. |
| Generalization test | Previously unseen joint erasure distributions with familiar marginal reliabilities. |

**Why it deserves 1–2 years:** the research could establish when marginal channel adaptation is fundamentally insufficient for task-oriented streaming representations, and determine which statistics of joint availability actually matter.

---

# Comparative assessment

| Criterion | Q1 — Verification reversal | Q2 — Harmful evidence | Q3 — Representation reversal |
|---|---|---|---|
| Three-minute explainability | Excellent | Excellent | Good |
| Direct AI decision emphasis | Excellent | Excellent | Good |
| Channel-adaptation necessity | Strong | Strong under architectural constraints | Very strong |
| Exact mathematical witness | Strong | Strong | Strong |
| Resistance to optimal static policies | Strong | Moderate | Strong |
| Resistance to unrestricted Bayesian inference | Strong | Deliberately fails | Strong under fixed memory |
| Risk of becoming purely a coding paper | Low | Low | Moderate |
| Risk of disappearing in realistic experiments | Moderate | High | Moderate |
| Cheapest initial experiment | Extremely cheap | Extremely cheap | Extremely cheap |

## My recommendation

**Lead with Question 1.**

Its strongest scientific statement is:

> Communication can be worthless for improving the immediate prediction while being valuable for deciding whether to purchase additional intelligence.

That is an unusually clean Layer 2 phenomenon. It survives exact Bayesian inference, optimal forward coding and a strong static baseline. It also gives the advisor a clear channel-adaptive variable and the researcher a fundamentally AI-side decision problem.

**Keep Question 3 as the mathematically ambitious alternative.** Its advantage is that channel dependence changes the globally optimal representation despite identical marginal reliability and packet throughput.

**Treat Question 2 as the high-risk empirical discovery project.** Its greatest potential contribution would be demonstrating that real frozen AI architectures systematically turn improvements in communication into degradation of inference through irreversible representation loss. Its first experiment should attempt to eliminate that effect as aggressively as possible.