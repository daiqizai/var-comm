# Round 17 · Panel C — Independent divergence

I would advance three problems built around different consequences of channel variation.

| Rank | Research problem | AI decision that changes | Analytical gain |
|---|---|---|---:|
| **1** | Non-successively-refinable semantic transmission | Which semantic prediction to encode | **≥13.03 pp** |
| **2** | Channel-conditioned inference from missing evidence | Which joint event hypothesis to accept | **20.00 pp** |
| **3** | Correlation-aware active visual acquisition | Which visual measurement to request | **9.96 pp** |

These are analytical constructions under explicit distributions. The gains are predictions to falsify on public data and real communication traces. I have performed no external lookup, workspace inspection, repository operation, or GPU experiment.

## Common experimental contract

All three proposals use the following rules.

- **Causal CSI.** Let \(H_t\) contain existing application packet outcomes, ACKs, timestamps and any associated observations actually available before the decision. Every comparator receives the same causally available history. No additional pilots.
- **Matched communication.** Account for payload, headers, feedback, action identifiers, retransmissions and unused capacity. An extra packet carrying a seemingly negligible semantic flag counts.
- **Universal baseline.** Train a single model over the entire channel distribution, including history, missingness masks and the complete available action space.
- **Coding baseline.** Include GF(256) Reed–Solomon/MDS, systematic coding, repetition, progressive representations and channel-aware selection among them.
- **Timing baseline.** Include buffered inference using all eventually available evidence and a fast 1–4-step model. None of the three analytical gains depends on forcing the receiver to start inference early.
- **Evaluation.** Use held-out channel sessions, paired task instances, session-block bootstrap confidence intervals and preregistered metrics.

An important distinction applies throughout. **An unrestricted universal model with identical information and actions can learn the Bayes-optimal adaptive policy.** Consequently, the analytical margins below establish the value of changing an AI decision. They cannot establish an intrinsic advantage for a specialized neural architecture over an equally capable universal policy.

---

# C1. When should a sender abandon semantic refinement entirely?

**Research direction:** Channel-adaptive selection between incompatible semantic representations.

### 1. Phenomenon and three-minute scientific question

Imagine a remote inspection camera producing three semantic fields.

- \(A\) identifies an object's operational category.
- \(B,C\) jointly identify its exact specification.

The receiving application needs both predictions, with greater importance assigned to the complete specification. Knowing half the specification has no operational value.

Under unreliable communication, transmitting the category is useful. Under reliable communication, the sender should sacrifice the category and transmit the complete specification.

**Scientific question.** Can predicted channel reliability change which semantic information an AI system should extract and transmit, even when the strongest progressive representation is available?

| Required element | Specification |
|---|---|
| Who observes what | Sender observes the image and previous application ACK history. Receiver observes delivered semantic packets. |
| When | The sender commits both payloads before their current delivery outcomes are known. |
| AI decision | Activate the category representation or the complete-specification representation. |
| Wrong-decision cost | \(L=\frac13\mathbf1[\hat A\ne A]+\frac23\mathbf1[(\hat B,\hat C)\ne(B,C)]\). |

The irreversible action is discarding semantic information before transmission.

### 2. Exact analytical margin and phase boundary

Let \(A,B,C\) be independent uniform symbols from an alphabet of size \(q=256\).

There are two one-symbol payload opportunities. The first succeeds, and the second succeeds with causal conditional probability

\[
p=P(D_2=1\mid H_t).
\]

The idealized history distribution contains equally frequent regimes with \(p=0.1\) and \(p=0.9\).

Define utility \(U=1-L\).

**Action R — retain the category.** Send \(A,B\). Guess any missing fields.

\[
U_R(p)=\frac13+\frac23\left(\frac{1-p}{q^2}+\frac{p}{q}\right).
\]

**Action F — transmit the complete specification.** Send \(B,C\).

\[
U_F(p)=\frac{1}{3q}+\frac23\left(p+\frac{1-p}{q}\right).
\]

Their exact crossover is

\[
\boxed{p^*=\frac{q-2}{2(q-1)}=0.49804.}
\]

| Predicted delivery probability | Retain category | Complete specification | Preferred |
|---|---:|---:|---|
| 0.1 | 33.36% | 7.03% | R |
| 0.9 | 33.57% | 60.16% | F |

The adaptive policy achieves

\[
U_{\rm adapt}=46.7583\%.
\]

#### Can an arbitrary hybrid representation defeat this?

Consider any fixed two-symbol representation, including nonlinear learned codes.

Let \(a\) denote full-packet category accuracy, and \(b\) denote full-packet specification accuracy.

There are \(q^3\) source triples and only \(q^2\) transmitted codewords. Correctly recovering both predictions identifies the entire triple. Therefore,

\[
a+b\leq 1+\frac1q.
\]

With only one delivered symbol, exact specification accuracy cannot exceed \(1/q\).

At pooled reliability \(\bar p=0.5\),

\[
U_{\rm fixed}
\leq \frac13+\frac{2}{3q}
=33.59375\%.
\]

Consequently,

\[
\boxed{U_{\rm adapt}-U_{\rm fixed}\geq13.1645\ {\rm pp}.}
\]

Even granting the fixed representation history-dependent packet permutation, including payload-dependent ordering, the joint observations across two orderings have at most \(2q^2\) possibilities. The corresponding relaxed bound becomes

\[
U_{\rm permutation}\leq\frac13+\frac1q,
\]

leaving **at least 13.03 pp**.

This is a structural incompatibility between semantic objectives. The preferred transmitted information changes from \(\{A,B\}\) to \(\{B,C\}\).

### 3. Competing explanations

**H1 — Semantic incompatibility.** The channel changes which task-relevant sufficient statistic is worth preserving. Any fixed bottleneck representation incurs substantial regret.

**H2 — Representation weakness.** Ordinary progressive models waste capacity. A learned universal representation, unequal error protection or sufficiently effective hybrid code eliminates the observed advantage.

### 4. Decisive single-variable intervention

Hold fixed the images, packet outcomes, total bytes and marginal second-packet success probability.

Manipulate only the predictive relationship between prior application history and the upcoming packet outcome.

- In the aligned condition, history predicts the two reliability regimes.
- In the decorrelated condition, matched history blocks are reassigned independently of upcoming outcomes.

Train and evaluate causal history estimators in both conditions. The realistic experiment must estimate \(p\) from traffic, with no true channel-state label supplied at inference.

The predicted gain should follow the probability of crossing \(p^*\).

### 5. Deadliest baselines and KILL criteria

**Baselines**

- Jointly trained universal semantic encoder with history-conditioned heads.
- Arbitrary two-byte learned bottleneck with independent reconstruction heads.
- Progressive residual representation.
- GF(256) MDS, systematic coding, repetition and adaptive unequal protection.
- Optimal packet permutation of fixed semantic content.
- Buffered receiver with fast distilled inference.

**Preregistered KILL**

- Kill the semantic-selection hypothesis if the best fixed-content hybrid comes within **3 pp** of the adaptive policy.
- Kill the practical claim if unused packet capacity can accommodate all three fields at the actual byte budget.
- Kill the real-channel claim if held-out causal histories produce less than **5 pp** predicted decision value.
- Kill any architecture-specific claim if the universal adaptive model matches the proposed method within 1 pp.

### 6. DEV feasibility

Use public MNIST images to construct three independently sampled visual fields. Four base-4 digits form each byte. A shared small CNN predicts the digits.

First verify the analytical result with exact labels. Then insert recognition errors and learn the routing decision.

| Component | A800 GPU-min |
|---|---:|
| Shared visual classifier | 3 |
| Universal and progressive encoders | 3 |
| Adaptive routing and evaluation | 2 |
| **Total** | **8** |

**Main risk:** Artificially tight semantic payloads. The follow-up must demonstrate the same incompatibility at realistic metadata budgets.

---

# C2. When does a missing packet identify the missing object?

**Research direction:** Channel-conditioned structured inference under event-triggered communication.

### 1. Phenomenon and three-minute scientific question

Four spatially separated event sensors monitor four zones. Exactly two zones experience an event. Only an activated sensor generates a report.

The fusion center receives one positive report.

Which of the other three zones contained the second event?

If the communication links have different causal loss probabilities, the missing report itself contains information about the event's identity.

A conventional modality-dropout model may treat absent observations as uninformative. Here, absence is generated jointly by the physical event and the communication channel.

**Scientific question.** Can causal channel history materially change the most likely joint scene interpretation when event-triggered reports are missing?

| Required element | Specification |
|---|---|
| Who observes what | Each sensor observes its own event. The fusion center observes received reports, a potentially ambiguous scene thumbnail and historical application traffic on the four links. |
| When | The fusion center makes its decision after the reporting window closes. |
| AI decision | Select one of six possible two-zone event configurations. |
| Wrong-decision cost | \(L=\mathbf1[\hat S\ne S]\), where \(S\) is the true unordered pair. |

There is no early-inference requirement. Waiting through the reporting window is explicitly allowed.

### 2. Exact analytical margin and phase boundary

Assume the six possible event pairs are equiprobable.

Given causal traffic history, two links have predicted erasure probability \(a=0.9\), while two have \(b=0.1\). The identities of the two link groups vary uniformly across episodes.

Conditional on history, erasures are independent.

Let \(R\subseteq S\) be the set of received reports. In the visually ambiguous stratum, the MAP decision is

\[
\hat S=
\arg\max_{\substack{S\supseteq R\\|S|=2}}
\prod_{i\in S\setminus R} e_i,
\]

where \(e_i\) is the causal predicted erasure probability.

The surprising prediction is that an unreported event is most likely to have occurred on the weakest link.

The probabilities of receiving zero, one or two reports are

\[
P_0=P_2=\frac{1.18}{6},\qquad
P_1=\frac{3.64}{6}.
\]

A history-independent structured decoder achieves

\[
U_{\rm pooled}=P_2+\frac{P_1}{3}+\frac{P_0}{6}
=43.1667\%.
\]

The causal MAP decoder achieves

\[
U_{\rm CSI}
=P_2+\frac{2a(1-a)+2a(1-b)}6+\frac{a^2}{6}
=63.1667\%.
\]

Thus,

\[
\boxed{\Delta=20.00\ {\rm pp}.}
\]

More generally, when \(a+b=1\),

\[
\boxed{\Delta=\frac{a-b}{4}.}
\]

This gives a directly measurable phase boundary.

| Conditional erasure contrast \(a-b\) | Expected gain |
|---:|---:|
| 0.12 | 3 pp |
| 0.20 | 5 pp |
| 0.40 | 10 pp |
| 0.80 | 20 pp |

If only fraction \(f\) of episodes have ambiguous visual evidence and the remaining episodes are perfectly resolved, the aggregate gain becomes

\[
\Delta_{\rm aggregate}=f\frac{a-b}{4}.
\]

At the reference contrast of 0.8, an ambiguous fraction of 25% suffices for a 5 pp overall gain.

This is a six-way structured decision, with substantial mass moving between competing joint hypotheses.

### 3. Competing explanations

**H1 — Informative missingness.** Channel history changes the likelihood of the underlying scene because communication is event-triggered.

**H2 — Ordinary missing-modality robustness.** Once the model receives the full observation mask, appearance evidence and realistic dropout training, channel history contributes negligible additional information.

### 4. Decisive single-variable intervention

Preserve the event pairs, visual inputs, received-report masks, packet budgets and marginal link reliabilities.

Change only whether historical application traffic identifies the links responsible for the current missingness pattern.

Compare:

1. Correctly aligned causal history.
2. Session-matched history with link identities shuffled.

Both conditions expose the complete available history to the universal decoder. Evaluate the same intervention on actual causal trace segments.

The key diagnostic is whether improvements concentrate on ambiguity involving high-erasure candidate links.

### 5. Deadliest baselines and KILL criteria

**Baselines**

- Universal multimodal transformer trained over appearance, masks and causal histories.
- Explicit Bayesian structured decoder.
- Learned missingness-indicator model and calibrated product-of-experts fusion.
- Modality dropout with link-specific dropout probabilities.
- Equal-byte GF(256) coding, repetition and progressive reports.
- Full-window buffered inference with a fast distilled model.

The analytical construction assumes independent event sources, each confined to its own reporting link during a block outage. Coding across independently originated reports requires an actual information-sharing mechanism, whose traffic must be counted.

**Particularly dangerous bypass:** Inactive sensors might send negative reports or heartbeats. Test equal-budget selective negative reporting and mixtures of positive and negative reports. If such reports are physically available, they belong in the comparison.

**Preregistered KILL**

- Kill if receiver logs already identify every attempted but lost report.
- Kill if an equal-budget reporting protocol removes the ambiguity and closes the gap below 3 pp.
- Kill if real traces and visual ambiguity jointly imply less than 5 pp expected value.
- Kill the learned-method contribution if a simple calibrated Bayesian decoder matches it.

### 6. DEV feasibility

Construct four-zone scenes from public Fashion-MNIST or MNIST images, with two active regions and a low-resolution, partially occluded thumbnail.

The clean mathematical experiment requires only enumeration of six hypotheses. The GPU work measures robustness to imperfect visual evidence.

| Component | A800 GPU-min |
|---|---:|
| Thumbnail classifier | 3 |
| Universal missing-modality model | 3 |
| Calibration and intervention evaluation | 1 |
| **Total** | **7** |

**Main risk:** The explicit Bayesian rule may solve the useful part of the problem completely. In that case, this is an attractive scientific observation but a limited standalone neural-method contribution.

---

# C3. Should an AI system measure an object or the relationship between objects?

**Research direction:** Active multimodal evidence acquisition under correlated channel failures.

### 1. Phenomenon and three-minute scientific question

Two remote cameras independently observe two semantic quantities \(A\) and \(B\). A third controllable visual sensor can acquire one additional measurement before the opportunity disappears.

Its choices are:

- Read \(A\) directly.
- Read \(B\) directly.
- Read their relative displacement \(B-A\).

Consider two channel regimes with identical individual packet reliability.

When the remote cameras usually succeed or fail together, a direct measurement provides useful fallback evidence.

When exactly one remote camera usually succeeds, the relative measurement reconstructs whichever semantic quantity is missing.

**Scientific question.** Can the correlation of communication failures change what an AI system should look at, even when every individual channel's reliability remains constant?

| Required element | Specification |
|---|---|
| Who observes what | Fusion controller observes prior joint application traffic. Remote cameras observe their respective fields. The controllable sensor receives a measurement request. |
| When | The request is committed before the current remote outcomes and before a one-shot visual exposure. |
| AI decision | Choose an absolute visual measurement or a relational visual measurement. |
| Wrong-decision cost | \(L=\frac12\mathbf1[\hat A\ne A]+\frac12\mathbf1[\hat B\ne B]\). |

The scientific mechanism is irreversible acquisition. The receiver can perform arbitrarily late inference after all available measurements arrive.

### 2. Exact analytical margin and phase boundary

Let \(A,B\) be independent uniform \(q=256\) symbols.

The controllable sensor contributes exactly one reliable \(q\)-ary measurement. Its request has a fixed, accounted control budget.

Define \(r\) as the causal probability that the two remote packet outcomes agree.

\[
\begin{aligned}
P(11)&=P(00)=r/2,\\
P(10)&=P(01)=(1-r)/2.
\end{aligned}
\]

Both remote links have reliability exactly 50% for every \(r\).

**Absolute measurement**

Measure \(A\). The receiver always knows \(A\), and receives \(B\) with probability \(1/2\).

\[
U_{\rm abs}=\frac34+\frac1{4q}.
\]

**Relational measurement**

Measure \(D=(B-A)\bmod q\). Any one successful remote message resolves both quantities.

\[
U_{\rm rel}(r)=1-\frac r2\left(1-\frac1q\right).
\]

The exact phase boundary is

\[
\boxed{r^*=\frac12.}
\]

| Joint channel regime | Absolute | Relational | Preferred |
|---|---:|---:|---|
| \(r=0.1\) | 75.10% | 95.02% | Relational |
| \(r=0.9\) | 75.10% | 55.18% | Absolute |

For equally frequent regimes, the adaptive policy obtains 85.06%.

#### Can a universal hybrid measurement beat both?

Grant the fixed sensor the ability to acquire **any** one-symbol measurement

\[
Z=f(A,B).
\]

This is more permissive than restricting it to the three proposed visual actions.

Define:

- \(a,b\) as the accuracies of recovering \(A,B\) from \(Z\) alone.
- \(c,d\) as the accuracies of recovering \(A\) given \((Z,B)\), and \(B\) given \((Z,A)\).

Counting the number of jointly identifiable source pairs gives

\[
a+d\leq1+\frac1q,\qquad
b+c\leq1+\frac1q.
\]

At pooled \(r=0.5\),

\[
U_{\rm fixed}
=\frac12+\frac{a+b+c+d}{8}
\leq\frac34+\frac1{4q}.
\]

The absolute measurement attains this bound.

Therefore,

\[
\boxed{
\Delta=0.1\left(1-\frac1q\right)
=9.9609\ {\rm pp}.
}
\]

This bound covers arbitrary fixed nonlinear hybrid measurements. No permutation of the two remote messages produces the missing visual relation.

### 3. Competing explanations

**H1 — Correlation-dependent evidence complementarity.** Joint outage structure determines whether the third sensor should acquire redundant absolute evidence or complementary relational evidence.

**H2 — Universal acquisition sufficiency.** One learned measurement can exploit the semantics and correlations of natural scenes well enough to eliminate the predicted switching benefit.

### 4. Decisive single-variable intervention

Manipulate only the correlation of the remote delivery outcomes.

Keep fixed:

- Both marginal success probabilities at 50%.
- The visual scene distribution.
- Measurement resolution and payload.
- Feedback cost.
- Exposure opportunity and inference deadline.

Use the same causal joint-history estimator for all methods.

The critical result is a crossover in preferred measurement near \(r=0.5\), despite unchanged marginal reliability.

A model using only per-link reliability should fail to predict that crossover.

### 5. Deadliest baselines and KILL criteria

**Baselines**

- Universal learned one-symbol visual measurement.
- Universal active-vision controller trained on the complete channel distribution.
- Fixed absolute and fixed relational acquisition.
- Low-resolution joint crop covering both objects.
- GF(256) parity, repetition and adaptive MDS.
- Progressive visual measurement.
- Buffered inference, including fast distilled models.

**The most important challenge is coding equivalence.** If the third sensor already possesses digital \(A,B\), the proposal can reduce to choosing between repetition and parity. The actual experiment must involve distinct visual acquisitions, such as a direct instrument readout versus a relative-position measurement, with no free access to both underlying values before acquisition.

An unrestricted channel-conditioned digital coding baseline should still be reported as an upper benchmark.

**Preregistered KILL**

- Kill if a single feasible visual exposure reveals both quantities at the same resolution and cost.
- Kill if adaptive coding on a fixed acquired representation reproduces the gain within 1 pp.
- Kill if real joint histories cannot predict the correlation regime sufficiently to yield 5 pp.
- Kill if relational recognition errors reduce the measured advantage below 3 pp.
- Kill the acquisition mechanism if delayed querying remains physically possible at equal cost.

### 6. DEV feasibility

Use public MNIST glyphs or rendered visual dial quantities constructed from public digit images. Generate distinct absolute and relational readouts.

The initial experiment uses exact modular relations to test the theorem. The subsequent experiment trains separate visual measurement heads and tests noisy relative recognition.

| Component | A800 GPU-min |
|---|---:|
| Absolute and relational recognition | 4 |
| Universal measurement bottleneck | 3 |
| Acquisition policy and evaluation | 2 |
| **Total** | **9** |

**Main risk:** Establishing that relational evidence is a physically distinct acquisition with a meaningful application. The mathematical result alone also admits a network-coding interpretation.

---

# Cross-proposal audit

## Five Layer-2 killer checks

| Guardrail | C1 | C2 | C3 |
|---|---|---|---|
| Jensen compression | Incompatible semantic objectives, ≥13.03 pp | Six-way structured inference, 20 pp | Complementary acquisition, 9.96 pp |
| Free oracle CSI | Causal delivery prediction | Causal link-specific loss prediction | Causal joint-outcome prediction |
| Pure scheduling | Arbitrary permutation bound | No scheduling decision required | Fixed measurement hybrid bound |
| Buffered wait / hybrid bypass | Missing content remains unavailable after waiting | Full reporting window already permitted | One-shot acquisition is irreversible |
| Universal dropout / MDS | Arbitrary fixed code bound | Explicit Bayesian and reporting-protocol competitors | Arbitrary fixed measurement bound |

## Real-trace prevalence gate

I would run this **before substantial model development**.

Estimate causal history-conditioned probabilities using public application-level packet logs containing transmitted opportunities and reception outcomes. C2 and C3 require synchronized multi-link observations. Independently stitching unrelated traces together is inadequate for establishing real joint-channel prevalence.

For C1 and C3, compute the empirical decision value

\[
V=
\mathbb E_H\left[\max_a U(a,H)\right]
-\max_a\mathbb E_H[U(a,H)].
\]

For C2, evaluate the corresponding improvement in structured MAP accuracy using the empirical conditional erasure likelihoods.

| Held-out predicted value | Decision |
|---|---|
| Below 3 pp | Kill |
| 3–5 pp | Retain only as a secondary result |
| 5–8 pp | Proceed to visual DEV |
| Above 8 pp | High-priority candidate |

Require the final measured mean improvement to exceed 5 pp, with a session-block 95% confidence lower bound above 3 pp.

No real-trace prevalence has been established in this cleanroom analysis.

## Combined screening budget

| Work | A800 GPU-min |
|---|---:|
| C1 | 8 |
| C2 | 7 |
| C3 | 9 |
| Contingency | 6 |
| **Total** | **30** |

Analytical enumeration and causal trace screening can run on CPU. The GPU numbers are planning estimates for small classifiers and compact policies.

---

# Panel C recommendation

**Advance C1 first.** It has the strongest combination of explainability, provable hybrid resistance, genuine semantic-content change and inexpensive falsification.

**Retain C2 as the independent alternative.** It changes the interpretation of missing evidence itself and has the largest analytical margin. Its strongest threat is that a simple probabilistic decoder may exhaust the research contribution.

**Treat C3 as the high-upside candidate.** Holding every marginal channel reliability constant while reversing the optimal visual acquisition is a particularly clean scientific intervention. Its survival depends on demonstrating genuine acquisition constraints and defeating the adaptive-coding explanation.

The central research thesis I would take forward is:

> **Channel variation can change which semantic facts an AI system should preserve, infer, or acquire. The largest gains occur when these choices are mutually incompatible and irreversible.**