# Round 18 · Panel C — Cross-Domain Mechanism Transfer

| Proposal | External mechanism | Channel structure | AI decision that reverses | Analytical decision margin |
|---|---|---|---|---|
| 1. The Right to Stop | Financial American options and optimal stopping | Delay distribution | Commit locally vs await remote inference | 0.071–0.100 loss per decision |
| 2. When Two Eyes Are Worth Less Than One | Behavioral economics and complementary production | Cross-link correlation | Acquire complementary evidence vs inspect an independent target | 0.274–0.340 utility per decision |
| 3. Which Question Should an AI Ask First? | Active learning and reusable information value | Temporal erasure correlation | Learn a persistent preference vs resolve an urgent preference | 0.490–0.533 expected weighted errors |

All three proposals use causal channel observations, matched average reliability, explicit information constraints, and analytically derived reversal conditions. Numerical model accuracies below are experimental acceptance thresholds, not measured results.

---

# Proposal 1 — The Right to Stop

## 1. Working title & external discipline migrated

**Delay Variance Creates an Option Value for Early-Exit Neural Inference**

**Migration:** American-option pricing and optimal stopping from financial economics.

An American option derives value from the right to exercise selectively as information arrives. A remote AI prediction has a similar property when the receiver can abandon an outstanding request.

**Three-minute scientific question**

Can increasing delay variance make remote AI inference *more desirable*, even when average latency, prediction quality, and transmitted bits remain unchanged?

The proposed mechanism is the ability to abandon the slow realization after recognizing it.

## 2. Four-part channel-adaptive decision contract

| Contract | Specification |
|---|---|
| **Who observes what?** | The receiver has a weak local prediction and an earlier probe's realized delay. The server has a stronger classifier. Neither observes the current request's future delay. |
| **When?** | A probe departs at −20 ms and arrives before time zero. At zero, the receiver chooses immediate commitment or waiting. At 2 ms, absence of a response permits abandonment. The final deadline is 18 ms. |
| **Which AI decision?** | Whether to commit the local classifier's answer or purchase additional inference quality through waiting, with an adaptive stopping time. |
| **Wrong-decision cost** | Waiting unnecessarily consumes irreversible decision time. Committing prematurely forfeits a potentially accurate remote prediction. The application permits one terminal action, so subsequent corrections have zero value. |

A suitable application is a real-time sorting gate that must irrevocably route an approaching object.

## 3. Phenomenon & equal-average-reliability contrast

Consider binary recognition with local error \(e_L=0.40\) and remote error \(e_R=0.02\).

Define the decision loss

\[
\mathcal L=\mathbf 1\{\hat y\neq y\}+0.05T,
\]

where \(T\) is additional waiting time in milliseconds.

| Channel | Response delay | Mean delay | Erasure | Payload |
|---|---|---:|---:|---:|
| A — stable | \(D=10\) ms | 10 ms | 0 | 1 bit |
| B — jittery | \(D=2,18\) ms equiprobably | 10 ms | 0 | 1 bit |

### Channel A favors immediate commitment

\[
L_{\text{commit}}=0.40,
\qquad
L_{\text{wait}}=0.02+0.50=0.52.
\]

Waiting for an intermediate time without receiving anything only increases loss.

### Channel B favors selective waiting

Wait until 2 ms. Accept the remote prediction if available, otherwise terminate with the local prediction.

\[
L_{\text{selective}}
=\frac12(0.02)+\frac12(0.40)+0.10
=0.31.
\]

**The optimal action reverses despite identical mean latency.**

The reversal occupies the open interval

\[
\frac{e_L-e_R}{10}<c<
\frac{e_L-e_R}{4},
\]

where \(c\) is the latency price per millisecond. For the proposed accuracies, this is \(0.038<c<0.095\).

### Strictly causal implementation

Let the probe's channel regime persist into the current request with probability 0.95. Otherwise, it switches.

The probe identifies the previous regime, while the current delay realization remains unknown.

The probability of receiving a response by 2 ms becomes

\[
P(D=2\mid C_A)=0.025,\qquad
P(D=2\mid C_B)=0.475.
\]

For the jitter-indicating cue, selective waiting saves

\[
0.475(0.40-0.02)-0.10=0.0805.
\]

Even with remote error as high as 4%, the saving remains \(0.071\).

For the stable-indicating cue, selective waiting loses approximately \(0.091\), and waiting to 10 ms also costs more than immediate commitment.

With equiprobable regimes, a cue-blind policy obtains at most \(0.25(0.40)=0.10\) expected improvement from waiting 2 ms, exactly its waiting cost. The causal policy therefore saves at least **0.0355 expected loss**, approximately **8.9% of the local baseline**.

## 4. Competing explanations & decisive causal intervention

**H1 — Option value.** The lower tail of the delay distribution changes the value of starting an inference wait because the receiver can abandon unfavorable realizations.

**H2 — Ordinary inference-quality or average-latency advantage.** Any observed improvement comes from favorable source examples, better classifier calibration, or reduced average latency.

Run a paired experiment using identical images, predictions, and realized delay traces.

| Policy | Information and optimization |
|---|---|
| Best fixed on DEV | Optimize all stopping rules over \(0,2,10,18\) ms without the probe cue, including decisions after nonarrival. |
| Actual causal CSI | Optimize the same stopping rules conditioned on the previous probe and observed nonarrival history. |
| Shuffled CSI | Permute probe observations across episodes while preserving every current delay and prediction. |
| Mechanism intervention | Remove abandonment rights after initiating a wait. Require completion of every initiated request. |

**Decisive prediction.** Removing abandonment destroys the jitter advantage because both channels then impose identical expected waiting cost.

## 5. Cheapest decisive falsifier

**Target budget: ≤10 CPU-min.**

- **Task:** MNIST, balanced digits 3 versus 8.
- **Remote AI:** Standardized-pixel logistic regression, regularization selected on DEV.
- **Local evidence:** A binary hint generated by independently flipping the true class with probability 0.40. This deliberately creates an exactly calibrated local information experiment.
- **Channel:** Enumerate the two regimes, 5% regime-switch probability, and all response delays analytically.
- **Compute:** Cache both local and remote predictions once. Execute identical remote inference for all policies, including those that commit immediately.
- **Traffic:** One 1-bit historical probe response and one 1-bit inference response per episode, both reserved and charged. Fixed headers and request messages are identical.
- **Latency:** Charge realized waiting until commitment. Include an identical fixed inference and request-processing time for every policy.
- **Feedback:** No cancellation feedback. An abandoned response still consumes its reserved channel resource.

**Kill immediately if** the measured remote error exceeds 4%, or exact dynamic programming finds that a cue-blind stopping policy captures more than 80% of the predicted adaptive gain.

## 6. Ideal public dataset & evaluation

**Dataset:** Official MNIST handwritten-digit classification benchmark.

- **Independent source unit:** One original held-out image, evaluated under paired channel realizations.
- **Primary metric:** Mean terminal decision loss.
- **Secondary metrics:** Classification error, average commitment time, abandonment rate.
- **Tail metrics:** \(P(T>2\text{ ms})\), 95th-percentile commitment latency, CVaR\(_{90}\) of terminal loss.
- **Statistical procedure:** Image-level paired bootstrap. Enumerate channel outcomes within each image.

A second-stage study should replace the synthetic local hint with an actual resource-limited early-exit network and evaluate within matched confidence bins.

## 7. Self-hostile kill check

| Attack | Required test and survival condition |
|---|---|
| Interleaving | Allow arbitrary response ordering across requests. The result must survive when each request has an independent irreversible deadline. |
| Stronger RS coding | The channel already delivers every response correctly. Coding cannot accelerate the earliest availability of a response traversing a shared queue. |
| Serve and clarify | Explicitly permit provisional predictions. Kill the proposal if downstream corrections preserve sufficient utility to eliminate the commitment decision. |
| Calibrated Bayes | Give the cue-blind receiver exact local confidence, delay distributions, and nonarrival posteriors. The analytical comparison already permits this. |
| Trivial 1-bit strategy | Always commit and always wait 2 ms are both admissible fixed strategies. A 1-bit *causal regime cue* is sufficient to implement the adaptive policy, which makes a learned CSI encoder unnecessary. |

**Principal vulnerability:** The application must genuinely impose irreversible commitment and meaningful waiting costs. If revisions are cheap, the central mechanism weakens substantially.

---

# Proposal 2 — When Two Eyes Are Worth Less Than One

## 1. Working title & external discipline migrated

**Channel Correlation Reverses the Value of Complementary Visual Evidence**

**Migration:** Complementary production functions from economics, combined with active perception from robotics.

A complementary production process derives utility only when multiple required inputs are available together. Independent production processes retain value when individual inputs arrive separately.

**Three-minute scientific question**

Should a second camera inspect the missing half of an important semantic relation, or recognize a separate object that can be understood independently?

Identical individual link reliability can produce opposite answers.

## 2. Four-part channel-adaptive decision contract

| Contract | Specification |
|---|---|
| **Who observes what?** | Two distributed vision agents observe different physical fields of view. The receiver observes historical joint delivery outcomes. Camera R receives a causal 1-bit correlation cue. Neither camera knows the current erasure realization. |
| **When?** | Historical probes occupy the preceding acquisition cycle. The receiver returns the cue before the current exposure. Both cameras then acquire one target, perform inference, and transmit simultaneously. |
| **Which AI decision?** | Camera R chooses between complementary visual acquisition for a relational reasoning task and independent object recognition. |
| **Wrong-decision cost** | Complementary evidence becomes almost useless when its partner is absent. Independent recognition forfeits the opportunity to complete a higher-value relational task when both links succeed. |

Camera L always observes \(X\). Camera R must physically choose between \(Y\) and \(Z\).

The one-exposure constraint is essential. This is an active sensing decision made before source acquisition.

## 3. Phenomenon & equal-average-reliability contrast

Let \(X,Y,Z\) be independent, uniformly distributed digit identities.

The receiver has two tasks:

1. Predict \(F=(X+Y)\bmod 10\), worth two utility units.
2. Predict \(Z\), worth one utility unit.

Utility is

\[
U=2\mathbf1\{\hat F=F\}+\mathbf1\{\hat Z=Z\}.
\]

A missing independent digit makes \(F\) exactly uniform, even if the other digit is known perfectly.

### Matched channel pair

Let \(S_L,S_R\) indicate successful deliveries.

| Outcome | A — positively correlated | B — negatively correlated |
|---|---:|---:|
| \(11\) | 0.475 | 0.025 |
| \(10\) | 0.025 | 0.475 |
| \(01\) | 0.025 | 0.475 |
| \(00\) | 0.475 | 0.025 |
| Marginal success per link | 0.50 | 0.50 |
| Expected delivered packets | 1 | 1 |

Let \(a\) denote relational prediction accuracy when both required observations arrive, and \(b\) denote independent recognition accuracy.

Relative to random guessing, the two acquisition values are

\[
V_{\rm relation}=2P(11)(a-0.1),
\]

\[
V_{\rm independent}=0.5(b-0.1).
\]

Taking \(a=0.90\) and \(b=0.95\),

| Channel | Complementary acquisition | Independent acquisition | Optimal decision |
|---|---:|---:|---|
| A | 0.760 | 0.425 | Acquire \(Y\) |
| B | 0.040 | 0.425 | Acquire \(Z\) |

The differences are **0.335 and 0.385 utility units**.

The general decision boundary is

\[
P(11)>
\frac{b-0.1}{4(a-0.1)}.
\]

The reversal is driven by joint semantic usefulness.

### Strictly causal implementation

Draw the channel regime uniformly. Historical pilot outcomes and current deliveries are conditionally independent samples from that regime.

Set the causal cue to one when the historical pilot outcomes agree.

Bayes' rule gives

\[
P(11\mid\text{agree})=0.4525,
\]

\[
P(11\mid\text{disagree})=0.0475.
\]

Each current link still has conditional success probability exactly 0.5 under either cue.

Even allowing \(a\geq0.90\), \(b\geq0.95\), and either classifier to improve to perfect accuracy, the causal decision margins satisfy

\[
\Delta_{\rm agree}\geq
2(0.4525)(0.80)-0.5(0.90)
=0.274,
\]

\[
\Delta_{\rm disagree}\geq
0.5(0.85)-2(0.0475)(0.90)
=0.3395.
\]

The adaptive policy beats the best fixed acquisition by at least **0.137 expected utility per episode**.

## 4. Competing explanations & decisive causal intervention

**H1 — Semantic complementarity.** Correlation changes the probability of completing a relational computation.

**H2 — Conventional channel-aware routing.** The adaptive agent simply identifies the more reliable camera or benefits from unequal recognition quality.

Use the same independent source triples and paired channel traces.

| Policy | Description |
|---|---|
| Best fixed on DEV | Exhaustively compare always acquiring \(Y\), always acquiring \(Z\), and randomized mixtures. |
| Actual causal CSI | Choose acquisition using historical pilot agreement. |
| Shuffled CSI | Randomly reassociate pilot-pair cues with current episodes. |
| Fully calibrated receiver | Fuse classifier probability vectors optimally for every received subset. |
| Mechanism intervention | Replace relational utility with additive recognition utility for individual digits, matching total task weight. |

**Decisive prediction.** With additive utility, acquisition value depends only on marginal delivery rates. The correlation-induced reversal disappears.

This intervention distinguishes semantic complementarity from ordinary reliability-aware allocation.

## 5. Cheapest decisive falsifier

**Target budget: ≤8 CPU-min.**

- **Dataset:** UCI Optical Recognition of Handwritten Digits.
- **AI model:** Euclidean 1-nearest-neighbor classifier on the original 64-dimensional features.
- **Task construction:** Independently sample three balanced digit identities and three disjoint corresponding examples.
- **Inference:** Cache predictions and confusion matrices. Perform exactly two classifier evaluations per acquisition policy per episode.
- **Payload:** Two 4-bit digit predictions, one per camera.
- **Pilots:** Two 1-bit historical probes.
- **Feedback:** One reliable 1-bit correlation cue, charged to every policy.
- **Total:** Eleven semantic and control bits per episode, excluding identical fixed framing overhead.
- **Timing:** One historical probe cycle, one reverse control slot, one simultaneous acquisition and data slot. No retransmission before the terminal decision.
- **Channel computation:** Enumerate all historical and current outcome pairs exactly.

The experimental test needs no neural joint source-channel coding training.

**Kill immediately if** the measured two-digit relational accuracy falls below 90%, or an exhaustive acquisition search reduces the causal advantage below 0.10 utility units.

## 6. Ideal public dataset & evaluation

**Initial dataset:** Official UCI Optical Recognition of Handwritten Digits benchmark.

**Higher-value extension:** Official CLEVR dataset, using physically separated views or separately acquired object crops for relational visual reasoning.

- **Independent source unit:** A disjoint image triple for the inexpensive experiment, or an independent rendered scene for CLEVR.
- **Primary metric:** Mean weighted task utility.
- **Secondary metrics:** Relational accuracy, independent-task accuracy, completed-relation probability.
- **Tail metrics:** Probability of obtaining zero correct tasks, probability of failing the high-priority relation, CVaR\(_{90}\) of \(3-U\).
- **Statistical procedure:** Bootstrap independent source triples or scenes, keeping corresponding channel outcomes paired.

The MNIST-style modular relation deliberately gives an exact zero-information bound for incomplete evidence. The CLEVR study tests whether the effect survives naturally occurring partial semantic information.

## 7. Self-hostile kill check

| Attack | Required test and survival condition |
|---|---|
| Permutation | Exchange camera identities and randomize which physical side observes the first relational component. The effect should follow joint delivery probability. |
| Interleaving | Permit arbitrary within-frame packet permutations. The decision must survive while both components share a simultaneous acquisition deadline. |
| Stronger RS coding | Grant each successfully delivered camera perfect recognition and unlimited local encoding quality. A failed camera still withholds an independently acquired variable. |
| Centralized RS coding | Explicitly evaluate a shared-encoder upper bound. Kill the distributed-sensing claim if the actual application allows cameras to exchange observations before transmission. |
| Hybrid acquisition | Allow a single exposure to capture both candidate targets at reduced resolution. Measure the recognition-quality frontier and optimize over it. |
| Trivial 1-bit strategy | Compare fixed target choices and shared randomized strategies. A historical agreement bit can implement the adaptive optimum, but a fixed target cannot exploit the reversal. |

**Principal vulnerability:** If Camera R already possesses both candidate images before making the decision, the problem risks degenerating into packet scheduling. Physical acquisition exclusivity must be real and experimentally documented.

---

# Proposal 3 — Which Question Should an AI Ask First?

## 1. Working title & external discipline migrated

**Burst Erasures Reverse the Value of Reusable Supervision in Test-Time AI Adaptation**

**Migration:** Bayesian experimental design and active learning.

The value of a label depends on how many future decisions it can influence before equivalent supervision becomes available through another route.

**Three-minute scientific question**

Given one guaranteed opportunity to ask a user a question, should an AI learn something reusable about that user or resolve an urgent individual decision?

The answer can reverse solely because ordinary feedback arrives in bursts.

## 2. Four-part channel-adaptive decision contract

| Contract | Specification |
|---|---|
| **Who observes what?** | The user-side teacher knows two independent binary preferences. The receiver has a visual classifier, historical feedback-delivery indicators, and no initial preference information. |
| **When?** | Two historical probes precede onboarding. At time zero, the AI selects one guaranteed binary question. Its answer arrives one control RTT later, before the first prediction. Eight ordinary feedback slots follow. Each slot's feedback arrives before its associated decision. |
| **Which AI decision?** | Select supervision for a reusable personalization parameter or for a higher-priority one-shot preference. Update the AI's persistent prediction state accordingly. |
| **Wrong-decision cost** | Failing to learn the persistent preference can produce repeated errors throughout an outage. Ignoring the urgent preference can cause an immediate high-weight error that later learning cannot repair. |

The application is a personalized visual recommender with two users or two independent preference contexts.

- Preference \(A\) affects eight ordinary decisions.
- Preference \(B\) affects one urgent decision at the first slot, weighted four times as heavily.
- A successful ordinary feedback packet reveals both preferences.
- Before the first success, only the guaranteed onboarding answer is available.

## 3. Phenomenon & equal-average-reliability contrast

Construct a stationary binary Markov erasure process.

Let \(E_t=1\) denote an erased feedback packet and define

\[
P(E_t=E_{t-1})=r.
\]

Both channel regimes start in their stationary distribution.

| Channel | Persistence \(r\) | Erasure probability | Expected erasures over eight slots |
|---|---:|---:|---:|
| A — bursty | 0.95 | 0.50 | 4 |
| B — alternating tendency | 0.05 | 0.50 | 4 |

Let \(L\) be the number of consecutive initial erasures before the first successful ordinary feedback packet, capped at eight.

Then

\[
\mathbb E[L]
=\sum_{t=1}^{8}P(E_1=\cdots=E_t=1)
=\frac12\frac{1-r^8}{1-r}.
\]

Consequently,

\[
\mathbb E[L_A]=3.3658,
\qquad
\mathbb E[L_B]=0.5263.
\]

Suppose the underlying image classifier has accuracy \(a=0.90\). Learning a preference improves expected accuracy from 0.50 to 0.90, giving \(g=0.40\).

### Value of asking about persistent preference A

\[
V_A=g\mathbb E[L].
\]

### Value of asking about urgent preference B

\[
V_B=4gP(E_1=1)=2g.
\]

| Channel | Ask persistent preference | Ask urgent preference | Optimal question |
|---|---:|---:|---|
| Bursty | 1.3463 | 0.8000 | Persistent |
| Alternating | 0.2105 | 0.8000 | Urgent |

The decision margins are **0.5463 and 0.5895 expected weighted errors**.

The reversal occurs whenever the urgent-task weight \(w\) satisfies

\[
1.0526<w<6.7316.
\]

The effect therefore survives substantial changes in task priorities.

### Strictly causal implementation

Use a preceding pair of feedback probes from the same latent channel regime. Restart the current eight-slot sequence independently from stationarity, conditional on that regime.

Historical agreement identifies the bursty regime with posterior probability 0.95. Historical disagreement identifies the alternating regime with the same probability.

Thus,

\[
\mathbb E[L\mid\text{agree}]=3.2238,
\]

\[
\mathbb E[L\mid\text{disagree}]=0.6683.
\]

The optimal causal question reverses with margins

\[
0.40(3.2238-2)=0.4895,
\]

\[
0.40(2-0.6683)=0.5327.
\]

With equally likely regimes, the causal policy saves approximately **0.245 weighted errors per episode** relative to the best fixed question.

Crucially, every individual future slot retains marginal erasure probability 0.50 under either causal cue.

## 4. Competing explanations & decisive causal intervention

**H1 — Reusable information value.** Channel persistence changes how many decisions benefit from early supervision before ordinary feedback makes that supervision redundant.

**H2 — Ordinary feedback availability.** The policy benefits because its preferred episodes contain more successful feedback packets or because one preference is inherently easier to classify.

| Policy | Description |
|---|---|
| Best fixed on DEV | Select the best guaranteed question, including randomized mixtures and arbitrary binary encodings of the two preferences. |
| Actual causal CSI | Select the question using historical feedback agreement. |
| Shuffled CSI | Permute historical cues across identical current episodes. |
| Bayesian adaptation | Maintain the exact posterior over both preferences after every received packet. |
| Mechanism intervention | Independently redraw the persistent preference at each slot, eliminating its reuse value. |

An additional intervention randomly permutes ordinary feedback slots within episodes while preserving each episode's exact erasure count.

**Decisive prediction.** Destroying temporal persistence or preference reuse should substantially reduce the adaptive advantage. Changing the visual backbone while preserving classification accuracy should leave the normalized reversal approximately unchanged.

## 5. Cheapest decisive falsifier

**Target budget: ≤10 CPU-min.**

- **Dataset:** Fashion-MNIST, balanced sneaker versus ankle-boot recognition.
- **AI model:** Logistic regression on normalized 784-dimensional images.
- **Personalization:** Independently sample two binary preference parameters. Each specifies which visual category the corresponding user prefers.
- **Task:** Predict whether the user likes the displayed item.
- **Episode:** Eight independent ordinary images and one independent urgent image. The urgent decision occurs in the first slot.
- **Channel:** Enumerate all \(2^8=256\) feedback sequences under both Markov regimes.
- **Model compute:** Nine cached image classifications per episode and identical Bayesian state updates.
- **Historical pilots:** Two 1-bit probes.
- **Reliable onboarding:** One question-selection bit and one guaranteed answer bit, with one fixed control RTT.
- **Ordinary feedback:** Eight 2-bit preference packets, including packets whose information has already become redundant.
- **Total:** Twenty reserved semantic and control bits per episode, excluding identical framing.
- **Latency:** Eight fixed decision slots following the onboarding RTT. Missed decisions cannot be revised.

The ordinary feedback packets deliberately convey both preferences whenever delivered, granting the strongest simple alternative to proactive learning.

**Kill immediately if** measured classifier accuracy falls below 90%, if exhaustive binary-question optimization eliminates the reversal, or if the causal gain falls below 0.15 weighted errors per episode.

## 6. Ideal public dataset & evaluation

**Initial dataset:** Official Fashion-MNIST benchmark.

**Higher-value extension:** Official MovieLens 1M dataset, with persistent user preferences estimated from historical ratings and time-ordered recommendation episodes.

- **Independent source unit:** One synthetic preference pair with disjoint images initially, then one held-out real user in the extension.
- **Primary metric:** Cumulative weighted prediction error over eight slots.
- **Secondary metrics:** Online adaptation regret, time to correct personalization, ordinary and urgent accuracy separately.
- **Tail metrics:** CVaR\(_{90}\) of episode loss, probability of four or more personalization errors, longest consecutive error run.
- **Statistical procedure:** Episode-level paired bootstrap for controlled experiments and user-level bootstrap for real preferences.

The key scaling prediction is

\[
\text{value of reusable supervision}
\propto
\mathbb E[\text{time until first successful feedback}].
\]

This prediction is directly testable across different episode lengths and Markov persistence parameters.

## 7. Self-hostile kill check

### Strongest attack — arbitrary 1-bit onboarding

Permit the teacher to send any deterministic binary function of the two preferences, including XOR, AND, and asymmetric partitions.

There are only \(2^4=16\) deterministic Boolean functions to enumerate.

For two independent uniform binary preferences:

- Revealing one preference exactly gives posterior accuracy improvements of \((0.5,0)\) or \((0,0.5)\).
- An asymmetric three-versus-one partition gives \((0.25,0.25)\).
- XOR provides zero marginal preference information.

Therefore, for additive weighted decision losses, the optimal single-bit question reveals whichever preference currently has greater value. A hybrid binary question cannot dominate the two extreme choices.

### Remaining attacks

| Attack | Required test and survival condition |
|---|---|
| Interleaving | Permit arbitrary coding and permutation of ordinary feedback. Every successful packet already contains both preferences. No permutation can reveal either preference before the first physical success. |
| Stronger RS coding | Grant success after any single ordinary packet, equivalent to the strongest useful repetition strategy under the stated information model. |
| Serve and clarify | Allow later preference correction and exact posterior updates. Earlier consumed recommendations remain in cumulative loss. |
| Fixed priority rule | Compare always learning the persistent preference and always resolving the urgent preference, including policies tuned over the full DEV distribution. |
| Additional reliable bits | Sweep onboarding capacity from zero to two bits. At two bits, both preferences can be revealed and the proposed reversal should disappear. This is a positive boundary test. |

**Principal vulnerability:** The controlled binary-preference experiment may establish an information-value phenomenon without establishing practical personalization value. Real preference uncertainty, overlapping user interests, and approximate supervision are necessary second-stage tests.

---

# Panel recommendation

| Criterion | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Three-minute explainability | Excellent | Excellent | Excellent |
| Analytical reversal strength | Strong | Very strong | Very strong |
| Resistance to stronger FEC | Excellent | Strong | Excellent |
| Resistance to arbitrary 1-bit strategies | Strong | Strong | Excellent |
| AI research depth | Moderate | High | Very high |
| Dependence on application assumptions | Irreversibility | Exclusive acquisition | Scarce guaranteed supervision |
| Natural extension to modern AI | Early-exit inference, speculative decoding | Multimodal agents, active vision | Online adaptation, persistent memory, personalized agents |

**Primary recommendation — Proposal 3.** Its central discovery is that channel correlation changes the lifetime and therefore the value of learned information. The analytical benchmark admits exhaustive Bayesian and binary-strategy comparisons, while the broader research direction supports learned adaptation, persistent AI memory, and active supervision.

**Secondary recommendation — Proposal 2.** It provides the cleanest demonstration that channel structure can reverse what an AI chooses to observe, even when every individual channel remains equally reliable.

**Fastest initial falsifier — Proposal 1.** Its optimal stopping mechanism can be verified with cached classifier predictions and a four-time-point dynamic program before committing resources to neural communication experiments.