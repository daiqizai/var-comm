# Sender-side research — What deserves to cross the channel?

I would pursue four questions, split evenly between the two layers. Each challenges a different assumption about what a semantic encoder should preserve.

| Question | Layer | Assumption being challenged | Sender decision |
|---|---|---|---|
| **Q1. When is a surprising fact worth transmitting?** | L1 | Receiver uncertainty determines information value | Correct a prior or describe something else |
| **Q2. Can a task-optimal representation be dangerously insufficient?** | L1 | Preserving the most likely task is sufficient | Encode an answer or a reusable decision certificate |
| **Q3. Which semantic clues should be allowed to disappear together?** | L2 | Important information should always receive independent protection | Group or separate semantic evidence |
| **Q4. What is feedback actually telling a semantic encoder?** | L2 | Feedback is valuable primarily for predicting channel quality | Refresh shared knowledge or transmit an innovation |

The common scientific object is the **marginal value of transmitting information**, measured through its effect on receiver decisions.

For source \(x\), receiver context \(c\), existing message \(m\), and candidate information \(z\), define

\[
V(z\mid x,c,m)=
\mathbb E\left[
L(x,\hat a_m)-L(x,\hat a_{m,z})
\right].
\]

Here, \(\hat a\) can be a reconstructed image, factual answer, or physical action. The expectation includes receiver uncertainty and channel randomness.

The four questions investigate different reasons why this value can behave unexpectedly.

---

# Q1. When is a surprising fact worth transmitting?

**Layer 1 — Receiver priors, factual correction, and generative communication**

### 1. Core phenomenon and counterintuitive prediction

Consider transmitting an image containing a storefront with an unusual name, a vehicle with an unexpected number plate, or an industrial component installed in an unusual orientation.

A generative receiver can reconstruct most of the scene from context. The unusual detail appears to be precisely what the sender should preserve.

However, a sufficiently strong receiver prior might overwhelm the evidence carried by a limited-rate message.

**Prediction:** Under a fixed evidence budget, the value of transmitting a surprising fact can follow an inverted-U curve as receiver prior confidence increases.

- Weak prior — the receiver already has a reasonable chance of recovering the fact.
- Moderately wrong prior — transmitted evidence corrects the receiver.
- Extremely wrong prior — the same evidence fails to overturn the receiver's belief.

The sender may therefore need to choose among omission, ordinary evidence, and explicit factual correction.

### 2. Two competing mechanistic explanations

**H1 — Information deficit.**  
Factual errors primarily arise because the sender omits unpredictable information. More surprising facts consistently deserve more bits.

**H2 — Prior dominance.**  
Factual errors also arise because the receiver discounts transmitted evidence that conflicts with its learned prior. The value of ordinary evidence declines once the receiver becomes sufficiently committed to the wrong interpretation.

### 3. Discriminating intervention and minimal math

**Single intervention:** Vary the receiver's prior confidence in an incorrect fact while keeping the source, transmitted evidence, rate, and receiver architecture fixed.

Consider a binary fact whose true value is \(1\). Let \(s\geq0\) denote the receiver's prior log-odds favoring the incorrect value. A message supplies evidence of strength \(\lambda>0\).

A stochastic receiver gives the correct answer with probabilities

\[
P_{\rm before}=\sigma(-s),
\qquad
P_{\rm after}=\sigma(\lambda-s).
\]

The expected correction value is

\[
V(s)=\sigma(\lambda-s)-\sigma(-s).
\]

This is maximized at

\[
\boxed{s^*=\lambda/2}.
\]

The most surprising fact and the most correctable fact can be different.

This derivation assumes bounded evidence strength and stochastic decoding. A deterministic threshold decoder produces a correction interval instead of a smooth curve.

### 4. Cheapest counterexample / falsification probe

Construct a synthetic scene with two independently controllable attributes.

- Attribute A contradicts the receiver's context.
- Attribute B is uncertain but contextually neutral.
- The sender has enough budget to describe one attribute.

Use a frozen conditional decoder or a simple probabilistic receiver. Sweep the contextual bias against A.

The practical hypothesis weakens substantially if ordinary transmitted evidence reliably overrides even extreme contextual biases, or if a cheap explicit symbol eliminates the effect across all relevant rates.

The latter would redirect the research toward **when to switch from generative conditioning to explicit factual transmission**.

### 5. Ideal dataset, independent unit, and evaluation

**Samples**

Counterfactual scene families containing:

- Identical storefronts with different text.
- Identical containers with different counts.
- Identical objects with uncommon colors or orientations.
- A receiver-side reference image, description, or historical observation that can be independently manipulated.

**Independent source unit:** One underlying scene template or physical scene identity. All counterfactual variants belong to the same split.

**Ground truth:** Exact factual values, receiver context, compatibility between context and truth, and the evidence transmitted.

**Metrics**

- Factual correction probability versus prior confidence.
- Exact OCR, count, and attribute accuracy.
- Probability of confidently reproducing the incorrect prior.
- Expected loss reduction per transmitted bit.
- Regret relative to an oracle evidence-allocation policy.

**Why PSNR/LPIPS fail:** A perfectly plausible reconstruction containing the wrong number plate can have excellent visual similarity while communicating the wrong fact.

### 6. AI/source-side scope check

The research concerns learned evidence allocation, latent representations, generative conditioning, and receiver-model awareness. A noiseless rate-limited link is sufficient.

**Long-term scientific payoff:** A theory and learned encoder for distinguishing information that is missing, information that is recoverable, and information that requires explicit correction.

---

# Q2. Can a task-optimal representation be dangerously insufficient?

**Layer 1 — Future task uncertainty and asymmetric decision costs**

### 1. Core phenomenon and counterintuitive prediction

Suppose a robot observes a scene before learning which of several actions the receiver will request.

The sender could transmit:

- The answer to the most probable question.
- General-purpose scene information.
- A compact statement that certifies which actions are safe.

The third representation may outperform both conventional task-specific and reconstruction-oriented compression.

**Prediction:** Even when one downstream task is substantially more likely, a small probability of an alternative task can cause an abrupt change in the optimal semantic representation.

This is particularly likely when incorrect authorization is much more expensive than unnecessary refusal.

### 2. Two competing mechanistic explanations

**H1 — Task specialization.**  
The optimal bottleneck should concentrate on the most probable downstream decision. Performance degradation on alternative tasks is an acceptable consequence of limited capacity.

**H2 — Shared decision constraints.**  
When tasks share safety-relevant conditions, the optimal bottleneck preserves their common decision structure. A message can be useful precisely because it establishes what the receiver must avoid doing across multiple possible tasks.

### 3. Discriminating intervention and minimal math

**Single intervention:** Change the probability \(q\) of receiving an alternative downstream query after transmission.

Consider two independent binary variables \(U,V\), indicating whether actions A and B are safe. Both are safe with probability \(r=0.8\).

The sender has one bit. The receiver requests A with probability \(1-q\) and B with probability \(q\).

Assign losses:

- Unsafe authorization costs 25.
- Unnecessary refusal costs 1.
- Correct decisions cost 0.

Compare two representations.

**Specialized message**

\[
M_{\rm task}=U.
\]

The receiver knows exactly whether A is safe. For B, its optimal decision is refusal because unsafe authorization is expensive.

\[
R_{\rm task}=qr.
\]

**Shared certificate**

\[
M_{\rm cert}=U\land V.
\]

The receiver authorizes either requested action only when both are safe.

\[
R_{\rm cert}=r(1-r).
\]

The certificate wins when

\[
\boxed{q>1-r=0.2}.
\]

Thus, even when the original task accounts for 75% of requests, the shared certificate outperforms transmitting its exact answer.

The broader question is how such transitions behave with correlated tasks, imperfect source observations, larger message budgets, and learned representations.

### 4. Cheapest counterexample / falsification probe

Enumerate every binary encoder over the four possible states of \((U,V)\). Optimize the receiver decision for each message and query.

Then train a tiny categorical bottleneck on the same distribution.

Check whether:

- The predicted representation transition occurs.
- Other partitions outperform the proposed certificate.
- Learned encoders discover the correct partition.
- Small observation errors destroy the certificate's advantage.

If specialization remains nearly optimal across realistic task distributions and cost ratios, the research direction loses much of its motivation.

### 5. Ideal dataset, independent unit, and evaluation

**Samples**

Procedurally generated physical or simulated environments containing:

- Multiple objects and possible manipulation actions.
- Occluded obstacles or unstable object configurations.
- Several possible future queries per scene.
- Shared constraints across actions, such as clearance, support, or obstruction.

The future query is sampled only after encoding.

**Independent source unit:** An independently generated environment with a distinct physical configuration. Multiple queries from that environment are paired observations.

**Ground truth:** Object states, action feasibility, shared causal constraints, counterfactual action outcomes, and error costs.

**Metrics**

- Expected decision loss versus rate.
- Unsafe authorization probability.
- Unnecessary refusal probability.
- Worst-task and rare-task risk.
- Performance under changes in query distribution.
- Information retained about shared decision constraints.

**Why PSNR/LPIPS fail:** Two visually indistinguishable scenes can differ in whether an object is supported or a path is obstructed. Conversely, one safety certificate can support several decisions without reconstructing the scene.

### 6. AI/source-side scope check

The central problem is learning discrete or continuous representations that preserve future decision capabilities. Suitable methods include VQ models, task-conditioned bottlenecks, object-centric representations, and learned semantic tokens.

No channel model is required initially.

**Long-term scientific payoff:** A framework for determining which information can safely be discarded before the receiver's actual objective is known.

---

# Q3. Which semantic clues should be allowed to disappear together?

**Layer 2 — Semantic complementarity and channel-adaptive packetization**

### 1. Core phenomenon and counterintuitive prediction

Consider a message containing two pieces of evidence:

- A close-up showing an object identifier.
- A wider view establishing which physical object the identifier belongs to.

Receiving both can establish a reliable association. Receiving only one may produce ambiguity or an incorrect association.

Conventional intuition favors spreading important information across independently failing resources.

**Prediction:** When semantic evidence is sufficiently complementary, the sender should deliberately place it on resources whose delivery outcomes are positively correlated.

Both clues arriving together can be more valuable than frequently receiving one incomplete clue.

#### Channel and decision specification

| Element | Specification |
|---|---|
| Sender observes | Source scene, candidate semantic tokens, marginal delivery probabilities, and estimated joint delivery statistics |
| Sender knows this | Before assigning tokens to packet resources |
| Receiver observes | Successfully delivered packets and erasure indicators |
| Sender does not know | Actual future packet losses |
| AI decision | Which semantic tokens to group or separate across available resources |
| Wrong-decision cost | Incorrect object association, factual binding errors, unnecessary abstention, or wasted partial evidence |

A simple two-resource packet-erasure channel suffices.

### 2. Two competing mechanistic explanations

**H1 — Semantic substitutability.**  
Different views or tokens provide overlapping evidence. Either one is sufficient to support a useful decision. Their simultaneous loss should be avoided.

**H2 — Semantic complementarity.**  
The tokens jointly resolve ambiguity that neither can resolve individually. Separating them creates many low-value partial observations.

These mechanisms predict opposite preferences for channel-loss correlation.

### 3. Discriminating intervention and minimal math

**Single intervention:** Change the correlation of packet delivery while holding both marginal delivery probabilities fixed.

Let \(U(S)\) denote receiver utility when it receives token subset \(S\).

Define the semantic interaction

\[
\Delta_{AB}=
U(A,B)-U(A)-U(B)+U(\varnothing).
\]

Let \(p_A,p_B\) be the marginal delivery probabilities and \(j=P(A,B\text{ delivered})\).

Then

\[
\begin{aligned}
\mathbb E[U]
={}&U(\varnothing)\\
&+p_A[U(A)-U(\varnothing)]\\
&+p_B[U(B)-U(\varnothing)]\\
&+j\Delta_{AB}.
\end{aligned}
\]

Consequently,

\[
\boxed{\frac{\partial\mathbb E[U]}{\partial j}
=\Delta_{AB}}.
\]

| Semantic interaction | Preferred delivery behavior |
|---|---|
| \(\Delta_{AB}>0\) | Higher joint delivery |
| \(\Delta_{AB}<0\) | Lower joint delivery |
| \(\Delta_{AB}=0\) | Correlation is irrelevant |

The difficult research problem is predicting this interaction directly from source content before transmission.

### 4. Cheapest counterexample / falsification probe

Construct two synthetic tasks.

**Redundant evidence:** Either of two independently readable labels identifies the same object.

**Complementary evidence:** One token specifies an object and another specifies the attribute that must be associated with it.

Set both delivery probabilities to \(0.5\). Compare:

- Mutually exclusive delivery.
- Independent delivery.
- Perfectly correlated delivery.

Evaluate all four receiver input subsets with a frozen decoder.

The mathematical identity is exact under fixed subset utilities. The empirical proposal is weakened if real semantic tokens exhibit negligible interaction, interactions cannot be predicted from source features, or a compact fused token consistently dominates adaptive grouping at equal rate.

### 5. Ideal dataset, independent unit, and evaluation

**Samples**

Scenes containing multiple entities with deliberately ambiguous relationships:

- Identical packages with different destination labels.
- Multiple individuals performing different actions.
- Documents with values that must be associated with the correct table rows.
- Multi-view scenes where a close-up and a wide view jointly establish identity.

Include matched examples where the same visual clues are redundant.

**Independent source unit:** The underlying multi-entity scene, document, or event. Channel realizations are repeated measurements within that unit.

**Ground truth:** Entity identities, attribute bindings, spatial relationships, correct actions, and semantic evidence dependencies.

**Metrics**

- Binding and association error.
- Expected decision utility at matched marginal packet delivery.
- Empirical semantic interaction \(\Delta_{AB}\).
- Accuracy of predicting the interaction sign.
- Regret against oracle packet assignment.
- Performance under errors in channel-correlation estimates.

**Why PSNR/LPIPS fail:** All objects and attributes may appear visually correct while the receiver assigns the right attribute to the wrong object.

### 6. AI/source-side scope check

The channel is a small joint erasure distribution. The contribution lies in learning semantic dependencies, forming tokens, predicting subset utility, and adapting encoder packetization.

No physical resource allocation solver or detailed wireless model is necessary.

**Long-term scientific payoff:** A source-dependent criterion explaining when diversity, redundancy, or deliberate grouping is appropriate for semantic information.

---

# Q4. What is feedback actually telling a semantic encoder?

**Layer 2 — Shared receiver knowledge and adaptive semantic refresh**

### 1. Core phenomenon and counterintuitive prediction

A video sender often avoids retransmitting information that appears unchanged. This works when the receiver possesses the correct reference state.

After a packet loss, the source may change very little while the receiver's knowledge becomes badly outdated.

For example, a sender transmits that a vehicle has moved one position to the left. The receiver can interpret this innovation only if it knows the vehicle's preceding position.

**Prediction:** Feedback can deliver substantial value even when it provides almost no information about future channel quality. Its value may come primarily from revealing which semantic reference state the receiver actually possesses.

#### Channel and decision specification

| Element | Specification |
|---|---|
| Sender observes | Current and previous source frames, previously transmitted tokens, and delayed one-bit delivery feedback |
| Sender knows this | Before encoding the next frame |
| Receiver observes | Delivered messages and its own accumulated semantic state |
| Sender does not know | Future delivery outcomes or the receiver's complete internal reconstruction |
| AI decision | Send an absolute semantic refresh, a compact innovation, or omit unchanged content |
| Wrong-decision cost | Persistent identity drift, invalid updates, incorrect position estimates, or repeated transmission of already known information |

### 2. Two competing mechanistic explanations

**H1 — Channel prediction.**  
Feedback improves performance by revealing whether the channel is likely to remain good or bad. The encoder adjusts transmission effort accordingly.

**H2 — Knowledge synchronization.**  
Feedback improves performance by revealing which previous facts the receiver knows. The encoder changes the semantic content of the next message.

The two effects are usually entangled because recent packet delivery can reveal both channel conditions and receiver knowledge.

### 3. Discriminating intervention and minimal math

**Single intervention:** Replace genuine delivery feedback with matched proxy feedback that preserves predictive information about the next channel but breaks its direct connection to the receiver's actual history.

Let a persistent channel state \(S\) determine packet delivery probability \(p_S\). Conditional on \(S\), packet deliveries are independent.

Generate:

- \(F\), the actual previous delivery indicator.
- \(F'\), an independent delivery indicator generated under the same \(S\).

Both provide identical statistical information about the next delivery:

\[
P(D_{t+1}=1\mid F=f)
=
P(D_{t+1}=1\mid F'=f).
\]

Only genuine feedback reveals whether the receiver obtained the previous reference.

For a simplified encoding choice, let:

- \(a\) be the value of establishing the current primary state.
- \(b\) be the value of extra information that fits alongside a compact innovation.
- \(\pi\) be the sender's belief that the receiver has a valid reference, conditional on successful current delivery.

Compare the conditional utilities

\[
U_{\rm refresh}=a,
\qquad
U_{\rm innovation}=\pi a+b.
\]

The sender should refresh when

\[
\boxed{1-\pi>\frac{b}{a}}.
\]

The relevant adaptation variable is the probability that the receiver lacks the necessary reference.

### 4. Cheapest counterexample / falsification probe

Create a four-position moving-object sequence.

- The first packet describes the absolute position using two bits.
- The next position moves one step clockwise or counterclockwise.
- A two-bit refresh communicates the current position.
- A one-bit innovation communicates movement direction, leaving one bit for an independent attribute.

Compare four policies:

1. No feedback.
2. Genuine feedback.
3. Matched proxy feedback.
4. Oracle receiver-state knowledge.

Keep the source trajectories, channel statistics, and total transmission budgets identical.

If genuine and proxy feedback perform equally well despite an opportunity to exploit receiver-state knowledge, H2 is weakened. If the advantage persists under independent channel losses, the channel-prediction explanation becomes insufficient.

### 5. Ideal dataset, independent unit, and evaluation

**Samples**

Temporally structured sequences with controllable persistence and semantic change:

- Moving objects with persistent identities.
- Warehouse inventory with occasional additions and removals.
- A machine dashboard with slowly varying readings and rare alarm changes.
- Multi-object interactions involving occlusion and reappearance.

Each sequence should support counterfactual packet histories while retaining identical underlying source events.

**Independent source unit:** An entire independently generated trajectory or event sequence. Consecutive frames and repeated loss traces are dependent observations.

**Ground truth:** Absolute object states, state transitions, persistent identities, receiver reference validity, factual changes, and downstream action outcomes.

**Metrics**

- Time-integrated factual error.
- Error persistence after a packet loss.
- Time required to restore correct receiver knowledge.
- Identity drift and missed-event probability.
- Useful information per transmitted bit, including feedback overhead.
- Performance gap between genuine and matched proxy feedback.

**Why PSNR/LPIPS fail:** A temporally plausible reconstruction can maintain an incorrect object identity or stale alarm state for many frames. The duration and downstream consequences of that error are central.

### 6. AI/source-side scope check

This is a sequential representation-learning problem involving temporal memory, predictive coding, shared context, and adaptive semantic refresh.

A basic Bernoulli or two-state erasure model is enough. The research can use recurrent encoders, video transformers, conditional generative models, or autoregressive token models without developing a physical-layer feedback protocol.

**Long-term scientific payoff:** A theory of communication in which the sender explicitly models what the receiver knows and estimates when that knowledge has become unreliable.

---

# Comparative assessment

These are prospective research judgments. The mechanisms and predictions above are first-principles hypotheses, without a literature-based novelty assessment or empirical validation.

| Criterion | Q1. Prior correction | Q2. Future tasks | Q3. Semantic grouping | Q4. Shared knowledge |
|---|---|---|---|---|
| Scientific depth | Very high | Very high | High | Very high |
| Direct channel adaptation | Limited initially | Limited initially | **Excellent** | **Excellent** |
| Fit with generative AI | **Excellent** | High | High | Very high |
| Clean mathematical starting point | Excellent | Excellent | **Excellent** | Excellent |
| Cheapest initial validation | Very cheap | Very cheap | Very cheap | Cheap |
| Main research risk | Effect depends on decoder behavior | Toy results may not generalize | Interaction may be weak in learned tokens | Receiver-state uncertainty is difficult to model |
| Potential for 1–2 years of work | High | High | High | **Very high** |

# My recommendation

## Primary direction — Q3 followed by Q4

I would start with **Q3, semantic complementarity under correlated delivery**, and develop toward **Q4, receiver knowledge synchronization**.

They form a coherent sender-side research program.

### Stage 1 — Establish the phenomenon

Demonstrate that the value of a semantic token depends on which other tokens arrive. Identify conditions under which conventional diversity intuition reverses.

### Stage 2 — Learn the sender decision

Train a source encoder to predict semantic interaction and select token grouping using simple channel statistics. Compare it with fixed packetization, importance-based protection, redundancy, and learned joint coding.

### Stage 3 — Extend from spatial to temporal dependencies

Investigate how previously delivered semantic information changes the value of current tokens. Introduce limited feedback and distinguish knowledge synchronization from channel prediction.

### Stage 4 — Introduce generative receiver priors

Incorporate Q1 by studying whether a receiver can regenerate missing information, confidently invent it, or require explicit correction.

The resulting overarching research question is:

> **How should a semantic sender decide what to transmit when the value of each piece of information depends on what the receiver already knows, what it can infer, and what other information will successfully arrive?**

This gives the advisor a substantive channel-adaptive research program while keeping the researcher's central contributions in AI, semantic representation, generative modeling, and source-side decision-making.