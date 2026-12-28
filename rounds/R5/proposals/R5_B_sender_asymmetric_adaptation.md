# Round 5 — Track B: Three channel-adaptive AI research directions

My central recommendation is to study **when the channel changes what information the AI should create at the sender**.

A receiver can estimate channel quality perfectly and still lack the information needed to perform its task. This opens a substantially stronger research direction than improving receiver-side CSI estimation.

The three proposals below exploit different reasons for that information deficit.

| | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Core mechanism | Non-refinable semantic representations | Complementary reception across users | Channel-dependent distributed inference |
| Channel variable | Temporal predictability | Cross-user erasure correlation | Spatial structure of erasures |
| AI decision | Which semantic representation to start | Which shared or private information to encode | Which contextual evidence to retrieve |
| Feedback meaning | How much time remains? | Who received what? | Which evidence is useful? |
| Why perfect receiver CSI fails | Wrong representation already committed | Missing cross-user information | Relevant context was never transmitted |
| Primary theoretical tool | Successive refinement | Broadcast coding | Distributed source coding |
| My priority | **2** | **3** | **1** |

All three have analytical examples where adaptive transmission beats an arbitrary blind encoder even after giving the blind encoder additional reliable payload capacity.

These are proposed research questions. The analytical examples establish that the mechanisms can exist. Their prevalence in natural visual data remains the scientific question.

---

## Common experimental contract

I would impose the following contract on all three projects from day one.

- **Resource accounting.** One feedback bit consumes one channel use and one unit of energy. The feedback-free competitor receives an additional guaranteed reliable forward bit. All other transmission opportunities remain identical.
- **Receiver strength.** Give the competing receiver instantaneous, perfect channel-state information, the full observation history, calibrated continuous confidence, and the correct source distribution.
- **Encoder strength.** Allow the blind sender arbitrary joint encoding, optimized packet ordering, source-dependent decisions, progressive representations, unequal error protection, and FEC/MDS.
- **Channel controls.** Match marginal delivery probabilities, transmission energy, deadlines, and source distributions. Manipulate the dependence structure of the channel.
- **Statistical independence.** Split and bootstrap by original source units. Multiple channel realizations of one image are paired measurements of that image.

The analytical examples use fixed-energy binary channels with externally specified erasures. Their guarantees are conditional on that model.

---

# Proposal 1 — When should a semantic transmitter abandon successive refinement?

### 1. Scientific question

**Can a one-bit prediction of the remaining transmission horizon justify starting a fundamentally different visual representation, even when an optimally trained progressive encoder can use every available channel symbol?**

### Three-minute explanation

Imagine a drone sending an image before its connection disappears.

It can start sending a compact description of the objects in the scene. Alternatively, it can start a detailed description of their appearance, which becomes useful only after enough packets arrive.

The obvious solution is to send the compact description first and refine it afterward.

But what if the best compact description consumes capacity that the detailed description cannot reuse? A semantic scene graph, for example, may be useful for answering relational questions while contributing little toward recovering fine visual identities.

A single bit predicting whether the connection will last could change the entire representation the transmitter should construct.

The research challenge is to discover **which semantic tasks exhibit this incompatibility and how strongly the channel must be predictable before specialization becomes worthwhile**.

### 2. Information and decision structure

| Time | Sender | Receiver |
|---|---|---|
| \(t-1\) | Has no current channel observation | Observes previous delivery state |
| \(t=0\) | Receives one delayed feedback bit and observes image \(X\) | Knows its channel history |
| \(t=1\) | Commits to the first \(n\) representation bits | Receives guaranteed prefix |
| \(t=2\) | Transmits another \(n\) bits | Receives them or experiences a complete burst erasure |
| Deadline | No further repair | Answers both semantic tasks |

Let \(S_t\in\{0,1\}\) denote whether the second block survives.

Use a symmetric Markov channel with

\[
P(S_t=1)=\frac12,\qquad
P(S_t=S_{t-1})=\rho.
\]

The sender receives \(S_{t-1}\).

**Exact AI decision**

Choose between:

- \(E_{\text{compact}}\), optimized for completing a low-rate semantic task.
- \(E_{\text{detailed}}\), optimized for a higher-value task requiring a longer representation.
- \(E_{\text{progressive}}\), an unrestricted shared representation that attempts to serve both.

For a VAR or VQ-based implementation, this could mean changing the token vocabulary, the initial generation scales, and which semantic attributes the encoder preserves.

**Cost of choosing incorrectly**

A premature commitment to detailed reconstruction can leave the receiver with an unusable prefix. A conservative commitment can waste a long transmission opportunity on information that contributes little toward the detailed task.

**Why zero-pilot receiver CSI cannot replicate it**

The receiver may learn immediately that the second block will be erased. It cannot retroactively change the information contained in the first block.

The following example makes this limitation quantitative.

### 3. Core phenomenon — The value of predicting semantic commitment

Suppose the image contains two independent semantic answers:

\[
A\sim U(\{0,1\}^{n}),\qquad
B\sim U(\{0,1\}^{2n}).
\]

Define utility by exact answer recovery:

\[
U=\mathbf 1[\hat A=A]+1.5\mathbf 1[\hat B=B].
\]

The channel delivers either \(n\) or \(2n\) bits with equal probability.

A simple adaptive strategy sends \(A\) when predicting a short horizon and \(B\) when predicting a long horizon.

For \(\rho=0.95\), its expected utility is at least

\[
U_{\mathrm{adaptive}}
\geq \frac12+\frac{1.5}{2}(0.95)
=\boxed{1.2125}.
\]

Now give the blind sender **one additional reliable forward bit**. Its short and long representations can contain \(n+1\) and \(2n+1\) bits respectively.

Let \(\delta=2^{1-n}\).

Even an arbitrary nonlinear encoder satisfies

\[
P(\hat B_{\mathrm{short}}=B)\leq\delta.
\]

Furthermore, the probability of correctly recovering both independent answers from the long transcript is at most

\[
\frac{2^{2n+1}}{2^{3n}}=\delta.
\]

The same bound applies to jointly recovering \(A\) from the prefix and \(B\) from the full transcript.

Combining these inequalities gives

\[
U_{\mathrm{blind}}\leq 1+1.5\delta.
\]

At \(n=12\):

| Strategy | Expected utility |
|---|---:|
| Any blind encoder, including extra reliable bit | \(\leq 1.00073\) |
| Simple delayed-feedback strategy | \(\geq 1.21250\) |

This is a counting bound over arbitrary representations. A better FEC scheme or a better-calibrated decoder cannot evade it.

**Same-mean channel flip**

| Channel persistence | Mean second-block delivery | Optimal interpretation of previous success |
|---|---:|---|
| \(\rho=0.95\) | 50% | Start detailed representation |
| \(\rho=0.50\) | 50% | Feedback carries no predictive information |
| \(\rho=0.05\) | 50% | Start compact representation |

The sender's decision reverses while average delivery remains unchanged.

There is an equally important source-side control. If \(A\) is already the first \(n\) bits of \(B\), a blind progressive code can achieve both rate-specific objectives. The proposed mechanism disappears.

That interaction between **channel predictability and semantic refinability** is the scientific target.

### 4. Competing explanations

**H1 — Semantic representations have incompatible rate optima.**

Some visual tasks require fundamentally different information at different transmission horizons. Predictive feedback becomes valuable because the sender can choose among incompatible representations.

**H2 — A sufficiently good progressive representation closes the gap.**

The apparent gain comes from undertrained scalable encoders, premature architectural restrictions, or insufficient redundancy.

This is a serious threat. [Bandwidth-Agile Image Transmission with DeepJSCC](https://arxiv.org/abs/2009.12480) already reports that progressive image transmission can approach separately optimized representations. The underlying theoretical issue dates back to [Equitz and Cover's successive refinement framework](https://isl.stanford.edu/~cover/papers/paper94.pdf).

The new question concerns the semantic conditions under which that favorable behavior breaks down.

### 5. Decisive mechanistic intervention

**Manipulate only the temporal predictability \(\rho\).**

Construct traces with identical counts of successful and erased extension blocks, identical source samples and identical feedback cost.

Evaluate:

1. Predictable persistence.
2. Independent delivery.
3. Predictable alternation.

At each setting, retrain or optimize the blind policy for the actual channel distribution.

The predicted signature is a minimum feedback advantage around \(\rho=0.5\), with gains emerging toward both extremes and opposite representation decisions at those extremes.

A shuffled-feedback control should eliminate the advantage.

### 6. Cheapest falsification experiment

Before training a communication network:

1. Generate the independent \(A,B\) example and verify the counting bounds.
2. Gradually replace independent attributes of \(A\) with attributes already present in \(B\).
3. Use small empirical semantic alphabets to enumerate or optimize nested code partitions.
4. Measure the utility gap between separately optimized short/long representations and the best shared progressive representation.

Define

\[
G_{\mathrm{refine}}=
\frac{U_{\mathrm{short}}^*+U_{\mathrm{long}}^*}{2}
-U_{\mathrm{progressive}}^*.
\]

**Kill criterion:** If \(G_{\mathrm{refine}}\) is consistently negligible on realistic semantic tasks, predictive feedback has little room to justify its cost.

This test can be conducted using ground-truth semantic attributes before training any image encoder.

### 7. Dataset and verifiable evaluation

**Primary dataset — [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/).**

CLEVR supplies scene graphs containing object properties, positions and relationships, together with executable question programs.

Construct two task families on scenes containing sufficiently many objects:

- **Compact task:** Recover size and material for six objects in a predetermined spatial order.
- **Detailed task:** Recover the eight-color identities of eight objects in that order.

These give nominal answer lengths of 12 and 24 bits. Measure their empirical dependence rather than assuming the idealized independent-source model holds.

For the nested positive control, use the first four color identities as the compact task.

| Metric | Purpose |
|---|---|
| Compact answer exact match | Short-horizon semantic success |
| Detailed answer exact match | Long-horizon semantic success |
| Weighted expected utility | Primary endpoint |
| Semantic regret against horizon oracle | Cost of commitment |
| Refinement gap | Proposed mechanism |
| Representation-selection frequency | Verify channel-induced decision reversal |

**Independent unit:** One original CLEVR scene, with all related questions grouped together.

**PhD-depth contribution:** A theory and practical diagnostic for deciding when channel-adaptive semantic specialization is warranted, followed by a learned encoder that discovers shared and incompatible semantic information automatically.

---

# Proposal 2 — When should a broadcast AI create common knowledge or complementary knowledge?

### 1. Scientific question

**Can the correlation of packet losses across receivers determine whether a visual transmitter should encode shared semantic features, private task features, or complementary representations that become useful through feedback?**

### Three-minute explanation

A camera broadcasts an indoor scene to two intelligent receivers.

One receiver needs object identities. The other needs information about scene geometry. Both benefit from understanding traversable space.

Suppose both receivers successfully receive half of the first transmissions.

In one environment, they usually succeed and fail together. In another, whenever one misses a packet, the other receives it.

Their individual channel quality is identical in both environments.

But the best transmitted representation can change completely. Under complementary reception, the sender can use information already held by one receiver to deliver a different semantic fact to the other.

The deeper question is whether an AI can learn visual features whose **usefulness depends on the information distributed across receivers**.

### 2. Information and decision structure

There are two receivers, \(R_1\) and \(R_2\), with distinct downstream tasks.

The sender observes a shared image \(X\).

| Stage | Operation |
|---|---|
| 1 | Sender broadcasts one \(n\)-bit representation |
| 2 | Each receiver independently observes its actual reception outcome, according to the specified joint channel law |
| 3 | \(R_1\) sends one receipt bit |
| 4 | Sender broadcasts one additional \(n\)-bit representation over a reliable opportunity |
| Deadline | Each receiver performs its own task without communicating with the other |

Write the first-stage receipt indicators as \(E_1,E_2\).

Set

\[
P(E_1=1)=P(E_2=1)=0.5
\]

and manipulate

\[
q=P(E_1\neq E_2).
\]

Use the symmetric joint law

\[
P(10)=P(01)=q/2,\qquad
P(00)=P(11)=(1-q)/2.
\]

**Exact AI decision**

The transmitter chooses among:

- A shared scene representation useful to both users.
- Private task-specific visual representations.
- A jointly encoded representation whose semantic interpretation depends on a subsequent complementary message.

After feedback, it must choose which visual information to generate for the second broadcast.

**Cost of choosing incorrectly**

A packet may redundantly describe something both users already know while leaving an entire private task unresolved.

**Why zero-pilot receiver CSI cannot replicate it**

Even if both receivers know exactly which packets reached both users, they cannot change the second transmitted message. Nor can either receiver access the other's observations.

The following bound shows that optimal blind coding does not generally eliminate this problem.

### 3. Core phenomenon — Cross-user correlation changes the optimal semantic representation

Consider three independent, uniformly distributed \(n\)-bit semantic variables:

- \(A\), useful to \(R_1\).
- \(B\), useful to \(R_2\).
- \(C\), useful to both.

Define total utility

\[
U=
\mathbf 1[\hat A_1=A]
+\mathbf 1[\hat B_2=B]
+0.65\sum_{i=1}^{2}\mathbf 1[\hat C_i=C].
\]

#### Environment A — Perfectly complementary losses

Let \(q=1\).

The sender first broadcasts

\[
M_1=A\oplus B.
\]

The feedback bit reveals which receiver obtained this message.

- If \(R_1\) received it, broadcast \(B\).
- If \(R_2\) received it, broadcast \(A\).

Both receivers recover their private answers.

\[
U_{\mathrm{adaptive}}=2.
\]

Even with a feedback crossover probability of 3%, this strategy achieves at least

\[
U_{\mathrm{adaptive}}\geq 1.94.
\]

#### Strongest blind competitor

Give the feedback-free transmitter \(2n+1\) total forward bits, including one additional reliable bit.

Because both receivers have identical marginal channels, the expected utility of any blind scheme can be evaluated using a virtual receiver that runs both decoding algorithms on the same received transcript.

That virtual receiver faces three independent targets with weights \(1,1,1.3\).

- With only \(n+1\) received bits, it can reliably recover at most one target, whose largest weight is \(1.3\).
- With \(2n+1\) received bits, it can reliably recover at most two targets, whose largest combined weight is \(2.3\).

A finite-length counting argument bounds the additional accidental successes by \(2\delta\), where \(\delta=2^{1-n}\).

Therefore,

\[
U_{\mathrm{blind}}\leq
\frac{1.3+2.3}{2}+2\delta.
\]

At \(n=12\):

\[
\boxed{U_{\mathrm{blind}}\leq1.80098.}
\]

The noisy-feedback scheme still wins.

#### Environment B — Perfectly synchronized losses

Let \(q=0\).

Both receivers now obtain exactly the same packets. Even with feedback, there is no complementary side information to exploit.

A simple strategy transmits \(A\) first and \(C\) second, achieving

\[
U=0.5+1.3=1.8.
\]

The corresponding counting bound is essentially tight.

| Property | Synchronized losses | Complementary losses |
|---|---:|---:|
| Each receiver's first-packet reliability | 50% | 50% |
| Total scheduled channel uses | Same | Same |
| Best blind utility upper bound, \(n=12\) | 1.801 | 1.801 |
| Achievable adaptive utility | 1.800 | 2.000 |
| Valuable representation | Shared scene semantics | Complementary private semantics |

The source of the advantage is the joint reception structure.

### 4. Competing explanations

**H1 — Cross-user reception correlation changes the semantic decomposition itself.**

A learned encoder should discover different shared, private and complementary features as cross-user erasure correlation changes.

**H2 — Conventional network coding completely explains the gains.**

A fixed visual backbone, conventional source compression, and feedback-assisted XOR or retransmission may capture essentially all the benefit.

This is the most serious objection to Proposal 2. Feedback-assisted XOR coding is established in [broadcast erasure-channel research](https://arxiv.org/abs/1211.5358), and learned multi-user semantic fusion has also been explored in [multi-user semantic communication](https://arxiv.org/abs/2406.10556).

The research contribution must establish when the channel changes **what the visual encoder should represent**, beyond choosing a conventional packet combination.

### 5. Decisive mechanistic intervention

**Manipulate only \(q\), the cross-user loss disagreement probability.**

Start with fixed individual reception traces. Rearrange their pairing to control cross-user dependence while preserving each receiver's marginal reliability.

Compare:

1. Channel-adaptive learned semantic decomposition.
2. Fixed learned representations plus optimal feedback-assisted XOR.
3. Fixed shared/private decomposition with optimized retransmission.
4. Blind joint encoder with an additional reliable payload bit.
5. Fully informed Bayesian task decoders.

Measure whether the learned encoder changes which visual attributes are embedded in its first transmission.

The key result would be that the best decomposition changes even after optimizing conventional feedback coding.

### 6. Cheapest falsification experiment

Start with a table of ground-truth semantic attributes.

For each source instance, extract three discrete variables representing object identity, depth and shared scene structure.

Then:

- Estimate task overlap and source dependence.
- Enumerate small-alphabet packet assignments.
- Evaluate ordinary repetition, XOR, shared semantic messages and feedback-conditioned messages.
- Vary \(q\) without changing the marginal channels.
- Compare the best fixed decomposition against independently optimized decompositions for each \(q\).

**Kill criterion:** If a fixed choice of semantic variables followed by conventional network coding matches the channel-specialized solution across the entire correlation sweep, the proposed AI contribution is too weak.

The underlying communication result may remain interesting, but I would discontinue it as the primary AI-focused PhD direction.

### 7. Dataset and verifiable evaluation

**Primary dataset — [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html).**

It contains 1,449 densely labeled RGB-depth image pairs from 464 indoor scenes, including semantic labels and object instances.

A concrete task design is:

| Semantic component | Ground-truth target |
|---|---|
| Private \(A\) | Object-category occupancy on a spatial grid |
| Private \(B\) | Quantized depth or near-field occupancy |
| Shared \(C\) | Floor/free-space structure derived from annotations |

Begin with 3-by-4 binary grid targets to connect to the analytical experiment. Then move to dense prediction.

| Metric | Purpose |
|---|---|
| Per-user exact grid accuracy | Analytical correspondence |
| Semantic segmentation mIoU | Object understanding |
| Depth RMSE and threshold accuracy | Geometry reconstruction |
| Shared free-space IoU | Common knowledge |
| Joint task-completion probability | Both receivers succeed |
| Adaptive decomposition gain over optimized XOR | Primary AI contribution |

**Independent unit:** Original indoor scene. Keep images from the same scene within one split.

**PhD-depth contribution:** Learning a channel-dependent decomposition of shared and private visual information, with a theory connecting cross-user reception correlation, task overlap and the usefulness of semantic network coding.

---

# Proposal 3 — Which past should an AI retrieve when the channel determines what it can see?

### 1. Scientific question

**When a receiver observes only a channel-selected subset of a changing scene, how should one feedback bit determine which historical visual context a remote AI retrieves and transmits?**

### Three-minute explanation

Imagine four cameras monitoring different regions of a city.

A receiver must identify genuine changes between current observations and an archived map. Due to burst losses, only two cameras' current images arrive.

The archive server has all four historical images but does not know which current images reached the receiver.

Sending historical information about a missing camera may be useless. However, the obvious strategy of always requesting the matching reference can also waste bandwidth when changes are sparse enough for a universal compressed reference to work.

The scientific question is:

**When does the structure of channel erasures make interactive, context-selective AI retrieval fundamentally more valuable than a universal compressed memory?**

This proposal connects channel adaptation to retrieval-augmented vision, distributed inference and temporal semantic modeling.

### 2. Information and decision structure

There are three distinct components:

- Four physically separate cameras observing the current scene.
- An archive server storing historical observations.
- A fusion receiver responsible for change detection.

Use four regions arranged in a 2-by-2 grid:

\[
\begin{matrix}
1&2\\
3&4
\end{matrix}
\]

Let \(X_i\) be the historical reference and \(Y_i\) the current observation.

The receiver must estimate changes

\[
D_i=X_i\oplus Y_i
\]

in the binary analytical model.

| Time | Information available |
|---|---|
| \(t=0\) | Archive knows all \(X_i\). Cameras independently observe their respective \(Y_i\). |
| \(t=1\) | Exactly two current observations reach the receiver. |
| \(t=2\) | Receiver sends one feedback bit to the archive. |
| \(t=3\) | Archive selects and transmits a \(2n\)-bit contextual representation. |
| Deadline | Receiver produces change maps for the two observed regions. |

The cameras cannot jointly encode one another's observations. The historical archive has no direct access to current images.

These are essential information constraints.

**Exact AI decision**

The archive must decide whether to retrieve:

- Historical context for a specific row.
- Historical context for a specific column.
- A compressed reference spanning several regions.
- A universal context representation capable of serving any surviving group.

A learned version could use feedback-conditioned retrieval over VQ tokens or historical visual memory, followed by conditional feature generation.

**Cost of choosing incorrectly**

The receiver can confuse persistent structures with new objects or fail to identify genuine changes because the relevant historical evidence was omitted.

**Why zero-pilot receiver CSI cannot replicate it**

The receiver already knows the exact surviving camera subset. Give it perfect CSI and every local confidence score.

It still does not possess the corresponding historical references. Only the sender can decide which references enter the limited downlink message.

### 3. Core phenomenon — The geometry of erasures determines the value of context

Define four possible surviving subsets:

\[
R_0=\{1,2\},\quad R_1=\{3,4\},
\]

\[
C_0=\{1,3\},\quad C_1=\{2,4\}.
\]

Let

\[
P(R_0)=P(R_1)=r/2,
\]

\[
P(C_0)=P(C_1)=(1-r)/2.
\]

For every value of \(r\):

- Exactly two cameras succeed.
- Every camera has 50% marginal delivery probability.
- The number of received current-source bits is identical.
- The feedback and archive budgets are identical.

Only the spatial structure of the burst changes.

#### An analytical separation

Assume

\[
X_i\sim U(\{0,1\}^{n}),
\]

\[
Y_i=X_i\oplus D_i,\qquad
D_{ij}\sim\operatorname{Bernoulli}(0.3),
\]

independently across regions and positions.

Success requires exact change recovery for both observed regions.

For \(r=0.9\), use the feedback bit to distinguish the two row masks, and transmit their corresponding archive references.

This guarantees

\[
P_{\mathrm{adaptive}}(\text{success})\geq0.9.
\]

With a 3% feedback crossover probability, the lower bound remains

\[
0.9(0.97)=\boxed{0.873}.
\]

Now consider an arbitrary blind archive encoder with \(2n+1\) reliable bits.

For additional generosity, give its decoder **all four current observations**, including the two that were erased.

Any two distinct requested masks jointly cover at least three regions. If the same archive message supports successful decoding of two masks, it must allow recovery of at least \(3n\) independent change bits.

For \(n=64\), the probability mass of the most likely \(2^{129}\) strings among 192 independent Bernoulli(0.3) bits is approximately

\[
\epsilon=0.00017181.
\]

This is obtained directly by summing binomial probabilities in descending likelihood order.

There are six pairs of distinct masks. Thus, by a union bound,

\[
P_{\mathrm{blind}}(\text{success})
\leq \max_M P(M)+6\epsilon.
\]

At \(r=0.9\):

\[
\boxed{P_{\mathrm{blind}}(\text{success})\leq0.45104.}
\]

| Strategy | Exact change-recovery probability |
|---|---:|
| Arbitrary blind archive code, extra reliable bit and genie current observations | \(\leq45.11\%\) |
| Simple context selection, noisy one-bit feedback | \(\geq87.30\%\) |
| Simple context selection, clean feedback | \(\geq90.00\%\) |

The upper bound includes nonlinear source compression, universal parity representations, and optimal Bayesian decoding.

#### Same-mean decision reversal

| Channel geometry | Marginal reliability | Preferred retrieval decision |
|---|---:|---|
| \(r=0.9\) | 50% per camera | Retrieve row-conditioned context |
| \(r=0.5\) | 50% per camera | One bit cannot identify all four masks |
| \(r=0.1\) | 50% per camera | Retrieve column-conditioned context |

The feedback vocabulary itself must change with the channel.

#### The deeper prediction — Source change entropy creates three regimes

Let

\[
h=H_2(p)
\]

be the binary entropy of a change bit.

In the idealized large-block model, distributed source coding suggests the following regimes.

| Change entropy | Predicted strategy |
|---|---|
| \(h<1/2\) | Universal compressed references can serve every mask |
| \(1/2<h<2/3\) | One feedback bit can select between two compressed groups covering three regions each |
| \(h>2/3\) | The archive must specialize strongly toward particular surviving masks |

The reasoning is simple.

A universal archive representation needs approximately \(4nh\) bits to cover four regions using their current observations as decoder side information. A representation covering three regions needs approximately \(3nh\). The available budget is \(2n\).

For the middle regime, group the four requests into two pairs of overlapping masks. Each pair jointly covers three regions. Send independent compressed reference descriptions for those three regions, and decode only the two with available current observations.

This follows the classical distributed source coding framework described in [MIT's information theory course notes](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/5d8f16adc3385c9ff2975b121bd620e4_MIT6_441S16_course_notes.pdf).

The novel AI research opportunity is identifying whether analogous transitions exist for real, structured visual changes under semantic distortion.

### 4. Competing explanations

**H1 — Channel-conditioned context selection has a fundamental advantage.**

The historical information required for accurate inference depends jointly on the channel-selected current evidence and the semantic unpredictability of the source.

**H2 — Universal distributed compression eliminates the need for interaction.**

A sufficiently good syndrome code, conditional visual codec or generative prior can recover the necessary context from a fixed archive representation.

H2 should win in some regimes. Predicting those regimes is a central part of the research.

Recent work on [collaborative selective transmission for multimodal inference](https://arxiv.org/abs/2608.22115) also motivates a strong learned query-response competitor. The proposed distinction is to characterize the interaction between channel-mask geometry and source conditional entropy under explicitly charged feedback.

### 5. Decisive mechanistic intervention

**Manipulate only the orientation probability \(r\).**

Keep fixed:

- Historical and current images.
- The number of received camera observations.
- Each camera's marginal reception rate.
- Archive downlink capacity.
- Feedback budget and reliability.
- Energy and deadline.

Sweep from horizontal burst patterns to vertical burst patterns.

Test whether:

1. The optimal feedback vocabulary rotates with the channel geometry.
2. The archive's selected contextual features follow that rotation.
3. Universal compression becomes competitive when conditional change entropy decreases.

Include a control in which the archive receives a feedback bit with the correct marginal distribution but shuffled across instances.

### 6. Cheapest falsification experiment

This proposal has an unusually inexpensive analytical screening procedure.

**Step A — Exact finite-block calculation**

For three required regions, calculate the probability mass covered by the largest \(2^{2n+1}\) conditional source sequences.

I evaluated this calculation for several source change rates.

| Bits per region | Change probability | Maximum covered probability mass for three regions |
|---:|---:|---:|
| 64 | 0.25 | 0.01835 |
| 64 | 0.30 | 0.000172 |
| 128 | 0.25 | 0.000631 |
| 128 | 0.30 | \(4.87\times10^{-8}\) |

These are analytical source-code bounds, not neural network results.

**Step B — Real annotation experiment**

Using existing change masks:

1. Construct four-region samples.
2. Estimate conditional change predictability.
3. Compare universal compressed masks against mask-selective archive retrieval.
4. Add a classical distributed syndrome-coding baseline.
5. Measure the gain at equal total transmitted bits.

**Kill criterion:** If the relevant change masks are sufficiently predictable that universal compression achieves essentially the same downstream performance across all channel geometries, this application does not justify interactive context selection.

That is a particularly important test because many real change-detection datasets contain sparse changes.

### 7. Dataset and verifiable evaluation

**Primary dataset — [LEVIR-CD](https://justchenhao.github.io/LEVIR/).**

It contains 637 pairs of 1024-by-1024 aerial images with expert-annotated building changes. Geospatial information is also available.

Use the earlier image as archive data and the later image as current camera data.

Partition each image pair into four spatial regions. Apply the controlled row/column erasure mechanism to current observations.

| Metric | Purpose |
|---|---|
| Change-class F1 | Primary semantic detection accuracy |
| Change-class IoU | Spatial reconstruction accuracy |
| False-change rate | Hallucinated semantic changes |
| Missed-change rate | Omitted genuine changes |
| Exact coarse change-grid recovery | Connection to analytical model |
| Retrieval orientation accuracy | Verify channel-induced context selection |
| Performance relative to universal syndrome coding | Mechanistic validation |

Evaluate observed regions as the primary endpoint and report whole-scene performance separately, including the cost of unavailable observations.

**Independent unit:** Original geospatial image pair. Group spatially overlapping or nearby samples when splitting and bootstrapping.

**PhD-depth contribution:** A theory of feedback-conditioned visual memory retrieval, together with a practical learned distributed codec that discovers which historical context is worth retrieving under different channel structures.

---

# Comparative stress test

| Stress test | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Zero-pilot causal Bayesian CSI | Cannot rewrite committed prefix | Cannot modify common broadcast | Cannot access untransmitted archive |
| Equal-resource FEC/MDS | Arbitrary nested-code upper bound | Arbitrary blind broadcast upper bound | Arbitrary distributed-code upper bound |
| Continuous local confidence | Included in decoder bound | Included in virtual receiver bound | Even genie current observations allowed |
| Optimal static/anytime policy | Arbitrary progressive representation | Arbitrary joint representation | Arbitrary universal archive representation |
| Same average reliability | Temporal correlation | Cross-user correlation | Spatial erasure geometry |
| Genuine sender-side AI decision | Representation commitment | Semantic decomposition | Context retrieval |
| Main scientific vulnerability | Natural tasks may be refinable | Traditional XOR may explain everything | Real changes may be too compressible |
| Cheapest early test | Attribute partition optimization | Discrete semantic coding | Conditional entropy and coverage bounds |

---

# My recommendation

## First choice — Proposal 3

**Channel-conditioned visual context retrieval**

This has the strongest combination of:

- A source-modeling problem that fits your AI strengths.
- A meaningful bidirectional communication mechanism.
- An analytical separation against powerful blind coding.
- A falsifiable prediction about when feedback becomes unnecessary.
- A natural route toward retrieval, VQ-based memory, generative inference and conditional visual compression.

Its most promising thesis-level question is:

> How do channel erasure geometry and source conditional entropy jointly determine the minimum interaction required for reliable semantic inference?

That question can sustain theoretical, algorithmic and experimental contributions.

## Second choice — Proposal 1

**Channel predictability and semantic non-refinability**

This is probably the easiest to explain to an advisor and the easiest to connect directly to DeepJSCC, SwinJSCC and VAR.

The key risk is that the optimal representations may be almost perfectly refinable on realistic tasks. I would establish the refinement gap before investing in model development.

## Third choice — Proposal 2

**Correlation-adaptive multi-user semantic decomposition**

This has a clean channel mechanism and a convincing information-theoretic separation. Its main risk is that the adaptation could reduce to traditional network coding with a fixed AI frontend.

It becomes a strong AI PhD direction only if the learned semantic representation itself changes substantially with cross-user channel correlation.

---

**Overall conclusion:** The most productive way to escape the zero-pilot receiver objection is to study the value of information available **before the transmitter commits its limited communication budget**.

All three proposals deliberately grant the receiver perfect channel knowledge. What remains is a decision about which semantic information should exist in the transmitted representation in the first place. That is where channel-adaptive AI has a defensible scientific role.