# R2-A — Speculative Decoding as a Semantic Communication Mechanism

I would prioritize three questions that transfer different parts of speculative decoding into communication.

| Priority | Research question | Imported mechanism | Layer | Principal scientific opportunity |
|---|---|---|---|---|
| **1** | Should a receiver speculate wider or deeper as channel delay changes? | Speculative execution trees | L2 | A provable reversal in compute allocation |
| **2** | Can shared drafts replace transmitted generative tokens while preserving the exact source distribution? | Distribution-preserving speculative sampling | L1 | A communication bottleneck governed by likelihood-ratio tails |
| **3** | Can packet-loss correlation change which hypotheses an AI should generate before verification? | Parallel candidate drafting and cascaded verification | L1 + L2 | Different optimal semantic candidates under identical marginal packet loss |

These are first-principles research hypotheses. The numerical examples below are analytical constructions, not experimental results or claims of literature novelty.

## Common experimental contract

All three questions should operate under the same resource accounting.

\[
B=B_{\mathrm{forward}}+B_{\mathrm{feedback}}
+B_{\mathrm{metadata}}+B_{\mathrm{redundancy}}
\]

\[
C=C_{\mathrm{edge}}+C_{\mathrm{cloud}}
+C_{\mathrm{draft}}+C_{\mathrm{verify}}+C_{\mathrm{recovery}}
\]

Every experiment must compare methods at matched \(B\) and \(C\), including rejected proposals, duplicated computation and recovery attempts. For latency experiments, accelerator parallelism and elapsed time must also be controlled.

Three mandatory baselines are direct transmission, optimized forward error correction, and the best static speculative policy. Each question additionally needs a stronger mechanism-specific baseline that could realistically destroy the idea.

---

# Question 1 — When should a receiver speculate wider instead of deeper?

**Imported mechanism:** Tree-based speculative decoding, speculative execution, test-time compute allocation.

**Layer:** L2 dominant.

### 1. Core phenomenon

Consider a cloud video world model that must predict future frames conditioned on an action observed at an edge device.

The cloud already possesses the visual history. The next action is known only to the edge and is currently traveling through the channel.

While waiting, the cloud can:

- **Speculate wide.** Generate shallow predictions for several possible actions.
- **Speculate deep.** Generate longer trajectories for fewer possible actions.
- **Wait.** Reserve computation until the actual action arrives.

Once the action arrives, the cloud accepts the matching computation and discards incompatible branches.

**Counterintuitive prediction:** A longer channel delay can make *narrower, deeper speculation* optimal, even when uncertainty about the source action remains completely unchanged.

A shorter delay favors breadth because the receiver still has enough time to finish a shallow trajectory. A longer delay makes shallow predictions useless because too little time remains after verification.

### 2. L2 observability

| Element | Specification |
|---|---|
| Edge observes | Actual action \(A\) at time zero |
| Cloud observes | Previous video history, action prior, frozen world model |
| Channel information | Predicted distribution of delivery time, available before speculative execution |
| Initially unknown to cloud | Actual action and realized arrival time |
| Verification event | Arrival of the authoritative action |
| AI decision | Number of branches, depth per branch, execution order |
| Incorrect decision cost | Wasted model evaluations or failure to produce a sufficiently complete trajectory by deadline |
| Feedback | None required |
| Channel model | Random packet delay with an optional erasure probability |

### 3. Competing explanations

**H1 — Critical-path explanation.** The useful shape of speculative computation depends on the residual computation time available after verification. Channel delay changes the value of computing an additional depth step relative to opening a new branch.

**H2 — Source-confidence explanation.** The optimal tree is essentially determined by the action posterior. Any apparent channel adaptation disappears once the static policy is allowed to optimize its execution order and exploit computation while waiting.

### 4. Discriminating intervention and minimal mathematics

Hold the source posterior and total compute fixed. Intervene exclusively on packet arrival time.

Suppose:

- Four equiprobable actions.
- Three sequential model evaluations are required for a complete prediction.
- Six evaluation slots are available before the deadline.
- The action arrives after either four or five slots.
- One evaluation advances one branch by one step.

Compare two policies during the first four slots.

| Policy | Branch depths after four slots | Success if arrival at slot 4 | Success if arrival at slot 5 |
|---|---|---:|---:|
| Wide | \((1,1,1,1)\) | 100% | 25% |
| Deeper | \((2,1,1,0)\) | 75% | 50% |

For late arrival, the fifth speculative slot is allocated optimally in both policies.

Let \(p\) be the probability of arrival at slot four. Then

\[
U_{\mathrm{wide}}=\frac14+\frac34p,
\]

\[
U_{\mathrm{deep}}=\frac12+\frac14p.
\]

Therefore,

\[
\boxed{
U_{\mathrm{wide}}>U_{\mathrm{deep}}
\iff p>\frac12
}
\]

This is a genuine channel-induced reversal with an unchanged source distribution.

If early and late channel regimes occur equally frequently and are perfectly forecast, adaptive execution reaches 75% completion. The best fixed first-four-slot allocation reaches 62.5%.

#### Why direct transmission and FEC cannot trivially match this

The construction already grants the direct baseline perfect delivery of the authoritative action at the specified arrival time.

A receiver that waits for delivery has at most two sequential evaluations remaining. It cannot finish the three-step trajectory.

Forward FEC cannot recover computation time when the delay is a propagation or scheduling delay shared by every transmitted bit.

The advantage comes from executing uncertain, source-dependent computation before its conditioning information becomes available.

**Important boundary:** The result assumes genuinely sequential computation. If all future states can be computed in parallel after the action arrives, or if an action-independent representation permits most work to be completed beforehand, the advantage can disappear.

That boundary is itself scientifically interesting.

### 5. Cheapest falsification probe

Use one frozen action-conditioned recurrent world model or action-conditioned video diffusion model.

1. Select approximately 1,000 held-out decision points with four plausible actions.
2. Cache identical visual histories for every method.
3. Emulate two delivery-delay distributions.
4. Enumerate feasible speculative trees under a small fixed evaluation budget.
5. Evaluate exact completion and actual prediction fidelity.

Include:

- Direct wait-and-generate.
- Direct transmission with forward FEC.
- Fixed depth and fixed width.
- Best static execution schedule, including continued speculation when a packet has yet to arrive.
- **Action-independent precomputation**, the strongest source-side alternative.
- Adaptive tree allocation with an imperfect delay forecast.

**Kill the idea if** action-independent precomputation or an optimized static schedule captures nearly all the gain, or if realistic accelerator batching eliminates the sequential bottleneck.

### 6. Ideal dataset, independent unit and metrics

| Component | Recommendation |
|---|---|
| Initial dataset | Atari Breakout trajectories with recorded actions |
| Stronger dataset | Action-conditioned robot manipulation video |
| Independent unit | Held-out game episode or robot trajectory |
| Primary metric | Correctly conditioned prediction completed by deadline |
| Secondary metrics | Future-frame prediction error, action consistency, accepted computation fraction |
| Resource metrics | Actual latency, model evaluations, transmitted bits, accelerator occupancy |

Use episode-level confidence intervals to avoid treating adjacent frames as independent observations.

### 7. AI/source-side scope check

The principal research objects are:

- Autoregressive and diffusion-model computation dependencies.
- Reusable latent states.
- Speculative trajectory trees.
- Learned estimation of branch survival.
- Deadline-conditioned test-time compute allocation.

The channel requires only a delay emulator.

**Why I rank this first:** The mechanism preserves a real scientific question even under perfect communication reliability. It is particularly resistant to the Round-1 FEC objection because the scarce resource is sequential computation before a deadline.

---

# Question 2 — Can shared speculative drafts replace transmitted generative tokens without changing their distribution?

**Imported mechanism:** Exact speculative decoding, rejection sampling, independence Metropolis sampling.

**Layer:** L1 dominant.

### 1. Core phenomenon

Suppose an edge device possesses private information \(x\), such as clean speech, a private document or high-resolution visual evidence.

An edge teacher defines a desired conditional generative distribution

\[
P_x(y)=P(y\mid x,c),
\]

where \(c\) is public context shared with the cloud.

Both devices can also generate the same inexpensive draft candidates from

\[
Q(y\mid c)
\]

using synchronized randomness.

The communication objective is to enable the cloud to produce a sample from \(P_x\). The application requires preservation of the conditional output distribution, while allowing different valid realizations.

The proposed mechanism is to transmit a **draft index or an escape payload**, using an exact distribution-preserving acceptance rule.

**Counterintuitive prediction:** The best draft horizon may be determined by rare, high-likelihood-ratio events, even when average draft quality and token-level agreement are excellent.

For speech, long acoustic segments could be inexpensive to communicate in predictable regions but exceptionally expensive around names, numbers and unexpected transitions.

### 2. Competing explanations

**H1 — Likelihood-ratio-tail explanation.** Communication savings depend on how frequently the teacher assigns substantial probability to outputs that are exceptionally unlikely under the draft model.

**H2 — Ordinary predictability explanation.** Once conditional entropy, model perplexity and ordinary compression are controlled, speculative acceptance introduces no useful additional structure. Conventional coding or direct shared-randomness sampling achieves the same result.

### 3. Mechanism and minimal mathematics

A particularly attractive construction avoids assuming free rejection recovery.

For a block of \(h\) tokens:

1. The edge privately samples an anchor \(Y_0\sim P_x\).
2. Both devices generate \(K\) shared proposals \(Z_i\sim Q\).
3. The edge processes each proposal with the acceptance probability

\[
a(Y,Z)=
\min\left\{
1,\frac{P_x(Z)Q(Y)}
{P_x(Y)Q(Z)}
\right\}.
\]

4. If accepted, replace the current sample with \(Z\).
5. Transmit the final shared candidate index, or transmit the original anchor if no proposal was accepted.

Because the transition preserves \(P_x\), initializing with an exact teacher sample gives

\[
Y_K\sim P_x
\]

for every finite \(K\).

There is no asymptotic convergence assumption. All anchor and proposal generation costs must be charged.

#### A concrete communication example

Let the block alphabet contain \(M=65{,}536\) possible outcomes.

Assume:

- \(Q\) is uniform.
- \(P_x\) is uniform over a private subset containing half the outcomes.
- Seven shared proposals are available.

Each proposal is accepted whenever it belongs to the private subset. The escape probability is

\[
p_{\mathrm{esc}}=2^{-7}.
\]

With eight possible messages, corresponding to seven indices and one escape symbol, the expected communication cost is

\[
B_{\mathrm{spec}}
=3+\frac{16}{128}
=3.125\text{ bits}.
\]

Communicating an independently sampled outcome directly under the uniform public marginal costs 16 bits on average.

The receiver instead obtains a valid conditional sample using approximately 3.1 bits in this construction.

#### Where the mechanism breaks

For any set of outcomes \(S\), an index-only system using \(K\) independent shared proposals satisfies

\[
P(\text{output in }S)
\leq KQ(S)+p_{\mathrm{esc}}.
\]

Consequently, exact conditional sampling requires

\[
\boxed{
p_{\mathrm{esc}}\geq
\sup_S[P_x(S)-KQ(S)]_+
}
\]

This is the more interesting result.

A small collection of highly source-specific outcomes can force expensive recovery even if nearly every ordinary token is predictable.

For example, if a private factual event has teacher probability \(0.2\), draft probability \(10^{-4}\), and \(K=8\), then

\[
p_{\mathrm{esc}}\geq 0.1992.
\]

Increasing the draft horizon can therefore destroy communication efficiency by incorporating a single highly source-specific event.

### 4. Discriminating intervention

Construct source pairs with approximately matched:

- Teacher entropy.
- Draft perplexity.
- Mean token acceptance.
- Average divergence between teacher and draft.
- Total teacher and draft evaluation budgets.

Manipulate the **concentration of teacher-to-draft likelihood ratios**.

Compare:

- Diffuse, moderately unpredictable content.
- Highly predictable content containing isolated rare factual events.

The hypothesis predicts that the latter favors shorter blocks or selective termination around factual boundaries.

#### Why direct transmission and FEC cannot trivially match this

Forward FEC protects a chosen payload. It cannot by itself exploit the freedom to select a different valid realization from the conditional distribution.

However, this freedom also permits powerful alternatives to speculative decoding.

The decisive comparison must include **direct shared-randomness channel simulation**, truncated rejection sampling with exact fallback, and entropy-coded draft indices.

The numerical example establishes an advantage over literal sample transmission. It does not establish an advantage over the best general-purpose channel-simulation algorithm. Closing that gap is the research question.

### 5. Cheapest falsification probe

Start with frozen language models because exact token probabilities are accessible.

Use:

- A larger teacher with private document context.
- A smaller draft model with public context.
- Block horizons \(h\in\{1,2,4,8,16\}\).
- Matched proposal-scoring budgets.

Measure the empirical escape rate, transmitted index entropy and total computation.

Mandatory comparisons:

1. Direct entropy-coded teacher samples.
2. Direct coding with equal-budget forward FEC.
3. Best static draft horizon.
4. Ordinary tokenwise speculative decoding.
5. Direct shared-randomness rejection sampling.
6. Adaptive block boundaries based only on ordinary entropy or confidence.
7. Likelihood-ratio-tail-based adaptive boundaries.

Validate exactness first on small enumerable distributions. For real models, audit conditional calibration and factual event frequencies in addition to the mathematical sampling guarantee.

For strict fixed-rate comparisons, use a common transmission budget over a prespecified batch and charge every overflow or delayed recovery.

**Kill the idea if** ordinary entropy predicts the optimal horizon as well as likelihood-ratio tails, or a simpler exact shared-randomness simulator dominates the proposed mechanism at matched compute.

### 6. Ideal dataset, independent unit and metrics

| Component | Recommendation |
|---|---|
| Initial dataset | Document-conditioned text generation with private factual passages |
| Particularly interesting extension | LibriSpeech or audiobook speech-token continuation |
| Controlled intervention | Insert private names, numerical facts or rare terminology |
| Independent unit | Original document, speaker or audiobook |
| Primary metrics | Bits per generated token, escape probability, conditional distribution fidelity |
| Secondary metrics | Factual-event frequency, conditional log-loss, compute per output token |
| Diagnostic statistic | Upper-tail distribution of \(\log P_x(Y)/Q(Y)\) |

### 7. AI/source-side scope check

This project is almost entirely generative modeling:

- Teacher–student distributions.
- Exact sampling.
- Autoregressive block design.
- Generative token representations.
- Rare-event modeling.

Its applicability has a clear boundary. It is appropriate when multiple conditionally valid realizations are acceptable. It cannot justify replacing an authoritative transcript, exact measurement or fixed private string with a different plausible sample.

**Why it is worth considering:** It offers the strongest theoretical source-side question of the three, although it also faces the strongest existing-algorithm competition.

---

# Question 3 — Can packet-loss correlation change which semantic candidates an AI should draft?

**Imported mechanism:** Parallel speculative candidates, model cascades, constrained decoding, selective verification.

**Layer:** L1 + L2.

### 1. Core phenomenon

Consider cloud-assisted code completion.

The cloud possesses a large language model and the current editing request. The edge possesses private project dependencies, type information and execution constraints.

The cloud can generate two candidate implementations. It transmits compact candidate identifiers to the edge, which verifies their legality and returns the results.

There are three candidate families:

- **A:** High-quality implementation using one specialized dependency.
- **B:** High-quality implementation using a complementary dependency.
- **C:** Lower-quality but broadly compatible implementation.

Generating all three exceeds the computation budget.

The question is whether the cloud should draft two complementary high-quality candidates or reserve computation for a more independently reliable fallback.

**Counterintuitive prediction:** Two channels with identical marginal packet-erasure probabilities can favor different candidate families because they expose different portions of the speculative candidate set to verification.

This directly develops the Round-1 observation that equal scalar channel statistics can conceal fundamentally different AI decision problems.

### 2. L2 observability

| Element | Specification |
|---|---|
| Cloud observes | Editing request, candidate-generation model and public repository information |
| Edge observes | Private environment, available dependencies, type constraints and verification results |
| Cloud initially lacks | Actual private compatibility outcomes |
| Channel information | Statistical correlation between losses of two outgoing packets |
| Realized packet receipt | Known initially to the edge |
| AI decision | Which two candidate families to generate and submit |
| Verification | Edge checks submitted candidates and returns a small acceptance mask |
| Incorrect decision cost | No verified completion, reduced completion quality or missed deadline |
| Channel | Two erasure packets and a fixed reliable verification response |
| Compute constraint | Two candidate-generation calls and at most two verification calls |

### 3. Competing explanations

**H1 — Verification-complementarity explanation.** A candidate's value depends on which other candidates survive transmission. Channel correlation therefore changes the optimal composition of the generated candidate set.

**H2 — Conventional protection explanation.** A fixed semantic candidate set is sufficient. Adaptive repetition, erasure coding and unequal protection recover all meaningful gains without changing the AI's generation decision.

### 4. Discriminating intervention and minimal mathematics

Consider the following stylized private environment.

| Candidate | Quality if valid | Marginal validity |
|---|---:|---:|
| A | 1.0 | 0.5 |
| B | 1.0 | 0.5 |
| C | 0.8 | 0.8 |

A and B are complementary.

Suppose a hidden environment state is equally likely to favor either A or B. Their conditional validity probabilities are respectively \((0.9,0.1)\) or \((0.1,0.9)\), independently given that state.

Then

\[
P(A\text{ or }B\text{ valid})=0.91.
\]

C is independently valid with probability \(0.8\).

The reward is the quality of the best verified valid candidate. Abstention earns zero.

Consider two channels with **identical 50% marginal packet-erasure rates**.

- **Channel J:** Both packets arrive or both disappear, each with probability \(1/2\).
- **Channel S:** Exactly one packet arrives, chosen uniformly.

The expected rewards are:

| Draft and transmission policy | Channel J | Channel S |
|---|---:|---:|
| A and B | **0.455** | 0.500 |
| A and C, sent separately | 0.410 | 0.570 |
| C repeated twice | 0.320 | **0.640** |

For example,

\[
U_J(A,B)=\frac12(0.91)=0.455,
\]

whereas

\[
U_S(C,C)=0.8\times0.8=0.64.
\]

Channel J rewards complementary specialized solutions. Channel S rewards an independently useful fallback.

The system must decide whether to spend one of its two generation calls on C **before** transmission.

Even allowing adaptive repetition, a static candidate set \(\{A,C\}\) can achieve only

\[
\frac{0.410+0.640}{2}=0.525
\]

across equally frequent channel regimes.

Adaptive candidate generation achieves

\[
\frac{0.455+0.640}{2}=0.5475.
\]

This modest gap is intentional. It survives a stronger baseline than blindly transmitting the fixed pair separately, and its practical magnitude remains to be tested.

#### Why direct transmission and FEC cannot trivially match this

The cloud has a private request. The edge has private candidate-validity information.

A direct one-way alternative would have to communicate enough information about the private environment to enable the cloud to certify its candidates independently.

For an illustrative environment containing \(N\) independent private binary compatibility outcomes, let the cloud privately request index \(I\), uniformly distributed over the \(N\) possibilities.

If the edge sends a \(b\)-bit message without knowing \(I\), the average probability of correctly predicting a uniform binary outcome is bounded by

\[
P_{\mathrm{correct}}
\leq
\frac12+
\sqrt{\frac{b\ln2}{2N}}.
\]

In contrast, submitting the requested identifier and returning its verification bit requires approximately

\[
\log_2N+1
\]

bits.

This establishes a genuine source of interactive communication advantage when private verification information has high dimension and sparse relevance.

The argument weakens substantially if a small environment summary predicts most compatibility outcomes. That is a crucial empirical test.

Forward FEC also cannot regenerate candidate C if both expensive generation calls were already spent on A and B. Nevertheless, arbitrary joint coding and adaptive protection of a fixed candidate set remain essential competitors.

### 5. Cheapest falsification probe

Use a frozen code-generation model and an offline type-checking environment.

Construct approximately 1,000 private completion problems with:

- Two specialized implementation families.
- One generic fallback family.
- Private dependency or type constraints.
- Exactly two candidate-generation calls per method.

Replay identical candidate outcomes through the two channel regimes.

Compare:

1. Direct transmission of compressed private environment metadata.
2. Direct transmission with forward FEC.
3. Fixed top-two draft candidates.
4. Fixed diversity-oriented candidate generation.
5. Fixed candidate families with channel-adaptive repetition and erasure protection.
6. Channel-adaptive candidate-family generation.
7. A stronger joint strategy that compresses candidate identifiers and verifier responses.

A useful additional control is to randomly permute private verification outcomes while preserving candidate marginal validity rates. This destroys complementarity while preserving ordinary acceptance statistics.

**H1 predicts that the gain should shrink sharply after this intervention.**

**Kill the idea if** compressed dependency metadata largely solves the private verification problem, candidate complementarity is weak on real repositories, or static drafting with adaptive FEC matches adaptive candidate generation.

### 6. Ideal dataset, independent unit and metrics

| Component | Recommendation |
|---|---|
| Initial dataset | Held-out Python repositories with reproducible dependency environments |
| Alternative dataset | Typed API completion or structured tool-selection tasks |
| Independent unit | Repository or independently configured environment |
| Primary metric | Utility of the best verified correct completion |
| Secondary metrics | Verified completion rate, abstention rate, execution correctness |
| Mechanistic metrics | Pairwise acceptance dependence, candidate complementarity, channel-driven candidate-set reversal |
| Resource metrics | Total bidirectional bits, generated tokens, verifier calls |

The most important measurement is how often the optimal **generated candidate set** changes after optimizing the protection scheme separately for every static candidate set.

### 7. AI/source-side scope check

The main research involves:

- Constrained language-model generation.
- Candidate diversity and complementarity.
- Private-context verification.
- Cascaded model selection.
- Channel-conditioned inference policies.

The communication component is a two-packet erasure emulator with controllable correlation.

This question carries more experimental risk than Question 1 because realistic private environments may admit extremely compact summaries.

---

# Final prioritization

| Criterion | Q1 — Execution trees | Q2 — Exact shared sampling | Q3 — Candidate families |
|---|---|---|---|
| Channel-induced reversal | **Strong, analytical** | Secondary research extension | **Strong, analytical** |
| AI/source-model depth | High | **Very high** | High |
| Resistance to ordinary forward FEC | **Very high** | High | Moderate |
| Strongest potential killer | Reusable computation and batching | Existing channel simulation | Compressed private metadata |
| Cleanest initial experiment | Frozen video world model | Frozen language models | Frozen code model |
| Suitability for 1–2 years | **Excellent** | Excellent if theory survives | Good if complementarity is real |

## My recommendation for the advisor

**Start with Question 1.**

A three-minute explanation could be:

> A cloud AI is waiting for information from an edge device. Instead of remaining idle, it predicts several possible futures. When the channel is fast, it should prepare many shallow futures because it can finish the correct one after confirmation. When the channel is slow, it should prepare fewer, deeper futures because verification may arrive too late to finish a shallow prediction.
>
> We want to understand how channel delay changes the optimal structure of AI inference under identical communication and computation budgets.

The deeper scientific question is:

\[
\boxed{
\text{How does uncertainty in information arrival reshape the optimal computation graph of a generative model?}
}
\]

This supports a coherent research program progressing from analytical speculative trees, through frozen autoregressive world models, to reusable diffusion-model computation and learned channel-adaptive inference policies.

It also directly addresses the strongest Round-1 lesson. Even an ideal error-correcting code cannot retroactively recover sequential AI computation that needed to begin before the information arrived.