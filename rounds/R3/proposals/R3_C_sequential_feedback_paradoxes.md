# Round 3-C — Three counterintuitive questions in sequential semantic communication

I would prioritize three different mechanisms that can overturn familiar communication intuitions.

| | Research question | Intuition overturned | Mechanism | Recommendation |
|---|---|---|---|---|
| **Q1** | Can a more reliable feedback channel make the final decision worse? | Better feedback improves coordination | Strategic information disclosure | Most unconventional |
| **Q2** | Can an earlier, perfectly delivered semantic packet be less valuable than a later, unreliable one? | Earlier information is always preferable | Irreversible compression before the task is known | **Best overall** |
| **Q3** | Can changing only the task reward transform feedback from worthless to exponentially valuable? | Feedback value is primarily determined by channel quality | Complementarity between previously received and newly transmitted evidence | Strongest theoretical potential |

All three use simple channel models. Their substantive research objects are source representations, inference policies, information availability and downstream decision utility.

**Every numerical result below is a first-principles mathematical witness.** None constitutes an experimental finding or a claim of literature novelty.

## An important boundary for all three questions

A fully cooperative, unrestricted Bayesian system can ignore additional information. Consequently, optional free feedback or earlier observations cannot reduce its optimal expected utility.

A convincing reversal must identify exactly which assumption breaks that dominance argument.

| Question | Assumption responsible for the reversal |
|---|---|
| Q1 | Feedback automatically discloses private information to an agent with different incentives. |
| Q2 | The receiver cannot retain all information until its relevance becomes known. |
| Q3 | The task utility determines whether different pieces of evidence are substitutes or complements. |

These boundaries are themselves useful scientific predictions. Removing the responsible constraint should eliminate the corresponding paradox.

---

# Q1. Can a more reliable feedback channel systematically worsen semantic decisions?

### Working title

**When Better Feedback Hurts: Strategic Information Disclosure in Interactive Semantic Communication**

### Three-minute pitch

An edge agent asks a cloud agent for a recommendation. The edge agent automatically communicates its current evaluation context so that the cloud can personalize its response.

But the two agents occasionally pursue conflicting objectives.

Reliable feedback allows the cloud agent to identify precisely when their objectives conflict. An unreliable feedback channel conceals that information and can inadvertently protect the edge agent.

The surprising possibility is that **deliberately suppressing feedback improves decision accuracy even when feedback costs no additional bits and both agents reason optimally.**

## 1. Common intuition overturned and prediction

**Common intuition**

More reliable receiver feedback enables better source adaptation and consequently better downstream decisions.

**Counterintuitive prediction**

When agents have partially aligned objectives, increasing feedback delivery probability can monotonically increase decision error, eventually destroying all useful information in some decision contexts.

This effect can survive:

- Equal communication and computational budgets.
- Optimal Bayesian decoding.
- Accurate knowledge of channel statistics.
- Equilibrium behavior by both agents.

The important channel variable is feedback delivery probability. The important AI variable is whether the sender and receiver optimize the same decision objective.

## 2. Observability and timing contract

Consider an automated recommendation or verification task.

| Variable | Meaning | Observed by |
|---|---|---|
| \(X\in\{0,1\}\) | Correct decision, uniformly distributed | Sender |
| \(T\in\{G,B\}\) | Receiver's private decision context | Receiver |
| \(P(T=G)=0.75\) | Probability of aligned objectives | Both agents know the prior |
| \(q\) | Feedback delivery probability | Both agents know the statistics |
| \(\epsilon=0.1\) | Forward binary symmetric channel crossover probability | Both agents |

The context is independent of \(X\).

The receiver always wants \(A=X\). The sender wants:

\[
A=
\begin{cases}
X,&T=G,\\
1-X,&T=B.
\end{cases}
\]

The opposing objective is deliberately extreme to isolate the mechanism.

**Timing**

1. The receiver automatically transmits its context \(T\).
2. The reverse erasure channel delivers \(T\) with probability \(q\). Otherwise, the sender observes an erasure.
3. The sender observes \(X\) and the feedback outcome, then transmits one recommendation bit.
4. The receiver observes its context and the noisy recommendation, but does not know whether its feedback arrived.
5. The receiver makes an irreversible binary decision.

The receiver incurs unit loss for an incorrect decision.

**Resource accounting**

| Protocol | Reverse bits | Forward bits | Total bits |
|---|---:|---:|---:|
| Automatic contextual feedback | 1 | 1 | 2 |
| Context-hidden control | 1 constant bit | 1 | 2 |
| Pooled-budget open-loop FEC | 0 | 2 | 2 |

All protocols use one context-encoding operation, one source-encoding operation and one decision operation, implemented as identically sized padded lookup tables. Reserve one independent random draw per agent for mixed policies in every condition. Unused outputs and randomness are discarded.

No additional model calls or feedback-dependent reasoning passes are allowed.

## 3. Minimal mathematical witness

### First-principles witness

First consider \(0\leq q<1/2\).

An equilibrium is:

- When the sender receives \(G\), transmit \(X\).
- When the sender receives \(B\), transmit \(1-X\).
- When feedback is erased, transmit \(X\).
- The receiver follows the received recommendation in both contexts.

Why does this work?

When feedback is erased, the sender believes that alignment is three times as likely as conflict. Truthful transmission maximizes its expected utility.

In context \(B\), the receiver knows that the sender deliberately inverted the bit with probability \(q\). When \(q<1/2\), following the recommendation remains Bayesian optimal.

The conditional errors are therefore

\[
P_e(G)=\epsilon,
\]

\[
P_e(B)=(1-q)\epsilon+q(1-\epsilon).
\]

The overall error becomes

\[
\begin{aligned}
P_e(q)
&=0.75\epsilon+
0.25[\epsilon+q(1-2\epsilon)]\\
&=\boxed{0.1+0.2q}.
\end{aligned}
\]

At \(q=0.5\), the recommendation becomes completely uninformative in context \(B\).

For \(q\geq0.5\), a mixed equilibrium exists in which the informed conflicting sender inverts with probability \(1/(2q)\), while the conflicting-context receiver randomizes its decision. The effective recommendation in that context is independent of the truth.

Thus the equilibrium error curve is

\[
\boxed{P_e(q)=0.1+0.2\min(q,0.5)}.
\]

| Feedback delivery \(q\) | Decision error | Decision accuracy |
|---:|---:|---:|
| 0 | 10% | 90% |
| 0.25 | 15% | 85% |
| 0.40 | 18% | 82% |
| 0.50 | 20% | 80% |
| 1.00 | 20% | 80% |

**Making the reverse channel perfectly reliable doubles the receiver's error.**

### Does ordinary forward FEC explain the result?

No. With two forward uses of a binary symmetric channel, an open-loop repetition code with random tie-breaking achieves

\[
P_e^{\mathrm{rep}}
=\epsilon^2+\frac12[2\epsilon(1-\epsilon)]
=\epsilon=0.1.
\]

This is also the optimal two-use binary code error under the uniform prior.

More importantly, the context-hidden control achieves the same 10% error with exactly one forward and one reverse bit.

The deterioration comes from the information disclosed, independently of the feedback bit cost.

## 4. Competing explanations and discriminating intervention

| Hypothesis | Explanation |
|---|---|
| **H1 — Strategic disclosure** | Feedback permits context-dependent manipulation by the sender. |
| **H2 — Ordinary communication degradation** | Feedback consumes useful transmission opportunities or creates decoder mismatch. |

The decisive intervention is to independently manipulate feedback reliability and objective alignment.

| Intervention | H1 prediction |
|---|---|
| Replace truthful feedback with a constant bit | Accuracy recovers |
| Preserve feedback and align both objectives | Negative slope disappears |
| Keep channel statistics fixed and randomize the disclosed context | Accuracy improves |
| Strengthen the Bayesian decoder | Harm persists when the conflicting sender makes the message uninformative |
| Allow the receiver to conceal its context voluntarily | Receiver can recover the hidden-context performance |

The final intervention establishes the precise limit of the claim. The research question concerns automatic disclosure and protocol design. A receiver with unrestricted control over disclosure can protect itself.

## 5. Cheapest falsification probe and lethal baselines

### Cheapest probe

Start with enumerated binary signaling games, followed by two small learned agents.

Sweep:

- Feedback delivery probability \(q\).
- Forward crossover probability \(\epsilon\).
- Probability of objective conflict.
- Severity of objective disagreement.
- Sender commitment versus strategic adaptation.

The first stage requires no pretrained language model.

The more demanding test is whether the effect survives realistic disagreements over escalation, resource consumption, recommendation ranking or verification effort, where preferences are only partially opposed.

### Lethal baselines

1. Equal-bit open-loop repetition and optimal binary coding.
2. Best static anytime allocation across the two communication opportunities.
3. Context-hidden feedback with identical forward and reverse traffic.
4. Exact Bayesian best-response decoding.
5. Equilibrium analysis including alternative equilibria.
6. A receiver-controlled disclosure policy.
7. A cooperative sender committed to a truthful encoding policy.

### Kill criteria

Abandon the broader research claim if:

- The deterioration disappears under Bayesian decoding in the automatic-disclosure setting.
- The learned-agent effect appears only under completely inverted objectives and vanishes under moderate disagreement.
- The result depends on selecting a particularly unfavorable equilibrium when robust alternatives achieve open-loop performance.
- An ordinary communication-budget difference explains the measured deterioration.

## 6. Ideal dataset, statistical unit and metrics

**Preferred domain:** structured multi-agent decision tasks.

Construct scenarios containing:

- A hidden ground-truth state.
- Private receiver context.
- Explicit sender and receiver utility functions.
- A bounded communication interface.
- A final independently verifiable action.

Examples include resource allocation, delegated inspection, classification escalation and cooperative planning with competing local costs.

Natural-language dialogue can be introduced after the structured mechanism is established.

**Independent statistical unit:** one independently sampled decision scenario. Repeated channel realizations and feedback conditions belong to the same scenario cluster.

**Primary metrics**

- Receiver decision error.
- Receiver expected utility.
- Error conditional on objective disagreement.
- Sensitivity of accuracy to feedback reliability.
- Conditional mutual information \(I(X;M\mid T)\).
- Sender–receiver utility gap.

**One-to-two-year research depth:** characterize when feedback disclosure becomes harmful under partial preference disagreement, bounded rationality and delayed context information, then develop selective disclosure policies.

**Main risk:** the project can drift toward game theory. Keep feedback reliability, communication constraints and source-message adaptation central.

---

# Q2. Can a later, unreliable semantic packet outperform an earlier, perfectly delivered packet?

### Working title

**Information Arriving Too Early: Task-Conditioned Memory Bottlenecks in Streaming Semantic Communication**

### Three-minute pitch

A streaming assistant hears a conversation and compresses it into a small internal state. A user subsequently asks about a particular detail.

If the assistant received every detail early, it may already have discarded the requested information.

If the same evidence arrives after the question, the assistant can immediately extract the relevant detail, even when the later transmission is less reliable.

The surprising prediction is that **deliberately withholding semantic evidence can improve final accuracy despite increasing its probability of loss.**

## 1. Common intuition overturned and prediction

**Common intuition**

For a fixed semantic payload, reliable early delivery dominates uncertain late delivery because the receiver has more time to process the information.

**Counterintuitive prediction**

When the receiver must compress evidence before learning which task matters, earlier delivery can reduce achievable accuracy even under optimal encoding, memory management and Bayesian decoding.

A second prediction is especially important:

> The optimal schedule can intentionally divide information between early and late transmissions, even when the early channel is strictly more reliable.

This makes the question substantially richer than an anchoring effect or a demonstration of a poorly trained streaming model.

## 2. Observability and timing contract

A source observes two independent semantic facts

\[
X_1,X_2\overset{\mathrm{iid}}{\sim}\operatorname{Bernoulli}(1/2).
\]

At a later time, the receiver learns an independent query

\[
J\sim\operatorname{Uniform}\{1,2\}.
\]

The final task is to output \(X_J\).

For example, the two facts might describe two speakers' intentions, and the subsequent query identifies which speaker matters.

**Timing**

| Time | Event |
|---|---|
| \(t_0\) | Source knows both facts. Early transmission is perfectly reliable. |
| \(t_1\) | Receiver must compress all early evidence into one persistent bit \(S\). Raw evidence is discarded. |
| \(t_2\) | Receiver privately learns the query \(J\). |
| \(t_3\) | Late transmission arrives or is erased with probability \(p\). |
| \(t_4\) | Receiver outputs its answer. |

The source never observes \(J\) in the primary comparison. The receiver can retain the query until the answer is produced.

Late packets undergo a common block erasure. Their payload is received completely or erased completely.

The loss is one for an incorrect answer and zero otherwise.

### Exact resource accounting

| Schedule | Early bits | Late bits | Feedback bits | Total |
|---|---:|---:|---:|---:|
| All early | 2 | 0 | 0 | 2 |
| All late | 0 | 2 | 0 | 2 |
| Split | 1 | 1 | 0 | 2 |
| Query-feedback control | 0 | 1 | 1 | 2 |

Every primary schedule uses:

- One source mapping from the two facts to two transmitted bits.
- One receiver state transition producing exactly one persistent bit.
- One final decision mapping.

Use identical padded lookup-table dimensions across schedules, including the late-erasure flag. The interactive control additionally uses the reserved query-routing operation, executed as a dummy operation by the other schedules.

There is no raw-input replay, hidden cache or additional test-time inference.

## 3. Minimal mathematical witness

### First-principles witness A — All early

Both source bits arrive perfectly, but the receiver must retain only

\[
S=f(X_1,X_2)\in\{0,1\}.
\]

One optimal strategy is to store \(X_1\).

If \(J=1\), the answer is certainly correct. If \(J=2\), it is a random guess.

Hence

\[
A_{\mathrm{early}}
=\frac12(1)+\frac12\left(\frac12\right)
=\boxed{\frac34}.
\]

This is globally optimal.

To verify the upper bound, the decoder associates each possible memory state with a reconstructed two-bit vector. It therefore has only two reconstruction vectors for four equiprobable source vectors.

At least two source vectors must incur at least one bit of reconstruction error. The average Hamming error is at least \(1/2\) across the two coordinates, giving query error at least \(1/4\).

No nonlinear one-bit summarizer can improve this result.

### First-principles witness B — All late

The receiver already knows which fact matters.

If the packet arrives, the answer is perfect. If it is erased, accuracy is \(1/2\).

Therefore

\[
A_{\mathrm{late}}
=(1-p)+\frac p2
=\boxed{1-\frac p2}.
\]

Late delivery is preferable whenever

\[
1-\frac p2>\frac34
\quad\Longleftrightarrow\quad
\boxed{p<\frac12}.
\]

A packet with a 40% probability of being lost can outperform perfectly reliable earlier delivery.

### First-principles witness C — Best static split

Send \(X_1\) early and \(X_2\) late.

The receiver stores \(X_1\), which is always available. It answers \(X_2\) perfectly when the late packet arrives.

Consequently,

\[
\begin{aligned}
A_{\mathrm{split}}
&=\frac12+
\frac12\left[(1-p)+\frac p2\right]\\
&=\boxed{1-\frac p4}.
\end{aligned}
\]

This schedule is globally optimal among the fixed two-bit allocations in the stated model.

If the late packet is erased, any split schedule has at most one retained bit and hence accuracy at most \(3/4\). If it arrives, accuracy is at most one. The split scheme achieves both upper bounds simultaneously.

### Numerical comparison

| Late erasure \(p\) | Perfect all-early | Unreliable all-late | Optimal split |
|---:|---:|---:|---:|
| 0% | 75% | 100% | **100%** |
| 25% | 75% | 87.5% | **93.75%** |
| 40% | 75% | 80% | **90%** |
| 50% | 75% | 75% | **87.5%** |
| 75% | 75% | 62.5% | **81.25%** |
| 100% | 75% | 50% | **75%** |

At \(p=0.25\), intentionally moving one perfectly deliverable bit into an unreliable future slot increases accuracy by **18.75 percentage points**.

The table follows directly from the analytical expressions. The \(p=0.25\) result can also be verified by exhaustive enumeration of all 256 deterministic two-bit source mappings.

### Why ordinary FEC cannot solve the all-early problem

The early channel already delivers every transmitted bit correctly.

Any additional early redundancy remains subject to the same one-bit persistent-memory bottleneck.

The loss occurs after successful communication, when task relevance is still unknown.

## 4. Competing explanations and discriminating intervention

| Hypothesis | Explanation |
|---|---|
| **H1 — Premature information compression** | Evidence is irreversibly discarded before the receiver knows its future relevance. |
| **H2 — Neural recency or anchoring bias** | The model happens to favor recently observed inputs because of training or architectural artifacts. |

The most decisive experiment independently varies memory capacity and query revelation time.

| Intervention | H1 prediction |
|---|---|
| Increase persistent memory from one bit to two | Early accuracy rises to 100% |
| Reveal \(J\) before early compression | Early accuracy rises to 100% |
| Use an exact Bayesian receiver | Reversal persists under the one-bit limit |
| Permit raw evidence replay | Early-delivery disadvantage disappears |
| Randomize presentation positions while preserving compression timing | Reversal tracks compression timing |
| Increase late channel erasure | All-early and all-late cross at \(p=0.5\) in the toy model |

The memory intervention distinguishes a fundamental information bottleneck from a neural implementation artifact.

## 5. Cheapest falsification probe and lethal baselines

### Cheapest probe

Construct a synthetic streaming slot-retrieval task.

Each episode contains several independently sampled facts, followed by a delayed query specifying one fact.

Vary:

- Number of facts \(N\).
- Persistent memory capacity \(M\).
- Query arrival time.
- Late-packet erasure probability.
- Correlation between facts.
- Predictability of future queries.

Start with exact discrete encoders. Then replace the receiver with a small recurrent model or a transformer with an explicitly quantized state.

The important implementation requirement is to prevent the model from retaining discarded evidence through attention caches, residual buffers or external input histories.

### Lethal baselines

1. Equal-bit all-early open-loop transmission with arbitrary FEC.
2. Equal-bit all-late transmission.
3. Exhaustively optimized static anytime allocation.
4. Exact memory-constrained Bayesian decoding.
5. Query-feedback transmission using one reverse query bit and one forward answer bit.
6. Unrestricted-memory Bayesian decoding.
7. A receiver with replay access and matched inference calls.

The split schedule is particularly lethal. Any proposed adaptive algorithm must beat the best static split in a richer setting before claiming an adaptive scheduling contribution.

### Kill criteria

Abandon the memory-based explanation if:

- Earlier information remains harmful after sufficient memory and lossless replay are provided.
- The effect disappears under an optimal memory-constrained receiver.
- The reversal is explained entirely by extra inference calls or unequal buffering.
- The learned adaptive scheduler fails to improve over optimized static scheduling across heterogeneous channel conditions.

The last outcome would preserve the timing phenomenon while eliminating the algorithmic contribution.

## 6. Ideal dataset, statistical unit and metrics

**Preferred domain:** streaming speech with delayed intent or slot queries.

Construct or curate recordings containing independently identifiable entities such as:

- Multiple speakers.
- Several destinations, times or quantities.
- Multiple candidate intentions.
- A downstream question revealed after an initial streaming compression boundary.

The dataset should allow independent manipulation of evidence importance and query arrival time. This is easier to establish initially with controlled spoken dialogues than with unrestricted conversational recordings.

A structured text version provides the cleanest preliminary experiment.

**Independent statistical unit:** one underlying dialogue or source episode. Different channel realizations, queries and packet schedules are paired observations within that episode. Speaker and dialogue-template splits should be separated between training and testing.

**Primary metrics**

- Final queried-slot accuracy.
- Decision error versus packet arrival time.
- Accuracy versus persistent memory.
- Required memory to eliminate the reversal.
- Optimal fraction of bits withheld.
- Regret relative to a full-memory oracle.
- Gain over the best static schedule.

**One-to-two-year research depth:** generalize the binary witness into a characterization of optimal transmission timing under uncertain future task relevance, finite AI memory and heterogeneous delivery risks.

**Why I rank this first:** the mechanism is directly relevant to streaming AI architectures, produces an exact Bayesian counterexample, requires minimal channel modeling and naturally supports both theoretical and experimental work.

---

# Q3. Can task reward curvature make feedback either completely useless or enormously valuable?

### Working title

**The Value of Feedback Depends on What Counts as Success: Reward Curvature in Sequential Semantic Communication**

### Three-minute pitch

Suppose a receiver is progressively collecting evidence about several candidates.

A channel erasure leaves only one candidate partially documented. The transmitter can use feedback to discover which candidate survived and send its missing information.

If the application rewards obtaining any useful evidence, feedback may have no value whatsoever.

If the application requires a complete evidence pair for one candidate, the same feedback can become indispensable.

The striking feature is that **the source distribution, channel, communication budget, and receiver remain identical. Only the downstream reward changes.**

## 1. Common intuition overturned and prediction

**Common intuition**

Feedback is most valuable when the channel is unreliable, uncertainty is high, or retransmission opportunities are scarce.

**Counterintuitive prediction**

Even under the identical channel realization distribution, the optimal value of feedback can range from exactly zero to a multiplicative gain that grows exponentially with the available communication budget.

The controlling variable is the marginal utility of completing a partially received semantic object.

## 2. Observability and timing contract

Consider \(n\) candidate objects, each requiring two independently generated binary attributes:

\[
(A_i,B_i),\qquad i=1,\ldots,n.
\]

All attributes are independent unbiased bits.

An example is a distributed inspection system. Each candidate has a locally generated observation \(A_i\) and a later cloud-generated verification attribute \(B_i\).

### Stage 1 — Exogenous streaming observations

Each of \(n\) separate sensors transmits one local attribute \(A_i\).

A correlated erasure channel produces:

- No surviving observation with probability \(1-r\).
- Exactly one surviving observation with probability \(r\), whose index \(S\) is uniform over the \(n\) candidates.

The receiver observes the surviving index and value. The cloud does not.

The sensors have no access to the later cloud attributes. Their fixed first-stage transmissions are identical across all policies.

### Stage 2 — Optional feedback

The receiver may transmit \(f\) reliable bits describing its reception state.

### Stage 3 — Semantic refinement

The cloud observes the vector \(B=(B_1,\ldots,B_n)\) and sends \(k\) reliable bits, possibly conditioned on feedback.

The refinement budget satisfies

\[
f+k=K.
\]

The receiver selects a candidate and reports its certified attributes.

An attribute is certified if its value is uniquely determined by the received information. Unsupported guesses are prohibited. Abstention is allowed.

Let

\[
C=\max_i\{\text{number of certified attributes of candidate }i\}.
\]

Thus \(C\in\{0,1,2\}\).

### The only experimental change

| Certified attributes \(C\) | Saturating reward \(U_s(C)\) | Completion reward \(U_c(C)\) |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 1 | 0 |
| 2 | 1 | 1 |

Equivalently,

\[
U_s(C)=\min(C,1),
\qquad
U_c(C)=\mathbf 1\{C=2\}.
\]

The first reward has decreasing marginal returns. The second has increasing marginal returns.

### Exact resource accounting

Use the independently verifiable instance

\[
n=7,\qquad K=4,\qquad r=0.75.
\]

| Protocol | Initial forward bits | Feedback bits | Refinement forward bits | Total |
|---|---:|---:|---:|---:|
| Open-loop | 7 | 0 | 4 | 11 |
| Partial feedback | 7 | 1 | 3 | 11 |
| Partial feedback | 7 | 2 | 2 | 11 |
| Full index feedback | 7 | 3 | 1 | 11 |

The open-loop protocol receives the entire pooled refinement budget, including all bits saved by omitting feedback.

Every protocol executes seven fixed sensor encodings, one receiver feedback mapping, one cloud encoding and one final certification mapping. Implement the latter three operations using identically padded finite lookup tables for this toy instance.

The receiver's feedback mapping runs even in the open-loop condition, with its output discarded.

## 3. Minimal mathematical witness

### First-principles witness A — Saturating utility

The cloud can simply transmit \(B_1\).

Regardless of what happened during the first stage, the receiver now possesses at least one certified attribute.

Consequently,

\[
\mathbb E[U_s^{\mathrm{open}}]=1.
\]

No policy can exceed one, so

\[
\boxed{
\mathbb E[U_s^{\mathrm{feedback}}]
-\mathbb E[U_s^{\mathrm{open}}]=0.
}
\]

Feedback has exactly zero optimal value.

### First-principles witness B — Completion utility

To receive completion reward, the receiver must recover the attribute \(B_S\) corresponding to the surviving \(A_S\).

With full feedback, three bits are sufficient to represent the seven possible surviving indices plus the no-survivor state.

The cloud sends the requested attribute using its remaining bit.

Therefore

\[
\boxed{\mathbb E[U_c^{\mathrm{feedback}}]=r=0.75}.
\]

Without feedback, the cloud has four bits.

A straightforward policy transmits four predetermined attributes, for example \(B_1,\ldots,B_4\).

The probability of including the required attribute is \(4/7\), conditional on survival.

Hence

\[
\mathbb E[U_c^{\mathrm{open}}]
=0.75\frac47
=\boxed{\frac37\approx0.4286}.
\]

The absolute feedback advantage is

\[
\boxed{
0.75-\frac37
=\frac9{28}
\approx32.14\text{ percentage points}.
}
\]

### Could a clever open-loop FEC or nonlinear code eliminate the difference?

This is the crucial test.

Let \(M\) be any \(k\)-bit open-loop message describing the independent cloud attributes.

Let \(D_i=1\) when \(B_i\) can be certified from that message.

Because each certified coordinate eliminates one bit of uncertainty,

\[
\sum_{i=1}^{n}P(D_i=1)
\leq
\sum_{i=1}^{n}I(B_i;M)
\leq H(M)
\leq k.
\]

The middle inequality follows from the independence of the source attributes.

Since \(S\) is uniform and unknown to the cloud,

\[
P(B_S\text{ certified}\mid S\neq\varnothing)
\leq\frac{k}{n}.
\]

Sending \(k\) predetermined attributes attains this bound.

Thus **the open-loop result is optimal over arbitrary source codes, including nonlinear coding and FEC**, under the stated certification requirement.

### First-principles witness C — Exact value of partial feedback

With \(f\) feedback bits, the receiver can identify up to \(2^f\) groups of candidate indices.

For each group, the cloud can certify at most \(K-f\) independent attributes on average.

The optimal completion reward is

\[
\boxed{
V_c(f)=r\min\left(1,\frac{2^f(K-f)}{n}\right),
\quad 0\leq f<K.
}
\]

The upper bound follows by applying the preceding information bound within each feedback group. A partition into groups with up to \(K-f\) covered candidates per group achieves it.

For \(n=7,K=4,r=0.75\):

| Feedback bits | Refinement bits | Saturating reward | Completion reward |
|---:|---:|---:|---:|
| 0 | 4 | 1.000 | 0.429 |
| 1 | 3 | 1.000 | 0.643 |
| 2 | 2 | 1.000 | **0.750** |
| 3 | 1 | 1.000 | **0.750** |

A second counterintuitive result emerges. Two feedback bits already achieve the optimum. Fully describing the reception state is unnecessary.

### Scaling prediction

Choose

\[
n=2^m-1,\qquad K=m+1.
\]

Full index feedback and one refinement bit achieve reward \(r\).

The optimal open-loop strategy achieves \(rK/n\).

Their ratio is

\[
\boxed{
\frac{V_c^{\mathrm{adaptive}}}{V_c^{\mathrm{open}}}
=\frac{2^m-1}{m+1}.
}
\]

| Candidates | Refinement budget | Optimal open-loop completion | Adaptive completion | Multiplicative gain |
|---:|---:|---:|---:|---:|
| 7 | 4 | 0.4286 | 0.7500 | 1.75× |
| 31 | 6 | 0.1452 | 0.7500 | 5.17× |
| 255 | 9 | 0.0265 | 0.7500 | 28.33× |

For the saturating reward, the feedback gain remains exactly zero throughout.

The exponential scaling concerns the refinement budget \(K\). The fixed initial sensor traffic grows with \(n\), so this is not an exponential improvement in total end-to-end communication efficiency.

## 4. Competing explanations and discriminating intervention

| Hypothesis | Explanation |
|---|---|
| **H1 — Reward complementarity** | Feedback becomes valuable because the marginal benefit of a refinement depends on previously received evidence. |
| **H2 — Ordinary uncertainty reduction** | Feedback is helpful mainly because it communicates which packets survived. |

The strongest intervention is to hold every source sample, channel realization and communication cost fixed while varying only the utility function.

Define

\[
U_\lambda(0)=0,\qquad
U_\lambda(1)=1-\lambda,\qquad
U_\lambda(2)=1,
\]

where \(0\leq\lambda\leq1\).

The two marginal rewards are \(1-\lambda\) and \(\lambda\).

- \(\lambda<0.5\) gives diminishing returns.
- \(\lambda=0.5\) gives linear utility.
- \(\lambda>0.5\) gives increasing returns.

For the stated witness, every policy with at least one refinement bit can guarantee one certified attribute. The additional value of completing a pair is \(\lambda\).

Hence the optimal feedback advantage is

\[
\boxed{
\Delta V_\lambda
=\lambda r\left(1-\frac Kn\right)
}
\]

when full adaptation can achieve completion whenever a sensor survives and \(K<n\).

For the seven-candidate example,

\[
\Delta V_\lambda=\frac9{28}\lambda.
\]

| \(\lambda\) | Utility regime | Optimal feedback gain |
|---:|---|---:|
| 0 | Fully saturating | 0 |
| 0.25 | Concave | 0.0804 |
| 0.50 | Linear | 0.1607 |
| 0.75 | Convex | 0.2411 |
| 1 | All-or-nothing | 0.3214 |

This distinction is scientifically important. The toy model proves an exact zero-versus-large reversal at the endpoint utilities. It does **not** establish a universal discontinuity when utility changes from concave to convex.

A deeper research objective is to determine which source structures produce an actual policy phase transition near that boundary.

## 5. Cheapest falsification probe and lethal baselines

### Cheapest probe

Generate structured candidate-attribute streams with known ground truth.

Start with seven candidates, then expand to:

- Multiple surviving observations.
- Correlated semantic attributes.
- Different candidate priorities.
- Noisy or delayed feedback.
- Soft confidence-based decisions.
- Nonzero probability of incorrect certification.

The most informative experiment reuses identical episode and channel samples across the entire utility sweep.

### Lethal baselines

1. Equal-total-bit open-loop coding with all saved feedback bits returned to the forward channel.
2. Best static progressive allocation.
3. Arbitrary nonlinear source coding and FEC.
4. Targeting candidates according to their prior survival probabilities.
5. Exact Bayesian decision policies with matched feedback budgets.
6. Partial feedback describing groups instead of exact indices.
7. An oracle with free reception-state knowledge, establishing the absolute ceiling.

### Kill criteria

Reject or substantially narrow the research claim if:

- Optimized open-loop coding removes the advantage.
- The gain disappears whenever semantic attributes have realistic correlations.
- The result requires an absolute prohibition on uncertain decisions and vanishes under reasonable finite wrong-decision penalties.
- Reward sensitivity can be explained entirely by a change in communication budgets.
- The proposed learned feedback representation performs no better than simple index grouping.

## 6. Ideal dataset, statistical unit and metrics

**Preferred domain:** structured multi-object streams or sequential visual verification.

An ideal task contains multiple candidates requiring complementary evidence from separate observations.

Examples include:

- An object identity from one video frame and an action from a later frame.
- A candidate location from an edge sensor and its classification from a cloud model.
- An entity mention from an initial utterance and a verification attribute from subsequent dialogue.
- A distributed inspection task requiring two independent checks before accepting an object.

The structured version should precede natural video experiments because it permits controlled reward changes without altering source difficulty.

**Independent statistical unit:** one candidate set or complete scene episode. Individual objects within the same episode are dependent observations and should remain clustered.

**Primary metrics**

- Expected downstream utility.
- Complete-object recovery probability.
- Certified partial-information coverage.
- Feedback advantage versus reward curvature.
- Optimal number of feedback bits.
- Marginal utility per additional feedback bit.
- Regret relative to the reception-state oracle.

**One-to-two-year research depth:** extend the exact feedback-value characterization to correlated sources, multiple refinement rounds, noisy feedback and learned semantic representations. The central question is whether task complementarity predicts the value of interaction before an expensive communication system is trained.

---

# Comparative assessment

| Criterion | Q1 — Strategic disclosure | Q2 — Premature compression | Q3 — Reward complementarity |
|---|---|---|---|
| Counterintuitive strength | Very high | Very high | Very high |
| Channel dependence | Feedback reliability | Arrival time and erasure | Reception state and feedback budget |
| AI/source-side depth | Agent objectives and message design | Memory and task-conditioned representations | Semantic evidence selection |
| Mathematical witness | Signaling equilibrium | Exact memory-constrained optimum | Information-theoretic bound |
| Cheapest experiment | Very cheap | Very cheap | Very cheap |
| Realistic application path | Moderate | **Excellent** | Good |
| Main expansion opportunity | Selective disclosure | Query-aware progressive transmission | Utility-aware interaction |
| Main scientific risk | Artificial incentive conflict | Artificial memory restriction | Artificial certification requirement |
| Overall priority | 3 | **1** | **2** |

## My recommendation

I would take **Q2** to the advisor first, with **Q3** as the stronger theory-oriented alternative.

Q2 has a particularly clean opening demonstration:

> A receiver obtains two facts over a perfect channel and achieves only 75% task accuracy. Moving one of those facts to a channel with a 25% erasure probability raises accuracy to 93.75%. The receiver and transmitter are both optimal. The difference is when the receiver learns what matters.

That gives an immediate three-minute explanation, a precise mathematical counterexample, an identifiable channel variable, and a natural AI research program involving streaming memory and task-conditioned representations.

Q3 offers an equally compelling theoretical opening:

> Under identical channel conditions and matched communication budgets, feedback can be worth exactly zero or improve task success by more than 28 times. The difference is whether receiving one more complementary piece of evidence completes something useful.

I would preserve Q1 as the higher-risk independent direction. Its distinctive contribution is the possibility that the optimal semantic communication protocol should intentionally conceal receiver information from an adaptive sender.