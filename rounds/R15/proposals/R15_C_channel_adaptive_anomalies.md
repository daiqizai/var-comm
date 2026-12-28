# Round 15 · Panel C — Three Layer-2 Counterexamples Under Equal Mean Reliability

**Research thesis.** The most promising anomalies arise when channel structure changes which information is worth acquiring, which agent should act, or whether an AI should ask a question at all. These choices can incur substantial, irreversible losses even when every competing system receives exactly the same communication budget.

The three proposals below target different decision mechanisms. All numerical gains are **analytical design-point calculations, not experimental results**. Each proposal includes a measurable condition under which the predicted gain disappears.

## Executive ranking

| Rank | Proposal | AI decision | Equalized channel quantity | Analytical design-point gain | Main vulnerability |
|---|---|---|---|---:|---|
| **1** | C3 · Clarify or serve | Ask a human to clarify versus immediately recommend | Identical timely-feedback rate and total feedback bytes | **0.0647–0.0888** | Real clarification answers may be insufficiently discriminative |
| **2** | C1 · Correlated evidence retrieval | Which evidence documents to request through which tool endpoints | Exactly two of four calls delivered, every endpoint equally reliable | **0.1067** against a privileged blind oracle | Architecture might permit cross-endpoint coded execution |
| **3** | C2 · Decentralized task ownership | Follow private observation quality versus preserve fixed agent roles | Identical coordination-message reliability and bytes | **0.0464** | Agents might infer ownership through another observable channel |

C3 has the cleanest opportunity for a surprising empirical result. C1 has the strongest combinatorial impossibility certificate. C2 offers the most interesting decentralized AI interpretation.

---

# Common experimental constitution

These rules apply to all three proposals.

### Exact equality of communication resources

Use paired, finite-block replay. For each real task instance, every policy encounters the same collection of channel outcomes with identical multiplicities.

Construct two experimental conditions.

- **Predictive history.** Past application-traffic records predict the forthcoming delivery pattern.
- **Uninformative history.** Permute those records independently of the forthcoming delivery pattern, preserving all outcome counts.

The intervention changes only the association between history and future delivery. Neither the number of transmitted packets nor the number of successful packets changes.

Use existing application receipts as history. No dedicated pilots, additional feedback packets, or separately charged channel-estimation messages are allowed.

The controlled replay establishes the mechanism. A second experiment should estimate its practical prevalence using measured network traces. Public [Pensieve network traces and conversion procedures](https://github.com/hongzimao/pensieve/blob/master/traces/README.md) provide a starting point for service-time replay. Measured traces must retain their actual predictive strength.

### Strongest history-blind comparator

Let \(X\) denote every task-side observation legally available at the first decision, \(H\) the channel history, and \(Y\) the subsequent observations.

The required comparator is

\[
V_{\mathrm{blind}}
=
\mathbb E_X
\left[
\max_{a_1}
\mathbb E_{H,Y\mid X,a_1}
\left[
\max_{a_2}U(X,H,Y,a_1,a_2)
\right]
\right].
\]

The adaptive system moves the first maximization inside the expectation over \(H\).

The blind system receives **all legally available channel information after its first irreversible decision**, including information useful for interpreting silence. This prevents an unfair comparison against an unnecessarily weak static policy.

### Common statistical gate

For normalized risk \(R=1-U\), define

\[
G=R_{\mathrm{best\ blind}}-R_{\mathrm{adaptive}}.
\]

A proposal survives screening only if:

- Point estimate \(G\ge0.02\).
- Paired cluster-bootstrap 95% lower confidence bound exceeds \(0.01\).
- Relative risk reduction is at least 5%.
- The exact nonpredictive-history population null gives zero information value, with empirical residual below \(0.003\).
- The advantage survives the strongest executable baseline within the same resource and information contract.

Use 5,000 paired bootstrap replicates over independent data units. Channel replays, repeated questions, alternative masks, and random seeds never count as additional independent observations.

---

# C1 · Correlated evidence retrieval

## Two equally reliable tool calls can be the worst possible pair

### 1. Intuition overturned and three-minute scientific question

**Common intuition.** A retrieval agent should diversify its requests across the most reliable endpoints. If their success probabilities are identical, endpoint selection should be immaterial.

**Scientific question.** Can a multi-hop retrieval agent substantially improve complete-evidence retrieval using channel history that predicts *no individual endpoint's success probability whatsoever*?

The proposed system retrieves evidence for real comparison questions. It must obtain two distinct supporting documents before the deadline. Four simultaneous remote reads are permitted.

The unusual resource is knowledge of which tool calls tend to succeed together.

### Causal contract

| Time | Observation or action |
|---|---|
| \(t=-1000\) to \(-1\) ms | The retrieval client observes completion masks from previous production requests across four endpoint workers. |
| \(t=0\) ms | The client receives a real question, candidate document titles, and lightweight search metadata. Document bodies remain remote. |
| \(t=2\) ms | A neural ranker estimates evidence-pair relevance. The client commits four document-ID requests, one per worker. |
| \(t=3\) ms | All four remote reads launch simultaneously. |
| \(t=40\) ms | Exactly two requests have completed. Late results are unavailable for this decision. |
| \(t=45\) ms | The receiver processes every returned document and outputs its evidence set. |

Each worker executes a single independent document fetch from an accessible replicated collection. The client can assign arbitrary document IDs, including repetitions.

The primary decision is the joint retrieval action

\[
a=(d_1,d_2,d_3,d_4).
\]

The application is **complete evidence retrieval**. Its exact loss is

\[
L=
\mathbf 1\{\text{at least one required supporting document was not retrieved}\}.
\]

A neural reader's answer EM and supporting-fact scores are secondary outcomes. A correct unsupported guess does not constitute successful evidence retrieval.

### 2. Exact derivation and magnitude

Let \(S\subset\{1,2,3,4\}\) be the set of timely workers, with \(|S|=2\).

There are six possible delivery pairs. In every condition, the unconditional distribution is uniform.

Let \(M\) denote the last observed application completion pair. Construct the following matched replay:

\[
P(S\mid M)
=
\rho\frac{\mathbf1\{S=M\}+\mathbf1\{S=M^c\}}{2}
+
\frac{1-\rho}{6}.
\]

Crucially,

\[
P(i\in S\mid M)=\frac12
\qquad \forall i,M,\rho.
\]

Even a perfectly calibrated endpoint-specific reliability estimator is useless here.

The history predicts only the joint pattern.

#### History-blind oracle ceiling

Give the blind system the identities of the two correct evidence documents, \(A,B\).

If it sends \(n_A\) copies of \(A\) and \(n_B\) copies of \(B\), then

\[
P(\text{complete evidence})
=
\frac{n_A n_B}{\binom42}.
\]

Since \(n_A+n_B\le4\),

\[
V_{\mathrm{blind}}^{\mathrm{oracle}}
\le
\frac{2\cdot2}{6}
=
\frac23.
\]

Randomization cannot improve this bound. The same bound holds if the blind sender has an arbitrarily powerful neural retriever.

#### History-aware construction

Assign one \(A\) and one \(B\) inside \(M\), and likewise inside \(M^c\).

For example, if \(M=\{1,2\}\),

\[
a=(A,B,A,B).
\]

Then

\[
V_{\mathrm{aware}}^{\mathrm{oracle}}
=
\rho+(1-\rho)\frac23
=
\frac23+\frac{\rho}{3}.
\]

At \(\rho=0.9\),

\[
V_{\mathrm{aware}}^{\mathrm{oracle}}=0.9667.
\]

Now let \(r\) be the real ranker's probability of identifying the correct document pair.

A feasible deployment policy therefore satisfies

\[
V_{\mathrm{aware}}\ge
r\left(\frac23+\frac{\rho}{3}\right).
\]

This yields a conservative certificate against the privileged blind oracle:

\[
\boxed{
G\ge r\frac{2+\rho}{3}-\frac23
}
\]

| Real pair-selection accuracy \(r\) | Adaptive success at \(\rho=.9\) | Certified gain over privileged blind oracle |
|---:|---:|---:|
| 0.70 | 0.6767 | 0.0100 |
| 0.75 | 0.7250 | 0.0583 |
| **0.80** | **0.7733** | **0.1067** |
| 0.90 | 0.8700 | 0.2033 |

To certify a gain of at least \(0.02\),

\[
r\ge\frac{2.06}{2+\rho}.
\]

At \(\rho=.9\), this requires \(r\ge.7104\).

#### Why Jensen compression does not destroy the gain

Each wrong allocation can eliminate an entire required evidence document. The oracle gap is

\[
\frac{\rho}{3}.
\]

There is no dependence on a small mass of neural examples near a confidence threshold. The loss comes from failure to cover a complementary evidence set.

#### Stronger AI-specific test

Let \(w_{uv}(X)\) be the estimated posterior probability that the required document pair is \((u,v)\).

Optimize directly:

\[
a^*(X,H)=
\arg\max_a
\sum_S P(S\mid H)
\sum_{u<v} w_{uv}(X)
\mathbf1\{\{u,v\}\subseteq a_S\}.
\]

With ten candidate documents, exhaustive search involves only \(10^4\) ordered allocations per question.

This permits a genuine change in **which documents are queried**, including diversification over three or four candidates when the evidence pair is uncertain.

### 3. Competing explanations

**H1 — Joint-delivery complementarity.** The value arises because both pieces of evidence must arrive and knowledge of the joint delivery pattern preserves their complementarity.

**H2 — Ordinary replication or retrieval quality.** The gain can be reproduced by a fixed replication scheme, superior document ranking, or a universal model trained over all delivery masks.

### 4. Decisive single-variable intervention

Set \(\rho=.9\) versus \(\rho=0\), holding all other quantities fixed.

Implement \(\rho=.9\) with exactly 60 future-mask replays per history mask:

- \(M\) occurs 28 times.
- \(M^c\) occurs 28 times.
- Each of the other four masks occurs once.

At \(\rho=0\), each of the six masks occurs ten times.

Both conditions deliver exactly two documents per episode. Every endpoint succeeds exactly 30 times per block.

H1 predicts disappearance of the advantage at \(\rho=0\). A marginal-reliability explanation predicts no change across either condition.

### 5. Deadliest baselines and KILL criteria

| Baseline | Required implementation |
|---|---|
| Exact blind DP | Exhaust all document allocations using the true marginal delivery distribution. |
| Privileged blind oracle | Supply both gold document identities before dispatch. Ceiling \(2/3\). |
| Classical replication | All balanced \(2+2\) assignments, interleaving, randomized allocations, and correlation-oblivious diversity. |
| Zero-pilot causal estimator | Fit per-worker and joint completion predictors from precisely the same application receipts. |
| Universal distilled retriever | Train one shared mask-robust ranking and evidence-fusion model over all six delivery masks. |
| Buffered fusion | Process all completed reads jointly with unrestricted lightweight reranking. |
| GF(256) RS and progressive coding | Evaluate an alternative server interface permitting joint execution or server-side encoded responses whenever that interface is actually available. |

**Critical architectural distinction.** Erasures occur before individual tool executions complete. Independent workers cannot parity-code results that have never been fetched. If a shared server can fetch both documents and generate four coded responses for the same execution budget, an RS\((4,2)\) scheme can eliminate the proposed effect.

That is a legitimate mechanism-destroying baseline.

**KILL if any occurs:**

1. A feasible equal-cost jointly coded service closes the gap below \(0.02\).
2. The strongest adaptive retriever fails the common risk gate.
3. Conditional individual endpoint reliabilities differ by more than \(0.005\) in the controlled experiment.
4. A fixed interleaving performs equivalently to the history-dependent solution.
5. The entire advantage is reproduced by a history-aware packet scheduler using a frozen document multiset. In that case, downgrade the result to a scheduling observation and reject the stronger AI retrieval-selection claim.
6. Measured network replay contains insufficient joint predictability to sustain the effect. Retain only the mathematical counterexample.

### 6. Data and feasibility

Use comparison questions from [HotpotQA](https://hotpotqa.github.io/). Its public data includes supporting-fact annotations and multi-document questions specifically designed to require evidence from multiple sources.

- **DEV pool:** Up to 5,000 comparison questions from the training split.
- **Independent unit:** Question, clustered by repeated supporting-document pairs and shared entities.
- **Models:** Title matching, TF-IDF, a frozen MiniLM encoder, and a small learned pairwise reranker.
- **Evaluation:** Cross-fitted relevance predictions, followed by exact allocation search and analytical integration over delivery masks.
- **Budget estimate:** 8–14 A800 GPU-minutes and 5–7 CPU-minutes.

**Prospective prediction.** A title-aware ranker may clear the \(71.04\%\) certificate threshold on comparison questions. This is a screening hypothesis requiring measurement.

---

# C2 · Decentralized task ownership

## Better local perception can make a team worse unless its communication improves

### 1. Intuition overturned and three-minute scientific question

**Common intuition.** Each agent should take the task for which its local AI model has the highest expected accuracy.

**Scientific question.** When two agents cannot reliably coordinate, can a rational AI deliberately select its worse observation and thereby increase the team's number of correct decisions?

Consider two edge inference workers handling two independent handwriting-recognition jobs. Agent A has timely access to a complete trajectory for one job and only a prefix for the other. Agent B can process either complete trajectory.

Both can commit to one job only. A coordination message may arrive before B's commitment.

The reversal is between specializing according to private information and maintaining predictable task ownership.

### Causal contract

| Time | Observation or action |
|---|---|
| \(t=-1000\) to \(-1\) ms | Both agents observe existing coordination-message delivery records. |
| \(t=0\) ms | Two new job IDs appear. A privately observes which job has a complete local trajectory. B observes only the job IDs. |
| \(t=1\) ms | A irrevocably selects a job and opens its input stream. |
| \(t=2\) ms | A sends its selected job ID to B in one fixed-size coordination packet. |
| \(t=10\) ms | B receives the message or observes its absence. B has access to the complete channel history at this point. |
| \(t=11\) ms | B irrevocably selects one job and opens its trajectory. |
| \(t=20\) ms | Both agents return neural predictions. |

The private complete-trajectory assignment is randomized independently of writer, digit, and channel history.

The service uses first-claim ownership. A duplicate claim consumes B's opportunity without changing the previously committed prediction.

The normalized cost is

\[
L=\frac{\#\text{incorrect or unserved jobs}}{2}.
\]

Each missed or incorrect job costs exactly \(0.5\).

The irreversible operation is opening an exclusive work item. Any implementation allowing B to inspect both queue entries or discover A's claim from shared memory violates the proposed information structure.

### 2. Exact derivation and magnitude

Let

- \(a\) be A's complete-trajectory accuracy.
- \(b\) be A's prefix accuracy.
- \(c\) be B's complete-trajectory accuracy.
- \(p\) be the conditional probability that A's message arrives on time.
- \(d=a-b\).

A privately observes \(Z\in\{1,2\}\), the identity of its complete job, with equal probability.

There are four deterministic mappings from \(Z\) to A's choice:

1. Always choose job 1.
2. Always choose job 2.
3. Choose the complete job.
4. Choose the prefix job.

The fourth is dominated when \(a>b\).

#### Policy F — Fixed ownership

A always takes job 1, and B always takes job 2.

\[
V_F=\frac{a+b+2c}{4}.
\]

There are no collisions.

#### Policy Q — Follow private observation quality

A always takes its complete job.

If B receives the message, B serves the other job. If B observes silence, the two jobs remain equiprobable from B's perspective.

Consequently,

\[
V_Q(p)=
\frac12\left(a+c\frac{1+p}{2}\right).
\]

Subtracting,

\[
\boxed{
V_Q(p)-V_F
=
\frac{d-c(1-p)}4
}
\]

Thus A should follow its better perception precisely when

\[
p>1-\frac dc.
\]

The higher-quality local observation can be the wrong team-level decision.

#### Exact optimality against randomized signaling

A randomized first-stage policy is a mixture over deterministic mappings. B's best-response expected utility is the maximum of linear functions of that mixture and is therefore convex.

Maximization over the mixture simplex admits a deterministic extreme-point optimum.

Thus the four-policy enumeration already includes the optimal decentralized decision under the stated information contract. B's silence inference has been optimized.

#### Quantitative design point

Consider the prospective accuracies

\[
a=c=.97,\qquad b=.55.
\]

Let equally frequent histories predict

\[
p_H=.95,\qquad p_L=.05.
\]

The unconditional message reliability is exactly \(0.5\).

| Policy | Good history | Bad history | Mean utility |
|---|---:|---:|---:|
| Fixed ownership | 0.8650 | 0.8650 | 0.8650 |
| Follow private quality | 0.9579 | 0.7396 | 0.8488 |
| **History-adaptive ownership** | **0.9579** | **0.8650** | **0.9114** |

Therefore,

\[
\boxed{G=.0464375}
\]

The normalized risk falls from \(0.135\) to \(0.08856\), a **34.4% relative reduction**.

#### Explicit anti-Jensen certificate

For equal-probability histories with a rule reversal,

\[
G=
\frac18
\min\left\{
d-c(1-p_H),
c(1-p_L)-d
\right\}.
\]

To obtain \(G\ge.02\), it is sufficient and necessary under this model that

\[
c(1-p_H)+.16
\le d\le
c(1-p_L)-.16.
\]

For \(c=.97\) and the specified channel,

\[
.2085\le d\le.7615.
\]

With \(a=.97\), this corresponds to

\[
\boxed{.2085\le b\le.7615}.
\]

That is a substantial viable range for prefix-recognition accuracy.

The mechanism also has a meaningful failure region. If a universal prefix model achieves accuracy above approximately \(76\%\), it can shrink the advantage below the target.

### 3. Competing explanations

**H1 — Decentralized coordination externality.** Following private observation quality creates ownership uncertainty for the second agent. Communication history determines whether that uncertainty is affordable.

**H2 — Weak prefix recognition or implementation inefficiency.** A stronger anytime recognizer, shared randomness, implicit signaling, or a better fallback removes the need for history-dependent ownership.

### 4. Decisive single-variable intervention

Construct two matched blocks of coordination-message arrivals.

- Predictive block: 19 of 20 early arrivals associated with good histories and 1 of 20 with bad histories.
- Null block: 10 of 20 early arrivals associated with each history.

There are exactly 20 timely messages out of 40 messages in both conditions. All messages eventually arrive with identical contents and byte counts.

Keep the real handwriting jobs, input prefixes, neural predictions, private stream assignments, and model weights fixed.

H1 predicts an ownership reversal and a positive risk gap only in the predictive block.

An additional falsification reveals A's committed job to B through a shared ownership register. The entire predicted advantage must disappear because coordination uncertainty is eliminated.

### 5. Deadliest baselines and KILL criteria

| Baseline | Required implementation |
|---|---|
| Exact decentralized blind DP | Enumerate all mappings from A's private quality flag to its task assignment. Optimize B's posterior decisions after silence. |
| Shared-randomness coordination | Pre-agreed schedules, alternating priorities, correlated policies, randomized role assignment. |
| Learned multi-agent baseline | Small centralized-training/decentralized-execution neural policies with access to every legal local observation. |
| Universal distilled recognizer | Shared trajectory transformer or GRU trained with random prefix lengths and full-trajectory teacher targets. |
| Anytime and buffered inference | Prefix classifiers, nearest-neighbor trajectory matching, and every additional sample physically available before the exclusive read deadline. |
| Equal-rate coding | Pack the ownership bit into every available field, use repetition or RS-protected signaling if independently delivered fragments exist. |
| Zero-pilot estimator | Learn coordination reliability exclusively from existing completion records. |

The ownership message is deliberately tiny. A single erased message opportunity is the relevant bottleneck. If the implementation offers additional independently delivered packet opportunities, coding and repetition must exploit them.

**KILL if any occurs:**

1. The measured \(a,b,c\) values place the exact analytical gain below \(0.02\).
2. A distilled prefix model eliminates the role reversal.
3. A second agent can obtain ownership information from queue locks, timestamps, acknowledgments, or shared memory.
4. The gain disappears when the blind policy optimally interprets silence.
5. A feasible concurrent-allocation or buffered implementation serves both jobs at equivalent cost.
6. The gain persists after ownership is made common knowledge.
7. Small changes in prefix length or writer composition reduce the normalized gain below the common gate.

### 6. Data and feasibility

Use the [UCI Pen-Based Recognition of Handwritten Digits dataset](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits). It provides real handwriting trajectories, including original UNIPEN-format training data, from a training population of 30 writers.

- **DEV pool:** Original training trajectories only.
- **Independent unit:** Writer. Construct disjoint writer groups for evaluation episodes.
- **Primary prefix:** First three raw coordinate samples, including any legitimately observable pen-state information.
- **Registered robustness checks:** Two, four, and five coordinate samples.
- **Models:** GRU, small causal transformer, MLP, and nearest-neighbor trajectory classifier.
- **Leakage prevention:** Do not normalize a prefix with full-trajectory bounding boxes or future stroke length.
- **Budget estimate:** 3–6 A800 GPU-minutes and 4–6 CPU-minutes.

The writer identifiers and extraction must be verified before screening. The independent unit cannot silently be changed to an individual digit.

**Prospective prediction.** Raw early trajectories are likely to create a sufficiently large full-versus-prefix accuracy difference. Whether they land inside the viable interval is an empirical question.

---

# C3 · Conversational clarification versus immediate recommendation

## A less reliable feedback channel can produce a better conversational AI

### 1. Intuition overturned and three-minute scientific question

**Common intuition.** An AI search assistant should ask a clarifying question whenever a user query is sufficiently ambiguous. Increasing feedback reliability should reliably improve its decisions.

**Scientific question.** Can an assistant with only 25% timely feedback outperform every history-blind assistant with 30% timely feedback, because it knows when interaction is worthwhile?

The central decision is whether to spend the current interaction opportunity eliciting information or providing a potentially useful result.

There is a real opportunity cost. A clarification question consumes a turn that could have served another candidate intent.

### Causal contract

Consider an AI assistant operating through a sequential voice interface. Each turn can either ask a question or deliver one complete result.

| Time | Observation or action |
|---|---|
| \(t=-30\) to \(-1\) s | The assistant observes historical response completion times from existing application interactions. |
| \(t=0\) s | A real ambiguous query arrives. The assistant observes its candidate intent descriptions and available clarification questions. The user's actual intent remains private. |
| \(t=0.1\) s | First decision. Ask one clarification question or present one intent-specific result. |
| \(t=1.8\) s | A timely human clarification answer or result acceptance/rejection is received. Otherwise the assistant observes silence. |
| \(t=2.0\) s | Second decision. Present exactly one final intent-specific result. |
| \(t=3.0\) s | Deadline. Late responses cannot improve this interaction. |

The feedback contents are action-dependent. A clarification elicits a recorded natural-language answer. A direct recommendation produces only an acceptance or rejection acknowledgment.

Both use one fixed-size response envelope. A result requires a complete turn of output, so its delivery cannot be combined with a freely appended open-ended clarification.

The loss is

\[
L=\mathbf1\{\text{neither delivered result matches the user's intended facet}\}.
\]

Once the correct result is presented, the task is successful.

### 2. Exact derivation and magnitude

Let the posterior probabilities of candidate intents be

\[
p_1\ge p_2\ge\cdots\ge p_K.
\]

Let \(A(X)\) denote the probability of selecting the correct intent after receiving and interpreting the answer to the selected clarification question.

This quantity is measured from actual recorded responses using an out-of-fold neural model.

#### Action D — Deliver immediately

Present the most probable result, then the second-most probable result if necessary.

Even if feedback fails, delivering two distinct results is feasible.

\[
V_D=p_1+p_2.
\]

A binary rejection provides no additional distinction among the remaining intents.

#### Action Q — Ask a clarification

With timely feedback probability \(q\),

\[
V_Q(q)=qA+(1-q)p_1.
\]

Therefore,

\[
V_Q(q)-V_D=q(A-p_1)-p_2.
\]

The appropriate decision is

\[
\boxed{
\text{Ask iff } q>\frac{p_2}{A-p_1}
}
\]

provided \(A>p_1\).

The assistant's optimal interaction mode changes directly with the prospective communication condition.

#### A particularly strong history-blind oracle

Use a controlled, balanced intent-serving evaluation with \(K\) equally weighted facets per real query.

Then

\[
p_i=\frac1K.
\]

Give the blind policy perfect understanding of every timely clarification response, regardless of how difficult that response is.

Its upper bound is

\[
V_{\mathrm{blind}}^{\mathrm{oracle}}
=
\max\left\{
\frac2K,\,
\bar q+\frac{1-\bar q}{K}
\right\}.
\]

Now construct the following feedback conditions:

\[
P(H)=.25,\qquad P(L)=.75,
\]

\[
q_H=.925,\qquad q_L=.025.
\]

The mean timely-feedback reliability is exactly

\[
\bar q=.25(.925)+.75(.025)=.25.
\]

An implementable policy asks in good histories and serves two results in bad histories.

Its utility is

\[
V_{\mathrm{adaptive}}
=
.25\left(.925A+\frac{.075}{K}\right)
+
.75\frac2K.
\]

#### Numerical magnitude

Assume prospectively that the real answer interpreter achieves \(A=.80\).

| Number of real facets \(K\) | Blind oracle | Adaptive real-model design point | Certified gain |
|---:|---:|---:|---:|
| 3 | 0.6667 | 0.6913 | 0.0246 |
| **4** | **0.5000** | **0.5647** | **0.0647** |
| **5** | **0.4000** | **0.4888** | **0.0888** |
| 6 | 0.3750 | 0.4381 | 0.0631 |

For four-facet queries, even a real clarification-answer classifier with accuracy approximately \(60.7\%\) is sufficient to certify a gain of \(0.02\) against the privileged history-blind oracle.

For five-facet queries, the threshold falls to approximately \(50.3\%\).

#### Stronger anomaly — Less reliable feedback beats more reliable feedback

Take the four-facet case.

For an uninformative channel with **30%** timely feedback,

\[
V^{\mathrm{oracle}}_{\mathrm{blind},.30}
=
\max\{.5,.30+.70/4\}
=.5.
\]

For the predictive channel with only **25%** timely feedback,

\[
V_{\mathrm{adaptive},.25}=.5646875.
\]

Thus,

\[
\boxed{
V_{\mathrm{adaptive},.25}
-
V^{\mathrm{oracle}}_{\mathrm{blind},.30}
=.0646875
}
\]

The lower-mean-reliability system achieves a 12.94% reduction in failure probability.

There is no information-theoretic paradox. The higher-mean channel lacks a predictive signal about future availability. A channel that genuinely dominates the other in every conditional observation and action can always simulate the weaker channel.

#### Why the gain escapes the Jensen trap

For \(K=4\) and \(A=.8\),

\[
V_Q(q_H)-V_D=.25875,
\]

while

\[
V_D-V_Q(q_L)=.23625.
\]

Both decisions are far from indifference.

The expected gain comes from avoiding the loss of a complete interaction opportunity. The mechanism has substantial decision margins on both sides.

### 3. Competing explanations

**H1 — Communication-dependent value of clarification.** The assistant should acquire information only when the response can affect the next irreversible action. Predictable feedback makes exploratory interaction worthwhile.

**H2 — Ordinary query ambiguity or weak ranking.** A stronger intent ranker, better clarification questions, or a universal conversational policy explains the advantage without requiring channel history.

### 4. Decisive single-variable intervention

Use 160 feedback opportunities per matched replay block.

| History condition | Episodes | Timely feedback | Late feedback |
|---|---:|---:|---:|
| Predictive good | 40 | 37 | 3 |
| Predictive bad | 120 | 3 | 117 |
| **Total** | **160** | **40** | **120** |

For the null experiment, allocate ten timely responses to the 40 good-history positions and 30 timely responses to the 120 bad-history positions.

The exact same real queries, user intents, questions, answer texts, number of feedback envelopes, and arrival-time multiset are shared across both conditions.

The only changed variable is the predictive association between history and timely delivery.

An oracle with access to query difficulty, but without history at decision one, remains subject to the derived upper bound.

### 5. Deadliest baselines and KILL criteria

| Baseline | Required implementation |
|---|---|
| Exact blind DP | Optimize the initial question or delivered result, then optimize the second result using all legally available observations. |
| Perfect clarification oracle | Interpret every timely reply correctly. |
| Entropy and value-of-information policy | Ask according to query ambiguity, posterior entropy, learned response quality, or expected information gain. |
| Neural conversational policy | Distill the exhaustive DP into one universal model trained across channel conditions, with channel history masked at its initial decision. |
| Strong neural retrieval | Frozen MiniLM representations, lexical scoring, and a small learned cross-feature reranker. |
| Buffered fusion | Allow processing of every answer fragment received before the second commitment. |
| Equal-rate progressive coding and RS | Test early answer prefixes, compact intent codes, and redundant response fragments whenever independently delivered fragments exist. |
| Hybrid action | Deliver a result while asking for additional discriminative information if the actual interface permits both within the same turn budget. |

Because timeliness depends on response availability, a short intent code cannot be transmitted before the user's response exists. A realistic partial-response replay must still examine whether progressive decoding removes the disadvantage.

**KILL if any occurs:**

1. The adaptive system fails the common risk gate against the perfect-response blind oracle on the registered four- and five-facet population.
2. The measured answer-interpretation accuracy is below the corresponding analytical requirement.
3. One combined recommendation-and-clarification action achieves equivalent utility within the same interaction duration.
4. A history-blind question selector paired with a stronger universal receiver closes the gap.
5. The channel advantage disappears under the measured response-time distribution.
6. The effect survives the exact nonpredictive-history intervention.
7. The result is confined to balanced facet weighting and vanishes under all defensible nonuniform intent priors. In this case, reject the broad deployment claim and retain only the controlled counterexample.

### 6. Data and feasibility

Use [Qulac](https://github.com/aliannejadi/qulac), which contains 198 search topics, 762 facets, 2,639 clarification questions, and 10,277 question-answer pairs. Its recorded answers correspond to users with different information needs.

Restrict screening to training topics, using the [ClariQ training split](https://github.com/aliannejadi/ClariQ/blob/master/README.md) for an explicitly separated training-topic source.

- **Primary DEV population:** Four- and five-facet topics with complete answer coverage for eligible candidate questions.
- **Independent unit:** Search topic.
- **Question selection:** Train a predictor of expected response informativeness using other topics.
- **Answer interpretation:** Rank candidate facet descriptions using the received answer, initial query, clarification text, and frozen [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings.
- **Leakage control:** Neither the answer text nor any feature derived from it may enter the initial question-selection policy before the recorded arrival time.
- **Minimum sample gate:** At least 40 independent eligible topics. Otherwise classify screening as underpowered.
- **Budget estimate:** 5–8 A800 GPU-minutes and 4–6 CPU-minutes.

The interpretation accuracy is an end-to-end quantity incorporating both clarification-question selection and subsequent answer understanding. Choosing the best question retrospectively using its recorded responses would invalidate the experiment.

**Prospective prediction.** C3 has a plausible path to a normalized gain exceeding \(0.05\), particularly for four- and five-facet queries. The primary uncertainty is whether real human answers remain sufficiently informative under topic-disjoint evaluation.

---

# Cross-proposal hostile-audit matrix

| Audit challenge | C1 · Evidence retrieval | C2 · Agent ownership | C3 · Clarification |
|---|---|---|---|
| Jensen small-saving trap | Coverage failure incurs unit loss | Explicit viable accuracy interval | Both action margins exceed 0.23 at the four-facet design point |
| Strongest blind decision-one DP | Exact allocation enumeration and gold-evidence oracle | Exhaustive decentralized mappings and optimal silence inference | Perfect-response oracle |
| Universal distilled model | Shared retrieval and fusion network | Universal prefix recognizer and learned team policy | Universal clarification and response policy |
| Zero-pilot sequential CSI | Existing joint completion masks | Existing ownership receipts | Existing response completion records |
| Equal-rate GF(256) RS | Joint coded execution is a decisive kill test | Exploit all independently deliverable ownership fragments | Exploit all causal response fragments |
| Buffered fusion | All timely documents | All available trajectory samples | All timely answer prefixes |
| Exact null | Uniform conditional delivery pairs | Equal conditional message reliability | Equal conditional response timeliness |
| Main irreversible decision | Remote document execution | Exclusive job acquisition | Consumption of a conversational turn |
| Independent unit | Evidence-question cluster | Writer | Search topic |

---

# Recommended screening order and budget

| Screening step | GPU-minutes | CPU-minutes | Immediate decision |
|---|---:|---:|---|
| C3 · Clarification | 5–8 | 4–6 | Measure whether real response interpretation clears the oracle threshold |
| C1 · Evidence retrieval | 8–14 | 5–7 | Measure pair retrieval accuracy and test coded execution feasibility |
| C2 · Agent ownership | 3–6 | 4–6 | Measure the full-versus-prefix accuracy gap |
| Shared paired replay and statistical checks | 0 | 3–5 | Verify resource equality, exact nulls, and uncertainty |
| **Estimated combined total** | **16–28** | **16–24** | Within both stated budgets |

These are prospective compute estimates assuming locally staged datasets and model weights, cached inference features, vectorized replay, and no full-model fine-tuning. Use hard runtime cutoffs. No locked holdout is required.

## Final recommendation

**Advance C3 first.** Its central result is unusually easy to communicate:

> A search assistant with 25% timely feedback can outperform a perfect-response assistant with 30% timely feedback because it knows when asking a question is worth sacrificing a result.

**Advance C1 second** for its stronger impossibility certificate. Its most important scientific feature is that every endpoint remains equally reliable even after conditioning on the entire useful history.

**Retain C2 as the higher-risk decentralized alternative.** Its central reversal is compelling, although its validity depends critically on genuine private ownership information and the absence of an inexpensive coordination bypass.

All three warrant DEV-only screening. None should be promoted to a real-network empirical finding until it passes the registered baselines and measured-history replay. No experiments were run, no files were written, and no Git commands were executed.