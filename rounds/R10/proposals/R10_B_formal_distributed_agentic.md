# R10-B — Four cleanroom research proposals

The strongest opportunities arise when the communication system must preserve a **computation that will happen after transmission**, and the sender lacks some information about that computation.

The four proposals below investigate different mathematical mechanisms. Their small examples are exact constructions, independently checked by CPU enumeration where applicable. The larger-scale research hypotheses remain untested.

| Priority | Proposal | Imported mechanism | Exact small-instance separation |
|---|---|---|---|
| **1** | Provenance-aware erasure coding for SQL | Database lineage and witness sets | **83.33% vs 75%** guaranteed query coverage |
| **2** | Execution-conditioned program transmission | Symbolic execution and contextual equivalence | **Zero error vs ≥1/60** execution error |
| **3** | Feedback synthesized from tool preconditions | Weakest preconditions and predicate transformers | **Zero error vs 12.5–25%** decision error |
| **4** | Erasure-resilient mergeable semantic states | CRDT join-semilattices and combinatorial designs | **8 vs ≥15 bits** for a specified semantic task |

## Common experimental contract

All four proposals use simple binary links, fixed transmission slots and visible erasure locations.

- **Accounting:** Charge payload, headers, identifiers, dynamic codebooks, feedback and retransmissions. Fixed public schemas and codebooks are shared equally.
- **Compute:** Match encoder and decoder operation budgets, memory, preprocessing access and inference calls. Small constructions permit exhaustive lookup tables with identical online execution costs.
- **Evaluation:** Replay identical source instances and channel masks across methods. Treat repositories, database tasks or complete agent sessions as independent statistical units.
- **Causality:** A sender cannot condition its message on future information it has not observed.
- **Novelty:** Existing coding theory is an explicit competitor. The proposed research contribution is the extraction and exploitation of application-specific mathematical structure.

---

# 1. Provenance-aware erasure coding for executable SQL witnesses

### 1. Title, source discipline and scientific question

**Source discipline:** Database provenance, conjunctive-query evaluation, lineage hypergraphs and erasure-coded storage.

**Scientific question:** Can database provenance determine how systematic symbols and parity symbols should be distributed across packets so that useful SQL queries remain executable below the full-reconstruction threshold, while preserving the original full-database recovery guarantee?

Database provenance provides a formal representation of alternative derivations of a query result. The relevant starting point is [Green, Karvounarakis and Tannen, *Provenance Semirings*](https://web.cs.ucdavis.edu/~green/papers/pods07.pdf). A particularly important classical competitor is [encoding-aware placement for degraded reads](https://www.cse.cuhk.edu.hk/~pclee/www/pubs/srds16.pdf).

### 2. Phenomenon and quantitative prediction

Consider six independent binary tuple payloads \(x_0,\ldots,x_5\).

The receiver may subsequently request either of two queries. Each query requires materializing **one complete valid join witness**, including both underlying tuple payloads.

| Query | Alternative valid witnesses |
|---|---|
| \(Q_0\) | \((0,1),(2,3),(4,5)\) |
| \(Q_1\) | \((1,2),(3,4),(5,0)\) |

The schema and join relationships are public. Payloads are unknown.

Transmit four packets, two bits each. Impose two requirements:

1. Any three packets must reconstruct all six payloads.
2. Given only two packets, maximize the number of query–survivor combinations for which a complete witness can always be recovered.

There are \(2\binom42=12\) equally likely combinations.

**Classical systematic MDS layout.** Three packets contain two raw payloads each. The fourth contains two parity symbols.

With two surviving systematic packets, four raw tuples are available, sufficient for either query. With one systematic and one parity packet, only the two systematic tuples are individually recoverable.

Even the best systematic row ordering therefore achieves

\[
\frac{3(2)+3(1)}{12}=\frac9{12}=75\%.
\]

**Provenance-aware construction.** Distribute the parity symbols across different packets.

\[
\begin{aligned}
P_0&=(x_4,x_5),\\
P_1&=(x_3,x_0\oplus x_1\oplus x_4),\\
P_2&=(x_1,x_2),\\
P_3&=(x_0,x_2\oplus x_3\oplus x_5).
\end{aligned}
\]

Every three packets still recover the complete database.

| Surviving packets | Recoverable raw tuples | \(Q_0\) | \(Q_1\) |
|---|---|---|---|
| 01 | 3, 4, 5 | ✓ | ✓ |
| 02 | 1, 2, 4, 5 | ✓ | ✓ |
| 03 | 0, 4, 5 | ✓ | ✓ |
| 12 | 1, 2, 3 | ✓ | ✓ |
| 13 | 0, 3 | ✗ | ✗ |
| 23 | 0, 1, 2 | ✓ | ✓ |

Hence

\[
\boxed{P_{\mathrm{witness}}=10/12=83.33\%.}
\]

The failure probability falls from \(25\%\) to \(16.67\%\), a **one-third relative reduction**.

**Stronger result.** I checked a combinatorial upper bound showing that \(10/12\) is optimal for this fixed-witness guarantee, even allowing general deterministic encoders.

For each tuple, consider the set of packet pairs that recover it. If two recovering pairs share packet \(i\), that tuple must be recoverable from packet \(i\) alone. This follows because every triple is a bijective representation of the six source bits.

Consequently, each tuple's recovery pattern is contained in either:

- A three-edge star in the four-packet graph.
- A two-edge perfect matching.

There are four possible stars and three possible perfect matchings. A packet can individually recover at most two independent tuples. Exhaustive enumeration of the resulting \(7^6=117{,}649\) assignments gives an upper bound of ten successful combinations, attained above.

This bound concerns guaranteed recovery of a preselected witness for each query and survivor mask. More general value-dependent query answering is a separate problem.

**Causal contract.** The encoder knows the database and query workload distribution. The actual query arrives after transmission. The receiver either produces a verified witness or incurs one unit of deadline failure cost. Fabricated or incomplete tuples are forbidden.

### 3. Two competing explanations

**H1 — Provenance geometry matters.** Alternative derivations create complementary recovery opportunities. Jointly optimizing tuple placement and parity placement against the witness hypergraph improves executable query coverage.

**H2 — Ordinary storage optimization explains everything.** Rotating parity locations, balancing access frequencies and applying established degraded-read placement algorithms capture the entire advantage.

H2 is especially credible because the construction itself uses ordinary XOR operations.

### 4. Decisive discriminating intervention

Keep the rotated parity architecture fixed. Change only whether its tuple assignment receives the correct provenance hypergraph or a randomly permuted one.

For the example, averaging all \(6!\) assignments of the same six tuple identities to the same rotated construction gives **60%** coverage, compared with the optimized \(83.33\%\).

Hold constant eight forward bits, zero feedback, zero dynamic metadata, four packet slots, XOR count and decoder lookup size.

The larger experiment should additionally compare workloads with identical tuple frequencies and different witness relationships. A persistent separation would isolate the effect of joint provenance.

### 5. Cheapest counterexample / killer baseline

Run the following CPU-only challenge:

- Enumerate every systematic tuple permutation.
- Enumerate rotated parity layouts and small binary linear encoders.
- Optimize conventional degraded-read placement against the actual workload.
- Compare exact witness availability under every survivor mask.

**Kill criterion:** A workload-independent placement algorithm or an optimizer using only individual tuple popularity matches the provenance-aware code across held-out query hypergraphs.

### 6. Ideal public benchmark and verifiable objective

**Benchmark:** The [Join Order Benchmark](https://www.vldb.org/pvldb/vol9/p204-leis.pdf), adapted to expose tuple-level derivations of selected join results.

**Independent unit:** Database instance and query template, with held-out templates.

**Primary metric:**

\[
\Pr[\text{verified join witness available before deadline}].
\]

Secondary metrics include exact full-query result recovery, missing-witness rate, clean-state reconstruction, transmitted bits and provenance extraction cost.

**1–2 year research depth.** Characterize the achievable region between full-state recoverability and partial query executability. Develop scalable provenance extraction and placement algorithms for overlapping joins, unions and aggregates. Compare adversarial, burst and independent erasures.

**Assessment:** Strongest candidate. It has a concrete systems problem, an exact finite-instance separation and an unusually clear classical challenge.

---

# 2. Execution-conditioned codes from symbolic program equivalence

### 1. Title, source discipline and scientific question

**Source discipline:** Conditioned program slicing, symbolic execution, contextual equivalence and abstract interpretation.

**Scientific question:** Can a compiler convert the receiver's possible runtime contexts into pairwise code-distance requirements that outperform canonical program compression followed by independent erasure protection?

Relevant foundations include [conditioned program slicing](https://www.sciencedirect.com/science/article/abs/pii/S095058499800086X), [zero-error source-channel coding with decoder side information](https://scl.ece.ucsb.edu/sites/default/files/publications/c03_3_0.pdf) and [function-correcting codes](https://arxiv.org/abs/2102.03094).

### 2. Phenomenon and quantitative prediction

Consider five possible program patches \(p_0,\ldots,p_4\).

A receiver-side runtime context \(j\in\mathbb Z_5\) establishes that the actual patch belongs to

\[
\{p_j,p_{j+1\bmod 5}\}.
\]

The two valid patches produce different observable execution results in that context. For example, patch \(p_i\) implements the predicate `return i == j`.

The sender knows \(i\), but does not know \(j\).

The compiler constructs a confusability graph. Two programs are adjacent if some legal receiver context requires different executions. Here the graph is the five-cycle \(C_5\).

Transmit four one-bit packets. Exactly two are erased.

A sufficient and necessary condition for zero execution error is

\[
d_H(c_i,c_{i+1})\geq3
\]

for every adjacent pair.

The following code satisfies all five constraints.

| Patch | Transmitted codeword | Distance to next patch |
|---|---|---|
| \(p_0\) | 0000 | 3 |
| \(p_1\) | 1110 | 3 |
| \(p_2\) | 0011 | 3 |
| \(p_3\) | 1000 | 3 |
| \(p_4\) | 1111 | 4 |

Every legal receiver distinguishes its two candidate programs after any two erasures.

\[
\boxed{P_{\mathrm{execution\ error}}=0.}
\]

**Why separate semantic compression and channel protection fail.**

The minimum proper coloring of \(C_5\) uses three labels. However, a binary length-four code of minimum distance three can contain at most two codewords.

Thus a conventional pipeline that first collapses the programs into three optimal semantic labels cannot fully protect those labels against two erasures.

There is an even sharper finite-instance result. Assume uniform contexts, uniform choice between the two compatible patches and uniform two-packet erasures.

| Number of distinct transmitted codewords allowed | Minimum execution error |
|---|---:|
| 1 | \(1/2\) |
| 2 | \(1/10\) |
| 3 | \(1/60\) |
| 4 | \(1/60\) |
| 5 | **0** |

I verified these values by enumerating all \(16^4=65{,}536\) codeword assignments after fixing the first codeword to zero.

The surprising prediction is that **preserving additional source distinctions can improve robustness**, even when those distinctions are unnecessary for noiseless execution.

**Causal contract.** The sender observes the patch. The receiver possesses a private runtime constraint derived from earlier execution. It must choose an executable branch by the deadline. An incorrect branch costs one unit. The runtime constraint is never revealed to the sender.

### 3. Two competing explanations

**H1 — Compiler-extracted contextual constraints matter.** Symbolic execution reveals a sparse set of program pairs that actually need protection. Allocating distance only to those pairs changes the achievable execution rate.

**H2 — An ordinary semantic codec suffices.** Canonical abstract syntax trees, dead-code elimination, minimum semantic coloring and optimized channel coding achieve the same practical performance. The five-cycle is an exceptional finite-block example.

### 4. Decisive discriminating intervention

Freeze the program population and legal runtime contexts. Construct two encoders with identical optimization budgets.

- One receives the actual symbolic confusability graph.
- The other receives a degree-preserving randomized graph.

Evaluate both against the original execution contexts.

Each sends four forward bits, with no feedback or dynamic metadata. Both use the same number of symbolic solver calls, encoder table entries and decoder comparisons.

Include a separately optimized semantic-label baseline to determine whether the advantage survives good source compression.

### 5. Cheapest counterexample / killer baseline

Use SAT or integer programming to solve

\[
\begin{aligned}
\text{find}\quad &c_i\in\{0,1\}^n\\
\text{subject to}\quad&
d_H(c_i,c_j)\geq t+1,\qquad(i,j)\in E.
\end{aligned}
\]

Then compare against independently optimized:

- Minimum coloring followed by channel coding.
- Canonical program serialization.
- Generic zero-error graph-based source-channel coding.
- Program-independent random hashing.

**Kill criterion:** Real compiler-derived graphs are predominantly complete multipartite or otherwise admit equally efficient separate codes. Alternatively, generic graph coding achieves the same result with inexpensive syntactic context extraction.

The zero-error graph framework already exists. A credible contribution must establish new compiler-side extraction methods, structural results or practical scaling.

### 6. Ideal public benchmark and verifiable objective

**Benchmark:** Bit-vector and conditional-expression tasks from [SyGuS-Comp](https://arxiv.org/abs/1904.07146), using the formal specification framework of the [SyGuS language standard](https://arxiv.org/abs/2312.06001).

Generate candidate patches and partial runtime facts from benchmark expressions. Establish compatibility through symbolic execution.

**Independent unit:** Original synthesis problem or program family.

**Primary metric:**

\[
\Pr[\operatorname{Exec}(\hat p,s)=\operatorname{Exec}(p,s)].
\]

Secondary metrics include worst-case execution disagreement, solver-certified equivalence, bits per successful execution and abstraction construction time.

**1–2 year research depth.** Derive program classes with sparse confusability graphs, characterize finite-block separation gaps, and develop sound scalable approximations for programs with branching, arithmetic and mutable state.

**Assessment:** Best theoretical candidate, provided the work develops beyond the already-established graph-coding formulation.

---

# 3. Weakest-precondition feedback for multi-turn tool agents

### 1. Title, source discipline and scientific question

**Source discipline:** Dijkstra's weakest preconditions, predicate transformers, program dependence analysis and interactive communication.

**Scientific question:** Can an agent use a single feedback bit to communicate which missing predicate determines its next action, achieving lower decision error than either ACK-based repair or branch-index feedback?

[Predicate transformers](https://www.cs.cornell.edu/courses/cs611/2005fa/lectures/lec13-fa05.pdf) provide the mechanism for propagating a desired postcondition backward through tool execution. [Generalized index coding](https://pmc.ncbi.nlm.nih.gov/articles/PMC7517178/) provides a strong competing communication framework.

### 2. Phenomenon and quantitative prediction

Three tool results are independent uniform bits \(X,Y,Z\).

**Turn 1.** Two early tools transmit their individually required results \(X\) and \(Y\). Exactly one packet survives, uniformly at random.

**Turn 2.** A later tool produces \(Z\). The sender now has access to all three tool results.

The receiver privately learns its next workflow branch, represented by uniformly distributed bits \(A,B\).

To execute correctly, it needs the decision

\[
D=Z\oplus AX\oplus BY.
\]

This can represent the accumulated effect of optional Boolean state transitions before an agent decides whether to invoke a final corrective operation.

The receiver may send one feedback bit. The sender then sends one reliable repair bit.

#### Proposed feedback mechanism

Make two repair functions available:

\[
R_0=Z,\qquad R_1=X\oplus Y\oplus Z.
\]

The agent simplifies its required predicate using the result it already possesses.

| Early result received | Feedback bit | Returned repair | Final decision |
|---|---|---|---|
| \(X\) | \(B\) | \(R_B\) | \(R_B\oplus(A\oplus B)X\) |
| \(Y\) | \(A\) | \(R_A\) | \(R_A\oplus(A\oplus B)Y\) |

Both expressions equal \(D\).

Therefore,

\[
\boxed{P_{\mathrm{wrong\ action}}=0.}
\]

#### Exact competing baselines

| Feedback policy | Minimum wrong-action probability |
|---|---:|
| ACK indicating which early result survived | 25% |
| Optimized one-bit branch description independent of erasures | 12.5% |
| Feedback conditioned on branch and surviving result identity | **0%** |

I verified these minima by enumerating all \(256^2=65{,}536\) pairs of Boolean repair functions, optimizing the corresponding decoders and feedback selections over all 64 equally likely worlds.

The ACK baseline is permitted arbitrary nonlinear repair functions. Its disadvantage comes from the information available to the feedback policy.

**Causal contract.**

- Early tools emit their results separately before the later result exists.
- The receiver observes the erasure mask and its private workflow branch.
- The sender observes the three tool values and the feedback bit.
- The final action is `apply_correction` or `skip_correction`.
- A wrong decision costs one unit and leaves the Boolean target state incorrect.

For example, let \(X=0,Y=1,Z=0,A=0,B=1\), with \(X\) surviving. The correct decision is 1. Requesting \(Z\) alone cannot distinguish this world from the corresponding world with \(Y=0\). Predicate-directed feedback requests \(R_1\) and resolves the decision.

### 3. Two competing explanations

**H1 — Feedback should encode the remaining proof obligation.** Backward predicate propagation identifies exactly which uncertainty can change the next action. The optimal feedback partition depends jointly on program continuation and partial observations.

**H2 — Conventional feedback and repair scheduling suffice.** Optimal ACK/NACK compression, retransmission, branch prioritization or established index-coded repair captures the observed improvement.

### 4. Decisive discriminating intervention

Keep the early transmissions, repair-function family, workflow distribution and all channel masks fixed.

Change only the input dependency permitted for the feedback policy:

\[
F(M),\qquad F(A,B),\qquad F(M,A,B),
\]

where \(M\) denotes the surviving early result.

Every method receives three forward bits in total, one reverse bit, zero dynamic header bits and the same number of turns. Implement all policies with a fixed-size lookup table and identical decoder access costs.

The exact predicted error sequence is

\[
25\%\rightarrow12.5\%\rightarrow0\%.
\]

### 5. Cheapest counterexample / killer baseline

Enumerate all Boolean repair-function pairs and compare against unrestricted optimal finite-horizon communication policies.

The most important challenge is to relax the early-tool interface. If the sender already possesses all early results and can freely redesign the two initial packets, it can transmit \(X\oplus Y\) twice. Branch-only feedback can then request \(Z\) or \(X\oplus Z\) and achieve zero error.

This eliminates the toy separation.

**Kill criterion:** Actual workflows rarely impose independently produced, immediately consumable early messages, or an inexpensive generic policy optimizer matches the weakest-precondition approach.

This is a meaningful causal restriction that must be demonstrated in the target workload.

### 6. Ideal public benchmark and verifiable objective

**Benchmark:** [τ²-bench](https://arxiv.org/abs/2506.07982), particularly its dual-control environment, supplemented by [τ-bench](https://arxiv.org/abs/2406.12045).

Introduce controlled tool-result erasures and a bounded feedback interface. Derive backward predicates from executable tool preconditions and database-state goals.

**Independent unit:** Complete agent session.

**Primary metric:**

\[
\Pr[\text{final database state equals annotated target}].
\]

Also measure irreversible incorrect actions, unnecessary tool calls, deadline misses, feedback utilization and cost-weighted decision regret.

**1–2 year research depth.** Develop predicate abstraction for real tool schemas, approximate backward reasoning over uncertain continuations, and characterize when semantic feedback outperforms additional forward redundancy.

**Assessment:** Best agent-centric proposal. Its central effect is experimentally identifiable, and its limiting assumptions are particularly easy to challenge.

---

# 4. Erasure-resilient CRDT summaries with exact merge semantics

### 1. Title, source discipline and scientific question

**Source discipline:** CRDT join-semilattices, mergeable summaries, constant-weight codes and combinatorial group testing.

**Scientific question:** How many transmitted bits are necessary to preserve an exact distributed-state predicate under arbitrary duplicate messages, reordering, bitwise-OR aggregation and a bounded number of erased coordinates?

The formal starting points are [Delta State Replicated Data Types](https://arxiv.org/abs/1603.01529), [Efficient Synchronization of State-based CRDTs](https://arxiv.org/abs/1803.02750) and [group testing through codes and combinatorial designs](https://arxiv.org/abs/1510.02873).

### 2. Phenomenon and quantitative prediction

A collaborative workflow contains 14 authorized agents.

Each may independently submit an approval. The receiver must determine whether at least two **distinct** agents have approved.

Let \(S\subseteq[14]\) denote the set of agents that have approved. The state merge is set union.

The communication representation must satisfy

\[
E(S\cup T)=E(S)\lor E(T).
\]

Intermediate relays may perform coordinate-wise OR, with no decoding, buffering of past contributors or re-encoding.

After aggregation, one coordinate may be erased.

#### Baseline representations

- A raw membership bitmap requires 14 bits. Protecting exact full-state recovery against one erasure requires at least 15 transmitted bits.
- A compact approval count fails under duplicates. Two messages from one agent can be mistaken for two independent approvals.
- An ordinary random OR sketch can confuse a singleton with a union of multiple agents.
- A compact semantic label protected by conventional parity can work when intermediate relays are allowed to decode and re-encode. It does not automatically commute with bitwise OR.

#### Exact eight-bit construction

Index eight coordinates by vectors

\[
u\in\mathbb F_2^3.
\]

There are fourteen affine planes of the form

\[
C_{a,b}=\{u:a^\top u=b\},
\]

where \(a\neq0\) and \(b\in\{0,1\}\).

Assign a different affine plane to each agent and transmit its eight-bit indicator vector. A set of approvals is represented by the OR of its participating vectors.

Each plane has weight four. Two distinct planes intersect in either zero or two coordinates.

Therefore:

- No approvals produce weight zero.
- One distinct approval produces weight four.
- Two or more distinct approvals produce weight at least six.

After one erased coordinate:

| True state | Possible observed weight |
|---|---:|
| No approvals | 0 |
| One distinct approval | 3–4 |
| At least two distinct approvals | 5–7 |

The decoder accepts exactly when the observed weight is at least five.

\[
\boxed{\text{Eight transmitted bits suffice for zero error.}}
\]

I verified all fourteen singleton signatures and all \(91\times8=728\) distinct-agent-pair and erasure combinations.

#### Why eight bits are necessary

Let the individual signatures be \(C_i\).

Distinguishing the singleton \(\{i\}\) from the union \(\{i,j\}\) after any one erasure requires

\[
|C_j\setminus C_i|\geq2.
\]

Reversing the roles gives the same constraint in the opposite direction. Consequently,

\[
d_H(C_i,C_j)\geq4.
\]

For seven-bit binary signatures, the Plotkin bound permits at most eight codewords of minimum distance four. Fourteen signatures are impossible.

Thus eight coordinates are optimal under this OR-merge contract.

**Random-hashing separation.** If fourteen distinct weight-four signatures are sampled uniformly from the 70 possible eight-bit signatures, a particular pair has probability

\[
\frac{16}{69}\approx23.19\%
\]

of intersecting in three positions and violating the required one-erasure robustness.

The expected number of vulnerable agent pairs is approximately \(21.1\), compared with zero in the construction.

**Causal contract.** Individual agents know their own identity and approval. Relays observe only incoming encoded summaries. The receiver decides whether to advance a workflow by the deadline. Premature advancement and unnecessary blocking each receive unit cost. The erasure occurs after aggregation, or equivalently affects the same coordinate across the contributing summaries.

### 3. Two competing explanations

**H1 — The merge algebra determines the appropriate redundancy.** Codes designed to preserve the join operation can provide exact threshold decisions with substantially fewer bits than full-state reconstruction.

**H2 — Classical sketches and combinatorial designs account for the gain.** Standard cover-free families, group-testing matrices, Bloom filters and optimized constant-weight codes already solve the task.

H2 is a serious novelty challenge. The affine-plane example is a classical combinatorial construction. The proposed research concerns the broader class of executable CRDT predicates and communication constraints.

### 4. Decisive discriminating intervention

Keep the communication and merge operations fixed. Replace the affine-plane signatures with randomly assigned distinct constant-weight signatures.

Both methods use eight forward bits per summary, zero feedback, zero headers, one bitwise OR per merge and the same population-count decoder.

The only manipulated variable is whether the codebook satisfies the required directed set-distance constraints.

A second experiment should extend the channel to independently erased coordinates on different incoming links. The original eight-bit guarantee does not cover that stronger model.

### 5. Cheapest counterexample / killer baseline

Use a small integer program to minimize signature length subject to

\[
|C_j\setminus C_i|\geq t+1
\]

for every ordered pair \(i\neq j\).

Compare against optimal cover-free codes and generic CRDT quotient representations.

An especially important baseline permits relay-side decoding. For the threshold-two predicate, the exact semantic quotient contains only 16 states:

- Empty.
- Fourteen possible singleton identities.
- The saturated state representing at least two approvals.

Four bits represent these states, and a fifth parity bit protects against a single erasure. Relays can decode, merge the quotient states and re-encode.

**Kill criterion:** If the deployment permits this five-bit alternative at comparable compute and state cost, the proposed eight-bit representation loses its practical motivation.

### 6. Ideal public benchmark and verifiable objective

**Benchmark:** The [SNAP email-Eu-core temporal network](https://snap.stanford.edu/data/email-Eu-core-temporal.html), adapted into timestamped distinct-contributor aggregation workloads.

Use actual arrival sequences and contributor repetition patterns, with synthetic workflow predicates. The dataset supplies interaction structure, not genuine approval labels.

**Independent unit:** Recipient-window or disjoint workflow session.

**Primary metrics:**

\[
P_{\mathrm{false\ advance}},\qquad
P_{\mathrm{false\ block}},\qquad
\text{bits per exact mergeable predicate}.
\]

Additionally verify associativity, commutativity, idempotence and correctness under duplicated or reordered messages.

**1–2 year research depth.** Generalize from threshold-two approval to role-specific quorums, policy conjunctions, bounded counters and compound monotone predicates. Establish bounds under independent link erasures, burst losses and restricted relay computation.

**Assessment:** Cleanest algebraic construction, with the highest risk of being subsumed by existing group-testing theory.

---

# Comparative research judgment

| Criterion | SQL provenance | Program equivalence | Agent feedback | CRDT summaries |
|---|---|---|---|---|
| Mathematical sharpness | Very high | Very high | High | Very high |
| Direct agentic relevance | Medium | High | Very high | High |
| Cheap exact falsification | Excellent | Excellent | Excellent | Excellent |
| Realistic evaluation potential | High | High | Very high | Medium |
| Risk of existing theory absorbing contribution | Medium | High | Medium | Very high |
| Dependence on restrictive assumptions | Medium | Medium | Medium–high | High |
| Recommended role | **Flagship** | Theory track | **Agent flagship** | Exploratory track |

## Recommended research portfolio

I would advance **Proposals 1 and 3** first.

**Proposal 1** offers the most defensible source-coding contribution. Ordinary MDS reconstruction remains fully intact, and the improvement occurs specifically below its reconstruction threshold. The exact optimality example provides a strong opening for studying larger provenance hypergraphs.

**Proposal 3** offers the clearest agentic contribution. It connects executable program semantics to a concrete communication decision at a specific turn, with a measurable wrong-action cost and an unusually strong set of competing feedback policies.

Proposal 2 provides a promising theoretical companion if compiler-derived graph structure produces consistent finite-block gains. Proposal 4 deserves further investment only after establishing that lightweight OR-only aggregation is an independently justified system requirement.

**Verification and scope.** The examples were developed from first principles and checked using fresh, in-memory CPU calculations. No external codebase or prior project files were inspected. The public literature establishes the imported mechanisms and benchmark choices. The proposed combinations, generalizations and empirical advantages require further research, and I do not claim publication novelty from this preliminary literature review.