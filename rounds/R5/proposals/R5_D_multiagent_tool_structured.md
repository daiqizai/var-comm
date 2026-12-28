# R5-D — Three research questions for semantic communication beyond images

I would pursue three different scientific mechanisms, each targeting a different limitation of conventional communication.

| Priority | Proposal | Communication object | Core scientific tension |
|---|---|---|---|
| **1** | Evidence that must survive together | Structured evidence for table reasoning and RAG | Individual information importance vs. joint usefulness |
| **2** | Transmitting executable questions | Conditional tool-use programs | Communication rounds vs. description complexity |
| **3** | Communicating freedom to act | Multi-agent commitments | Accurate intent transmission vs. preserving future decisions |

**My strongest recommendation is Proposal 1.** It offers the cleanest connection to DeepJSCC, learned source representations, generative modeling, and a credible information-theoretic research program. Proposal 2 has the greatest potential to reach the broader AI-agent community. Proposal 3 is the most unconventional.

I checked adjacent literature and performed small CPU-based mathematical sanity checks for all three. The quantitative benchmark predictions below are proposed falsification thresholds, not measured benchmark results. These are research hypotheses, with no claim that an exhaustive novelty search has established priority.

---

# Proposal 1 — Evidence that must survive together

### Dependency-aware semantic coding for executable reasoning

**Outside inspiration:** Database provenance, probabilistic databases, multiple-description coding, and retrieval-augmented reasoning.

## 1. Title & one-sentence scientific question

> **When a receiver needs several pieces of evidence simultaneously to execute a reasoning operation, should the transmitter deliberately correlate their probability of surviving the channel, even if this reduces conventional reconstruction quality?**

### The three-minute explanation

Imagine an edge agent reading a financial table. A cloud agent will subsequently ask a question about it, but the specific question is unavailable when transmission begins.

The table contains four numerical cells.

| | 2023 | 2024 |
|---|---:|---:|
| Revenue | A | B |
| Expenses | C | D |

Two packets can be transmitted.

- **Encoding X:** Packet 1 contains A and B. Packet 2 contains C and D.
- **Encoding Y:** Packet 1 contains A and C. Packet 2 contains B and D.

Both transmit identical data, consume identical bits, and have identical expected cell reconstruction accuracy.

However, if the downstream questions predominantly concern year-over-year changes, Encoding X is substantially better. If the questions predominantly concern annual profit, Encoding Y is better.

The relevant semantic quantity is the **probability that an entire reasoning operation remains executable**.

Database provenance provides an established mathematical language for representing jointly necessary evidence and alternative derivations. See [Green et al., Provenance Semirings](https://web.cs.ucdavis.edu/~green/papers/pods07.pdf). Existing dependency-aware video transmission also addresses interdependent representations, making [layered multiple-description coding](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ChouWP03.pdf) an important predecessor.

The research opportunity is learning these dependencies from the distribution of future AI reasoning operations.

## 2. Information & decision structure

| Component | Specification |
|---|---|
| Sender observes | Structured table, document or evidence graph, and historical query distribution |
| Sender does not observe | Actual future question |
| Receiver observes | Surviving packets, question and shared schema |
| Channel | 4–16 packets, independently erased or truncated |
| Decision | Execute a numerical operation, return grounded evidence, or abstain |
| Wrong-decision cost | Incorrect numerical answer, missing evidence, or unsupported inference |

Let \(\mathcal W(q)\) denote all sufficient evidence sets for question \(q\).

Given reconstructed evidence \(S\), define

\[
U(S,q)=
\mathbf 1\left[
\exists W\in\mathcal W(q): W\subseteq S
\right].
\]

The communication objective is

\[
\max_{\mathcal E,\mathcal D}
\mathbb E_{X,q,\epsilon}
\left[U\big(\mathcal D(\epsilon(\mathcal E(X))),q\big)\right].
\]

This differs fundamentally from assigning an independent importance weight to every transmitted token.

Some evidence is **complementary**. Other evidence is **substitutable**. These two relationships demand different packetization strategies.

## 3. Core phenomenon or prediction

Suppose a reasoning operation requires two independent cells, and packet erasure probability is \(p\).

When both cells occupy one packet,

\[
P_{\text{complete}}=1-p.
\]

When they occupy separate packets,

\[
P_{\text{complete}}=(1-p)^2.
\]

The difference is

\[
\Delta=p(1-p).
\]

At \(p=0.3\), this produces a **21-percentage-point difference in complete evidence availability**, despite identical marginal cell recovery.

For alternative sufficient evidence, the preferred correlation direction reverses. Two interchangeable witnesses placed in separate packets survive with probability \(1-p^2\).

### A more demanding sanity check

I exhaustively enumerated all 65,536 binary linear encoders mapping four independent binary source symbols into two two-bit packets. The decoder was allowed optimal guessing for missing symbols.

At \(p=0.25\):

| Query distribution | Row grouping | Column grouping | Best linear encoder |
|---|---:|---:|---:|
| 100% row operations | 81.25% | 76.56% | 81.25% |
| 75% row operations | 80.08% | 77.73% | 80.08% |
| 50% row operations | 78.91% | 78.91% | 78.91% |
| 100% column operations | 76.56% | 81.25% | 81.25% |

This establishes an important limitation. **An appropriately chosen classical linear encoder can already attain the optimum in this elementary example.**

The actual PhD question is whether learned semantic structure can discover and exploit higher-order, overlapping, and alternative evidence dependencies in realistic unseen documents better than strong structured classical encoders.

**Benchmark prediction:** At 20–40% packet erasure, dependency-aware coding should improve grounded execution accuracy by at least 5 percentage points over the strongest practical classical baseline on multi-cell questions. The advantage should largely disappear on single-cell lookup questions.

## 4. Two competing explanations

**H1 — Joint semantic dependency is intrinsically valuable.**

A learned encoder predicts future executable operations and creates descriptions whose recovery events reflect their logical dependencies. Marginal importance scores cannot express these interactions adequately.

**H2 — Classical structured compression already solves the problem.**

A conventional system using:

- Columnar serialization, dictionary coding and numerical delta coding.
- Reed–Solomon protection and optimized unequal error protection.
- Dependency-aware packetization using estimated co-access frequencies.
- Graph partitioning, repetition, XOR combinations and multiple descriptions.
- Query-weighted precomputed aggregates.

achieves the same execution accuracy.

Also include direct encoder-feature PCA-VQ, learned latent compression, compressed token streams, and continuous confidence-based reconstruction.

If simple co-access graph partitioning matches the proposed learned encoder, the case for a sophisticated neural communication architecture becomes weak.

## 5. Decisive mechanistic intervention

**Change only the pairing structure of the downstream questions while preserving every individual cell's access frequency.**

Construct two query distributions over identical tables.

\[
\mathcal Q_1=\{A+B,\ C+D\}
\]

\[
\mathcal Q_2=\{A+C,\ B+D\}.
\]

Sample uniformly within each distribution.

Every cell has exactly the same marginal importance in both environments. Preserve packet sizes, erasure traces, receiver confidence, source entropy, model and latency.

A dependency-sensitive encoder should reorganize its representation and reverse its preferred packet layout.

An independent importance encoder has no statistical reason to change.

For the full experiment, perform degree-preserving rewiring of the evidence hypergraph. This separates higher-order dependencies from ordinary token popularity.

## 6. Cheapest falsification test

**CPU only, approximately one to three days of engineering.**

1. Extract numerical cells and formula dependencies from HiTab.
2. Build a question-to-cell incidence graph using training annotations.
3. Compare random, row-wise, column-wise, importance-based, graph-partitioned and parity-protected packet layouts.
4. Simulate erasure probabilities from 0 to 0.6.
5. Measure complete evidence recovery before introducing a language model.
6. Compute an approximate oracle ceiling using the actual query distribution, keeping that oracle separate from deployable methods.

**Kill criterion:** If dependency-aware oracle packetization improves grounded execution by less than 3 percentage points over optimized classical protection across the useful rate range, deprioritize the project.

A second kill criterion is failure to predict evidence dependencies on unseen tables without access to their actual future questions.

## 7. Ideal public dataset & verifiable ground truth

**Primary benchmark — [HiTab](https://github.com/microsoft/HiTab)**

HiTab contains 10,672 samples across 3,597 hierarchical tables. Its annotations include linked cells, aggregation operations, answer formulas and reference-cell mappings. These are unusually suitable for building executable evidence dependencies. [Dataset paper](https://aclanthology.org/2022.acl-long.78/).

**Secondary benchmark — [MultiHiertt](https://github.com/psunlpgroup/MultiHiertt)**

Supports multi-table and text reasoning with designated supporting evidence and arithmetic programs.

| Evaluation item | Definition |
|---|---|
| Independent unit | Held-out table or document |
| Primary metric | Exact executed answer with verified supporting operands |
| Secondary metric | Complete evidence-set availability |
| Efficiency | Total transmitted bits per correctly grounded answer |
| Statistical test | Paired bootstrap clustered by source document |

Use exact rational arithmetic where possible, with benchmark-defined numerical normalization otherwise. Evaluate alternative valid derivations through execution rather than requiring one particular annotated derivation.

### Why this supports a PhD

A natural progression is from evidence hypergraph modeling, to learned discrete multiple-description representations, to generative reconstruction conditioned on logical constraints and surviving evidence.

The especially interesting question is whether **a model with worse reconstruction error can preserve more executable reasoning operations at every useful communication rate**.

---

# Proposal 2 — Transmitting executable questions

### When should an agent send a conditional interrogation program?

**Outside inspiration:** Active learning, programming by example, decision trees, database query pushdown and remote batch invocation.

## 1. Title & one-sentence scientific question

> **When an AI agent must disambiguate competing hypotheses through a remote tool, can transmitting a compact conditional questioning program outperform both interactive clarification and parallel batched tool calls under equal communication, execution and deadline budgets?**

### The three-minute explanation

A cloud coding agent has generated eight candidate implementations of an undocumented function. An edge device contains the functioning legacy implementation behind an API.

The cloud agent needs to determine which candidate is correct.

It can:

1. Send several test inputs simultaneously.
2. Send one test, receive the answer, and decide what to ask next.
3. Send a small executable decision tree that chooses its next test locally using previous results.

For example:

```text
Run test A
├── True  → Run test B
│           ├── True  → Candidate 1
│           └── False → Candidate 2
└── False → Run test C
            ├── True  → Candidate 3
            └── False → Candidate 4
```

Only one branch executes.

The communication object is a **policy for acquiring information**, encoded as a compact executable program.

Relevant predecessors include [information-theoretic input selection for program synthesis](https://arxiv.org/abs/2006.12638), [remote batch invocation](https://www.cs.utexas.edu/~wcook/projects/batches/), [CodeAct](https://arxiv.org/abs/2402.01030), and [LLMCompiler](https://proceedings.mlr.press/v235/kim24y.html).

The scientific opportunity is jointly optimizing the informational value and serialized complexity of conditional tool interactions.

## 2. Information & decision structure

| Component | Specification |
|---|---|
| Cloud agent observes | Candidate programs, candidate probabilities and their differential execution results |
| Edge agent observes | Local black-box API and public execution primitives |
| Edge agent does not observe | Cloud candidate pool unless transmitted |
| Channel | Limited bidirectional bits and 1–4 available round trips |
| Tool constraint | Fixed number of billable or stateful API evaluations |
| Decision | Select one implementation from the candidate pool |
| Wrong-decision cost | Failure on independently held-out functional tests |

Let \(H\) be the unknown functional hypothesis.

A conditional interrogation policy \(\pi\) has:

- Serialized description length \(L(\pi)\).
- Execution cost \(K(\pi)\).
- Required communication rounds \(R(\pi)\).
- Expected terminal decision accuracy \(A(\pi)\).

The objective becomes

\[
\max_\pi A(\pi)
\]

subject to

\[
L(\pi)+L(\text{responses})\leq B,
\quad K(\pi)\leq K_{\max},
\quad R(\pi)\leq R_{\max}.
\]

The sender might deliberately choose a slightly less informative individual test because it enables a substantially shorter conditional program.

## 3. Core phenomenon or prediction

Consider eight equally probable black-box threshold functions,

\[
f_\theta(x)=\mathbf 1[x\geq\theta],
\qquad \theta\in\{0,\ldots,7\}.
\]

Three nonadaptive threshold probes distinguish at most four intervals.

Three adaptive binary-search probes distinguish all eight hypotheses.

I verified the nonadaptive bound by enumerating the possible probe combinations.

| Strategy | Executed probes | Round trips | Identification accuracy |
|---|---:|---:|---:|
| Best fixed batch | 3 | 1 | 50% |
| Sequential adaptive | 3 | 3 | 100% |
| Compiled conditional tree | 3 | 1 | 100% |
| Unrestricted fixed batch | 7 | 1 | 100% |

The compiled tree must communicate its branches. Its benefit therefore depends on how compactly it can be described.

A shared binary-search primitive would solve this particular example cheaply. That is precisely why generic executable baselines must be included.

### The deeper prediction

There should be a nonmonotonic advantage for transmitting conditional programs.

| Regime | Predicted winner |
|---|---|
| Extremely small communication budget | Simple fixed probes |
| Moderate bits, expensive round trips, limited tool calls | Compact conditional programs |
| Cheap round trips | Sequential active clarification |
| Unlimited inexpensive parallel tool execution | Large speculative batches |
| Highly regular hypothesis families | Handwritten shared primitives |

**Benchmark prediction:** With a three-to-five-call tool budget and at most two communication rounds, description-aware conditional policies should improve single-candidate functional accuracy by at least 5 percentage points over the best fixed batch and generic serialized decision tree, particularly for heterogeneous candidate behavior.

## 4. Two competing explanations

**H1 — The representation of adaptive information gathering matters.**

A learned source encoder can discover reusable test motifs, branch predicates, common subtrees and candidate-specific discrimination strategies. It can trade immediate information gain against the size of future program descriptions.

**H2 — Existing methods make the contribution redundant.**

The strongest competing system combines:

- Optimal or near-optimal fixed test selection.
- Parallel speculative tool execution.
- Standard entropy-greedy and equivalence-class active learning.
- Compressed decision trees and directed acyclic graphs.
- Generic executable Python or a restricted bytecode interpreter.
- Shared test generators and compressed behavioral fingerprints.
- Direct candidate transmission, latent PCA-VQ and standard token compression.

The classical active-learning baseline should include [equivalence-class determination](https://proceedings.neurips.cc/paper/4073-near-optimal-bayesian-active-learning-with-noisy-observations).

A particularly lethal baseline is allowing the remote device to execute a shared generic discriminator or independently generate sufficient probes.

If this matches the proposed policy, the research contribution disappears in that operating regime.

## 5. Decisive mechanistic intervention

**Remove the causal dependence of later probes on earlier answers while preserving the transmitted program size and executed call count.**

For a fixed candidate pool, generate two equally sized interrogation programs:

- Adaptive program selecting the next test from the actual previous result.
- Open-loop program selecting the next test independently of that result, with matched marginal probe frequencies.

Both execute locally, use identical communication traces, consume the same number of tool calls, and return equally sized messages.

Then compare against the globally optimized nonadaptive batch.

This isolates the value of **branch-dependent information acquisition** from GPU batching, serialization tricks and reduced network round trips.

A second stage can separately investigate whether optimizing program description length adds value beyond conventional adaptive trees.

## 6. Cheapest falsification test

**Frozen code model plus CPU execution. No training required.**

1. Obtain 16–32 candidate solutions per programming task.
2. Generate a public pool of valid probe inputs independently of the final evaluation tests.
3. Execute candidates locally to create a candidate-by-probe behavior matrix.
4. Construct fixed batches, entropy-greedy trees, compressed trees and description-aware trees.
5. Use a sandboxed reference implementation as the remote black-box API.
6. Measure exact serialized bytes, responses, executed probes and terminal accuracy.

Start with approximately 50 tasks to estimate whether the phenomenon is common enough.

**Kill criteria:**

- The best nonadaptive batch reaches within 2 percentage points of adaptive selection at matched call budgets.
- Generic compressed trees match description-aware policies.
- Candidate behavior matrices rarely contain meaningful conditional probe structure.
- The advantage requires an arbitrary execution restriction that has no realistic tool-use counterpart.

The first test should also include the unrestricted batching regime. If large batches are effectively free, this proposal needs genuinely scarce or stateful tool evaluations to remain compelling.

## 7. Ideal public dataset & verifiable ground truth

**Primary benchmark — [EvalPlus HumanEval+](https://github.com/evalplus/humanevalplus_release/releases)**

Use the public programming tasks, reference implementations and extended functional tests. The [EvalPlus evaluation interface](https://github.com/evalplus/evalplus/blob/master/docs/cli.md) distinguishes canonical implementations, base inputs and additional test inputs.

**Secondary benchmark — MBPP+**, using the same evaluation framework.

Construct a communication-specific protocol over these benchmarks:

- The remote agent can execute the reference API but cannot inspect its implementation.
- Probe inputs are generated from the public specification and input contracts.
- Final assessment uses disjoint held-out tests.
- All methods receive identical candidate pools.

| Evaluation item | Definition |
|---|---|
| Independent unit | Programming problem |
| Primary metric | Selected candidate passes all held-out tests |
| Secondary metric | Functional selection accuracy conditional on a correct candidate being available |
| Communication metric | Total bidirectional bits per successful selection |
| Interaction metric | API calls and completed round trips |

Also report unconditional accuracy. Otherwise, filtering out candidate pools without a correct solution can seriously inflate performance.

### Why this supports a PhD

The research progression could move from exact small-scale decision trees to learned executable program compression and finally to interactive tool-use protocols over unreliable links.

A natural generative modeling direction is learning a discrete vocabulary of reusable interrogation subprograms using VQ or autoregressive models.

The most interesting question is whether **the most informative next question becomes suboptimal once the cost of expressing its possible continuations is included**.

---

# Proposal 3 — Communicating freedom to act

### Option-preserving commitments for decentralized embodied agents

**Outside inspiration:** Distributed-system leases, epistemic planning, robust decentralized control, and multi-agent motion planning.

## 1. Title & one-sentence scientific question

> **When agents receive new private information after communicating, can transmitting a compact set of mutually compatible future actions outperform transmitting the most accurate predicted trajectory?**

### The three-minute explanation

Two warehouse robots approach a shared junction.

Robot A can send its intended route:

> I will move north, then east, then east.

Alternatively, it can send a binding commitment:

> For the next eight steps, I will remain outside this region. You may use either of these corridors.

The second message can preserve several safe routes for both robots.

This matters if a new task arrives, a destination changes, or congestion is discovered after transmission.

An extremely accurate trajectory prediction can become obsolete. A carefully designed commitment can remain useful despite uncertainty.

The underlying idea connects [distributed leases](https://web.eecs.umich.edu/~mosharaf/Readings/Leases.pdf), [planning under communication loss](https://arxiv.org/abs/2201.06619), and [prioritized communication for multi-agent pathfinding](https://arxiv.org/abs/2202.03634).

The proposed contribution is designing a bit-limited representation around the **value of retaining compatible future choices**.

## 2. Information & decision structure

Agent A and agent B each generate a small library of locally feasible trajectories over the next \(H\) steps.

\[
\mathcal A=\{a_1,\ldots,a_m\},
\qquad
\mathcal B=\{b_1,\ldots,b_n\}.
\]

Their compatibility matrix is

\[
C_{ij}=
\begin{cases}
1,&a_i,b_j\text{ are mutually collision-free},\\
0,&\text{otherwise}.
\end{cases}
\]

A transmitted commitment identifies two trajectory subsets \(A'\) and \(B'\) such that

\[
C_{ij}=1
\quad
\forall a_i\in A',\ b_j\in B'.
\]

Thus, after exchanging the commitment, either robot can independently select a compatible trajectory.

| Component | Specification |
|---|---|
| Shared information | Map, synchronized steps, local geometry and deterministic trajectory generator |
| Private information | Individual goals, priorities and subsequently revealed tasks |
| Communication | 4–32 bits per coordination window with possible erasure |
| Decision | Commit to a set of routes, then independently choose one route |
| Wrong-decision cost | Collision, deadlock, unnecessary waiting or missed task deadline |

For erased messages, require a common safe fallback. The transmitting agent must honor its commitment even if it cannot determine whether the receiver obtained the message.

Explicitly include commitment duration and expiration. Any additional acknowledgment must consume communication resources.

## 3. Core phenomenon or prediction

The conventional objective compresses a future trajectory or minimizes uncertainty about another agent's movement.

The proposed objective maximizes expected future decision utility:

\[
V(A',B')=
\mathbb E_{\xi_A,\xi_B}
\left[
\max_{a\in A'}u_A(a,\xi_A)
+
\max_{b\in B'}u_B(b,\xi_B)
\right],
\]

where \(\xi_A,\xi_B\) represent private information revealed after communication.

### Minimal toy experiment

Suppose a sender privately knows which of two coordination modes is feasible. Within the selected mode, it has two mutually compatible route choices. One will become preferable after a uniformly random goal update.

With 25% message erasure and a failed-delivery fallback that cannot meet the deadline:

| Policy | Goal known before transmission | Goal revealed after transmission |
|---|---:|---:|
| Commit to one route | 75% | 37.5% |
| Commit to both compatible routes | 75% | 75% |

I verified these values by enumerating the information and delivery outcomes.

This example isolates the value of future flexibility. A conventional reservation protocol that already preserves both routes can attain the same performance.

**Benchmark prediction:** In environments with meaningful route alternatives and late goal information, learned compatibility-set communication should improve deadline-constrained joint completion by at least 8 percentage points over compressed trajectory exchange, and at least 3 points over optimized conventional reservations.

The improvement should diminish in narrow corridors where there is essentially only one feasible route.

## 4. Two competing explanations

**H1 — Future decision flexibility is a distinct semantic resource.**

The transmitter should preserve multiple actions whose usefulness depends on information unavailable at transmission time. Accurate trajectory prediction can sacrifice that flexibility.

**H2 — Standard coordination mechanisms already preserve sufficient flexibility.**

Compare against:

- Deterministic right-of-way conventions and communication-free planning.
- Priority inheritance with backtracking, including [PIBT](https://ijcai.org/Proceedings/2019/76).
- Compressed and FEC-protected trajectory intentions.
- Time-expanded reservations and conventional expiring leases.
- Spatial safety corridors permitting local replanning.
- Communication-efficient learned priority policies.
- Quantized trajectory embeddings and PCA-VQ.
- Greedy compatibility-set selection without learning.

The strongest competing method should be allowed to recompute routes inside its existing reservations after receiving new observations.

Otherwise, the proposed method gains an artificial replanning advantage.

## 5. Decisive mechanistic intervention

**Change only the time at which private goal information becomes available.**

Use identical maps, starting positions, final goals, communication budgets, erasures, task demands and planning horizons.

- **Early-information condition:** Each agent knows its final goal before communication.
- **Late-information condition:** Each agent learns its final goal immediately after communication, before movement.

Both conditions allow identical local replanning.

Measure the difference-in-differences:

\[
\Delta=
(S_{\text{set}}-S_{\text{trajectory}})_{\text{late}}
-
(S_{\text{set}}-S_{\text{trajectory}})_{\text{early}}.
\]

H1 predicts a positive interaction between late information and option-preserving communication.

If both methods improve equally, the proposed representation may simply be a better generic reservation scheme.

## 6. Cheapest falsification test

**CPU grid simulation, no reinforcement learning.**

1. Select pairs of agents approaching potentially conflicting regions.
2. Generate eight candidate trajectories per agent using deterministic shortest-path variations and waits.
3. Enumerate the \(8\times8\) compatibility matrix.
4. Search the 255 nonempty sender subsets and derive compatible receiver subsets.
5. Compare single-trajectory, fixed reservation, greedy compatibility and expected-utility-maximizing strategies.
6. Introduce randomized late goal revelation and packet erasures.

This small-scale experiment requires no heavy optimization solver.

**Kill criteria:**

- Standard spatial reservations capture more than 95% of the attainable flexibility benefit.
- Useful compatibility sets are extremely rare in realistic maps.
- The overhead of identifying commitments exceeds the benefit of retaining options.
- The effect disappears when all competing planners receive equal local replanning capability.

The zero-collision property must also be checked on erased-message executions. Higher task completion cannot compensate for a less safe coordination protocol.

## 7. Ideal public dataset & verifiable ground truth

**Primary benchmark — [Moving AI MAPF benchmark suite](https://movingai.com/benchmarks/mapf/index.html)**

Use the published maps and scenario files, particularly:

- `warehouse-10-20-10-2-1`
- `room-32-32-4`
- `maze-32-32-2`
- `random-32-32-20`
- `empty-32-32`

**Simulation environment — [POGEMA](https://github.com/Cognitive-AI-Systems/pogema)**, which supports configurable multi-agent grid environments and custom maps.

Late goal revelation is a proposed experimental extension to these benchmarks. It must be released with fixed seeds and explicit generation rules.

| Evaluation item | Definition |
|---|---|
| Independent unit | Map–scenario–goal realization |
| Primary metric | Fraction of episodes where all agents reach their goals before deadline |
| Safety metric | Vertex conflicts and edge-swap conflicts |
| Efficiency | Sum of arrival times, makespan and transmitted bits |
| Mechanism metric | Number and expected utility of mutually compatible retained trajectories |

Use a separate deterministic trajectory checker to verify all reported successes.

### Why this supports a PhD

The first stage establishes the mathematical relationship between communication, commitment and decision flexibility. The second learns compact representations of compatible trajectory sets. The third extends them to multiple agents and partial delivery.

The research opportunity is particularly attractive for generative source modeling. A diffusion or flow-matching model could generate diverse feasible trajectory alternatives, followed by a discrete encoder that communicates which combinations remain mutually compatible.

---

# Cross-proposal stress test

All three proposals should use the following evaluation contract from the beginning.

| Stress test | Proposal 1 — Evidence | Proposal 2 — Tool programs | Proposal 3 — Commitments |
|---|---|---|---|
| **Equal-bit classical coding** | Column coding, graph packing, RS, XOR, aggregates | Bytecode, compressed trees, fingerprints | Route dictionaries, leases, reservations |
| **Direct latent baseline** | Table encoder PCA-VQ | Behavioral matrix PCA-VQ | Trajectory encoder PCA-VQ |
| **Continuous calibrated confidence** | Posterior over missing operands | Posterior over candidate correctness | Posterior over future movement |
| **Zero-pilot channel inference** | Estimate losses from previous delivery history | Infer response loss and delay causally | Infer delivery from previous coordination outcomes |
| **Parallel batching** | Decode all descriptions jointly | Execute speculative probes in parallel | Generate and evaluate all candidate paths in parallel |
| **Simple anytime heuristic** | Most useful complete operand groups first | Greedy discriminating probes | Priority and shortest feasible reservation |
| **Objective ground truth** | Executed grounded answer | Functional test suite | Collision-free goal completion |

### Non-negotiable experimental accounting

- Count transmitted bits in both directions, including indices, metadata, headers, feedback, parity, branch predicates and acknowledgments.
- Give every method identical public side information and shared dictionaries. Charge instance-specific dictionaries to the communication budget.
- Tune classical coding rates independently on validation data.
- Allow calibrated continuous confidence for every method. Evaluate hard-threshold confidence only as an ablation.
- Give all methods the same causal channel observations, with no dedicated pilots. Include a perfect-channel-knowledge benchmark to expose gains attributable solely to channel inference.
- Match actual completed work and deadlines. Report batched wall-clock measurements separately from theoretical operation counts.
- Report complete rate–accuracy curves with paired uncertainty estimates. Avoid selecting a single favorable bit budget.
- Evaluate lossless communication as a control to determine whether improvements come from source representation, robustness, or both.

---

# Final assessment

| Criterion | 1. Evidence | 2. Tool programs | 3. Commitments |
|---|---|---|---|
| Scientific depth | Very high | Very high | Very high |
| Three-minute explainability | Excellent | Excellent | Good |
| Fit with source-side modeling | Excellent | Good | Very good |
| Ground-truth quality | Excellent | Excellent | Excellent |
| Cheapest falsification | Very cheap | Cheap | Cheap |
| Risk of classical baseline eliminating contribution | Medium–high | High | High |
| Dependence on artificial assumptions | Low–medium | Medium | Medium–high |
| Recommended priority | **First** | **Second** | **Third** |

## The question I would take to a PhD supervisor

**Can we learn a communication representation that preserves the logical structure of future computations under uncertainty, even when conventional measures of information recovery deteriorate?**

Proposal 1 is the cleanest starting point because it introduces a measurable distinction between three quantities:

1. How much source information survives.
2. How much individually important information survives.
3. How many complete downstream computations remain executable.

The strongest preliminary experiment would demonstrate two encoders with matched rate, marginal recovery, receiver confidence and channel information, yet substantially different grounded reasoning accuracy because of the joint structure of their recovered evidence.

That would establish a scientific phenomenon before investing in a neural architecture. It would also give a principled reason to develop learned source representations beyond ordinary compression and FEC.