# Round 13 — Panel A
## Online Causal Interactive & Executable Semantic Communication

I recommend three proposals investigating fundamentally different sources of communication gain.

| Rank | Proposal | Source of gain | Primary scientific risk |
|---|---|---|---|
| **1** | Execution-Certified Partial Decoding | Receiver-side database facts make missing bits irrelevant to an exact return | Classical multiple-description coding may absorb the gain |
| **2** | Causal Argument Reconstruction from Execution History | Previously returned objects support compact executable descriptions of new arguments | An adaptive dictionary or conventional program synthesis may suffice |
| **3** | Execution-Directed Streaming Repair | Actual execution reveals which missing bytes must arrive next | Conventional progressive transmission and scheduling may suffice |

All three operate over packet-erasure channels. Their central resource is the **causal interaction between communication and execution**.

The numerical predictions below are proposed preregistration targets. The analytical calculations are derived examples, while benchmark-level improvements remain experimentally unverified.

---

# Common experimental constitution

These rules apply to all three proposals.

### Strict online information pattern

At turn \(t\), the encoder observes

\[
\mathcal I_t^S=(X_{\leq t},Y_{<t},F_{<t}),
\]

where \(X_t\) is the newly generated request, \(Y_{<t}\) contains previous execution returns actually delivered to the sender, and \(F_{<t}\) contains available channel feedback.

The receiver observes its current executable environment, received packets and local execution history.

Future requests are generated only after the relevant previous observations become available. Neither endpoint receives an offline trajectory, future dependency graph or future channel realization.

### Behavioral correctness

Let the observable execution trace be

\[
\mathcal T_t=(R_t,E_t,W_t,O_t,G_t),
\]

covering required returns, API errors, persistent writes, externally observable effects and future-relevant execution state, including PRNG state.

A successful turn requires exact agreement with the reference trace under the same environment snapshot and exogenous events. Any uncertainty must produce an explicit abstention or deadline failure.

Use the following loss for all experiments.

\[
L_t=
\begin{cases}
0 & \text{correct and on time},\\
1 & \text{abstention or missed deadline},\\
1000 & \text{incorrect externally visible behavior}.
\end{cases}
\]

Report incorrect actions separately. A favorable average loss cannot excuse a reproducible silent corruption.

### Mandatory baseline suite

Every experiment includes the following baselines.

| ID | Baseline |
|---|---|
| **B0** | Shared initial-state dictionary, canonical AST serialization, entropy coding and optimized per-turn FEC |
| **B1** | B0 with adaptive dictionaries over previously acknowledged calls and returns, positional references, delta integers and learned causal predictors |
| **B2** | Compressed Delta-State with the same dictionary, including all required returns and external-effect records |
| **B3** | Variable-rate causal MDS, sliding-window FEC, unequal error protection and feedback-assisted retransmission |
| **B4** | The strongest proposal-specific classical competitor, specified below |

All methods receive identical initial dictionaries, observations, feedback opportunities, computational budgets and deadlines. Charge headers, program identifiers, synchronization, acknowledgments, retransmissions and failed attempts.

For delayed experiments, optimize the classical streaming codes against the actual arrival process. Online variable-size streaming coding is already a substantive classical research area, making fixed-rate block repetition an inadequate comparison. [Online Versus Offline Rate in Streaming Codes](https://arxiv.org/abs/2006.03045)

---

# Proposal 1 — Execution-Certified Partial Decoding for Online SQL

## 1. Scientific question and online causal contract

**Can a receiver return the exact answer to a database query even when the channel has erased information required to reconstruct the query itself?**

Consider an interactive auction-monitoring service. A remote analyst repeatedly asks questions such as

```sql
SELECT COUNT(*)
FROM bids
WHERE auction_id = :current_auction
  AND event_time >= :cutoff;
```

The analyst chooses each cutoff based on the previous answer and a newly observed local event. The database simultaneously receives new bids that the analyst cannot observe directly.

The receiver knows the current database snapshot. The sender does not.

Suppose an erased transmission leaves the cutoff somewhere between 10:31:04.120 and 10:31:04.375. The database contains no matching bid in this interval.

Every possible cutoff consistent with the received bits produces the same answer. The receiver can certify and return that answer immediately.

### Operational contract

| Parameter | Specification |
|---|---|
| Sender | Interactive analyst or monitoring controller |
| Receiver | Database server with private, evolving rows |
| Request | Incrementally generated parameterized SQL |
| Forward budget | Three 2-byte payloads, each with a 1-byte header, totaling **9 bytes** |
| Reverse budget | **5 bytes**, comprising a status and 32-bit count |
| Channel | Independent forward packet erasure, \(p=0.30\) |
| Deadline | 50 ms, within the current turn |
| Wrong-action cost | 1,000 for an incorrect count or incorrect error |
| Session | 32–128 adaptively generated queries |

The primary experiment uses a pre-established query template and auction context, available to every codec. Context changes consume transmitted bits. The reverse link is reliable and equally constrained across methods.

### Proposed mechanism

Represent an unsigned 24-bit millisecond cutoff as three bytes \(A,B,C\), from most to least significant.

Transmit

\[
P_1=(A,B),\qquad
P_2=(A,C),\qquad
P_3=(A,B\oplus C).
\]

Any two packets recover the complete cutoff. A single surviving packet still provides an interval containing the true cutoff.

The receiver constructs the set of consistent cutoffs and evaluates a conservative interval bound. For the monotone count query,

\[
Q_D(l)=Q_D(u)
\quad\Longrightarrow\quad
Q_D(x)=Q_D(l),\ \forall x\in[l,u].
\]

This provides an exact execution certificate using two indexed boundary queries.

The interesting research extension is to optimize the bit partitions and redundancy allocation according to historically observed database occupancy, while retaining sound receiver-side certification.

## 2. Quantitative phenomenon and testable prediction

At \(p=0.30\),

\[
\Pr(K\geq2)=0.784,
\]

where \(K\) is the number of surviving packets.

With a uniformly distributed 24-bit request parameter, any syntax-recovery scheme receiving only one 16-bit payload can recover the complete parameter with probability at most \(2^{-8}\). Consequently,

\[
P_{\text{exact syntax}}
\leq 0.784+\frac{0.189}{256}
+\frac{0.027}{2^{24}}
\approx 0.78474.
\]

This bound assumes fixed packet framing, no additional side information about the fresh parameter and no request-dependent timing channel.

Let \(q_8\) and \(q_{16}\) denote the probabilities that the intervals defined by the first 8 and 16 cutoff bits, respectively, are execution-equivalent on the current database snapshot.

The proposed scheme obtains at least

\[
P_{\text{certified}}
\geq0.784+0.063(q_{16}+2q_8).
\]

For an illustrative mixed-density regime with \(q_8=0.60\) and \(q_{16}=0.80\),

\[
P_{\text{certified}}\geq0.910.
\]

That yields a **12.5 percentage-point analytical separation** from exact syntax reconstruction under the stated distribution.

However, a classical scheme repeating the upper 16 bits three times achieves

\[
P_{\text{repeat-prefix}}=(1-p^3)q_{16}.
\]

| Regime | \(q_8\) | \(q_{16}\) | Proposed lower bound | Repeated prefix |
|---|---:|---:|---:|---:|
| Sparse | 0.75 | 0.999 | 94.14% | **97.20%** |
| Mixed | 0.60 | 0.80 | **91.00%** | 77.84% |
| Dense | 0.05 | 0.20 | **80.29%** | 19.46% |

This crossover is the scientific phenomenon. The optimal protection strategy should depend on the distribution of execution-equivalent regions.

**Preregistered prediction:** At least a 3-percentage-point improvement in correct on-time returns over the strongest optimized classical competitor on held-out mixed-density workloads.

Graded metrics include certified coverage, unresolved answer-interval width, and database work per successful answer. Only exact certified returns receive strict success credit.

## 3. Competing explanations

**H1 — Execution-dependent uncertainty collapse.**  
The mutable receiver-side database removes uncertainty that no execution-independent source codec can eliminate.

**H2 — Conventional significance-aware coding.**  
The observed improvement comes from protecting important high-order bits. Generic unequal error protection or multiple-description coding can reproduce it.

## 4. Decisive discriminating intervention

Use identical query parameters, packet traces, source distributions and packet sizes across paired database worlds.

- **World A:** Matching records cluster away from the uncertain cutoff intervals.
- **World B:** Redistribute matching timestamps into those intervals while preserving total row counts and approximately matching coarse histograms.
- **World C:** Reveal the currently relevant occupancy information to the sender, charging the synchronization cost.

Measure the interaction between the coding method and receiver-side occupancy.

Also compare against an optimized conventional code whose decoder receives the same monotonicity certificate procedure.

All methods receive a maximum of 32 candidate descriptions or interval bounds, two indexed boundary queries and the same 50-ms deadline.

If the advantage survives only when competing decoders are denied the certificate procedure, the contribution is a decoder application of existing functional-compression principles.

## 5. Strongest baselines and explicit kill criterion

| Baseline | Proposed source of advantage |
|---|---|
| B0/B1 — Dictionary and causal syntax coding | A fresh cutoff can remain unpredictable even after template and history compression |
| B2 — Delta-State | A read-only query has an empty state delta, but the scalar return remains mandatory and is unknown to the sender |
| B3 — Streaming FEC | Later packets cannot repair a return required before the next dependent query |
| B4 — Optimized prefix replication, hierarchical UEP, multiple-description codes, graph-based functional compression | The proposed allocation must exploit evolving execution-equivalence regions more effectively |

The closest conceptual prior art is functional source coding with decoder side information. The novelty claim must concern the finite-packet, mutable-state, deadline-constrained setting. [Functional Compression Through Graph Coloring](https://ieeexplore.ieee.org/document/5508627/)

**Kill the proposal if:**

- Optimized conventional multiple-description coding with the same certificate procedure comes within 1 percentage point of the proposed method.
- The improvement disappears after accounting for occupancy synchronization.
- Any certified answer differs from exact SQL execution.
- Gains require artificially uniform fresh parameters and disappear on adaptive workloads.

## 6. Public benchmark and verifiable metrics

**Primary benchmark:** [Nexmark](https://github.com/nexmark/nexmark), using its continuous auction, bid and person streams, with a newly implemented causal interactive query layer.

**External validation:** [BIRD-Interact](https://github.com/bird-bench/BIRD-Interact), using its interactive SQL environment and executable evaluation infrastructure. Restrict certification to query classes with proved soundness.

- **Independent statistical unit:** Independently generated stream and analyst session, with repeated channel seeds nested within it.
- **Strict oracle:** Exact execution against the identical database snapshot.
- **Primary metric:** Correct, on-time query-return probability.
- **Secondary metric:** Fraction of correct returns where the original query parameter remains unreconstructed.

The last metric directly identifies the proposed mechanism.

**Soundness boundary:** Begin with deterministic read-only queries, fixed snapshots and non-overflowing integer aggregates. Volatile functions, undocumented ordering, PRNG-dependent expressions and observable query-text logging require separate proofs or exact reconstruction.

---

# Proposal 2 — Causal Argument Reconstruction from Execution History

## 1. Scientific question and online causal contract

**Can an interactive agent communicate a newly generated API action by transmitting a small executable expression over previous API returns, while reproducing every argument and external side effect exactly?**

Consider a personal-assistant workflow.

1. The agent retrieves recent transactions.
2. It retrieves contacts.
3. The user provides a new filtering instruction.
4. The agent constructs a list of transactions and issues an API action.

A conventional compressed call might transmit an explicit vector of identifiers.

The proposed codec instead transmits a bounded expression such as

```text
PROJECT transaction_id
FROM return[7]
WHERE sender_id IN return[9].contact_ids
AND date >= supplied_cutoff
ORDER BY original_position
```

The receiver evaluates the expression over immutable cached copies of the earlier returns. The resulting argument vector is passed to the original API.

The newly supplied cutoff, exclusion list or selection criterion does not exist when earlier calls are transmitted.

### Operational contract

| Parameter | Specification |
|---|---|
| Sender | Agent with newly arriving user instructions and previous API returns |
| Receiver | Stateful application execution server |
| Forward budget | Four 12-byte packets, including 2-byte headers per packet, totaling **48 bytes** |
| Reverse budget | At most **8 KiB** per turn, including API returns and synchronization |
| Channel | Independent forward erasure, \(p=0.20\) |
| Deadline | 150 ms for delivery, reconstruction and dispatch |
| Wrong-action cost | 1,000 for an incorrect argument, duplicated operation or altered external effect |
| History | Last 16 mutually acknowledged immutable returns |

Real API execution latency is measured separately and identically for every codec.

### Proposed mechanism

Define a typed, bounded expression language over previous execution returns.

Its operators include projection, filtering, stable sorting, joining, concatenation, arithmetic and sparse corrections.

For newly generated argument \(x_t\), the encoder searches for

\[
e_t^*=\arg\min_e \ell(e)
\]

subject to

\[
\operatorname{Eval}(e,H_t)=x_t
\]

with exact typed equality, including order, multiplicity and null handling.

The sender verifies this equality before transmission. If synthesis fails, it falls back to the strongest literal representation.

The receiver performs no speculative external calls. It reconstructs arguments locally and dispatches the original operation exactly once.

## 2. Quantitative phenomenon and testable prediction

Consider a newly generated action containing 24 identifiers drawn from 128 previously returned objects.

Even when their identifiers are already fully dictionary-compressed, an arbitrary unordered subset has a combinatorial representation cost of approximately

\[
\log_2 {128\choose24}\approx86\text{ bits}.
\]

An ordered selection may require substantially more. A bitmask consumes 128 bits before operation metadata.

If the selection is generated by a compact predicate over previously returned attributes, a typed expression may encode the same arguments in fewer bytes.

The experiment should measure the distribution of these residual costs after strong history-aware compression.

With four packets containing ten payload bytes each, optimized per-turn MDS gives:

| Total encoded payload | Required surviving packets | Success probability at \(p=0.20\) |
|---|---:|---:|
| 1–10 bytes | 1 | 99.84% |
| 11–20 bytes | 2 | 97.28% |
| 21–30 bytes | 3 | 81.92% |
| 31–40 bytes | 4 | 40.96% |
| Above 40 bytes | Infeasible in one turn | 0% |

A representation change from 26 to 17 bytes therefore produces a **15.36-point conditional reliability improvement**, given the same channel and coding resources.

This is a packet-threshold calculation. Whether real applications cross those thresholds frequently enough is the central empirical question.

**Preregistered predictions:**

- At least 20% of eligible argument-bearing turns cross one or more FEC thresholds compared with the strongest adaptive literal codec.
- At least 5 percentage points of improvement in correct on-time API dispatch across all turns.
- At least 3 percentage points of improvement in complete, behaviorally exact episode success.

## 3. Competing explanations

**H1 — Reusable execution provenance.**  
Previously returned object attributes contain computational relationships that permit compact reconstruction of newly requested arguments.

**H2 — Ordinary source redundancy.**  
Repeated identifiers, contiguous ranges, predictable selections and reusable application templates explain the apparent gain. Adaptive dictionaries or generic compression can recover essentially all of it.

## 4. Decisive discriminating intervention

Construct paired histories with identical:

- Target typed arguments.
- Identifier frequencies and dictionary indices.
- Return sizes and data types.
- Call lengths and packet-erasure realizations.

In one history, the target selection follows a short predicate over prior object attributes.

In the other, permute the non-identifier attributes across objects, destroying that relationship while preserving the literal target argument.

For example, retain the same target transaction IDs but permute transaction categories among the cached records.

The expected H1 signature is

\[
\Delta_{\text{structured}}
\gg
\Delta_{\text{permuted}}.
\]

Apply three additional controls.

1. Give the adaptive dictionary baseline the same history and all positional references.
2. Give a conventional program-synthesis baseline the same expression operators and search budget.
3. Remove the proposed codec's access to execution provenance while preserving all raw cached bytes.

Use at most 256 candidate expressions and 20 ms of encoder search per turn for every competing method that performs search.

Charge cache indices, expression opcodes, constants, exception lists, synchronization and fallback indicators. An acknowledgment failure cannot silently advance the shared history.

## 5. Strongest baselines and explicit kill criterion

| Baseline | Proposed source of advantage |
|---|---|
| B0 — Initial dictionary | Newly generated selections depend on execution returns unavailable during initialization |
| B1 — Dynamic dictionary | Relational predicates can encode noncontiguous, cross-object selections more compactly than literal references |
| B2 — Delta-State | Sending an updated local database cannot substitute for the original external operation, notification, transaction or required return |
| B3 — Causal streaming FEC | Ordinary FEC still protects each representation. Shorter expressions leave more capacity for redundancy |
| B4 — Bitmap, combinatorial subset coding, grammar compression, template induction, remote batching and bounded program synthesis | The proposed provenance-aware search must outperform these under the same compute and wire budget |

Classical competitors must include established programming-by-example methods and remote execution techniques. [FlashFill++](https://www.microsoft.com/en-us/research/publication/flashfill-scaling-programming-by-example-by-cutting-to-the-chase/) and [Remote Batch Invocation](https://people.cs.vt.edu/tilevich/papers/ecoop09.pdf) are particularly relevant.

Run an additional two-turn-delay condition for independent pending actions, giving B3 access to the complete permitted transmission window and the same feedback.

**Kill the proposal if:**

- History-aware subset coding or bounded conventional synthesis matches the proposed codec within 2 percentage points.
- More than half the measured improvement disappears after cache maintenance and synchronization are charged.
- The gain requires access to future user instructions.
- The method changes any argument order, API error, duplicate effect or required return.
- Pure terminal-state tasks account for the entire improvement against Delta-State.

## 6. Public benchmark and verifiable metrics

**Primary benchmark:** [AppWorld](https://appworld.dev/appworld/task-explorer).

Its applications include multi-object workflows involving playlists, contacts, transactions, email and task-management data. Its [task-generator framework](https://github.com/StonyBrookNLP/appworld/blob/main/guides/developing_new_task_generators.md) supports executable validation and varying initial states.

**External validation:** [BFCL v3 multi-turn](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html), particularly its execution-dependent multi-step interactions.

Add an online user-instruction generator that introduces new filters, exceptions or choices after relevant tool returns. Report these modified workloads separately from the original benchmark.

- **Independent statistical unit:** Task-generator family, with user and environment realizations nested within family.
- **Strict oracle:** Exact typed API arguments, ordered return sequence, errors, external-effect ledger and future-relevant simulator state.
- **Primary metric:** Fraction of episodes completed with the exact observable execution trace.
- **Graded metrics:** Correct-prefix length, delivered actions per 1,000 forward bytes, synchronization overhead and expression synthesis latency.

**Soundness boundary:** Expressions operate only over immutable returned values. They cannot reissue a previous live API lookup, read updated records, invoke randomness or silently change iteration order.

---

# Proposal 3 — Execution-Directed Streaming Repair for Remote Program Builds

## 1. Scientific question and online causal contract

**Can a partially received executable program reveal which missing packets have the greatest immediate value, allowing the receiver to finish execution before a conventional causal streaming code completes reconstruction?**

Consider an interactive remote development environment.

A programmer or coding agent generates a fresh patch, receives compiler diagnostics, and produces the next edit. The remote server must return exact build and test results before a deadline.

Multiple revisions may be in flight. Each revision is generated from currently available diagnostics and local edits.

A conventional streaming codec attempts to recover missing patch bytes according to packet age, coding rank and deadline.

The proposed receiver starts a sandboxed build as soon as the relevant files are available. When execution encounters an unavailable input, it requests that specific missing portion through a bounded feedback message.

The resulting repair policy follows the actual execution dependency path.

### Operational contract

| Parameter | Specification |
|---|---|
| Sender | Interactive coding agent generating patches online |
| Receiver | Remote deterministic build and test worker |
| Forward budget | Four 256-byte packets per second, including 8-byte headers per packet |
| Reverse budget | Four 8-byte feedback messages plus a 512-byte diagnostic response per second |
| Channel | Independent forward packet erasure, \(p=0.15\) |
| Turn duration | 1 second |
| Deadline | **2 seconds per revision**, allowing one subsequent turn for repair |
| Compute | Two identical worker slots, maximum one executing worker per revision |
| Wrong-action cost | 1,000 for an incorrect published build or test response |

The experiment uses a constrained-link workload with incremental patches. Large revisions remain in the workload and count as deadline failures if they cannot be transmitted and processed within the allowed budget.

### Proposed mechanism

Maintain an immutable versioned filesystem for each transmitted revision.

A compact manifest describes modified files and their encoded extents. A sandboxed compiler can read a file once its required contents are known.

When it encounters an unresolved input, a virtual filesystem blocks the read and produces a repair request.

At every transmission opportunity, the sender chooses among:

- A newly arrived patch fragment.
- A directly demanded missing fragment.
- Innovative parity for an outstanding revision.
- A repair fragment shared by pending revisions, where exact byte identity permits reuse.

Use a priority score based on estimated reduction in deadline failure:

\[
a_t^*=\arg\max_{a\in\mathcal A_t}
\frac{
\mathbb E[\text{deadline misses avoided}\mid
a,\mathcal I_t]
}{
\ell(a)
}.
\]

The score is estimated from current execution stalls, observed dependencies, remaining service time and channel feedback.

## 2. Quantitative phenomenon and testable prediction

The proposed benefit arises when communication and useful computation can overlap.

Let

- \(T_f\) denote time until full patch recovery.
- \(T_s\) denote time until useful execution can begin.
- \(C_1\) denote useful computation possible before the final missing input arrives.
- \(C_2\) denote remaining computation.

Waiting for complete reconstruction costs

\[
T_{\text{wait}}=T_f+C_1+C_2.
\]

Execution with demand-directed repair can achieve

\[
T_{\text{overlap}}
=\max(T_s+C_1,T_f)+C_2.
\]

For example:

| Quantity | Value |
|---|---:|
| First usable inputs available | 0.50 s |
| Complete patch recovery | 1.25 s |
| Independently executable work | 0.90 s |
| Remaining work | 0.30 s |
| Deadline | 2.00 s |

Then

\[
T_{\text{wait}}=2.45\ \mathrm{s},
\]

while

\[
T_{\text{overlap}}=1.70\ \mathrm{s}.
\]

The example converts a deadline failure into a correct response with identical transmitted bytes.

A classical progressive build can also exploit overlap. The research question concerns the additional value of **online execution feedback beyond the strongest progressive baseline**.

**Preregistered predictions:**

- At least 5 percentage points of higher exact on-time build-and-test completion.
- At least 15% less execution time blocked on missing inputs.
- Less than 10% additional CPU work compared with the best progressive baseline.
- The largest gains should occur when dynamic dependencies are difficult to infer from patch syntax.

## 3. Competing explanations

**H1 — Execution reveals causal packet value.**  
Actual file accesses, dynamic imports and discovered build dependencies determine which repairs immediately unblock useful work.

**H2 — Ordinary pipelining and deadline scheduling.**  
Early compiler startup, static dependency ordering, selective retransmission and classical streaming redundancy explain the entire improvement.

## 4. Decisive discriminating intervention

Use a matched four-arm experiment.

| Arm | Transmission strategy | Execution strategy |
|---|---|---|
| A | Optimized sliding-window MDS | Start after complete reconstruction |
| B | Same MDS with progressive recovery | Start immediately when safe |
| C | Static dependency-aware UEP and selective repair | Same progressive execution |
| D | Live execution-demand feedback and adaptive repair | Same progressive execution |

The decisive comparison is **D versus C**.

Then conduct two interventions.

**Feedback permutation.** Preserve the number, size and transmission timing of feedback messages. Permute the requested missing-fragment identifiers among unresolved fragments of the same revision.

**Dependency manipulation.** Compare matched workloads having similar patch sizes and file counts but different predictability of runtime file-access dependencies.

If D's advantage comes from live execution information, it should shrink sharply under feedback permutation and increase when static dependency prediction becomes unreliable.

All arms receive identical:

- Worker capacity and cache snapshots.
- Manifest transmission costs.
- Maximum of 64 candidate scheduling actions per transmission opportunity.
- Two milliseconds of scheduling computation per opportunity.
- Version retention and rollback budgets.
- Feedback capacity, including ordinary ACK/NACK signaling.

## 5. Strongest baselines and explicit kill criterion

| Baseline | Proposed source of advantage |
|---|---|
| B0/B1 — Compressed syntax plus FEC | Identical patch representations can have very different execution stalls depending on repair order |
| B2 — Delta-State | File patches are already a direct state-delta representation. Exact compilation and test returns remain mandatory |
| B3 — Cross-turn causal MDS | Recovering every byte by its nominal deadline may leave insufficient computation time |
| B4 — Progressive builds, static critical-path scheduling, selective-repeat ARQ, prior-trace prediction and feedback-aware FEC | Live execution must identify useful repairs that these methods cannot predict accurately |

For the Delta-State comparison, give every method the choice of compressed source delta, file delta or appropriate previously acknowledged revision reference. This prevents the experiment from attributing superior patch compression to execution-directed scheduling.

Dynamic build dependencies and dependency-aware scheduling are established concepts. The contribution must come from their interaction with constrained causal erasure repair. [Build Systems à la Carte](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/03/build-systems.pdf)

**Kill the proposal if:**

- D improves over C by less than 2 percentage points after accounting for computation and feedback.
- Permuting demand feedback leaves performance unchanged.
- Static dependency ordering reproduces at least 90% of the improvement.
- The apparent gain requires additional cores, speculative candidate executions or hidden cache capacity.
- Any published diagnostic or test result differs from clean execution of the intended revision.

## 6. Public benchmark and verifiable metrics

**Primary benchmark:** [Defects4J](https://github.com/rjust/defects4j), using its reproducible Java projects, compilation commands and executable tests.

**External validation:** [SWE-bench Verified](https://github.com/SWE-bench/SWE-bench/blob/main/docs/reference/harness.md), using isolated repository environments and its patch-and-test harness.

Neither benchmark inherently provides the required causal channel experiment. Build an interactive patch-generation layer in which a fixed coding agent observes only diagnostics already delivered and generates each next revision online.

- **Independent statistical unit:** Repository issue or bug, with inference clustered by repository.
- **Strict oracle:** Exact intended source tree, compiler exit status, specified diagnostic sequence and individual test outcomes.
- **Primary metric:** Fraction of revisions returning exact results before their two-second deadlines.
- **Graded metrics:** Time blocked on unavailable inputs, useful work before complete recovery, repair bytes, wasted CPU time and queue backlog.

**Soundness boundary:** Unknown file contents must block reads. They cannot be replaced by guessed bytes or silently inherited stale inputs. Directory listings, file existence checks and deletion information require correct manifest handling. Speculative work remains isolated until its inputs are validated. Non-hermetic or nondeterministic workloads require a controlled execution environment or exclusion under a preregistered rule.

---

# Cross-proposal evaluation and falsification

## Why the three proposals are genuinely distinct

| Property | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Information exploited | Receiver-private current state | Mutually acknowledged past returns | Receiver's ongoing computation |
| Communication objective | Exact return | Exact action arguments | Exact result before deadline |
| Must recover all source bits? | No | Yes, at the argument level | Yes, for the required revision |
| Main gain | Safe uncertainty elimination | Online executable representation | Repair scheduling and computation overlap |
| Essential intervention | Change database occupancy | Destroy relational provenance | Permute live repair feedback |
| Strongest rival | Functional multiple-description coding | Adaptive grammar and program synthesis | Progressive feedback-aware streaming FEC |

## Statistical protocol

For all proposals:

1. Freeze codecs, hyperparameters, channel regimes and eligible workload definitions before evaluating held-out tasks.
2. Use paired environment seeds and packet-erasure realizations across methods.
3. Generate the next request causally from the observations actually available in each experimental arm.
4. Measure both closed-loop episode outcomes and matched reference-prefix outcomes to distinguish communication failures from subsequent trajectory divergence.
5. Use hierarchical paired bootstrap confidence intervals over independent workload units. Individual turns and repeated channel seeds do not constitute independent samples.
6. Compare against the best classical baseline selected on validation data, with all evaluated competitors reported.
7. Report the full reliability–byte–latency frontier and the incorrect-action count.

A zero observed error count is insufficient to establish universal soundness. Combine executable differential testing with proofs of the restricted decoding and execution rules.

## Final panel recommendation

| Priority | Proposal | Assessment |
|---|---|---|
| **Advance first** | Execution-Certified Partial Decoding | Cleanest analytical separation and most decisive causal intervention |
| **Advance second** | Causal Argument Reconstruction | Strongest application relevance, with significant prior-art risk from conventional synthesis |
| **Advance conditionally** | Execution-Directed Streaming Repair | Strongest genuine multi-turn delay experiment, with substantial systems-engineering requirements |

**Proposal 1 is my preferred Layer 1 candidate.** Its critical observable is especially compelling. The receiver can produce a provably correct current-turn execution result while remaining unable to reconstruct the original request. That phenomenon offers a concrete scientific distinction from ordinary lossless syntax transmission, subject to surviving the optimized functional-compression baseline.