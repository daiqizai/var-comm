# Round 17 · Panel B — Independent Divergence

I propose three problems centered on different scientific questions about **what an encoder should communicate when the receiver is an executable machine**.

| Proposal | Scientific object | AI decision | Central uncertainty |
|---|---|---|---|
| **B1. Counterfactual executable compression** | Equivalence of programs across possible receiver states | Which intermediate computations can be replaced by their results | Unknown database changes |
| **B2. Feedback-conditioned functional index coding** | Compatibility between different receivers’ information requirements | Which spatial objects should share coded packets | Private visibility and cache state |
| **B3. Predictive placement of executable dependencies** | Complementarity between reusable computational inputs | Which dependencies should occupy spare channel capacity | Future requests that do not yet exist |

My strongest recommendation is **B1**, followed by B2. B3 has an unusually clean causal intervention, although its practical advantage faces a particularly strong incremental-compression baseline.

These are first-principles research proposals. I have not inspected external workspace files, searched the literature, downloaded datasets, or run experiments. The budget estimates and preregistered thresholds below are proposed experimental designs, with no claim of measured performance or established novelty.

---

# Common experimental constitution

All three proposals should operate under the following rules.

## Causal communication contract

At turn \(t\):

1. A fresh user decision creates a structured request \(X_t\).
2. The sender observes \(X_t\), its local application state, and previously received feedback.
3. The receiver observes its own potentially stale application state.
4. Communication occurs over three transmission phases with a fixed deadline \(D\).
5. The receiver either executes successfully or explicitly abstains.
6. Only after this deadline does the next user decision occur.

Previously observed data may be cached. Future requests, execution traces and future user choices are inaccessible.

A missed request cannot be silently executed after its deadline.

## Exact wire accounting

Use a packet-erasure channel with fixed-size packets. Both ordinary independent erasures and correlated burst erasures should be tested.

| Field | Bits per forward packet |
|---|---:|
| Turn identifier | 16 |
| Packet index | 8 |
| Packet type | 8 |
| Reference-state identifier | 16 |
| Used payload length | 16 |
| CRC-32 | 32 |
| Payload, including padding | \(8P\) |
| **Total** | **\(96+8P\)** |

Each phase permits one paid, reliable feedback bit. Two bits may influence transmission decisions, and the final bit reports execution status.

Thus, for \(n\) forward packets per turn,

\[
B_{\mathrm{turn}}=n(96+8P)+3.
\]

The reliable feedback assumption deliberately gives ARQ a favorable operating condition.

Every variable-length application record carries an additional 8-bit type and 16-bit length **inside** the payload. The following must also fit inside the paid wire budget:

- Dictionaries, custom codebooks and learned decoder parameters.
- References, cache identifiers and state versions.
- Coding matrices or their reproducible generation parameters.
- Literal escapes, detection information and recovery instructions.
- Headers required by compression libraries.
- Any transmitted initialization or resynchronization information.

Baseline application software and originally installed application data are common infrastructure. Experimental communication-specific dictionaries do not receive this exemption.

For DEV, use sender-side learned policies and deterministic receivers wherever possible. This eliminates a substantial source of uncharged model-sharing advantages.

## Behavioral correctness

Define the reference execution on the receiver's actual state as

\[
\mathcal T_t^*=\operatorname{Exec}(X_t,S_t^R).
\]

The observable execution trace contains all required intermediate returns, exceptions, ordered side effects, and final observable state.

A successful delivery requires

\[
\widehat{\mathcal T}_t=\mathcal T_t^*,
\qquad
\tau_t\le D.
\]

An abstention is a deadline failure. An incorrect commit is a separate, fatal safety failure.

Report:

- **Exact deadline success rate**
- Added intermediate errors
- Incorrect or duplicated side effects
- Incorrect required return values
- Complete-session success rate
- Total transmitted bits, including failed attempts
- Recovery cost following synchronization loss

No terminal-state similarity metric receives execution credit.

Each proposal must beat the best eligible baseline at the same wire budget, deadline and channel realization.

---

# B1. Counterfactual executable compression

## Can a neural encoder replace expensive computation with short executable constants while remaining correct on a database it cannot fully observe?

**Priority — Highest**

### 1. Intuition and three-minute scientific question

Imagine an AI assistant issuing queries against a remote operational database.

The sender has a slightly outdated replica. It knows the current user request, including the SQL program and its intended return contract. The receiver owns the authoritative database.

Consider a query containing:

```sql
SELECT customer_id, SUM(amount)
FROM sales
WHERE product_id IN (
    SELECT product_id
    FROM products
    JOIN suppliers USING (supplier_id)
    WHERE suppliers.region = 'West'
)
GROUP BY customer_id
ORDER BY customer_id;
```

Suppose the sender discovers that the nested computation currently produces three product identifiers.

It could transmit a shorter executable query:

```sql
SELECT customer_id, SUM(amount)
FROM sales
WHERE product_id IN (17,42,83)
GROUP BY customer_id
ORDER BY customer_id;
```

This may remain correct even when thousands of sales records have changed. A single supplier update, however, could invalidate it.

Sending the complete query preserves execution under database changes. Sending the complete answer is extremely compact when the answer is small and stable. Between these possibilities lies a combinatorial family of partially evaluated programs.

**Scientific question**

> Can an AI encoder discover low-rate executable representations that eliminate stable computations while retaining precisely the computations sensitive to unknown receiver-state changes?

The interesting representation is a structured partition of a computational dependency graph.

A scalar measure of database similarity cannot specify which joins, predicates, aggregates and correlated subqueries may safely be eliminated.

### 2. Exact executable and wire contract

**Backend:** SQLite.

**Public data:** Spider databases and executable SQL queries.

Use a DEV subset containing read-only, deterministic SQL with joins, aggregation or nested subqueries. Exclude undefined ordering, nondeterministic functions and platform-dependent numerical operations.

#### Online interaction

A session starts with a database and a valid query from the benchmark.

After each completed turn, a fresh simulated user decision performs one of several actions:

- Select a particular returned entity.
- Introduce an additional predicate.
- Request aggregation over a selected subset.
- Change grouping or ordering.
- Explore an adjacent relational dependency.

The choice is sampled only after the preceding deadline. Sender-side choices may use the sender's local execution results.

The remote application consumes the authoritative returned relation locally. No answer channel is assumed. If the sender requires an authoritative result, its serialized return must also be charged.

#### Controlled state uncertainty

Let \(S_0\) be the common database snapshot.

For each database, generate eight legal, data-dependent update transactions using actual schema relationships. Include:

- Predicate membership changes.
- Join-key changes respecting integrity constraints.
- Aggregate-contributing value changes.
- Insertions or deletions affecting relevant relationships.

The receiver privately activates up to two updates.

The admissible state set is therefore

\[
|\mathcal U|=1+8+\binom82=37.
\]

Define the drift parameter \(\delta\) through the probability of changing the active transaction set between successive turns.

Test \(\delta\in\{0,0.05,0.10,0.25\}\), with persistent changes between updates.

The encoder knows the update family, but does not observe which updates are active.

#### Proposed encoder

Generate candidate residual programs by replacing selected intermediate SQL expressions with typed literal relations.

The encoder learns to rank candidate cuts using:

- Predicted compressed wire length.
- Intermediate relation cardinalities.
- Join dependency structure.
- Estimated sensitivity to database changes.
- Available channel capacity.

For DEV, an inexpensive learned ranker or beam search is sufficient.

A candidate \(Q'\) is accepted only when execution establishes

\[
\forall S\in\mathcal U:
\quad
\operatorname{Exec}(Q',S)
=
\operatorname{Exec}(Q,S).
\]

This provides exact correctness over the declared finite uncertainty set. It provides no guarantee for arbitrary unseen database changes.

Outside that set, require a receiver-side state-validity guard and a paid fallback to the original query, or abstention.

#### Wire

Use \(n=5\), \(P=48\) bytes, with phases \(2+2+1\).

\[
B_{\mathrm{turn}}=5(96+384)+3
=\boxed{2403\text{ bits}}.
\]

The executable alternatives are:

1. Compressed original SQL.
2. Compressed complete typed result.
3. Compressed residual SQL with inline typed relations.
4. Incremental patch against an acknowledged prior representation.

All identifiers, literals, mode flags and reference information are charged.

#### Execution metric

Compare ordered rows, exact SQLite value types, multiplicities, NULLs, required intermediate API returns and exception behavior.

The receiver executes in a read-only transaction. Any unintended database mutation is fatal.

The independent evaluation unit is a **database**, with multiple causally generated sessions nested inside it.

### 3. Two competing explanations

**H1 — Stable computational structure creates an additional compressible resource.**

A substantial fraction of complicated queries contains high-description-cost subcomputations whose outputs remain invariant across relevant receiver-state changes.

The best communication object is frequently an interior residual program.

**H2 — Ordinary syntax and answer compression explain the apparent gain.**

Shared-schema encoding, canonical SQL, cached prepared statements, result differences and ordinary query optimization already capture almost all useful redundancy.

Interior substitutions add literal overhead and become unreliable under even modest state drift.

### 4. Decisive single-variable intervention

Toggle just one encoder capability:

\[
\mathcal C_0=\{\text{original program},\text{complete result}\}
\]

versus

\[
\mathcal C_1=\mathcal C_0
\cup\{\text{interior residual programs}\}.
\]

Both arms receive identical:

- State uncertainty sets.
- Query optimizer and syntax compressor.
- Counterfactual verification budget.
- Channel realizations.
- ARQ/FEC opportunities.
- Deadlines and wire capacity.

Record how often an interior program is the **only** representation that fits and executes correctly.

That directly measures the value of partial executable representation.

### 5. Deadliest baselines and KILL criteria

| Baseline | Why it is dangerous |
|---|---|
| Shared-schema SQL tokenization + syntax CRC | Removes repeated schema names and syntax overhead |
| Canonical SQL + prepared-statement references | Captures repeated user refinements |
| Delta-State over acknowledged ASTs and result relations | Exploits strong temporal locality |
| Complete typed answer compression | Dominates when answers are small |
| Static relational partial evaluation | Could eliminate the need for learned decisions |
| Paid one-bit ARQ | Repairs ordinary packet loss cheaply |
| Causal sliding-window GF(256) FEC | Protects compact syntax across burst losses |
| Minimum-cost envelope of all safe baseline modes | Prevents gains from weak mode selection |

**Cheapest falsifying counterexample**

Construct a query where one database edit changes membership of an intermediate relation, while a second edit changes the associated aggregate.

A residual program can agree under the original database and every single-edit state, yet fail under the two-edit combination.

This immediately tests whether apparent robustness is merely insufficient counterfactual coverage.

**Preregistered KILL**

Terminate the direction if any of these holds:

- A single incorrect committed execution occurs within the declared uncertainty set.
- Interior representations win on fewer than 10% of eligible DEV turns.
- The exact deadline-success improvement is below 3 percentage points against the strongest baseline at \(\delta=0.10\).
- A deterministic relational optimizer obtains at least 95% of the learned encoder's gain.
- The advantage disappears on held-out database domains or becomes negative at \(\delta=0.25\).

### 6. Feasibility and budget

Suggested DEV screen:

| Component | Scale |
|---|---:|
| Databases | 8 |
| Turns per database | 8 |
| Candidate programs per turn | 6 |
| Counterfactual states | 37 |
| Candidate executions | 14,208 |

With small databases, indexed queries and cached reference results, a mean candidate execution time of 25 ms implies approximately 5.9 CPU-min of execution.

Reserve another 5–7 CPU-min for parsing, candidate generation and channel simulation.

**Estimated DEV budget: 11–13 CPU-min, zero GPU.**

Cap expensive queries and record exclusions before comparing methods.

**Main research risk:** The finite uncertainty model could make robustness artificially easy. A subsequent experiment must introduce previously unseen update families, including correlated edits, and measure fallback cost.

---

# B2. Feedback-conditioned functional index coding

## Can one feedback bit identify which high-dimensional objects should be mixed into the same packet?

**Priority — Second**

### 1. Intuition and three-minute scientific question

Consider a remote visual annotation application.

The sender maintains a large editable scene containing overlapping object masks. The receiver is inspecting a small viewport and has cached some objects from previous successful interactions.

The sender knows the current scene, but cannot directly observe:

- The current private viewport.
- Which previously delivered tiles remain cached.
- Which cached tiles have been evicted.

The receiver needs an exact rendered viewport and the exact object identities associated with every visible pixel.

Suppose different possible receiver states require different objects:

| Receiver state | Required object | Already cached |
|---|---|---|
| 1 | A | B |
| 2 | B | A |
| 3 | C | D |
| 4 | D | C |

A paid feedback bit can distinguish the first two states from the last two.

The sender can then transmit either

\[
A\oplus B
\]

or

\[
C\oplus D.
\]

Every receiver recovers its requested object from one object-sized transmission.

The feedback bit alone cannot identify the requested object among four possibilities. Coding exploits the structure of the remaining uncertainty.

**Scientific question**

> Can a learned encoder discover feedback partitions and object mixtures that exploit the joint geometry of visibility, receiver-side information and channel loss?

The central challenge is identifying which demands can be simultaneously satisfied by the same coded transmissions.

### 2. Exact executable and wire contract

**Public data:** COCO instance segmentation images and masks.

**Backend:** Deterministic instance-mask compositor using NumPy/OpenCV, with a local hit-testing API.

Construct a \(256\times256\) visual canvas divided into \(4\times4\) tiles. Each pixel stores its visible instance identifier.

Use real overlapping instance masks. Limit DEV scenes to at most 254 visible instances, reserving background and exceptional identifiers.

#### Online interaction

At each turn:

1. A fresh sender-side edit changes an instance's location, visibility, clipping region or layer ordering.
2. A fresh receiver-side action selects a private \(2\times2\) tile viewport.
3. The receiver retains tiles from its preceding successful viewport, subject to eviction.
4. The sender computes the current authoritative tile values.
5. The sender and receiver communicate under the common three-phase deadline.

Neither future edits nor future viewport movements are available.

#### Required execution

The receiver must return locally:

- Exact visible-instance identifiers for every viewport pixel.
- Exact object hit-testing results at requested points.
- Exact visible-pixel counts for every instance.
- The required ordered results of any batched inspection calls.

The new viewport is committed atomically. Incorrect temporary rendering counts as an intermediate execution error.

#### State drift

The receiver independently evicts previously cached tiles with probability \(\delta\).

An unchanged tile may be reused only with a valid acknowledged reference. The sender explicitly communicates a 16-bit unchanged-tile bitmap.

Test independent and spatially correlated eviction.

#### Proposed coding decision

Let \(X\) contain the 16 current tile representations.

For receiver state \(s\), let:

- \(K_s\) denote the valid cached tiles.
- \(D_s\) denote the demanded tiles.
- \(M_0,M_1\) denote two candidate coding matrices.

The sender selects the two matrices, and the receiver sends a single bit indicating which offer is preferable given its private information.

The receiver can recover a demanded tile \(i\) when

\[
e_i\in \operatorname{rowspan}
\begin{bmatrix}
M_b\\
I_{K_s}
\end{bmatrix}.
\]

This is an executable and verifiable decoding condition.

A learned sender can predict likely demand/cache configurations and search over sparse mixtures. The receiver only performs deterministic linear algebra.

#### Wire

Use \(n=9\), \(P=256\) bytes, phases \(1+6+2\).

\[
B_{\mathrm{turn}}
=9(96+2048)+3
=\boxed{19,299\text{ bits}}.
\]

The first packet contains the offer.

| Offer field | Bits |
|---|---:|
| Unchanged bitmap | 16 |
| Sixteen compressed tile lengths | 256 |
| Number of rows in each matrix | 16 |
| Two binary matrices, at most 16 rows each | Up to 512 |
| Application record header | 24 |
| **Maximum** | **824** |

Tile payloads are compressed independently and zero-padded to the required mixture length. Padding is charged.

The first feedback bit selects the offer. The second supports repair. The third acknowledges execution.

If the offer packet is erased, the receiver sends the predefined default bit. Any missing decoding information must be repeated using the remaining paid packets.

No free matrix knowledge is assumed.

The independent unit is an **image**, with multiple online interaction sessions nested inside it.

### 3. Two competing explanations

**H1 — Functional compatibility creates coding opportunities beyond conventional erasure repair.**

Different receiver states can recover different required objects from the same transmitted equations. This permits a better use of the feedback bit and forward capacity.

**H2 — The entire benefit comes from ordinary viewport selection and caching.**

A good viewport predictor, conditional native-tile transmission, incremental rendering and conventional erasure coding obtain essentially the same performance.

The costs of coding descriptions, unequal tile lengths and stale cache information eliminate any residual advantage.

### 4. Decisive single-variable intervention

Keep the receiver-state distribution, candidate feedback partitions and transmission budget fixed.

Toggle one constraint on the coding matrix:

\[
\|M_{j,:}\|_0=1
\]

versus

\[
1\leq\|M_{j,:}\|_0\leq4.
\]

The first arm transmits individual native objects.

The second permits sparse object mixtures.

Both retain identical predictor inputs, offer capacity, recovery opportunities, conventional channel FEC and executable backend.

Unused descriptor capacity remains charged.

A separate diagnostic can replace the learned feedback partition with a conventional ACK/NACK partition to determine where any gain originates.

### 5. Deadliest baselines and KILL criteria

| Baseline | Required implementation |
|---|---|
| Shared-state rendering syntax + CRC | Object commands, layer updates and acknowledged references |
| Delta-State | Exact changed pixels, changed tiles and compressed viewport differences |
| Conditional native transmission | Optimal union of demanded tiles within each feedback partition |
| Paid one-bit ARQ | Missing-packet repair using causal feedback |
| Sliding-window GF(256) FEC | Systematic causal protection of native and delta packets |
| Conditional MDS coding | Conventional erasure coding over feedback-selected subsets |
| Greedy clique-cover index coding | Strong deterministic competitor to a learned mixing policy |
| Exact small-instance search | Measures whether a meaningful coding opportunity exists at all |

**Cheapest falsifying counterexample**

Give every possible receiver the same demand set while varying only its missing cached objects.

Suppose the receiver needs all \(m\) objects and knows exactly \(m-r\) of them.

An appropriate MDS construction can recover the missing data in \(r\) object-sized symbols.

The proposed functional coding approach has no intrinsic advantage in this case. Any measured gain in that control suggests an unfair baseline or accounting error.

The contrasting positive control uses several reciprocal demand/cache pairs. Test whether the advantage survives realistic object sizes and paid descriptions.

**Preregistered KILL**

Terminate if:

- The matrix approach produces any incorrectly committed pixel, object identifier or required API return.
- Its advantage over feedback-conditioned conventional MDS and Delta-State is below 3 percentage points at \(\delta=0.10\).
- More than 75% of the apparent gain disappears after charging offer descriptions and unequal-length padding.
- A deterministic clique-cover algorithm captures at least 95% of the learned policy's gain.
- Performance becomes worse than ordinary conditional native transmission at moderate correlated eviction.

**OOD evaluation**

Train or tune on COCO scenes containing common foreground objects.

Evaluate on held-out categories and a separate public segmentation corpus such as Pascal VOC, using its native masks and the same rendering contract.

Also shift the interaction distribution from local panning to abrupt viewport changes.

### 6. Feasibility and budget

DEV screen:

- 48 images.
- 10 online edits per image.
- Nine possible viewport positions.
- Up to 16 source tiles.
- Approximately 32–64 candidate matrix pairs per turn.
- Bitset-based rank and recoverability checks.
- Cached compression lengths across channel repetitions.

| Component | Estimated CPU-min |
|---|---:|
| Mask decoding and rasterization | 2 |
| Tile compression and cache construction | 2 |
| Sparse coding search | 5 |
| Baseline replay and exact checks | 3 |
| **Total** | **12** |

GPU training is unnecessary for the initial falsification.

**Main research risk:** This could converge into a classical index-coding optimization with limited need for AI. The learned policy must generalize across spatial layouts and receiver-state distributions better than strong deterministic search under an equal decision-time budget.

---

# B3. Predictive placement of executable dependencies

## Should spare channel capacity carry information that is individually unlikely to be useful but computationally valuable in combination?

**Priority — Third**

### 1. Intuition and three-minute scientific question

A graph analytics assistant repeatedly asks questions about relationships between groups of entities.

The graph is held at the sender. The receiver executes inspection and visualization tools locally.

A typical operation is:

```python
common_neighbors_batch([
    (a, b),
    (c, d),
    (a, d)
])
```

The receiver can obtain the exact result in two ways:

- Receive the current answer.
- Receive reusable adjacency information and execute the query locally.

Suppose the current request has already been delivered, with sufficient remaining channel capacity to cache two adjacency rows.

Four possible rows have identical marginal probabilities of future use.

The future request is equally likely to involve:

\[
(a,b)\quad\text{or}\quad(c,d).
\]

Caching \(a,b\) enables complete local execution with probability \(1/2\).

Caching \(a,c\) enables complete local execution with probability zero.

Both choices have identical individual-object popularity.

**Scientific question**

> Can a causal AI encoder improve future exact execution by learning which computational dependencies will become valuable together, while accounting for current packet loss, future uncertainty and cache drift?

The important structure is a dynamically evolving hypergraph of future executable dependencies.

The next request has not been generated. The encoder may transmit only information already present in the current application state.

### 2. Exact executable and wire contract

**Public data:** SNAP ego-Facebook and collaboration graph datasets, with a separate cross-domain graph such as Wiki-Vote.

**Backend:** NetworkX or an equivalent deterministic integer-graph implementation.

Use a private graph stored at the sender. The receiver initially has no adjacency information.

Node identifiers may use a fixed 32-bit application namespace. Adjacency data, identifier remappings and learned protocol-specific dictionaries require transmission.

#### Online interaction

At turn \(t\), a user selects a fresh structured batch containing 4–12 entity pairs, potentially sharing nodes.

The API executes, in the specified order:

1. Retrieve common-neighbor sets.
2. Produce exact sorted identifiers for each set.
3. Return per-pair counts.
4. Produce a deterministic ranking of candidate related entities.
5. Update the receiver's visible exploration graph.

The next request is generated only after completion, using fresh choices among currently available entities, neighboring communities and occasional unrelated jumps.

The simulated user can use the sender's local graph. The receiver consumes the remote results locally.

Introduce fresh graph mutations between turns to invalidate some cached dependencies.

#### Proposed encoder

Let \(C_t\) denote acknowledged cached rows and \(A_t\) denote candidate rows available for transmission.

Choose a subset \(F_t\subseteq A_t\) for speculative placement using remaining capacity.

A suitable objective is

\[
\max_{F_t}
\mathbb E\left[
L(Q_{t+1},C_t)
-
L(Q_{t+1},C_t\cup F_t)
\mid H_t
\right],
\]

subject to current-turn delivery reliability and exact wire cost.

Here \(L(Q,C)\) is the minimum paid communication required to execute query \(Q\) given valid cache \(C\).

For a pair \((u,v)\), complete local execution requires both adjacency rows.

The benefit therefore contains terms resembling

\[
\mathbf 1[u\in C_t\cup F_t]
\mathbf 1[v\in C_t\cup F_t].
\]

This produces computational complementarity. A row's value depends on other chosen rows.

A small graph encoder or structured predictor estimates joint future requests from observed history. A constrained search selects dependencies and decides how much spare capacity should instead protect the current request.

#### Wire

Use \(n=10\), \(P=128\) bytes, phases \(2+6+2\).

\[
B_{\mathrm{turn}}
=10(96+1024)+3
=\boxed{11,203\text{ bits}}.
\]

Representative application records:

| Record | Paid information |
|---|---|
| Query | Pair count, ordered 32-bit identifiers, operation flags |
| Answer | Ordered typed result lists, corresponding lengths and values |
| Cached row | 32-bit node ID, 16-bit version, compressed adjacency list |
| Reference | Node ID and expected version |
| Mutation | Endpoints, operation type and version update |
| Cache installation | Row payload and application record header |

All candidate representations receive the same compression choices, including sorted gap encoding, bitmap encoding and general-purpose compression.

A speculative row becomes available only after successful installation. Incomplete rows confer no cache credit.

#### Synchronization drift

Two distinct mechanisms apply:

1. Authoritative graph updates invalidate cached graph values.
2. The receiver privately evicts cached rows with probability \(\delta\).

The receiver validates every expected version before local execution.

If a required row is missing, the receiver can request recovery through the paid feedback channel. Otherwise, it must abstain.

No stale row may influence a committed result.

The independent unit is a **graph or disjoint graph partition**, with separate exploration sessions nested inside it.

### 3. Two competing explanations

**H1 — Computational complementarity is the missing predictive signal.**

Predicting which dependencies are requested together permits substantially better placement than independently predicting which objects are popular.

The improvement persists after accounting for prefetch bytes, state invalidation and lost protection opportunities.

**H2 — Ordinary temporal locality explains all useful predictive structure.**

Degree-aware caching, recency, frequency, result differences and repeated-query compression already capture the relevant regularity.

Joint prediction wastes capacity because graph rows are expensive and future requests are uncertain.

### 4. Decisive single-variable intervention

This proposal has the cleanest causal identification experiment.

Train or construct a predictive distribution over future structured requests.

Compare:

- **Joint arm:** retain the predicted co-request structure.
- **Marginal-preserving arm:** randomly rewire the predicted pairings while preserving each node's predicted request frequency and batch size.

For example,

\[
\{(a,b),(c,d)\}
\longrightarrow
\{(a,c),(b,d)\}.
\]

Keep identical:

- Object popularity estimates.
- Current graph.
- Available cache capacity.
- Channel history.
- Spare transmission capacity.
- Object lengths and serialization.
- Actual future requests.
- Placement optimizer.
- Execution backend and deadlines.

Only the predicted dependence structure changes.

Any persistent difference establishes that predictive value exists beyond marginal popularity.

An oracle using the true future request may be reported solely as an unattainable diagnostic upper bound.

### 5. Deadliest baselines and KILL criteria

| Baseline | Why it is dangerous |
|---|---|
| Shared-state API syntax + CRC | Requests themselves may already be tiny |
| Delta-State over result sets and visualization state | Consecutive graph explorations often overlap heavily |
| Exact answer-only transmission | Common-neighbor answers may be cheaper than adjacency rows |
| Just-in-time dependency transfer | Avoids speculative waste |
| LRU/LFU and size-aware caching | Exploits ordinary locality |
| Degree- and community-aware prefetch | Exploits graph topology without learned joint prediction |
| Predicted complete-answer prefetch | Directly anticipates likely query results |
| Paid ARQ and causal GF(256) FEC | Spare capacity may be better spent protecting current execution |
| Joint optimization over all conventional modes | Prevents gains from poor baseline scheduling |

**Cheapest falsifying counterexample**

Use a sparse graph regime where pairwise intersections almost always contain zero or one node.

The complete answer may cost only a few bytes, while the adjacency rows require hundreds of bytes.

Even an excellent joint predictor may be unable to amortize the installation cost.

Measure the break-even reuse count

\[
N_{\mathrm{break}}
=
\left\lceil
\frac{L_{\mathrm{install}}}
{\mathbb E[L_{\mathrm{answer}}-L_{\mathrm{reference}}]}
\right\rceil
\]

whenever the denominator is positive.

Compare this with the expected valid lifetime of a cached dependency.

If the dependency expires before reaching its break-even reuse count, predictive placement has no economic justification in that regime.

**Preregistered KILL**

Terminate if:

- A stale dependency produces any incorrect committed result or visualization update.
- The joint predictor improves exact deadline success by fewer than 3 percentage points over the marginal-preserving intervention.
- The strongest answer/delta/repair baseline matches or exceeds the proposed system.
- At \(\delta=0.10\), a majority of speculative bytes expire without contributing to an exact execution.
- The gain disappears when moving from social to collaboration or directed-network domains.

### 6. Feasibility and budget

DEV screen:

- Three public graph datasets or small induced partitions.
- Twelve independently initialized exploration sessions per domain.
- Twenty causally generated turns per session.
- Approximately 720 total turns.
- At most 32 candidate rows per speculative placement.
- Cached adjacency serialization and bitset intersections.

| Component | Estimated CPU-min |
|---|---:|
| Graph preparation | 2 |
| Exact API execution | 2 |
| Joint and marginal placement | 4 |
| Channel replay and competing baselines | 4 |
| **Total** | **12** |

A small empirical co-occurrence estimator is sufficient for screening. A neural graph predictor becomes worthwhile only if the marginal-preserving intervention exposes meaningful headroom.

**Main research risk:** The objective could collapse into conventional predictive caching. The scientific contribution depends on demonstrating a measurable interaction between computational complementarity, causal channel allocation and exact executable delivery.

---

# Cross-proposal evaluation and adversarial controls

## Conventional communication baselines

For all three directions, implement at least the following common channel stack.

| Stack | Source representation | Channel mechanism |
|---|---|---|
| S0 | Canonical serialization | CRC |
| S1 | Shared-state compressed syntax | CRC + paid ARQ |
| S2 | Incremental state differences | CRC + paid ARQ |
| S3 | Best causal conventional representation | Systematic sliding-window GF(256) FEC |
| S4 | Best causal conventional representation | Adaptive ARQ/FEC |
| S5 | Proposed semantic representation | Same adaptive ARQ/FEC |

FEC must use only source symbols already available at transmission time.

Use a bounded causal window, for example the last eight eligible source symbols. Systematic packets and repair packets both consume ordinary paid slots.

A recovered expired request may contribute to a valid cache only when this is explicitly permitted by the application protocol. It cannot recover lost deadline-success credit.

The critical comparison is **S5 versus S4**.

## Robustness matrix

| Axis | DEV conditions |
|---|---|
| Independent packet erasure | 0%, 5%, 15% |
| Burst loss | Matched average loss with contiguous erased packets |
| State drift \(\delta\) | 0, 0.05, 0.10, 0.25 |
| Channel capacity | Three preregistered operating points |
| Domain | In-domain and genuinely held-out domain |
| Interaction policy | Familiar and shifted user behavior |
| Cache initialization | Cold start and continued sessions |

Use common random numbers for paired comparisons.

Calibrate packet payload sizes on disjoint warm-up examples if necessary to avoid universal saturation or failure. Freeze the sizes before evaluating the interventions.

Report uncertainty using independent database, image or graph-level units. Individual turns within a session are correlated observations.

## High-dimensionality audit

| Requirement | B1 | B2 | B3 |
|---|---|---|---|
| Multivariate structured source | Relational program DAG | Spatial visibility and cache graph | Overlapping computational hyperedges |
| Joint decision | Subprogram cut | Feedback partition and coding matrix | Dependency subset |
| Failure of marginal ranking | Interacting update sensitivities | Reciprocal side information | Complementary dependencies |
| Fresh future input | Interactive query refinement | Scene edit and private viewport | Graph exploration request |
| Exact execution backend | SQLite | Raster compositor and hit testing | Graph query execution |
| Principal drift failure | Invalid specialization | Missing side information | Expired dependencies |

The relevant high-dimensional claim is that simple independent scalar scoring or one-dimensional ordered decisions lose essential interaction information. This is testable through the proposed interventions. A universal mathematical impossibility claim about scalar encodings would require additional assumptions.

---

# Final recommendation

| Criterion | B1 | B2 | B3 |
|---|---|---|---|
| Scientific distinctiveness | Very high | High | Medium–high |
| Fit to source-side AI strengths | Very high | High | Very high |
| Exact behavioral verification | Strong | Strong | Strong |
| Clean causal identification | Strong | Strong | Very strong |
| Risk of conventional baseline collapse | Medium–high | High | Very high |
| Cheap initial falsification | Excellent | Excellent | Excellent |
| Potential PhD depth | Very high | High | High |

## Recommended first experiment

Start with **B1's representation-envelope experiment**, without training a neural model.

For every eligible query and declared receiver-state uncertainty set, measure

\[
G_t=
\min\{L_{\mathrm{syntax}},L_{\mathrm{answer}},L_{\mathrm{delta}}\}
-
\min_{Q'\in\mathcal C_{\mathrm{safe}}}L(Q').
\]

Here every length includes its complete wire representation.

Plot the distribution of \(G_t\) against database drift and identify whether the savings actually move requests across a deadline-delivery threshold.

If meaningful safe interior representations exist, the next scientific problem is learning to discover them efficiently on unseen schemas and under changing channel conditions.

If they rarely exist, terminate B1 immediately and test B2's exact small-instance coding opportunity.

**The deepest common research direction is learning the structure of executable information requirements under causal uncertainty.** B1 investigates which computations can be eliminated, B2 investigates which information requirements can share transmissions, and B3 investigates which dependencies deserve transmission before their future use is known.