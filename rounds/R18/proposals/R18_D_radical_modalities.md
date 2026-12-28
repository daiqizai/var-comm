# Round 18 · Panel D — Three falsifiable research proposals

The common research question is whether **structure available only at the receiver changes what the sender should encode**. Each proposal targets a different mathematical mechanism, modality, and source of uncertainty.

| Priority | Proposal | Foreign mechanism | Communication object | Principal risk |
|---|---|---|---|---|
| 1 | Seven Colors for Two Voices | Crystallographic lattice coloring | Speech spectrograms | Real acoustic distortions violate the geometric model |
| 2 | The Ternary Archive | Combinatorial matrix factorization | Relational tables | Existing low-rank reconciliation matches the gain |
| 3 | Send Six Possible Futures | Combinatorial covering designs | Executable robot trajectories | Interactive answer transmission dominates |

## Common experimental contract

- **Wire accounting.** Use a fixed slotted packet interface with a two-byte header per transmitted packet, including feedback. Packet identifiers, seeds, adaptive parameters, exception maps, padding, retransmissions and codebook updates consume the budget. Public algorithms and fixed constants are shared. Dataset-specific dictionaries require transmission or an explicitly amortized setup cost.
- **Compute accounting.** Measure preprocessing, encoding, decoding, candidate generation, optimization and verification using the same CPU configuration. Report cold-start cost, amortized milliseconds per independent unit and peak memory. A method survives only on the joint bytes–latency frontier.
- **Hostile competitors.** Sweep feasible `RS(n,k)` configurations, direct-answer representations, adaptive quantization, ARQ and hybrid strategies. Give competitors access to the same receiver information.
- **Bayesian boundary.** An unrestricted Bayes-optimal encoder–decoder pair contains every proposed protocol. Strictly beating that oracle is mathematically impossible. The meaningful target is strict improvement over **exact Bayes decoding of competing representations**, accompanied by an information-theoretic separation or a measured computational advantage. A tie with an equally inexpensive established construction kills the claimed novelty.

All numerical outcomes below are predictions, analytical bounds or preregistered thresholds. No empirical results are claimed.

---

# 1. Seven Colors for Two Voices

### Can crystallographic lattice coloring make speech recoverable from fewer than two bits per spectral coefficient?

## 1. Working title, modality and migrated mechanism

**Modality.** Distributed speech enhancement and reconstruction of time–frequency speech representations.

**External discipline.** Crystallography and discrete geometry, specifically perfect lattice colorings of the triangular lattice.

Consider two consecutive frequency bands observed over 18 speech frames. The sender possesses the clean quantized log-mel representation \(X\). The receiver already possesses a locally recorded version \(Y\), unavailable to the sender.

Define the unknown receiver distortion

\[
D_{f,t}=Y_{f,t}-X_{f,t}.
\]

The initial scientific regime is a smooth, integer-valued acoustic distortion satisfying

\[
|D_{f,t}-D_{f,t-1}|\leq1,
\qquad
|D_{1,t}-D_{2,t}|\leq1.
\]

Such a regime models slowly changing spectral coloration, with its practical validity independently tested.

The paradox is that the receiver might recover two unknown spectral coefficients using **seven possible messages where independent scalar correction requires nine**.

### The transplanted mechanism

Let \(u,v\in\{-1,0,1\}\) be the two consecutive distortion increments.

Transmit only

\[
c_t=(X_{1,t}+2X_{2,t})\bmod 7.
\]

Given the previously decoded distortion pair, the receiver calculates

\[
s_t=(u+2v)\bmod7.
\]

The nine unconstrained increment pairs contain two collisions under this mapping. The colliding pairs differ by \((2,-1)\) or its negative.

Both members of such a collision cannot satisfy the same inter-band smoothness constraint, because their resulting inter-band differences differ by three.

Therefore, the seven-color representation is injective over every admissible conditional increment set.

**The encoder never needs to observe the receiver's distortion.**

## 2. Core phenomenon and counterintuitive prediction

> Can geometric constraints on an unknown acoustic distortion reduce the communication rate below the independent scalar correction limit?

For a strip containing 36 six-bit coefficients:

| Representation | Required source bits |
|---|---:|
| Raw coefficients | 216 |
| One absolute anchor and 35 ternary corrections | 61.47 |
| Seven-color coding | 55.31 |
| Proposed fixed payload | **56** |

The proposed representation uses one six-bit absolute anchor, one ternary symbol for its neighboring band and seventeen seven-color symbols.

\[
6+\log_2 3+17\log_2 7=55.31.
\]

**Prediction.** At seven payload bytes, joint geometric coding exhibits a sharp exact-reconstruction transition that independent scalar correction cannot universally achieve.

## 3. Two competing explanations

**H1 — Geometric exclusion.**  
The gain arises because the acoustic distortion occupies a constrained two-dimensional configuration space. Forbidden neighboring increments eliminate otherwise unavoidable code collisions.

**H2 — Ordinary residual predictability.**  
The gain arises entirely from smooth temporal variation. An optimized scalar predictor, adaptive quantizer or calibrated Bayesian decoder obtains the same performance without exploiting cross-band constraints.

These theories predict different responses when inter-band coherence is destroyed while temporal increment statistics remain unchanged.

## 4. Decisive single-variable intervention

Independently generate two-band distortion trajectories of equal length, then vary only their cross-band pairing.

| Condition | Temporal increments | Cross-band constraint |
|---|---|---|
| Coherent | Preserved | Enforced |
| Permuted | Preserved exactly | Destroyed |
| Partially coherent | Preserved | Controlled violation frequency |

For the permutation condition, exchange complete second-band distortion trajectories between utterances.

Hold the clean speech, packet budget, loss trace, quantization and decoder compute allowance fixed.

The decisive statistic is

\[
\Delta_{\text{geometry}}
=
(G_{\text{coherent}}-G_{\text{permuted}}),
\]

where \(G\) denotes the exact-reconstruction advantage over the strongest scalar competitor.

The negative control uses identical scalar marginal distributions and identical temporal increment histograms.

## 5. Cheapest decisive falsifier

**Budget — 12 CPU-minutes, zero training.**

1. Extract 64-band log-mel features from 100 LibriSpeech utterances.
2. Quantize to six bits using one globally fixed scale.
3. Construct 10,000 non-overlapping \(2\times18\) strips.
4. Generate distortion walks, followed by the pairing intervention.
5. Compare the seven-color encoder against:
   - Adaptive scalar modulo coding.
   - Temporal DPCM with mixed-radix packing.
   - Range-adaptive quantization and RS.
   - Exact dynamic-programming decoding for tractable scalar residue configurations.
   - Joint enumeration of admissible conventional residual descriptions.
6. Repeat with simulated smooth equalization and gain changes applied to actual waveforms before feature extraction.

**Wire budget.** Four strips per transmission group, five packets of seven payload bytes plus two header bytes.

\[
B=5(7+2)=45\text{ bytes}.
\]

The proposed default is `RS(5,4)`. Competitors may use any feasible allocation, including sacrificing strips or requesting retransmissions within the same budget.

**Kill immediately if any condition holds:**

- Any reconstruction failure occurs under the stated mathematical constraints without packet loss.
- The coherent-condition advantage is below **5 percentage points** in exact strip recovery against the strongest established alternative.
- Destroying coherence reduces the advantage by fewer than **4 percentage points**.
- On waveform-derived distortions, exception handling consumes more than **15% of payload** or eliminates the rate advantage.
- An established joint residual code achieves equivalent results at equal or lower compute cost.

Feature extraction and all coding experiments count toward the CPU limit. Dataset acquisition is a separate prerequisite.

## 6. Ideal public dataset and ground truth

**Dataset.** LibriSpeech `test-clean` and `test-other`, followed by paired clean/reverberant speech from REVERB Challenge for external validity.

**Independent unit.** Speaker. Construct confidence intervals by resampling speakers, never individual spectrogram strips.

**Primary metric.**

\[
P_{\mathrm{exact}}
=
\Pr[\hat X_{1:2,1:18}=X_{1:2,1:18}].
\]

**Secondary metrics.**

- Exact coefficient recovery.
- Spectral distortion after decoding.
- Exact reconstruction of complete consecutive speech segments.
- Frozen downstream ASR word error rate, if evaluation compute permits.

Successful normalized feature recovery must be distinguished from successful waveform reconstruction.

## 7. Self-hostile kill check

### A. Classical compression, adaptive quantization and stronger RS

A useful restricted converse exists.

Consider any fixed, independently encoded scalar representation

\[
M=(f_1(X_1),\ldots,f_{36}(X_{36})).
\]

Each scalar encoder must distinguish three consecutive interior values. Otherwise, identical receiver observations can correspond to distinct clean coefficients while every neighboring distortion remains admissible.

Consequently,

\[
|\mathcal M|\geq3^{36},
\qquad
\log_2|\mathcal M|\geq57.06>56.
\]

The seven-color construction fits in 56 bits.

This establishes a strict zero-error separation against fixed separable scalar encoders, including their optimal decoders. It does not establish separation against arbitrary vector codes or variable-rate joint entropy coding.

RS can protect the representation against erasures but cannot resolve an ambiguity already present in the received source message. The stronger test allows conventional coding to spend redundancy on a larger source description.

### B. Direct compressed answer bypass

The requested object is a reusable speech representation supporting arbitrary subsequent transcription, alignment, enhancement and editing.

A transcript or speaker label cannot satisfy exact spectral reconstruction. Sending the complete corrected representation is precisely the source-coding competitor.

The receiver's recording remains private, preventing ordinary sender-computed residual compression.

### C. Exact Bayes and deterministic optimization

A calibrated decoder cannot distinguish two admissible sources producing identical observations and messages with certainty.

The geometric construction removes those collisions over the stated support.

The most dangerous competitor is an optimized graph-based distributed vector quantizer that discovers the same coloring. If it produces an equally efficient construction through an established method, the geometric novelty is insufficient.

**Survival regime.** Strong local cross-frequency distortion coherence, private receiver observations, and sufficiently expensive absolute source transmission.

**Verdict.** Highest priority. The mathematical core is small enough to explain on a whiteboard, and the main practical assumption can be attacked immediately.

---

# 2. The Ternary Archive

### Can a database be synchronized through an arithmetic representation that deliberately forgets its numerical values?

## 1. Working title, modality and migrated mechanism

**Modality.** Structured relational data, collaborative analytics and distributed recommendation tables.

**External discipline.** Combinatorial matrix factorization, particularly the identifiability of binary incidence vectors from low-dimensional subspaces.

Suppose a service maintains an item co-occurrence table

\[
A=\sum_i w_i x_i x_i^\top,
\qquad x_i\in\{0,1\}^{d}.
\]

Each \(x_i\) represents a customer's basket or a user's interaction profile.

A receiver possesses a private stale table \(B\). The sender has the current table \(A\), while the receiver's exact version is unknown.

Assume a small number of profile additions, removals or weight corrections:

\[
E=A-B=\sum_{j=1}^{r}\sigma_j x_jx_j^\top,
\qquad \sigma_j\in\{-1,+1\}.
\]

The proposed communication strategy intentionally reduces the entire table modulo three, despite individual counts potentially being in the thousands.

The receiver then recovers **binary generating profiles** and their signs to reconstruct the exact integer-valued table.

### The transplanted mechanism

For public projection vectors \(v_j\in\mathbb F_3^d\), transmit

\[
m_j=Av_j\bmod3.
\]

The receiver computes

\[
z_j=m_j-Bv_j=Ev_j\bmod3.
\]

Once the received projections span the correction subspace, enumerate

\[
\mathcal C=
\operatorname{span}_{\mathbb F_3}(z_1,\ldots,z_m)
\cap \{0,1\}^d.
\]

Recover a consistent signed binary factorization from this candidate set, verify its projections, and reconstruct the integer correction.

If several integer corrections remain possible, the decoder must expose the ambiguity.

## 2. Core phenomenon and counterintuitive prediction

> Can deliberately destroying numerical precision improve exact database synchronization because the surviving arithmetic reveals how the table was generated?

For \(d=64\):

| Representation | Payload per projection |
|---|---:|
| Sixteen-bit integer projection | 128 bytes |
| Five-bit packed projection | 40 bytes |
| Projection modulo 17 | 33 bytes |
| Projection modulo 3 | **13 bytes** |

The ternary alphabet preserves positive versus negative corrections while restricting candidate generators to binary vectors.

**Prediction.** At small update ranks, exact integer recovery remains possible even when individual matrix entries wrap around modulo three multiple times.

## 3. Two competing explanations

**H1 — Discrete generator identifiability.**  
The binary incidence structure makes the integer correction identifiable from a much smaller finite-field representation.

**H2 — Ordinary low-rank reconciliation.**  
Any gain comes from low rank and conventional sketching. Optimized projections, rank-metric coding or adaptive entry compression recover the same table with comparable resources.

H1 uniquely predicts sensitivity to whether the modular subspace admits multiple binary factorizations.

## 4. Decisive single-variable intervention

Manipulate the **uniqueness of binary factorization** while preserving matrix dimensions, correction rank, projection schedule and packet loss.

Construct paired correction matrices using five latent generating profiles.

Let \(J\) be the \(5\times5\) all-ones matrix and define

\[
Q=J-I.
\]

Then

\[
QQ^\top=I+3J\equiv I\pmod3.
\]

Consequently, for binary matrices \(X\) for which \(XQ\) is also binary,

\[
XX^\top\equiv(XQ)(XQ)^\top\pmod3,
\]

although the integer matrices can differ substantially.

A concrete construction uses rows of \(X\) drawn from standard basis vectors. Their transformed counterparts are four-element complements.

Both corrections have rank five. Every possible ternary projection is identical.

Introduce these ambiguous blocks into otherwise ordinary public-data instances.

**Negative control.** Randomly permute item coordinates jointly across both endpoints. This preserves factorization identifiability and should leave the proposed advantage unchanged.

**Prediction.** Increasing modular ambiguity destroys recovery even with perfect packet delivery. Increasing conventional channel redundancy cannot restore the missing information.

## 5. Cheapest decisive falsifier

**Budget — 15 CPU-minutes, zero training.**

Use MovieLens 1M.

1. Select 64 films using a separate calibration partition.
2. Convert user interactions into binary profiles.
3. Construct disjoint receiver snapshots from user cohorts.
4. Generate update sets with \(r\in\{1,2,3,4,5,6\}\).
5. Enumerate at most \(3^6=729\) ternary combinations per recovered rank-six subspace.
6. Compare real profile updates with intentionally ambiguous ones.

**Wire budget.**

Eight packets, each carrying 13 payload bytes and a two-byte header:

\[
B=8(13+2)=120\text{ bytes}.
\]

Use identical erasure traces at probabilities \(0,0.1,0.2,0.3\).

Public projection vectors follow one fixed reproducible construction. Any adaptive projection indices or additional random seeds are charged.

**Mandatory competitors.**

- Compressed upper-triangular matrix with RS.
- Adaptive range coding and bit-plane prioritization.
- Standard symmetric low-rank reconstruction over several field sizes.
- Optimized punctured RS projections with side-information decoding.
- Direct compressed update profiles when the sender is granted version knowledge, reported as an oracle.
- Exact finite candidate enumeration on small instances.

**Kill immediately if:**

- Below **95% exact recovery** at ranks \(r\leq4\) with zero erasures on ordinary profiles.
- Below **10 percentage points** improvement at 20% erasures over the strongest conventional competitor.
- The identifiable and ambiguous regimes differ by fewer than **20 percentage points** in exact recovery.
- Median total encoding and decoding exceeds **20 ms per table** in a compiled or vectorized implementation.
- An established reconciliation method achieves the same bytes–latency frontier.

The timer includes all table construction, projections and decoding after dataset loading.

## 6. Ideal public dataset and ground truth

**Primary dataset.** GroupLens MovieLens 1M.

**External validation.** UCI Online Retail, using transactions as incidence vectors.

**Independent units.** Disjoint customer or user cohorts. The same user cannot contribute to both calibration and evaluation cohorts.

**Primary metric.**

\[
P_{\mathrm{table}}=\Pr[\hat A=A]
\]

over every integer entry of the reconstructed table.

**Secondary metrics.**

- Exact recovery probability conditional on update rank.
- Number of distinct integer factorizations consistent with the wire message.
- Bytes per successfully synchronized table.
- Exact answers to subsequently sampled aggregate queries.
- Decoder rejection rate versus undetected incorrect reconstruction.

The ground truth comes directly from recomputing the complete table using the underlying transaction records.

## 7. Self-hostile kill check

### A. Classical compression and stronger RS

Conventional low-rank coding is the primary threat.

A standard random projection over a sufficiently large field already exploits

\[
\operatorname{rank}(E)\leq r.
\]

For \(r\leq6\), modulo 13 suffices to lift individual corrections from \([-6,6]\) unambiguously.

A ternary representation gains only if binary factor recovery compensates for its much smaller alphabet.

The exact conditional advantage can be characterized.

Suppose every corrected profile has an item exclusive to it and every pair of profiles has an item occurring in precisely that pair.

For a candidate vector

\[
y=\sum_j a_jx_j\pmod3
\]

to remain binary:

- Exclusive items force \(a_j\in\{0,1\}\).
- Pair-specific items prohibit two coefficients from simultaneously being one.

Thus the only nonzero binary vectors in the recovered span are the original generators.

With sufficient independent projections and identifiable signs, the integer correction is recoverable despite modular wrapping.

This is a sufficient condition to measure empirically. Real transaction data need not satisfy it.

### B. Direct compressed answer bypass

No future query is known at transmission time. The receiver requires a synchronized table for subsequent independent joins, aggregations and recommendation operations.

The more serious bypass is transmitting the changed profiles themselves.

That bypass is powerful when both parties know their version difference. Therefore, the proposal requires an explicitly private receiver snapshot, potentially among multiple divergent replicas.

Include a competitor that spends feedback bytes identifying the stale version and subsequently sends compressed updates. If this wins, abandon the proposed regime.

### C. Exact Bayes and deterministic optimization

The ambiguous construction supplies an exact impossibility result.

Under a uniform prior over the two distinct integer corrections producing identical ternary projections, even the calibrated Bayes decoder achieves at most

\[
P_{\mathrm{exact}}\leq\tfrac12.
\]

Conversely, in the identifiable regime, combinatorial recovery can attain exact reconstruction when the projection span is sufficient.

A deterministic factorization optimizer using the same representation is an implementation competitor. The scientific contribution depends on demonstrating that the unusual ternary representation creates a rate advantage over established alternatives.

**Survival regime.** Unknown replica state, low-rank signed updates, sufficiently identifiable binary incidence patterns and expensive full-precision projections.

**Verdict.** Strongest theoretical boundary. The same mechanism produces a constructive recovery theorem and an explicit family where unlimited redundancy fails.

---

# 3. Send Six Possible Futures

### Can a robot communicate more executable trajectories by refusing to identify any particular trajectory?

## 1. Working title, modality and migrated mechanism

**Modality.** Embodied planning, multi-agent navigation and communication between independently constrained planners.

**External discipline.** Combinatorial covering designs, originally studied in experimental design and extremal set theory.

A sender and receiver share a deterministic catalog of possible robot trajectories.

The sender privately knows which trajectories satisfy environmental constraints. The receiver privately knows which trajectories remain executable given local reservations, robot capabilities and pending commitments.

Let

\[
A\subseteq[N]
\]

be the sender-feasible trajectories and

\[
B\subseteq[N]
\]

be the receiver-feasible trajectories.

The receiver must execute one trajectory in \(A\cap B\), with abstention permitted when feasibility cannot be established.

The proposed message is an index into a public family of trajectory subsets:

\[
\mathcal F=\{S_1,\ldots,S_{255}\},
\qquad |S_j|=6.
\]

The sender selects an index satisfying

\[
S_j\subseteq A.
\]

The receiver chooses any member of \(S_j\cap B\).

Index zero means that no certificate was found.

A single eight-bit message can consequently certify six complete executable alternatives from a much larger trajectory library.

## 2. Core phenomenon and counterintuitive prediction

> Can spending communication bits on the existence of several compatible actions produce more successful executions than spending them on the individually best action?

Consider 128 candidate trajectories per packet, independently sender-feasible with probability \(p=0.5\).

A randomly chosen six-trajectory subset is entirely feasible with probability

\[
p^6=\frac1{64}.
\]

Under an independent-subset approximation, 255 candidate subsets yield coverage probability

\[
1-(1-2^{-6})^{255}\approx0.982.
\]

The exact finite-population calculation must condition on the actual number \(h\) of feasible trajectories:

\[
P_{\mathrm{cover}}\mid h
=
1-
\left(
1-\frac{\binom h6}{\binom{128}6}
\right)^{255}.
\]

Averaging over \(h\) avoids the optimistic independence approximation.

If each certified trajectory independently remains receiver-feasible with probability \(q\), then conditional success is

\[
1-(1-q)^6.
\]

**Prediction.** The advantage peaks at intermediate private receiver uncertainty and disappears when receiver constraints are revealed to the sender.

## 3. Two competing explanations

**H1 — Combinatorial option value.**  
A message certifying several actions provides additional decision value because the receiver possesses private constraints that are unavailable during encoding.

**H2 — Ordinary trajectory diversity.**  
The apparent improvement arises from path diversity or favorable trajectory ranking. Optimized \(k\)-best lists, deterministic planning and compressed feasibility bitmaps yield equivalent performance.

H1 predicts a specific interaction between receiver privacy and certificate size.

## 4. Decisive single-variable intervention

Keep the physical paths, sender-feasible sets, receiver-feasible sets, route generator, packet traces and wire budget fixed.

Vary only how much of the receiver's private constraint state is disclosed before transmission.

| Condition | Receiver constraints known to sender |
|---|---:|
| Private | 0% |
| Partial | 25%, 50%, 75% |
| Revealed oracle | 100% |

The revealed oracle measures the maximum possible benefit of direct answer transmission. In deployable interactive variants, every disclosure consumes actual feedback bytes.

**Negative control.** Randomly permute the mapping between received certificate identifiers and trajectory subsets while preserving subset sizes and identifier frequencies. Any surviving apparent advantage indicates an evaluation leak.

**Additional causal prediction.** When every acceptable execution must use a unique predetermined trajectory, the covering advantage should collapse.

## 5. Cheapest decisive falsifier

**Budget — 15 CPU-minutes, zero training.**

Use Moving AI grid maps and scenario files.

1. Generate candidate trajectories using deterministic shortest-path searches with fixed perturbations, waypoints and departure times.
2. Cache catalogs containing three groups of 128 candidate trajectories.
3. Construct sender constraints from hidden obstacle updates and receiver constraints from independently generated agent reservations.
4. Evaluate 2,000 planning episodes across disjoint map/scenario groups.
5. Run an additional controlled experiment using independent Bernoulli feasibility masks to test the analytical predictions separately from navigation geometry.

A trajectory is a complete time-indexed sequence of grid positions.

**Wire budget.**

Three packets, each with one payload byte and a two-byte header:

\[
B=3(1+2)=9\text{ bytes}.
\]

Each packet addresses a predetermined trajectory group.

Permit competing protocols to reallocate the entire nine-byte budget among source transmission, redundancy and feedback.

**Mandatory competitors.**

- Compressed single trajectory identifier.
- Optimally ranked direct-answer lists.
- Eight-bit feasibility bitmaps.
- Enumerative subset coding.
- Arithmetic-coded feasible trajectory gaps.
- `RS(3,1)` and `RS(3,2)` protected representations.
- Interactive receiver proposals followed by sender acceptance.
- Deterministic maximum-coverage optimization over the same trajectory catalog.

**Kill immediately if:**

- Any uncertified trajectory executes in the simulator.
- The private-condition success advantage is below **5 percentage points** against the strongest conventional or interactive competitor.
- Revealing receiver constraints fails to reduce the advantage by at least **70%**.
- Optimized enumerative list coding matches performance within **1 percentage point** at lower compute.
- A fixed public covering family requires dataset-specific retraining or uncharged updates to retain its advantage.

Report both catalog construction time and per-episode selection time. A cached catalog is permissible only when available to all competitors.

## 6. Ideal public dataset and ground truth

**Dataset.** Moving AI Lab pathfinding and multi-agent pathfinding benchmarks, including warehouse, room and maze maps.

**Independent unit.** Map, with scenarios clustered within map.

**Ground-truth verifier.** A deterministic simulator checks:

- Correct starting position and goal.
- Valid adjacent transitions.
- Static and dynamic obstacle avoidance.
- Vertex conflicts.
- Opposing-edge conflicts.
- Arrival deadline.

**Primary metric.**

\[
P_{\mathrm{success}}
=
\Pr[\text{executed path}\in A\cap B].
\]

Abstentions and deadline misses count as failures.

**Secondary metrics.**

- Undetected invalid execution rate.
- Path-length regret relative to the best jointly feasible path.
- Certified alternatives per delivered byte.
- Expected bytes per completed mission.
- Total planning and communication latency.

Report the rate of episodes admitting any jointly feasible trajectory so that impossible episodes cannot distort interpretation.

## 7. Self-hostile kill check

### A. Classical compression, RS and exact decoding

A clean separation exists against linear feasibility transmission under an independent uniform sender-feasibility model.

Let \(a\in\{0,1\}^N\) represent sender feasibility.

Suppose the received message contains \(b\) independent binary linear measurements:

\[
m=Ha.
\]

A trajectory's feasibility bit is completely determined only when its corresponding coordinate vector belongs to the row space of \(H\).

A rank-\(b\) matrix can determine at most \(b\) independent coordinate values. Under uniform feasibility, the expected number of individually certified feasible trajectories is therefore at most

\[
\mathbb E[K]\leq b/2.
\]

For independent receiver feasibility probability \(q\), concavity gives

\[
P_{\mathrm{success}}
\leq
1-(1-q)^{b/2}.
\]

At eight delivered bits, linear signaling certifies at most four feasible trajectories in expectation.

A covering family can certify six whenever it finds a contained subset.

The bound includes arbitrary linear redundancy over feasibility bits and exact decoding. It does not cover nonlinear compressed lists, arithmetic codes or interactive signaling, which must be tested separately.

### B. Direct compressed answer bypass

A single sender-selected trajectory succeeds with probability \(q\) under independent private receiver constraints.

A six-trajectory certificate succeeds conditionally with probability

\[
1-(1-q)^6.
\]

At \(q=0.15\), these probabilities are approximately **15%** and **62.3%**, respectively.

The direct-answer threat becomes substantially stronger if the receiver can communicate its acceptable trajectory set. That is why the interactive proposal–acceptance baseline is mandatory.

If a receiver can cheaply specify an acceptable action and obtain confirmation, the proposed one-way mechanism may have no useful operating regime.

### C. Exact Bayes and deterministic compiler optimization

For any deterministic one-way message \(m\), define its universally certified trajectory set:

\[
C(m)=\bigcap_{A:e(A)=m}A.
\]

Every zero-invalid-execution decoder must select from

\[
C(m)\cap B.
\]

This is a representation-independent characterization of the decision problem.

Consequently, the most powerful deterministic competitor is itself an optimized family of feasible-set certificates. The proposal survives only if a small, constructible covering family substantially outperforms ordinary compressed representations and approaches the optimized certificate frontier at lower computational cost.

A useful exact check is to enumerate all masks for \(N\leq12\) and solve the corresponding finite set-cover optimization. Large-instance results should be compared with this small-instance optimum before claiming a new coding principle.

**Survival regime.** One-way or feedback-expensive operation, plentiful sender-feasible alternatives, significant receiver-private constraints and a strict requirement against invalid execution.

**Verdict.** Most radical communication-object shift. Also the highest-risk proposal because optimized interactive signaling may defeat it immediately.

---

# Final prioritization

| Criterion | Seven Colors | Ternary Archive | Six Possible Futures |
|---|---|---|---|
| Mathematical mechanism | Lattice coloring | Binary factor identifiability | Covering design |
| Non-image object | Speech spectrum | Relational table | Action trajectory |
| Exact constructive result | Yes | Conditional | Conditional |
| Explicit impossibility result | Scalar representation bound | Modular ambiguity | Linear certificate bound |
| Training required | None | None | None |
| Initial falsifier | 12 CPU-min | 15 CPU-min | 15 CPU-min |
| Strongest threat | Existing vector distributed coding | Low-rank reconciliation | Interactive compressed answers |
| Recommended priority | **1** | **2** | **3** |

**Recommended first experiment — Seven Colors for Two Voices.** Its central claim can be tested independently of neural architecture, channel sophistication and learned priors. The seven-symbol construction and scalar lower bound establish a precise mathematical question. A successful real-acoustic validation would then justify investigating learned distortion coordinates that make the geometric constraints hold more frequently.

The crucial publication standard across all three proposals is a measured advantage over the strongest competing representation with its optimal feasible decoder. A comparison against weak neural baselines alone would establish very little.