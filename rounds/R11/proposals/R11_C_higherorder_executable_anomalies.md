# Round 11 — Panel C: Three higher-order semantic counterexamples

I found three distinct mechanisms that survive the classical baseline checks. All three were verified using exhaustive, in-memory Python computations. No files or temporary scripts were written.

The strongest result is **Proposal 3**, which has a zero-error certificate construction, a substantial separation from linear coding, and an explicit impossibility bound for reconstruction-optimal direct state coding.

## Executive results

| Proposal | Forward budget | Semantic exact | Best binary linear exact | Best OR-based exact | Pairwise-blind exact upper bound |
|---|---:|---:|---:|---:|---:|
| 1. Nonlinear join materialization | 2 bits | **68.750%** | 62.500% | 53.125% | 67.188% |
| 2. Resurrection of a rare execution flag | 2 bits | **92.000%** | 90.071% | 89.750% | 90.071% |
| 3. Counterexample certificate transmission | 4 bits | **100%** | 62.500% | 50.000% | 87.344% |

| Proposal | Semantic graded score | Best binary linear | Best OR-based | Pairwise-blind upper bound |
|---|---:|---:|---:|---:|
| 1 | **61.250%** | 57.500% | 53.776% | 60.941% |
| 2 | **96.000%** | 95.036% | 95.000% | 95.036% |
| 3 | **100%** | 81.250% | 75.000% | 93.672% |

### Scope of the guarantees

- **Pairwise-blind** means an encoder design selected using only the specified first- and second-order workload statistics. The bounds allow arbitrary nonlinear encoders and workload-aware decoders. They are averages over indistinguishable workload families, which also establish worst-case separations.
- **Linear** includes arbitrary binary linear combinations of the original source symbols, unrestricted decoding, systematic coding, rotated XOR, and binary expansions of extension-field linear codes within the stated budget.
- **OR-based** includes arbitrary nonadaptive Boolean OR pooling matrices, a relaxation of conventional cover-free and disjunct testing designs.
- Every codebook is fixed before transmission. No dynamic codebook selection, query identifiers, or layout pointers are transmitted for free.
- The numerical results concern the exact synthetic constructions. The public benchmarks below are proposed external-validation experiments.

---

# Proposal 1 — A nonlinear join sketch beats every linear placement even when pairwise access is identical

**Layer 1 · Compositional relational semantics**

## 1. Title & overturned intuition

**Can two indistinguishable SQL workloads require incompatible optimal redundancy?**

The intuition being challenged is that sufficiently accurate pairwise co-access statistics should capture most of the useful structure for placing redundancy across relations.

The proposed counterexample makes the entire pairwise access matrix identical across two workloads, while changing which nonlinear summary is valuable.

## 2. Quantitative phenomenon & Python-verified construction

### Database and workload

Consider six independently changing, uniformly random Boolean relation attributes.

\[
X=(A_0,A_1,B_0,B_1,C_0,C_1).
\]

Each query joins three relations on a shared key and evaluates the parity of the resulting flags.

```sql
SELECT MOD(A.flag + B.flag + C.flag, 2)
FROM A
JOIN B USING (id)
JOIN C USING (id);
```

The workload determines which versions of the three relations participate.

| Workload \(W_0\) | Workload \(W_1\) |
|---|---|
| 000 | 001 |
| 011 | 010 |
| 101 | 100 |
| 110 | 111 |

Each column is sampled uniformly.

Equivalently,

\[
W_b=\{(i,j,k):i\oplus j\oplus k=b\}.
\]

The query arrives after transmission.

### Exact marginal matching

Python verified that both workloads have

\[
P(v\text{ accessed})=\frac12
\]

for every attribute, and

\[
P(u,v\text{ accessed})=
\begin{cases}
0 & \text{same relation family},\\
1/4 & \text{different relation families}.
\end{cases}
\]

Thus every one of the six single-symbol marginals and all fifteen pairwise marginals match.

The source distribution is also identical.

### Channel

- Two transmitted bits.
- Independent erasure probability \(1/2\) per bit.
- Receiver observes erasure positions.
- Zero dynamic header bits.

### Semantic encoder

Let \(Y_1,\dots,Y_4\in\{-1,+1\}\) denote the four possible query answers within the agreed workload, using the signed parity representation.

Their product is always \(+1\).

Construct

\[
Z=\operatorname{sign}(Y_1+Y_2+Y_3-Y_4).
\]

Transmit

\[
(Z,Z).
\]

The sum cannot vanish because the four signed terms have product \(-1\).

Whenever one copy survives, estimate the four query answers as

\[
(Z,Z,Z,-Z).
\]

Exactly three of these four estimates are correct for every source realization.

Therefore,

\[
P_{\mathrm{exact}}
=\frac34\frac34+\frac14\frac12
=\boxed{\frac{11}{16}}.
\]

This works before the encoder knows which query will execute.

### Graded execution metric

Randomize the operand order inside each query. Award partial credit for estimating the first operand, the two-operand intermediate parity, and the final result.

\[
G=0.2I_{\mathrm{first}}
+0.2I_{\mathrm{pair}}
+0.6I_{\mathrm{final}}.
\]

This measures intermediate computation accuracy alongside final execution.

### Exhaustive Python results

| Encoder | Exact execution | Graded execution |
|---|---:|---:|
| Repeated raw attribute | 50.000% | 51.250% |
| Two distinct raw attributes | 50.000% | 51.875% |
| Repeated workload query XOR | 59.375% | 55.625% |
| Best of all binary linear encoders | 62.500% | 57.500% |
| Best of all OR pooling encoders | 53.125% | 53.776% |
| Arbitrary pairwise-blind encoder, upper bound | 67.188% | 60.941% |
| **Workload-matched nonlinear sketch** | **68.750%** | **61.250%** |

The exhaustive search evaluated all 64 source states, four erasure masks, and 2,080 unordered two-row encoders in each of the linear and OR classes.

The decoder was optimized separately for each metric.

### Why even arbitrary pairwise optimization fails

When precisely one bit survives, any binary encoder \(f\) has average exact prediction accuracy

\[
\frac12+\frac1{16}
\sum_{t\in W_0\cup W_1}
|\mathbb E[f(X)Y_t]|.
\]

A pairwise-blind design must use the same encoder for both workloads.

Enumerating all \(2^8\) possible correlation sign choices gives the exact maximum

\[
P_{\mathrm{one\ bit,blind}}=\frac{21}{32}.
\]

For two surviving bits, even a workload-aware encoder has only four messages for eight equiprobable answer vectors.

Its average accuracy is at most \(7/8\).

Combining the three erasure outcomes gives

\[
P_{\mathrm{blind}}
\leq
\frac14\frac12+
\frac12\frac{21}{32}+
\frac14\frac78
=\boxed{\frac{43}{64}}.
\]

The matched code achieves \(44/64\).

For the graded metric, orthogonality of the six singleton, twelve pairwise, and eight triple parity functions gives the bound

\[
G_{\mathrm{blind}}
\leq
\frac12+
\frac{2+\sqrt3}{8}
\sqrt{
\frac{0.2^2}{6}
+\frac{0.2^2}{12}
+\frac{0.6^2}{8}
}
=0.6094054.
\]

The semantic code achieves \(0.6125\).

**Additional sign-boundary check.** Replacing the final weight with \(w\), and splitting the remaining weight equally between intermediate steps, exhaustive Python optimization finds that the semantic code strictly beats every linear code precisely when

\[
\boxed{w>1/5}.
\]

Against the OR class, the corresponding threshold is \(43/181\).

The advantage therefore has an identifiable dependence on the execution objective.

## 3. Two competing explanations

**H1 — Higher-order workload alignment.** The third-order incidence pattern determines which nonlinear partition of database states preserves executable answers.

**H2 — Generic nonlinear compression.** The improvement arises from nonlinear source coding or redundancy repetition, independently of the actual join hypergraph.

## 4. Decisive discriminating intervention

Exchange \(W_0\) and \(W_1\) while freezing the encoder.

Hold fixed the source realizations, single-symbol and pairwise access statistics, two transmitted bits, erasure masks, arithmetic circuit size, and decoding budget.

| Encoder alignment | Exact | Graded |
|---|---:|---:|
| Matched workload | 68.750% | 61.250% |
| Opposite workload, optimized decoder | 50.000% | 50.000% |

Python verified that the mismatched sketch has zero correlation with every requested parity.

For compute matching, both encoders can use identically sized 64-entry lookup tables or the same signed-threshold circuit with permuted input wiring.

**Discriminating prediction:** Performance follows the third-order workload assignment despite unchanged lower-order statistics and identical computational cost.

## 5. Cheapest counterexample and kill criterion

The cheapest serious competitor transmits two distinct workload query parities. It already achieves the exhaustive linear optimum.

The more dangerous competitor is an unrestricted nonlinear sketch optimized jointly over the two indistinguishable workloads.

**Kill criterion:** Reject the higher-order explanation if a workload-blind two-bit encoder achieves either

- exact accuracy of \(11/16\) across both workloads, or
- graded accuracy of \(49/80\) across both workloads.

The derived bounds rule out both outcomes under the stated contract.

A different risk is changing the objective toward raw database reconstruction. The measured \(w=1/5\) boundary specifies where the linear advantage returns.

## 6. Ideal public benchmark

**[LDBC Social Network Benchmark — Business Intelligence](https://ldbcouncil.org/benchmarks/snb/)**

The official BI workload contains aggregation-heavy and join-heavy graph queries.

- **Extension:** Construct matched workload pairs using three-way join substitutions preserving the projected access matrix.
- **Independent statistical unit:** Independently generated database instance and workload pair. Aggregate repeated masks within that unit.
- **Exact metric:** Equality of the executed result with the uncorrupted reference result.
- **Graded metric:** Weighted correctness of intermediate relational operators and final output.
- **Critical validation:** Repeat the experiment with Boolean predicates, modular aggregates, and multi-row query results to determine whether the separation generalizes beyond parity.

---

# Proposal 2 — A useless noisy bit becomes valuable when repeated, while every payload parity remains inferior

**Layer 2 · Executable planning and local repair**

## 1. Title & overturned intuition

**The resurrection of a low-entropy execution flag.**

A highly redundant structural predicate can be more valuable than every high-entropy payload symbol. Moreover, a single transmission of that predicate can have exactly zero execution value, while a second noisy copy creates a strict advantage.

### Causal contract

The sender observes the authoritative nine-step binary action trace \(X\).

The executor has local side information consisting of two candidate traces generated by its local repair process. Exactly one is authoritative.

The sender cannot observe the candidate list.

The receiver must commit to a trace after receiving the two transmitted bits. There is no feedback, retry, verification oracle, or uncharged branch identifier.

## 2. Quantitative phenomenon & Python-verified construction

### Higher-order execution state

Let \(X\) be uniform over nine independent bits.

Partition the action sequence into three three-step blocks and define

\[
S(X)=
\begin{pmatrix}
X_1\oplus X_2\oplus X_3\\
X_4\oplus X_5\oplus X_6\\
X_7\oplus X_8\oplus X_9
\end{pmatrix}.
\]

Fix a workload-specific three-bit value \(r\).

Define the exceptional execution mode

\[
R_r(X)=\mathbf1[S(X)=r].
\]

This mode has entropy

\[
H(R_r)=h_2(1/8)\approx0.544\text{ bits}.
\]

Every raw action bit has entropy one.

Furthermore,

\[
I(R_r;X_i)=0,
\qquad
I(R_r;X_i,X_j)=0
\]

for every individual action and action pair.

Python verified these equalities across all eight choices of \(r\).

### Local self-repair mechanism

For each true trace, the local candidate list contains

- one trace from the 64 exceptional states;
- one trace from the 448 ordinary states.

The decoy is sampled uniformly from the opposite class and the list is randomly ordered.

Given any observed candidate pair, the posterior probability that the exceptional candidate is authoritative is \(1/8\).

Without communication, the optimal receiver chooses the ordinary trace and succeeds with probability \(7/8\).

### Channel and proposed code

Use two independent binary symmetric channel uses with crossover probability

\[
p=0.2.
\]

Transmit

\[
(R_r,R_r).
\]

The receiver selects the exceptional candidate only when both received bits indicate the exceptional mode.

Thus

\[
P_{\mathrm{exact}}
=
\frac18(1-p)^2+
\frac78(1-p^2)
=\boxed{0.92}.
\]

### The non-monotonic marginal value

For one noisy flag bit, the maximum likelihood ratio is

\[
\frac{1-p}{p}=4.
\]

The prior odds against the exceptional trace are seven.

Consequently, even a correctly received single flag cannot overturn the receiver's prior.

Two consistent observations produce a likelihood ratio of sixteen.

| Number of noisy flag copies | Optimal exact execution |
|---|---:|
| 0 | 87.500% |
| 1 | 87.500% |
| 2 | **92.000%** |

The second bit has greater marginal value than the first.

This violates the diminishing-return assumption behind many importance-based allocation heuristics.

### Exact noise boundary

One noisy copy is useless whenever \(p\geq1/8\). Two copies become useful whenever

\[
\left(\frac{1-p}{p}\right)^2>7.
\]

The resurrection effect therefore occurs throughout

\[
\boxed{
\frac18\leq p<
\frac1{1+\sqrt7}
}
\]

or approximately \(0.125\leq p<0.27429\).

### Graded metric

Use the fraction of correctly executed action positions.

\[
G=1-\frac{d_H(X,\widehat X)}9.
\]

The average Hamming distance between opposite-class candidates is \(9/2\), verified for all 56 ordered pairs of distinct syndrome classes.

Consequently, the proposed code achieves

\[
G=1-\frac12(1-0.92)=\boxed{0.96}.
\]

### Exhaustive Python results

| Encoder | Exact trace | Correct action fraction |
|---|---:|---:|
| No transmission | 87.500% | 93.750% |
| One optimal noisy bit | 87.500% | 93.750% |
| Repeated raw action | 89.750% | 95.000% |
| Best OR pooling | 89.750% | 95.000% |
| Best linear index code | 90.071% | 95.036% |
| Best pairwise-blind encoder | 90.071% | 95.036% |
| **Repeated exceptional-mode predicate** | **92.000%** | **96.000%** |

### Why this beats the entire linear class

At \(p=0.2\), candidate codewords separated by Hamming distance zero or one yield identical optimal decision accuracy of \(7/8\).

Distance two raises accuracy to \(23/25\).

Therefore, for any two-bit encoder \(f\),

\[
P_{\mathrm{exact}}
=
\frac78+\frac9{200}
\Pr[d_H(f(X),f(X'))=2].
\]

Here \(X'\) is the alternative execution trace.

For two linear rows, distance two requires both rows to separate the candidates. This probability cannot exceed the maximum separation probability of a single linear row, which is achievable by repeating that row.

Python enumerated all 512 possible single rows over all 28,672 candidate pairs for each exceptional syndrome.

The exact maximum separation probability is

\[
\frac47.
\]

Hence,

\[
P_{\mathrm{linear}}^{*}
=
\frac78+\frac9{200}\frac47
=
\boxed{\frac{1261}{1400}}.
\]

For OR pooling, the corresponding maximum is \(1/2\).

### Why pairwise-blind nonlinear coding also fails

Average over the eight indistinguishable exceptional syndromes.

The candidate graph becomes the complete balanced eight-partite graph, with 64 traces in each partition.

A binary decision function can separate at most \(4/7\) of its edges. This is the maximum-cut fraction, attained by splitting the eight classes into two equal groups.

Requiring both transmitted bits to differ cannot improve that fraction.

For the graded case, weighting edges by Hamming distance produces a translation-invariant graph on binary traces. Its Fourier eigenvectors are binary parity functions. Enumerating the 512 parity functions therefore certifies the maximum weighted cut as well.

The weighted separation fraction is again \(4/7\).

This establishes the pairwise-blind bounds for both metrics.

## 3. Two competing explanations

**H1 — Execution-conditioned repair.** The nonlinear predicate distinguishes exactly the ambiguity that the local execution process cannot resolve.

**H2 — Generic unequal error protection.** Repetition, prior imbalance, or redundancy allocation alone explains the gain.

## 4. Decisive discriminating intervention

Keep the candidate-generating process fixed at syndrome \(r\). Change only the protected predicate to \(R_{r'}\), for \(r'\neq r\).

Both predicates have identical entropy, identical single- and pairwise dependencies, and identical computational complexity.

| Protected predicate | Exact | Graded |
|---|---:|---:|
| Correct exceptional mode | 92.000% | 96.000% |
| Wrong exceptional mode | 88.143% | 94.071% |
| Best repeated linear parity | 90.071% | 95.036% |

The mismatched nonlinear predicate loses even to the linear baseline.

Both branches compute three three-way XORs, one equality test, and two identical transmissions. Use common random channel flips and candidate pairs.

A second intervention sweeps \(p\) across the derived threshold \(1/(1+\sqrt7)\). The predicted advantage must disappear at that threshold.

## 5. Cheapest counterexample and kill criterion

The strongest cheap baseline transmits the same three-action parity twice.

It exploits local candidate ambiguity and already attains the optimal linear performance.

**Kill criterion:** Reject the proposed mechanism if any of the following occurs under the fixed contract.

- An arbitrary linear code exceeds \(1261/1400\) exact success.
- A mismatched exceptional-mode predicate retains the matched advantage.
- The two-copy advantage persists beyond the derived noise threshold.
- The sender gains access to the local candidate list and the advantage can be reproduced by transmitting a direct candidate selector.

The final condition is an especially important causal boundary. The result depends on asymmetric knowledge between sender and executor.

## 6. Ideal public benchmark

**[International Planning Competition PDDL generators](https://github.com/AI-Planning/pddl-generators)**, especially Logistics, Driverlog, and Blocksworld.

- **Extension:** Generate locally plausible alternative plans sharing observable checkpoints, with an authoritative objective or hidden precondition determining the correct continuation.
- **Independent statistical unit:** Independently generated planning problem, initial state, and ambiguity instance.
- **Exact metric:** Successful reference-goal execution under the authoritative environment.
- **Graded metric:** Fraction of correct action decisions and achieved reference subgoals.
- **Critical validation:** Independently estimate how frequently naturally occurring repair ambiguities exhibit the proposed higher-order structure.

The controlled synthetic experiment establishes the mechanism. Its prevalence in realistic planning workloads remains an empirical question.

---

# Proposal 3 — Transmit a counterexample instead of protecting the state that contains it

**Layer 2 · Distributed verification and executable certificates**

## 1. Title & overturned intuition

**A four-bit certificate can guarantee successful verification when every linear state code fails frequently.**

The challenged intuition is that the most reliable way to support remote verification is to transmit enough state information for the verifier to reconstruct the relevant environment.

Here, the encoder exploits the multiplicity of valid counterexamples.

### Causal contract

The sender observes seven private Boolean tool states.

The receiver must nominate an executable three-tool verification test. The environment accepts the test exactly when its three states agree.

The receiver cannot inspect the private state before committing to a test. It gets one attempt and cannot adapt after seeing a partial outcome.

Both parties know the permitted test hypergraph.

## 2. Quantitative phenomenon & Python-verified construction

### Seven-tool verification hypergraph

Use the seven triples of the Fano plane.

\[
\mathcal F=
\{
123,145,167,246,257,347,356
\}.
\]

Every tool belongs to exactly three triples. Every pair of tools belongs to exactly one triple.

The private state is

\[
X\sim\operatorname{Uniform}(\{0,1\}^{7}).
\]

A valid certificate is any triple \(t\in\mathcal F\) satisfying

\[
X_i=X_j=X_k.
\]

This is a counterexample to the assertion that every permitted triple is non-monochromatic.

### Crucial higher-order property

Every two-coloring of the Fano plane contains a monochromatic triple.

Python exhaustively verified all 128 states.

| Number of valid certificates | Number of source states |
|---:|---:|
| 1 | 70 |
| 2 | 42 |
| 4 | 14 |
| 7 | 2 |

There are no states without a valid certificate.

### Channel and complete bit accounting

- Four transmitted binary symbols.
- Exactly one uniformly random erasure.
- Three usable bits at the receiver.
- Fixed seven-entry certificate dictionary.
- Zero dynamic header bits.

Select a valid triple, encode its index \(j\in\{0,\dots,6\}\) in three bits, and append the XOR of those three bits.

This is an ordinary binary \([4,3]\) single-erasure-correcting code applied to a semantic certificate.

Every mask permits exact recovery of the certificate.

\[
\boxed{P_{\mathrm{exact}}=1}.
\]

The gain arises from selecting the protected object. Conventional channel coding remains useful after that selection.

### Graded verification metric

The receiver selects an ordered permitted triple.

Award half credit for the first equality check and half for completing the entire verification.

\[
G=
\frac12\mathbf1[X_i=X_j]
+
\frac12\mathbf1[X_i=X_j=X_k].
\]

The proposed code achieves \(G=1\).

### Exhaustive classical baselines

For any fixed erasure mask, an arbitrary four-row binary linear encoder induces a three-row binary linear encoder on the surviving symbols.

There are exactly

\[
\binom{128+3-1}{3}=357{,}760
\]

unordered three-row matrices, including repeated and zero rows.

Python enumerated every one, then repeated the search for arbitrary OR-pooling matrices.

For each received message, the decoder could choose whichever permitted triple and whichever verification order maximized its score.

| Scheme | Exact certificate success | Graded verification |
|---|---:|---:|
| Three systematic state bits plus parity | 43.750% | 62.500% |
| Best OR-pooling receiver observation | 50.000% | 75.000% |
| Best arbitrary linear receiver observation | 62.500% | 81.250% |
| Reconstruction-optimal direct state code, upper bound | 85.417% | 92.708% |
| Arbitrary pairwise-blind encoder, upper bound | 87.344% | 93.672% |
| **Semantic certificate plus ordinary parity** | **100%** | **100%** |

The linear and OR entries are exact per-mask optima and therefore valid upper bounds for any four-symbol code exposed to the specified erasure channel.

### Pairwise indistinguishability proof

Permuting the seven vertices produces exactly 30 distinct labeled Fano planes.

Every one has identical access marginals under uniform selection of a line.

\[
P(v)=\frac37,\qquad
P(u,v)=\frac17
\]

for all distinct vertices.

These are stronger symmetry conditions than Proposal 1.

Consider the 35 states containing exactly three ones. Each has a unique valid certificate in every Fano plane.

For two distinct such states, Python counted the number of labeled planes in which their required certificates differ.

| Intersection of their one-sets | Planes requiring different certificates |
|---:|---:|
| 0 | 18 of 30 |
| 1 | 30 of 30 |
| 2 | 24 of 30 |

Thus any two distinct states in this subset require different answers on at least 60% of the workloads.

A pairwise-blind encoder has only eight surviving messages, so it must merge states.

Inside a message cell containing \(m\) such states, summing pairwise incompatibilities gives at least

\[
0.3(m-1)
\]

expected errors across the workload family.

Applying the same argument to the complementary 35 states yields

\[
P_{\mathrm{blind}}
\leq
1-\frac{2(35-8)0.3}{128}
=
\boxed{\frac{559}{640}}.
\]

Because an unsuccessful triple earns at most half graded credit,

\[
G_{\mathrm{blind}}
\leq
\boxed{\frac{1199}{1280}}.
\]

These bounds allow arbitrary nonlinear state encoders and optimal workload-aware decoding.

### Stronger direct-state reconstruction challenge

This proposal also separates semantic certificates from codecs optimized for reconstructing the seven-bit state under Hamming distortion.

A feasible three-bit state code transmits

- the majority of the first three bits;
- the majority of the next three bits;
- the remaining bit.

It achieves expected Hamming distortion \(1.5\).

Consequently, any reconstruction-optimal code must have distortion at most \(1.5\).

Now fix a reconstructed state \(y\) and a proposed certificate \(t\). Exhaustive Python verification gives

\[
\max_{y,t}
\sum_{x:\,t\text{ valid on }x}
(3-d_H(x,y))_+
=17.
\]

There are at most eight reconstruction messages. If the number of unsuccessful verification states is \(E\), then

\[
128D\geq 3(128-E)-8(17).
\]

Combining with \(D\leq1.5\),

\[
E\geq\frac{56}{3}.
\]

Therefore,

\[
P_{\mathrm{reconstruction\ optimal}}
\leq
\boxed{\frac{41}{48}}
\approx85.417\%.
\]

This is a genuine conflict between reconstruction fidelity and executable verification utility.

**Important limitation:** An unrestricted nonlinear direct-state codec optimized solely for verification can reproduce the certificate partition by assigning one representative state to each certificate. No strict separation from that unrestricted class is possible without an additional objective or constraint.

## 3. Two competing explanations

**H1 — Existential witness coding.** A state-dependent choice among multiple valid counterexamples creates a smaller executable representation than the state itself.

**H2 — Generic compression and channel protection.** Any sufficiently good state quantizer followed by single-erasure protection should recover the same verification utility.

## 4. Decisive discriminating intervention

Keep the encoder associated with one Fano plane and switch the verifier to another labeled Fano plane.

All 30 workloads retain identical vertex and pairwise test incidence.

For this intervention, select uniformly among valid certificates. Python verified that every resulting certificate index is marginally uniform over the seven permitted tests.

The receiver is allowed to reoptimize its decoder for the changed hypergraph.

| Relationship to original hypergraph | Number of workloads | Exact success | Graded score |
|---|---:|---:|---:|
| Identical | 1 | 100% | 100% |
| Mismatch class A | 7 | 64.063% | 82.031% |
| Mismatch class B | 14 | 46.094% | 73.047% |
| Mismatch class C | 8 | 37.109% | 68.555% |

All arms have identical message length, erasure masks, certificate dictionary size, and channel parity computation.

Use fixed-size state-to-index lookup tables in every arm to equalize runtime computation.

This provides a particularly sharp intervention because the hypergraph changes while **every individual and pairwise incidence remains exactly constant**, including the marginal distribution of selected certificates.

## 5. Cheapest counterexample and kill criterion

The most dangerous classical competitors are

1. Sending three carefully selected state parities and protecting them with a fourth parity bit.
2. Sending a compressed reconstruction optimized for Hamming distortion.
3. Using nonadaptive disjunct testing to identify a certifiable triple.

All three face explicit bounds above.

**Kill criterion:** Reject the proposed separation if any of the following is demonstrated under the original causal contract.

- A binary linear state encoder guarantees a valid certificate after every single erasure.
- An OR-pooling design achieves exact verification above 50%.
- A state reconstruction codec with expected distortion at most \(1.5\) achieves verification success above \(41/48\).
- A pairwise-blind encoder guarantees perfect execution across all 30 labeled hypergraphs.

The experiment must also be rejected as a communication result if the verifier can freely inspect private tool states or repeatedly test candidate certificates before committing.

## 6. Ideal public benchmark

**[Boolean Pythagorean Triples — University of Texas at Austin](https://www.cs.utexas.edu/~marijn/ptn/)**

This is a particularly close real verification problem. The official benchmark concerns two-colorings and monochromatic Pythagorean triples, with publicly available proof material and extremal partitions.

- **Extension:** Give the sender a proposed coloring and require it to communicate a compact violating triple to a remote verifier.
- **Independent statistical unit:** Independently generated coloring or independently sampled search subproblem, grouped by originating search instance.
- **Exact metric:** The nominated triple satisfies \(a^2+b^2=c^2\) and is monochromatic under the authoritative coloring.
- **Graded metric:** Fraction of successful verification stages, including arithmetic admissibility and color agreement.
- **Critical validation:** Compare the cost of certificate discovery against state reconstruction, including encoder computation and complete transmitted indices.

The scaling question is whether real verification hypergraphs contain enough alternative witnesses to preserve a certificate-coding advantage at practical bit budgets.

---

# Python verification audit

All computations used Python standard-library enumeration and exact integer or rational arithmetic where applicable.

| Verification | Exhaustive coverage |
|---|---|
| Proposal 1 source enumeration | 64 states |
| Proposal 1 linear and OR matrices | 2,080 per class |
| Proposal 1 blind one-bit correlation optimization | 256 sign configurations |
| Proposal 2 source enumeration | 512 states |
| Proposal 2 execution ambiguities | 28,672 per exceptional mode |
| Proposal 2 exceptional modes | 8 |
| Proposal 2 pooled ambiguity graph | 114,688 edges |
| Proposal 3 source enumeration | 128 states |
| Proposal 3 labeled hypergraphs | 30 |
| Proposal 3 linear matrices | 357,760 |
| Proposal 3 OR matrices | 357,760 |
| Proposal 3 certificate erasure verification | All 128 states × 4 masks |

The central linear/OR verification procedure was exhaustive partition scoring. For example, the following is the Python kernel used to evaluate Proposal 3's optimal decoding, with source subsets represented as integers.

```python
from functools import lru_cache

@lru_cache(None)
def score(group):
    exact = [(group & m).bit_count() for m in M]

    graded = max(
        e + max((group & p).bit_count() for p in pairs)
        for e, pairs in zip(exact, P)
    )

    return max(exact), graded
```

Here `M` contains the seven valid-certificate state sets and `P` contains the three possible first-equality tests for each certificate. Each matrix partitions the 128 states into received-message groups. Summing their independently optimized scores and normalizing by 128 or 256 gives the two reported metrics.

This procedure permits nonlinear decoding even when evaluating classical linear encoders.

---

# Research prioritization

| Criterion | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Higher-order marginal matching | Exact | Exact | Exact and fully symmetric |
| Separation from optimal linear coding | +6.25 pp | +1.93 pp | **+37.50 pp** |
| Graded advantage over linear | +3.75 pp | +0.96 pp | **+18.75 pp** |
| Distinctive theoretical phenomenon | Incompatible join sketches | Increasing marginal value | Zero-error existential certificates |
| Main vulnerability | Specialized parity query | Engineered repair ambiguity | Certificate search complexity |
| Recommended priority | 2 | 3 | **1** |

**My recommendation is to advance Proposal 3 as the flagship counterexample**, with Proposal 1 as the relational companion theorem.

Proposal 2 is worth retaining because its noise threshold establishes a different phenomenon. It overturns diminishing-return importance allocation and supplies an unusually clean causal intervention.

The defensible common research claim is that **higher-order execution structure can determine which representation deserves protection, even when source entropy, individual importance, pairwise access, channel conditions, and forward budgets are controlled.** The results establish finite counterexamples to those conventional design heuristics. Formal literature novelty and large-scale benchmark generalization remain to be established.