# R38-REV — Independent hostile blind review

## 1. Executive decision

**`ZERO_ADVANCE_RECOMMENDED`**

All seven candidates contain reproducible mathematical results. None earns admission under the four-axis research gate. The strongest surviving contribution is Blind-1’s finite separation between classes of mergeable representations. Its experimental justification is substantially weakened by a four-test sketch that requires exactly the same transmitted bits and comes within **0.2703 percentage points** of the reported optimum.

Several other candidates collapse against elementary baselines that I independently constructed and evaluated.

| Candidate | Math / NonTriv / Headroom / Falsif | Total | Binding verdict | Primary collapse mechanism | Required CPU compute¹ |
|---|---:|---:|---|---|---|
| Blind-1 | 10 / 6 / 3 / 7 | **26/40** | **DEFER** | Four packed OR tests achieve 963/1,110. Five attain 966 exactly. Severe sparsity sensitivity. | ~15 s per exhaustive symmetric-source sweep |
| Blind-2 | 8 / 2 / 1 / 4 | **15/40** | **KILL** | Exact posterior planner and twelve experts exhaust the witness. Physical gate semantics remain unvalidated. | ~38 s for all additive searches |
| Blind-3 | 9 / 3 / 2 / 7 | **21/40** | **KILL** | Newly identified six-motif integer threshold achieves the exact 16-state optimum. | ~16 s for principal enumeration |
| Blind-4 | 9 / 2 / 1 / 5 | **17/40** | **KILL** | A shortage-sign rule is exactly optimal. Fraction-served advantage over additive falls to 0.652 pp. | <1 s |
| Blind-5 | 9 / 5 / 2 / 6 | **22/40** | **DEFER** | A small cardinal-utility perturbation or one-unit availability transfer eliminates all lottery headroom. | ~152 s for combined exhaustive menu audit |
| Blind-6 | 9 / 2 / 2 / 5 | **18/40** | **KILL** | A two-link scalar comparison reaches within 0.211 pp. A separable analytical index is exact. | <1 s |
| Blind-7 | 9 / 3 / 3 / 7 | **22/40** | **KILL** | Endpoint-preserving midpoint sampling dominates both designs. Elementary Lloyd quantization reaches 0.16700 risk. | Seconds |

¹ Approximate observed cleanroom runtimes for synthetic verification, using standard-library Python. These exclude dataset acquisition, parsing, training and resampling.

### Integrity and verification scope

- All numerical experiments were conducted using `python3 -B` from `/tmp`, with in-memory integer arithmetic and `fractions.Fraction`. NumPy and SciPy were unavailable in the supplied environment.
- No local or external dataset records were accessed. No files were written.
- Public literature and dataset **metadata** were checked using web sources. I independently distinguished verified papers from citations whose relevance was overstated.
- Every real-data headroom assessment below is prospective. There are no purported empirical results on the named datasets.
- I did not use proposer identities, historical rankings or information outside the supplied blind dossiers to identify candidates.

The distinctions between mathematical correctness, research novelty, and prospective empirical value are binding throughout this review.

---

# 2. Independent mathematical and adversarial audits

## Blind-1 — Non-distributive merge algebras

**Score: 10/10 + 6/10 + 3/10 + 7/10 = 26/40 — DEFER**

### A. Mathematical verification

**The closure representation theorem is correct.**

For a deterministic union-homomorphic encoder, define

\[
C(X)=\bigcup\{Y:e(Y)=e(X)\}.
\]

Finite union preservation and idempotence imply \(e(C(X))=e(X)\). Extensivity, monotonicity and idempotence follow. The fixed points therefore form an intersection-closed family containing the full edge set.

Conversely, any such closure gives

\[
C(C(X)\cup C(Y))=C(X\cup Y).
\]

This establishes the proposed search space for reachable deterministic states.

I independently enumerated families in ascending mask order, enforcing closure under all previously introduced intersections. I evaluated each family using weighted coordinatewise Bayes decoding and tested distributivity and modularity directly.

| Number of states | Recomputed families |
|---:|---:|
| 1 | 1 |
| 2 | 63 |
| 3 | 602 |
| 4 | 3,451 |
| 5 | 15,190 |
| 6 | 57,015 |
| 7 | 187,997 |
| 8 | 553,283 |
| **Total** | **817,602** |
| **Vertex-permutation orbits** | **35,967** |

The entire principal enumeration reproduces.

| Constraint | Correct answers / 1,110 | Verification |
|---|---:|---|
| Unrestricted | **966** | Exact |
| Modular | **966** | Exact |
| Next distinct score | 963 | Exact |
| Connectivity-partition factorization | 949 | Exact |
| At most seven states | 937 | Exact |
| Distributive | 927 | Exact |
| Three OR registers | 927 | Exact |
| Fully symmetric | 858 | Exact |

The winning family is exactly the stated family. The uniform independent-edge control also reproduces at \(354/384\).

The supported source indeed has 14 distinct connectivity answers. Four bits are necessary for exact answer reproduction on that support.

### B. Lethal counterexample — packed OR sketches

The dossier compares the winning algebra against three independently stored OR registers. That comparison leaves a much stronger elementary construction unexplored.

For a public collection of masks \(T\), define

\[
\phi_T(X)_j=\mathbf 1\{X\not\subseteq T_j\}.
\]

These are elementary OR tests and satisfy

\[
\phi_T(X\cup Y)=\phi_T(X)\lor\phi_T(Y).
\]

Only reachable test vectors need to be transmitted.

My independent search found the following.

| Public test masks | Reachable internal vectors, as integers | Transmitted bits | Score |
|---|---|---:|---:|
| \(11,21,33,39\) | 0, 3, 5, 6, 7, 13, 14, 15 | 3 | **963** |
| \(5,11,19,33,39\) | 0, 7, 9, 14, 15, 27, 29, 31 | 3 | **966** |

Each sketch has eight reachable internal vectors. A fixed three-bit enumeration suffices for transmission. At a merger, unpack, OR and repack. Alternatively, implement the entire operation with the same 192-bit join-table allocation.

The four-test sketch loses only

\[
\frac{966-963}{1110}=0.00270270.
\]

**This satisfies the dossier’s own ordinary-summary proximity kill criterion.**

The five-test construction is a representation of the winning algebra itself. This does not invalidate its algebraic separation from distributive lattices. It shows that ordinary OR operations with reachable-state packing already implement its purportedly distinctive mechanism.

More generally, fixed points can be generated by their meet-irreducible members. Consequently, packed containment tests are a natural baseline family.

### C. Direct-answer attack

I additionally optimized unconstrained centralized three-bit semantic quantization using exact subset dynamic programming over the 14 answer profiles. An optimal set of eight reconstruction masks is

\[
\{0,2,4,11,21,38,56,63\}.
\]

It attains

\[
\boxed{1030/1110=92.7928\%}.
\]

This exceeds the mergeable optimum by **5.766 pp**.

It is inadmissible when intermediate nodes must operate exclusively on compressed states. It establishes the concrete price of the merge requirement and makes verification of a genuinely distributed deployment essential.

### D. Distributional fragility

I repeated exhaustive optimization under independent edges at several probabilities.

| Edge probability | Unrestricted advantage over distributive | Advantage over partition-factorized |
|---:|---:|---:|
| 0.01 | 0.0065 pp | 0.0067 pp |
| 0.05 | 0.1470 pp | 0.1702 pp |
| 0.10 | 0.4779 pp | 0.4779 pp |
| 0.15 | 0.6984 pp | 0.2489 pp |
| 0.20 | 1.3899 pp | 0.0341 pp |
| 0.25 | 1.0213 pp | 0 |
| 0.30–0.50, tested increments of 0.05 | 0 | 0 |

None of these independent-edge controls clears the proposed 1.5 pp distributive advantage.

The source witness also excludes the empty graph. Adding just 15 units of empty-graph mass to the original 185 reduces the advantage over the best partition summary to **0.1667 pp**.

The [official SocioPatterns description](https://sociopatterns.org/datasets/hypertext-2009-dynamic-contact-network/) confirms approximately 110 participants, 20-second intervals and roughly 2.5 days. A participant-disjoint four-person design permits only about 27 disjoint groups. Repeated temporal windows cannot be counted as independent participant replications.

Selecting unusually active groups or conditioning on nonempty windows would materially redefine the source distribution.

### E. Prior-art collision

The cited [Xu 2026 paper](https://arxiv.org/abs/2606.16592) is genuine and does study closure-based semantic distortion. Its fixed rollback closure differs from optimizing a finite merge algebra.

Closer omitted foundations include:

- [Agarwal et al., Mergeable Summaries](https://researchportal.hkust.edu.hk/en/publications/mergeable-summaries/), which establishes the general mergeability setting.
- [Cohen et al., One Attack to Rule Them All](https://arxiv.org/abs/2411.06370), which explicitly studies union-composable sketching maps.
- [Formal concept analysis and closure systems](https://iccl.inf.tu-dresden.de/w/images/3/37/03_closure_systems.pdf), which supplies the underlying closed-set representation.

**Surviving contribution:** an exact finite distortion separation for a carefully weighted graph source, including the surprising advantage of retaining information beyond the connectivity partition. This may support a useful theoretical paper if generalized.

### F. Cheapest falsification test

Before undertaking any larger study, compare train-selected unrestricted closures against packed four-test OR sketches, singleton-plus-overflow summaries, and partition-factorized codes. Include empty windows and report unconditional scores.

The synthetic four-test counterexample already defeats the proposed ordinary-baseline margin.

**Binding verdict: DEFER.** The separation is mathematically real. The proposed empirical admission case is insufficient.

---

## Blind-2 — Kinodynamic route commitment

**Score: 8/10 + 2/10 + 1/10 + 4/10 = 15/40 — KILL**

### A. Channel and posterior verification

For any omitted coordinate of a quartet, summing over that sign cancels the fourth-order interaction. I explicitly enumerated all quartet outcomes for every law parameter and verified uniform three-coordinate marginals.

With independent recovery probability \(r\), the conditional buffered sign mean is

\[
\mathbb E[Y\mid E]=r+(1-r)E.
\]

Therefore

\[
\mathbb E[Y_A Y_B\mid L,h]
=r^2+(1-r)^2hL_1L_2.
\]

This is correct when the robot retains the **early** probe outcomes.

The claimed additive optimum is also reproducible under the interpretation that the source coordinates are the eight geometries and the channel context includes the observed probe signs.

For completeness, I optimized additive policies by enumerating every possible ordering of the eight source contexts. Given an ordering, each channel column selects its best prefix. This searches all binary threshold policies of the specified additive form, including constant decisions.

| Buffer | Source | Optimal additive | Joint | Joint − additive |
|---:|---:|---:|---:|---:|
| 0 | 0.500000 | 0.586034 | 0.686243 | 10.0208 pp |
| 1 | 0.501610 | 0.572341 | 0.652033 | 7.9692 pp |
| 2 | 0.506564 | 0.562266 | 0.623037 | 6.0772 pp |

At zero buffer, the exact joint and additive values are respectively

\[
\frac{235347}{342950},\qquad
\frac{401961}{685900}.
\]

All 40,320 source orderings were evaluated at each buffer setting.

### B. Observation-model ambiguity

If the local interface exposes only whether each probe has arrived by commitment, early and recovered packets are indistinguishable. Then

\[
\mathbb E[E\mid Y=+1]=\frac{1-r}{1+r},
\qquad
\mathbb E[E\mid Y=-1]=-1.
\]

Reintegrating the posterior produces the following joint scores.

| Buffer | Early indicators retained | Buffered indicators only |
|---:|---:|---:|
| 0 | 0.686243 | 0.686243 |
| 1 | 0.652033 | 0.625328 |
| 2 | 0.623037 | 0.584577 |

The distinction costs **3.846 pp** at buffer two.

Early arrival timestamps are locally observable under a suitable implementation. That implementation must be explicitly specified.

There is a second ambiguity. If \(x\) in an additive baseline already contains the posterior variables \(x_i\), a sufficiently expressive \(f(x)\) can compute the entire joint decision. The information partition has to be fixed before the comparison.

### C. Lethal analytical planner

Expand the proposed advantage:

\[
2\Delta=x_2+x_3+x_1x_2-x_1x_3.
\]

This is a four-term arithmetic circuit.

The claimed XOR obstruction is valid for additive scores in the individual posterior coordinates. It supplies no obstacle to this elementary polynomial.

I independently reproduced exactly **12 strict optimal action patterns** at each buffer.

A four-expert bank that chooses among \(+s_2,-s_2,+s_3,-s_3\) achieves:

| Buffer | Four experts | Exact joint |
|---:|---:|---:|
| 0 | 0.657895 | 0.686243 |
| 1 | 0.633726 | 0.652033 |
| 2 | 0.611747 | 0.623037 |

Even the four-expert residual is only **1.129 pp** at buffer two. Twelve experts or the analytical circuit eliminate it completely.

The proposed 856-bit frame arithmetic is correct. The 6,859 law identifiers require only 13 bits under a public enumeration. The oversized field does not establish an algorithmic difficulty.

### D. Mechanistic and prior-art attack

The main unresolved issue is whether an actual maneuver-feasibility model yields the proposed Boolean payoff circuit. The dossier presents \(Q_\pm\) directly. It does not derive that payoff from vehicle dynamics, gate states, occlusion and collision-free deadlines.

The [Swiss Dwellings metadata](https://zenodo.org/records/7070952) confirms 42,207 apartments and 3,093 buildings. It supplies geometry. Gate state, channel dependence, commitment deadlines and robot dynamics must all be introduced separately.

Closer literature includes:

- [Nikolova and Karger, Route Planning under Uncertainty](https://cdn.aaai.org/AAAI/2008/AAAI08-154.pdf), treating partially revealed route conditions.
- [Risk-Averse Traversal of Graphs with Stochastic and Correlated Edge Costs, 2025](https://arxiv.org/abs/2505.13674), already combining correlated uncertainty, physical maps and actionable route selection.
- The supplied [2026 intersection-coordination paper](https://arxiv.org/abs/2604.09351) concerns signed-network opinion dynamics. It offers limited support for the claimed posterior-planning novelty.

The actual witness is a single-agent Bayesian decision problem with private remote outcomes. The remote nodes do not optimize competing policies, which substantially weakens the Dec-POMDP analogy.

### E. Cheapest falsification test

Implement the exact conditional expectation planner and twelve-expert lookup before processing floor plans.

The witness yields **zero gain** over the first required analytical baseline. On larger graphs, compare against matched-budget Monte Carlo posterior rollouts and exact small-graph dynamic programming.

**Binding verdict: KILL.** A valid higher-order channel example survives. No unresolved learning problem has been established.

---

## Blind-3 — Finite-memory semantic compilation

**Score: 9/10 + 3/10 + 2/10 + 7/10 = 21/40 — KILL**

### A. Independent enumeration

I generated all 256 input words, their eight motif indicators, all decoder masks, and all unordered decoder pairs. Layered widths were computed by counting distinct residual truth tables after each prefix length.

| Claim | Recomputed result |
|---|---|
| Distinct answer profiles | 94 |
| Full answer widths | \(1,2,4,8,16,32,60,96,94\) |
| Unconstrained optimum | 725 errors |
| Optimal decoder pairs, integer masks | \((18,104),(22,72)\) |
| Optimal partitions modulo complementation | 2 |
| Both optimal maximum widths | 17 |
| Proposed single flip | 726 errors |
| Flipped widths | \(1,2,4,8,14,16,10,4,2\) |

Neither optimal decoder pair has any encoder-indifference words. This makes the 17-state obstruction particularly clean.

Since all errors are integral, excluding every 725-error encoder and exhibiting a 726-error width-16 encoder proves the constrained optimum.

The exact score is

\[
1-\frac{726}{4096}=0.82275390625.
\]

I found **11** distinct single-word flips attaining 726 with the first decoder pair.

### B. Baseline replication

| Baseline | Weighted errors |
|---|---:|
| No message | 1,170 |
| Real-centroid raw-MSE optimal one-bit VQ | 1,018 |
| Raw/answer parity | 837 |
| Bigram counts and endpoints | 780 |
| Two realizable answer prototypes | 739 |
| Signed ternary vote, width ≤16 | 737 |
| Arbitrary four-probe Boolean rule | 736 |
| Bigram counts, endpoints and first/last positions | 727 |
| Claimed compiled result | **726** |

I also verified the negative control:

\[
\Delta S_{\mathrm{KO}}=\frac{319}{10240}
=0.03115234375.
\]

For Markov agreements \(0.4,0.5,0.6,0.7\), my results were respectively

\[
0.02768832,\quad 0.03115234,\quad
0.02891808,\quad 0.02144197.
\]

The knockout establishes sensitivity to within-stratum ordering. It does not identify a unique advantage of the compilation method.

There is an additional raw-VQ qualification. If reconstruction symbols must themselves be binary, raw squared error equals Hamming error. The optimal binary prototypes `00000000` and `01111111` yield **836 semantic errors** with their nearest-prototype decision and width five. The reported 1,018 comparison depends on allowing real-valued centroids.

### C. Decisive new counterexample — elementary threshold vote

I found the following six-motif rule:

\[
\boxed{
f_{\rm small}(x)=
\mathbf 1\{
2Y_{001}-2Y_{011}+3Y_{100}
-3Y_{101}-3Y_{110}-Y_{111}\ge -2
\}.
}
\]

Using the original decoder, independent exhaustive evaluation gives

\[
\boxed{E=726}
\]

with widths

\[
(1,2,4,8,14,16,11,4,2).
\]

It differs from the unconstrained optimum only on `01100000`.

This rule is realizable under exactly the same mutable register and layered ROM allocation. No raw trace, motif bitmap or extra runtime register needs to be stored once its transitions are compiled.

A still smaller five-motif rule,

\[
2Y_{001}-3Y_{011}+2Y_{100}
-2Y_{101}-3Y_{110}\ge-2,
\]

achieves **727 errors using only 15 states**.

The dossier’s restriction to ternary coefficients was consequential. Admitting coefficients of magnitude three completely removes the performance separation.

The hard-state mechanism itself costs

\[
\frac{726-725}{4096}=0.00024414,
\]

or **0.0244 pp**. That is more than twelve times smaller than the proposed 0.003 elementary-summary threshold.

### D. Architectural qualification

The stated ROM accounting is correct for externally clocked layers:

\[
8\cdot16\cdot2\cdot4=1024\text{ bits}.
\]

The model is a fixed-length, time-varying branching program. If the sender must maintain its own position counter within the four mutable bits, the stated width certificate alone is insufficient. That distinction must remain explicit.

### E. Prior art and dataset

The closest omitted work is [Error Bounded Exact BDD Minimization in Approximate Computing](https://ag-rn.tzi.de/doc/konf/2017ISMVL_EBEBM.pdf). It already studies finding compact Boolean approximations under error constraints.

Additional relevant foundations include [Merhav’s 2024 finite-state lossy compression study](https://arxiv.org/abs/2401.01779) and [van Hoeve’s 2024 decision-diagram tutorial](https://optimization-online.org/wp-content/uploads/2024/09/DD_TutORial_2024.pdf).

The supplied 2026 references are genuine. [Prime Accessible Deterministic Automata](https://arxiv.org/abs/2610.13274) addresses automaton classification, while [The CNF Encoding Complexity of Boolean Functions](https://arxiv.org/abs/2611.05614) addresses clause complexity. Neither establishes novelty for weighted approximate branching-program synthesis.

The [BPI 2018 institutional dataset description](https://research.tue.nl/en/datasets/bpi-challenge-2018/) confirms 43,809 applications over three years. The mapping from real administrative events into a length-eight binary motif task remains a major discretionary modeling choice.

### F. Cheapest falsification test

Run the explicit six-motif rule through residual-table minimization. It ties the claimed optimum immediately.

A future study would have to demonstrate a meaningful frontier across several trace lengths and hardware budgets against small integer threshold synthesis and approximate decision diagrams.

**Binding verdict: KILL.** The width obstruction is valid and mathematically neat. The claimed advantage over elementary summaries is exactly zero.

---

## Blind-4 — Reserve placement before uncertain matching

**Score: 9/10 + 2/10 + 1/10 + 5/10 = 17/40 — KILL**

### A. Independent channel verification

Writing \(p=(1+r)/2\), \(q=1-p\), a buffered triple with \(k\) delivered offers has probability

\[
P_h(z)=p^kq^{3-k}+h(-1)^{3-k}q^3.
\]

I verified normalization and every one- and two-packet marginal directly. The third-order dependence survives recovery.

I enumerated all 64 masks, computed maximum-cardinality matching by reachable request subsets, and optimized all 24 source orderings for additive policies.

### B. Primary and secondary objectives

| Buffer | Source | Additive | Joint | Joint − additive |
|---:|---:|---:|---:|---:|
| 0 | 0.508594 | 0.556702 | 0.604811 | 4.8109 pp |
| 1 | 0.571634 | 0.610774 | 0.649914 | 3.9140 pp |
| 2 | 0.634982 | 0.665798 | 0.696614 | 3.0816 pp |

The primary witness reproduces.

Now replace the all-or-nothing objective with the fraction of requests served.

| Buffer | Source | Additive | Joint | Joint − additive |
|---:|---:|---:|---:|---:|
| 0 | 0.833203 | 0.844305 | 0.855407 | 1.1102 pp |
| 1 | 0.861268 | 0.869894 | 0.878521 | 0.8627 pp |
| 2 | 0.886561 | 0.893085 | 0.899609 | **0.6524 pp** |

At buffer two, even the advantage over source-only falls to **1.3048 pp**.

The effect survives qualitatively, but most of its magnitude derives from the all-or-nothing objective.

### C. Exact shortage baseline

For a district with parameter \(h\),

\[
P_h(N\le1)=q^3+3pq^2+2hq^3.
\]

Consequently, higher \(h\) means higher probability of fewer than two available local offers.

Consider the elementary rule:

> Place the reserve in the district associated with the positive triple parameter. Break zero-parameter ties arbitrarily.

I verified this rule across every context, every law and all three buffer levels, for both objectives.

| Topology | Complete matching regret | Fraction-served regret |
|---|---:|---:|
| Local | **0** | **0** |
| Cross-district | **0** | **0** |

The topology is unnecessary for selecting the action in this witness.

Hall-deficiency arguments can produce larger graphs where bounded-radius heuristics fail. Such examples still leave exact matching, augmenting-path algorithms and scenario-based recourse available.

### D. Pooling and frame audit

The 648-bit frame adds correctly.

If each of the six messages could carry the entire pooled offer summary, buffer-two success becomes

\[
1-(0.42)^6\mathbb E[1-h^2]
=0.9961576777792.
\]

This confirms the claimed **99.62%** pooling ceiling.

Pre-launch pooling requires access to distributed offers. It is admissible only if the underlying system permits that access and accounts for its acquisition. Under the specified private-offer contract, it serves as an architectural sensitivity test.

### E. Literature and external validity

The [UCI Porto Taxi description](https://archive.ics.uci.edu/dataset/339/taxi%2Bservice%2Btrajectory%2B) explicitly describes each record as a completed trip. Rejections, unavailable drivers, missed requests and reserve actions are missing.

Closer omitted work includes:

- [Matching Drivers to Riders: A Two-Stage Robust Approach](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.APPROX/RANDOM.2021.12).
- [Pollner, Saberi and Wikum, Optimal Rounding for Two-Stage Bipartite Matching, 2025](https://arxiv.org/abs/2510.20153).
- [Liu, Liu and Qi, Recommend-to-Match with Random Supply Rejections, 2025](https://arxiv.org/abs/2510.19122), which directly treats uncertain supplier participation before final matching.

The cited [Lee and Singla paper](https://www.cs.cmu.edu/~ssingla/papers/LS-IPCO17-TwoStageMatching.pdf) concerns competitive matching under batch arrival. The November 2026 [cloud-edge contract paper](https://www.alphaxiv.org/abs/2611.20810) was identifiable through a secondary abstract record. Its primary arXiv pages were inaccessible during this review.

The taxi-specific contribution is therefore particularly difficult to identify independently of the imposed simulator.

### F. Cheapest falsification test

Evaluate the scalar shortage rule before downloading Porto Taxi. Its regret is exactly zero. The secondary scoring experiment also demonstrates material effect-size contraction.

**Binding verdict: KILL.**

---

## Blind-5 — Incentive-compatible randomized decision menus

**Score: 9/10 + 5/10 + 2/10 + 6/10 = 22/40 — DEFER**

### A. Independent exhaustive verification

For every one-to-four-row deterministic menu, I evaluated the 24 sender utilities and receiver rewards using integers. I evaluated both receiver-favorable and receiver-adverse sender indifference.

The menu count is correct:

\[
\sum_{k=1}^{4}\binom{64}{k}=679120.
\]

| Mechanism | Weighted correct answers / 720 | Accuracy |
|---|---:|---:|
| Best deterministic, favorable ties | 601 | 83.4722% |
| Best deterministic, adverse ties | 600 | 83.3333% |
| Proposed lottery | 617.875 | 85.8160% |
| Cooperative ceiling | 619 | 85.9722% |

The lottery has strictly unique sender choices at every type. The minimum unnormalized utility margin is \(20/16=1.25\).

The stated advantage over favorable-tie deterministic menus is exactly

\[
\frac{9886-16(601)}{16(720)}
=0.0234375.
\]

The cooperative headroom and its 93.75% recovery reproduce.

The uniform-type, uniform-availability control reproduces at \(116/144\), including adverse tie handling for an appropriate deterministic menu.

### B. Auxiliary baseline checks

I independently obtained:

| Cooperative baseline | Best result |
|---|---:|
| Two adaptive comparisons | \(608/720=84.4444\%\) |
| Adaptive tree combining comparisons and rank-subset tests | \(610/720=84.7222\%\) |
| Arbitrary summary of two specified ranking positions | \(616/720=85.5556\%\) |

The dossier does not specify the complete 88-test library. I reproduced its numerical headline with an independently constructed rank-feature library. Exact equivalence of the two libraries remains uncertified.

### C. Hostile mechanism analysis

The unique cooperative-optimal deterministic codebook, as an unordered set of binary rows, is

\[
\{000111,100001,110100,111011\}.
\]

These are precisely the proposed menu’s rows before perturbation.

The lottery repairs a very narrow incentive defect. For lexicographic type 20,

\[
x=(3,1,0,2),
\]

the deterministic utilities of rows `111011` and `110100` are 54 and 53. Their receiver rewards are three and five correct pair answers, respectively.

Reducing the first entry of `111011` by probability \(\delta\) lowers its utility by \(36\delta\). The desired switch therefore occurs at

\[
\delta>\frac1{36}.
\]

The proposed \(\delta=1/16\) works.

A smaller perturbation, \(\delta=1/32\), gives a strictly incentive-compatible menu scoring

\[
\frac{9895}{11520}=85.8941\%.
\]

This uses five local random bits and the same two-bit report. Thus the proposed lottery is not optimal if local random precision may increase by one bit.

Under the original four-random-bit restriction, I independently confirmed the proposed entry is the best strict single-entry, one-grid-step perturbation of the cooperative-optimal codebook.

### D. Decisive robustness counterexamples

The mechanism’s central vulnerability is unobserved cardinal utility.

Keep all ordinal rankings unchanged and transform the four equally spaced utility levels from

\[
(0,100,200,300)
\]

to

\[
\boxed{(0,102,203,300)}.
\]

The original deterministic codebook now achieves

\[
\boxed{619/720}
\]

with strict sender choices. This is the cooperative ceiling. **No randomized menu can improve upon it.**

A second independent knockout preserves the sum of the availability weights.

\[
(18,5,35,2,30,1)
\longrightarrow
\boxed{(18,5,34,3,30,1)}.
\]

Again the deterministic menu obtains 619/720 with strict choices.

The original lottery still attains 9886/11520 under these two interventions. It consequently becomes inferior to deterministic reporting.

Further checks with less evenly spaced utilities also reverse the claimed ordering.

| Utility levels | Fixed deterministic codebook | Proposed lottery |
|---|---:|---:|
| \((0,1,2,3)\), favorable ties | 83.4722% | 85.8160% |
| \((0,1,3,4)\) | 84.7222% | 84.4792% |
| \((0,2,3,4)\) | 85.5556% | 85.4080% |
| \((0,1,9,10)\) | 82.2222% | 81.9792% |

If the proposed lottery is realized before reporting, its two deterministic realizations obtain 601 and 600 under favorable ties. Their weighted mixture gives \(600.9375/720\), slightly below the reoptimized deterministic ceiling of 601/720. The qualitative knockout is correct.

### E. Prior-art collision

A particularly important omission is [Le Treust and Tomala, Point-to-Point Strategic Communication](https://arxiv.org/abs/2010.12480). It explicitly includes decoder commitment, strategic encoders and distinct distortion functions.

Other close sources are:

- [Kováč and Mylovanov, Stochastic Mechanisms in Settings Without Monetary Transfers](https://www.sciencedirect.com/science/article/abs/pii/S0022053108000902).
- [Kleiner, Optimal Delegation in a Multidimensional World](https://arxiv.org/abs/2208.11835).
- [Lahr and Niemeyer, Extreme Points in Multi-Dimensional Screening](https://arxiv.org/abs/2412.00649), treating linear utility and mechanisms with and without transfers.

The supplied [December 2026 auction paper](https://arxiv.org/abs/2612.38988) is genuine but involves monetary mechanisms and a substantially different objective.

The remaining contribution is a clean finite-alphabet construction demonstrating a strict lottery advantage under specified cardinal preferences, mismatched query weighting and a hard message budget.

### F. External validity and cheapest test

[Kamishima’s SUSHI dataset](https://www.kamishima.net/sushi/) supplies ranking responses and separate five-level score information. It does not directly observe participants strategically selecting the proposed menu under binding availability probabilities.

A ranking alone cannot identify whether participants use the first or second cardinal transformation above.

The cheapest falsification test is already decisive. Recompute the cooperative headroom after the small order-preserving perturbation. It becomes zero, triggering the proposed robustness kill condition.

**Binding verdict: DEFER.** The finite IC witness deserves preservation as a mechanism-design example. A real-data research program requires independently identified utility and availability assumptions.

---

## Blind-6 — Pose-graph reference selection

**Score: 9/10 + 2/10 + 2/10 + 5/10 = 18/40 — KILL**

### A. Exact verification

I enumerated tracker outcomes and the 32 relative-edge delivery masks conditional on each tracker sign. I checked the reliability expression against direct connectivity enumeration.

The resulting scores are:

| Buffer | Source | Additive | Joint | Joint − additive |
|---:|---:|---:|---:|---:|
| 0 | 0.217773 | 0.256288 | 0.294803 | 3.8515 pp |
| 1 | 0.256163 | 0.290822 | 0.325482 | 3.4659 pp |
| 2 | 0.299656 | 0.330163 | 0.360670 | 3.0507 pp |

The path-overlap example is correct:

\[
1-(1-2^{-3})^2=\frac{15}{64}=0.234375,
\]

whereas the common-first-edge case gives

\[
\frac12\left[1-(1-2^{-2})^2\right]
=\frac7{32}=0.21875.
\]

These calculations establish that multiplying marginal path probabilities can mishandle common edges.

### B. Decisive analytical simplification

Rewrite the stated function as

\[
F(d,e)=(p+e)
\left[p+p^2(1-p)+(1-p)d+pd^2\right].
\]

Exchanging references changes \((d,e)\) to \((-d,-e)\). Subtraction gives

\[
F(d,e)-F(-d,-e)
=
2\left[p(1-p)d+e\left(p+p^2(1-p)+pd^2\right)\right].
\]

The late-recovery term multiplies the difference by a positive factor. Hence the optimal reference decision is exactly

\[
\boxed{
A\quad\Longleftrightarrow\quad
e+\frac{(1-p)d}{1+p(1-p)+d^2}>0.
}
\]

This is a sum of two scalar link indices.

There are only **four strict optimal action patterns** over the four source contexts at each buffer.

### C. Even weaker heuristics suffice

I tested a first-order linearization obtained by removing the \(d^2\) term, and also a heuristic that ignores the entire first layer and uses only the sign of \(e\).

| Buffer | Joint optimum | Linearized rule | Reference-side link only | Regret of link-only |
|---:|---:|---:|---:|---:|
| 0 | 0.294803 | 0.294765 | 0.291324 | 0.3479 pp |
| 1 | 0.325482 | 0.325468 | 0.322731 | 0.2751 pp |
| 2 | 0.360670 | 0.360620 | 0.358563 | **0.2107 pp** |

The linearized rule’s worst observed regret is approximately **0.0051 pp**.

Even the link-only rule lies comfortably inside the proposed 0.5 pp heuristic kill threshold.

### D. Channel, pooling and observability

The 472-bit accounting adds correctly.

The six-packet pooled ceiling under the stated law and random guessing on total failure is

\[
1-\frac{15}{16}(0.42)^6
\left(\mathbb E[1-h^2]\right)^2
=0.997478476.
\]

This confirms the 99.75% claim under pre-launch pooled access.

The \(1/16\) disconnected performance assumption requires a uniform unresolved orientation offset and absence of exploitable side information. In a real body-sensor system, neighboring joint orientations and temporally adjacent measurements can constrain that offset.

The [REALDISP metadata](https://archive.ics.uci.edu/dataset/305/realdisp%2Bactivity%2Brecognition%2Bdataset) confirms nine sensors, quaternion measurements and just 17 participants. It does not independently establish the assumed disconnected-graph uncertainty.

### E. Prior-art collision

[Provan’s 1986 complexity result](https://epubs.siam.org/doi/10.1137/0215050) establishes worst-case source-sink reliability hardness. It provides no practical lower bound for the supplied five-vertex graph.

Closer omitted work includes:

- [Anchor Selection for SLAM Based on Graph Topology and Submodular Optimization](https://doi.org/10.1109/TRO.2021.3078333), directly considering external anchor selection in pose graphs.
- [An Efficient Method for Network Connectivity Reliability Computation Considering Correlation of Components, 2025](https://www.sciencedirect.com/science/article/pii/S0951832025000080).

The cited [CoSphere-SLAM paper](https://arxiv.org/abs/2611.22235) is genuine, although panoramic multi-agent SLAM is comparatively remote from this finite reliability selection problem.

### F. Cheapest falsification test

Use the reference-side link indicator alone. It passes the proposed lethal-baseline proximity criterion at every buffer. The derived separable index removes the remaining regret entirely.

**Binding verdict: KILL.**

---

## Blind-7 — Delocalized domain walls

**Score: 9/10 + 3/10 + 3/10 + 7/10 = 22/40 — KILL**

### A. Exact posterior verification

I enumerated all 512 trajectories, assigning integer mass

\[
w(S)=3^{8-\sum W_i}.
\]

The total mass is 131,072. All 512 answer vectors are distinct.

For a message cell of total mass \(n\), with positive mass \(a_j\) for query \(j\), the contribution to unnormalized posterior Brier risk is

\[
\sum_{j=1}^{45}\frac{a_j(n-a_j)}{n}.
\]

I evaluated this expression with exact fractions.

| Quantity | Compact | Dispersed |
|---|---:|---:|
| Adjacent-transition Brier risk | \(63/340\) | \(63/340\) |
| Opposite-endpoint numerator over 2,601,000 | 519,556 | 540,556 |
| Full Brier risk | \(42869/216750\) | \(22279/108375\) |
| One-wall conditional limit | \(19/144\) | \(11/72\) |
| Independent-transition control, \(\epsilon=1/2\) | \(7/30\) | \(7/30\) |

I reproduced the equality of message masses and posterior probability/transition-count spectra.

The three principal gaps reproduce exactly:

\[
\Delta_{\rm opposite}=\frac7{867},
\qquad
\Delta_{\rm full}=\frac{563}{72250},
\qquad
\Delta_{\rm one-wall}=\frac1{48}.
\]

### B. Direct-answer floor

The 45-query answer vectors for two trajectories differing at \(d\) epoch positions have Hamming distance

\[
d+d(9-d)=d(10-d).
\]

The minimum nonzero distance is nine.

Using independent posterior draws, the normalized Brier risk is bounded below by one tenth of the posterior collision deficit. The eight highest-prior trajectories carry mass 26,244. Thus

\[
R\ge
\frac{1}{10}\left(1-\frac{26244}{131072}\right)
=\frac{26207}{327680}.
\]

The claimed lower bound is valid, although loose.

The one-wall pair sums also independently reproduce at 190 versus 220.

### C. MAP qualification

The reported MAP numerators require a particular resolution of tied whole-trajectory MAP reconstructions.

I obtained:

| Decision convention | Compact numerator | Dispersed numerator |
|---|---:|---:|
| Lexicographically first whole-trajectory MAP | 976,480 | 1,014,220 |
| Uniformly randomized MAP ties | 915,620 | 982,770 |
| Best query-loss choice among MAP trajectories | 847,960 | 945,200 |
| Individually optimal binary query decisions | 824,840 | 903,040 |

All use the common opposite-endpoint denominator of 2,601,000.

The provided figures are reproducible. They are not unique MAP risks without a tie convention.

### D. Decisive baseline search

I exhaustively searched every three-epoch raw sampling pattern, every four-bond parity pattern and the endpoint-preserving parity family up to complementary equivalence.

| Three-bit representation | Aggregate Brier risk ↓ |
|---|---:|
| Dispersed parity | 0.205573 |
| Compact parity | 0.197781 |
| **Endpoints plus midpoint \(S_0,S_4,S_8\)** | **0.179131** |
| Optimal raw epochs \(S_1,S_4,S_7\) | **0.171648** |
| Elementary eight-centroid Lloyd code | **0.167001** |

The midpoint result is especially damaging because it preserves both endpoint observations and the original four-bond budget:

\[
A=\{1,2,3,4\},
\qquad
\bigoplus_{i\in A}W_i=S_0\oplus S_4.
\]

Its exact risk is

\[
\frac{77653}{433500}.
\]

The optimized raw-epoch result reproduces the dossier’s \(24223/141120\).

Finally, starting from that raw-epoch partition, I alternated exact weighted centroid calculation with nearest-centroid reassignment in the 45-dimensional binary answer space. Seven improving iterations produced

\[
\boxed{
R=\frac{1603772946321}{9603365601280}
\approx0.167001134.
}
\]

This is a feasible three-bit codebook, with its fixed decoder parameters installed in advance, and no per-record supplementary information. Global Lloyd optimality is unnecessary for the counterexample.

It improves on compact parity by approximately **3.078 pp** in normalized Brier risk, nearly four times the proposed compact-versus-dispersed gap.

### E. What the construction actually establishes

The compact design is optimal within the specific four-bond, three-membership-change restriction, up to reflection. I verified that restriction separately.

The unrestricted endpoint-preserving design is substantially better. There is no demonstrated operational reason to require three membership changes.

The genuine insight is that equal posterior mass spectra and equal local risks need not imply equal loss under a structured global query family. The one-wall derivation provides an elegant witness for that statement.

The stronger source-coding claim fails.

### F. Literature and dataset

The [Dantchev and Rudnick paper](https://arxiv.org/abs/2207.01134) is a genuine analysis of the one-dimensional Ising model under several boundary conditions. It does not establish optimal communication codes.

Closer sources include:

- [Krause and Guestrin, Optimal Nonmyopic Value of Information in Graphical Models](https://ijcai.org/proceedings/2005/0137.pdf), addressing observation subset selection and chain-structured inference.
- [Cosandal and Ulukus, Optimal Source Coding of Markov Chains for Real-Time Remote Estimation, 2025](https://arxiv.org/abs/2511.02803), addressing communication and evolving Markov sources.

The [Sleep-EDF Expanded database](https://physionet.org/content/sleep-edfx/1.0.0/) comprises 197 recordings overall. The proposed 153-recording subset corresponds to the [Sleep Cassette study](https://archive.physionet.org/physiobank/database/sleep-edfx/). That subset distinction should remain explicit.

A real hypnogram requires a predetermined stage binarization, treatment of sleep onset and wake periods, and participant-level weighting. A homogeneous independent-transition model is an especially consequential simplification here.

### G. Cheapest falsification test

Compare against endpoint-plus-midpoint transmission before touching the hypnograms. It wins within the original endpoint and bit constraints.

The raw-epoch and Lloyd results supply two additional independent defeats.

**Binding verdict: KILL.** The posterior-geometry observation survives as a diagnostic theorem. The proposed transmission mechanism does not survive equal-budget optimization.

---

# 3. Binding admission outcome

## `ZERO_ADVANCE_RECOMMENDED`

**0 ADVANCE · 2 DEFER · 5 KILL**

No candidate meets the 28/40 cutoff. Accordingly, no G01–G08 execution checklist or dataset-download authorization is issued.

The two deferred candidates retain identifiable mathematical contributions worth preserving separately.

| Candidate | Contribution worth retaining | Evidence needed for reconsideration |
|---|---|---|
| Blind-1 | Exact advantage of general merge congruences over distributive and connectivity-factorized representations | A scalable separation or robust empirical advantage over packed OR sketches under unconditional, genuinely distributed observations |
| Blind-5 | Strict finite-message randomized-menu advantage under explicit utilities | Independently identifiable cardinal preferences and availability weights, with robust positive cooperative headroom |

## 4. Structural lessons for the next round

### 1. Exact-answer infeasibility is only the first gate

Every relevant direct-answer counting obstruction passed. Several candidates nevertheless lost to inexpensive lossy answer codes.

Future witnesses should establish a quantitative separation against the best feasible **lossy** baseline under the actual message, sender-memory and merger constraints.

### 2. Additive-policy separation is too weak for Layer 2

The three Layer-2 candidates reproduce their advertised additive gaps. Each admits a substantially stronger elementary policy.

| Candidate | Reported buffer-two additive gap | Strongest independently checked elementary competitor | Residual against competitor |
|---|---:|---|---:|
| Blind-2 | 6.077 pp | Four-term posterior decision circuit | **0** |
| Blind-4 | 3.082 pp | Scalar shortage-sign rule | **0** |
| Blind-6 | 3.051 pp | Separable nonlinear link index | **0** |

Strict matching of average reliability is necessary for the intended causal comparison. It does not by itself establish an AI-representation problem.

### 3. Imported mathematical mechanisms need operational necessity

A physical graph, binary trace, ranking or hypnogram can supply realistic inputs while the entire performance advantage remains determined by an imposed simulator.

In particular:

- Floor plans do not establish private gate interaction laws.
- Completed taxi trips do not identify counterfactual offer rejections.
- Ordinal rankings do not identify cardinal incentive margins.
- Body-sensor recordings do not imply uniform disconnected orientation uncertainty.

The imported mechanism must be independently motivated by measurable properties of the application.

### 4. Elementary baseline families must be closed under obvious extensions

The most damaging findings came from extremely small extensions of the supplied baselines:

- Four or five OR tests with reachable-state packing.
- Integer vote coefficients of magnitude three.
- One scalar shortage probability.
- A first-order reliability approximation.
- An endpoint-preserving midpoint observation.
- A small order-preserving cardinal-utility transformation.

These should be standard adversarial tests before requesting any empirical budget.

### 5. Preserve the difference between a theorem and a PhD research program

Blind-1, Blind-3, Blind-5 and Blind-7 all contain interesting exact finite constructions. Those results can be useful even when an associated learning program fails admission.

The decisive requirement for the next round is a surviving, quantitatively meaningful research problem after strong elementary optimization and plausible real-world perturbations.

**Final binding recommendation: `ZERO_ADVANCE_RECOMMENDED`.**