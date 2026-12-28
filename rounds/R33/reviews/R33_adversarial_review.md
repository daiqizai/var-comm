# R33-REV — Independent adversarial review

## 1. Executive verdict

**0 / 7 advance to Phase 4.**

Every candidate has a plausible mathematical observation. None establishes a mechanism that survives its strongest straightforward competing explanation under the proposed information budget.

The most consequential finding comes from **Blind-4**. I independently processed 16 real StatsBomb matches and evaluated competing representations at the proposed bit budgets. A simple compressed query-answer representation beats the proposed hitting-set representation under a common allocation rule.

### Verdict table

Scores are ordered as mathematical soundness, novelty, baseline resistance, and real-data tractability, each out of 10.

| Candidate | Math check | Scores | Total | Verdict | Lethal finding |
|---|---|---:|---:|---|---|
| Blind-1 | PASS | 9 / 4 / 1 / 5 | **19/40** | `DEFER_NEEDS_REDESIGN` | A two-entry scheduling lookup reproduces the entire gain, and the retrieval architecture remains vulnerable to server-side chaining. |
| Blind-2 | PASS | 9 / 2 / 1 / 6 | **18/40** | `DEFER_NEEDS_REDESIGN` | The proposed decoder is established Bayesian partition estimation, and MAP already achieves its optimum on the witness. |
| Blind-3 | PASS | 10 / 2 / 0 / 4 | **16/40** | `KILL` | The nonlinear encoder is exactly an optimal four-codeword quantizer of the final permutation. |
| Blind-4 | PASS | 9 / 4 / 2 / 9 | **24/40** | `DEFER_NEEDS_REDESIGN` | Real matching data exhibit the phenomenon, but a compressed answer bitmap matches or beats the proposed representation. |
| Blind-5 | FLAWED | 7 / 2 / 0 / 5 | **14/40** | `KILL` | The claimed losses require additional independence and deadline assumptions, and the corrected toy problem is solved by a channel lookup. |
| Blind-6 | PASS | 10 / 1 / 0 / 7 | **18/40** | `KILL` | Exhaustive cost-sensitive vector quantization reproduces every claimed advantage. |
| Blind-7 | FLAWED | 8 / 4 / 0 / 3 | **15/40** | `DEFER_NEEDS_REDESIGN` | The parity mechanism is valid, but the blind-guess bound requires restrictions on local information and a one-bit lookup solves the restricted game. |

**Admission threshold — 28/40. Highest observed score — 24/40.**

`PASS` concerns the mathematical witness under its identified probabilistic assumptions. It confers no presumption of novelty or empirical utility. `FLAWED` indicates that at least one claimed result requires a substantive additional assumption about the specified channel or available information.

### Verification performed

I independently carried out the following checks.

- Enumerated every two-bit linear encoder for Blind-3 and Blind-6.
- Enumerated all \(4^6=4,096\) deterministic encoders for each six-state quantization problem.
- Enumerated the reception-dependent commitment policies for Blind-7.
- Retrieved and inspected the cited literature, including the December 2026 preprints.
- Retrieved the public StatsBomb match manifests and processed **48,806,847 bytes of 2018 event data** in memory.
- Independently cross-checked the extracted three-pass windows and evaluated several bit-accounted codecs.

No repository files were created, modified, or executed. No 2022 StatsBomb event records were opened.

---

## 2. Per-candidate forensic critique

## Blind-1 — Interactive two-hop retrieval

**Verdict — `DEFER_NEEDS_REDESIGN` · 19/40**

### Independent mathematical audit

Both cyclic permutations have uniform marginals and the following sums.

| Pattern | \(D_1+D_2\) |
|---|---|
| \(F\) | \(3,5,4\) |
| \(G\) | \(4,3,5\) |

Consequently, under either regime,

\[
E[D_i]=2,\qquad
\operatorname{Var}(D_i)=\frac23,
\]

\[
E[D_1+D_2]=4,\qquad
\operatorname{Var}(D_1+D_2)=\frac23,
\]

\[
\operatorname{Cov}(D_1,D_2)=-\frac13,
\qquad P(D_1+D_2\le4)=\frac23.
\]

Even the covariance is identical. The joint delay distributions nevertheless differ.

The posterior values require an equiprobable persistent regime and conditionally independent historical and current pattern draws given that regime.

\[
P(F_{\rm current}\mid F_{\rm past})
=0.9^2+0.1^2=0.82,
\]

\[
P(F_{\rm current}\mid G_{\rm past})
=2(0.9)(0.1)=0.18.
\]

Since \(D_1\) is uniform under both patterns, observing nonarrival at \(t=1\) leaves these probabilities unchanged.

Conditional on that nonarrival, the two remaining first-hop delays are equiprobable.

| First-hop delay | Waiting strategy | Success |
|---|---|---:|
| \(2\) | Issue evidence-conditioned query at \(t=2\) | \(1-r\) |
| \(3\) | Speculate at \(t=2\), or wait until \(t=3\) | \(\max(b,r)\) |

Therefore,

\[
V_{\rm wait}(r)=\frac{1-r+\max(b,r)}2.
\]

At \(b=0.6\),

\[
V_{\rm wait}(0.82)=0.50,\qquad
V_{\rm wait}(0.18)=0.71.
\]

Immediate speculation succeeds with probability \(0.6\).

Without history, \(r=0.5\), so waiting gives \(0.55\). The optimal history-blind action is speculation.

\[
V_{\rm fixed}=\frac13+\frac23(0.6)
=\frac{11}{15}=0.733333.
\]

With history,

\[
V_{\rm adaptive}
=\frac13+\frac23\frac{0.60+0.71}{2}
=0.77.
\]

The gain is exactly

\[
\boxed{\frac{11}{300}=3.6667\text{ percentage points}}.
\]

**The arithmetic passes.**

An important sensitivity result follows directly from the decision equations. With the specified posterior values, strict switching occurs only when

\[
\boxed{0.5<b<0.82}.
\]

A dataset whose speculative bridge accuracy falls outside that interval eliminates the proposed switching advantage for this witness.

### Lethal baseline

The complete optimal controller fits in a tiny deterministic table.

| Historical pattern | At \(t=1\), absent document | At \(t=2\), still absent |
|---|---|---|
| \(F\) | Speculate | Already committed |
| \(G\) | Wait | Speculate |

When document 1 arrives, issue the grounded query immediately.

This baseline has identical observations, retrieval calls and packet expenditure. It achieves **0.7700 exactly**.

The measured improvement over the history-blind policy is the value of channel-state information. The proposal has yet to establish an additional benefit from semantic reasoning.

Four further controls are indispensable.

1. **Server-side chaining.** Move the bridge-generation computation to the server whenever the server possesses the same first-hop evidence and can operate within the same work budget.
2. **Parallel retrieval.** Issue two complementary queries immediately using the same total number of returned passages and bits.
3. **Question-dependent lookup.** Estimate \(b(q)\) using a cheap confidence statistic, then apply the exact dynamic program.
4. **Static evidence expansion.** Retrieve the highest-value evidence set in one request with identical index probes and returned document bytes.

The stated 66,048 live bits equal 8,256 bytes. That number alone establishes neither equal retrieval compute nor equal server-side processing cost. The historical calibration exchange must also be charged to every contender.

### Literature and real-data feasibility

The cited [evidence-ladder audit](https://arxiv.org/html/2612.35738v1) is real. Its Table 3 reports the following verified F1 differences between its strongest pipeline and dense top-five retrieval.

| Benchmark | Reader 1 | Reader 2 |
|---|---:|---:|
| HotpotQA | +3.5 | +3.2 |
| MuSiQue | +18.9 | +16.1 |
| 2WikiMultiHopQA | +17.0 | +16.6 |

There is an important qualification. The audit used HippoRAG 2's packaged corpora, including **9,811 HotpotQA passages** and 1,000-question cohorts. Its result does not prove a universal FullWiki ceiling. Its retrieval F1 measurement also differs from this proposal's deadline-conditioned joint evidence accuracy.

The literature nevertheless strengthens the competing architectures. [MAGNET](https://arxiv.org/abs/2612.16618v1) uses evidence-conditioned state tracking, while [ROPE](https://arxiv.org/abs/2612.15038v1) explicitly combines parallel retrieval with dependency-aware evidence assembly. Speculative scheduling also has substantial systems precedent in [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/).

**Fatal unresolved issue:** there is no measured distribution of \(b(q)\), grounded-query reliability or incremental server-side processing time. The entire numerical advantage currently comes from assumed retrieval success probabilities.

---

## Blind-2 — CAD constraint-graph hallucination

**Verdict — `DEFER_NEEDS_REDESIGN` · 18/40**

### Independent mathematical audit

The posterior gives

\[
p_{AB}=0.45+0.10=0.55,
\]

\[
p_{BC}=0.55,\qquad p_{AC}=0.10.
\]

Thresholding accepts \(AB\) and \(BC\). Transitive closure inserts \(AC\).

The posterior is internally consistent. It saturates the necessary inequality

\[
p_{AC}\ge p_{AB}+p_{BC}-1=0.10.
\]

There are exactly five partitions of three objects. Exhaustive evaluation gives the following risks.

| Reconstructed partition | Expected pairwise error |
|---|---:|
| \(AB\mid C\) | **1.10** |
| \(A\mid BC\) | **1.10** |
| \(A\mid B\mid C\) | 1.20 |
| \(ABC\) | 1.80 |
| \(AC\mid B\) | 2.00 |

The improvement over threshold-and-closure is

\[
1.80-1.10=0.70,
\]

or a relative reduction of

\[
\frac{0.70}{1.80}=38.89\%.
\]

**Critical finding:** either MAP partition already achieves the global Bayes optimum.

The proposed risk-minimizing decoder consequently has **zero advantage over MAP on its own defining witness**.

The displayed geometry can remain identical if rendering uses the quantized coordinates without re-solving the constraints. The claimed destruction of downstream editability requires a separately specified editing operation and cannot be inferred from the partition probabilities alone.

For a reduced editor that selects a uniformly random endpoint and propagates a displacement through its reconstructed equivalence class, the expected number of incorrectly moved or unmoved other endpoints is

\[
\frac{2R(P)}{n}.
\]

For this witness, that changes from \(1.20\) to approximately \(0.7333\). Other editing operations need their own loss model.

### Lethal baseline

Rewrite the objective as

\[
R(P)=
\sum_{i<j}\min(p_{ij},1-p_{ij})
+
\sum_{i<j}|2p_{ij}-1|
\mathbf1[\text{partition disagrees with threshold}].
\]

This is precisely weighted correlation clustering with disagreement costs.

The connection is even closer to established Bayesian clustering practice. [Lau and Green](https://www.asc.ohio-state.edu/xu.214/stat882/Papers/LauGreen.pdf) explicitly formulate partition selection through posterior expected pairwise loss optimization. The classical combinatorial formulation appears in [Bansal, Blum and Chawla](https://doi.org/10.1023/B:MACH.0000033116.57574.95).

The stronger baseline suite must contain:

- Exact weighted correlation clustering over the same posterior.
- MAP with deterministic tie-breaking.
- Maximum-posterior sampled partition.
- Greedy cluster merging using aggregate posterior disagreement cost.
- A geometric duplicate-endpoint heuristic.
- An empirical cell-pattern lookup fitted on training documents.

Exact enumeration is cheap at the proposed cell sizes.

| Endpoints | Possible partitions |
|---:|---:|
| 3 | 5 |
| 4 | 15 |
| 5 | 52 |
| 6 | 203 |
| 7 | 877 |
| 8 | 4,140 |

Even eight endpoints require only 115,920 elementary pair contributions for exhaustive scoring.

An equal-posterior correlation-clustering baseline reproduces the proposed estimator identically for every possible input.

### Literature and real-data feasibility

The document-ID concern can be resolved positively.

The official [SketchGraphs data documentation](https://github.com/PrincetonLIPS/SketchGraphs/blob/master/docs/data.rst) explicitly documents `data['sketch_ids']` containing document ID, part index and sketch index. The [sequence-generation implementation](https://github.com/PrincetonLIPS/SketchGraphs/blob/master/sketchgraphs/pipeline/make_sequence_dataset.py) independently confirms that structure.

Document-grouped evaluation is therefore feasible.

However, document separation alone does not remove copied or near-duplicate CAD sketches. [Vitruvion](https://arxiv.org/pdf/2109.14124) discusses duplicated sketches and applies additional preprocessing. Its [released implementation](https://github.com/PrincetonLIPS/vitruvion) includes trained constraint-model weights and a separately processed 1.8 GB sequence dataset.

Other relevant work includes:

- [SketchGraphs](https://arxiv.org/abs/2007.08506), establishing large-scale constraint prediction.
- [Aligning Constraint Generation with Design Intent in Parametric CAD](https://arxiv.org/html/2504.13178v1), directly examining solver behavior and editability.
- [VeriReconFormer](https://arxiv.org/html/2612.16564v1), addressing explicit topology during B-Rep reconstruction.

I verified the public filtered validation-file reference and metadata schema. I did not independently retrieve the binary validation array or establish its exact current byte count.

More importantly, **actual ambiguity prevalence remains unverified**. Neither endpoint collisions nor frequent coincidence annotations establish that real posterior marginals exhibit the required inconsistent threshold pattern.

The proposal needs evidence for all three nested events:

\[
P(\text{collision}),
\]

\[
P(\text{closure contradiction}\mid\text{collision}),
\]

\[
P(\text{material edit failure}\mid\text{contradiction}).
\]

Their product determines population-level relevance.

**Scientific disposition:** potentially valuable CAD failure analysis. The present decoder offers no independent algorithmic contribution over established Bayesian clustering.

---

## Blind-3 — Non-commuting identity-swap coding

**Verdict — `KILL` · 16/40**

### Independent mathematical audit

Represent a permutation by the identities occupying the three final track positions.

Exhaustive expansion gives:

| \(xyz\) | Final permutation | Proposed message | Linear \((y,x\oplus z)\) |
|---|---|---|---|
| 000 | 123 | 00 | 00 |
| 001 | 213 | 01 | 01 |
| 010 | 132 | 10 | 10 |
| 011 | 312 | 10 | 11 |
| 100 | 213 | 01 | 01 |
| 101 | 123 | 00 | 00 |
| 110 | 231 | 11 | 11 |
| 111 | 321 | 11 | 10 |

The terminal distribution is indeed

\[
\left(\frac14,\frac14,\frac18,\frac18,\frac18,\frac18\right).
\]

Under identity-count distortion, two distinct permutations disagree in at least two positions.

The proposed encoder merges two pairs of probability-\(1/8\) permutations, each at Hamming distance two.

\[
D_{\rm nonlinear}
=\frac{2+2}{8}=0.50.
\]

The displayed linear encoder merges two pairs at Hamming distance three.

\[
D_{\rm linear}
=\frac{3+3}{8}=0.75.
\]

Each raw two-event projection loses a fair transposition, giving

\[
D_{\rm raw}=1.
\]

I enumerated all \(2^{2\cdot3}=64\) binary linear encoder matrices and all 4,096 mappings from the six terminal permutations to four messages.

| Encoder family | Minimum wrong identities | Exact accuracy |
|---|---:|---:|
| Two raw events | 1.00 | 50% |
| Best linear XOR | 0.75 | 75% |
| Proposed nonlinear | 0.50 | 75% |
| Direct terminal-permutation quantizer | **0.50** | **75%** |

The arithmetic is correct.

### Fatal direct-compression equivalence

For four reproduction permutations, maximum exact probability is the mass of the four most probable source states:

\[
P_{\rm exact}\le
\frac14+\frac14+\frac18+\frac18
=\frac34.
\]

Every incorrect permutation incurs at least two identity errors. Thus

\[
E[d_H]\ge2(1-3/4)=0.5.
\]

The direct quantizer attains the lower bound.

A still stronger observation follows. Both event histories producing `123` obtain the same proposed message. Both histories producing `213` also obtain the same message. Every remaining permutation has a unique history.

Consequently there exists a deterministic function \(f\) such that

\[
\boxed{m(x,y,z)=f(\pi(x,y,z)).}
\]

The proposed method literally implements terminal-state vector quantization.

The sender can calculate the final permutation using three swaps, index a six-entry lookup table and transmit the resulting two bits. Decoder memory consists of four reproduction permutations.

The commuting intervention is mathematically correct:

\[
\pi=A^{x\oplus z}B^y
\]

when the transpositions are disjoint. Two linear bits then recover the permutation exactly.

Unfortunately, that intervention also changes the terminal source from six states with unequal masses to four equiprobable states. Perfect recovery follows immediately from source cardinality. The proposed intervention therefore confounds noncommutativity with terminal source complexity.

### Literature and feasibility

Lossy source coding of permutation-valued data is established. See [Compression in the Space of Permutations](https://arxiv.org/abs/1406.7435) and the related literature on [Hamming permutation covering](https://arxiv.org/abs/1811.09040).

The three cited recent papers genuinely address adjacent tracking topics:

- [Temporal Prediction and Perception-Guided Compression](https://arxiv.org/abs/2612.39400v1).
- [Labelled Multi-Object Fusion for Distributed Tracking](https://arxiv.org/abs/2611.39539v1).
- [MOTIP2](https://arxiv.org/abs/2610.10391v1).

Their different objectives do not rescue the direct-quantization equivalence.

The [official DanceTrack release](https://github.com/DanceTrack/DanceTrack) confirms 40 publicly annotated training and 25 validation videos. The [Hugging Face distribution](https://huggingface.co/datasets/noahcao/dancetrack/tree/main) currently totals approximately 17.7 GB.

Even perfect real-video results could only validate terminal-permutation compression unless the downstream task requires information beyond the terminal permutation.

**No pilot is justified under the current objective.**

---

## Blind-4 — Provenance and post-hoc exclusion compression

**Verdict — `DEFER_NEEDS_REDESIGN` · 24/40**

This is the strongest candidate in the portfolio. It is also the only candidate for which I found sufficient immediately accessible evidence to conduct a meaningful real-data compression audit during review.

### Independent mathematical audit

Let \(z_i=0\) denote exclusion.

For

\[
P_1=ab\lor cd,\qquad
P_2=ad\lor cb,
\]

each player appears once in each expression, and removal of any one player leaves an intact term.

For \(D=\{a,d\}\),

\[
P_1(D)=0\lor0=0,
\]

\[
P_2(D)=0\lor1=1.
\]

The witness is correct.

Now construct the undirected graph whose edges are the distinct intermediary pairs. Because Boolean conjunction is commutative, reversing \((i,j)\) does not change exclusion answers.

An exclusion set kills the query exactly when it is a vertex cover of this graph.

For any nonempty witness graph,

\[
P_{st}(D)=0
\iff
\exists C\in\mathcal C_{st}: C\subseteq D.
\]

This provides an exact sufficient representation for bounded-size exclusions.

Two caveats matter.

- An empty witness graph needs separate treatment because every query is already false.
- A graph with no cover of size at most two answers every allowed exclusion positively.

These two constant functions must remain distinguishable in the transmitted representation.

There is also a powerful small-instance structural bound. Pick any edge \(\{u,v\}\). Every size-two cover contains \(u\) or \(v\). After choosing either endpoint, any remaining uncovered edge supplies at most two choices for the final vertex.

Therefore, there can be at most four minimal size-two covers.

That helps compression, but does not imply a universal saving over storing witnesses.

### Exact small-graph bit comparison

Assume 12 eligible intermediary players, so that

\[
U=\binom{12}{2}=66.
\]

Consider the number of bits needed to identify sets at known cardinality, before common headers.

| Witness structure | Direct witness IDs | Minimal-cover IDs |
|---|---:|---:|
| One edge | 7 | 7 |
| Two adjacent edges | 12 | 10 |
| Two disjoint edges | 12 | 20 |
| Three edges forming a triangle | 16 | 16 |
| Three disjoint edges | 16 | 0 |

For two disjoint edges, the four pair covers are particularly expensive under naïve subset coding.

For three disjoint edges, no two-player exclusion kills all witnesses, so a constant answer becomes highly compressible.

The real question is how frequently these structures appear.

### Independent StatsBomb audit

I verified that the official match manifests contain 64 matches in each tournament.

| Public source | Matches | Retrieved manifest bytes |
|---|---:|---:|
| [World Cup 2018](https://github.com/hudl/open-data/blob/master/data/matches/43/3.json) | 64 | 114,527 |
| [World Cup 2022](https://github.com/hudl/open-data/blob/master/data/matches/43/106.json) | 64 | 119,132 |

The [official open-data repository](https://github.com/hudl/open-data) supplies the event records.

I selected every fourth match beginning at zero-based index one after sorting the 2018 match IDs. The resulting fixed exploratory sample was:

`7529, 7533, 7537, 7541, 7545, 7549, 7553, 7557, 7561, 7565, 7569, 7576, 7580, 7584, 8650, 8656`

The event-data total was **48,806,847 bytes**.

The query semantics were underspecified in the proposal. I used the following explicit interpretation.

- Both teams contribute endpoint rows to one match-level bit budget.
- A chain consists of three successive successful passes, linked by actual recipient identity, within the same period, team and possession.
- The main analysis requires four distinct players.
- Endpoint pairs are ordered.
- Intermediary pairs are unordered and deduplicated.
- Exactly two other players from that team's participating roster are excluded.
- Team rosters are shared side information for all codecs.
- The exploratory loss gives equal weight to every resulting \((s,t,D)\) query.

These are reviewer-selected assumptions. The results below are conditional on them.

#### Observed structure

| Quantity | Observed count |
|---|---:|
| Matches | 16 |
| Team-match records | 32 |
| Linked successful three-pass windows | 7,284 |
| Four-distinct-player windows | 4,171 |
| Possible endpoint rows | 5,802 |
| Occupied endpoint rows | 2,263 |
| Distinct intermediary witnesses | 3,826 |
| Rows with multiple witnesses | **955** |
| Total exclusion queries | **382,824** |

The witness-count distribution was:

| \(|W_{st}|\) | Rows |
|---:|---:|
| 1 | 1,308 |
| 2 | 582 |
| 3 | 231 |
| 4 | 81 |
| 5 | 39 |
| 6 | 14 |
| 7 | 7 |
| 9 | 1 |

**42.2% of occupied rows contain multiple distinct witnesses.** The phenomenon is genuinely present in the public data.

That does not settle the compression question.

### Bit-accounted competing representations

Define

\[
B(n,k)=\left\lceil\log_2\binom nk\right\rceil,
\qquad
\gamma(k)=2\lfloor\log_2 k\rfloor+1.
\]

For each team, encode the number and subset of occupied endpoint rows using a common enumerative header.

For an occupied row with \(n\) eligible intermediaries, \(U=\binom n2\), \(k\) witnesses, \(a\) singleton minimal covers and \(c\) pair covers, compare the following payloads.

**Direct witness coding**

\[
L_W=\gamma(k)+B(U,k).
\]

**Minimal-cover coding**

\[
L_C=3+B(n,a)+B\left(\binom{n-a}{2},c\right).
\]

The three-bit header identifies the eight feasible \((a,c)\) types for these graphs.

**Direct answer bitmap**

Let \(f\) count exclusion pairs for which the row becomes false.

\[
L_{\rm bitmap}=3+B(U,f).
\]

**Compressed answer structure**

A one-bit special case identifies a single-witness row directly. Otherwise, encode its failure structure using the cover-class representation.

This last alternative is important because it can be derived directly from the answer bitmap. A player whose every containing exclusion pair is false is identifiable from that bitmap alone. Remove those full rows of failures, then encode residual failing pairs.

This constructs the same compressed representation without requiring provenance-semiring machinery.

#### Lossless coding results across the 16 matches

| Representation | Total bits | Median bits/match |
|---|---:|---:|
| Raw linked possession paths | 52,162 | 3,189.5 |
| Direct witness pairs | **32,969** | 2,064.5 |
| Minimal hitting sets | 33,408 | 2,090 |
| Enumeratively compressed answer bitmap | 110,180 | 6,969.5 |
| Compressed answer structure with singleton shortcut | **31,747** | **1,981** |
| Uncompressed occupied-row answer bitmaps | 154,289 | 9,471.5 |

The raw-path code stores the number of qualifying runs, their lengths, initial players and subsequent non-self recipient indices. It preserves the relevant ordered pass paths.

The proposed minimal-cover code costs **439 more bits** than direct witness compression across the full sample.

There is a real localized advantage. Among the 955 multiple-witness rows:

- 615 favor cover coding.
- 80 tie.
- 260 favor direct witness coding.

Cover coding wins on **64.4% of the multiple-witness rows**.

However, 1,308 singleton rows dominate the dataset. A representation that spends unnecessarily on those rows sacrifices its aggregate advantage.

### Binding 256/512/1024-bit comparison

Lossless payloads generally exceed the proposed budgets. The real comparison therefore requires lossy allocation.

I evaluated an aligned allocation rule using the same row selection, subset-index overhead and dynamic-programming allocation for every codec.

For \(M\) possible endpoint rows:

1. Select the maximum affordable number \(k\) of occupied rows, ranking rows by the reduction in error from changing their default answer from false to true.
2. Encode the selected row subset with \(B(M,k)\) bits and the cardinality with \(\lceil\log_2(M+1)\rceil\) bits.
3. Encode a subset of \(l\) corrected rows using \(\lceil\log_2(k+1)\rceil+B(k,l)\) bits.
4. Use the remaining payload to maximize corrected answers by integer dynamic programming.
5. Pad any unused budget.

The result is an exact comparison under this specified allocation family. It is not a proof of globally optimal rate-distortion performance.

I added one particularly damaging baseline. For each corrected row, encode only the one or two players responsible for complete rows of failure in its query-answer bitmap. A one-bit tag distinguishes the two cases. Ignore residual isolated failures.

That baseline sacrifices exact individual-row reconstruction to improve whole-match query accuracy.

| Codec | 256 bits | 512 bits | 1,024 bits |
|---|---:|---:|---:|
| Direct witnesses | 16.731% | 7.656% | 2.919% |
| Proposed minimal covers | 16.731% | 7.797% | 3.984% |
| Direct answer bitmap | 16.731% | 8.493% | 7.793% |
| Compressed answer structure | 16.731% | 7.656% | 2.913% |
| **One/two-player bitmap approximation** | **16.731%** | **7.638%** | **2.893%** |

Lower is better. Denominator is 382,824 exclusion queries.

At 1,024 bits, the respective error counts were:

- Direct witnesses — 11,173.
- Proposed minimal covers — 15,250.
- Compressed answer structure — 11,152.
- Simple bitmap approximation — **11,077**.

The improved exact-row cover representation saves only **21 answers** over direct witnesses, or 0.0055 percentage points.

The simple lossy bitmap approximation then beats both.

I also repeated the analysis allowing return paths and treating exclusions as intermediary-only interventions. Under that alternative interpretation, the dataset contained 3,049 occupied rows and 1,627 multiple-witness rows. At 1,024 bits, the simplified bitmap again narrowly beat direct witnesses and substantially beat the original cover code.

#### Raw aggregate pass-graph control

A directed aggregate passing graph is cheap. The enumeratively encoded graphs required a median of 363 bits per match.

Unfortunately, connecting aggregate edges manufactures paths that never occurred in sequence. Under the main interpretation, that baseline made 244,476 errors, or 63.86%.

That control is useful precisely because it demonstrates that temporal provenance matters. It remains a weak accuracy competitor.

### Literature verdict

The foundational machinery is established in [Green et al., Provenance Semirings](https://web.cs.ucdavis.edu/~green/papers/pods07.pdf) and [Freire et al., Resilience and Responsibility](https://arxiv.org/abs/1507.00674).

Related work on [minimizing provenance factorizations](https://doi.org/10.1145/3651605) further narrows the novelty claim.

The cited recent references are genuine. [Remnant](https://arxiv.org/html/2612.41075v1) studies residual agent-memory information after deletion. [Lightfoot](https://arxiv.org/html/2611.11010v4) implements exact deletion through deterministic reconstruction from surviving extractions.

Neither establishes the proposed bounded-bit sports-event result.

**Final judgment:** the empirical phenomenon survives. The proposed mechanism fails to separate from direct answer compression. The exploratory sample cannot support a generalization claim, especially given repeated teams and the absence of a preregistered independent holdout experiment.

This candidate deserves redesign priority, but no Phase-4 admission.

---

## Blind-5 — Point tracking under correlated correction drops

**Verdict — `KILL` · 14/40**

### Independent mathematical audit

For the stated correction masks,

\[
P(R_i=1)=\frac12
\]

in each regime.

Both regimes have expected delivered correction count one. Their correlation differs substantially.

\[
\operatorname{Corr}(R_1,R_2\mid H)=0.8,
\]

\[
\operatorname{Corr}(R_1,R_2\mid L)=-0.8.
\]

The historical equality event has probabilities \(0.9\) and \(0.1\). Under the usual persistent equiprobable regime assumption,

\[
q_1=0.9(0.45)+0.1(0.05)=0.41,
\]

\[
q_0=0.1(0.45)+0.9(0.05)=0.09.
\]

Suppose additionally that:

- Packet-0 reception is independent of the correction masks.
- The present-position deadline precedes both corrections.
- Each future frame is perfectly determined by \(Y\) alone.
- The late packets transmit \(Y\).
- The source symbols are independent and uniform.

Then \(d=255/256\), and conditional on packet-0 reception,

\[
L_X=4q_sd,\qquad L_Y=d.
\]

| Historical state | Position-first loss | Motion-first loss | Optimal |
|---|---:|---:|---|
| \(s=1\) | \(1.64d\) | \(d\) | Motion |
| \(s=0\) | \(0.36d\) | \(d\) | Position |

The conditional adaptive loss is

\[
\frac{1+0.36}{2}d=0.68d.
\]

When packet 0 is erased, mean loss is

\[
d+4(0.25)d=2d.
\]

Therefore,

\[
L_{\rm adaptive}=\frac12(0.68+2)d=1.34d,
\]

\[
L_{\rm fixed}=\frac12(1+2)d=1.5d.
\]

The relative improvement is

\[
\boxed{10.6667\%}.
\]

For a horizon \(h\), the crossover \(hq_s>1\) is correct under the same source model.

### Hidden mathematical flaw

The specification supplies \(P(R_0=1)=1/2\). It does not establish independence of \(R_0\) from the corrections.

Consider the legal joint law

\[
R_0=R_1.
\]

Every stated correction-mask probability and packet-0 marginal remains unchanged.

But

\[
P(00\mid R_0=1,s)=0.
\]

Conditional on early arrival, transmitting \(X\) now guarantees recovery of both innovations because the first correction also arrives.

The proposed switching condition disappears.

The numerical witness can be repaired by explicitly requiring independence. The current mathematical contract is insufficient.

### Mixed-codebook bound

For the exact uniform source, the proposed inequality is valid when both reconstructions rely on the same early message alone.

Let \(N=256\). An encoder partitions \(N^2\) source pairs into at most \(N\) cells. For any cell \(C_m\), the number of correctly decoded \(X\) symbols plus correctly decoded \(Y\) symbols is bounded by

\[
|C_m|+1.
\]

This follows because the decoder's selected row and column intersect in at most one source pair.

Summing yields

\[
P(\hat X=X)+P(\hat Y=Y)
\le1+\frac1N.
\]

For nonnegative weights, prioritizing the larger weighted exact-recovery objective attains the optimal boundary.

The result does not extend unchanged to future reconstructions that receive late side information, correlated continuous coordinates or tolerance-based tracking accuracy.

### Can corrections send the omitted innovation?

Yes, subject to deadlines.

If packet 0 carries \(Y\), transmitting \(X\) later cannot recover the already missed present-frame deadline. It may still help future positions if their reconstruction depends on both \(X\) and \(Y\).

That exposes the major physical modeling weakness. Actual motion typically requires an origin:

\[
X_{t+h}=X_t+\Delta_h.
\]

A motion primitive independent of absolute position usually cannot reconstruct future absolute positions without an anchor or separately shared state.

The proposed witness instead models two independent categorical tasks with different deadlines.

### Lethal baseline and literature

The optimal representation selector is simply

\[
\text{send }Y\quad\Longleftrightarrow\quad hq_s>1.
\]

No video understanding is required to reproduce the claimed gain.

The required competitors include repeated motion packets, repeated position packets, systematic XOR/FEC, deadline-aware packet scheduling, every fixed position-motion bit split, and a jointly trained 256-codeword vector quantizer.

For continuous coordinates, a 4+4 split may substantially outperform pure prioritization under pixel tolerances. The exact categorical bound cannot exclude it.

The literature flag materially understates existing overlap. [Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures](https://arxiv.org/html/2612.26515v1) explicitly allows a prescribed joint erasure-vector distribution and describes independent layer erasures as a special case.

Burst-dependent video distortion is also long established in [Liang et al., 2008](https://web.stanford.edu/~bgirod/pdfs/LiangCSVT2008.pdf). Deadline-constrained unequal protection appears in [streaming-code research](https://ieeexplore.ieee.org/abstract/document/9608981).

The [official TAP-Vid documentation](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md) confirms 30 DAVIS videos and 1,000 Kinetics videos.

Thirty independent videos can reveal large paired effects. They cannot resolve an advantage over a lookup controller that is mathematically identical to the proposed policy. For perspective, an exact two-sided sign test requires at least 21 wins out of 30 independent non-tied comparisons for \(p<0.05\).

**Kill the current formulation.**

---

## Blind-6 — Asymmetric execution certificates

**Verdict — `KILL` · 18/40**

### Independent mathematical audit

The six pass sets are equiprobable. The downstream candidate index is uniform. There are therefore 24 equally probable source-query combinations.

Consider

\[
\{12,13,14\}\rightarrow\{1\}.
\]

For each of those three source states, exactly one passing candidate is rejected. The remaining three individually encoded states incur zero error.

\[
P(\mathrm{false\ approval})=0,
\]

\[
P(\mathrm{false\ rejection})=\frac3{24}=\frac18.
\]

A sender that names one guaranteed passing candidate in every state rejects one passing candidate per source state.

\[
P(\mathrm{false\ rejection})=\frac6{24}=\frac14.
\]

The claimed comparison against this baseline is correct.

### Exhaustive optimality check

For a message cell \(C\), let \(n_i\) count the states in which candidate \(i\) passes.

Approval costs \(10(|C|-n_i)\) and rejection costs \(n_i\).

The Bayes decoder approves when

\[
P(i\text{ passes}\mid m)>\frac{10}{11}.
\]

Since there are at most six source states, any candidate with a single failing occurrence in its cell must be rejected. The decoder therefore returns the intersection of the pass sets in that cell.

I exhaustively enumerated all 4,096 source-message maps and all \(2^{2\cdot4}=256\) binary linear encoders.

| Encoder family | False approval | False rejection | Expected loss |
|---|---:|---:|---:|
| Name one passing candidate | 0 | \(1/4\) | 0.2500 |
| Best linear/raw projection | 0 | \(1/6\) | 0.1667 |
| Proposed nonlinear partition | 0 | \(1/8\) | **0.1250** |
| Unrestricted Bayes quantizer | 0 | \(1/8\) | **0.1250** |

The \(25\%\) relative improvement over the best linear code is correct.

Exactly 96 labeled deterministic maps attain the optimal loss, corresponding to four choices of common passing candidate and \(4!\) message relabelings.

Reversing the cost ratio changes the optimal decoder to the union of the pass sets. The complementary three-state grouping attains

\[
P(\mathrm{false\ approval})=\frac18,\qquad
P(\mathrm{false\ rejection})=0.
\]

The reversal claim also passes.

### Fatal competing explanation

The entire problem is a finite, fixed-rate Bayes-risk quantization problem.

For source pass mask \(x\in\{0,1\}^4\) and decoder approval mask \(a\), define

\[
d(x,a)=
\frac14\left[
10\,\operatorname{popcount}(a\land\neg x)
+\operatorname{popcount}(x\land\neg a)
\right].
\]

Select four reproduction masks minimizing expected distortion.

That is the complete optimization problem. It can be solved without any knowledge of program semantics, repair structure or execution traces. Standard [vector quantization](https://stanforddatacompressionclass.github.io/notes/lossy/quant.html) supplies the relevant framework.

A particularly lethal observation is that even after removing the exactly-two-pass assumption, four candidate programs still produce only 16 possible pass masks.

There are only

\[
\binom{16}{4}=1,820
\]

four-action codebooks to evaluate directly.

I enumerated them.

| Source distribution | Optimal expected loss |
|---|---:|
| Exactly two passes, uniform | 0.125000 |
| All 16 masks equiprobable | 0.234375 |
| Independent pass probabilities \(0.95,0.95,0.05,0.05\) | 0.019969 |

For the uniform 16-mask source, the original reproduction masks \(\{1\},\{23\},\{24\},\{34\}\) incur loss **0.765625**, even when each source mask is assigned its cheapest available action.

The elegant certificate structure is highly distribution-dependent.

### Real-data feasibility

The [official HumanEval+ release](https://huggingface.co/datasets/evalplus/humanevalplus) confirms 164 problems. Its [file listing](https://huggingface.co/datasets/evalplus/humanevalplus/tree/main) reports an approximately 11.5 MB JSONL file.

The release contains prompts, canonical solutions and tests. It does not itself supply the required four-repair outcome distribution.

There is a potentially useful independent resource, the public [HumanEval+ verifier dataset](https://huggingface.co/datasets/DogukanUrker/humaneval-plus-verifier), which exposes 500 solution records, pass labels and 31 model identifiers. Its suitability for complete four-way problem groups remains unverified.

Even if suitable groups were readily available, the unrestricted 1,820-codebook lookup would remain decisive.

**The proposed mechanism is completely subsumed by elementary finite quantization.**

---

## Blind-7 — Higher-order broadcast parity

**Verdict — `DEFER_NEEDS_REDESIGN` · 15/40**

### Independent mathematical audit

Under both the odd and even parity distributions,

\[
P(R_i=1)=\frac12,
\qquad
P(R_i=1,R_j=1)=\frac14.
\]

Indeed, every two-agent reception marginal is uniform over its four possible outcomes.

Let \(r=P(\mathcal O\mid s)\).

The count of receivers has distribution:

| Receivers | Probability |
|---:|---:|
| 0 | \((1-r)/4\) |
| 1 | \(3r/4\) |
| 2 | \(3(1-r)/4\) |
| 3 | \(r/4\) |

Consequently,

\[
P(\text{partial reception})=\frac34,
\]

independently of \(r\).

Also,

\[
P(111\mid R_i=1,s)=\frac{r/4}{1/2}=\frac r2.
\]

This gives the claimed posterior values \(0.41\) and \(0.09\).

When receiving players commit and missing players automatically fall back,

\[
V_{\rm commit}
=6P(111)-P(\text{partial})
=\frac{6r}{4}-\frac34.
\]

| \(r\) | \(P(111)\) | \(P(000)\) | Utility |
|---:|---:|---:|---:|
| 0.82 | 0.205 | 0.045 | +0.48 |
| 0.50 | 0.125 | 0.125 | 0 |
| 0.18 | 0.045 | 0.205 | −0.48 |

The all-missed mask correctly contributes zero when everyone falls back.

With equally likely historical signals,

\[
V_{\rm adaptive}
=\frac12(0.48)+\frac12(0)=0.24.
\]

I also enumerated the eight deterministic policies specifying which subset of agents commits upon reception, assuming every nonreceiver falls back.

| Committing roles | Expected utility |
|---|---:|
| None | 0 |
| Any single role | −0.50 |
| Any two roles | −0.75 |
| All roles | \(1.5r-0.75\) |

The claimed adaptive value is optimal in this restricted policy class.

### Blind precoordination bound

At the unconditional mixture \(r=0.5\), every reception mask has probability \(1/8\).

Suppose every receiver uses the correct plan, every nonreceiver substitutes the same predetermined plan, and that plan is independent of the true uniform 256-way plan.

Then the success probability is

\[
P(\mathrm{success})
=\frac18+\frac78\frac1{256}.
\]

The expected utility is

\[
7P(\mathrm{success})-1
=-\frac18+\frac{7(7/8)}{256}
=-0.10107421875.
\]

The quoted numerical expression is correct for that unconditional strategy.

It is **not a universal negative bound conditional on the historical state**.

For \(r=0.82\), the analogous always-commit strategy earns

\[
7\left(0.205+\frac{0.795}{256}\right)-1
=0.45673828125.
\]

This remains below the proposed \(0.48\), but it is positive.

A stronger bound can be established under explicit plan-independence assumptions. For any deterministic policy in which at least one nonreceiver sometimes guesses, condition on plan-independent local information and shared randomness. Let \(m\) be the fraction of plans on which all three would commit upon receiving.

Then

\[
V\le
-\frac12+
\max\left(0,\frac{7r}{4}-\frac12\right)
+\frac{7(1-r/4)}{256}.
\]

This yields upper bounds of approximately \(0.45674\), \(-0.10107\) and \(-0.47389\) for \(r=0.82,0.5,0.18\), respectively.

The major unresolved issue is the local visual crop.

A marginally uniform plan need not be unpredictable from that crop. If the environment makes one of eight plans distinguishable from context, the blind-guess probability may be \(1/8\). If the prescribed role can be inferred directly, the communication problem may nearly disappear.

The necessary quantity is

\[
E\left[\max_a P(A=a\mid\text{local history, crop, shared state})\right],
\]

which the proposal never bounds.

### Lethal baseline

Under the restricted witness, the full optimal strategy is

\[
\boxed{\text{commit}_i=R_i\land s.}
\]

One Boolean AND per agent reproduces the claimed \(+0.24\).

No learned policy can demonstrate an improvement over that controller on the stated toy problem.

The shared parity bit also needs explicit accounting. Computing it generally requires centralized access to past reception information and distributing the result to the attacking agents. The system must charge feedback, synchronization, delivery reliability and any common-state signaling consistently.

### Literature and feasibility

The conceptual precedent is substantial. [Rubinstein's electronic mail game](https://arielrubinstein.org/papers/32.pdf) studies coordination under uncertain communication, and [Halpern and Moses](https://groups.csail.mit.edu/tds/papers/Halpern/JACM90.pdf) establish the role of shared knowledge in distributed coordination.

The recent [MASK paper](https://arxiv.org/html/2606.11249v1) addresses top-\(K\) communication scheduling. Its robustness experiment describes per-agent importance-score delivery probability \(0.7\). The retrieved text does not establish the stronger claim that its evaluated erasure law is necessarily independent across every agent and time.

The [Google Research Football repository](https://github.com/google-research/football) confirms C++ compilation and system dependencies. The proposed [three-versus-one academy scenario](https://github.com/google-research/football/blob/master/gfootball/scenarios/academy_3_vs_1_with_keeper.py) exists.

Simulator availability is a practical obstacle under the requested cost ceiling. The more fundamental issue is that simulator installation cannot turn an externally imposed parity lookup into an independently learned coordination mechanism.

**The higher-order reliability result is legitimate. Its proposed AI experiment lacks a separable contribution.**

---

# 3. Phase-4 admission decision and redesign requirements

## No pilot contracts issued

**0 / 7 is the correct scientific decision under the stated admission standard.**

The portfolio contains three recurring failure modes.

| Failure mode | Candidates | What reproduces the claimed result |
|---|---|---|
| Channel-state lookup | 1, 5, 7 | A tiny deterministic controller with identical causal observations |
| Established finite decision optimization | 2, 3, 6 | Correlation clustering or direct Bayes-risk quantization |
| Equivalent answer representation | 4 | Compressed query-answer patterns and cheaper lossy approximations |

Running pilots against weaker baselines would create predictable positive results while leaving the central scientific questions unanswered.

The following are **binding redesign criteria for future re-review**. They are reviewer-proposed gates, not approved experiments.

## Candidate-specific reopening gates

### Blind-1

Require all of the following:

- At least 500 independent development questions drawn from MuSiQue or compositional 2WikiMultiHopQA.
- Measured speculative success probabilities, conditional evidence reliability and actual retrieval processing times.
- At least 20% of questions exhibiting an empirically supported action crossover.
- Equal total passage bytes, index probes, bridge-generation work and historical feedback expenditure.
- Comparison against the exact posterior scheduling table, question-dependent scheduling, server-side chaining and parallel retrieval.
- At least **2 percentage points** of additional joint evidence-and-answer success over the strongest matched competitor.

Shuffling historical delay patterns must remove the channel-dependent component.

### Blind-2

Require:

- Document-grouped and geometry-deduplicated development data.
- At least 200 independent documents exhibiting actual threshold-closure contradictions.
- A measured contradiction prevalence of at least 1% among eligible ambiguity cells.
- Explicit distinction between true coincidence equivalence and other geometric constraints.
- A solver-based editing objective that differs from ordinary pairwise Binder loss.
- At least **10% relative reduction** in consequential edit errors over exact weighted correlation clustering, MAP and geometric heuristics using identical posterior information.

If the objective remains \(R(P)\), the exact established optimizer is an unavoidable tie. Reopening requires a different scientific contribution.

### Blind-3

Require a task in which terminal permutation is provably insufficient.

Acceptable possibilities include unknown post-transmission identity queries at intermediate times, trajectory-dependent downstream losses or genuinely causal encoding before the final permutation becomes observable.

Additionally require:

- Commuting and noncommuting controls matched for terminal source distribution or distortion-relevant complexity.
- Direct trajectory and terminal-state quantizers.
- Equal-bit unrestricted coding controls for tractable small instances.
- At least **10% lower distortion** than the strongest computationally matched direct compressor on independently sampled videos.

The current terminal-only task should remain closed permanently.

### Blind-4

This candidate receives first redesign priority.

Preserve the 2022 event records as an unopened evaluation source. The present 16-match sample is development evidence.

Require:

1. A frozen definition of possession continuity, return passes, exclusion eligibility and independent match units.
2. A declared query distribution that includes difficult exclusion-sensitive rows without exploiting post-query selection.
3. Exact accounting of roster knowledge, row-selection metadata, omission indicators, codebook information and padding.
4. Competing witness coding, raw linked-path coding, direct bitmap compression, full-failure-player approximation and an adaptive mixture of these representations.
5. Evaluation beyond the currently exhausted two-player graph structure, such as longer paths, varying exclusion-set size or genuinely compositional queries.
6. At least **10% relative query-error reduction** over the strongest direct answer compressor at two of the three stated budgets, with a positive match-level confidence bound.

The present 1,024-bit advantage of 21 answers over direct witness coding falls dramatically below that standard. The simpler lossy answer representation already reverses it.

A future design must explain which structural property generalizes beyond a compact answer table.

### Blind-5

Require:

- A complete joint distribution over all three packet receptions.
- Explicit early and late decoding deadlines.
- A physically meaningful dependency model connecting present position, motion and future absolute coordinates.
- Permission for every baseline to optimize all three packet contents.
- Exhaustive early-packet position-motion splits, jointly optimized codebooks, repetition, XOR/FEC and a channel-only scheduling controller.
- At least 100 independent development videos or an independently justified power calculation.
- At least **10% relative reduction** in tracking loss over the best matched adaptive baseline.

A channel-state shuffle and a motion-history shuffle must distinguish the two claimed sources of improvement.

### Blind-6

Require:

- A public, reproducible population of actual candidate repairs and verified execution outcomes.
- Retention of zero-pass, one-pass, all-pass and heterogeneous-probability cases.
- At least 16 candidates per problem, or another scale where full direct codebook enumeration becomes a meaningful computational issue.
- An explicit scalable approximation or generalization contribution.
- Comparison against exact finite Bayes quantization wherever tractable, empirical weighted codebooks, direct membership summaries and candidate-ranking controls.
- At least **10% lower expected cost** than the strongest scalable matched baseline without increasing the predeclared false-approval ceiling.

Any claimed advantage over the unrestricted exact optimizer on its own finite objective would constitute an implementation error.

### Blind-7

Require:

- A measured or justified broadcast process with matched first- and second-order reception statistics.
- Explicit charges for generating and sharing the historical parity signal.
- A quantified bound on plan predictability from local visual information.
- A payoff model arising from actual task outcomes under predeclared actions.
- Comparison against the exact parity lookup, local plan prediction, unconditional fallback, fixed coordinated maneuvers and optimized decentralized policies.
- At least 100 independent initial game states evaluated with paired reception traces.
- At least **0.05 additional normalized utility** over the best matched lookup-based controller.

The parity-conditioned advantage must disappear under history shuffling while remaining distinguishable from local plan predictability.

---

## Final disposition

| Priority | Candidate | Recommended action |
|---:|---|---|
| 1 | Blind-4 | Redesign around compression advantages that survive direct answer coding. |
| 2 | Blind-1 | Establish a realistic retrieval architecture and measured question-dependent crossover. |
| 3 | Blind-2 | Investigate actual CAD editing failures and develop a solver-sensitive objective. |
| 4 | Blind-7 | Establish endogenous coordination uncertainty and charge shared information. |
| — | Blind-3 | Close terminal-only formulation. |
| — | Blind-5 | Close independent-innovation formulation. |
| — | Blind-6 | Close six-state certificate formulation. |

**Phase-4 authorization — none.**

The decisive issue is baseline resistance. Correct arithmetic establishes that an effect exists under a constructed distribution. Pilot admission requires evidence that the proposed mechanism provides value beyond the cheapest equally informed way of exploiting that effect. None of the seven currently clears that bar.