# Round 19 · Panel A — Three Counterexamples to Sender-Side Semantic Compression

| Rank | Proposal | Dogma under attack | Predicted reversal |
|---|---|---|---|
| **1** | **The Zero-Value Token Paradox** | Transmit tokens with the greatest immediate semantic utility first | An oracle semantic allocator loses **21 percentage points** to an allocator prioritizing individually inferior tokens |
| **2** | **The Better Search Paradox** | More exhaustive residual-VQ search produces a better semantic representation | Exact search wins by **20 pp** on complete messages but loses by **20 pp** on prefixes |
| **3** | **The Correlated Quantization Paradox** | Independent quantization errors provide better evidence diversity | Identical marginal quantization quality produces an **18.75 pp** factual accuracy reversal when background brightness changes |

All numerical predictions below are analytical constructions or prospective experimental thresholds. No experimental results are claimed.

---

## Shared experimental contract

The following applies to all three proposals.

### Wire accounting

\[
B_{\mathrm{wire}}=
8\left(
L_{\mathrm{payload}}+
L_{\mathrm{header}}+
L_{\mathrm{indices}}+
L_{\mathrm{codebook}}+
L_{\mathrm{parameters}}+
L_{\mathrm{RS}}+
L_{\mathrm{padding}}
\right).
\]

- Count every transmitted byte, including quantization ranges, random seeds, allocation masks, framing, checksums and entropy-coder termination.
- Charge representation-specific codebooks explicitly. Report both single-image and fixed-session amortized costs.
- Use identical packet boundaries, erasure realizations and transmission budgets.
- Optimize integer \(RS(n,k)\), source bitrate and, where applicable, unequal protection jointly on independent calibration data.
- Include clean delivery, independent packet erasures and burst erasures. Clean delivery permits \(k=n\).

### Mandatory competitors

| Family | Required implementations |
|---|---|
| Classical image coding | AVIF, WebP, JPEG, PNG, predictive lossless coding |
| Transform coding | Haar and block-DCT with optimized coefficient allocation |
| Scalar quantization | Range-adaptive scalar quantization with transmitted ranges and optimized RS |
| Neural compression | Frozen learned image compressor, VQGAN/RVQ, available frozen DeepJSCC or SwinJSCC sender with an explicitly charged digital interface |
| Semantic competitors | Task-aware token selection, predictive residual coding, direct structured representation |

Use the same frozen downstream model wherever the representation permits reconstruction into a common input domain. Also evaluate representation-specific optimal decoders to distinguish information loss from receiver mismatch.

### Causal and computational accounting

For each causal comparison, calculate both candidate representations through the same execution graph and select the transmitted candidate with one controlled switch. This equalizes actual computation, including candidate evaluation.

For external competitors, impose identical sender and receiver compute ceilings, measure actual wall-clock time, charge preprocessing and postprocessing, and report the complete rate–compute frontier.

Queries are generated after transmission. Every arm receives exactly the same images, queries, corruption realizations and scoring denominators. Missing answers count as failures.

---

# Proposal 1 — The Zero-Value Token Paradox

**Research direction:** Non-additive semantic utility, structured visual reasoning and source-side rate allocation.

**Central question:** Can a sender with a perfect semantic-importance oracle systematically allocate its bits worse than a sender that deliberately ignores the highest-ranked tokens?

## 1. The common intuition being refuted

> Given a fixed bit budget, the sender should repeatedly transmit whichever remaining token produces the greatest immediate reduction in downstream factual error.

This is stronger than ordinary attention-based allocation. The proposed victim is an **oracle with exact knowledge of the downstream task distribution and current marginal utility**.

## 2. The counterexample and anomaly prediction

### A visual routing document

Construct a high-resolution engineering schematic containing three independent routing systems. Each system has 128 parallel tracks, with hidden permutation switches connecting successive sections.

Every column contains labeled terminals. The receiver must answer unseen queries such as:

- Which terminal does this input reach?
- Which input supplies this output?
- Do two marked terminals belong to the same route?
- Reconstruct the entire end-to-end correspondence table.

Each switch contains an independently sampled permutation of 128 tracks.

```text
System A₁       [2 columns] ── x₁ ── [2 columns]

System A₂       [2 columns] ── x₂ ── [2 columns]

System B        [3 columns] ── y₁ ── [1 column] ── y₂ ── [3 columns]
```

The bracketed number counts columns whose internal correspondences are already known.

A switch costs 896 payload bits using a fixed-width permutation representation. The budget permits exactly two switches.

Evaluate destination queries uniformly over every pair of columns within each system, and every originating track.

### The oracle makes the wrong decision

| Switch | Immediate newly resolved column pairs | Selection by greedy oracle |
|---|---:|---|
| \(x_1\) | 4 | First |
| \(x_2\) | 4 | Second |
| \(y_1\) | 3 | Rejected |
| \(y_2\) | 3 | Rejected |

The oracle therefore resolves eight additional column pairs.

However, transmitting \(y_1,y_2\) resolves

\[
3\times1+1\times3+3\times3=15
\]

additional column pairs.

The nine additional end-to-end relations become available only when both lower-ranked switches arrive.

There are 33 column pairs in total, of which ten are initially known. Unknown destinations have Bayes accuracy \(1/128\).

| Allocation | Expected factual accuracy |
|---|---:|
| Greedy oracle | 54.90% |
| Uniformly random two-switch allocation | 56.40% |
| Complementary lower-ranked pair | **75.95%** |

**Predicted reversal: 21.05 percentage points against the oracle.**

Even uniform random selection beats greedy semantic importance in expectation.

The construction becomes especially revealing under a budget sweep.

| Available switches | Best standalone-first strategy | Complement-first strategy | Winner |
|---:|---:|---:|---|
| 1 | 4 resolved pairs | 3 resolved pairs | Standalone-first |
| 2 | 8 | 15 | Complement-first |
| 3 | 11 | 19 | Complement-first |
| 4 | 23 | 23 | Tie |

### The three-minute explanation

An individual bridge is valuable when it connects two large regions. Two individually smaller bridges can jointly connect a much larger region.

A sender assigning importance scores independently cannot see that interaction.

More disturbingly, repeatedly recomputing the **exact** marginal score after each transmission still fails.

### The proposed scientific discovery

Define conditional semantic complementarity as

\[
\Gamma_{ij}(S)=
U(S\cup\{i,j\})
-U(S\cup\{i\})
-U(S\cup\{j\})
+U(S).
\]

For the two rejected switches,

\[
\Gamma_{y_1y_2}(\varnothing)
=9(1-1/128).
\]

The broader hypothesis is that natural visual reasoning workloads exhibit sufficiently large positive complementarity to invalidate conventional token-importance allocation.

## 3. Two competing explanations

### H1 — Intrinsic semantic complementarity

The factual utility of a visual representation is substantially superadditive for structured tasks.

The important information lives in jointly recoverable relationships. Imperfect visibility of even one required component can destroy the utility of several correctly transmitted components.

Predictions:

- The reversal survives optimal Bayesian decoding.
- It appears with lossless switch representations.
- Its magnitude is predictable from the distribution of positive \(\Gamma_{ij}\).
- It survives replacing raw visual patches with learned latent tokens.

### H2 — Artificial topology or representation inefficiency

The anomaly results from an engineered graph, wasteful switch serialization, a weak receiver, or an evaluation distribution that excessively rewards long paths.

A predictive codec, graph-aware serialization, conventional image compression or differently weighted query population removes the advantage.

## 4. Decisive single-variable causal intervention

**Manipulated variable:** Which two equal-length information units are transmitted.

Everything else is frozen, including the source document, tokenization, receiver, candidate scores and computation.

| Arm | Allocation rule |
|---|---|
| A | Exact greedy marginal utility with recomputation |
| B | Maximum pairwise joint utility |
| C | Uniform random allocation |
| D | Largest visual reconstruction-error reduction |
| E | Joint utility with randomly permuted interaction scores |
| F | Optimal direct structured serialization subject to the same wire budget |

Calculate all six candidate allocations before selecting the active arm.

**Negative control.** Rearrange the seven columns in system B from \(3,1,3\) to \(3,3,1\), keeping the same number of terminals, switches and queries.

The largest standalone gain now becomes nine. Greedy selection discovers the complementary pair and the predicted disadvantage disappears.

This control changes the interaction structure while preserving the basic source size and evaluation workload.

**Strongest hostile competitors.** In addition to the shared classical and neural suite, transmit composed permutation products, entropy-coded permutations, graphical adjacency lists and arbitrary combinations of local and end-to-end correspondences.

The final comparison must include the best of these representations.

## 5. Cheapest decisive falsifier

**Budget:** At most 10 CPU-minutes, zero training, no downloaded assets.

Generate routing matrices directly in memory. Pixel rendering is unnecessary for the initial mechanism test.

1. Generate 1,000 independent permutation documents.
2. Enumerate all six two-switch subsets.
3. Evaluate every source terminal and column-pair destination query.
4. Repeat with the negative-control topology.
5. Generate additional topologies using random positive integer partitions of fixed column counts.
6. Compare fixed-width and enumerative permutation coding with optimal RS protection.

The exact construction is a mathematical sanity check. The randomized topology experiment is the first genuinely uncertain test.

### Numerical kill criteria

Terminate the broader hypothesis if any of the following occurs:

- The constructed gap is below **20 pp**, indicating an error in the formalization or implementation.
- The negative-control gap exceeds **1 pp**.
- Across the predeclared randomized topology distribution, greedy regret averages less than **3 pp**.
- Positive interaction magnitude fails to predict greedy regret with Spearman correlation above **0.4**.
- A simple compressed graph representation eliminates more than **90%** of the observed regret across the randomized instances.

The last criterion kills the proposed communication advantage even if the abstract counterexample remains valid.

## 6. Ideal public dataset and verifiable ground truth

| Dataset | Task | Ground-truth evaluation |
|---|---|---|
| Procedurally generated routing documents | Dense correspondence and connectivity | Exact permutation composition |
| SpaceNet road-network data | Routing and connectivity across spatial tiles | Reference graph reachability and path-length error |
| Public OpenStreetMap extracts | Directed multi-origin routing | Exact directed graph traversal |
| CLEVR | Multi-relation compositional queries | Executable scene-graph programs |

Fix the complete query manifest before evaluating any codec.

Primary metrics should include exact destination accuracy, reachable-pair accuracy, relation-chain correctness and complete routing-table reconstruction.

For road networks, separately measure false connections and missing connections to prevent a degenerate all-connected prediction.

## 7. Self-hostile kill check

### Can a direct 500-bit answer destroy the task?

Even a single uniformly random 128-track permutation contains approximately

\[
\log_2(128!)\approx716
\]

bits of entropy.

The complete four-switch document contains about 2,865 bits of independent structural information. A 500-bit message cannot encode the full correspondence workload losslessly.

Nevertheless, include an optimized 499-bit task-specific encoder and measure its achievable partial accuracy.

### Can classical compression destroy the discovery?

Quite possibly. The most dangerous opponent is a compact graph representation that transmits only strategically chosen composed mappings.

If it wins, the research must establish whether complementarity still predicts allocation decisions **within that stronger representation**.

### PhD-scale endpoint

A theory and empirical characterization of when semantic rate allocation is approximately submodular, when it becomes strongly complementary, and how this property changes with task composition, tokenization and source rate.

**Highest upside of the three proposals.** The counterexample attacks the definition of semantic importance itself.

---

# Proposal 2 — The Better Search Paradox

**Research direction:** Residual vector quantization, progressive semantic representation and generative-token search.

**Central question:** Can finding the globally best code sequence destroy semantic information that a worse search algorithm preserves?

## 1. The common intuition being refuted

> For a fixed residual-VQ codebook and transmission rate, a more exhaustive encoder search should produce a representation at least as useful as greedy encoding.

Search quality appears to be a straightforward improvement. No extra transmitted bits are required.

The anomaly arises because an encoder can trade meaning between the base token and the refinement token.

## 2. The counterexample and anomaly prediction

### A two-dimensional visual field

Construct a structured map containing \(64\times64\) independently queryable directional symbols.

Each symbol has one of four directions and three magnitudes, giving 12 distinct visual states.

Let

\[
u_i=\left(\cos\frac{i\pi}{2},\sin\frac{i\pi}{2}\right),
\quad i\in\{0,1,2,3\}.
\]

The original visual feature is

\[
x=a u_i,\qquad
a\in\{0.5,0.75,1.25\}.
\]

Use a fixed two-stage RVQ.

**Base codebook**

\[
C_1=\{u_0,u_1,u_2,u_3\}.
\]

**Refinement codebook**

\[
C_2=
\{0.25u_i\}_{i=0}^{3}
\cup
\{0.5u_i-u_{i+1}\}_{i=0}^{3}.
\]

Direction indices wrap modulo four.

The payload is exactly two base bits and three refinement bits per symbol.

### Greedy search

Greedy encoding chooses the nearest directional base token first.

Consequently, every symbol retains its correct direction in the base layer. The weak and medium magnitudes collide after refinement.

### Globally optimal search

For a weak symbol, the exact-search encoder discovers

\[
0.5u_i
=
u_{i+1}+
(0.5u_i-u_{i+1}).
\]

The complete representation is perfect.

However, the base token now points in a different direction.

The encoder has effectively borrowed the base-layer meaning to improve the complete reconstruction.

### A sharp Bayes-optimal reversal

Use the following source probabilities, with directions equally frequent.

| Direction group | Weak | Medium | Strong |
|---|---:|---:|---:|
| Horizontal | 60% | 20% | 20% |
| Vertical | 20% | 60% | 20% |

Score exact recovery of the original 12-state symbol. Use the Bayes-optimal classification rule for each received representation.

| Encoder | Complete-message accuracy | Base-only accuracy |
|---|---:|---:|
| Greedy RVQ | 80% | **60%** |
| Exact-search RVQ | **100%** | 40% |

Let \(q\) denote the probability that only the base layer is available.

\[
A_{\mathrm{greedy}}(q)=0.8-0.2q,
\]

\[
A_{\mathrm{exact}}(q)=1-0.6q.
\]

Therefore,

\[
\boxed{
A_{\mathrm{exact}}-A_{\mathrm{greedy}}
=0.2-0.4q
}
\]

| Base-only probability | Exact-search advantage |
|---:|---:|
| 0% | +20 pp |
| 25% | +10 pp |
| 50% | 0 pp |
| 75% | **−10 pp** |
| 100% | **−20 pp** |

The complete-message distortion of exact search is zero. Its factual reliability becomes worse once incomplete delivery is sufficiently common.

### The three-minute explanation

Greedy search selects a meaningful first token and uses subsequent tokens to refine it.

Exact search can select a misleading first token because it knows that a later token will correct the mistake.

Improving the search algorithm can therefore make the transmitted representation progressively less interpretable.

The scientific target is **semantic instability across prefixes of the same code sequence**.

## 3. Two competing explanations

### H1 — Semantic information migrates into refinements

Joint search exploits combinations in the additive codebook that generate excellent final reconstructions while producing ambiguous intermediate representations.

This changes the conditional information structure

\[
I(Y;Z_1),\qquad
I(Y;Z_2\mid Z_1),
\]

even when the total number of bits is fixed.

Predictions:

- Larger search beams increase base-token semantic ambiguity in susceptible codebooks.
- Prefix accuracy degrades under an optimal receiver.
- The effect correlates with the frequency of base-token reassignment.
- The reversal persists under alternative packetizations whenever a useful progressive-delivery regime remains.

### H2 — A decoder mismatch or protection artifact

The prefix decoder incorrectly interprets base tokens using their nearest geometric meaning. Alternatively, the experiment gives the greedy design an accidental advantage through unequal entropy coding, unequal computation or poor packet protection.

The analytical construction already removes ordinary decoder mismatch through Bayes-optimal decoding. The remaining concern is whether realistic codecs exhibit the same geometry.

## 4. Decisive single-variable causal intervention

**Manipulated variable:** The encoder's permitted search width.

Use identical codebooks and compute all complete candidate paths in every arm. Apply a search mask implementing the desired width.

| Arm | Permitted search |
|---|---|
| A | Greedy width 1 |
| B | Width 2 |
| C | Width 3 |
| D | Exhaustive width 4 |
| E | Exhaustive search with prefix-consistency constraint |
| F | Randomly selected candidate paths matched for full reconstruction distortion |

For the analytical source, the raw payload per document is

\[
4096(2+3)=20{,}480\text{ bits}.
\]

The specified two-dimensional codebooks require 24 bytes if their coordinates are serialized as signed quarter-unit integers. Add framing, packet indices and RS bytes explicitly.

### Negative control

Replace the cross-direction refinements with

\[
0.5u_i-u_{i+2}.
\]

This preserves exact complete reconstructions but sends weak symbols toward the opposite direction within the same horizontal or vertical group.

Under the specified source distribution, the prefix accuracy penalty disappears.

This separates the mere presence of base-token reassignment from the particular semantic collisions it creates.

### Two delivery experiments

1. **Progressive source access.** A receiver sometimes consumes only the physically available prefix. Sweep the same exogenous stopping probability for all arms.
2. **Packet erasure.** Optimize global RS, separate-layer RS, interleaving and source-rate allocation under the same total wire budget.

The progressive experiment isolates representation geometry. The erasure experiment determines its operational importance.

Include classical progressive DCT/Haar, predictive coding, range-adaptive scalar quantization, direct directional-symbol coding, frozen VQGAN and frozen residual-codebook models.

## 5. Cheapest decisive falsifier

**Budget:** At most 12 CPU-minutes, zero training.

1. Enumerate the 12 source states and all 32 RVQ paths.
2. Compute exact posteriors for every possible received prefix.
3. Verify the analytical crossing at \(q=0.5\).
4. Generate perturbed codebooks using fixed random coordinate perturbations.
5. Sweep source-frequency imbalance and search width.
6. Evaluate ordinary entropy coding, joint coding and optimized RS packetization.

The candidate search requires only small matrix calculations.

### Numerical kill criteria

- Kill the analytical implementation if either complete or base-only accuracy differs from the derived value by more than **0.1 pp**.
- Kill the proposed mechanism if the negative control retains more than **1 pp** of prefix disadvantage.
- Kill the generality claim if fewer than **20%** of predeclared mildly perturbed codebooks exhibit a crossing with at least **5 pp** disadvantage somewhere in the stopping-probability sweep.
- Kill the practical packet-loss claim if optimized RS reduces the disadvantage below **2 pp** throughout the tested erasure range.
- Kill the broader neural-codec direction if subsequent frozen real-codebook experiments show no reproducible prefix-information reduction despite materially improved complete reconstruction.

The last test requires public model assets and belongs to the follow-up stage.

## 6. Ideal public dataset and verifiable ground truth

| Dataset | Visual workload | Primary metric |
|---|---|---|
| Procedural directional rasters | Dense direction, magnitude and spatial relationship queries | Exact symbol and relation recovery |
| KITTI optical-flow benchmark | Dense motion directions and magnitude bins | Endpoint error, angular error and exact predefined region predicates |
| DOTA | Oriented objects, direction relationships and object classes | Oriented detection, correspondence and attribute accuracy |
| CLEVR | Object attributes, positions and relational programs | Exact executable-query accuracy |

The realistic experiment should encode images or dense visual features with frozen residual quantizers, then measure both prefix factual information and complete reconstruction.

Report the complete accuracy curve as a function of prefix length, including the area under that curve.

## 7. Self-hostile kill check

### A direct codec is extremely dangerous

The artificial source has only 12 possible symbol states. A four-bit direct symbol index can outperform the five-bit RVQ design.

Indeed, a factorized representation can preserve direction in the base layer and magnitude in the refinement layer, eliminating the entire constructed problem.

This is an essential hostile control.

The artificial example establishes that **better encoder optimization can be harmful within a fixed representation family**. It does not establish RVQ superiority over a source-specific classical codec.

A 499-bit sender cannot encode the full independently sampled 4,096-symbol field, whose entropy is approximately 13,807 bits.

### The strongest additional attack

Allow optimal global protection across base and refinement packets. If complete-stream protection dominates progressive delivery across every practical operating point, the application becomes narrow.

### PhD-scale endpoint

Develop a characterization of additive codebooks in which complete-message optimization preserves prefix semantics, investigate whether modern learned residual quantizers violate it, and derive search objectives controlling the resulting tradeoff.

**Most directly aligned with VQGAN, VAR and generative semantic communication.**

---

# Proposal 3 — The Correlated Quantization Paradox

**Research direction:** Quantization dependence, multi-view evidence and dense factual recovery.

**Central question:** Can the same scalar quantizer, with identical distortion at every individual location, produce radically different semantic information simply by changing how its random decisions are coordinated?

## 1. The common intuition being refuted

> Independent quantization errors across complementary visual observations maximize evidence diversity and therefore improve downstream factual robustness.

The proposed counterexample predicts that the optimal dependence structure reverses when a nuisance brightness offset changes.

## 2. The counterexample and anomaly prediction

### A paired visual document

Construct two registered observations of a densely structured latent ink mask

\[
S\in\{-1,+1\}^{64\times64}.
\]

The receiver must recover the visual mask and answer unseen spatial, structural and content queries.

At each location, define two continuous intensity observations

\[
X_1=\frac14+\frac{3}{16}S,
\]

\[
X_2=b+\frac{3}{16}S.
\]

Use two background regimes:

- **Aligned backgrounds:** \(b=1/4\).
- **Offset backgrounds:** \(b=3/4\).

Both views carry the same latent visual evidence. The second background brightness changes.

Quantize each observation into one bit with stochastic thresholding:

\[
Q(X,U)=\mathbf 1[X>U],
\qquad U\sim\mathrm{Uniform}(0,1).
\]

The receiver knows the threshold sequence through a transmitted seed.

Every arm has identical single-observation statistics:

\[
\mathbb E[Q\mid X]=X,
\]

\[
\mathbb E[(Q-X)^2\mid X]=X(1-X).
\]

### Three quantization policies

| Policy | Threshold relationship |
|---|---|
| Independent | \(U_2\) sampled independently of \(U_1\) |
| Shared | \(U_2=U_1\) |
| Half-period shifted | \(U_2=(U_1+1/2)\bmod 1\) |

The quantizer, marginal error distribution, transmitted bit count and source population remain unchanged.

### Why the reversal occurs

A threshold reveals the hidden ink state exactly whenever it lies between the two possible intensities.

For the first view, this informative interval is

\[
I_1=[1/16,7/16].
\]

It has width \(3/8\).

For the second view:

- Aligned backgrounds produce the same informative interval.
- Offset backgrounds produce the disjoint interval \([9/16,15/16]\).

If neither observation reveals the state, a balanced-prior receiver guesses with accuracy \(1/2\).

Consequently,

\[
A=\frac12+\frac12P(\text{at least one informative threshold}).
\]

The exact predictions are:

| Quantization policy | Aligned backgrounds | Offset backgrounds |
|---|---:|---:|
| Shared thresholds | 68.75% | **87.50%** |
| Independent thresholds | 80.47% | 80.47% |
| Half-period shifted thresholds | **87.50%** | 68.75% |

**The winner becomes the loser after a brightness change.**

The shared-versus-shifted gap reverses from −18.75 pp to +18.75 pp.

The independent policy loses by approximately seven percentage points to the best correlated policy in both regimes.

### The three-minute explanation

A quantization decision is useful only when its threshold crosses a meaningful distinction.

Two independent quantizers sometimes spend their informative decisions on the same locations.

Coordinating their decisions can increase coverage. But a harmless brightness offset changes which coordination policy produces redundant evidence.

Ordinary per-token distortion measurements cannot distinguish these policies.

### The proposed scientific discovery

The relevant quantity is the joint coverage of task-discriminative quantization boundaries.

For two observations, let \(E_i\) indicate whether quantization preserves a particular factual distinction. Then

\[
P(E_1\cup E_2)
=
P(E_1)+P(E_2)-P(E_1\cap E_2).
\]

Conventional marginal quantization objectives control the first two terms. The intersection determines the anomaly.

## 3. Two competing explanations

### H1 — Quantization dependence controls factual evidence coverage

The sender can manipulate the joint distribution of evidence without changing individual-token reconstruction quality.

Predictions:

- The effect survives Bayes-optimal decoding.
- It occurs without erasures.
- It follows the overlap of informative intervals.
- A continuous brightness sweep produces a sign-changing response curve.
- The same principle transfers to repeated visual attributes, aligned latent channels and multi-view documents.

### H2 — The gain comes from an artificial dither side channel or redundant source

The receiver exploits knowledge of random thresholds that competing representations do not possess. Alternatively, the source contains unnecessary replicated information that should have been eliminated through predictive coding.

A deterministic threshold, direct mask representation or classical multi-view transform may dominate all three arms.

This is the main threat to the proposal.

## 4. Decisive single-variable causal intervention

**Manipulated variable:** The dependence between the two quantization thresholds.

At every location, generate all candidate thresholds using the same counter-based pseudorandom computation.

Use the same fixed-length seed field, policy field, framing and decoder execution graph.

| Arm | Intervention |
|---|---|
| A | Independent thresholds |
| B | Shared thresholds |
| C | Half-period shifted thresholds |
| D | Thresholds permuted across unrelated spatial locations |
| E | Oracle dependence chosen from background information |
| F | Deterministic optimized quantization |

The two transmitted \(64\times64\) binary fields require exactly 1,024 payload bytes before metadata and RS.

All source parameters unavailable a priori to the receiver are charged.

### Negative control

Permute the second observation's threshold assignments across locations while maintaining the same marginal threshold histogram.

The shared-versus-shifted distinction should collapse toward the independent result.

A second control rotates both threshold sequences together. This preserves their relative dependence and should preserve the predicted outcome in expectation.

### Strongest hostile competitors

- AVIF, WebP, JPEG and PNG on stacked registered observations.
- Predictive coding of the second observation from the first.
- Haar sum-and-difference representation.
- DCT with optimized quantization tables.
- Jointly optimized range-adaptive scalar quantization plus RS.
- Deterministic ink-sensitive thresholding.
- Direct binary-mask compression.
- Frozen learned paired-image compression and learned visual-token representations.

Also evaluate threshold information unavailable to the receiver. This distinguishes the proposed public-threshold mechanism from ordinary independent random rounding.

## 5. Cheapest decisive falsifier

**Budget:** At most 8 CPU-minutes, zero training.

1. Generate 1,000 balanced, independently sampled visual fields.
2. Use exact finite-grid threshold enumeration to recover the theoretical probabilities.
3. Sweep second-view background brightness from 0.25 to 0.75.
4. Add independent spatial texture, contrast variation and registration errors.
5. Evaluate both Bayes-optimal local recovery and whole-mask structural accuracy.
6. Compare direct mask coding, predictive coding and optimized deterministic quantization.

The analytical portion requires only small integer arrays and lookup tables.

### Numerical kill criteria

- Kill the implementation if either endpoint differs from its analytical accuracy by more than **0.2 pp**.
- Kill the proposed dependence mechanism if spatial permutation retains more than **2 pp** of shared-versus-shifted difference.
- Kill the generality claim if independent nuisance variation of standard deviation 0.05 removes the sign reversal or reduces both endpoint gaps below **5 pp**.
- Kill the paired-document application if deterministic joint quantization or predictive scalar coding dominates the best coordinated policy by more than **3 pp** throughout the rate sweep.
- Kill the broader research direction if the measured overlap of informative intervals explains less than **50%** of accuracy variation on held-out synthetic document families.

## 6. Ideal public dataset and verifiable ground truth

| Dataset | Construction or task | Verifiable metric |
|---|---|---|
| Omniglot | Registered renderings of handwritten characters under different backgrounds | Exact foreground-mask recovery and character identification |
| DIBCO document benchmarks | Controlled paired degradation of labeled document images | Foreground F-measure and skeleton connectivity |
| COCO panoptic annotations | Multiple appearances of the same annotated scene | Mask IoU, object adjacency and region relations |
| CLEVR | Re-rendered scenes under controlled appearance changes | Exact object attributes and executable spatial queries |

For rendered pairs, preserve the original ground-truth mask or scene graph.

The receiver evaluates complete segmentation, connected components, holes, containment, relative positions and randomly selected local factual queries.

Real-data postprocessing must use a fixed rule across arms, including identical failure handling.

## 7. Self-hostile kill check

### Direct transmission is a serious threat

The constructed latent mask contains 4,096 independent bits. Its two stochastic observations consume 8,192 payload bits.

Direct mask transmission can therefore dominate the idealized example.

This is intentional as a hostile test. The construction isolates a previously invisible property of quantization dependence.

A 499-bit message remains insufficient for lossless recovery of the independently sampled mask.

### Can classical Haar coding eliminate the effect?

Yes, if the sender knows exactly which content is shared and can separate the common signal from the background offset.

The scientifically interesting regime requires more realistic paired observations with shared and private visual information, where the sender cannot discard either observation without harming some held-out queries.

The follow-up benchmark must therefore include distinct annotations or independent content in each view, alongside their shared structure.

### PhD-scale endpoint

Establish a theory connecting quantization-error dependence to preservation of discriminative visual evidence, then investigate whether learned tokenizers can control this dependence under unknown future query distributions.

**Highest mathematical elegance, highest risk of being defeated by simple predictive coding.**

---

# Final panel assessment

## Comparative scientific value

| Criterion | 1. Zero-Value Token | 2. Better Search | 3. Correlated Quantization |
|---|---|---|---|
| Strength of conventional intuition attacked | Very high | Very high | High |
| Exact analytical reversal | Yes | Yes | Yes |
| Bayes-optimal receiver counterexample | Yes | Yes | Yes |
| Genuine multi-query representation | Strong | Strong | Strong |
| Dependence on specially engineered data | Moderate | High | High |
| Vulnerability to classical compression | Moderate | High | Very high |
| Alignment with generative semantic communication | High | Very high | High |
| Cheap initial falsification | Excellent | Excellent | Excellent |
| Potential for a 1–2 year research program | **Highest** | **High** | Exploratory |

## Recommended research bet

### First choice — The Zero-Value Token Paradox

The strongest possible result would establish that even a perfect semantic-importance estimator is insufficient for efficient communication.

The central research question is:

> **Under what conditions does maximizing the immediate factual value of every transmitted token produce a systematically inferior semantic representation?**

This question remains meaningful across classical image codecs, learned compression, graph representations, generative visual tokens and foundation-model receivers.

### Second choice — The Better Search Paradox

The strongest model-specific direction for a researcher already experienced with RVQ, VQGAN and VAR.

The decisive empirical figure would plot full-message distortion and prefix factual accuracy against encoder search width. A reproducible divergence on frozen public codebooks would justify substantial follow-up work.

### Third choice — The Correlated Quantization Paradox

Retain as a low-cost mathematical exploration. Advance it only if the dependence-driven reversal survives strong deterministic and predictive compression baselines on nonredundant visual observations.

---

**Scientific boundary:** None of these constructions contradicts the monotonicity of the optimal Shannon rate–distortion function. They challenge widely used assumptions about semantic allocation, encoder optimization and quantization design within constrained representation families. The distinction is essential to making the eventual discovery defensible.