# R11-REV — Independent blind adversarial review

## Final verdict: **ADVANCE 0/7**

Several candidates contain genuinely interesting mathematical counterexamples. None survives the combined requirements of novelty, equal-resource classical competition, realistic scaling, and a decisive AI-oriented research program.

The strongest mathematical construction is **Blind-1**. The strongest finite-block communication result is **Blind-7**. Both lose important parts of their scientific significance under cross-symbol coding.

I independently executed the numerical checks using the specified frozen Python interpreter, entirely in memory, without writing scripts or temporary files. I also conducted additional experiments on real handwritten images and checked relevant literature, including the cited December 2026 preprints.

One reproducibility qualification matters. Blind-5 omits its actual probability tables. I reconstructed compatible integer-valued distributions that reproduce all the advertised numerical results. This establishes the existence of the claimed counterexample, although I cannot certify that the reconstructed tables are identical to the original ones.

## 1. Official scorecard

| Candidate | Mechanism /10 | Classical resilience /10 | Novelty /10 | Phase-4 value /10 | Total /40 | Decision |
|---|---:|---:|---:|---:|---:|---|
| **Blind-1** | 9 | 5 | 5 | 5 | **24** | REJECT |
| **Blind-2** | 8 | 3 | 2 | 4 | **17** | REJECT |
| **Blind-3** | 8 | 2 | 2 | 5 | **17** | REJECT |
| **Blind-4** | 7 | 1 | 2 | 2 | **12** | REJECT |
| **Blind-5** | 8 | 2 | 3 | 5 | **18** | REJECT |
| **Blind-6** | 9 | 3 | 4 | 3 | **19** | REJECT |
| **Blind-7** | 9 | 4 | 3 | 5 | **21** | REJECT |

The scores measure research-program worthiness. A mathematically correct construction can earn a low overall score when a standard competing method already explains or defeats it.

### Most consequential new findings

| Candidate | Independent adversarial finding |
|---|---|
| Blind-1 | A classical block source code achieves perfect winner recovery at 3 bits/vector and asymptotic distortion **2.67662**, inside the advertised 10% distortion allowance. |
| Blind-2 | At five transmitted bits, exhaustive optimization selects **six codewords on both channels**. Adaptation gain falls to **0.50%**. |
| Blind-3 | Ordinary posterior-mean Wasserstein transport exactly regenerates both proposed policies and their optimal values. |
| Blind-4 | A stronger systematic baseline obtains 50% exact accuracy. The proposed solution is ordinary source-side function computation plus parity. |
| Blind-5 | A fixed mixed-confidence first pass, using the same two model evaluations, achieves **joint MAP accuracy**, improves Hamming and Brier, and matches the best count error. |
| Blind-6 | The mathematical phenomenon survives moderate perturbations, but the initial visible distribution is already exact. An empirical Gaussian receiver fitted to real images exhibited **zero corresponding modal windows across 32 tested conditions**. |
| Blind-7 | A simple three-note spread code achieves **0.343312**, beating the proposed burst code's **0.344391**. At five notes the spread code reaches **0.312829**. |

---

# 2. Individual hostile reviews

## Blind-1 — Higher-rate VQ annihilates relational semantics

**Score: 24/40 — REJECT**

### A. Exact mathematical verification

I implemented integer-scaled subset dynamic programming over all 4,096 subsets of the 12-point source.

For each cluster \(S\), the distortion and semantic costs were computed through the pairwise-distance identity

\[
d(S)=\frac{1}{|S|}\sum_{i<j\in S}\|x_i-x_j\|^2,
\]

\[
r(S)=|S|-\frac{1}{|S|}\sum_y n_y(S)^2.
\]

The recurrence enumerates unordered partitions by requiring the lowest-index remaining observation to belong to the next cluster. I retained the minimum and maximum semantic risks among all distortion-optimal partitions and counted all optima.

| \(K\) | Optimal distortion | Minimum Brier | Maximum Brier | Optimal partitions |
|---:|---:|---:|---:|---:|
| 4 | \(86/9\) | 0 | 0 | 1 |
| 5 | 7 | 0.25 | 0.25 | 1 |
| 6 | \(11/2\) | 0.25 | 0.25 | 4 |
| 7 | 4 | 0.25 | 0.25 | 6 |
| 8 | \(5/2\) | 0.25 | 0.25 | 4 |
| 9 | 1 | 0.25 | 0.25 | 1 |
| 10 | \(2/3\) | \(1/6\) | \(1/6\) | 7 |
| 11 | \(1/3\) | \(1/12\) | \(1/12\) | 6 |
| 12 | 0 | 0 | 0 | 1 |

**All central clean-source claims are correct.**

At \(K=8\), the four optimal partitions merge the four low-contrast examples and allocate the remaining seven clusters to the eight high-contrast examples.

The distortion improvement is **73.8372%**, and Bayes classification accuracy falls from 100% to 75%.

An independent weighted-objective DP gives

\[
\min_Q(3D+20R)=\frac{25}{2}.
\]

Therefore,

\[
D+\frac{20}{3}R\geq\frac{25}{6}.
\]

The advertised consequences are exact.

- At \(D\leq2.75\), \(R\geq0.2125\).
- At \(R=0\), minimum distortion is \(25/6=4.166667\).
- Sixteen eight-cluster partitions attain the latter minimum.

### B. Gaussian and prior perturbations

For clean-optimal codebooks frozen before adding independent Gaussian measurement noise, I calculated decision-boundary crossing probabilities.

At \(\sigma=0.4\), I obtain the stronger conservative bounds

\[
R_4\leq0.000407,\qquad R_8\geq0.249560.
\]

These imply the dossier's stated inequalities.

The lower bound follows by retaining the common probability mass with which every low-contrast example reaches the merged centroid. Additional posterior information cannot remove the impurity of that shared mass.

| Noise standard deviation | Upper bound on \(R_4\) | Lower bound on \(R_8\) |
|---:|---:|---:|
| 0.4 | 0.000407 | 0.249560 |
| 0.6 | 0.018422 | 0.243539 |
| 0.8 | 0.077100 | 0.231935 |

These are fixed-codebook guarantees. They do not establish global optimality after retraining on a continuous Gaussian mixture.

With winner weights \(2:1:1:1\), the clean reversal also survives. The eight-cluster optimum gives \(D=2.16,\ R=0.24\).

### C. Normalization baselines

| Transformation | \(R_4\) | \(R_8\) | Reversal survives? |
|---|---:|---:|---|
| Original | 0 | 0.2500 | Yes |
| Per-coordinate standardization | 0 | 0.2500 | Yes |
| Full covariance whitening | 0.4167 | 0.2500 | No |
| Remove nuisance coordinate | 0 | 0 | No |

Simple variance normalization does not explain away the construction. Full whitening eliminates the reversal by changing the lower-rate geometry. It also damages the lower-rate representation.

A full orthogonal PCA rotation preserves Euclidean distances and therefore preserves the example. Truncation changes the objective.

### D. Decisive classical counterexample — block source coding

This is the most important finding for Blind-1.

The proposed universal frontier applies to a **single source vector with eight possible messages**.

The source factors into an independent two-bit winner and a ternary style/amplitude variable. A classical encoder can transmit the winner losslessly and use one additional bit per vector, averaged across a block, to compress the ternary variable.

I constructed the following feasible ternary test channel, ordering the styles as \((2,0),(6,3),(6,-3)\).

\[
P(\hat S\mid S)=
\begin{pmatrix}
.864 & .068 & .068\\
.082 & .900 & .018\\
.082 & .018 & .900
\end{pmatrix}.
\]

Python evaluation with conditional-mean reconstruction gives

\[
I(S;\hat S)=0.990123314,
\]

\[
D=2.676621305,\qquad R=0.
\]

Thus the total asymptotically achievable rate is

\[
2+0.990123314<3\text{ bits/vector}.
\]

| Scheme | Rate | Distortion | Semantic Brier |
|---|---:|---:|---:|
| Unconstrained eight-entry VQ | 3 | 2.5000 | 0.2500 |
| Proposed nested VQ | 3 | 4.1667 | 0 |
| Classical block source coding | 3 | **2.6766** | **0** |

This is an information-theoretic achievability result with sufficient block length. It requires shared codebooks and incurs block latency and encoder search costs. It does not claim an instantaneous three-bit implementation.

Nevertheless, it defeats the extension of the proposed 10%-distortion impossibility to general three-bit-per-vector communication.

### E. Real-image experiment

I trained a small neural image classifier on the first 1,400 examples of the public scikit-learn handwritten-digits dataset and evaluated the remaining 397 examples. Classification accuracy was 90.93%.

The relational label was the quadrant with maximum integrated image intensity, excluding tied maxima. I fitted k-means tokenizers over raw images, 16-dimensional PCA features, and learned classifier embeddings, averaging four initialization seeds with six restarts each.

Held-out empirical relational Brier scores were:

| \(K\) | Pixels | PCA-16 | Learned embedding |
|---:|---:|---:|---:|
| 4 | 0.6851 | 0.6869 | 0.7093 |
| 8 | 0.5813 | 0.5766 | 0.6041 |
| 16 | 0.5143 | 0.5160 | 0.5734 |
| 32 | 0.4605 | 0.4531 | 0.5356 |
| 64 | 0.4240 | 0.4313 | 0.5287 |
| 128 | 0.4198 | 0.4217 | 0.5112 |

Every tested representation improved as codebook size increased.

This is a small exploratory experiment. It does not substitute for DINOv2, CLIP, VQGAN or ChartQA, and the fitted k-means solutions carry no global-optimality certificate.

The relevant visual-tokenizer literature already studies reconstruction and semantic alignment jointly, including [DINO-Tok](https://arxiv.org/abs/2511.20565) and the 2026 [unified rate-distortion treatment of visual quantization](https://arxiv.org/abs/2609.02107).

### Verdict

The theorem is valuable as a warning that globally optimal squared-error partitions need not form a semantic refinement hierarchy.

The practical contribution remains unestablished. The source is small, its geometry is carefully selected, and standard block coding defeats the strongest proposed practical consequence.

**Reject. Preserve the mathematical counterexample as a possible supporting result.**

---

## Blind-2 — Bursts reward finer representations

**Score: 17/40 — REJECT**

### A. Exhaustive verification

For each encoder and delivery mask \(M\), I evaluated the exact posterior-mean risk

\[
R(f,M)=\frac{1}{150}
\sum_{G\in\mathcal P(f,M)}
\sum_{x\in G}(x-\bar x_G)^2.
\]

The eight mask probabilities were calculated directly from the stationary Markov law.

Fixing the first codeword to zero removes the irrelevant common XOR symmetry. This leaves exactly \(8^5=32,768\) encoders.

| Exact cardinality | IID | Bursty | Symmetrized burst |
|---:|---:|---:|---:|
| 1 | 0.11666667 | 0.11666667 | 0.11666667 |
| 2 | 0.03791667 | 0.06727917 | 0.06727917 |
| 3 | 0.03541667 | 0.05946667 | 0.05986667 |
| 4 | **0.03333333** | 0.05734861 | 0.05798333 |
| 5 | 0.03902778 | 0.05612500 | 0.05727361 |
| 6 | 0.04500000 | **0.05570278** | **0.05660000** |

Confirmed.

There are six normalized IID optima and two normalized burst optima.

Representative encoders are

\[
f_{\rm IID}=(0,0,1,3,7,7),
\]

\[
f_{\rm burst}=(0,2,6,3,7,5).
\]

The expected delivery count is 1.5 in both cases. An input-independent erasure process with receiver-visible erasures gives capacity 0.5 bits/use here.

The cross-evaluation numbers are also correct, with a qualification that different IID-optimal bit permutations produce different burst risks.

| Quantity | Recomputed |
|---|---:|
| Burst-optimal encoder on IID | 0.04527778 |
| Corresponding IID regret | 0.01194444 |
| Best IID-optimal permutation on burst | 0.05785833 |
| Corresponding burst regret | 0.00215556 |
| Best common encoder | 0.04559583 |
| Adaptive encoder | 0.04451806 |
| Relative adaptation gain | 2.36376% |

### B. What symmetrization establishes

The symmetrized channel has mask probabilities

\[
(0.45125,\underbrace{0.01625,\ldots,0.01625}_{6},0.45125).
\]

Fully delivered and fully erased messages jointly account for 90.25% of observations.

The injective encoder benefits because fully delivered blocks expose irreversible quantization error. Symmetrization confirms that privileged temporal positions are unnecessary for this effect.

This is a legitimate finite-block mechanism.

### C. Longer blocks — exact counterexample to scaling

I extended the exhaustive search to four and five transmitted bits.

The five-bit calculation enumerated \(32^5=33,554,432\) normalized encoders using precomputed transitions between partitions of the six-symbol source.

| Transmitted bits | IID optimal cardinality | Burst optimal cardinality | Adaptive loss | Fixed loss | Gain |
|---:|---:|---:|---:|---:|---:|
| 3 | 4 | 6 | 0.0445181 | 0.0455958 | 2.364% |
| 4 | 4 | 6 | 0.0384051 | 0.0394335 | 2.608% |
| 5 | **6** | **6** | 0.0338419 | 0.0340121 | **0.500%** |

The cardinality reversal disappears after adding only two transmitted bits.

### D. Prior, Gaussian source and interleaving

A mildly center-weighted prior proportional to \((1,2,3,3,2,1)\) changes the optimal burst cardinality to five. Adaptation gain falls to 1.85%.

For a continuous standard Gaussian source restricted to six equal-probability quantization bins, exhaustive code assignment still produces the four-versus-six reversal. Including the irreducible within-bin variance gives an adaptation gain of approximately 4.01%.

That experiment supports limited generality. It does not solve unrestricted continuous-source channel optimization.

I also tested ordinary interleaving. Sampling every \(d\)-th channel use replaces persistence \(\rho\) by \(\rho^d\).

| Interleaving depth | Effective persistence | Burst-optimal cardinality | Absolute adaptation gain |
|---:|---:|---:|---:|
| 1 | 0.9000 | 6 | 0.001078 |
| 2 | 0.8100 | 5 | 0.000811 |
| 4 | 0.6561 | 4 | 0.000568 |
| 8 | 0.4305 | 4 | 0.000467 |
| 16 | 0.1853 | 4 | **0** |

Interleaving consumes latency, which must be matched in any practical comparison.

### E. Classical absorption

The objective is precisely channel-optimized vector quantization for a source transmitted over a channel with memory. Existing work explicitly optimizes COVQ under Markovian noise, including [Alajaji and collaborators' channel-memory study](https://mast.queensu.ca/~communications/Papers/covq-nbndc-cwit11.pdf).

The exact cardinality reversal may be a useful example within that framework. Encoding a six-level attribute extracted from dSprites would leave the mathematical optimization unchanged.

There is also an uncharged conditioning assumption. The adaptive policy requires the sender to know which channel law applies. With rapidly varying regimes and no pilots or feedback, that information needs an operational source.

### Verdict

The construction is correct and interpretable. Its primary phenomenon disappears under a modest block-length extension and ordinary interleaving.

**Reject. Classical finite-block COVQ absorbs the contribution.**

---

## Blind-3 — Capacity-matched channels induce extreme generation

**Score: 17/40 — REJECT**

### A. Numerical optimization

Solving the binary entropy equation gives

\[
p_{\rm BSC}=0.214501744859829,
\qquad b=1-2p=0.570996510281.
\]

The quoted rounded crossover probability therefore gives the intended capacity to numerical precision.

I enumerated all 16 deterministic binary senders and solved the randomized-decoder linear programs, including separate absolute-value variables for each channel's TV penalty.

| Channel | Policy M | Policy E | Exact posterior sampling |
|---|---:|---:|---:|
| BSC | **0.035742415** | 0.560312857 | 0.051690299 |
| BEC | 0.056640625 | **0.046875000** | 0.056640625 |

Posterior-sampling penalties relative to the respective optimum were 44.619% and 20.833%.

The best common encoder-decoder policy achieves

\[
J_{\rm shared}=0.046191520.
\]

Channel-specific policies achieve

\[
J_{\rm adaptive}=0.041308707,
\]

a **10.5708%** reduction.

### B. Randomized-policy bounds

The dossier leaves \(\tau\) undefined. The advertised BSC inequality is correct when

\[
\tau=P(|Y|=1).
\]

For arbitrary randomized binary encoding, I verified the relevant conditional-mean inequality at every deterministic encoder vertex,

\[
|\mathbb E[X\mid U=u]|\leq\frac{5b}{8}.
\]

Its linear probability form extends to randomized encoders.

Consequently,

\[
\mathbb E[XY]_{\rm BSC}
\leq\frac{5b}{8}\mathbb E|Y|
=\frac{5b}{16}(1+\tau).
\]

For BEC, the erased observation is independent of the source, so

\[
\mathbb E[XY]_{\rm BEC}
\leq\frac14\mathbb E|X|
=\frac5{32}.
\]

If \(\tau\) means total variation distance, the proposed BSC inequality is false. Policy M itself would violate it at zero TV.

For the shared decoder, the same sender and non-erased decoder actions give

\[
\mathbb E[XY]_{\rm BEC}
=\frac{1}{4b}\mathbb E[XY]_{\rm BSC}.
\]

Combining this identity with the extreme-mass bound and the TV penalties recovers the shared optimum, including randomized senders. Policy M attains the bound.

### C. Fatal novelty check — direct optimal transport

The exact posterior means are:

| Channel | Posterior-mean atoms | Probability masses |
|---|---|---|
| BSC | \(-0.35687282,+0.35687282\) | \(0.5,0.5\) |
| BEC | \(-0.625,0,+0.625\) | \(0.125,0.75,0.125\) |

For any reconstruction generated from the observation,

\[
\mathbb E(X-Y)^2
=
\mathbb E(X-\mathbb E[X\mid U])^2+
\mathbb E(\mathbb E[X\mid U]-Y)^2.
\]

Under perfect perception, the second term is minimized by optimal transport from the posterior-mean distribution to \(P_X\).

I implemented monotone quantile matching independently.

For the BSC, it allocates each half-mass posterior-mean atom to 25% extreme outputs and 75% moderate outputs.

For the BEC, the two nonzero posterior-mean atoms each have exactly the mass required by the corresponding extreme output. The erased atom fills the remaining moderate outputs.

**The transport solution reproduces Policies M and E exactly.**

This is a direct application of [Freirich et al., A Theory of the Distortion-Perception Tradeoff in Wasserstein Space](https://arxiv.org/abs/2107.02555).

More damaging to the proposed empirical novelty, [Posterior-Mean Rectified Flow](https://arxiv.org/abs/2410.00418) already develops the corresponding learned image-restoration approach. The idea has also been extended to [latent face restoration](https://arxiv.org/abs/2507.00447).

The cited [December 2026 lattice RDP paper](https://arxiv.org/abs/2612.11440) studies Gaussian coding with limited common randomness and interpolation. Its use of posterior sampling within a particular construction does not establish general posterior-sampling optimality.

### D. Hidden assumptions and perturbations

The 100% extreme-output result exploits exact matching between the extreme source mass and the channel delivery probability.

For symmetric extreme mass \(\alpha\) and BEC delivery probability \(c\), quantile matching gives the delivered extreme fraction

\[
\min(1,\alpha/c).
\]

At \(\alpha=0.1,\ c=0.25\), it becomes 40%. The precise 100% headline is adjustable through source design.

The zero-TV-weight numbers also require a reconstruction alphabet restricted to the four source levels.

| Decoder alphabet | BSC minimum \(D\) | BEC minimum \(D\) |
|---|---:|---:|
| Four original values | 0.0826568 | 0.1328125 |
| Continuous posterior mean | **0.0775354** | **0.0849609** |

Finally, both optimal senders transmit the same sign. The entire adaptation benefit comes from the decoder.

For an unknown but block-constant channel law, a decoder can identify the BEC whenever it observes an erasure. Under equal channel priors, its regime-classification error is at most

\[
\frac12(0.25)^L.
\]

At eight observations, this is \(7.63\times10^{-6}\), with no additional pilots.

### Verdict

The reversal is mathematically clean. Its magnitude follows from the deliberately matched probability masses, and classical optimal transport predicts the entire policy.

A competitive neural experiment would need to beat posterior-mean transport and rectified-flow baselines. Beating posterior sampling alone would provide little scientific discrimination.

**Reject. The central contribution is already explained by established RDP theory and contemporary generative restoration.**

---

## Blind-4 — Counterexample certificate transmission

**Score: 12/40 — REJECT**

### A. Fano enumeration

I enumerated all \(7!=5,040\) vertex permutations, obtaining exactly 30 distinct labeled Fano planes.

Each plane has seven triples. Every vertex occurs in three triples, and every vertex pair occurs exactly once.

The number of monochromatic triples across all 128 binary states is distributed as follows.

| Monochromatic triples | States |
|---:|---:|
| 1 | 70 |
| 2 | 42 |
| 4 | 14 |
| 7 | 2 |

There are no states without a valid certificate.

The three-bit witness index plus XOR parity survives all four possible single-erasure positions.

### B. Exhaustive competing encoders

I enumerated all

\[
\binom{130}{3}=357,760
\]

three-row multisets for each family. Decoding was optimized independently for every received cell.

| Encoder family | Exact success | Graded success |
|---|---:|---:|
| Systematic bits forming a Fano line | 43.750% | 62.500% |
| **Best systematic selection** | **50.000%** | **75.000%** |
| Best OR-pooling | 50.000% | 75.000% |
| Best linear XOR | 62.500% | 81.250% |
| Proposed certificate | 100% | 100% |

The systematic baseline in the dossier is weaker than necessary.

The stated 62.5% graded systematic result assumes the decoder can choose the ordered certificate pair. With the numerical ordering of every listed triple fixed, observing the first three state bits gives 56.25% graded success. The best systematic and optimized OR/XOR maxima remain unchanged.

### C. Reconstruction bound — independently verified and strengthened

Assume \(D\) denotes expected unnormalized seven-bit Hamming reconstruction error.

For reconstruction center \(z\), selected triple \(T\), and failure indicator \(e_T(x)\), I exhaustively calculated

\[
\max_{z,T}\sum_x
[3-d_H(x,z)-\lambda e_T(x)]_+.
\]

At \(\lambda=3\), the maximum is 17.

Eight surviving messages and total distortion budget \(128(1.5)=192\) imply

\[
384\leq192+3E+8(17).
\]

Thus \(E\geq56/3\), verifying

\[
P_{\rm success}\leq41/48.
\]

At \(\lambda=1\), however, the maximum is 20, yielding

\[
384\leq192+E+160,
\]

and therefore the stronger result

\[
\boxed{P_{\rm success}\leq75\%}.
\]

The corresponding graded upper bound is 87.5%.

I also verified that the distortion constraint is feasible using the binary simplex code, with nearest-center distance histogram \((8,56,56,8)\) and mean Hamming distortion 1.5.

### D. Pairwise-blind bound

The 70 weight-three/weight-four states form 35 complementary classes. Each class has exactly one valid triple in each of the 30 planes.

For distinct classes, the counts of common valid triples across the 30 planes are exactly 0, 6 or 12. Distinct classes consequently disagree on at least 18 planes.

For a plane-independent encoder with eight possible surviving messages, clustering these classes and applying the triangle inequality gives at least

\[
2(35-8)\times9=486
\]

failures across 3,840 state-plane combinations.

Hence

\[
P_{\rm success}\leq1-\frac{486}{3840}
=\frac{559}{640}.
\]

The graded bound is 93.671875%.

Both advertised bounds are valid under the stipulated blind-encoder information structure.

### E. Fatal baseline — compute the answer at the sender

The proposed algorithm is completely described by

1. Evaluate seven triple predicates locally.
2. Select a valid witness.
3. Transmit its three-bit index.
4. Protect the index with one standard parity bit.

A source-side function-computation baseline implements exactly the same algorithm with exactly the same resource use.

The comparison against state reconstruction establishes the expected advantage of encoding a known task-specific function.

There is substantial existing theory on functional source coding and hypergraph-based distortion constraints, including [Hypergraph-based Source Codes for Function Computation](https://arxiv.org/abs/2204.02586) and [Lossy Computing with Side Information via Multi-Hypergraphs](https://arxiv.org/abs/2205.08262).

When I encoded a witness for one fixed plane and subsequently evaluated a uniformly chosen plane using an optimal query-aware decoder, exact success dropped to **54.6875%**.

If the sender must learn a dynamically selected plane, identifying one of 30 alternatives requires five fixed-length bits unless that information is already available.

### Verdict

The high-order combinatorial argument is legitimate. The operational scheme is already the obvious equal-resource baseline.

A later-arriving unknown verification query would create a substantially different and potentially meaningful problem. The supplied construction does not solve that problem.

**Reject.**

---

## Blind-5 — Confidence inversion in masked decoding

**Score: 18/40 — REJECT**

### A. Reconstruction and reproducibility

The original tables were absent. I searched for integer-valued tables consistent with the marginal, crossover and loss constraints.

The following pair reproduces the numerical claims, in binary order from `0000` through `1111`.

```text
41P = [0,0,4,0,0,0,0,9,0,4,0,5,6, 6,6,1]
41Q = [0,0,0,4,0,0,4,5,4,0,0,5,2,10,6,1]
```

Both rows sum to 41.

Their singleton counts are

\[
(28,28,25,25).
\]

Their pairwise joint-one counts, ordered \(AB,AC,AD,BC,BD,CD\), are identically

\[
(19,12,16,16,16,15).
\]

This establishes the existence of the advertised higher-order dependency construction.

### B. Analytical crossover

After committing \(A=B=1\),

\[
P(C=1\mid AB=11)=7/19,
\]

\[
P(D=1\mid AB=11)=\frac{7+4t}{19}.
\]

After committing \(C=D=1\),

\[
P(A=1\mid CD=11)=6/15,
\]

\[
P(B=1\mid CD=11)=\frac{10-4t}{15}.
\]

Both relevant second-pass probabilities cross \(1/2\) at \(t=5/8\).

With the stated parity channel,

\[
\epsilon^*=\frac{1-4^{-1/3}}2
=0.185019737526.
\]

At \(\epsilon=0.2\), the two equally likely posterior mixtures have \(t=0.392\) and \(t=0.608\).

The competing MAP atoms have masses \(9-4t\) and \(6+4t\), crossing at \(3/8\).

### C. All six reveal choices

I evaluated every possible two-token first pass at identical model-evaluation count.

| First pass | Tuple error | Hamming | Count MSE | Marginal Brier |
|---|---:|---:|---:|---:|
| AB — confidence | 0.902439 | 0.463415 | 0.829268 | 0.246564 |
| AC | 0.975610 | **0.353659** | 2.487805 | 0.232737 |
| **AD** | **0.804878** | **0.408537** | **0.658537** | **0.244831** |
| BC | 0.879707 | 0.472561 | 0.743902 | 0.245498 |
| BD | 0.884976 | 0.381098 | 1.573171 | 0.234247 |
| CD — anti-confidence | 0.829268 | 0.445122 | 0.658537 | 0.253059 |

The advertised confidence-versus-anti-confidence results check out, including the 20.588% count-MSE reduction.

**The fixed AD schedule defeats the proposed intervention.**

It reaches exact joint MAP accuracy, produces lower Hamming and Brier losses than either headline policy, and ties the best count MSE.

No additional inference pass is necessary. The schedule can be selected offline on validation data.

For separate decision-theoretic objectives, even cheaper competitors exist.

- Per-token Hamming-optimal prediction is `1111`, giving 0.353659.
- Integer count prediction 3 gives MSE 0.658537.
- Continuous count prediction \(106/41\) gives MSE 0.486615.
- Reporting true initial marginal probabilities gives Brier 0.227246.

The severe tuple error of `1111` does not make it a weak Hamming baseline.

### D. Stochastic sampling substantially changes the conclusion

I evaluated both independent parallel token sampling and exact block-conditional ancestral sampling.

| Decoder at \(\epsilon=0.2\) | Tuple error | Hamming | Count MSE |
|---|---:|---:|---:|
| Greedy confidence | 0.902439 | 0.463415 | 0.829268 |
| Greedy anti-confidence | 0.829268 | 0.445122 | 0.658537 |
| Independent sampling, confidence | 0.889633 | 0.454617 | 1.035811 |
| Independent sampling, anti-confidence | 0.890336 | 0.454818 | 1.028172 |
| Exact joint ancestral, either order | 0.873591 | 0.454491 | 0.973230 |

Independent parallel sampling eliminates the advertised tuple and Hamming advantages. Exact conditional ancestral sampling is order-invariant by the probability chain rule.

The numerical inversion principally concerns greedy commitment.

### E. Coding baseline and calibration fragility

If the receiver's relevant context is the parity of three bits and the sender can evaluate that parity, a threefold repetition code reduces its effective crossover probability at \(\epsilon=0.2\) from

\[
0.392\quad\text{to}\quad3\epsilon^2-2\epsilon^3=0.104.
\]

The resulting MAP tuple error is **0.778439**.

The adaptive reversal is also sensitive to modest probability estimation errors. At the advertised operating point, one decisive probability lies only **0.00358** from its greedy threshold.

Real learned models require calibration accuracy far beyond what the synthetic exact-posterior assumption guarantees.

### F. Learned masked-decoder experiment

I trained five small neural masked-token receivers on handwritten digits.

The setup used 16 binary spatial tokens, three transmitted PCA-sign context bits, BSC corruption, receiver knowledge of noise level, two eight-token greedy passes, and exact averaging over all eight channel error masks.

| BSC crossover | Confidence tuple error | Anti-confidence tuple error |
|---:|---:|---:|
| 0 | 0.78035 | 0.76423 |
| 0.10 | 0.80041 | 0.78584 |
| 0.18 | 0.80459 | 0.80838 |
| 0.20 | 0.81011 | 0.81187 |
| 0.30 | 0.81333 | 0.81864 |
| 0.50 | 0.81864 | 0.81864 |

The mean directional change runs opposite to the dossier's proposed inversion.

At \(\epsilon=0.2\), count MSE was 1.8364 versus 1.8398, and differences varied across training seeds.

These are exploratory results from a small masked neural decoder. They do not establish the behavior of a pretrained MaskGIT or large diffusion language model.

### G. Literature overlap

The cited [Xu and Bouyarmane, Reveal Policies in Diffusion Language Models](https://arxiv.org/pdf/2612.37904v1) explicitly develops reveal-policy control, Bellman optimization and a construction where identical marginal observations conceal different optimal reveal actions.

[Sample the Order, Not the Token](https://arxiv.org/abs/2612.30508v2) addresses order-induced diversity and the invariance of compatible exact sampling.

The October 2026 [controlled study of learned unmasking policies](https://arxiv.org/abs/2610.31576) additionally evaluates policy overhead and inference efficiency on real diffusion language models.

Blind-5's matching of all pairwise marginals and its analytical BSC threshold add mathematical specificity. That is insufficient against these existing research programs and the equal-pass AD counterexample.

### Verdict

The construction is credible. The proposed policy comparison is incomplete, the stronger mixed schedule dominates it, and the stochastic formulation loses the headline effect.

**Reject.**

---

## Blind-6 — Transient relational hallucination under exact-score convergence

**Score: 19/40 — REJECT**

### A. Exact analytical verification

For Gaussian target \(N(0,I_4)\), the two evolving latent correlations are

\[
u(t)=de^{-8t},\qquad v(t)=-de^{-t}.
\]

The latent divergence is

\[
K(t)=-\frac12\log[(1-u(t)^2)(1-v(t)^2)].
\]

Its derivative is

\[
K'(t)=
-\frac{8u(t)^2}{1-u(t)^2}
-\frac{v(t)^2}{1-v(t)^2}<0.
\]

The visible covariance matrix has unit diagonal and correlation

\[
r(t)=\frac{d}{2}(e^{-8t}-e^{-t}).
\]

I verified these expressions through independent covariance-matrix propagation and numerical log-determinants.

For the same-side relation, the probability is

\[
q(m,r)=\Phi(m)^2+\Phi(-m)^2+
\frac1\pi\int_0^r
\frac{\exp[-m^2/(1+s)]}{\sqrt{1-s^2}}\,ds.
\]

Numerical quadrature and root finding give:

| Quantity | Recomputed |
|---|---:|
| Initial latent KL | 1.660731207 |
| Peak time \(t^*\) | 0.297063077 |
| Minimum correlation | −0.292555134 |
| KL at peak | 0.29984561 |
| Critical mean \(m_c\) | 0.491440970 |
| Initial relation probability | 0.527806207 |
| Minimum relation probability | 0.442852662 |
| Window starts | 0.035639176 |
| Window ends | 1.546164137 |
| Discrete window, \(\Delta t=.02\) | 2–77 |
| Initial expected Brier | 0.24922681 |
| Peak expected Brier | 0.25644392 |

The modal error rises from 47.2194% to 52.7806%.

All central numerical statements are correct.

### B. Rate-permutation intervention

| Rates | Visible correlation at \(t^*\) | Relation probability | Latent KL |
|---|---:|---:|---:|
| \(8,8,1,1\) | −0.292555 | 0.442853 | 0.299846 |
| \(8,1,8,1\) | 0 | 0.527806 | **0.057517** |
| \(1,1,8,8\) | +0.292555 | 0.615146 | 0.299846 |

The opposite-rate assignment produces the claimed 17.2293-percentage-point probability swing at identical KL.

The cancellation-preserving permutation also converges faster in latent KL. Its KL is substantially lower at the comparison time.

Therefore, it is an especially strong competing corrector.

### C. Perturbations

The phenomenon is more robust than exact initial correlation cancellation alone might suggest.

| Fast/slow rate ratio | Initial positive/negative amplitudes | Minimum \(q\) | Modal reversal |
|---|---|---:|---|
| 8 | 0.9 / 0.9 | 0.44285 | Yes |
| 8 | 0.9 / 0.8 | 0.45363 | Yes |
| 8 | 0.8 / 0.9 | 0.44140 | Yes |
| 8 | 0.4 / 0.4 | 0.49012 | Yes |
| 8 | 0.2 / 0.2 | 0.50894 | No |
| 2 | 0.9 / 0.9 | 0.49519 | Yes |
| 1.5 | 0.9 / 0.9 | 0.50846 | No |

At \(m=0.3\), the visible correlation must fall below approximately \(-0.095877\) for a modal reversal.

This gives the example a genuine robustness region.

### D. Critical conceptual problems

**First, the initial observable distribution is already correct.**

At \(t=0\),

\[
(U,V)\sim N(m,1)^{\otimes2}.
\]

An early-exit decoder achieves the optimal visible distribution with zero corrector steps. The proposal needs a second externally important output that benefits from the correction to justify running it.

**Second, visible KL increases during the advertised improvement.**

The visible divergence is

\[
K_{\rm visible}(t)=-\frac12\log(1-r(t)^2).
\]

It rises from zero to approximately 0.0447373. There is no contradiction with latent KL contraction. The latent projection discards information, and its earlier cancellation need not remain invariant under anisotropic dynamics.

**Third, the exact Bayes immunity claim is false under the usual decision-theoretic definition.**

An observer with access to the true target posterior knows that \(p(0.3)>1/2\) and always predicts the correct modal relation. The reversal concerns an observer using the evolving approximate distribution as a proxy.

**Fourth, the smoothing claim needs additional assumptions.** Positive smoothing weights alone do not imply nonnegative output correlations when inputs already have signed cross-covariances.

### E. Data-derived Gaussian receiver check

I fitted a 16-dimensional PCA Gaussian receiver to real handwritten images, using noisy three-bit PCA-sign observations. The initial Gaussian was fitted to the unconditional image distribution, while each posterior Gaussian used the conditional empirical moments.

I evolved an exact Gaussian score corrector and measured the relation between horizontal and vertical regional-intensity contrasts.

Across four noise levels and eight received messages, I checked 32 conditions, each over 201 times. Latent KL decreased throughout.

Some trajectories exhibited nonmonotone relation probabilities. None exhibited the proposed initially correct, subsequently incorrect, finally correct modal window.

This remains a Gaussian surrogate experiment. It provides no direct evidence about pretrained diffusion communication receivers.

Relevant contemporary literature already documents evolving compositional failures in real generative models. [Tracing Compositional Instability](https://arxiv.org/abs/2612.31664), submitted December 18, 2026, studies binding instability in SD3.5 and FLUX.1-dev and proposes temporal steering. It does not establish the conjunction of exact marginals, decreasing posterior KL and the particular transient window.

### Verdict

The analytical example is elegant. The scientific problem is that the true target posterior, warm start, anisotropy, and observable projection are all selected to produce the effect.

On real diffusion receivers, obtaining trustworthy full posterior KL trajectories would itself be a major research challenge. A negative empirical outcome would be difficult to interpret.

**Reject. Keep the example as a mathematical caution about latent convergence certificates.**

---

## Blind-7 — Spreading packet losses improves pitch MSE and damages identification

**Score: 21/40 — REJECT**

### A. Exact one-note verification

The reported values are reproduced when the graded target uses two additional boundary coordinates for the adjacent pitches outside the 32-pitch source alphabet.

The per-delivery-state results are:

| Received information | Pitch MSE | Graded loss | Exact accuracy |
|---|---:|---:|---:|
| Neither packet | 85.25 | 0.629101563 | 3.125% |
| \(P_1=(B,C)\) only | 1.25 | 0.432500000 | 25% |
| \(P_2=(B,D)\) only | 20.00 | 0.495000000 | 25% |
| Both | 0 | 0 | 100% |

Combining the corresponding probabilities gives:

| Channel | Pitch MSE | Graded loss | Exact accuracy |
|---|---:|---:|---:|
| Bursty | 36.225 | 0.344390625 | 46.250% |
| Spread | 17.025 | 0.433910156 | 30.3125% |

The MSE decrease is 53.0021%, and graded-loss increase is 25.9936%.

### B. Independent DP verification

For kernel \((a,1-2a,a)\), define

\[
h_0=(1-2a)^2+2a^2,\quad
h_1=2a(1-2a),\quad h_2=a^2.
\]

The within-cluster sum of squares for a consecutive interval containing \(n\) pitches is

\[
c(n)=(n-1)h_0-
\frac{2(n-1)h_1+2(n-2)_+h_2}{n}.
\]

For a fixed cluster size, consecutive pitches maximize total pairwise kernel overlap. Compressing gaps cannot decrease the overlap because it is nonincreasing with pitch distance for the tested kernels. Consecutive clusters therefore attain the arbitrary-partition lower bound.

I ran exact rational dynamic programming over interval sizes.

| Received bits | Optimal graded risk |
|---:|---:|
| 0 | \(3221/5120\) |
| 1 | \(3833/6400\) |
| 2 | \(173/320\) |
| 3 | \(173/400\) |
| 4 | \(1/4\) |
| 5 | 0 |
| 6 | 0 |

The claimed single-packet lower bound is correct.

\[
R_{\rm spread}
\geq0.1\frac{3221}{5120}+0.8\frac{173}{400}
=0.40891015625.
\]

The explicit burst code beats that bound by 0.06451953.

### C. Robustness

Using independent pitch-measurement noise with 5% probability of moving to either neighboring semitone, and clipping at source endpoints, I obtain:

| Condition | Bursty graded risk | Spread graded risk |
|---|---:|---:|
| Clean, original kernel | 0.344391 | 0.433910 |
| 10% adjacent measurement noise | 0.383500 | 0.454763 |
| Wider kernel | 0.219750 | 0.264938 |
| Wider kernel and 10% noise | 0.235862 | 0.275113 |
| Increasing linear pitch prior | 0.338848 | 0.351516 |

The wider-kernel clean spread bound becomes 0.2249375. The clean burst result still beats it, although the margin is only 0.0051875.

With wider kernels and measurement noise together, the proposed burst code no longer beats that clean lower bound.

The ordinary clean effect survives several perturbations, but its magnitude is sensitive to the source prior.

### D. Mechanism — exact curvature calculation

For any fixed two-packet code,

\[
R(r)=r(R_0+R_{12})+
(0.5-r)(R_1+R_2).
\]

Hence

\[
\frac{dR}{dr}=R_0+R_{12}-R_1-R_2.
\]

For pitch MSE,

\[
85.25-1.25-20=64>0.
\]

For graded identification,

\[
0.6291015625-0.4325-0.495=-0.2983984375.
\]

The effects follow immediately from these two signs.

The optimal single-note risk also satisfies

\[
\frac{R^*(0)+R^*(6)}2
=0.31455078125<R^*(3)=0.4325.
\]

The corresponding MSE midpoint satisfies

\[
42.625>D^*(3)=1.25.
\]

Thus the reversal is explained by complementary packet information and the midpoint curvature of the two risk functions.

A technical qualification matters. The graded risk is concave through five bits for this source, and becomes flat upon lossless saturation. It is not globally concave over the full zero-to-six-bit interval.

### E. Exact cross-note coding challenge

The dossier does not specify a unique \(L\)-note block encoder, cross-note channel dependence, or under-threshold reconstruction rule. Consequently, there is no unique universal block-length crossover to calculate.

I evaluated two explicit competing code families under independent note-level erasure pairs, exact six-bit-per-note transmission, known packet slots, zero dynamic headers, and equal block latency.

#### Baseline 1 — Systematic Reed–Solomon block coding

I constructed systematic finite-field MDS encoders over \(\mathrm{GF}(8)\), optimized the source payload size within the family, and included information available from partially received blocks through exact binary row-space calculations.

| Notes \(L\) | Best burst loss | Best spread loss |
|---:|---:|---:|
| 1 | 0.352641 | 0.452160 |
| 2 | 0.379568 | **0.347699** |
| 3 | 0.372900 | **0.353660** |
| 4 | 0.377716 | **0.362542** |

Within this explicit MDS family, the burst-versus-spread ordering first reverses at **two notes**.

These are family-specific results. The optimized burst MDS code remains weaker than simply applying the dossier's original burst code independently on each note.

An unrestricted 16-packet ordinary Reed–Solomon code for eight notes requires a larger field than three-bit symbols provide. Silently replacing those symbols with larger packets would violate the resource accounting.

#### Baseline 2 — Cross-note source packing and ordinary repetition

A simpler competing spread encoder produces a stronger practical challenge.

For \(L\) notes:

1. Concatenate their five-bit pitch representations.
2. Retain the first \(3L\) bits, packing complete pitches before partial pitches.
3. Divide the retained payload into \(L\) three-bit packets.
4. Duplicate each packet into its two transmission slots.
5. Reconstruct each pitch using its exact conditional mean in graded-target space.

The payload selection is predetermined. It needs no headers, dynamic allocation signal, neural encoder or large codebook.

With spread losses, each duplicated three-bit payload arrives with probability 0.9.

I enumerated the delivery masks and retained-bit patterns exactly.

| Notes \(L\) | Spread packed-repetition risk | Original burst code | Spread wins? |
|---:|---:|---:|---|
| 1 | 0.452160 | 0.344391 | No |
| 2 | 0.349558 | 0.344391 | No |
| 3 | **0.343312** | 0.344391 | Yes |
| 4 | 0.346255 | 0.344391 | No |
| 5 | **0.312829** | 0.344391 | Yes |
| 6 | **0.336051** | 0.344391 | Yes |
| 7 | **0.323323** | 0.344391 | Yes |
| 8 | **0.324260** | 0.344391 | Yes |
| 10 | **0.312829** | 0.344391 | Yes |

The first crossover occurs at three notes. The temporary reversal at four notes is caused by payload packing.

At eight notes, this elementary spread encoder improves on the proposed burst design by approximately 5.85%.

The baseline intentionally allocates more information to some notes than others. For an average-risk objective, this is permissible. A publicly known cyclic rotation can distribute the sacrificed positions across blocks without extra metadata.

This result does **not** prove that the optimal spread block code beats the optimal burst block code. Both would require joint optimization, and the burst channel may also exploit cross-note allocations.

It does establish that the impressive one-note universal separation cannot be transferred to the practical block-coding comparison.

### F. Relation to neural audio communication

A five-bit MIDI pitch index is already an almost completely extracted semantic state. The proposed code has no learned RVQ encoder, waveform decoder, pitch-estimation uncertainty, rhythm, harmony, polyphony or generative concealment.

Real generative packet-loss communication already includes explicit FEC and learned latent-prior competitors, as illustrated by [Glaris, Error-Resilient Semantic Communication for Speech Transmission over Packet-Loss Networks](https://arxiv.org/abs/2512.08203).

A meaningful neural audio contribution would need to establish an effect beyond the classical risk-curvature explanation, under identical latency, redundancy and cross-frame coding opportunities.

### Verdict

Blind-7 provides an exact and relatively robust one-note coding separation. Its principal mathematical mechanism is classical, and short cross-note coding substantially changes the headline conclusion.

**Reject. Preserve the one-shot bound as a useful example of metric-dependent erasure sensitivity.**

---

# 3. Cross-candidate scientific assessment

## What survives hostile review?

| Candidate | Exact finite phenomenon | Survives strong classical competition | Demonstrated on realistic learned receiver |
|---|---|---|---|
| Blind-1 | Yes | Only under restricted single-vector encoding | No |
| Blind-2 | Yes | Weakly | No |
| Blind-3 | Yes | No, exact transport equivalence | No |
| Blind-4 | Yes | No, identical functional coding baseline | No |
| Blind-5 | Yes, reconstructed | No, equal-pass mixed schedule | No |
| Blind-6 | Yes | Limited | No |
| Blind-7 | Yes | Only under single-note restriction | No |

## The recurring failure mode

The seven candidates repeatedly demonstrate an interesting phenomenon inside a highly restricted decision class.

The strongest competing classes expose the restriction.

- **Blind-1** restricts the rate-distortion frontier to one-vector messages.
- **Blind-2** relies on an extremely short channel block.
- **Blind-3** compares against a decoder already known to be suboptimal for its objective.
- **Blind-4** excludes the most natural source-side function encoder from the baseline family.
- **Blind-5** restricts the reveal comparison to two of six feasible choices.
- **Blind-6** creates substantial hidden-state error while initializing the observable distribution perfectly.
- **Blind-7** restricts information allocation to a single note.

These restrictions can support valid mathematical theorems. The dossier does not establish that they are unavoidable features of realistic AI semantic communication.

---

# 4. Phase-4 selection decision

**No candidate advances.**

Accordingly, no candidate-specific Phase-4 PASS/KILL preregistration is issued.

I would retain three mathematical findings for possible future use:

1. **Blind-1:** globally optimal reconstruction partitions can exhibit strictly nonmonotone semantic sufficiency.
2. **Blind-6:** latent distribution convergence can conceal a transient deterioration in observable relational decisions.
3. **Blind-7:** short-block erasure preferences can reverse across graded decision objectives.

Each could become a supporting lemma or diagnostic experiment in a stronger research program.

None currently establishes a sufficiently distinctive, equal-resource-resilient scientific question for one to two years of AI and channel-adaptive communication research.

**Final R11-REV disposition: 0 ADVANCE, 7 REJECT.**