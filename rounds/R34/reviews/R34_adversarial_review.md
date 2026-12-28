# R34-REV — Independent adversarial review

## 1. Executive verdict

**Admission decision: 0 / 7 advance to Phase 4.**

Four candidates contain mathematically useful observations. None establishes a sufficiently defensible advantage over the strongest computationally comparable alternative. Three have flaws in their stated mathematical or separation claims.

The most promising redesign is **Blind-2**, followed by Blind-7 and Blind-5. All three require evidence that their proposed representation or allocation rule survives a substantially stronger baseline than their motivating witness.

| Candidate | Math check | Math /10 | Novelty /10 | Baseline resistance /10 | Feasibility /10 | Total /40 | Verdict | Lethal finding |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Blind-1** | PASS | 9 | 3 | 0 | 6 | **18** | `KILL` | Three preselected timeout policies reproduce the joint optimum exactly, even with additive policy-selection scores. |
| **Blind-2** | PASS | 10 | 5 | 5 | 6 | **26** | `DEFER_NEEDS_REDESIGN` | The decomposition is exact, but volume-augmented merge trees already exist and permit a more direct compressed-answer representation. |
| **Blind-3** | FLAWED | 6 | 2 | 1 | 6 | **15** | `KILL` | The bound requires missing conventions, all 11 seismic workflows have a single downstream merge, and Montage has severe structural redundancy. |
| **Blind-4** | FLAWED | 5 | 1 | 0 | 5 | **11** | `KILL` | The claimed best-additive error of 0.175 is false over the advertised Boolean action space. An additive selector achieves 0.170. |
| **Blind-5** | PASS | 8 | 4 | 3 | 5 | **20** | `DEFER_NEEDS_REDESIGN` | The witness works under fixed normalization, but the attainable real-data advantage has an inexpensive computable upper bound that has never been evaluated. |
| **Blind-6** | FLAWED | 5 | 1 | 0 | 4 | **10** | `KILL` | The timing witness is incomplete and the exact viability verifier already constructs a winning policy without a transformer. |
| **Blind-7** | PASS | 9 | 4 | 3 | 6 | **22** | `DEFER_NEEDS_REDESIGN` | The displacement identity is correct, but ordinary sparse probability transmission plus exact scheduling is exceptionally strong at these rates. |

`PASS` means the central mathematical result survives under the explicitly identified conventions. It does not imply that the scientific contribution survives.

### Review methodology

I independently derived the claimed results, checked relevant prior literature, inspected small public catalogue and workflow-description metadata, and performed exhaustive in-memory numerical checks on synthetic inputs.

| Independent check | Scope | Result |
|---|---:|---|
| Blind-1 Bellman calculation | All four joint states and both history-marginalized states | All six continuation values reproduced |
| Blind-1 additive initial decisions | All 16 binary decision tables | Claimed restricted additive optimum reproduced |
| Blind-2 minimax identities | 13,122 terminal-to-cell comparisons | Zero discrepancies |
| Blind-2 volume reconstruction | 29,160 synthetic queries | Zero discrepancies |
| Blind-3 rounding inequality | 227,610 finite-cover cases | Zero discrepancies under corrected conventions |
| Blind-3 missing-cover cases | 43,335 cases in the same enumeration | Published finite-error statement inapplicable |
| Blind-4 Boolean encoders | All 256 functions, all four contexts | Joint optimum reproduced, additive separation refuted |
| Blind-5 shifted matching | All 16 subsets of an explicit four-peak example | Witness reproduced |
| Blind-7 inclusion boundary | 327,680 eligible-coordinate comparisons | Zero discrepancies |

**Data custody:** No experimental dataset records were opened, no designated holdout was touched, and no files were created or modified. Consequently, empirical quantities such as MassBank conflict prevalence and the distribution of predicted PVC probabilities remain unmeasured. The metadata ledger appears at the end.

### Common baseline standard

I apply the following rules across the portfolio.

- Charge the complete transmitted bitstream, including adaptive model identifiers, scales, indices, masks, codebooks, exceptional values, termination and padding.
- Give every competing method the same causal observations, public training information, query distribution and decoder-side knowledge.
- Allow the baseline to spend the proposed method's entire compute budget on training, compression, search or decoding.
- Include direct compressed-source replay, direct-answer compression, optimized task-specific quantization and static lookup policies.
- Permit a shared deterministic model only when it is equally available to every method. Charge private or instance-specific model information.
- For lossy channels, optimize repetition, systematic coding, XOR and applicable erasure codes over the same packet opportunities. On a noiseless fixed-length link, parity consumes source-coding capacity without supplying an intrinsic benefit.
- Measure uncertainty over independent sources. Thousands of queries against one source do not create thousands of independent experimental units.

---

# 2. Per-candidate deep forensic critique

## Blind-1 — Optimal stopping with expiring information value

**Score: 18/40 — `KILL`**

### 2.1.1 Independent channel audit

Let \(H\) denote the observed history and suppose its calibration produces the stipulated posterior.

Conditional on \(H=+\),

\[
P(T=1)=\frac34\frac12=\frac38,
\]

\[
P(T=2)=\frac14,\qquad P(T=3)=\frac38.
\]

Conditional on \(H=-\),

\[
P(T=1)=\frac18,\qquad
P(T=2)=\frac34,\qquad
P(T=3)=\frac18.
\]

Both conditional means equal two.

The variances are

\[
\operatorname{Var}(T\mid H=+)=\frac34,
\qquad
\operatorname{Var}(T\mid H=-)=\frac14.
\]

The regime-conditioned variances are one and zero respectively.

**The equal-mean construction is genuine.**

There is one specification defect. If calibration outcomes are literally disjoint across the *current* regimes, observing the outcome reveals the regime perfectly. A posterior of \(3/4\) requires an additional noise mechanism or a preceding regime with \(3/4\) persistence.

That distinction matters. With perfect regime knowledge, the four waiting advantages become \(+.1,-.1,+.02,+.04\), in candidate order. The proposed reversal disappears.

### 2.1.2 Exact Bayes information value

For a received bit, before any class expires, expected classification accuracy is

\[
A_Z(p)=\sum_{z\in\{0,1\}}\max_y p_yP(Z=z\mid y).
\]

For belief A,

\[
A_Z(A)
=\max(.5225,.0225)+\max(.0275,.4275)
=.95.
\]

Immediate accuracy is .55. Therefore

\[
G_A=.95-.55=\boxed{.40}.
\]

For belief B,

\[
A_Z(B)
=\max(.6745,.0145)+\max(.0355,.2755)
=.95.
\]

Thus

\[
G_B=.95-.71=\boxed{.24}.
\]

Both advertised information values are correct.

At tick 2, class 1 has expired. The best possible expected timely accuracy for A is .55 even after receiving \(Z\). For B, both supported classes remain eligible and the gain remains .24.

This calculation assumes that delay is independent of the class and bit noise conditional on history. Otherwise, non-arrival itself may communicate class information.

### 2.1.3 Exact Bellman calculation

Let

\[
a=P(T=1\mid H),\qquad b=P(T=2\mid H).
\]

For A, after missing the first response, continuation cannot improve timely classification. Its initial waiting advantage is

\[
J_A(a)=.40a-.10.
\]

For B, the conditional probability of arrival at tick 2 after no arrival at tick 1 is \(b/(1-a)\). Its initial waiting advantage is

\[
J_B(a,b)=.24a-.10+
\max\{0,.24b-.10(1-a)\}.
\]

These give the following exact results.

| State | First-tick contribution | Unconditional continuation contribution | Net advantage | Optimal action |
|---|---:|---:|---:|---|
| A,+ | .1500 | 0 | **+.0500** | Wait |
| A,− | .0500 | 0 | **−.0500** | Commit |
| B,+ | .0900 | 0 | **−.0100** | Commit |
| B,− | .0300 | .0925 | **+.0225** | Wait |

The conditional tick-2 continuation values for B are

\[
.24\frac{.25}{.625}-.10=-.004,
\]

and

\[
.24\frac{.75}{.875}-.10
=.1057142857.
\]

Both are consistent with the advertised initial values.

Explicit abandonment is dominated by making the best available prediction, given the specified loss and absence of a separate abstention reward.

### 2.1.4 Verification of policy improvements

Assume the four source-history combinations occur with probability \(1/4\).

Without history, the latency law is \((.25,.50,.25)\). Therefore

\[
J_A=0,\qquad J_B=.005.
\]

The fully history-blind source policy gains .0025.

The channel-only initial policy waits in the two \(H=+\) cells and commits otherwise, gaining

\[
\frac{.05-.01}{4}=.010000.
\]

For a binary initial action, an additive score cannot realize the checkerboard pattern. If \(s_{xh}=g(x)+h'(h)\), then

\[
s_{A+}+s_{B-}=s_{A-}+s_{B+}.
\]

Strict positivity on the first diagonal and negativity on the second contradict this equality.

The least costly wrong decision is to wait unnecessarily in B,+, losing .01 in that cell. Hence

\[
J_{\rm additive}
=\frac{.05-.01+.0225}{4}
=\boxed{.015625},
\]

\[
J_{\rm joint}
=\frac{.05+.0225}{4}
=\boxed{.018125}.
\]

All four advertised numbers are correct under their respective information conventions.

One fairness qualification matters. If the source-only initial policy receives optimal history-aware continuation like the channel-only and additive comparators, its gain becomes

\[
\frac{-.010+.0225}{4}=.003125.
\]

### 2.1.5 Fatal baseline — additive selection among timeout policies

The binary action-space restriction creates the separation.

Give the receiver three ordinary timeout policies.

- \(P_0\) commits immediately.
- \(P_1\) waits until tick 1.
- \(P_2\) waits until tick 2, stopping early on receipt.

All three use exactly the existing observations and remote bit.

Their advantage table is

| State | \(P_0\) | \(P_1\) | \(P_2\) |
|---|---:|---:|---:|
| A,+ | 0 | .0500 | −.0125 |
| A,− | 0 | −.0500 | −.1375 |
| B,+ | 0 | −.0100 | −.0125 |
| B,− | 0 | −.0700 | .0225 |

Now use these additive scores.

\[
s_0=0,
\]

\[
s_1=\mathbf1\{X=A\}+\mathbf1\{H=+\}-1.5,
\]

\[
s_2=\mathbf1\{X=B\}+\mathbf1\{H=-\}-1.5.
\]

The argmax selects the optimal timeout in every cell.

**Equal observations, equal transmitted bits, negligible compute, identical expected gain of .018125.**

Even the preselected timeout restriction costs nothing here. Before reception, there is only one possible informative event, arrival versus continued non-arrival.

The improvement over the originally advertised additive control was only .0025 expected cost per episode. The improved control removes it completely.

A conventional Bellman implementation or four-entry lookup table also ties.

### 2.1.6 Literature and public-data relevance

The cited [UniExit paper](https://arxiv.org/abs/2611.09159v1) exists. It uses runtime-state-aware latency prediction and trend-aware routing. The more consequential prior work is [Inverse Active Sensing](https://proceedings.mlr.press/v119/jarrett20a.html), which explicitly treats information acquisition, costs and context-dependent time pressure.

The [UCI HAR catalogue](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) confirms 30 volunteers and a volunteer-disjoint split. The proposed deadlines, response law and relationship between expert-bit quality and class remain synthetic. HAR does not establish that one activity loses all practical value after one tick while another remains useful after two.

**Verdict:** The arithmetic is good. The claimed mechanism separation is defeated by an ordinary policy parameterization.

---

## Blind-2 — Hydrological depression hierarchies and unknown-inlet storage

**Score: 26/40 — `DEFER_NEEDS_REDESIGN`**

This is the strongest candidate in the portfolio.

### 2.2.1 Exact minimax decomposition

Assume a finite undirected raster graph, a fixed connectivity convention, nonnegative cell areas and at least one accessible inlet per connected component.

Define

\[
d(u,v)=\min_{\pi:u\leadsto v}\max_{w\in\pi}z_w.
\]

Concatenating two paths proves the strong triangle inequality

\[
d(u,v)\le\max\{d(u,w),d(w,v)\}.
\]

Strictly speaking, \(d(u,u)=z_u\), which may be nonzero or negative. The function is a bottleneck dissimilarity satisfying the relevant ultrametric inequality.

Choose any minimizing inlet \(s_x\) and set

\[
c_x=d(s_x,x)=\min_s d(s,x).
\]

Fix another inlet \(i\). Minimality gives

\[
c_x\le d(i,x).
\]

The strong triangle inequality gives

\[
d(i,s_x)\le\max\{d(i,x),c_x\}=d(i,x).
\]

Therefore

\[
\max\{c_x,d(i,s_x)\}\le d(i,x).
\]

Applying the inequality in the other direction,

\[
d(i,x)\le\max\{d(i,s_x),c_x\}.
\]

Consequently,

\[
\boxed{d(i,x)=\max\{c_x,d(i,s_x)\}}.
\]

The identity holds for every minimizing tie choice.

**The suspected counterexample cannot exist.** Whenever \(i\) reaches \(x\) at level \(h\), the chosen nearest inlet also reaches \(x\) at that level. Joining those paths connects \(i\) to the nearest inlet, regardless of whether the original path passed through it.

### 2.2.2 Exact query reconstruction

Define

\[
\mathcal A(S,h)=
\{s:\min_{i\in S}d(i,s)\le h\}.
\]

Then

\[
\min_{i\in S}d(i,x)\le h
\iff
c_x\le h\ \land\ s_x\in\mathcal A(S,h).
\]

It follows that

\[
V(S,h)
=\sum_{s\in\mathcal A(S,h)}
\sum_{\substack{x:s_x=s\\c_x\le h}}a_x(h-z_x).
\]

Since

\[
h-z_x=(h-c_x)+(c_x-z_x),
\]

the proposed representation satisfies

\[
\boxed{V(S,h)=\sum_{s\in\mathcal A(S,h)}F_s(h)}.
\]

For \(S=\varnothing\), the result is zero under the usual empty-minimum convention.

The identity is exact before compression.

### 2.2.3 Witness and knockout

For the two one-dimensional terrains,

\[
z=(0,5,0,5,0),\qquad
\tilde z=(0,5,4,5,0),
\]

with unit areas and endpoint inlets, both activation vectors are

\[
c=(0,5,5,5,0).
\]

At \(h=5\),

\[
V=5+0+5+0+5=15,
\]

\[
\tilde V=5+0+1+0+5=11.
\]

Correct.

Now consider \(z'_x=c_x\). Since \(c_x\ge z_x\), all path bottlenecks can only increase.

Conversely, choose an optimal original path from inlet \(i\) to cell \(x\) with bottleneck \(D=d(i,x)\). Every vertex \(v\) on that path satisfies

\[
c_v\le d(i,v)\le D.
\]

The same path therefore has bottleneck at most \(D\) after raising the cells.

Combining both inequalities proves

\[
\boxed{d'(i,x)=d(i,x)}
\]

for every inlet and every cell.

The knockout is mathematically clean. More precisely,

\[
V_z(S,h)-V_{z'}(S,h)
=
\sum_{\substack{x:c_x\le h\\s_x\in\mathcal A(S,h)}}
a_x(c_x-z_x).
\]

The global hidden-storage sum \(D\) is recovered only when the query activates all relevant cells.

I also exhaustively checked all \(3^6=729\) elevation assignments on a \(2\times3\) grid, with three fixed inlets, unequal positive cell weights, all eight inlet subsets and five stages. The reconstruction and knockout produced zero discrepancies.

### 2.2.4 The principal prior-art problem

The nearest literature cited by the proposal is incomplete.

[Barnes, Callaghan and Wickert](https://esurf.copernicus.org/articles/9/105/2021/esurf-9-105-2021.html) establish the depression-hierarchy framework. More importantly, [Flood Risk Analysis on Terrains](https://users.cs.duke.edu/~pankaj/publications/papers/flood-risk.pdf#page=3) explicitly describes augmenting merge trees with depression-volume information, crediting earlier work by Carr and colleagues.

[TopoSZ](https://arxiv.org/abs/2304.11768) also establishes topology-preserving lossy compression as an existing scientific-compression direction.

The cited [December 2026 flood-map downscaling paper](https://arxiv.org/abs/2612.27768) genuinely addresses a different task. Its existence supplies little evidence of novelty for this proposal.

A defensible contribution remains possible in the **rate-distortion optimization of terminal-restricted, unknown-subset volume queries**. The uncompressed decomposition alone is insufficient.

### 2.2.5 Lethal baseline — direct component-volume coding

At any fixed stage \(h\), the submerged raster partitions into connected components. Each component \(C\) containing at least one inlet has a terminal subset \(I_C\).

Precompute

\[
W_C(h)=\sum_{x\in C}a_x(h-z_x).
\]

Then

\[
\boxed{
V(S,h)=\sum_{C:I_C\cap S\ne\varnothing}W_C(h)
}.
\]

This is an exact answer representation at the stored stage.

It permits the encoder to pool all storage information immediately after inlet components merge. The proposed 64 separate curves may retain redundant post-merge information.

A binary tree on 64 terminals has at most 127 nodes after suppressing unnecessary chains and handling terminal births. A direct component representation therefore has very limited topological complexity even when the raster contains 16,384 cells.

#### A concrete rate-matched control

Encode the terminal bottleneck distances using a labelled minimum spanning tree of the terminal distance graph. The maximum edge on its paths recovers the pairwise bottleneck values. Encode individual terminal activation heights separately.

- Prüfer sequence for 64 labelled vertices: \(62\times6=372\) bits.
- Terminal births and edge activations: \(64+63=127\) values.
- Fixed public stage grid with \(K\) levels.
- Quantized component volumes stored in fixed canonical terminal slots, summing a component only once.

With fixed public quantization conventions, a simple complete allocation is

| Budget | Stages \(K\) | Activation bits/value | Volume bits/value | Total used | Padding |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 4 | 3 | 13 | 4,081 | 15 |
| 8,192 | 8 | 4 | 14 | 8,048 | 144 |
| 16,384 | 16 | 5 | 15 | 16,367 | 17 |

The accounting is

\[
372+127\lceil\log_2(K+1)\rceil+64Kq.
\]

This is deliberately a simple construction. An improved implementation would exploit vanishing components, monotonicity, variable-rate residuals and adaptive stage placement. Any adaptive grid or scale must be charged.

The control answers arbitrary inlet subsets exactly with respect to its stored quantized component table. Its off-grid stage interpolation error must be measured alongside the candidate's.

This control is inexpensive and directly targets the proposed semantic distortion.

### 2.2.6 Source compression and DEM sensitivity

The stated rates are correct.

\[
\frac{4096}{128^2}=.25,\quad
\frac{8192}{128^2}=.50,\quad
\frac{16384}{128^2}=1.00
\]

bits per cell.

Against a 16-bit elevation raster, these represent compression factors of 64, 32 and 16.

Compulsory source baselines include actual JPEG2000 codestreams, wavelet coefficient coding, spatial predictive residual coding, LERC when it satisfies the hard bit ceiling, and topology-preserving compression.

Historical evidence is unfavorable to presuming that raw terrain is difficult to compress. [Franklin's elevation-compression experiments](https://www.wrfranklin.org/Research/Carto_Apps.html) report approximately 3 m average RMS elevation error at only 0.1 bits per point on a collection of USGS DEMs. That figure does **not** establish ETOPO flood-volume accuracy at the proposed rates.

There is a real opportunity for semantic coding because elevation error and volume error have a discontinuous relationship.

If

\[
\|\hat z-z\|_\infty\le\epsilon,
\]

then

\[
|\hat d(i,x)-d(i,x)|\le\epsilon.
\]

Writing \(d_S(x)=\min_{i\in S}d(i,x)\), one obtains

\[
|\hat V-V|
\le
\epsilon\sum_x a_x+
\sum_{x:|d_S(x)-h|\le\epsilon}a_x(h-z_x)_+.
\]

The second term can be large when a small saddle-height perturbation releases a deep basin.

This is the strongest genuine scientific argument in the portfolio. Its frequency and magnitude on the selected source remain unknown.

### 2.2.7 Real-data failure risks

The [ETOPO 2022 paper](https://essd.copernicus.org/articles/17/1835/2025/essd-17-1835-2025.html) confirms that the 60-arc-second representation is produced by averaging higher-resolution elevations. This can suppress precisely the narrow barriers and depressions that motivate the mechanism.

Additional risks include:

- Geographic latitude-dependent cell areas.
- Artificial tile-boundary dams.
- Artificial inlet placement.
- Stage distributions concentrated around chosen saddle heights.
- A large proportion of ocean or nearly featureless terrain.
- Public-map lookup leakage. If the receiver already possesses the same global raster, transmitting coordinates can collapse the task.

The proposed evaluation is meaningful as a communication problem when the receiver lacks the private terrain realization. Static connectivity volume also requires careful terminology because it does not model dynamic hydraulic routing, infiltration or finite supplied water.

**Verdict:** Correct mathematics, credible task-specific compression opportunity, insufficient separation from existing volume-augmented merge trees and direct component coding. Two points short of admission.

---

## Blind-3 — Max-plus two-hop critical-path labeling

**Score: 15/40 — `KILL`**

### 2.3.1 The path-composition convention is missing

The formula

\[
D_{ij}=\max_h(D_{ih}+D_{hj})
\]

requires compatible path-length conventions and appropriate hub coverage.

With conventional inclusive vertex runtimes, the hub is counted twice.

For a three-vertex chain with runtimes \((1,1,1)\),

\[
D_{ij}=3,\qquad D_{ih}+D_{hj}=2+2=4.
\]

The corrected inclusive formula is

\[
D_{ih}+D_{hj}-w_h.
\]

An alternative is to define every subpath duration to exclude its starting vertex. Under that convention,

\[
D_{ii}=0,
\]

and the composition works without an explicit hub correction.

The submitted proposal must choose one convention. With raw inclusive labels, even its purported nonnegative coverage gap can become negative.

### 2.3.2 Independent proof of the rounding bound

Assume the corrected composition convention and define

\[
H_{ij}=\{h\in H:i\leadsto h\leadsto j\}.
\]

For \(H_{ij}\ne\varnothing\), put

\[
A_h=D_{ih}+D_{hj},
\quad M=\max_{h\in H_{ij}}A_h.
\]

Let downward rounding satisfy

\[
Q_\Delta(x)=\Delta\lfloor x/\Delta\rfloor,
\qquad
0\le x-Q_\Delta(x)<\Delta.
\]

Then

\[
A_h-2\Delta
<
Q_\Delta(D_{ih})+Q_\Delta(D_{hj})
\le A_h.
\]

Taking maxima yields

\[
M-2\Delta<\widehat D_{ij}\le M.
\]

Hence, for \(\delta_{ij}=D_{ij}-M\),

\[
\boxed{
\delta_{ij}\le D_{ij}-\widehat D_{ij}
<\delta_{ij}+2\Delta
}.
\]

The proof also requires no saturation, overflow or incompatible per-label scales.

**The inequality is correct for finite covered pairs.**

When \(H_{ij}=\varnothing\), the maximum is undefined or \(-\infty\). The proposed finite guarantee fails. A fallback representation must be specified and transmitted.

My exhaustive four-vertex DAG check covered all 64 forward-edge patterns, 81 positive runtime assignments and 15 nonempty hub subsets, using \(\Delta=2\). There were 227,610 finite covered comparisons with no violations and 43,335 reachable comparisons lacking an intermediate hub under the selected hub sets.

### 2.3.3 Actual WfCommons workflow sizes

I checked the pinned [Pegasus v1.4 Montage description](https://raw.githubusercontent.com/wfcommons/pegasus-instances/v1.4/montage/README.md), [Seismology description](https://raw.githubusercontent.com/wfcommons/pegasus-instances/v1.4/seismology/README.md), [WfCommons publication](https://rafaelsilva.com/files/publications/coleman2021fgcs.pdf#page=4), [WfChef size plots](https://rafaelsilva.com/files/publications/coleman2023fgcs.pdf#page=9), and the [WfChef graph-construction code](https://raw.githubusercontent.com/wfcommons/wfcommons/v1.0/wfcommons/wfchef/utils.py).

The graph-construction utility adds artificial `SRC` and `DST` vertices. Published graph orders therefore need reconciliation with execution-task counts.

The reconstructed Montage task counts, sorted, are

```text
58, 58, 103, 178, 310, 472, 619, 619, 748,
1066, 1312, 1738, 2122, 4846, 6448, 7117, 9805
```

These sum exactly to the published **37,619 execution tasks**. The smaller graph orders were independently checked against the [Montage recipe metadata](https://raw.githubusercontent.com/wfcommons/wfcommons/v1.0/wfcommons/wfchef/recipes/montage/microstructures/summary.json). The four largest values were reconciled from published size plots and the aggregate, without opening execution traces.

The seismic workflow consists of \(p\) processing jobs followed by exactly one merge job. Its task counts are

```text
101, 201, 301, 401, 501, 601, 701, 801, 901, 1001, 1101
```

These sum to the published **6,611 tasks**.

| Property | Montage | Seismic | Combined |
|---|---:|---:|---:|
| Execution instances | 17 | 11 | 28 |
| Instances with at most 500 tasks | 6 | 4 | **10** |
| Instances with at most 1,024 tasks | 9 | 10 | **19** |
| Maximum task count | 9,805 | 1,101 | 9,805 |

The entire proposed corpus is much less favorable than a generic dense \(128\times128\) query matrix would suggest.

### 2.3.4 Fatal seismic collapse

Every seismic execution is a star directed into one merge.

There is only one distinct downstream destination for nontrivial dependency queries.

For \(m\) selected processing jobs, the receiver needs at most \(m\) distinct processing-to-merge answers.

Under an inclusive convention,

\[
D_{i,\text{merge}}=w_i+w_{\text{merge}}.
\]

Under the start-exclusive convention, all these answers equal the merge runtime.

A vector of answers or a minimal source representation solves the task. Multi-hub critical-path labeling has no meaningful mechanism to demonstrate here.

**Eleven of the 28 suggested execution instances should be excluded from the proposed mechanism test.**

### 2.3.5 Montage collapse and source replay

The pinned Montage documentation establishes three branches. Each contains a single `mConcatFit`, `mBgModel`, `mImgtbl`, `mAdd` and `mViewer`, followed by the final combined viewer.

Where the relevant critical paths cross a common bottleneck \(h\),

\[
D_{ij}=a_i+b_j
\]

under compatible duration conventions.

A single additive row-column representation is then exact. A three-branch representation can capture substantial structure using only public topology and a small number of offsets.

A further useful test uses the bipartite graph of reachable upstream/downstream pairs. If it is a forest, *any* edge-value assignment can be represented exactly by additive row and column potentials. One simply fixes one potential per component and propagates the others along edges.

The number of independent cycle constraints is

\[
|E|-m-n+c,
\]

where \(c\) is the number of connected components, including isolated vertices if counted in \(m+n\).

An ostensibly large matrix with sparse reachability may have almost no nonadditive degrees of freedom.

#### Raw replay crossover

Suppose source durations use \(q_s\) bits each, hub labels use \(q_h\), and \(r\) hubs are selected.

Ignoring shared fixed constants,

\[
B_{\rm source}=Vq_s+B_{\rm source,meta},
\]

\[
B_{\rm hub}=r(m+n)q_h+B_{\rm hubs}+B_{\rm fallback}.
\]

With \(m=n=128\), \(q_s=6\), \(q_h=12\),

| Hubs | Hub-label payload | Number of six-bit source durations fitting in that payload |
|---:|---:|---:|
| 1 | 3,072 bits | 512 |
| 2 | 6,144 bits | 1,024 |
| 4 | 12,288 bits | 2,048 |
| 8 | 24,576 bits | 4,096 |

These are illustrative crossover calculations. Equal reconstruction error must be verified because rounding individual source durations can accumulate along long paths.

The strongest replay baseline is a public task-type predictor with compressed quantized duration residuals, followed by exact topological DP. It should also omit tasks outside the queried dependency cones.

### 2.3.6 Literature and verdict

[Cohen et al., 2003](https://epubs.siam.org/doi/10.1137/S0097539702403098) establish two-hop distance labels. On a DAG, longest-path calculation can also be converted into shortest-path calculation by negating compatible edge weights.

The cited [2026 sparse distance-labeling hardness result](https://arxiv.org/abs/2611.02821) concerns a materially different unweighted shortest-path setting. It establishes no useful barrier against replaying private durations in a public structured DAG.

The candidate additionally omits actual communication budgets, hub-cover construction costs and finite fallback costs.

**Verdict:** The algebra is repairable. The proposed workload family is structurally unsuitable, and the direct-source alternative is insufficiently confronted.

---

## Blind-4 — Contingent Bayesian information design

**Score: 11/40 — `KILL`**

### 2.4.1 Independent backup-channel calculation

Let \(D_1,D_2\) represent packet deliveries.

The positive regime has

\[
P(00)=P(11)=\tfrac12,
\]

and the negative regime has

\[
P(01)=P(10)=\tfrac12.
\]

Each individual packet has delivery probability .5 and the expected number delivered is one in either regime.

The conditional double-erasure probabilities are

\[
q_+=.75(.5)+.25(0)=.375,
\]

\[
q_-=.25(.5)+.75(0)=.125.
\]

For request \(i\), let \(e_i\in\{0,1\}\) denote eligibility and \(p_i=P(I=i\mid X)\). Then

\[
w_i=p_i[(1-e_i)+e_iq_H].
\]

This reproduces all four advertised uncovered-weight vectors exactly.

### 2.4.2 Exact weighted-correlation theorem

Represent the transmitted bit by \(f(U)\in\{-1,+1\}\).

For fair \(U_i\), the best decoder using \(f\) has correlation

\[
|\mathbb E[f(U)U_i]|.
\]

A constant decoder has zero correlation and cannot improve this value.

For nonnegative weights,

\[
\begin{aligned}
\max_f\sum_i w_i|\mathbb E[fU_i]|
&=\max_{f,\sigma_i\in\{-1,1\}}
\mathbb E\left[f\sum_i \sigma_i w_iU_i\right]\\
&=\max_\sigma\mathbb E\left|\sum_i\sigma_iw_iU_i\right|\\
&=\mathbb E\left|\sum_iw_iU_i\right|.
\end{aligned}
\]

The second equality follows by choosing the pointwise sign function. The last equality requires invariance of the joint source distribution under independent sign flips.

Independent fair bits satisfy that condition.

For three nonnegative weights, writing \(W=\sum_iw_i\),

\[
\boxed{
\mathbb E\left|\sum_iw_iU_i\right|
=\max\left\{\max_iw_i,\frac W2\right\}.
}
\]

This follows by enumerating the four sign patterns modulo global negation. A dominant coordinate produces a dictatorship. Otherwise majority is optimal, with appropriate sign conventions.

### 2.4.3 Exact error and exhaustive enumeration

Because target noise flips the requested bit with probability .1, predicting \(U_I\) incorrectly with probability \(r\) produces target error

\[
.1+.8r.
\]

The overall optimal error is therefore

\[
L^*(w)=.1+.4\left(W-
\max_f\sum_iw_i|\mathbb E[fU_i]|\right).
\]

The complete calculation is

| State | \(W\) | Best correlation objective | Dictator \(U_1\) error | Majority error | Optimum |
|---|---:|---:|---:|---:|---:|
| A,+ | .50 | .30 | .18 | .20 | **.18** |
| A,− | .30 | .15 | .18 | .16 | **.16** |
| B,+ | .50 | .25 | .22 | .20 | **.20** |
| B,− | .30 | .20 | .14 | .16 | **.14** |

Thus

\[
L_{\rm joint}=\frac{.18+.16+.20+.14}{4}
=\boxed{.170}.
\]

Exhaustive enumeration of all 256 Boolean functions confirms the following results, assuming the context and history needed to interpret the selected encoder are shared.

| Restriction | Minimum error |
|---|---:|
| One fixed function | .180 |
| Source-only selection | .180 |
| History-only selection | .180 |
| Additive selection restricted to \(U_1\) and one majority rule | .175 |
| Unrestricted joint selection | .170 |

The problem is the fifth claimed comparison, concerning the full additive action space.

### 2.4.4 Fatal counterexample — additive achieves .170

There are eight truth tables corresponding to signed majority functions, including complements. Their absolute first-order correlations are all

\[
(.5,.5,.5).
\]

Choose three actions

\[
f_0=U_1,
\]

\[
f_1=\operatorname{sign}(U_1+U_2+U_3),
\]

\[
f_2=\operatorname{sign}(-U_1+U_2+U_3).
\]

For \(f_2\), use the corresponding sign-reversed decoder on coordinate 1.

Define additive action scores

\[
s_0=0,
\]

\[
s_1=\mathbf1\{X=A\}+\mathbf1\{H=-\}-1.5,
\]

\[
s_2=\mathbf1\{X=B\}+\mathbf1\{H=+\}-1.5.
\]

The resulting choices are

| | \(H=+\) | \(H=-\) |
|---|---|---|
| A | \(f_0\) | \(f_1\) |
| B | \(f_2\) | \(f_0\) |

Every selected action is optimal.

Therefore

\[
\boxed{L_{\rm best\ additive,\ 256}=.170}.
\]

This competitor uses the same one-bit message and precisely the same observables required to interpret the candidate's context-dependent code.

If the receiver cannot infer the selected encoder, the original joint-optimum claim also needs revision.

Even imposing identity decoding does not automatically recover the proposed .175 bound. A third truth table obtained by flipping one minimally costly majority output permits an additive solution at .1725.

The candidate's checkerboard argument applies to two fixed action labels. It does not extend to the advertised Boolean policy class.

### 2.4.5 Prior art substantially anticipates the theorem

[Biased Random Access Codes](https://arxiv.org/abs/2302.08494) studies exactly the relevant nonuniform single-bit retrieval problem. Its Lemma 2 characterizes optimal classical strategies using weighted majority encoding under the corresponding decoding conditions.

The backup mechanism changes the effective request weights. Once those are computed, the encoder is a conventional biased random access code.

[Kamenica–Gentzkow Bayesian persuasion](https://www.aeaweb.org/articles?id=10.1257%2Faer.101.6.2590) concerns strategic information provision. Here the encoder and decoder share the same objective, which removes the central strategic distinction.

### 2.4.6 Optdigits does not implement the independent-bit model

The [Optdigits catalogue](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2B) confirms 5,620 observations and different training and test writers.

Even under a hypothetical *uniform distribution over digit labels*, the three attributes fail independence.

\[
P(\mathrm{prime})=.4,
\]

\[
P(\mathrm{odd}\cap\mathrm{prime})=.3
\ne .5\times .4.
\]

Using the \(\{-1,+1\}\) encoding,

\[
\mathbb E[U_{\rm odd}U_{\rm prime}]=.4.
\]

I enumerated all \(2^{10}=1024\) binary partitions of the ten equally probable digit labels, permitting optimal attribute decoding, including constant predictions.

| Policy | Independent-bit model | Uniform digit-label model |
|---|---:|---:|
| Fixed optimal encoder | .180 | .156 |
| Source-only | .180 | .156 |
| History-only | .180 | .156 |
| Joint optimum | .170 | .152 |

The improvement shrinks from .010 to .004 even before visual-recognition errors enter.

This is an exact hypothetical digit-label calculation. It is not an empirical estimate from Optdigits.

Demand, eligibility, channel regimes and target noise are all imposed by the experimenter. If ground-truth digits are supplied to the encoder, the image recognition problem largely disappears. If images alone are supplied, the independent-bit proof no longer characterizes the deployed system.

### 2.4.7 Architecture escape

Suppose the backup slots can serve any requested attribute after the request arrives.

The average double-erasure probability is .25. For source A, transmitting \(U_1\) has uncovered conditional error contribution proportional to .2. For B, majority contributes .5.

Therefore

\[
L=.1+.4(.25)\frac{.2+.5}{2}
=\boxed{.135}.
\]

This is a valid architecture-level competitor whenever the same sender can use those two opportunities after learning the request.

The eligibility restriction is essential to the proposed scientific effect. It requires an independently justified operational constraint.

The stated nine-bit total is also unauditable. The proposal does not itemize all nine bits or establish which side observes \(X,H,I,B\) when decoding.

**Verdict:** The weighted-correlation result is valid and closely anticipated by prior work. The key additive separation is mathematically false.

---

## Blind-5 — Assignment-aware peak selection in tandem mass spectra

**Score: 20/40 — `DEFER_NEEDS_REDESIGN`**

### 2.5.1 Assignment valuations and submodularity

Fix a query \(Q\), reference availability \(R\), feasible edges and nonnegative edge weights.

Then

\[
F_Q(T)=
\max_{M\in\mathcal M(T,R)}
\sum_{(i,j)\in M}w_{ij}
\]

is normalized and monotone.

It is also submodular.

For two source subsets \(A,B\), take optimal matchings on \(A\cup B\) and \(A\cap B\). Superimpose them. Their union consists of alternating paths, cycles and shared edges.

The edges can be recolored componentwise into one matching feasible for \(A\) and another feasible for \(B\), preserving total weight. An alternating path cannot force contradictory assignments from two exclusive left-side endpoints because both such endpoints would require edges from the union matching.

Consequently,

\[
F_Q(A)+F_Q(B)
\ge F_Q(A\cup B)+F_Q(A\cap B).
\]

Taking expectations over queries preserves the inequality.

This agrees with established assignment-valuation theory, including [Ostrovsky and Paes Leme](https://web.stanford.edu/~ost/papers/eav.pdf).

For a cardinality constraint and exact marginal evaluations, conventional greedy achieves

\[
F(T_k)\ge
\left[1-\left(1-\frac1k\right)^k\right]F(T^*)
\ge(1-1/e)F(T^*).
\]

The guarantee does not automatically extend to arbitrary variable-length peak encodings or query-dependent normalization.

### 2.5.2 Witness verification

With the stipulated unit edges,

\[
F(A)=F(B)=F(C)=1,
\]

\[
F(AB)=F(AC)=F(BC)=2,
\]

\[
F(ABC)=2.
\]

If \(D\) independently contributes .5,

\[
F(ACD)=2.5.
\]

The relative increase over sending \(ABC\) is

\[
\frac{2.5-2}{2}=.25.
\]

The substitution witness is correct.

The precise greedy subset depends on tie-breaking. Any two among \(A,B,C\), followed by \(D\), achieve 2.5.

### 2.5.3 Important normalization flaw

The matching numerator is submodular when its weights are fixed.

Ordinary cosine similarity of a reconstructed subset may instead use

\[
C_Q(T)=\frac{F_Q(T)}{\|X_T\|\,\|Y_R\|}.
\]

Adding an unmatched source peak increases the denominator while leaving the numerator unchanged. The normalized score decreases.

Thus monotonicity can fail, and the advertised assignment-valuation guarantee becomes inapplicable.

The proposal must freeze the full-source normalization and transmit its necessary information, or independently prove the property for the actual decoded score.

The [matchms exact modified-cosine implementation](https://matchms.readthedocs.io/en/stable/_modules/matchms/similarity/ModifiedCosineHungarian.html) is an appropriate reference comparator.

### 2.5.4 The suggested conflict objection is only partly correct

At tolerance \(\epsilon=.02\) Da, two unshifted source peaks competing for the same reference peak must satisfy

\[
|m_i-m_k|\le2\epsilon=.04\ {\rm Da}.
\]

The proposed .02 Da necessary condition is too strict.

More importantly, modified cosine permits direct and precursor-shifted matches. For a direct-versus-shifted conflict,

\[
\big||m_i-m_k|-|\Delta_{\rm precursor}|\big|
\le2\epsilon.
\]

Consequently, the competing source peaks can be far apart.

Here is an explicit high-resolution example.

| Source peak | Mass | Reference neighbors under direct and +10 Da shifted matching |
|---|---:|---|
| A | 90 | 100 |
| B | 100 | 100, 110 |
| C | 110 | 110 |
| D | 150 | 150 |

Use reference masses \(100,110,150\). Source weights are \(1,1,1,.5\), and reference weights are one.

All four source peaks are separated by at least 10 Da. The exact witness still exists at .02 Da tolerance.

I enumerated all 16 source subsets and reproduced the asserted values.

**High mass resolution does not mathematically eliminate the mechanism.**

It also does not establish that the required configurations occur frequently. The [MsCoreUtils modified-cosine documentation](https://bioconductor.org/packages/release/bioc/manuals/MsCoreUtils/man/MsCoreUtils.pdf#page=26) describes conflicts around the 1% level for its sanitized matching procedure. Its matching assumptions and workload differ from the proposed MassBank experiment. That number cannot be transferred directly.

No MassBank spectra were read during this review.

### 2.5.5 Fatal quantitative test — an upper bound on achievable improvement

Define the relaxed score

\[
U_Q(T)=\sum_{i\in T}\max_{j\in R}w_{ij},
\]

with zero contribution for unmatched peaks.

For every \(T\),

\[
F_Q(T)\le U_Q(T).
\]

Let

\[
T_0=\arg\max_{|T|\le k}\mathbb E_Q U_Q(T),
\]

which is obtained by ranking expected independent peak contributions.

Let \(T^*\) optimize the assignment-aware expectation. Then

\[
\begin{aligned}
\mathbb E F_Q(T^*)-\mathbb E F_Q(T_0)
&\le \mathbb E U_Q(T^*)-\mathbb E F_Q(T_0)\\
&\le \mathbb E U_Q(T_0)-\mathbb E F_Q(T_0).
\end{aligned}
\]

Therefore

\[
\boxed{
\text{maximum assignment advantage}
\le
\mathbb E[U_Q(T_0)-F_Q(T_0)]
}.
\]

This inexpensive calculation should precede any pilot.

If the relaxed-score surplus is .001 on the intended score scale, no assignment-aware selector can obtain a .01 improvement over the optimal modular selector under the same feasible representation family.

For variable-rate encoding, replace top-\(k\) selection by the corresponding modular knapsack optimization.

#### Stronger three-way test

For each connected component of the compatibility graph, count its source-side vertices. Components with at most two source vertices have no irreducible three-way substitution effect.

A pairwise model

\[
F^{(2)}(T)=
\sum_{i\in T}F(\{i\})
+
\sum_{\{i,j\}\subseteq T}
\left[F(\{i,j\})-F(\{i\})-F(\{j\})\right]
\]

is exact when every component contains at most two source vertices.

The candidate needs substantial *weighted score mass* in components involving at least three source peaks, followed by a demonstrated advantage over this pairwise control.

Counting ambiguous edges alone is inadequate.

### 2.5.6 Strongest competing codecs

The following baselines are mandatory.

1. **Intensity and regional peak selection.** Global top intensity, top peaks per mass window and conventional spectrum filtering. [Top-intensity spectral-library screening](https://pubs.acs.org/doi/10.1021/pr401269z) is established prior work.

2. **Static expected full-matching contribution.** Compute each source peak's contribution in full-spectrum optimum matchings across the frozen query library and masks. Rank the expected contributions. This incorporates real assignment structure without repeatedly optimizing transmitted subsets.

3. **Independent expected peak utility.** The \(T_0\) upper-bound control derived above.

4. **Pairwise competition-aware selection.** Optimize \(F^{(2)}\) under the same serialized rate.

5. **Compressed-source replay.** Sorted mass deltas, quantized normalized intensities, conventional integer packing and [MS-Numpress](https://pmc.ncbi.nlm.nih.gov/articles/PMC4047472/) where its actual output fits.

6. **Direct answer coding.** At 1,024 bits, an unmasked 512-reference score vector allows two bits per reference. A mask-aware variant can transmit low-rank response coefficients or reference-cluster summaries.

As one concrete baseline, restrict masses to a fixed public range \([0,2048)\) Da with \(1/512\) Da resolution. Use 20 bits per mass, six bits per normalized intensity, 20 bits for precursor mass and six for peak count.

| Budget | Peaks transmitted | Used bits | Padding |
|---:|---:|---:|---:|
| 256 | 8 | 234 | 22 |
| 512 | 18 | 494 | 18 |
| 1,024 | 38 | 1,014 | 10 |

This baseline assumes a shared mass range, representation and normalization convention, with out-of-range handling charged or excluded through a prespecified acquisition rule.

Sorted-delta coding can improve these counts.

### 2.5.7 Real-data assessment

The [MassBank 2026.03 release](https://zenodo.org/records/19073053) is verified at 239.6 MB with CC-BY-4.0 licensing.

The first InChIKey block is a sensible conservative clustering unit for shared molecular connectivity. Library construction, query-frequency weighting, adduct and polarity handling, precursor conventions and availability masks are still unspecified.

A uniform random library query can yield almost entirely negligible similarities, making apparent score accuracy meaningless. Selecting only conflict-rich or highly similar pairs after inspecting data would create selection bias.

**Verdict:** The three-way example is real and can occur at high resolution. There is no present evidence that its incremental value survives static matching contribution, pairwise competition and source compression on an independently specified workload.

---

## Blind-6 — Reach-avoid viability decoding

**Score: 10/40 — `KILL`**

### 2.6.1 Correct finite-horizon recursion

Let \(I\) be an information state containing the set of possible physical worlds, current observable state, remaining time and future revelation schedule.

Define \(G(I)\) to mean success in every remaining possible world. For finite horizon \(L\), a suitable recursion is

\[
V_L(I)=\mathbf1\{G(I)\}.
\]

At earlier times,

\[
V_t(I)=
\mathbf1\left\{
G(I)\ \lor\
\exists a\in\mathcal A_{\rm safe}(I)
\ \forall o\in\mathcal O^+(I,a):
V_{t+1}(F(I,a,o))=1
\right\}.
\]

Here \(\mathcal O^+(I,a)\) contains feasible observations. Impossible observations must be excluded.

An induction over remaining steps proves the recursion. A winning first action must leave a winning continuation for every possible observation, and those continuations can be joined into a nonanticipative policy.

The submitted recursion omits terminal conditions, treatment of earlier success and the definition of feasible observations. These details are necessary for an executable verifier.

### 2.6.2 Witness calculation

With total failure cost \(C\),

\[
J(L)=.98(2)+.02C=1.96+.02C.
\]

For the proposed robust action,

\[
J(C_{\rm action})=4.
\]

At failure cost 20,

\[
J(L)=2.36<4.
\]

At failure cost 200,

\[
J(L)=5.96>4.
\]

The exact crossover is

\[
1.96+.02C=4
\iff C=102.
\]

Thus every failure penalty above 102 makes ordinary expected-cost optimization prefer the robust action in this example.

All advertised arithmetic is correct.

For a deterministic finite-world problem with positive minimum world probability \(p_{\min}\), a winning policy costing at most \(L\), and nonnegative costs, a failure penalty satisfying

\[
C>\frac{L}{p_{\min}}
\]

is sufficient to rule out any policy that fails in at least one world when a winning policy exists.

This sufficient bound is conservative. The witness's exact crossover is smaller.

### 2.6.3 The timing claim is unproved

The witness specifies that action C solves both worlds in four steps.

If that action has a fixed continuation solving both worlds in four steps regardless of revelation timing, then

\[
V_0(I)=1
\]

under both revelation schedules.

Therefore the supplied witness does **not** establish that moving the bit from step 1 to step 3 changes the initial winning value.

A valid timing witness would require an explicit transition structure in which an irreversible choice must occur between the two revelation times and no common winning prefix survives until the late disclosure.

Moreover, a belief-state planner can include the known revelation schedule in its transition model. Two identical marginal posteriors with different future observation kernels are different decision problems.

The limitation of a static confidence threshold offers little protection against a correctly specified POMDP or AND–OR baseline.

### 2.6.4 Fatal generator-free baseline

The verifier computes the set

\[
\mathcal W_t(I)=
\left\{
a\in\mathcal A_{\rm safe}(I):
\forall o\in\mathcal O^+(I,a),
V_{t+1}(F(I,a,o))=1
\right\}.
\]

Whenever \(V_t(I)=1\),

\[
\mathcal W_t(I)\ne\varnothing.
\]

Choose

\[
a_t=\min_{\text{fixed ordering}}\mathcal W_t(I).
\]

By induction, this policy wins on every world certified by the verifier.

It has the same bit schedule, the same physical observations, the same verifier and lower inference cost.

There is no room for a transformer to improve certified success on the instances already solved by the exact verifier.

The transformer could potentially improve:

- Search ordering under a fixed expansion budget.
- Time to obtain a certificate.
- Secondary path length among certified policies.
- Coverage when the verifier is deliberately incomplete.

Those are different measurable hypotheses. None is established by the motivating witness.

A stronger compute-matched opponent uses the transformer budget for additional search expansions, a transposition table, dead-square pruning and box-to-goal assignment lower bounds.

### 2.6.5 Prior work and real-data relevance

The imported mechanisms substantially predate the proposal.

- [Fisac et al.](https://arxiv.org/abs/1410.6445) address time-varying reach-avoid objectives.
- [Chatterjee et al.](https://lmcs.episciences.org/1094) address imperfect-information winning strategies.
- [Bounded Policy Synthesis for POMDPs](https://arxiv.org/abs/1801.09780) studies safe reachability under partial observability.
- [Safe POMDP Online Planning via Shielding](https://arxiv.org/abs/2309.10216) explicitly computes shields restricting unsafe actions before online planning.

The [Boxoban README](https://raw.githubusercontent.com/google-deepmind/boxoban-levels/master/README.md) confirms \(10\times10\) boards with four boxes and four targets. The [repository license](https://raw.githubusercontent.com/google-deepmind/boxoban-levels/master/LICENSE) is Apache 2.0.

However, the public levels do not inherently provide paired possible worlds with identical visible states and the proposed hidden-goal timing. Creating such pairs introduces another synthetic construction and requires checking the solvability and indistinguishability of every alternative.

At most four worlds does not imply cheap planning. Each world can still have a large Sokoban state space.

**Verdict:** The proposal conflates robust planning, future information scheduling and generative inference. Its exact verifier already solves the advertised primary objective.

---

## Blind-7 — Clinical decision curves and displacement-threshold scheduling

**Score: 22/40 — `DEFER_NEEDS_REDESIGN`**

### 2.7.1 Clinical utility derivation

In conventional decision-curve analysis, a true positive contributes one unit and a false positive costs \(t/(1-t)\).

For a calibrated probability \(p_i\),

\[
\mathbb E[\mathrm{NB}_i]
=p_i-(1-p_i)\frac{t}{1-t}
=\frac{p_i-t}{1-t}.
\]

For a fixed threshold, maximizing the proposed sum is equivalent to maximizing expected net benefit.

Across different thresholds, the factor \(1/(1-t)\) changes. Integrating unscaled schedule utility gives a different weighting than integrating clinical net benefit. The experiment must choose a primary metric in advance.

This connection is supported by [Vickers and Elkin, 2006](https://pmc.ncbi.nlm.nih.gov/articles/PMC2577036/) and subsequent [decision-curve interpretation guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC4962736/).

### 2.7.2 Exact displacement identity

Let

\[
W(A)=\max_{\substack{S\subseteq A\\S\text{ independent}}}
\sum_{j\in S}(p_j-t).
\]

For eligible \(i\), the best schedule excluding \(i\) has value

\[
W_{\rm out}=W(A\setminus\{i\}).
\]

The best schedule including it has value

\[
W_{\rm in}=p_i-t+W(A\setminus N[i]).
\]

Therefore

\[
W_{\rm in}-W_{\rm out}
=p_i-t+W(A\setminus N[i])-W(A\setminus\{i\}).
\]

Defining

\[
\boxed{
\tau_i=t+W(A\setminus\{i\})-W(A\setminus N[i])
},
\]

gives the exact identity

\[
W_{\rm in}-W_{\rm out}=p_i-\tau_i.
\]

Hence:

- \(p_i>\tau_i\) implies every optimal schedule includes \(i\).
- \(p_i<\tau_i\) implies no optimal schedule includes \(i\).
- \(p_i=\tau_i\) permits an optimal schedule of either kind.

Because \(A\setminus N[i]\subseteq A\setminus\{i\}\),

\[
\tau_i\ge t.
\]

The threshold may exceed one, in which case the bin can never strictly improve the schedule.

When there are no adjacency conflicts,

\[
N[i]=\{i\}
\Longrightarrow
\tau_i=t.
\]

All these identities are correct.

### 2.7.3 Exact single-coordinate regret

Holding every other coordinate fixed, the loss from forcing the wrong inclusion decision and optimizing the remaining choices is

\[
\boxed{R_i=|p_i-\tau_i|}.
\]

For a single perturbed coordinate \(\hat p_i\), away from ties,

\[
R_i=
|p_i-\tau_i|
\mathbf1\{(p_i-\tau_i)(\hat p_i-\tau_i)<0\}.
\]

The absolute displacement is the loss **conditional on making the wrong inclusion decision**. It is not the unconditional error caused by every quantization.

The formula also cannot simply be summed over coordinates when multiple probabilities are compressed. Neighboring probabilities change each other's thresholds.

A useful global bound is available. Let \(S^*\) maximize the true weights and \(\hat S\) maximize the quantized weights. By optimality of \(\hat S\) under those weights,

\[
W_p(S^*)-W_p(\hat S)
\le
\sum_{i\in S^*\triangle\hat S}|p_i-\hat p_i|
\le\|p-\hat p\|_1.
\]

This bound immediately motivates ordinary probability-vector compression.

My independent finite enumeration checked all 1,024 five-bin probability vectors over \(\{0,.1,.5,.9\}\), all masks and four thresholds. All 327,680 eligible-coordinate comparisons agreed with the displacement identity.

### 2.7.4 Witness verification

For three consecutive probabilities \((.60,.90,.60)\),

\[
W_{\rm outside}=1.20-2t,
\]

\[
W_{\rm center}=.90-t
\]

while the relevant weights remain positive.

The crossover is exactly

\[
t=.30.
\]

| Threshold | Outside pair | Center | Winner |
|---|---:|---:|---|
| .20 | .80 | .70 | Outside pair |
| .40 | .40 | .50 | Center |

The center's threshold in this range is

\[
\tau_2=t+2(.60-t)=1.20-t.
\]

It equals 1.00 at \(t=.20\) and .80 at \(t=.40\).

The witness correctly establishes non-nested optimal schedules. It defeats a threshold-independent greedy priority ordering, while the conventional weighted interval scheduling recurrence solves it exactly.

### 2.7.5 Fatal baseline — entropy-coded sparse probabilities

Any bin satisfying

\[
p_i\le .05
\]

can be discarded without decreasing optimal expected utility for any threshold in the specified interval. At equality, choose exclusion as the tie rule.

This preprocessing is exact.

Suppose \(n=900\) and \(K\) active bins remain. Encode:

- The active count using 10 bits.
- The subset of active indices with an enumerative code.
- Each retained probability using \(q\) bits.

The exact length is

\[
\boxed{
B(K,q)=10+\left\lceil\log_2{900\choose K}\right\rceil+Kq
}.
\]

The following are exact integer calculations.

| Active bins \(K\) | Support bits | Total at 4 bits/value | Total at 5 bits/value | Total at 6 bits/value |
|---:|---:|---:|---:|---:|
| 20 | 135 | 225 | 245 | 265 |
| 50 | 275 | 485 | 535 | 585 |
| 100 | 449 | 859 | 959 | 1,059 |

The maximum encodable active-bin counts are

| Budget | Four-bit probabilities | Five-bit probabilities | Six-bit probabilities |
|---:|---:|---:|---:|
| 256 | **23** | **21** | **19** |
| 512 | **53** | **47** | **42** |
| 1,024 | **124** | **108** | **96** |

These figures include the count, subset index and probability payload. Unused bits are padded to the chosen fixed budget. The probability quantizer and recording length are public fixed conventions.

For four-bit uniform quantization over \([.05,1]\), the maximum nearest-level error is

\[
\frac{.95}{2(2^4-1)}=.0316667.
\]

Five- and six-bit versions reduce this to approximately .01532 and .00754.

A nonuniform quantizer concentrating resolution near the practical decision boundaries may do considerably better.

The exact receiver DP is

\[
W_j=
\begin{cases}
W_{j-1},&j\notin A,\\
\max\{W_{j-1},W_{j-2}+p_j-t\},&j\in A.
\end{cases}
\]

It costs \(O(n)\) per query and requires no neural decoder. The underlying recurrence is textbook [weighted interval scheduling](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/pdf/06DynamicProgrammingI-2x2.pdf#page=3).

### 2.7.6 Stronger baseline — directly optimized schedule utility

An even more dangerous comparator jointly chooses a codebook and retained support to minimize

\[
\min_{\mathcal C:\,\ell(\mathcal C)\le B}
\mathbb E_{t,A}
\left[
W_p(A,t)-
U_p\big(S^*(\hat p_{\mathcal C},A,t)\big)
\right].
\]

Use exact receiver DP during encoder optimization and the same number of query samples and encoder evaluations allowed to the displacement-based method.

This comparator directly optimizes the proposed final task loss. Its coding options can include:

- Delta-coded active indices.
- Run-length coding for temporally clustered probabilities.
- Adaptive bit allocation.
- Lloyd-style supervised quantization.
- Explicit adjacent-bin pair coding.
- Coordinate-descent replacement of transmitted values.

The candidate must explain why its displacement calculation yields a measurable rate or computational advantage over direct estimated-utility optimization.

[Decision-oriented communications](https://arxiv.org/abs/1905.07339) already studies source quantization for downstream utility, further narrowing the novelty claim.

### 2.7.7 How many active bins actually exist?

The [MIT-BIH public description](https://physionet.org/content/mitdb/1.0.0/) confirms 48 recordings from 47 people. The collection mixes randomly selected recordings with recordings selected for less common arrhythmias.

A [published analysis of this database](https://pmc.ncbi.nlm.nih.gov/articles/PMC5971262/) reports 7,129 PVC beats under its processing conventions.

That count cannot answer the proposed question about \(p_i>.05\).

- Multiple PVC beats can fall in a single two-second bin.
- A calibrated, uncertain classifier can assign probabilities above .05 to many negative bins.
- A highly confident classifier can create a very sparse vector.
- Patient-level prevalence and predictive calibration vary.

The distribution of useful probability support depends on the frozen cross-fitted model. The proposal does not define that model sufficiently to derive \(K\).

A further issue is that 47 independent patients provide limited precision for small improvements. Many thresholds and masks cannot repair the small patient count.

Finally, a rule prohibiting reviews of adjacent two-second intervals needs an operational justification. Adjacent intervals may contain clinically useful context. The proposed scheduling objective is a mathematical abstraction and has not been clinically validated.

**Verdict:** The displacement calculation is correct. The actual contribution would have to be a new, efficient rate-allocation algorithm that beats direct schedule-utility optimization. No such advantage has yet been demonstrated or bounded.

---

# 3. Phase-4 admission and quantitative reopening gates

## 3.1 No pilot contracts issued

**0 / 7 candidates meet the admission threshold.**

Issuing a Phase-4 contract for any of these candidates would prematurely turn an unresolved baseline problem into an experimental program. The closest candidate scores 26/40 and has a particularly strong direct component-volume competitor.

The following gates are proposed review thresholds for a future resubmission. They are **not pilot authorizations**. Meeting them permits rescoring and does not guarantee advancement.

## 3.2 Common reopening requirements

For any reconsideration:

1. Use development sources only, with immutable source-level separation from any sealed holdout.
2. Serialize every method into actual fixed-length messages. Reject a run on any overflow or uncharged instance-specific information.
3. Include the strongest baseline identified in this report, ordinary source compression, direct answer coding and equal-observable static or lookup controls.
4. Use matched end-to-end computational ceilings, including query simulation and encoder-side optimization. Report actual CPU time and memory.
5. Use paired source-cluster bootstrap with 10,000 resamples, one-sided 95% lower bounds for improvement, and prespecified aggregation over queries within each source.
6. Freeze the mechanism knockout, primary metric and minimum worthwhile improvement before accessing development outcomes used for the reopening decision.
7. A positive result obtained solely by removing a competitor's access to information available to the proposed method is a failure.

## 3.3 Candidate-specific reopening thresholds

| Candidate | Quantitative reopening gate | Binding rejection condition |
|---|---|---|
| **Blind-1** | Construct a new environment with information arriving before the final answer that genuinely changes the continuation policy. Demonstrate at least **.010 absolute expected-cost improvement** over optimized timeout portfolios, lookup and an equal-information conventional Bellman implementation with the same model-learning budget. Use at least 30 independent development source/channel groups. | Reject if the learned mechanism is exactly reducible to a preselected timeout or if the claimed separation vanishes with a conventional belief-state calculation. |
| **Blind-2** | On at least **30 geographically buffered development regions**, require hidden-storage contribution of at least **10%** of mean queried positive volume. At 4,096 and 8,192 bits, require at least **15% relative reduction** in volume NMAE against the strongest of component-volume coding, compressed-source replay and volume-augmented tree coding. Require a paired lower bound above **5%**. | Reject if the component representation ties within 5%, or if replacing \(z\) by \(c\) removes less than 70% of the proposed incremental improvement. |
| **Blind-3** | Supply at least **20 independent non-star DAGs**, each with at least 64 queried upstream and downstream milestones, at least 25% reachable-pair density, and at least 20% of reachable entries outside a 2%-relative-error best additive approximation. At two fixed budgets, show **20% lower normalized timing MAE** than source replay and additive offsets, with a lower bound above 10%. | Reject if any query has an uncharged fallback, if the reachable-pair graph is effectively acyclic, or if one hub achieves within 5% of the full method. |
| **Blind-4** | Provide an independently motivated eligibility constraint and demand distribution. Prove the relevant comparator class after quotienting equivalent Boolean codes. Demonstrate at least **.010 absolute error reduction** over exhaustive context-aware random access coding and physically permitted slot reallocation across at least 30 independent source groups. | Reject if a signed-majority/additive selector ties, if the backup-slot alternative is physically available and superior, or if the observed improvement relies entirely on imposed independent-bit marginals. |
| **Blind-5** | Use at least **500 independent first-InChIKey-block development compounds** and a separately frozen library. At .02 Da, require an independent-utility relaxation gap of at least **.010 mean score**, at least **5% of matched score mass** in components with three or more source peaks, and at least **.005 absolute score improvement** over static full-matching contribution and pairwise selection at two budgets. Require a lower bound above .002. | Reject immediately if the relaxed upper bound is below the minimum worthwhile gain, if normalization invalidates the objective, or if capacity relaxation fails to remove at least 80% of the incremental effect. |
| **Blind-6** | Reframe around incomplete computation. On at least **500 independent development puzzles**, require a **5-percentage-point increase in certified success** under identical CPU time over generator-free AND–OR search with heuristic ordering and transposition reuse. Require a lower bound above 2 percentage points and zero false certificates. | Reject upon any false certificate, exact-generator-free equivalence, or disappearance of the improvement when unused transformer compute is reassigned to heuristic search. |
| **Blind-7** | On at least **25 independent development patients**, require the four-bit sparse representation to overflow at 512 bits for at least **30% of patients**, or demonstrate comparable distortion headroom despite fitting. Require at least **15% relative reduction in expected schedule regret** and **.001 absolute utility improvement per bin** against direct utility-optimized compression at two budgets. Require a positive paired lower bound and at least 70% attenuation under adjacency removal. | Reject if full sparse replay fits and gives less than .001 per-bin attainable headroom, if patient clustering eliminates the effect, or if the improvement persists essentially unchanged without scheduling conflicts. |

For Blind-2, normalized absolute volume error should use an aggregate denominator,

\[
\mathrm{NMAE}_g=
\frac{\sum_{q\in g}|\widehat V_q-V_q|}
{\sum_{q\in g}V_q},
\]

with a prespecified treatment of completely dry regions. This avoids arbitrary per-query division by nearly zero volumes.

For Blind-5, score comparisons require fixed, full-spectrum normalization. For Blind-7, the primary expected schedule regret should be computed with the true uncompressed probability vector under common masks and thresholds. Realized-label utility should be a separate external-validity check.

### 3.4 Priority order if redesign resources are limited

| Priority | Candidate | First inexpensive falsification |
|---:|---|---|
| 1 | Blind-2 | Implement the direct component-volume control and compare its serialized rate-distortion curve. |
| 2 | Blind-7 | Measure active-support counts and the remaining utility headroom after sparse probability replay. |
| 3 | Blind-5 | Compute the independent-utility relaxation gap and three-source-component score mass. |

I would allocate no further resources to the other four proposals in their present form.

---

# 4. Data custody and evidence ledger

## 4.1 Experimental-data access

| Category | Amount |
|---|---:|
| Dataset archives downloaded | **0** |
| Raw dataset payload bytes read | **0** |
| Development records processed | **0** |
| Test or holdout records processed | **0** |
| Experimental record IDs | **None** |
| Repository files created or modified | **0** |
| GPU computation | **0** |

All numerical enumerations used synthetic inputs generated in memory from the definitions above.

## 4.2 Direct public metadata and implementation-description access

The following are exact UTF-8 content lengths delivered to the review environment. They exclude transport headers and connector wrappers.

| Public metadata URL | Content bytes | Material examined |
|---|---:|---|
| [Pegasus v1.4 repository tree](https://api.github.com/repos/wfcommons/pegasus-instances/git/trees/v1.4?recursive=1) | 49,122 | Filename and size metadata only |
| [Montage v1.4 README](https://raw.githubusercontent.com/wfcommons/pegasus-instances/v1.4/montage/README.md) | 3,828 | Workflow structure |
| [Seismology v1.4 README](https://raw.githubusercontent.com/wfcommons/pegasus-instances/v1.4/seismology/README.md) | 2,656 | Workflow structure |
| [WfChef Montage summary, main](https://raw.githubusercontent.com/wfcommons/wfcommons/main/wfcommons/wfchef/recipes/montage/microstructures/summary.json) | 2,432 | Aggregate graph metadata |
| [WfChef Montage summary, v1.0](https://raw.githubusercontent.com/wfcommons/wfcommons/v1.0/wfcommons/wfchef/recipes/montage/microstructures/summary.json) | 2,432 | Version cross-check |
| [WfChef graph utility, v1.0](https://raw.githubusercontent.com/wfcommons/wfcommons/v1.0/wfcommons/wfchef/utils.py) | 7,702 | Artificial source/sink convention |
| [Boxoban README](https://raw.githubusercontent.com/google-deepmind/boxoban-levels/master/README.md) | 2,094 | Puzzle format and split description |
| [Boxoban LICENSE](https://raw.githubusercontent.com/google-deepmind/boxoban-levels/master/LICENSE) | 11,357 | License |
| **Total** | **81,623** | **No underlying experimental records** |

For reproducibility, the following workflow identifiers were visible in the aggregate metadata or public filename listing. No corresponding execution JSON was opened.

- `montage-chameleon-2mass-{005,015,01,025,02,03,04,05,10,15,20}d-001`
- `montage-chameleon-dss-{05,075,10,125,15,20}d-001`
- `seismology-chameleon-{100,200,300,400,500,600,700,800,900,1000,1100}p-001`

The braces denote expansion into the exact listed alternatives.

## 4.3 Web-index and catalogue evidence

For transparency, the browser research tool returns extracted text and indexed search excerpts. It does not expose origin HTTP transfer byte counters. The following are the exact sizes of returned catalogue text or individual indexed-result excerpts used for factual verification, excluding separators between search results.

| Catalogue URL | Returned text bytes | Scope |
|---|---:|---|
| [UCI HAR](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) | 2,646 | Indexed catalogue excerpt |
| [UCI Optdigits](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2B) | 3,856 | Indexed catalogue excerpt |
| [Pegasus Zenodo release](https://zenodo.org/records/7865734) | 1,399 | Indexed release excerpt |
| [Pegasus repository overview](https://github.com/wfcommons/pegasus-instances) | 2,974 | Indexed repository excerpt |
| [NOAA ETOPO 60-second directory](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/) | 458 | Indexed filename and rounded size |
| [MassBank release](https://zenodo.org/records/19073053) | 4,516 | Extracted release-page text |
| [MIT-BIH catalogue](https://physionet.org/content/mitdb/1.0.0/) | 14,360 | Extracted catalogue text |

No archive links, waveform links, spectrum files, puzzle files or raster payloads were followed. Publication searches were limited to literature and documentation.

The review independently supports the cited release identities and several high-level size claims. Exact live archive byte counts, HTTP status claims for every payload, and real-data frequency claims remain unverified. I have not substituted browser-excerpt sizes for actual archive sizes.

---

## Final adjudication

**`R34-REV: 0 ADVANCE / 3 DEFER_NEEDS_REDESIGN / 4 KILL`**

Blind-2 has the clearest possible communication contribution. Its next test should be against a compressed terminal-component volume representation.

Blind-7 and Blind-5 have similarly inexpensive opportunities to calculate whether meaningful improvement is even available before training or deploying a proposed method.

The remaining candidates fail earlier. A better parameterization of an elementary policy, a conventional source codec, an existing random access code, or the verifier already present in the proposed system removes their central claimed advantage.

**No Phase-4 pilot admission is justified on the present evidence.**